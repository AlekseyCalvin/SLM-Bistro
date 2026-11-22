"""Activation steering on the engine's live model (the Bistro chat uses whatever is attached here).

Methods (each is a forward hook on one or more residual sites, removed on Detach or when the model changes):
- Contrastive mean difference, CAA (Rimsky et al. 2024) / ActAdd (Turner et al. 2023):
      v = mean h⁺ − mean h⁻ at layer ℓ (last token, or every token),  h ← h + α v
- SAE feature addition (Templeton et al. 2024): h ← h + α · s · d_i, with d_i the feature's decoder direction in
  model units and s its largest observed activation
- SAE feature clamping: h ← h + (c − f_i(h)) · d_i, keeping the SAE's own reconstruction error untouched
- Directional ablation (Arditi et al. 2024): h ← h − (h·r̂) r̂ at every layer
- Manifold steering (Wurgaft et al. 2026, arXiv 2605.05115, App. A.6): only the top-k PCA coordinates are moved
  onto the fitted concept curve s(t), the off-subspace residual is kept:  h ← h + α V (s(t) − Vᵀ(h − μ))
- Linear (diff-in-means) path between two concept centroids, replacing the whole activation (same appendix):
      π(t) = (1 − t) c₀ + t c₁,   h ← h + α (π(t) − h)
- Norm-relative addition (NLA explanation edits, Fraser-Taliente et al. 2026; Nano-NLA `eval/steering.py`):
      h ← h + α ‖h‖ Δ̂,  Δ̂ = (AR(edited) − AR(original)) / ‖·‖

`positions="last"` edits only the last position of every forward pass (the prompt's final token, then each newly
generated token), which is where the manifold-steering paper intervenes. Positions can also be listed explicitly
(`0,2,5-8`, combinable with `generated` / `prompt` / `last`, QwenScope syntax): a pre-hook on the model reads each
pass's absolute offset from `cache_position` or the KV cache, so prefill, decode steps and speculative checks all
map rows to absolute positions. `norm_preserve` rescales each steered
vector back to its original norm, which keeps small models from collapsing into repetition at large α."""
from __future__ import annotations

import contextlib
import threading
from dataclasses import dataclass, field, replace
from typing import Any

import torch
import torch.nn.functional as F

from .hooks import HookSet, add_edit_hook, capture, locate, unwrap
from .scope import row_mask


@dataclass
class Intervention:
    kind: str
    layer: int
    site: str
    vector: torch.Tensor | None = None
    alpha: float = 1.0
    feature: int = -1
    clamp: float = 0.0
    positions: str = "all"          # all | last | generated | prompt | explicit list "0,2,5-8" (combinable)
    norm_preserve: bool = False
    layers: list[int] = field(default_factory=list)
    label: str = ""
    path: torch.Tensor | None = None   # manifold: curve in PCA coordinates [n, k]; linear: endpoints [2, d]
    basis: torch.Tensor | None = None  # manifold: PCA basis V [d, k]
    mu: torch.Tensor | None = None     # manifold: PCA mean μ [d]
    t: float = 0.5


class SteeringRegistry:
    """Holds interventions and keeps them attached to exactly one live model."""

    def __init__(self):
        self.items: list[Intervention] = []
        self.hooks = HookSet()
        self.model_id: int | None = None
        self.sae = None
        self.lock = threading.Lock()
        self.offset, self.prompt_len = 0, None

    def _track(self, module, args, kwargs):
        """Record the absolute position of the first row of this forward pass (and the prompt length at prefill)."""
        ids = kwargs.get("input_ids", args[0] if args and isinstance(args[0], torch.Tensor) else None)
        emb = kwargs.get("inputs_embeds")
        T = int(ids.shape[-1]) if isinstance(ids, torch.Tensor) else (int(emb.shape[1]) if isinstance(emb, torch.Tensor) else 1)
        cp = kwargs.get("cache_position")
        if isinstance(cp, torch.Tensor) and cp.numel():
            off = int(cp.reshape(-1)[0])
        elif "past_key_values" in kwargs:
            pkv = kwargs.get("past_key_values")
            try:
                off = int(pkv.get_seq_length()) if pkv is not None else 0
            except Exception:
                off = 0
        else:  # no cache information: fall back to "a 1-row pass is a generated token"
            self.offset, self.prompt_len = 0, None
            return
        self.offset = off
        if off == 0:
            self.prompt_len = T

    # ── attach / detach ─────────────────────────────────────────────────────
    def detach(self) -> str:
        with self.lock:
            self.hooks.remove()
            self.model_id = None
        return "Steering detached."

    def clear(self) -> str:
        self.detach()
        self.items = []
        return "Steering cleared."

    def attach(self, model) -> str:
        with self.lock:
            self.hooks.remove()
            if not self.items:
                self.model_id = None
                return "Nothing to attach."
            m = unwrap(model)
            dev = next(m.parameters()).device
            self.hooks.add(m.register_forward_pre_hook(self._track, with_kwargs=True))
            for it in self.items:
                for layer in (it.layers or [it.layer]):
                    add_edit_hook(model, layer, it.site, self._fn(it, dev), self.hooks)
            self.model_id = id(m)
        return self.describe()

    def sync(self, model) -> None:
        """Re-attach after the engine swapped models (same width only); silently skip otherwise."""
        if not self.items or model is None:
            return
        m = unwrap(model)
        if self.model_id == id(m):
            return
        try:
            d = locate(model).d_model
            if all(_width(it) in (None, d) for it in self.items):
                self.attach(model)
        except Exception:
            pass

    @contextlib.contextmanager
    def lifted(self, model):
        """Run a block on the unsteered model; registered interventions come back afterwards."""
        was = self.active_on(model)
        self.hooks.remove()
        try:
            yield
        finally:
            if was:
                self.attach(model)
            else:
                self.model_id = None

    def active_on(self, model) -> bool:
        return model is not None and self.model_id == id(unwrap(model)) and bool(self.items)

    def describe(self) -> str:
        if not self.items:
            return "No steering attached."
        parts = []
        for it in self.items:
            where = f"L{','.join(map(str, it.layers))}" if it.layers else f"L{it.layer}"
            parts.append(f"{it.label or it.kind} @ {where}.{it.site} α={it.alpha:g}" + (" (norm-preserving)" if it.norm_preserve else ""))
        return "Steering ON · " + " | ".join(parts)

    # ── hook bodies ─────────────────────────────────────────────────────────
    def _fn(self, it: Intervention, dev):
        vec = it.vector.to(dev) if it.vector is not None else None
        path = it.path.to(dev) if it.path is not None else None
        V = it.basis.to(dev).float() if it.basis is not None else None
        mu = it.mu.to(dev).float() if it.mu is not None else None
        sae = self.sae
        d_i = feature_direction(sae, it.feature).to(dev) if (it.kind == "clamp" and sae is not None and it.feature >= 0) else None

        def on_path(t: float) -> torch.Tensor:
            tt = min(max(float(t), 0.0), 1.0) * (path.shape[0] - 1)
            lo = int(tt)
            hi = min(lo + 1, path.shape[0] - 1)
            return path[lo].float() * (1 - (tt - lo)) + path[hi].float() * (tt - lo)

        def edit(h: torch.Tensor) -> torch.Tensor:
            hf = h.float()
            n0 = hf.norm(dim=-1, keepdim=True) if it.norm_preserve else None
            if it.kind == "ablate" and vec is not None:
                r = F.normalize(vec.float(), dim=0)
                hf = hf - (hf @ r).unsqueeze(-1) * r
            elif it.kind == "clamp" and d_i is not None:
                fi = sae.encode(hf)[..., it.feature]
                hf = hf + (float(it.clamp) - fi).unsqueeze(-1) * d_i
            elif it.kind == "manifold" and path is not None and V is not None and mu is not None:
                z = (hf - mu) @ V
                hf = hf + float(it.alpha) * ((on_path(it.t) - z) @ V.T)
            elif it.kind == "linear_path" and path is not None:
                hf = hf + float(it.alpha) * (on_path(it.t) - hf)
            elif it.kind == "relative" and vec is not None:
                hf = hf + float(it.alpha) * hf.norm(dim=-1, keepdim=True) * F.normalize(vec.float(), dim=0)
            elif vec is not None:
                hf = hf + float(it.alpha) * vec.float()
            if n0 is not None:
                hf = hf * (n0 / hf.norm(dim=-1, keepdim=True).clamp_min(1e-6))
            return hf.to(h.dtype)

        def apply(h: torch.Tensor) -> torch.Tensor:
            if h.dim() < 2:
                return edit(h)
            m = row_mask(it.positions, self.offset, h.shape[-2], self.prompt_len)
            if m is None:
                return edit(h)
            if not bool(m.any()):
                return h
            out = h.clone()
            idx = torch.nonzero(m.to(h.device)).squeeze(-1)
            out[..., idx, :] = edit(h[..., idx, :])
            return out

        return apply


def _width(it: Intervention) -> int | None:
    for t in (it.vector, it.mu):
        if t is not None:
            return int(t.numel())
    if it.kind == "linear_path" and it.path is not None:
        return int(it.path.shape[-1])
    return None


@torch.no_grad()
def feature_direction(sae, i: int) -> torch.Tensor:
    """Model-space change produced by one unit of SAE latent i (decoder row, undoing input scaling and the
    decoder-norm rescaling some TopK SAEs apply)."""
    d = sae.W_dec[int(i)].detach().float()
    if getattr(sae.cfg, "rescale_acts_by_decoder_norm", False) and sae.cfg.architecture == "topk":
        d = d / d.norm().clamp_min(1e-12)
    return d / max(1e-12, float(sae.cfg.input_scale))


STEER = SteeringRegistry()


def _split_prompts(s: str) -> list[str]:
    s = (s or "").strip()
    if not s:
        return []
    sep = "\n" if "\n" in s else "|"
    return [p.strip() for p in s.split(sep) if p.strip()]


def _anchor(tok) -> str:
    """BOS (else EOS) text to prepend when the tokenizer adds no special token itself, as TransformerLens-style
    analyses do (ActAdd runs with a prepended BOS), so that no prompt token sits at position 0, the attention-sink
    position whose activations have outsized norms."""
    try:
        ids = tok("a", add_special_tokens=True)["input_ids"]
        if ids and ids[0] in set(getattr(tok, "all_special_ids", None) or []):
            return ""
    except Exception:
        return ""
    return getattr(tok, "bos_token", None) or getattr(tok, "eos_token", None) or ""


@torch.no_grad()
def contrastive_vector(model, tok, pos: str, neg: str, layer: int, site: str = "resid_post", reduce: str = "last") -> tuple[torch.Tensor, dict[str, float]]:
    """Mean difference of activations between two prompt sets (CAA / ActAdd), reported with its norm stats.
    Special tokens (including a prepended BOS anchor) are left out of both reductions."""
    P, N = _split_prompts(pos), _split_prompts(neg)
    if not P or not N:
        raise ValueError("Give at least one positive and one negative prompt (one per line, or separated by |).")
    anchor = _anchor(tok)
    special = torch.tensor(sorted(set(getattr(tok, "all_special_ids", None) or [])), dtype=torch.long)

    def mean_of(texts):
        acts, ids, mask = capture(model, tok, [anchor + t for t in texts], [(site, layer)], max_len=256)
        h = acts[(site, max(0, min(layer, locate(model).n_layers - 1)))]
        keep = mask.bool() & ~torch.isin(ids, special.to(ids.device))
        keep = torch.where(keep.any(1, keepdim=True), keep, mask.bool())     # all-special prompt: use it as is
        keep = keep.to(h.device)
        if reduce == "last":
            idx = (keep.long() * torch.arange(keep.shape[1], device=keep.device)).argmax(1)
            rows = h[torch.arange(h.shape[0], device=h.device), idx]
            return rows.mean(0), rows.norm(dim=-1).mean()
        m = keep.unsqueeze(-1).float()
        rows = (h * m).sum(1) / m.sum(1).clamp_min(1)
        return rows.mean(0), (h.norm(dim=-1) * keep).sum() / keep.sum().clamp_min(1)

    mp, np_ = mean_of(P)
    mn, nn_ = mean_of(N)
    v = (mp - mn).float().cpu()
    return v, {"norm": float(v.norm()), "resid_norm": float((np_ + nn_) / 2), "n_pos": len(P), "n_neg": len(N)}


@torch.no_grad()
def steer_sweep(model, tok, prompt: str, alphas: list[float], max_new_tokens: int = 40, seed: int = 0) -> list[tuple[float, str]]:
    """Greedy continuations of `prompt` with every registered intervention scaled to each α."""
    m = unwrap(model)
    dev = next(m.parameters()).device
    enc = tok(prompt, return_tensors="pt").to(dev)
    enc.pop("token_type_ids", None)
    pad = tok.eos_token_id if tok.eos_token_id is not None else tok.pad_token_id
    if isinstance(pad, (list, tuple)):
        pad = pad[0]
    saved = [it.alpha for it in STEER.items]
    out = []
    try:
        for a in alphas:
            for it in STEER.items:
                it.alpha = float(a)
            STEER.attach(model)
            torch.manual_seed(seed)
            kw = dict(enc, max_new_tokens=int(max_new_tokens), do_sample=False, pad_token_id=pad, repetition_penalty=1.15)
            try:
                g = m.generate(**kw)
            except Exception:
                g = m.generate(input_ids=enc["input_ids"], max_new_tokens=int(max_new_tokens), do_sample=False, pad_token_id=pad)
            out.append((float(a), tok.decode(g[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)))
    finally:
        for it, a in zip(STEER.items, saved):
            it.alpha = a
        STEER.attach(model)
    return out


@torch.no_grad()
def t_sweep(model, tok, prompt: str, item: Intervention, ts: list[float], max_new_tokens: int = 8) -> list[dict[str, Any]]:
    """Next-token top-5 and greedy continuation of `prompt` with one path intervention placed at each t ∈ ts
    (registered steering is lifted for the sweep and restored afterwards)."""
    m = unwrap(model)
    dev = next(m.parameters()).device
    enc = tok(prompt, return_tensors="pt").to(dev)
    enc.pop("token_type_ids", None)
    pad = tok.eos_token_id if tok.eos_token_id is not None else tok.pad_token_id
    if isinstance(pad, (list, tuple)):
        pad = pad[0]
    n_in = enc["input_ids"].shape[1]

    def run():
        out = m(**enc)
        lg = (out.logits if hasattr(out, "logits") else out[0])[0, -1].float()
        p = lg.softmax(-1)
        v, i = p.topk(5)
        try:
            g = m.generate(**enc, max_new_tokens=int(max_new_tokens), do_sample=False, pad_token_id=pad)
        except Exception:
            g = m.generate(input_ids=enc["input_ids"], max_new_tokens=int(max_new_tokens), do_sample=False, pad_token_id=pad)
        return [(tok.decode([int(a)]), float(b)) for a, b in zip(i, v)], tok.decode(g[0, n_in:], skip_special_tokens=True)

    was = STEER.active_on(model)
    STEER.hooks.remove()
    rows = []
    try:
        _, base = run()
        for t in ts:
            with HookSet() as hs:
                add_edit_hook(model, item.layer, item.site, STEER._fn(replace(item, t=float(t)), dev), hs)
                top, text = run()
            rows.append({"t": float(t), "top": top, "text": text, "base": base})
    finally:
        if was:
            STEER.attach(model)
        else:
            STEER.model_id = None
    return rows
