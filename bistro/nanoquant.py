"""NanoQuant: sub-1-bit post-training quantization (Chong, Kim, Kim & Choi, ICML 2026, arXiv 2602.06694), on CPU.

Each linear W ∈ ℝ^{out×in} becomes a rank-r product of two binary matrices with per-channel scales,
        W ≈ diag(s_post) · U · V · diag(s_pre),     U ∈ {±1}^{out×r}, V ∈ {±1}^{r×in},
with r from the bit budget: r = ⌊(out·in·bits)/(out+in) − 16⌋₃₂ (two 16-bit scale vectors included; min 32).
Port of the reference pipeline (Samsung, Apache-2.0):
  1. calibration statistics: i_norm = E[x²] per input channel (forward hooks) and o_norm = E[g²] per output
     channel (backward hooks on the next-token loss), online robust clipping at the 99.9th percentile,
     shrinkage toward the mean (λ = 0.4);
  2. block-wise reconstruction: tune the remaining full-precision weights on the quantized inputs, ADMM
     factorisation of diag(√o)·W·diag(√i) into sign ⊙ rank-1-magnitude factors (SVID projection), STE tuning
     of latent binaries and scales on the importance-weighted block MSE (o_norm of the MLP down projection);
  3. knowledge distillation of the scale vectors against the full-precision logits, KL(teacher ‖ student).
Schedules: "per-linear" follows the reference (tune → factorise → tune for every linear in turn); "per-block"
tunes each block once before and once after factorising all of its linears, ≈ 7× fewer passes on CPU.
Packed sign bits are stored in safetensors (`*.U_bits`, `*.V_bits`, uint8, 8 per byte) with `bistro_quant.json`."""
from __future__ import annotations

import json
import math
import os
import random
import time
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .interp.hooks import StopForward, locate, unwrap
from .telemetry import log_space, release_process_ram

GRAD_SCALE = 1e6
PERCENTILE = 0.999
RHO_SCHEDULES = {
    "linear": lambda x: x,
    "cubic": lambda x: min(1.0, x) ** 3,
    "logistic": lambda x: 1 / (1 + math.exp(-5 * (x - 0.5))),
    "exp_decay": lambda x: (1 - math.exp(-5 * x)) / (1 - math.exp(-5)),
    "exp_growth": lambda x: (math.exp(5 * x) - 1) / (math.exp(5) - 1),
}


# ── ADMM factorisation (reference `core/admm_nq.py`) ─────────────────────────

@torch.no_grad()
def _power_iteration(A: torch.Tensor, iters: int = 5):
    v = torch.randn(A.shape[1], dtype=A.dtype)
    v = v / v.norm()
    for _ in range(iters):
        u = A @ v
        u = u / u.norm().clamp_min(1e-12)
        v = A.T @ u
        v = v / v.norm().clamp_min(1e-12)
    u = A @ v
    s = u.norm()
    return u / s.clamp_min(1e-12), s, v


@torch.no_grad()
def _rank1_sign(W: torch.Tensor, iters: int = 5) -> torch.Tensor:
    """SVID projection: sign(W) ⊙ (σ u vᵀ), with (u, σ, v) the top singular triplet of |W|."""
    S = W.sign()
    S[S == 0] = 1
    u, s, v = _power_iteration(W.abs(), iters)
    return torch.outer(u * s, v) * S


@torch.no_grad()
def _admm_solve(X, Y, Z, U, rho, reg, eps=1e-12):
    """(XᵀX + (ρ·mean diag + reg) I) F = XᵀY + ρ (Z − U), by Cholesky with a dense-solve fallback."""
    sysm = X.T @ X
    sysm = 0.5 * (sysm + sysm.T)
    stab = torch.clamp(rho * sysm.diagonal().mean().abs() + reg, min=eps)
    sysm.diagonal().add_(stab)
    rhs = X.T @ Y + rho * (Z - U)
    L, info = torch.linalg.cholesky_ex(sysm)
    if int(info) == 0:
        return torch.cholesky_solve(rhs, L)
    return torch.linalg.solve(sysm, rhs)


@torch.no_grad()
def admm_factorize(W: torch.Tensor, i_norm: torch.Tensor, o_norm: torch.Tensor, rank: int, iters: int = 100,
                   inner: int = 5, reg: float = 3e-2, sched: str = "linear", eps: float = 1e-12) -> dict[str, torch.Tensor]:
    """W [out, in] → A [out, r], B [r, in] (binary-compatible), latents, and mean-magnitude scales."""
    if W.shape[0] < W.shape[1]:
        r = admm_factorize(W.T, o_norm, i_norm, rank, iters, inner, reg, sched, eps)
        return {"A": r["B"].T, "B": r["A"].T, "A_lat": r["B_lat"].T, "B_lat": r["A_lat"].T,
                "scale_pre": r["scale_post"], "scale_post": r["scale_pre"], "W_final": r["W_final"].T}
    W = W.float()
    out_f, in_f = W.shape
    ni = i_norm.float().sqrt().clamp(eps)
    no = o_norm.float().sqrt().clamp(eps).unsqueeze(1)
    Wn = W * ni.unsqueeze(0) * no
    A_ls = torch.randn(out_f, rank)
    B_ls = torch.randn(rank, in_f)
    A_z, B_z = (_rank1_sign(A_ls, inner), _rank1_sign(B_ls, inner)) if iters > 0 else (A_ls, B_ls)
    A_u, B_u = A_ls - A_z, B_ls - B_z
    rho_f = RHO_SCHEDULES.get(sched, RHO_SCHEDULES["linear"])
    for it in range(int(iters)):
        rho = rho_f(it / max(1, iters))
        XA = B_z.T / B_z.norm(dim=1).clamp(eps)
        A_ls = _admm_solve(XA, Wn.T, A_z.T, A_u.T, rho, reg, eps).T
        XB = A_z / A_z.norm(dim=0).clamp(eps)
        B_ls = _admm_solve(XB, Wn, B_z, B_u, rho, reg, eps)
        A_z = _rank1_sign(A_ls + A_u, inner)
        B_z = _rank1_sign(B_ls + B_u, inner)
        A_u.add_(A_ls - A_z)
        B_u.add_(B_ls - B_z)
    A_un, B_un = A_z / no, B_z / ni
    bal = (B_un.norm().clamp(eps) / A_un.norm().clamp(eps)).sqrt()
    A_f, B_f = A_un * bal, B_un / bal
    A_lat, B_lat = (A_ls + A_u) / no * bal, (B_ls + B_u) / ni / bal
    if iters > 0:
        A_f = A_f / A_z.norm(dim=0).clamp(eps)
    return {"A": A_f, "B": B_f, "A_lat": A_lat, "B_lat": B_lat,
            "scale_pre": B_f.abs().mean(dim=0), "scale_post": A_f.abs().mean(dim=1), "W_final": A_f @ B_f}


def bits_to_rank(in_f: int, out_f: int, bits: float) -> int:
    r = (in_f * out_f * float(bits)) / (in_f + out_f) - 16
    r = (int(max(0, r)) // 32) * 32
    r = max(r, 32)
    return min(r, min(in_f, out_f))


# ── binary linear ────────────────────────────────────────────────────────────

def _ste(x: torch.Tensor) -> torch.Tensor:
    y = x.sign()
    y = torch.where(y == 0, torch.ones_like(y), y)
    return (y - x).detach() + x


class NanoQuantLinear(nn.Module):
    """y = ((x ⊙ s_pre) Vᵀ) Uᵀ ⊙ s_post + b. U, V ∈ {±1} live as int8 buffers; latent floats only while tuning.
    Without a binary GEMM kernel on CPU, inference keeps a ±1 copy in the activation dtype (`cache_float`)."""

    cache_float = True

    def __init__(self, in_features: int, out_features: int, rank: int, bias: bool = True):
        super().__init__()
        self.in_features, self.out_features, self.rank = int(in_features), int(out_features), int(rank)
        self.scale_pre = nn.Parameter(torch.ones(in_features))
        self.scale_post = nn.Parameter(torch.ones(out_features))
        self.register_buffer("U", torch.ones(out_features, rank, dtype=torch.int8))
        self.register_buffer("V", torch.ones(rank, in_features, dtype=torch.int8))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        self.U_lat = None
        self.V_lat = None
        self._fc: tuple[torch.dtype, torch.Tensor, torch.Tensor] | None = None

    @classmethod
    def from_factors(cls, lin: nn.Linear, f: dict[str, torch.Tensor], train: bool) -> "NanoQuantLinear":
        m = cls(lin.in_features, lin.out_features, f["A"].shape[1], bias=lin.bias is not None)
        with torch.no_grad():
            m.scale_pre.copy_(f["scale_pre"].float())
            m.scale_post.copy_(f["scale_post"].float())
            m.U.copy_(torch.where(f["A"] >= 0, 1, -1).to(torch.int8))
            m.V.copy_(torch.where(f["B"] >= 0, 1, -1).to(torch.int8))
            if lin.bias is not None:
                m.bias.copy_(lin.bias.detach().float())
        if train:
            m.U_lat = nn.Parameter(f["A_lat"].float().clone())
            m.V_lat = nn.Parameter(f["B_lat"].float().clone())
        return m

    def finalize(self):
        with torch.no_grad():
            if self.U_lat is not None:
                self.U.copy_(torch.where(self.U_lat >= 0, 1, -1).to(torch.int8))
                self.V.copy_(torch.where(self.V_lat >= 0, 1, -1).to(torch.int8))
        self.U_lat = None
        self.V_lat = None
        self._fc = None

    def invalidate(self):
        self._fc = None

    def _binaries(self, dt: torch.dtype):
        if self.U_lat is not None:
            return _ste(self.U_lat).to(dt), _ste(self.V_lat).to(dt)
        if not self.cache_float:
            return self.U.to(dt), self.V.to(dt)
        if self._fc is None or self._fc[0] != dt:
            self._fc = (dt, self.U.to(dt), self.V.to(dt))
        return self._fc[1], self._fc[2]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype if x.is_floating_point() else torch.float32
        U, V = self._binaries(dt)
        y = F.linear(x * self.scale_pre.to(dt), V)
        y = F.linear(y, U) * self.scale_post.to(dt)
        if self.bias is not None:
            y = y + self.bias.to(dt)
        return y

    def bits_per_weight(self) -> float:
        n = self.in_features * self.out_features
        return (self.rank * (self.in_features + self.out_features) + 16 * (self.in_features + self.out_features)) / n

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}, rank={self.rank}, bpw={self.bits_per_weight():.3f}"


def _set_child(root: nn.Module, name: str, new: nn.Module):
    parent = root.get_submodule(name.rsplit(".", 1)[0]) if "." in name else root
    setattr(parent, name.rsplit(".", 1)[-1], new)


def block_linears(block: nn.Module, min_dim: int = 32) -> list[tuple[str, nn.Linear]]:
    """Every nn.Linear in a block except routers/gates of mixture-of-experts (kept in full precision)."""
    out = []
    for n, m in block.named_modules():
        if type(m) is nn.Linear and min(m.in_features, m.out_features) >= min_dim and "router" not in n and not n.endswith(".gate"):
            out.append((n, m))
    return out


# ── calibration ──────────────────────────────────────────────────────────────

_FALLBACK_TEXT = (
    "The history of the city begins with a small settlement on the river. Over the centuries, merchants and craftsmen "
    "built houses, bridges and markets, and the town grew into a regional centre of trade. In the nineteenth century "
    "railways connected it to the capital, factories opened along the water, and new districts spread across the hills. "
    "Today the old quarter keeps its narrow streets and churches, while the university and museums attract visitors "
    "from many countries. The climate is mild, with warm summers and rainy autumns, and the surrounding valleys are "
    "known for orchards, vineyards and forests."
)


def calibration_windows(tok, n: int, n_eval: int, seqlen: int, dataset: str = "wikitext", seed: int = 0,
                        token: str | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """`n` random calibration windows and `n_eval` disjoint held-out windows of `seqlen` tokens, drawn from
    WikiText-2 (default; the reference calibration set), any Hub text dataset, or pasted text."""
    texts: list[str] = []
    ds_id = (dataset or "wikitext").strip()
    if "\n" in ds_id or " " in ds_id or len(ds_id) > 120:
        texts = [ds_id]
    else:
        try:
            from datasets import load_dataset

            if ds_id.lower() in ("wikitext", "wikitext2", "wikitext-2"):
                it = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train", streaming=True)
            else:
                it = load_dataset(ds_id, split="train", streaming=True, token=token)
            total = 0
            for row in it:
                t = row.get("text") or next((v for v in row.values() if isinstance(v, str)), "")
                if t and t.strip():
                    texts.append(t)
                    total += len(t)
                if total > (n + n_eval) * seqlen * 6:
                    break
        except Exception as e:
            log_space("NANOQ", f"Calibration dataset `{ds_id}` unavailable ({type(e).__name__}); using built-in text.")
    if not texts:
        texts = [_FALLBACK_TEXT] * 8
    ids = tok("\n\n".join(texts), return_tensors="pt", add_special_tokens=False).input_ids[0]
    need = (n + n_eval + 2) * (seqlen + 1)
    if ids.numel() < need:
        ids = ids.repeat(math.ceil(need / max(1, ids.numel())))
    cut = int(ids.numel() * n / (n + n_eval))
    rng = random.Random(seed)

    def draw(lo, hi, k):
        hi = max(lo + seqlen + 1, hi)
        return torch.stack([ids[s: s + seqlen] for s in (rng.randint(lo, hi - seqlen - 1) for _ in range(k))])

    return draw(0, cut, n), draw(cut, ids.numel(), max(1, n_eval))


def _forward(m: nn.Module, ids: torch.Tensor):
    try:
        out = m(input_ids=ids, use_cache=False)
    except TypeError:
        out = m(input_ids=ids)
    return out.logits if hasattr(out, "logits") else out[0]


def collect_importance(model: nn.Module, windows: torch.Tensor, names: list[str], shrink: float = 0.4) -> dict[str, dict[str, torch.Tensor]]:
    """Online robust-clipped E[x²] (inputs) and E[g²] (output gradients) per linear, then shrinkage to the mean."""
    m = unwrap(model)
    mods = dict(m.named_modules())
    stats: dict[str, dict[str, torch.Tensor]] = {"i": {}, "o": {}}
    gmax: dict[tuple[str, str], torch.Tensor] = {}
    hs = []

    def upd(key, name, x):
        x = x.detach().flatten(0, -2).float()
        if key == "o":
            x = x * GRAD_SCALE
        norms = x.norm(dim=1, keepdim=True)
        k = max(1, int(norms.numel() * (1 - PERCENTILE)))
        tau = torch.topk(norms.reshape(-1), k).values[-1]
        g = gmax.get((key, name))
        if g is None:
            g = tau
        elif tau > g:
            stats[key][name].mul_((tau / (g + 1e-8)) ** 2)
            g = tau
        gmax[(key, name)] = g
        u = (x * torch.clamp(g / (norms + 1e-8), max=1.0)).square().mean(0)
        if key == "o":
            u = u / GRAD_SCALE
        stats[key][name].add_(u)

    for n in names:
        mod = mods[n]
        stats["i"][n] = torch.zeros(mod.in_features)
        stats["o"][n] = torch.zeros(mod.out_features)
        hs.append(mod.register_forward_hook(lambda md, a, o, n=n: upd("i", n, a[0])))
        hs.append(mod.register_full_backward_hook(lambda md, gi, go, n=n: upd("o", n, go[0])))
    try:
        emb = m.get_input_embeddings()
    except Exception:
        emb = None
    if emb is not None:
        hs.append(emb.register_forward_hook(lambda md, a, o: o.requires_grad_(True)))
    was = m.training
    m.train()
    try:
        for w in windows:
            ids = w.unsqueeze(0)
            logits = _forward(m, ids)
            F.cross_entropy(logits[0, :-1].float(), ids[0, 1:]).backward()
    finally:
        for h in hs:
            h.remove()
        m.train(was)
        m.zero_grad(set_to_none=True)
    for key in ("i", "o"):
        for t in stats[key].values():
            if 0.0 < shrink < 1.0 and t.numel():
                t.mul_(1.0 - shrink).add_(t.mean() * shrink)
    return stats


# ── block reconstruction ─────────────────────────────────────────────────────

def _cache_block_inputs(model: nn.Module, windows: torch.Tensor) -> tuple[torch.Tensor, dict[str, Any]]:
    sites = locate(model)
    store: dict[str, Any] = {"x": [], "kw": None}

    def pre(mod, args, kwargs):
        h = args[0] if args else kwargs.get("hidden_states")
        store["x"].append(h.detach())
        if store["kw"] is None:
            store["kw"] = {k: v for k, v in kwargs.items() if k != "hidden_states"}
        raise StopForward()

    h = sites.blocks[0].register_forward_pre_hook(pre, with_kwargs=True)
    m = unwrap(model)
    try:
        with torch.no_grad():
            for w in windows:
                try:
                    _forward(m, w.unsqueeze(0))
                except StopForward:
                    pass
    finally:
        h.remove()
    kw = store["kw"] or {}
    for k in ("past_key_value", "past_key_values", "layer_past"):
        if k in kw:
            kw[k] = None
    if "use_cache" in kw:
        kw["use_cache"] = False
    return torch.cat(store["x"], 0), kw


def _block_out(block, x, kw):
    o = block(x, **kw)
    return o[0] if isinstance(o, (tuple, list)) else o


@torch.no_grad()
def _run_block(block, x, kw):
    return torch.cat([_block_out(block, x[i: i + 1], kw) for i in range(x.shape[0])], 0)


def _tune(block, params, x_in, target, importance, kw, epochs, lr, bs):
    """AdamW + cosine schedule (η_min = 1e-4·η) on Σ importance ⊙ (block(x) − target)², batch accumulation."""
    params = [p for p in params if p is not None]
    if epochs <= 0 or not params:
        return float("nan")
    for p in params:
        p.requires_grad_(True)
    n = x_in.shape[0]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, math.ceil(n / bs) * epochs), eta_min=1e-4 * lr)
    imp = importance.float()
    tot = 0.0
    with torch.enable_grad():
        for _ in range(int(epochs)):
            tot = 0.0
            for i, idx in enumerate(torch.randperm(n).tolist()):
                y = _block_out(block, x_in[idx: idx + 1], kw)
                loss = ((y.float() - target[idx: idx + 1].float()).square() * imp).sum()
                (loss / bs).backward()
                if (i + 1) % bs == 0 or i + 1 == n:
                    opt.step()
                    sch.step()
                    opt.zero_grad(set_to_none=True)
                tot += float(loss.detach())
    for p in params:
        p.requires_grad_(False)
    return tot / max(1, target.numel())


@torch.no_grad()
def perplexity(model: nn.Module, windows: torch.Tensor) -> float:
    m = unwrap(model)
    nll, n = 0.0, 0
    for w in windows:
        ids = w.unsqueeze(0)
        logits = _forward(m, ids)
        nll += float(F.cross_entropy(logits[0, :-1].float(), ids[0, 1:], reduction="sum"))
        n += ids.shape[1] - 1
    return math.exp(nll / max(1, n))


def _down_importance(stats, prefix, lin, d):
    for n, mm in lin:
        if mm.out_features == d and any(k in n for k in ("down_proj", "fc2", "dense_4h_to_h", "c_proj", "w2", "out_proj")):
            v = stats["o"].get(prefix + n)
            if v is not None:
                return v / v.mean().clamp_min(1e-30)
    return torch.ones(d)


def nanoquant_compress(model: nn.Module, tok, bits: float = 1.0, n_calib: int = 16, seqlen: int = 256,
                       dataset: str = "wikitext", admm_iters: int = 100, nonfact_epochs: int = 1,
                       fact_epochs: int = 1, kd_epochs: int = 0, lr: float = 1e-4, kd_lr: float = 1e-4,
                       schedule: str = "per-block", shrink: float = 0.4, sched: str = "linear", reg: float = 3e-2,
                       batch_size: int = 4, seed: int = 0, progress: Callable[[str], None] | None = None,
                       token: str | None = None) -> dict[str, Any]:
    """Quantize `model` in place to NanoQuant binary factors and return a report (ranks, bpw, ppl before/after).
    Reference defaults (GPU): 128×2048 calibration tokens, ADMM 400 iterations, 8 epochs at η = 1e-5 per stage."""
    say = progress or (lambda s: None)
    t0 = time.time()
    torch.manual_seed(seed)
    random.seed(seed)
    m = unwrap(model)
    m.float()
    m.eval()
    prev_cache = getattr(getattr(m, "config", None), "use_cache", None)
    if prev_cache is not None:
        m.config.use_cache = False
    for p in m.parameters():
        p.requires_grad_(False)
    sites = locate(model)
    calib, held = calibration_windows(tok, n_calib, 4, seqlen, dataset, seed, token)
    ppl0 = perplexity(model, held)
    say(f"[{time.time() - t0:6.1f}s] calibration {n_calib}×{seqlen} tok · held-out {held.shape[0]}×{seqlen} tok · ppl (fp32) {ppl0:.2f}")
    prefix_of = lambda bi: f"{sites.path}.{bi}."  # noqa: E731
    names = [prefix_of(bi) + n for bi, blk in enumerate(sites.blocks) for n, _ in block_linears(blk)]
    if not names:
        raise RuntimeError("No linear layers found inside the model's blocks.")
    stats = collect_importance(model, calib, names, shrink)
    say(f"[{time.time() - t0:6.1f}s] importance E[x²], E[g²] collected for {len(names)} linears")
    teacher = _teacher_hidden(model, calib) if kd_epochs > 0 else None
    x_fp, kw = _cache_block_inputs(model, calib)
    x_q = x_fp.clone()
    ranks: dict[str, int] = {}
    bpw_num = bpw_den = 0.0
    per_linear = str(schedule).startswith("per-linear")
    for bi, blk in enumerate(sites.blocks):
        pre = prefix_of(bi)
        target = _run_block(blk, x_fp, kw)
        lin = block_linears(blk)
        importance = _down_importance(stats, pre, lin, target.shape[-1])
        new_mods: list[NanoQuantLinear] = []

        def factorise(n, mm):
            r = bits_to_rank(mm.in_features, mm.out_features, bits)
            f = admm_factorize(mm.weight.detach(), stats["i"][pre + n], stats["o"][pre + n], r, iters=int(admm_iters), reg=reg, sched=sched)
            nq = NanoQuantLinear.from_factors(mm, f, train=fact_epochs > 0)
            _set_child(blk, n, nq)
            ranks[pre + n] = r
            new_mods.append(nq)
            return nq

        def fp_weights():
            return [mm.weight for mm in blk.modules() if type(mm) is nn.Linear] + \
                   [mm.bias for mm in blk.modules() if type(mm) is nn.Linear and mm.bias is not None]

        def fact_params(mods):
            return [p for nq in mods for p in (nq.U_lat, nq.V_lat, nq.scale_pre, nq.scale_post, nq.bias)]

        loss = float("nan")
        if per_linear:
            for n, mm in lin:
                _tune(blk, fp_weights(), x_q, target, importance, kw, nonfact_epochs, lr, batch_size)
                nq = factorise(n, mm)
                loss = _tune(blk, fact_params([nq]), x_q, target, importance, kw, fact_epochs, lr, max(1, batch_size // 4))
                nq.finalize()
        else:
            _tune(blk, fp_weights(), x_q, target, importance, kw, nonfact_epochs, lr, batch_size)
            for n, mm in lin:
                factorise(n, mm)
            loss = _tune(blk, fact_params(new_mods), x_q, target, importance, kw, fact_epochs, lr, max(1, batch_size // 4))
            for nq in new_mods:
                nq.finalize()
        for nq in new_mods:
            for p in nq.parameters():
                p.requires_grad_(False)
            bpw_num += nq.bits_per_weight() * nq.in_features * nq.out_features
            bpw_den += nq.in_features * nq.out_features
        x_q = _run_block(blk, x_q, kw)
        err = float((x_q - target).square().mean() / target.square().mean().clamp_min(1e-12))
        x_fp = target
        rk = sorted({ranks[pre + n] for n, _ in lin})
        say(f"[{time.time() - t0:6.1f}s] block {bi + 1}/{sites.n_layers} · {len(new_mods)} linears → ±1 factors "
            f"(rank {rk[0]}{'–' + str(rk[-1]) if len(rk) > 1 else ''}) · rel. output error {err:.4f}"
            + (f" · tuned loss {loss:.3e}" if loss == loss else ""))
        release_process_ram()
    del x_fp, x_q
    if teacher is not None:
        _kd_scales(model, calib, teacher, kd_epochs, kd_lr, say, t0)
    ppl1 = perplexity(model, held)
    bpw = bpw_num / max(1.0, bpw_den)
    say(f"[{time.time() - t0:6.1f}s] ✓ NanoQuant · {bpw:.3f} bits/weight in {len(ranks)} linears · held-out ppl {ppl0:.2f} → {ppl1:.2f}")
    if prev_cache is not None:
        m.config.use_cache = prev_cache
    m.bistro_nanoquant = {"bits": float(bits), "bpw": bpw, "ppl_fp": ppl0, "ppl_nq": ppl1, "n_linear": len(ranks),
                          "admm_iters": int(admm_iters), "n_calib": int(n_calib), "seqlen": int(seqlen),
                          "schedule": "per-linear" if per_linear else "per-block", "nonfact_epochs": int(nonfact_epochs),
                          "fact_epochs": int(fact_epochs), "kd_epochs": int(kd_epochs), "lr": float(lr),
                          "calibration": dataset if len(str(dataset)) < 120 else "pasted text",
                          "seconds": round(time.time() - t0, 1)}
    return m.bistro_nanoquant


# ── global knowledge distillation of the scales (reference `compress_model_recon`) ──

def _final_logits(m: nn.Module, unembed: nn.Module, h: torch.Tensor) -> torch.Tensor:
    z = unembed(h)
    cap = getattr(getattr(m, "config", None), "final_logit_softcapping", None)
    if cap:
        z = torch.tanh(z / cap) * cap
    return z


@torch.no_grad()
def _teacher_hidden(model: nn.Module, calib: torch.Tensor) -> list[torch.Tensor] | None:
    """Full-precision inputs of the unembedding; teacher logits are recomputed from them on the fly
    (the unembedding stays in full precision), which avoids caching [N, T, vocab] logits in RAM."""
    m = unwrap(model)
    un = locate(model).unembed
    if un is None:
        return None
    store: list[torch.Tensor] = []
    h = un.register_forward_hook(lambda md, a, o: store.append(a[0].detach().clone()))
    try:
        for w in calib:
            _forward(m, w.unsqueeze(0))
    finally:
        h.remove()
    return store if len(store) == calib.shape[0] else None


def _kd_scales(model, calib, teacher, epochs, lr, say, t0):
    m = unwrap(model)
    un = locate(model).unembed
    scales = [p for mod in m.modules() if isinstance(mod, NanoQuantLinear) for p in (mod.scale_pre, mod.scale_post)]
    for p in scales:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(scales, lr=lr, weight_decay=0.0)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * calib.shape[0]))
    with torch.enable_grad():
        for ep in range(int(epochs)):
            tot = 0.0
            for i in torch.randperm(calib.shape[0]).tolist():
                ids = calib[i].unsqueeze(0)
                s = _forward(m, ids).float()
                with torch.no_grad():
                    t = _final_logits(m, un, teacher[i]).float()
                loss = -(F.softmax(t, -1) * F.log_softmax(s, -1)).sum(-1).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sch.step()
                tot += float(loss.detach())
            say(f"[{time.time() - t0:6.1f}s] KD epoch {ep + 1}/{epochs} · cross-entropy to teacher {tot / calib.shape[0]:.4f}")
    for p in scales:
        p.requires_grad_(False)
    for mod in m.modules():
        if isinstance(mod, NanoQuantLinear):
            mod.invalidate()


# ── persistence ──────────────────────────────────────────────────────────────

_BITW = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.uint8)


def pack_signs(t: torch.Tensor) -> torch.Tensor:
    b = (t.reshape(-1) > 0).to(torch.uint8)
    pad = (-b.numel()) % 8
    if pad:
        b = torch.cat([b, torch.zeros(pad, dtype=torch.uint8)])
    return (b.view(-1, 8) * _BITW).sum(1).to(torch.uint8)


def unpack_signs(p: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    n = 1
    for s in shape:
        n *= int(s)
    bits = ((p.unsqueeze(1) & _BITW) > 0).reshape(-1)[:n]
    return torch.where(bits, 1, -1).to(torch.int8).view(*shape)


def is_nanoquant(model: nn.Module) -> bool:
    return any(isinstance(x, NanoQuantLinear) for x in unwrap(model).modules())


def save_nanoquant(model: nn.Module, save_dir: str, base_repo: str = "", float_dtype: torch.dtype = torch.bfloat16) -> str:
    """model.safetensors: packed signs + fp16 scales per NanoQuant linear, other tensors in `float_dtype`."""
    from safetensors.torch import save_file

    m = unwrap(model)
    os.makedirs(save_dir, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    layers: dict[str, dict[str, Any]] = {}
    for name, mod in m.named_modules():
        if isinstance(mod, NanoQuantLinear):
            tensors[f"{name}.U_bits"] = pack_signs(mod.U)
            tensors[f"{name}.V_bits"] = pack_signs(mod.V)
            tensors[f"{name}.scale_pre"] = mod.scale_pre.detach().to(torch.float16).contiguous()
            tensors[f"{name}.scale_post"] = mod.scale_post.detach().to(torch.float16).contiguous()
            if mod.bias is not None:
                tensors[f"{name}.bias"] = mod.bias.detach().to(float_dtype).contiguous()
            layers[name] = {"in": mod.in_features, "out": mod.out_features, "rank": mod.rank, "bias": mod.bias is not None}
    for name, p in list(m.named_parameters()) + list(m.named_buffers()):
        owner = name.rsplit(".", 1)[0]
        if owner in layers or name in tensors:
            continue
        t = p.detach().cpu()
        tensors[name] = (t.to(float_dtype) if t.is_floating_point() else t).contiguous().clone()
    save_file(tensors, os.path.join(save_dir, "model.safetensors"), metadata={"format": "pt", "bistro_quant": "nanoquant"})
    meta = dict(getattr(m, "bistro_nanoquant", {}) or {})
    meta.update({"scheme": "nanoquant", "format": "nanoquant-safetensors", "base_model": base_repo, "layers": layers})
    with open(os.path.join(save_dir, "bistro_quant.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return "nanoquant-safetensors"


def load_nanoquant(repo_id: str, token: str | None, fetch: Callable[[str, str, Any], str]) -> nn.Module:
    """Rebuild the architecture from its config, swap in NanoQuantLinear modules, and load packed weights."""
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM

    from .arch_bridge import load_config_with_fallbacks

    meta = json.load(open(fetch(repo_id, "bistro_quant.json", token), encoding="utf-8"))
    cfg, trc = load_config_with_fallbacks(repo_id, token)
    try:
        from transformers.modeling_utils import no_init_weights
        ctx = no_init_weights()
    except Exception:
        ctx = torch.no_grad()
    with ctx:
        try:
            model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=trc, dtype=torch.float32)
        except TypeError:
            model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=trc, torch_dtype=torch.float32)
    for name, spec in meta.get("layers", {}).items():
        _set_child(model, name, NanoQuantLinear(spec["in"], spec["out"], spec["rank"], bias=bool(spec.get("bias"))))
    sd = load_file(fetch(repo_id, "model.safetensors", token))
    mods = dict(model.named_modules())
    for name in meta.get("layers", {}):
        mod = mods[name]
        mod.U.copy_(unpack_signs(sd.pop(f"{name}.U_bits"), (mod.out_features, mod.rank)))
        mod.V.copy_(unpack_signs(sd.pop(f"{name}.V_bits"), (mod.rank, mod.in_features)))
    targets = {**dict(model.named_parameters()), **dict(model.named_buffers())}
    missing = 0
    with torch.no_grad():
        for k, v in sd.items():
            t = targets.get(k)
            if t is not None and t.shape == v.shape:
                t.copy_(v.to(t.dtype))
            else:
                missing += 1
    if missing:
        log_space("NANOQ", f"{missing} stored tensors had no matching parameter (ignored).")
    try:
        model.tie_weights()
    except Exception:
        pass
    model.bistro_nanoquant = {k: meta.get(k) for k in ("bits", "bpw", "ppl_fp", "ppl_nq", "admm_iters", "schedule", "base_model")}
    model.eval()
    return model
