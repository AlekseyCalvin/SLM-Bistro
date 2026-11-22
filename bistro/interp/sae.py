"""Universal sparse autoencoder: one module for ReLU, JumpReLU, TopK, BatchTopK, Matryoshka and gated SAEs,
with loaders for the SAELens, dictionary_learning, EleutherAI sparsify, Gemma-Scope, Qwen-Scope layouts and any
other checkpoint whose tensors can be oriented from their shapes.

Conventions follow SAELens: `W_enc [d_in, d_sae]`, `W_dec [d_sae, d_in]`, and
    f(x) = σ((x·s − b_dec·[apply_b_dec]) W_enc + b_enc),   x̂ = (f W_dec + b_dec) / s
with σ the architecture's activation (ReLU; JumpReLU z·H(z−θ); TopK; BatchTopK, served with its estimated
threshold θ as a JumpReLU, as in Bussmann et al. 2024) and s an optional input scale."""
from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

ARCHS = ("relu", "jumprelu", "topk", "batchtopk", "matryoshka", "gated")


@dataclass
class SAEConfig:
    d_in: int
    d_sae: int
    architecture: str = "relu"
    k: int = 0
    hook_site: str = "resid_post"
    hook_layer: int = 0
    hook_name: str = ""
    model_name: str = ""
    apply_b_dec_to_input: bool = True
    input_scale: float = 1.0
    normalize_activations: str = "none"
    group_sizes: list[int] = field(default_factory=list)
    source: str = ""
    sae_id: str = ""
    dtype: str = "float32"
    context_size: int = 0
    dataset: str = ""
    notes: str = ""
    rescale_acts_by_decoder_norm: bool = False
    b_dec_explicit: bool = True

    def to_saelens(self) -> dict[str, Any]:
        """SAELens-style `cfg.json` (readable by `sae_lens.SAE.load_from_disk`)."""
        arch = {"matryoshka": "jumprelu", "batchtopk": "jumprelu"}.get(self.architecture, self.architecture)
        out = {
            "architecture": arch if arch in ("standard", "gated", "jumprelu", "topk") else ("standard" if arch == "relu" else arch),
            "d_in": self.d_in,
            "d_sae": self.d_sae,
            "dtype": self.dtype,
            "device": "cpu",
            "apply_b_dec_to_input": self.apply_b_dec_to_input,
            "normalize_activations": self.normalize_activations,
            "metadata": {
                "model_name": self.model_name,
                "hook_name": self.hook_name or f"blocks.{self.hook_layer}.hook_{self.hook_site}",
                "hook_layer": self.hook_layer,
                "context_size": self.context_size,
                "dataset_path": self.dataset,
                "bistro_architecture": self.architecture,
                "bistro_input_scale": self.input_scale,
                "bistro_group_sizes": self.group_sizes,
            },
        }
        if self.architecture == "topk":
            out["k"] = self.k
            out["activation_fn_kwargs"] = {"k": self.k}
            out["rescale_acts_by_decoder_norm"] = self.rescale_acts_by_decoder_norm
        return out


class SAE(nn.Module):
    def __init__(self, cfg: SAEConfig):
        super().__init__()
        self.cfg = cfg
        d, m = cfg.d_in, cfg.d_sae
        self.W_enc = nn.Parameter(torch.zeros(d, m))
        self.b_enc = nn.Parameter(torch.zeros(m))
        self.W_dec = nn.Parameter(torch.zeros(m, d))
        self.b_dec = nn.Parameter(torch.zeros(d))
        self.register_buffer("threshold", torch.zeros(m))
        if cfg.architecture == "gated":
            self.b_gate = nn.Parameter(torch.zeros(m))
            self.r_mag = nn.Parameter(torch.zeros(m))
            self.b_mag = nn.Parameter(torch.zeros(m))

    # ── math ────────────────────────────────────────────────────────────────
    def pre_acts(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.W_enc.dtype) * self.cfg.input_scale
        if self.cfg.apply_b_dec_to_input:
            x = x - self.b_dec
        return x @ self.W_enc + self.b_enc

    def activate(self, pre: torch.Tensor, batch_topk: bool = False) -> torch.Tensor:
        a = self.cfg.architecture
        if a == "relu":
            return F.relu(pre)
        if a == "gated":
            gate = (pre - self.b_enc + self.b_gate) > 0
            mag = F.relu((pre - self.b_enc) * torch.exp(self.r_mag) + self.b_mag)
            return gate.to(mag.dtype) * mag
        if a == "topk" or (a in ("batchtopk", "matryoshka") and not batch_topk and float(self.threshold.max()) <= 0):
            k = max(1, min(int(self.cfg.k or 32), pre.shape[-1]))
            if self.cfg.rescale_acts_by_decoder_norm:
                # SAELens TopK: latents ranked (and kept) by their decoder-norm-weighted magnitude
                pre = pre * self.W_dec.norm(dim=-1)
            v, i = torch.topk(pre, k, dim=-1)
            return torch.zeros_like(pre).scatter(-1, i, F.relu(v))
        if a in ("batchtopk", "matryoshka") and batch_topk:
            flat = F.relu(pre).reshape(-1, pre.shape[-1])
            k = max(1, int(self.cfg.k or 32)) * flat.shape[0]
            v, i = torch.topk(flat.reshape(-1), min(k, flat.numel()))
            out = torch.zeros_like(flat.reshape(-1)).scatter(0, i, v)
            return out.reshape(pre.shape)
        # jumprelu, and batch-topk / matryoshka at inference (per-latent or shared threshold θ)
        r = F.relu(pre)
        return r * (r > self.threshold)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.activate(self.pre_acts(x))

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        if self.cfg.rescale_acts_by_decoder_norm and self.cfg.architecture == "topk":
            f = f / self.W_dec.norm(dim=-1).clamp_min(1e-12)
        return (f @ self.W_dec + self.b_dec) / max(1e-12, self.cfg.input_scale)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.encode(x)
        return self.decode(f), f

    @torch.no_grad()
    def metrics(self, x: torch.Tensor) -> dict[str, float]:
        """Explained variance (1 − ‖x−x̂‖² / ‖x−x̄‖²), MSE, L0, cosine and relative error on rows of x."""
        x = x.reshape(-1, x.shape[-1]).float()
        xh, f = self(x)
        xh = xh.float()
        err = (x - xh).pow(2).sum(-1)
        var = (x - x.mean(0, keepdim=True)).pow(2).sum(-1)
        return {
            "fve": float(1.0 - err.sum() / var.sum().clamp_min(1e-12)),
            "mse": float(err.mean() / x.shape[-1]),
            "l0": float((f > 0).float().sum(-1).mean()),
            "cos": float(F.cosine_similarity(x, xh, dim=-1).mean()),
            "rel_err": float((err.sqrt() / x.norm(dim=-1).clamp_min(1e-12)).mean()),
        }

    def decoder_unit(self) -> torch.Tensor:
        return F.normalize(self.W_dec.detach().float(), dim=-1)

    def footprint_mb(self) -> float:
        return sum(p.numel() * p.element_size() for p in self.parameters()) / 2 ** 20

    # ── persistence (SAELens layout) ────────────────────────────────────────
    def save(self, out_dir: str) -> str:
        from safetensors.torch import save_file

        os.makedirs(out_dir, exist_ok=True)
        sd = {k: v.detach().contiguous().float() for k, v in self.state_dict().items()}
        save_file(sd, os.path.join(out_dir, "sae_weights.safetensors"))
        cfg = self.cfg.to_saelens()
        with open(os.path.join(out_dir, "cfg.json"), "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
        with open(os.path.join(out_dir, "bistro_sae.json"), "w", encoding="utf-8") as f:
            json.dump(asdict(self.cfg), f, indent=2)
        return out_dir


class StackedSAE(nn.Module):
    """Residual stack: a second SAE encodes what the first leaves unexplained,
        x̂ = SAE₁(x) + SAE₂(x − SAE₁(x)),
    with the two latent sets concatenated (level 1 first). `W_dec` rows are model-space directions per unit latent."""

    def __init__(self, base: SAE, top: SAE):
        super().__init__()
        self.base, self.top = base, top
        self.cfg = replace(base.cfg, d_sae=base.cfg.d_sae + top.cfg.d_sae, architecture="stack", input_scale=1.0,
                           rescale_acts_by_decoder_norm=False, k=(base.cfg.k or 0) + (top.cfg.k or 0),
                           notes=f"residual stack: {base.cfg.architecture} {base.cfg.d_sae} + {top.cfg.architecture} {top.cfg.d_sae}")

    @staticmethod
    def _dirs(sae: SAE) -> torch.Tensor:
        d = sae.W_dec.detach().float()
        if sae.cfg.rescale_acts_by_decoder_norm and sae.cfg.architecture == "topk":
            d = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return d / max(1e-12, float(sae.cfg.input_scale))

    @property
    def W_dec(self) -> torch.Tensor:
        return torch.cat([self._dirs(self.base), self._dirs(self.top)])

    @property
    def b_dec(self) -> torch.Tensor:
        return self.base.b_dec.detach() / max(1e-12, float(self.base.cfg.input_scale))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        f1 = self.base.encode(x)
        r = x.float() - self.base.decode(f1).float()
        return torch.cat([f1, self.top.encode(r)], -1)

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        m1 = self.base.cfg.d_sae
        return self.base.decode(f[..., :m1]) + self.top.decode(f[..., m1:])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.encode(x)
        return self.decode(f), f

    metrics = SAE.metrics

    def decoder_unit(self) -> torch.Tensor:
        return F.normalize(self.W_dec, dim=-1)

    def footprint_mb(self) -> float:
        return self.base.footprint_mb() + self.top.footprint_mb()

    def save(self, out_dir: str) -> str:
        os.makedirs(out_dir, exist_ok=True)
        self.base.save(os.path.join(out_dir, "level_0"))
        self.top.save(os.path.join(out_dir, "level_1"))
        with open(os.path.join(out_dir, "bistro_stack.json"), "w", encoding="utf-8") as f:
            json.dump({"levels": ["level_0", "level_1"], "reconstruction": "SAE_0(x) + SAE_1(x - SAE_0(x))"}, f, indent=2)
        return out_dir


# ── loading ─────────────────────────────────────────────────────────────────

def _flat(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out = {}
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def _cfg_get(cfg: dict[str, Any], *keys, default=None):
    flat = _flat(cfg)
    for k in keys:
        for fk, v in flat.items():
            if fk == k or fk.endswith("." + k):
                if v is not None and v != "":
                    return v
    return default


def _load_tensors(path: str) -> dict[str, torch.Tensor]:
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file

        return load_file(path)
    if path.endswith(".npz"):
        import numpy as np

        z = np.load(path)
        return {k: torch.from_numpy(z[k]) for k in z.files}
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(obj, dict):
        for key in ("state_dict", "model_state_dict", "model", "sae", "ae"):
            if isinstance(obj.get(key), dict):
                obj = obj[key]
                break
    return {k: v for k, v in obj.items() if isinstance(v, torch.Tensor)}


def orient_state(sd: dict[str, torch.Tensor], d_in: int = 0, d_sae: int = 0) -> tuple[dict[str, torch.Tensor], int, int]:
    """Map any SAE state dict onto (W_enc [d_in,d_sae], b_enc, W_dec [d_sae,d_in], b_dec, threshold)."""
    low = {k.lower(): k for k in sd}

    def pick(*pats, ndim=None):
        for p in pats:
            for lk, k in low.items():
                if re.search(p, lk) and (ndim is None or sd[k].ndim == ndim):
                    return sd[k]
        return None

    we = pick(r"(^|\.)w_enc$", r"encoder\.weight$", r"enc(oder)?_?w(eight)?$", r"^w_e$", r"enc.*weight", ndim=2)
    wd = pick(r"(^|\.)w_dec$", r"decoder\.weight$", r"dec(oder)?_?w(eight)?$", r"^w_d$", r"dec.*weight", ndim=2)
    be = pick(r"(^|\.)b_enc$", r"encoder\.bias$", r"enc.*bias", r"^b_e$", ndim=1)
    bd = pick(r"(^|\.)b_dec$", r"decoder\.bias$", r"^bias$", r"decoder_bias", r"pre_bias", r"^b_d$", r"dec.*bias", ndim=1)
    th = pick(r"(^|\.)threshold$", r"log_threshold$", r"thresh", ndim=None)
    if we is None and wd is None:
        raise ValueError(f"No encoder/decoder matrices among tensors {list(sd)[:12]}")
    if wd is None:
        wd = we.T if we.shape[0] != we.shape[1] else we.T
    if we is None:
        we = wd.T
    # Infer d_in / d_sae: the latent dimension is the larger one for overcomplete dictionaries
    if not d_in or not d_sae:
        a, b = we.shape
        if bd is not None and bd.numel() in (a, b):
            d_in = int(bd.numel())
            d_sae = int(b if a == d_in else a)
        else:
            d_in, d_sae = (a, b) if a <= b else (b, a)
    W_enc = we if tuple(we.shape) == (d_in, d_sae) else we.T
    W_dec = wd if tuple(wd.shape) == (d_sae, d_in) else wd.T
    if tuple(W_enc.shape) != (d_in, d_sae) or tuple(W_dec.shape) != (d_sae, d_in):
        raise ValueError(f"Could not orient encoder {tuple(we.shape)} / decoder {tuple(wd.shape)} to d_in={d_in}, d_sae={d_sae}")
    out = {
        "W_enc": W_enc.float().contiguous(),
        "W_dec": W_dec.float().contiguous(),
        "b_enc": (be.float() if be is not None and be.numel() == d_sae else torch.zeros(d_sae)),
        "b_dec": (bd.float() if bd is not None and bd.numel() == d_in else torch.zeros(d_in)),
    }
    if th is not None:
        t = th.float().reshape(-1)
        if any("log_threshold" in k.lower() for k in sd):
            t = t.exp()
        if t.numel() in (1, d_sae) and float(t.max()) > 0:  # dictionary_learning stores θ = −1 until estimated
            out["threshold"] = t.expand(d_sae).clone() if t.numel() == 1 else t
    for extra in ("b_gate", "r_mag", "b_mag"):
        v = pick(rf"(^|\.){extra}$", ndim=1)
        if v is not None:
            out[extra] = v.float()
    return out, d_in, d_sae


def _arch_from_cfg(cfg: dict[str, Any], tensors: dict[str, torch.Tensor]) -> tuple[str, int]:
    flat = _flat(cfg)
    keys = ("bistro_architecture", "architecture", "dict_class", "activation_fn_str", "activation_fn", "activation",
            "sae_type", "model_type", "type", "trainer_class")
    raw = " ".join(str(v).lower() for fk, v in flat.items() if isinstance(v, str) and any(fk == k or fk.endswith("." + k) for k in keys))
    k = _cfg_get(cfg, "k", "top_k", "topk", "activation_fn_kwargs.k", default=0)
    try:
        k = int(k or 0)
    except Exception:
        k = 0
    names = " ".join(tensors).lower()
    if "matryoshka" in raw or _cfg_get(cfg, "group_sizes", default=None):
        return "matryoshka", k
    if "batchtopk" in raw or "batch_topk" in raw or "batch-topk" in raw:
        return "batchtopk", k
    if "jumprelu" in raw or "jump" in raw:
        return "jumprelu", k
    if "gated" in raw:
        return "gated", k
    if "topk" in raw or "top_k" in raw or (k and "threshold" not in names):
        return "topk", k
    if "threshold" in names and not any(w in raw for w in ("standard", "relu", "l1")):
        return ("batchtopk" if k else "jumprelu"), k
    return "relu", k


def build_sae(cfg_raw: dict[str, Any], tensors: dict[str, torch.Tensor], source: str = "", sae_id: str = "") -> SAE:
    d_in = int(_cfg_get(cfg_raw, "d_in", "activation_dim", "d_model", "input_dim", default=0) or 0)
    d_sae = int(_cfg_get(cfg_raw, "d_sae", "dict_size", "num_latents", "n_latents", "d_hidden", "dictionary_size", default=0) or 0)
    if not d_sae and d_in:
        ef = _cfg_get(cfg_raw, "expansion_factor", default=0)
        if ef:
            d_sae = int(float(ef) * d_in)
    st, d_in, d_sae = orient_state(tensors, d_in, d_sae)
    arch, k = _arch_from_cfg(cfg_raw, tensors)
    hook = str(_cfg_get(cfg_raw, "hook_name", "hook_point", "hookpoint", "submodule_name", "hook", "layer_name", default="") or "")
    layer = _cfg_get(cfg_raw, "hook_layer", "layer", "layer_idx", default=None)
    from .hooks import parse_site

    site, lay = parse_site(hook or (f"layers.{layer}" if layer is not None else sae_id))
    if layer is not None:
        try:
            lay = int(layer)
        except Exception:
            pass
    elif not re.search(r"\d", hook) and re.search(r"\d", sae_id or ""):
        site, lay = parse_site(sae_id)
    gs = _cfg_get(cfg_raw, "group_sizes", default=[]) or []
    norm = str(_cfg_get(cfg_raw, "normalize_activations", default="none") or "none")
    scale = float(_cfg_get(cfg_raw, "bistro_input_scale", "input_scale", "activation_scale", default=1.0) or 1.0)
    apply_b = _cfg_get(cfg_raw, "apply_b_dec_to_input", default=None)
    explicit = apply_b is not None
    mt = str(_cfg_get(cfg_raw, "model_type", default="") or "").lower()
    dict_class = str(_cfg_get(cfg_raw, "dict_class", default="") or "")
    if apply_b is None:
        if mt == "topk_sae":
            apply_b, explicit = False, True  # Qwen SAE-Res: f = TopK(ReLU(h W_enc + b_enc)), no b_dec on the input
        elif dict_class == "JumpReluAutoEncoder":
            apply_b, explicit = False, True
        else:
            apply_b = True  # dictionary_learning / OpenAI TopK subtract b_dec; ambiguous cases are calibrated on data
    rescale = bool(_cfg_get(cfg_raw, "rescale_acts_by_decoder_norm", default=False))
    model_name = str(_cfg_get(cfg_raw, "model_name", "lm_name", "model", "base_model", default="") or "")
    cfg = SAEConfig(
        d_in=d_in, d_sae=d_sae, architecture=arch, k=int(k or 0), hook_site=site, hook_layer=int(lay),
        hook_name=hook, model_name=model_name, apply_b_dec_to_input=bool(apply_b), input_scale=scale,
        normalize_activations=norm, group_sizes=[int(g) for g in gs] if isinstance(gs, list) else [],
        source=source, sae_id=sae_id,
        context_size=int(_cfg_get(cfg_raw, "context_size", "ctx_len", default=0) or 0),
        dataset=str(_cfg_get(cfg_raw, "dataset_path", "dataset", default="") or ""),
        rescale_acts_by_decoder_norm=rescale and arch == "topk", b_dec_explicit=bool(explicit),
    )
    sae = SAE(cfg)
    missing = sae.load_state_dict(st, strict=False)
    if arch in ("batchtopk", "matryoshka") and "threshold" not in st:
        # Without a stored θ the SAE runs as per-token TopK (k from the config)
        sae.threshold.zero_()
    sae.eval()
    for p in sae.parameters():
        p.requires_grad_(False)
    sae._load_report = missing
    return sae


def load_local_sae(folder_or_file: str, sae_id: str = "") -> SAE:
    p = folder_or_file
    if os.path.isdir(p) and os.path.isfile(os.path.join(p, "bistro_stack.json")):
        lv = json.load(open(os.path.join(p, "bistro_stack.json"), encoding="utf-8")).get("levels", ["level_0", "level_1"])
        return StackedSAE(load_local_sae(os.path.join(p, lv[0])), load_local_sae(os.path.join(p, lv[1])))
    files = [p] if os.path.isfile(p) else [os.path.join(p, f) for f in os.listdir(p)]
    wfile = None
    for pref in ("sae_weights.safetensors", "sae.safetensors", "ae.safetensors", "model.safetensors", "params.npz", "ae.pt", "sae.pt"):
        for f in files:
            if os.path.basename(f) == pref:
                wfile = f
                break
        if wfile:
            break
    if wfile is None:
        cands = [f for f in files if f.endswith((".safetensors", ".pt", ".pth", ".bin", ".npz")) and "sparsity" not in os.path.basename(f)]
        if not cands:
            raise FileNotFoundError(f"No SAE weights in `{p}`")
        wfile = max(cands, key=os.path.getsize)
    cfg_raw: dict[str, Any] = {}
    folder = os.path.dirname(wfile)
    for name in ("cfg.json", "config.json", "sae_config.json", "hparams.json", "bistro_sae.json"):  # Bistro's own last
        cp = os.path.join(folder, name)
        if os.path.isfile(cp):
            try:
                cfg_raw.update(json.load(open(cp, encoding="utf-8")))
            except Exception:
                pass
    tensors = _load_tensors(wfile)
    return build_sae(cfg_raw, tensors, source=folder_or_file, sae_id=sae_id)


@torch.no_grad()
def calibrate_conventions(sae: SAE, acts: torch.Tensor, margin: float = 0.0) -> str:
    """Pick the input convention a checkpoint's config leaves open (whether b_dec is subtracted before encoding)
    by explained variance on live activations. The choice is fixed only when it wins by more than `margin`.
    Returns a short note, or "" if nothing was ambiguous."""
    if getattr(sae, "base", None) is not None:
        return ""
    if sae.cfg.b_dec_explicit or float(sae.b_dec.abs().max()) == 0.0:
        return ""
    x = acts.reshape(-1, acts.shape[-1])[:4096].float()
    scores = {}
    for flag in (True, False):
        sae.cfg.apply_b_dec_to_input = flag
        scores[flag] = sae.metrics(x)["fve"]
    best = max(scores, key=scores.get)
    sae.cfg.apply_b_dec_to_input = best
    decided = abs(scores[True] - scores[False]) > margin
    sae.cfg.b_dec_explicit = decided
    return (f"apply_b_dec_to_input={best} {'chosen' if decided else 'provisional'} by FVE "
            f"({scores[True]:.3f} with vs {scores[False]:.3f} without)")
