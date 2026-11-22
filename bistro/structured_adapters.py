"""Structured PEFT adapters for the Atelier (CPU-native, safetensors, model-class agnostic).

GPart — End-to-End Isometric Fine-Tuning via Global Parameter Partitioning (Mandica et al., 2026, arXiv 2605.14841):
    one trainable vector θ ∈ ℝᵈ mapped into every adapted weight by a single seeded global partition P,
        ΔW = P θ,   P[p, g(p)] = 1/√n_g   (isometric: Pᵀ P = I_d),
    g(p) the group of global parameter position p: SplitMix64(p + seed) mod d (the paper code's `stateless`
    assignment, bit-identical), or the `signed_magnitude` grouping by sign and |W| of the pretrained weights.
    Stored state: θ and the seed. Group ids are cached per layer as int32 for CPU speed.

GAWS — Grouped Adaptive Weight Sharing (Alsuradi et al., ACL Findings 2026):
    GAWS:   ΔW = I_s ⊗ G,  G ∈ ℝ^{(d_out/s) × (d_in/s)} shared by all s diagonal blocks
    GAWS-D: ΔW = D ⊗ I_m,  D ∈ ℝ^{s_out × s_in}, m = d_in/s_in = d_out/s_out
    both evaluated by reshaping x into s groups (no ΔW is ever materialised), optional diagonal gain.

Checkpoints: `bistro_adapter.safetensors` + `bistro_adapter.json`; `merge_structured()` folds ΔW into the base
weights for a plain model (exportable as a standard safetensors checkpoint)."""
from __future__ import annotations

import json
import math
import os
import re
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

ADAPTER_FILE = "bistro_adapter.safetensors"
ADAPTER_CFG = "bistro_adapter.json"

# ── GPart group assignment (SplitMix64, identical to the reference `generate_implicit_group_ids`) ──
_GAMMA = -7046029254386353131
_MIX1 = -4658895280553007687
_MIX2 = -7723592293110705685
_U64 = 1 << 64
_I64_MAX = (1 << 63) - 1


def _lsr(v: torch.Tensor, s: int) -> torch.Tensor:
    return (v >> s) & ((1 << (64 - s)) - 1)


def splitmix_group_ids(start: int, numel: int, d: int, seed: int, chunk: int = 1 << 21) -> torch.Tensor:
    """Group id of every global position in [start, start+numel): SplitMix64(pos + seed) mod d (unsigned)."""
    s = int(seed) % _U64
    if s > _I64_MAX:
        s -= _U64
    out = torch.empty(numel, dtype=torch.int32)
    corr = pow(2, 64, d)
    for a in range(0, numel, chunk):
        b = min(numel, a + chunk)
        v = torch.arange(start + a, start + b, dtype=torch.int64) + s + _GAMMA
        v = (v ^ _lsr(v, 30)) * _MIX1
        v = (v ^ _lsr(v, 27)) * _MIX2
        v = v ^ _lsr(v, 31)
        g = torch.remainder(v, d)
        if corr:
            g = torch.where(v < 0, torch.remainder(g + corr, d), g)
        out[a:b] = g.to(torch.int32)
    return out


def _signed_magnitude_ids(values: torch.Tensor, d: int) -> torch.Tensor:
    """Reference `signed_magnitude` grouping: split by sign, sort each pool by |w|, equal-count bins."""
    n = values.numel()
    neg = torch.nonzero(values < 0, as_tuple=True)[0]
    pos = torch.nonzero(values >= 0, as_tuple=True)[0]
    out = torch.empty(n, dtype=torch.int32)
    if d == 1:
        return out.zero_()

    def split(idx, k, offset):
        order = idx[torch.argsort(values[idx].abs())]
        bins = torch.div(torch.arange(order.numel()) * k, max(1, order.numel()), rounding_mode="floor")
        out[order] = (bins + offset).to(torch.int32)

    if neg.numel() == 0 or pos.numel() == 0:
        split(torch.arange(n), d, 0)
        return out
    k_neg = min(max(1, round(d * neg.numel() / n)), d - 1)
    split(neg, k_neg, 0)
    split(pos, d - k_neg, k_neg)
    return out


def _is_linear(m: nn.Module) -> bool:
    return isinstance(m, nn.Linear) or type(m).__name__ == "Conv1D"


def _in_out(m: nn.Module) -> tuple[int, int, bool]:
    """(in_features, out_features, fan_in_fan_out) for nn.Linear and GPT-2 Conv1D."""
    if isinstance(m, nn.Linear):
        return m.in_features, m.out_features, False
    w = m.weight
    return int(w.shape[0]), int(w.shape[1]), True


class GPartState(nn.Module):
    """Owns θ and the per-group isometric scales shared by every GPart layer."""

    def __init__(self, d: int, init_bound: float = 0.0):
        super().__init__()
        self.theta = nn.Parameter(torch.zeros(int(d)))
        if init_bound:
            nn.init.uniform_(self.theta, -float(init_bound), float(init_bound))
        self.register_buffer("scales", torch.ones(int(d)), persistent=False)


class GPartLinear(nn.Module):
    def __init__(self, base: nn.Module, state: GPartState, offset: int, ids: torch.Tensor):
        super().__init__()
        self.base = base
        self.gpart_state = [state]  # list: not registered as a submodule (θ belongs to the model-level state)
        self.offset = int(offset)
        self.register_buffer("gids", ids.to(torch.int32), persistent=False)
        self.d_in, self.d_out, self.fan_in_fan_out = _in_out(base)
        self.merged = False
        self._w_cache: tuple[int, torch.Tensor] | None = None

    def delta(self) -> torch.Tensor:
        st = self.gpart_state[0]
        w = (st.theta * st.scales.to(st.theta.dtype)).index_select(0, self.gids.long())
        w = w.view(self.d_out, self.d_in) if not self.fan_in_fan_out else w.view(self.d_in, self.d_out)
        return w

    def forward(self, x, *a, **k):
        if self.merged:
            return self.base(x, *a, **k)
        # W + ΔW in float32: a bf16 sum would round small updates away (|ΔW| ≪ |W|)
        if not self.training and not torch.is_grad_enabled():
            ver = self.gpart_state[0].theta._version
            if self._w_cache is None or self._w_cache[0] != ver:
                self._w_cache = (ver, self.base.weight.float() + self.delta().float())
            w = self._w_cache[1]
        else:
            self._w_cache = None
            w = self.base.weight.float() + self.delta().float()
        b = self.base.bias.float() if self.base.bias is not None else None
        xf = x.float()
        if self.fan_in_fan_out:
            y = xf.reshape(-1, xf.shape[-1]) @ w
            if b is not None:
                y = y + b
            y = y.view(*x.shape[:-1], self.d_out)
        else:
            y = F.linear(xf, w, b)
        return y.to(x.dtype)


class GAWSLinear(nn.Module):
    def __init__(self, base: nn.Module, splits: int, variant: str = "gaws", init: str = "zero", diag: bool = False):
        super().__init__()
        self.base = base
        self.d_in, self.d_out, self.fan_in_fan_out = _in_out(base)
        s = int(splits)
        if self.d_in % s or self.d_out % s:
            raise ValueError(f"GAWS splits={s} must divide in={self.d_in} and out={self.d_out}")
        self.s, self.variant, self.use_diag = s, variant, bool(diag)
        dt = torch.float32  # adapter weights stay float32 (as PEFT's autocast_adapter_dtype does for LoRA)
        if variant == "gaws_d":
            if self.d_in // s != self.d_out // s:
                raise ValueError("GAWS-D needs equal split widths (d_in/s = d_out/s)")
            self.G = nn.Parameter(torch.zeros(s, s, dtype=dt))           # D ∈ ℝ^{s_out × s_in}
            self.diag = nn.Parameter(torch.zeros(1, s, dtype=dt)) if diag else None
        else:
            self.G = nn.Parameter(torch.zeros(self.d_out // s, self.d_in // s, dtype=dt))
            self.diag = nn.Parameter(torch.zeros(1, self.d_in // s, dtype=dt)) if diag else None
        if init == "kaiming":
            nn.init.kaiming_uniform_(self.G, a=math.sqrt(5))
        elif init == "none":
            nn.init.normal_(self.G, std=0.02)
        if self.diag is not None:
            nn.init.kaiming_uniform_(self.diag, a=math.sqrt(5))
        self.merged = False

    def _gain(self) -> torch.Tensor:
        return self.G * self.diag if self.diag is not None else self.G

    def adapter_out(self, x: torch.Tensor) -> torch.Tensor:
        g = self._gain()
        xs = x.float().reshape(*x.shape[:-1], self.s, self.d_in // self.s)
        if self.variant == "gaws_d":
            y = torch.matmul(g, xs)                                        # (…, s_out, m)
        else:
            y = F.linear(xs, g)                                            # (…, s, d_out/s)
        return y.reshape(*x.shape[:-1], self.d_out)

    def delta(self) -> torch.Tensor:
        g = self._gain().float()
        if self.variant == "gaws_d":
            dw = torch.kron(g, torch.eye(self.d_in // self.s))
        else:
            dw = torch.kron(torch.eye(self.s), g)
        return dw.T if self.fan_in_fan_out else dw

    def forward(self, x, *a, **k):
        out = self.base(x, *a, **k)
        if self.merged:
            return out
        return out + self.adapter_out(x).to(out.dtype)


def _layer_index(name: str) -> int | None:
    m = re.search(r"\.(?:layers|h|blocks|layer)\.(\d+)\.", f".{name}.")
    return int(m.group(1)) if m else None


def _targets(model: nn.Module, target_modules: Any, layers: list[int] | None, exclude=("lm_head", "embed_tokens", "wte", "wpe")) -> list[tuple[str, nn.Module]]:
    if isinstance(target_modules, str):
        want = None if target_modules in ("all-linear", "auto", "") else {t.strip() for t in target_modules.split(",") if t.strip()}
    else:
        want = set(target_modules) if target_modules else None
    out = []
    wrapped = [n for n, m in model.named_modules() if isinstance(m, (GPartLinear, GAWSLinear))]
    for name, mod in model.named_modules():
        if not _is_linear(mod) or any(name.startswith(w + ".") for w in wrapped):
            continue
        leaf = name.split(".")[-1]
        if leaf in exclude or any(e in name for e in ("vision_tower", "vision_model", "visual.")):
            continue
        if want is not None and leaf not in want:
            continue
        if layers is not None:
            li = _layer_index(name)
            if li is None or li not in layers:
                continue
        out.append((name, mod))
    return out


def _set_child(model: nn.Module, name: str, new: nn.Module):
    parent = model.get_submodule(name.rsplit(".", 1)[0]) if "." in name else model
    setattr(parent, name.rsplit(".", 1)[-1], new)


def inject_structured(model: nn.Module, method: str, target_modules: Any = "all-linear", layers: list[int] | None = None,
                      d: int = 16384, seed: int = 42, isometric: bool = True, grouping: str = "random",
                      init_bound: float = 0.0, splits: int = 8, init: str = "zero", diag: bool = False) -> dict[str, Any]:
    """Freeze the model and wrap its target linears with GPart / GAWS / GAWS-D layers. Returns the adapter config."""
    m = method.lower()
    for p in model.parameters():
        p.requires_grad_(False)
    targets = _targets(model, target_modules, layers)
    if not targets:
        raise ValueError(f"No linear layers matched target_modules={target_modules!r}")
    cfg: dict[str, Any] = {"method": "gpart" if "gpart" in m else ("gaws_d" if ("gaws-d" in m or "gaws_d" in m) else "gaws"),
                           "target_modules": target_modules if isinstance(target_modules, str) else sorted(set(target_modules)),
                           "layers_to_transform": layers, "modules": [n for n, _ in targets]}
    if cfg["method"] == "gpart":
        total = sum(mod.weight.numel() for _, mod in targets)
        d = int(min(max(1, d), total))
        state = GPartState(d, init_bound)
        counts = torch.zeros(d, dtype=torch.int64)
        offset = 0
        if grouping == "signed_magnitude":
            flat = torch.cat([mod.weight.detach().float().reshape(-1) for _, mod in targets])
            all_ids = _signed_magnitude_ids(flat, d)
            del flat
        for name, mod in targets:
            n = mod.weight.numel()
            ids = all_ids[offset: offset + n] if grouping == "signed_magnitude" else splitmix_group_ids(offset, n, d, seed)
            counts += torch.bincount(ids.long(), minlength=d)
            _set_child(model, name, GPartLinear(mod, state, offset, ids))
            offset += n
        counts = counts.clamp_min(1)
        state.scales.copy_(1.0 / counts.float().sqrt() if isometric else torch.ones(d))
        model.bistro_gpart = state
        cfg.update({"d": d, "proj_seed": int(seed), "isometric": bool(isometric), "grouping_strategy": grouping,
                    "total_params": int(total), "assignment": "stateless-splitmix64"})
    else:
        made = 0
        skipped = []
        for name, mod in targets:
            din, dout, _ = _in_out(mod)
            s = int(splits)
            if din % s or dout % s or (cfg["method"] == "gaws_d" and din // s != dout // s):
                skipped.append(name)
                continue
            _set_child(model, name, GAWSLinear(mod, s, cfg["method"], init=init, diag=diag))
            made += 1
        if not made:
            raise ValueError(f"GAWS splits={splits} divide none of the target layers; pick a common divisor of the widths.")
        cfg.update({"splits": int(splits), "init_weights": init, "diag": bool(diag), "skipped": skipped,
                    "modules": [n for n, _ in targets if n not in skipped]})
    model.bistro_adapter_cfg = cfg
    return cfg


def structured_params(model: nn.Module) -> dict[str, nn.Parameter]:
    out = {}
    for mn, mod in model.named_modules():
        pre = f"{mn}." if mn else ""
        if isinstance(mod, GPartState):
            out[f"{pre}theta"] = mod.theta
        elif isinstance(mod, GAWSLinear):
            out[f"{pre}G"] = mod.G
            if mod.diag is not None:
                out[f"{pre}diag"] = mod.diag
    return out


def mark_trainable(model: nn.Module) -> int:
    n = 0
    for _, p in structured_params(model).items():
        p.requires_grad_(True)
        n += p.numel()
    return n


def save_structured(model: nn.Module, out_dir: str, extra: dict[str, Any] | None = None) -> str:
    from safetensors.torch import save_file

    os.makedirs(out_dir, exist_ok=True)
    own = structured_params(model)
    sd = {n: p.detach().float().contiguous().cpu() for n, p in own.items()}
    # Other trainable tensors (e.g. embed_tokens / lm_head for continued pretraining) travel with the adapter
    seen = {id(p) for p in own.values()}
    full = [n for n, p in model.named_parameters() if p.requires_grad and id(p) not in seen]
    for n in full:
        sd[n] = dict(model.named_parameters())[n].detach().contiguous().cpu().clone()
    save_file(sd, os.path.join(out_dir, ADAPTER_FILE))
    cfg = dict(getattr(model, "bistro_adapter_cfg", {}) or {})
    cfg.update(extra or {})
    cfg["full_tensors"] = full
    cfg["n_params"] = int(sum(v.numel() for v in sd.values()))
    with open(os.path.join(out_dir, ADAPTER_CFG), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    return out_dir


def is_structured_dir(path: str) -> bool:
    return os.path.isdir(path) and os.path.isfile(os.path.join(path, ADAPTER_CFG))


def load_structured(model: nn.Module, src: str, merge: bool = False, freeze: bool = True) -> dict[str, Any]:
    """Rebuild the adapter on `model` from a saved checkpoint and load θ / G (optionally merge into the base)."""
    from safetensors.torch import load_file

    cfg = json.load(open(os.path.join(src, ADAPTER_CFG), encoding="utf-8"))
    if not any(isinstance(m, (GPartLinear, GAWSLinear)) for m in model.modules()):  # resume keeps the live wrappers
        inject_structured(
            model, cfg["method"], cfg.get("target_modules", "all-linear"), cfg.get("layers_to_transform"),
            d=int(cfg.get("d", 1024)), seed=int(cfg.get("proj_seed", 42)), isometric=bool(cfg.get("isometric", True)),
            grouping=cfg.get("grouping_strategy", "random"), splits=int(cfg.get("splits", 8)),
            init=cfg.get("init_weights", "zero"), diag=bool(cfg.get("diag", False)),
        )
    sd = load_file(os.path.join(src, ADAPTER_FILE))
    params = dict(model.named_parameters())
    loaded = 0
    for k, v in sd.items():
        key = k if k in params else k.replace("base_model.model.", "")
        if key in params:
            with torch.no_grad():
                params[key].copy_(v.to(params[key].dtype))
            loaded += 1
    if merge:
        merge_structured(model)
    if freeze:
        for p in model.parameters():
            p.requires_grad_(False)
    cfg["loaded_tensors"] = loaded
    return cfg


def has_structured(model: nn.Module) -> bool:
    return any(isinstance(m, (GPartLinear, GAWSLinear)) for m in model.modules())


@torch.no_grad()
def scale_structured(model: nn.Module, w: float) -> None:
    """ΔW is linear in θ (GPart) and in G (GAWS), so scaling them scales the update exactly."""
    for mod in model.modules():
        if isinstance(mod, GPartState):
            mod.theta.mul_(float(w))
        elif isinstance(mod, GAWSLinear):
            mod.G.mul_(float(w))


def unwrap_structured(model: nn.Module) -> int:
    """Remove unmerged GPart / GAWS wrappers and restore the original linears."""
    n = 0
    for name, mod in list(model.named_modules()):
        if isinstance(mod, (GPartLinear, GAWSLinear)):
            _set_child(model, name, mod.base)
            n += 1
    if hasattr(model, "bistro_gpart"):
        del model.bistro_gpart
    if hasattr(model, "bistro_adapter_cfg"):
        del model.bistro_adapter_cfg
    return n


@torch.no_grad()
def merge_structured(model: nn.Module) -> int:
    """Fold ΔW into the base linears and unwrap them (afterwards the model is a plain checkpoint)."""
    n = 0
    for name, mod in list(model.named_modules()):
        if isinstance(mod, (GPartLinear, GAWSLinear)):
            base = mod.base
            dw = mod.delta().to(base.weight.dtype)
            base.weight.add_(dw)
            _set_child(model, name, base)
            n += 1
    if hasattr(model, "bistro_gpart"):
        del model.bistro_gpart
    return n
