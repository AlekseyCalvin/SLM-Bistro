"""Safetensors-first save/load of CPU pre-quantized checkpoints (Optimum-Quanto, PyTorch dynamic INT8, NanoQuant).

Published layout (all weights in `model.safetensors`, no pickles):
  - `bistro_quant.json`  → {"scheme": "quanto_int8" | "dynamic_int8" | ..., "format": "...", "base_model": "..."}
  - quanto:  `model.safetensors` (quantized weights + scales) + `quanto_qmap.json` (quantization map)
  - dynamic: `model.safetensors` with `<module>.weight_int8` / `.weight_scale` / `.weight_zero_point` / `.bias` per quantized Linear
  - nanoquant: `model.safetensors` with bit-packed `<module>.U_bits` / `.V_bits` + fp16 scales (see `bistro/nanoquant.py`)

Legacy (pickle) checkpoints produced by earlier Bistro versions are still loadable:
  `pytorch_model_dynamic_int8.pt`, and `pytorch_model.bin` + `quanto_qmap.json`.
"""
from __future__ import annotations

import json
import os
from typing import Any

import torch
import torch.nn as nn

from .cpu_kernels import dynamic_int8_inplace

QUANT_META = "bistro_quant.json"
QMAP = "quanto_qmap.json"
LEGACY_DYN = "pytorch_model_dynamic_int8.pt"
MODULES_FMT = "bistro-modules-safetensors"


# ── Saving ────────────────────────────────────────────────────────────────────

def save_quantized_safetensors(model: nn.Module, scheme: str, save_dir: str, base_repo: str = "") -> str:
    """Serialize a quantized model into `save_dir` as safetensors. Returns a short description of the format."""
    from safetensors.torch import save_file

    os.makedirs(save_dir, exist_ok=True)
    sc = scheme.lower()
    if sc.startswith("quanto"):
        from optimum.quanto import quantization_map

        with open(os.path.join(save_dir, QMAP), "w", encoding="utf-8") as f:
            json.dump(quantization_map(model), f, indent=2)
        tensors = {k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items()}
        fmt = "quanto-safetensors"
    else:
        tensors = {}
        for name, mod in model.named_modules():
            if isinstance(mod, torch.ao.nn.quantized.dynamic.Linear):
                qw = mod.weight()
                tensors[f"{name}.weight_int8"] = qw.int_repr().contiguous().clone()
                tensors[f"{name}.weight_scale"] = torch.tensor([float(qw.q_scale())], dtype=torch.float32)
                tensors[f"{name}.weight_zero_point"] = torch.tensor([int(qw.q_zero_point())], dtype=torch.int32)
                b = mod.bias()
                if b is not None:
                    tensors[f"{name}.bias"] = b.detach().cpu().contiguous().clone()
        for name, p in list(model.named_parameters()) + list(model.named_buffers()):
            if name not in tensors and isinstance(p, torch.Tensor) and not p.is_quantized:
                tensors[name] = p.detach().cpu().contiguous().clone()
        fmt = "dynamic-int8-safetensors"
    save_file(tensors, os.path.join(save_dir, "model.safetensors"), metadata={"format": "pt", "bistro_quant": sc})
    with open(os.path.join(save_dir, QUANT_META), "w", encoding="utf-8") as f:
        json.dump({"scheme": sc, "format": fmt, "base_model": base_repo}, f, indent=2)
    return fmt


# ── Loading ───────────────────────────────────────────────────────────────────

def _list_files(repo_id: str, token: str | None) -> list[str]:
    if os.path.isdir(repo_id):
        return [os.path.relpath(os.path.join(r, f), repo_id) for r, _, fs in os.walk(repo_id) for f in fs]
    from huggingface_hub import HfApi

    try:
        return HfApi(token=token).list_repo_files(repo_id)
    except Exception:
        return []


def _fetch(repo_id: str, fname: str, token: str | None) -> str:
    if os.path.isdir(repo_id):
        return os.path.join(repo_id, fname)
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id, fname, token=token)


def detect_prequantized(repo_id: str, token: str | None) -> tuple[str, list[str]] | None:
    """Return `(kind, files)` if the repo is a Bistro pre-quantized checkpoint, else None.
    kind ∈ {"quanto", "dynamic", "nanoquant", "legacy_dynamic", "legacy_quanto"}."""
    files = _list_files(repo_id, token)
    if not files:
        return None
    if QUANT_META in files:
        try:
            meta = json.load(open(_fetch(repo_id, QUANT_META, token), encoding="utf-8"))
            sc = str(meta.get("scheme", ""))
            if sc == "nanoquant":
                return "nanoquant", files
            if meta.get("format") == MODULES_FMT:
                return "modules", files
            return ("quanto" if sc.startswith("quanto") else "dynamic"), files
        except Exception:
            return None
    if LEGACY_DYN in files:
        return "legacy_dynamic", files
    if QMAP in files and any(f in files for f in ("pytorch_model.bin", "model.safetensors")):
        return "legacy_quanto", files
    return None


def _empty_model(repo_id: str, token: str | None, dtype: torch.dtype) -> nn.Module:
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM

    from .arch_bridge import load_config_with_fallbacks

    cfg, trc = load_config_with_fallbacks(repo_id, token)
    with init_empty_weights():
        try:
            return AutoModelForCausalLM.from_config(cfg, trust_remote_code=trc, dtype=dtype)
        except TypeError:
            return AutoModelForCausalLM.from_config(cfg, trust_remote_code=trc, torch_dtype=dtype)


def _float_model(repo_id: str, token: str | None) -> nn.Module:
    from transformers import AutoConfig, AutoModelForCausalLM

    from .arch_bridge import load_config_with_fallbacks

    cfg, trc = load_config_with_fallbacks(repo_id, token)
    return AutoModelForCausalLM.from_config(cfg, trust_remote_code=trc).to(torch.float32)


def _load_quanto(repo_id: str, files: list[str], token: str | None) -> nn.Module:
    from optimum.quanto import requantize

    qmap = json.load(open(_fetch(repo_id, QMAP, token), encoding="utf-8"))
    if "model.safetensors" in files:
        from safetensors.torch import load_file

        sd = load_file(_fetch(repo_id, "model.safetensors", token))
    else:
        sd = torch.load(_fetch(repo_id, "pytorch_model.bin", token), map_location="cpu", weights_only=True)
    first_float = next((v for v in sd.values() if v.is_floating_point()), None)
    dt = first_float.dtype if first_float is not None else torch.float32
    model = _empty_model(repo_id, token, dt)
    requantize(model, sd, qmap, device=torch.device("cpu"))
    return model


def _load_dynamic(repo_id: str, files: list[str], token: str | None, legacy: bool) -> nn.Module:
    model = _float_model(repo_id, token)
    dynamic_int8_inplace(model)
    if legacy:
        sd = torch.load(_fetch(repo_id, LEGACY_DYN, token), map_location="cpu", weights_only=False)
        model.load_state_dict(sd, strict=False)
        return model

    from safetensors.torch import load_file

    sd = load_file(_fetch(repo_id, "model.safetensors", token))
    plain: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k.endswith((".weight_int8", ".weight_scale", ".weight_zero_point")):
            continue
        plain[k] = v
    mods = dict(model.named_modules())
    for k in list(sd):
        if not k.endswith(".weight_int8"):
            continue
        name = k[: -len(".weight_int8")]
        mod = mods.get(name)
        if mod is None or not hasattr(mod, "set_weight_bias"):
            continue
        scale = float(sd[f"{name}.weight_scale"].item())
        zp = int(sd[f"{name}.weight_zero_point"].item())
        w_int8 = sd[k]
        qw = torch._make_per_tensor_quantized_tensor(w_int8, scale, zp)
        mod.set_weight_bias(qw, sd.get(f"{name}.bias"))
        plain.pop(f"{name}.bias", None)
    # Copy remaining float tensors manually (quantized Linear modules reject standard load_state_dict)
    targets = {**dict(model.named_parameters()), **dict(model.named_buffers())}
    for k, v in plain.items():
        t = targets.get(k)
        if t is not None and t.shape == v.shape:
            with torch.no_grad():
                t.copy_(v.to(t.dtype))
    return model


def load_prequantized(repo_id: str, token: str | None) -> tuple[nn.Module, str] | None:
    """Load a Bistro pre-quantized repo/dir. Returns `(model, scheme_label)` or None if not a pre-quantized repo."""
    det = detect_prequantized(repo_id, token)
    if det is None:
        return None
    kind, files = det
    if kind == "nanoquant":
        from .nanoquant import load_nanoquant

        model = load_nanoquant(repo_id, token, _fetch)
        label = "prequantized-nanoquant"
    elif kind == "modules":
        model, label = _load_modules(repo_id, token)
    elif kind in ("quanto", "legacy_quanto"):
        model = _load_quanto(repo_id, files, token)
        label = "prequantized-quanto"
    else:
        model = _load_dynamic(repo_id, files, token, legacy=(kind == "legacy_dynamic"))
        label = "prequantized-dynamic_int8"
    try:
        model.tie_weights()
    except Exception:
        pass
    return model, label


# ── Any in-RAM CPU scheme (plans, fbgemm int8/fp16, int8/int4 weight-only, compact embeddings) ─────────────────────
#
# Each quantized module is stored as portable tensors (`<module>.<field>`) plus an entry in `bistro_quant.json`'s
# "modules" map; kernel-specific packings (tinygemm int4, fbgemm) are rebuilt at load, so a checkpoint saved here loads
# on any CPU torch has those kernels for. Everything else is saved as plain tensors.

def _int4_portable(mod) -> tuple[torch.Tensor, torch.Tensor]:
    """Recover tinygemm's int4 codes from its CPU-packed layout: multiply identity rows through the kernel, then round
    back onto each group's grid (w = (q - 8)·scale + zero). Returns (codes uint8 [N, K/2], scales_zeros fp32)."""
    K, N, g = mod.in_features, mod.out_features, mod.group
    sz = mod.scales_zeros.float()                      # [K/g, N, 2]
    scale = sz[..., 0].t().repeat_interleave(g, dim=1)  # [N, K]
    zero = sz[..., 1].t().repeat_interleave(g, dim=1)
    q = torch.empty(N, K, dtype=torch.uint8)
    for k0 in range(0, K, 1024):
        k1 = min(K, k0 + 1024)
        eye = torch.zeros(k1 - k0, K, dtype=mod.act_dtype)
        eye[:, k0:k1] = torch.eye(k1 - k0, dtype=mod.act_dtype)
        w = mod._mm(eye).float().t()                    # [N, k1-k0]
        q[:, k0:k1] = torch.round((w - zero[:, k0:k1]) / scale[:, k0:k1] + 8).clamp_(0, 15).to(torch.uint8)
    return (q[:, 1::2] << 4 | q[:, ::2]).contiguous(), sz.contiguous()


def save_modules_safetensors(model: nn.Module, save_dir: str, base_repo: str = "", label: str = "") -> str:
    from safetensors.torch import save_file
    from torch.ao.nn.quantized.dynamic import Linear as DynLinear

    from .cpu_kernels import Int4WeightOnlyLinear, Int8DynamicLinear, Int8WeightOnlyLinear, QEmbedding

    os.makedirs(save_dir, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    mods: dict[str, dict] = {}
    owned: set[str] = set()
    for name, mod in model.named_modules():
        b = None
        if isinstance(mod, DynLinear):
            w = mod.weight()
            b = mod.bias()
            if w.dtype == torch.float16 or not w.is_quantized:
                tensors[f"{name}.weight_fp16"] = w.detach().to(torch.float16).contiguous()
                mods[name] = {"kind": "dynamic_fp16"}
            elif w.qscheme() in (torch.per_channel_affine, torch.per_channel_symmetric):
                tensors[f"{name}.weight_int8"] = w.int_repr().contiguous()
                tensors[f"{name}.weight_scale"] = w.q_per_channel_scales().float().contiguous()
                tensors[f"{name}.weight_zero_point"] = w.q_per_channel_zero_points().to(torch.int32).contiguous()
                mods[name] = {"kind": "dynamic_int8_channel", "axis": int(w.q_per_channel_axis())}
            else:
                tensors[f"{name}.weight_int8"] = w.int_repr().contiguous()
                tensors[f"{name}.weight_scale"] = torch.tensor([float(w.q_scale())])
                tensors[f"{name}.weight_zero_point"] = torch.tensor([int(w.q_zero_point())], dtype=torch.int32)
                mods[name] = {"kind": "dynamic_int8"}
            mods[name].update(in_features=mod.in_features, out_features=mod.out_features)
        elif isinstance(mod, Int4WeightOnlyLinear):
            codes, sz = _int4_portable(mod)
            tensors[f"{name}.qcodes"], tensors[f"{name}.scales_zeros"] = codes, sz
            mods[name] = {"kind": "int4_weight_only", "group": mod.group, "in_features": mod.in_features,
                          "out_features": mod.out_features, "act": str(mod.act_dtype).replace("torch.", "")}
            b = mod.bias
        elif isinstance(mod, (Int8WeightOnlyLinear, Int8DynamicLinear)):
            kind = "int8_weight_only" if isinstance(mod, Int8WeightOnlyLinear) else "int8_dyn_token"
            qw = mod.qweight if kind == "int8_weight_only" else mod.qweight_t.t()
            tensors[f"{name}.qweight"] = qw.contiguous()
            tensors[f"{name}.scale"] = mod.scale.float().contiguous()
            mods[name] = {"kind": kind, "in_features": mod.in_features, "out_features": mod.out_features,
                          "act": str(mod.act_dtype).replace("torch.", "")}
            b = mod.bias
        elif isinstance(mod, QEmbedding):
            tensors[f"{name}.qweight"] = mod.qweight.contiguous()
            if mod.scale is not None:
                tensors[f"{name}.scale"] = mod.scale.contiguous()
            if hasattr(mod, "embed_scale"):
                tensors[f"{name}.embed_scale"] = torch.as_tensor(mod.embed_scale).detach().float().reshape(-1)
            mods[name] = {"kind": "embedding", "fmt": mod.fmt, "num": mod.num_embeddings, "dim": mod.embedding_dim,
                          "out": str(mod.out_dtype).replace("torch.", ""), "padding_idx": mod.padding_idx}
        elif type(mod).__module__.startswith("torchao") or "Int4OpaqueTensor" in type(getattr(mod, "weight", None)).__name__:
            raise ValueError(f"`{name}` uses torchao's prepacked da8w4 layout, which has no portable save yet")
        else:
            continue
        if b is not None:
            tensors[f"{name}.bias"] = b.detach().float().contiguous()
        owned.add(name)
    seen = set()
    for pname, t in list(model.named_parameters()) + list(model.named_buffers()):
        mod_name = pname.rsplit(".", 1)[0]
        if mod_name in owned or t is None or pname in tensors or t.is_quantized:
            continue
        if id(t) in seen:   # tied tensors are saved once; tie_weights() restores the rest at load
            continue
        seen.add(id(t))
        tensors[pname] = t.detach().cpu().contiguous().clone()
    save_file(tensors, os.path.join(save_dir, "model.safetensors"), metadata={"format": "pt", "bistro_quant": label})
    with open(os.path.join(save_dir, QUANT_META), "w", encoding="utf-8") as f:
        json.dump({"scheme": label or "bistro-modules", "format": MODULES_FMT, "base_model": base_repo,
                   "modules": mods}, f, indent=1)
    return MODULES_FMT


MODULE_LOADERS = {}  # optional local kernel extensions; empty on the Space


def _load_modules(repo_id: str, token: str | None) -> tuple[nn.Module, str]:
    from safetensors.torch import load_file
    from torch.ao.nn.quantized.dynamic import Linear as DynLinear

    from .cpu_kernels import Int4WeightOnlyLinear, Int8DynamicLinear, Int8WeightOnlyLinear, QEmbedding

    meta = json.load(open(_fetch(repo_id, QUANT_META, token), encoding="utf-8"))
    sd = load_file(_fetch(repo_id, "model.safetensors", token))
    dt = lambda s: getattr(torch, s)  # noqa: E731
    float_dt = next((v.dtype for k, v in sd.items() if v.is_floating_point() and k.endswith(".weight")), torch.float32)
    model = _empty_model(repo_id, token, float_dt)

    def put(name, new):
        parent, _, child = name.rpartition(".")
        setattr(model.get_submodule(parent) if parent else model, child, new)

    for name, m in meta["modules"].items():
        k, bias = m["kind"], sd.pop(f"{name}.bias", None)
        if k.startswith("dynamic"):
            new = DynLinear(m["in_features"], m["out_features"], bias_=bias is not None,
                            dtype=torch.float16 if k == "dynamic_fp16" else torch.qint8)
            if k == "dynamic_fp16":
                w = sd.pop(f"{name}.weight_fp16").float()
            elif k == "dynamic_int8_channel":
                w = torch._make_per_channel_quantized_tensor(sd.pop(f"{name}.weight_int8"), sd.pop(f"{name}.weight_scale").double(),
                                                             sd.pop(f"{name}.weight_zero_point").long(), m["axis"])
            else:
                w = torch._make_per_tensor_quantized_tensor(sd.pop(f"{name}.weight_int8"), float(sd.pop(f"{name}.weight_scale")),
                                                            int(sd.pop(f"{name}.weight_zero_point")))
            new.set_weight_bias(w, bias)
        elif k == "int4_weight_only":
            codes = sd.pop(f"{name}.qcodes")
            q = torch.empty(codes.shape[0], codes.shape[1] * 2, dtype=torch.int32)
            q[:, ::2], q[:, 1::2] = (codes & 0xF).int(), (codes >> 4).int()
            new = Int4WeightOnlyLinear.from_codes(q, sd.pop(f"{name}.scales_zeros"), m["group"], bias, dt(m["act"]))
        elif k in ("int8_weight_only", "int8_dyn_token"):
            cls = Int8WeightOnlyLinear if k == "int8_weight_only" else Int8DynamicLinear
            new = cls.from_codes(sd.pop(f"{name}.qweight"), sd.pop(f"{name}.scale"), bias, dt(m["act"]))
        elif k == "embedding":
            new = QEmbedding(m["num"], m["dim"], m["fmt"], dt(m["out"]), m.get("padding_idx"))
            new.qweight = sd.pop(f"{name}.qweight")
            if f"{name}.scale" in sd:
                new.scale = sd.pop(f"{name}.scale")
            if f"{name}.embed_scale" in sd:
                new.embed_scale = sd.pop(f"{name}.embed_scale").squeeze()
        elif k in MODULE_LOADERS:
            new = MODULE_LOADERS[k](m, sd, name, bias)
        else:
            raise ValueError(f"unknown module kind {k}")
        put(name, new)
    # assign the plain tensors one by one (load_state_dict would also visit the quantized modules' own keys)
    unexpected = []
    for key, v in sd.items():
        mod_name, _, attr = key.rpartition(".")
        try:
            mod = model.get_submodule(mod_name) if mod_name else model
        except AttributeError:
            unexpected.append(key)
            continue
        if attr in mod._parameters:
            mod._parameters[attr] = nn.Parameter(v, requires_grad=False)
        elif attr in mod._buffers:
            mod._buffers[attr] = v
        else:
            unexpected.append(key)
    try:
        model.tie_weights()
    except Exception:
        pass
    left = [n for n, p in list(model.named_parameters()) + list(model.named_buffers()) if p is not None and p.is_meta]
    if left:
        raise ValueError(f"{len(left)} tensors missing from the checkpoint, e.g. {left[:3]} ({len(unexpected)} unexpected)")
    return model.eval(), f"prequantized-{meta.get('scheme', 'modules')}"
