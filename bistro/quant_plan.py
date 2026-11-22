"""Per-component quantization plans for CPU loads.

A plan gives each part of a checkpoint its own weight format, plus one activation precision for every quantized
Linear. Each (weight format, activation) pair resolves to the CPU kernel that implements it, with a note when the pair
has no kernel of its own:

    weights \\ activations   auto / fp32            bf16              int8 per-token        int8 per-tensor
    fp16                    dynamic_fp16 (exact)   bf16 dense        dynamic_fp16          dynamic_fp16
    int8                    dynamic_int8           int8_weight_only  int8_dyn_token        dynamic_int8
    int4                    int4_weight_only       int4_weight_only  da8w4 (if built)      int4_weight_only

Parts are found by module name and type (`group_of`), so the plan follows whatever the loader built: attention, MLP,
MoE experts, the output head, token embeddings, per-layer embeddings (Gemma 3n/4), vision/audio towers, and the rest.
`composition()` reads the same groups from safetensors headers without downloading weights.
"""
from __future__ import annotations

import gc
import re

import torch
import torch.nn as nn

from .cpu_kernels import (Int4WeightOnlyLinear, Int8DynamicLinear, Int8WeightOnlyLinear, QEmbedding, dyn_linear,
                          have_da8w4)

GROUPS = ("attention", "mlp", "experts", "lm_head", "embeddings", "per_layer_embeddings", "vision_audio", "other")
GROUP_LABELS = {
    "attention": "Attention projections", "mlp": "MLP / feed-forward", "experts": "MoE experts",
    "lm_head": "Output head (lm_head)", "embeddings": "Token embeddings", "per_layer_embeddings": "Per-layer embeddings",
    "vision_audio": "Vision / audio towers", "other": "Other Linear (SSM, adapters, …)",
}
LINEAR_FORMATS = ("keep", "fp16", "int8", "int4")
EMBED_FORMATS = ("keep", "fp16", "bf16", "int8 rows")
ACT_MODES = ("auto", "float32", "bfloat16", "int8 per-token", "int8 per-tensor")
FBGEMM = ("dynamic_int8", "dynamic_fp16")

_VISION = re.compile(r"(^|\.)(vision|visual|vision_tower|vision_model|image_|audio|audio_tower|speech|mm_projector|"
                     r"multi_modal_projector|embed_vision|embed_audio)")
_HEAD = re.compile(r"(^|\.)(lm_head|embed_out|output|head)$")
_EXPERT = re.compile(r"(^|\.)experts?(\.|$)")
_ATTN = re.compile(r"(attn|attention|q_proj|k_proj|v_proj|o_proj|qkv|query|key|value|out_proj\b.*attn)")
_MLP = re.compile(r"(mlp|ffn|feed_forward|gate_proj|up_proj|down_proj|fc1|fc2|\.w1$|\.w2$|\.w3$|dense_h_to_4h|"
                  r"dense_4h_to_h|c_fc|shared_expert)")


def group_of(name: str, module: nn.Module | None = None, is_embedding: bool | None = None) -> str:
    n = name.lower()
    emb = isinstance(module, nn.Embedding) if is_embedding is None else is_embedding
    if _VISION.search(n):
        return "vision_audio"
    if emb:
        return "per_layer_embeddings" if "per_layer" in n else "embeddings"
    if _HEAD.search(n):
        return "lm_head"
    if _EXPERT.search(n):
        return "experts"
    if _ATTN.search(n.rsplit(".", 1)[-1]) or ".self_attn." in n or ".attention." in n or ".attn." in n:
        return "attention"
    if _MLP.search(n):
        return "mlp"
    return "other"


def resolve(weight: str, act: str) -> tuple[str, str]:
    """(kernel, note) for one weight format under the plan's activation mode."""
    act = (act or "auto").lower()
    if weight == "keep":
        return "keep", ""
    if weight == "fp16":
        if act == "bfloat16":
            return "bf16_dense", "fp16 weights have no bf16-activation kernel: weights stored as bf16"
        note = "" if act in ("auto", "float32") else "no int8-activation kernel for fp16 weights: fp32 activations"
        return "dynamic_fp16", note
    if weight == "int8":
        if act == "bfloat16":
            return "int8_weight_only", ""
        if act == "float32":
            return "int8_weight_only", "the int8 weight-only kernel computes in bf16 (fp32 path is 10–30× slower)"
        if act == "int8 per-token":
            return "int8_dyn_token", "per-token int8 activations run on torch._int_mm: exact rows, ~5× slower than fbgemm"
        return "dynamic_int8", "fbgemm scales activations once per call: fastest, but batched rows interact"
    if weight == "int4":
        if act == "int8 per-token":
            if have_da8w4():
                return "da8w4", "torchao da8w4: on CPUs without AMX ~10× slower than int4_weight_only (Space Xeon probe)"
            return "int4_weight_only", "da8w4 kernel not built here: int4 weights with bf16 activations"
        note = {"float32": "int4 kernels compute in bf16", "int8 per-tensor": "no per-tensor int8 × int4 kernel"}.get(act, "")
        return "int4_weight_only", note
    return "keep", f"unknown format {weight}"


def plan_rows(plan: dict, counts: dict | None = None) -> list[list]:
    """Rows for the UI preview: part, format, resolved kernel, note (+ params when counts are known)."""
    act = plan.get("act", "auto")
    rows = []
    for g in GROUPS:
        fmt = plan.get(g, "keep")
        if g in ("embeddings", "per_layer_embeddings"):
            kern, note = ("keep", "") if fmt == "keep" else (f"embedding {fmt}", "")
        else:
            kern, note = resolve(fmt, act)
        c = (counts or {}).get(g)
        if c is None and counts is not None:
            continue
        size = f"{c['params'] / 1e6:,.1f}M · {c['bytes'] / 2**20:,.0f} MiB" if c else ""
        rows.append([GROUP_LABELS[g], size, fmt, kern, note])
    return rows


def needs_fp32(plan: dict) -> bool:
    """fbgemm's dynamic Linears take float32 activations, so a plan using them runs the model in float32."""
    act = plan.get("act", "auto")
    return any(resolve(plan.get(g, "keep"), act)[0] in FBGEMM for g in GROUPS
               if g not in ("embeddings", "per_layer_embeddings"))


def _swap(model: nn.Module, name: str, new: nn.Module) -> None:
    parent_name, _, child = name.rpartition(".")
    setattr(model.get_submodule(parent_name) if parent_name else model, child, new)


def apply_plan(model: nn.Module, plan: dict, log=None) -> dict:
    """Quantize `model` in place by `plan`. Returns {group: {kernel: n}} and keeps going past modules a kernel refuses."""
    act = plan.get("act", "auto")
    done: dict[str, dict[str, int]] = {}
    fp32 = needs_fp32(plan)
    targets = [(n, m) for n, m in model.named_modules() if isinstance(m, (nn.Linear, nn.Embedding))]
    for i, (name, mod) in enumerate(targets):
        g = group_of(name, mod)
        fmt = plan.get(g, "keep")
        if fmt == "keep":
            continue
        try:
            if isinstance(mod, nn.Embedding):
                kern = f"embedding {fmt}"
                out_dt = torch.float32 if fp32 else mod.weight.dtype
                _swap(model, name, QEmbedding.from_embedding(mod, fmt, out_dt))
            else:
                kern, _ = resolve(fmt, act)
                if kern == "keep":
                    continue
                if kern in FBGEMM:
                    new = dyn_linear(mod, kern)
                elif kern == "int8_weight_only":
                    new = Int8WeightOnlyLinear.from_linear(mod)
                elif kern == "int4_weight_only":
                    new = Int4WeightOnlyLinear.from_linear(mod)
                elif kern == "int8_dyn_token":
                    new = Int8DynamicLinear.from_linear(mod)
                elif kern == "bf16_dense":
                    new = mod.to(torch.bfloat16)
                    new.register_forward_pre_hook(lambda m, a: (a[0].to(torch.bfloat16),))
                    new.register_forward_hook(lambda m, a, y: y.to(torch.float32) if fp32 else y)
                elif kern == "da8w4":
                    from torchao.prototype.quantization.int4 import Int8DynamicActivationInt4WeightConfig
                    from torchao.quantization import quantize_
                    wrap = nn.Sequential(mod)
                    quantize_(wrap, Int8DynamicActivationInt4WeightConfig(group_size=128))
                    new = wrap[0]
                else:
                    continue
                _swap(model, name, new)
            done.setdefault(g, {}).setdefault(kern, 0)
            done[g][kern] += 1
        except (ValueError, RuntimeError, AssertionError) as e:
            done.setdefault(g, {}).setdefault("kept (refused)", 0)
            done[g]["kept (refused)"] += 1
            if log and done[g]["kept (refused)"] <= 2:
                log(f"kept `{name}` float: {type(e).__name__}: {str(e)[:120]}")
        if i % 32 == 31:
            gc.collect()
    if fp32:
        _float_rest(model)
    gc.collect()
    return done


def _float_rest(model: nn.Module) -> None:
    """float32 for every float tensor outside the quantized modules (whose scales must stay in their kernel's dtype)."""
    from .cpu_kernels import QEmbedding, _QLinear
    for mod in model.modules():
        if isinstance(mod, (_QLinear, QEmbedding)):
            continue
        for key, p in mod._parameters.items():
            if p is not None and p.is_floating_point() and p.dtype != torch.float32:
                mod._parameters[key] = nn.Parameter(p.data.float(), requires_grad=p.requires_grad)
        for key, b in mod._buffers.items():
            if b is not None and b.is_floating_point() and b.dtype != torch.float32:
                mod._buffers[key] = b.float()


def composition(repo_id: str, token: str | None = None) -> dict:
    """Parameter count and stored bytes per group from the repo's safetensors headers (no weight download)."""
    from huggingface_hub import get_safetensors_metadata

    meta = get_safetensors_metadata(repo_id, token=token or None)
    out: dict[str, dict] = {}
    for fm in meta.files_metadata.values():
        for tname, info in fm.tensors.items():
            mod_name = tname.rsplit(".", 1)[0]
            n = 1
            for d in info.shape:
                n *= d
            is_emb = bool(re.search(r"(embed|wte|wpe|tok_emb|word_embeddings)", mod_name.lower())) and len(info.shape) == 2 \
                and not _HEAD.search(mod_name.lower())
            g = group_of(mod_name, None, is_embedding=is_emb)
            if len(info.shape) < 2 and not is_emb:
                g = "other" if g in ("attention", "mlp", "experts") else g  # norms and biases ride with their parts
            bpe = {"F32": 4, "F16": 2, "BF16": 2, "I8": 1, "U8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "I32": 4, "I64": 8}.get(info.dtype, 2)
            c = out.setdefault(g, {"params": 0, "bytes": 0, "tensors": 0})
            c["params"] += n
            c["bytes"] += n * bpe
            c["tensors"] += 1
    return out


def composition_of(model: nn.Module) -> dict:
    """Same as `composition`, from a model already in RAM (shared tensors counted once)."""
    out: dict[str, dict] = {}
    seen = set()
    for name, mod in model.named_modules():
        own = list(mod.named_parameters(recurse=False)) + list(mod.named_buffers(recurse=False))
        if not own:
            continue
        g = group_of(name, mod)
        for _, t in own:
            if t is None or id(t) in seen:
                continue
            seen.add(id(t))
            c = out.setdefault(g, {"params": 0, "bytes": 0, "tensors": 0})
            c["params"] += t.numel()
            c["bytes"] += t.numel() * t.element_size()
            c["tensors"] += 1
    return out


SHORT = {"attention": "attn", "mlp": "mlp", "experts": "moe", "lm_head": "head", "embeddings": "emb",
         "per_layer_embeddings": "ple", "vision_audio": "vis", "other": "other"}


def plan_label(plan: dict) -> str:
    """Compact name for logs and the status line, e.g. `plan[attn int8 · mlp int4 · emb int8 rows | act auto]`."""
    parts = [f"{SHORT[g]} {plan[g]}" for g in GROUPS if plan.get(g, "keep") != "keep"]
    return f"plan[{' · '.join(parts) or 'all keep'} | act {plan.get('act', 'auto')}]"
