"""Reversible CUDA kernel candidates and synchronized replay builders for `kernel_chooser`.

Host-safe on non-CUDA machines: optional GPU backends (`triton`, `helion`, `kernels`)
are imported lazily only inside CUDA candidate constructors or replay calls.
"""
from __future__ import annotations

import functools
import hashlib
import importlib
import importlib.metadata
import inspect
import sys
import time
from collections.abc import Callable, Sequence
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F

from .kernel_chooser import Candidate, Case, ModelKey, Replay, activate, choose

# Nominal datasheet memory bandwidth (GB/s) used solely to compute theoretical roofline bounds.
_NOMINAL_BANDWIDTH_GB_S: tuple[tuple[str, float], ...] = (
    ("H100", 3350.0),
    ("A100-SXM4-80GB", 2039.0),
    ("A100", 1555.0),
    ("RTX 4090", 1008.0),
    ("RTX 3090", 936.0),
    ("L4", 300.0),
    ("T4", 300.0),
)

_RMSNORM_STANDARD = frozenset({
    "RMSNorm",
    "LlamaRMSNorm",
    "Qwen2RMSNorm",
    "Qwen3RMSNorm",
    "MistralRMSNorm",
    "Lfm2RMSNorm",
    "FalconH1RMSNorm",
})

_RMSNORM_OFFSET = frozenset({
    "Qwen3_5RMSNorm",
    "GemmaRMSNorm",
    "Gemma2RMSNorm",
    "Gemma3RMSNorm",
})

_TRITON_CACHE: dict[str, Any] = {}
_HELION_CACHE: dict[tuple[str, bool], Any] = {}
hl: Any = None


def _pkg_version(dist: str) -> str:
    try:
        return importlib.metadata.version(dist)
    except Exception:
        return ""


def _nominal_bandwidth_gb_s(gpu_name: str) -> float | None:
    upper = (gpu_name or "").upper()
    for tag, bw in _NOMINAL_BANDWIDTH_GB_S:
        if tag.upper() in upper:
            return bw
    return None


def model_weight_bytes(model: torch.nn.Module | None) -> int:
    if model is None:
        return 0
    seen: set[int] = set()
    total = 0
    for tensor in (*model.parameters(), *model.buffers()):
        ptr = tensor.data_ptr() if tensor.numel() else id(tensor)
        if ptr in seen:
            continue
        seen.add(ptr)
        total += tensor.numel() * tensor.element_size()
    return int(total)


def _device_of(model: torch.nn.Module | None) -> torch.device:
    if model is not None:
        for t in (*model.parameters(), *model.buffers()):
            return t.device
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def cuda_environment(model: torch.nn.Module | None = None) -> dict[str, Any]:
    """Return physical device, library versions, nominal bandwidth, and weight footprint."""
    dev = _device_of(model)
    gpu_name = ""
    cc = ""
    vram_bytes = 0
    native_bf16 = False
    if dev.type == "cuda" and torch.cuda.is_available():
        idx = dev.index or 0
        props = torch.cuda.get_device_properties(idx)
        gpu_name = props.name
        cc = f"sm_{props.major}{props.minor}"
        vram_bytes = int(props.total_memory)
        native_bf16 = bool(torch.cuda.is_bf16_supported())
        device_label = f"cuda:{gpu_name}:{cc}"
    else:
        device_label = dev.type

    import transformers

    versions = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda or "",
        "cc": cc,
        "triton": _pkg_version("triton"),
        "kernels": _pkg_version("kernels"),
        "helion": _pkg_version("helion"),
        "flash_attn": _pkg_version("flash-attn"),
    }
    return {
        "device": device_label,
        "gpu_name": gpu_name,
        "cc": cc,
        "vram_bytes": vram_bytes,
        "native_bf16": native_bf16,
        "bandwidth_gb_s": _nominal_bandwidth_gb_s(gpu_name),
        "weight_bytes": model_weight_bytes(model),
        "versions": versions,
    }


def resolved_revision(model: torch.nn.Module | None, explicit: str = "") -> str:
    """Return checkpoint commit hash or deterministic structural weight fingerprint."""
    if explicit:
        return str(explicit)
    cfg = getattr(model, "config", None)
    commit = getattr(cfg, "_commit_hash", None) if cfg is not None else None
    if commit:
        return str(commit)
    if model is None:
        return ""
    h = hashlib.sha256()
    h.update(type(model).__name__.encode())
    for name, p in model.named_parameters():
        h.update(f"|{name}:{tuple(p.shape)}:{p.dtype}".encode())
    return f"fp-{h.hexdigest()[:16]}"


def build_cuda_model_key(
    model: torch.nn.Module | None,
    *,
    repo: str,
    revision: str = "",
    dtype: str = "bfloat16",
    cache_mode: str = "dynamic",
    draft_repo: str = "",
    extra_workload: tuple[Any, ...] = (),
) -> ModelKey:
    """Construct a cache-safe `ModelKey` matching `bistro_local.kernel_chooser`."""
    env = cuda_environment(model)
    workload: tuple[Any, ...] = (dtype, cache_mode, draft_repo or "plain", *extra_workload)
    return ModelKey(
        repo=repo,
        revision=resolved_revision(model, revision),
        device=env["device"],
        versions=env["versions"],
        workload=workload,
    )


def _save_forward(mod: Any) -> tuple[bool, Any]:
    return ("forward" in vars(mod), vars(mod).get("forward"))


def _restore_forward(mod: Any, saved: tuple[bool, Any]) -> None:
    had, fn = saved
    if had:
        mod.forward = fn
    else:
        vars(mod).pop("forward", None)


def _lazy_triton_kernels() -> tuple[Any, Any]:
    if "rmsnorm" in _TRITON_CACHE:
        return _TRITON_CACHE["rmsnorm"], _TRITON_CACHE["swiglu"]

    import triton
    import triton.language as tl

    @triton.jit
    def _rms_norm_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        stride_xm,
        n_cols,
        eps,
        weight_offset,
        CAST_BEFORE_WEIGHT: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < n_cols
        x = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=0.0)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0)
        x_f32 = x.to(tl.float32)
        mean_sq = tl.sum(x_f32 * x_f32, axis=0) / n_cols
        normed = x_f32 * tl.rsqrt(mean_sq + eps)
        if CAST_BEFORE_WEIGHT:
            y = normed.to(x.dtype) * w.to(x.dtype)
        else:
            y = (normed * (w.to(tl.float32) + weight_offset)).to(x.dtype)
        tl.store(y_ptr + row * stride_xm + cols, y, mask=mask)

    @triton.jit
    def _swiglu_kernel(
        g_ptr,
        u_ptr,
        y_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        g = tl.load(g_ptr + offs, mask=mask, other=0.0)
        u = tl.load(u_ptr + offs, mask=mask, other=0.0)
        g_f32 = g.to(tl.float32)
        # Preserve PyTorch `act_fn(gate) * up` dtype boundary.
        silu_g = (g_f32 * tl.sigmoid(g_f32)).to(g.dtype)
        tl.store(y_ptr + offs, silu_g * u, mask=mask)

    def triton_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float,
                        *, weight_offset: float = 0.0, cast_before_weight: bool = True) -> torch.Tensor:
        shape = x.shape
        n_cols = shape[-1]
        x_2d = x.reshape(-1, n_cols)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        w_flat = weight.contiguous()
        y = torch.empty(x_2d.shape, device=x_2d.device, dtype=x_2d.dtype)
        block_n = triton.next_power_of_2(n_cols)
        num_warps = 4 if block_n <= 1024 else 8
        _rms_norm_kernel[(x_2d.shape[0],)](
            x_2d,
            w_flat,
            y,
            x_2d.stride(0),
            n_cols,
            float(eps),
            float(weight_offset),
            CAST_BEFORE_WEIGHT=bool(cast_before_weight),
            BLOCK_N=block_n,
            num_warps=num_warps,
        )
        return y.reshape(shape)

    def triton_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        g = gate.contiguous()
        u = up.contiguous()
        y = torch.empty_like(g)
        n_elements = g.numel()
        block_size = 1024
        grid = (triton.cdiv(n_elements, block_size),)
        _swiglu_kernel[grid](g, u, y, n_elements, BLOCK_SIZE=block_size)
        return y

    _TRITON_CACHE["rmsnorm"] = triton_rms_norm
    _TRITON_CACHE["swiglu"] = triton_swiglu
    return triton_rms_norm, triton_swiglu


def _helion_decorator(helion_mod: Any, *, effort: str, static_shapes: bool) -> dict[str, Any]:
    sig = inspect.signature(helion_mod.kernel)
    kw: dict[str, Any] = {}
    if "backend" in sig.parameters:
        kw["backend"] = "triton"
    if "autotune_effort" in sig.parameters:
        kw["autotune_effort"] = effort
    if "static_shapes" in sig.parameters:
        kw["static_shapes"] = static_shapes
    return kw


def _lazy_helion_kernels(effort: str = "quick", static_shapes: bool = False) -> tuple[Any, Any]:
    key = (effort, static_shapes)
    if key in _HELION_CACHE:
        return _HELION_CACHE[key]

    global hl
    import helion
    import helion.language as _hl

    hl = _hl

    kw = _helion_decorator(helion, effort=effort, static_shapes=static_shapes)

    @helion.kernel(**kw)
    def _h_rmsnorm_plain(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        out = torch.empty_like(x)
        for rows in hl.tile(x.shape[0]):
            v = x[rows, :].to(torch.float32)
            normed = v * torch.rsqrt((v * v).mean(-1, keepdim=True) + eps)
            out[rows, :] = normed.to(x.dtype) * weight[:]
        return out

    @helion.kernel(**kw)
    def _h_rmsnorm_offset(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        out = torch.empty_like(x)
        for rows in hl.tile(x.shape[0]):
            v = x[rows, :].to(torch.float32)
            normed = v * torch.rsqrt((v * v).mean(-1, keepdim=True) + eps)
            out[rows, :] = (normed * (1.0 + weight[:].to(torch.float32))).to(x.dtype)
        return out

    @helion.kernel(**kw)
    def _h_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(gate)
        for rows in hl.tile(gate.shape[0]):
            g = gate[rows, :].to(torch.float32)
            silu = (g * torch.sigmoid(g)).to(gate.dtype)
            out[rows, :] = silu * up[rows, :]
        return out

    def helion_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float,
                        *, weight_offset: float = 0.0, cast_before_weight: bool = True) -> torch.Tensor:
        shape = x.shape
        x_2d = x.reshape(-1, shape[-1]).contiguous()
        w = weight.contiguous()
        if cast_before_weight and weight_offset == 0.0:
            y = _h_rmsnorm_plain(x_2d, w, float(eps))
        else:
            y = _h_rmsnorm_offset(x_2d, w, float(eps))
        return y.reshape(shape)

    def helion_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        shape = gate.shape
        g_2d = gate.reshape(-1, shape[-1]).contiguous()
        u_2d = up.reshape(-1, shape[-1]).contiguous()
        return _h_swiglu(g_2d, u_2d).reshape(shape)

    _HELION_CACHE[key] = (helion_rms_norm, helion_swiglu)
    return helion_rms_norm, helion_swiglu


def _discover_rmsnorms(model: torch.nn.Module) -> list[tuple[torch.nn.Module, float, float, bool]]:
    found: list[tuple[torch.nn.Module, float, float, bool]] = []
    for mod in model.modules():
        cls_name = type(mod).__name__
        w = getattr(mod, "weight", None)
        if not isinstance(w, torch.Tensor) or w.ndim != 1 or w.shape[0] > 8192:
            continue
        eps = getattr(mod, "variance_epsilon", getattr(mod, "eps", None))
        if eps is None:
            continue
        if cls_name in _RMSNORM_STANDARD:
            found.append((mod, float(eps), 0.0, True))
        elif cls_name in _RMSNORM_OFFSET:
            found.append((mod, float(eps), 1.0, False))
    return found


def find_rmsnorm_modules(model: torch.nn.Module) -> list[tuple[str, torch.nn.Module, float, float, bool]]:
    """Discover RMSNorm modules with (name, module, eps, weight_offset, cast_before_weight).

    Matches both canonical transformers classes (`_RMSNORM_STANDARD`, `_RMSNORM_OFFSET`)
    and generic `*RMSNorm` modules (excluding gated RMSNorms handled by FLA).
    """
    found: list[tuple[str, torch.nn.Module, float, float, bool]] = []
    for name, mod in model.named_modules():
        cls_name = type(mod).__name__
        low = cls_name.lower()
        if "gated" in low:
            continue
        w = getattr(mod, "weight", None)
        if not isinstance(w, torch.Tensor) or not w.is_floating_point() or w.ndim != 1 or w.shape[0] > 8192:
            continue
        eps = getattr(mod, "variance_epsilon", getattr(mod, "eps", None))
        if eps is None:
            continue
        if cls_name in _RMSNORM_STANDARD:
            found.append((name, mod, float(eps), 0.0, True))
        elif cls_name in _RMSNORM_OFFSET:
            found.append((name, mod, float(eps), 1.0, False))
        elif low.endswith("rmsnorm"):
            is_offset = ("gemma" in low or "qwen3_5" in low)
            found.append((name, mod, float(eps), 1.0 if is_offset else 0.0, not is_offset))
    return found


def find_rotary_modules(model: torch.nn.Module) -> list[tuple[Any, str]]:
    """Return unique host Python modules defining `apply_rotary_pos_emb` for `model`."""
    found: list[tuple[Any, str]] = []
    seen: set[int] = set()
    for mod in model.modules():
        pymod = sys.modules.get(type(mod).__module__)
        if pymod is None or id(pymod) in seen:
            continue
        if callable(getattr(pymod, "apply_rotary_pos_emb", None)):
            seen.add(id(pymod))
            found.append((pymod, "apply_rotary_pos_emb"))
    return found


def _discover_gated_rmsnorms(model: torch.nn.Module) -> list[tuple[torch.nn.Module, float, str]]:
    """Discover gated RMSNorm modules (e.g. Qwen3.5 / GatedDeltaNet `RMSNormGated`)."""
    found: list[tuple[torch.nn.Module, float, str]] = []
    for mod in model.modules():
        low = type(mod).__name__.lower()
        if "rmsnormgated" not in low and "gatedrmsnorm" not in low:
            continue
        w = getattr(mod, "weight", None)
        if not isinstance(w, torch.Tensor) or not w.is_floating_point() or w.ndim != 1:
            continue
        eps = getattr(mod, "variance_epsilon", getattr(mod, "eps", None))
        if eps is None:
            continue
        act = str(getattr(mod, "activation", "silu") or "silu")
        found.append((mod, float(eps), act))
    return found


def _is_silu_activation(act: Any) -> bool:
    if act is F.silu:
        return True
    name = type(act).__name__.lower()
    return "silu" in name


def _discover_swiglu_mlps(model: torch.nn.Module) -> list[torch.nn.Module]:
    found: list[torch.nn.Module] = []
    for mod in model.modules():
        if not (hasattr(mod, "gate_proj") and hasattr(mod, "up_proj") and hasattr(mod, "down_proj") and hasattr(mod, "act_fn")):
            continue
        if not _is_silu_activation(mod.act_fn):
            continue
        try:
            params = tuple(inspect.signature(type(mod).forward).parameters)
        except Exception:
            continue
        if params != ("self", "x") and params != ("self", "hidden_states"):
            continue
        found.append(mod)
    return found


def _aten_rms_exact(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    weight_offset: float = 0.0,
    cast_before_weight: bool = True,
) -> torch.Tensor:
    if weight_offset:
        w = (weight.float() + float(weight_offset)).to(hidden_states.dtype)
        return F.rms_norm(hidden_states, (weight.shape[0],), w, float(eps))
    if cast_before_weight:
        return F.rms_norm(hidden_states, (weight.shape[0],), None, float(eps)) * weight
    return F.rms_norm(hidden_states, (weight.shape[0],), weight, float(eps))


def _load_hub_activation() -> Any:
    return _hub("activation", 1)


def _hub(repo: str, version: int):
    import kernels as hub_kernels

    return hub_kernels.get_kernel(f"kernels-community/{repo}", version=version)


def _make_leaf_patcher(
    rms_builder: Callable[[], Callable[..., torch.Tensor]] | None,
    swiglu_builder: Callable[[], Callable[..., torch.Tensor]] | None,
    *,
    warmup_on_install: bool = False,
) -> Callable[[torch.nn.Module], Callable[[], None]]:
    def install(model: torch.nn.Module) -> Callable[[], None]:
        rms_fn = rms_builder() if rms_builder is not None else None
        swiglu_fn = swiglu_builder() if swiglu_builder is not None else None
        rms_targets = _discover_rmsnorms(model) if rms_fn is not None else []
        mlp_targets = _discover_swiglu_mlps(model) if swiglu_fn is not None else []
        if not rms_targets and not mlp_targets:
            raise RuntimeError("No compatible RMSNorm or SwiGLU MLP modules found")

        saved: list[tuple[torch.nn.Module, tuple[bool, Any]]] = []
        try:
            for mod, eps, weight_offset, cast_before in rms_targets:
                prev = _save_forward(mod)
                orig = mod.forward
                weight = mod.weight

                def _rms_forward(hidden_states: torch.Tensor, _orig=orig, _w=weight, _eps=eps,
                                 _off=weight_offset, _cast=cast_before) -> torch.Tensor:
                    if not hidden_states.is_cuda or (
                        torch.is_grad_enabled() and (hidden_states.requires_grad or _w.requires_grad)
                    ):
                        return _orig(hidden_states)
                    return rms_fn(hidden_states, _w, _eps, weight_offset=_off, cast_before_weight=_cast)

                mod.forward = _rms_forward
                saved.append((mod, prev))

            for mlp in mlp_targets:
                prev = _save_forward(mlp)
                orig = mlp.forward

                def _mlp_forward(x: torch.Tensor, _mlp=mlp, _orig=orig) -> torch.Tensor:
                    if not x.is_cuda or torch.is_grad_enabled() and (
                        x.requires_grad or any(p.requires_grad for p in _mlp.parameters())
                    ):
                        return _orig(x)
                    fused = swiglu_fn(_mlp.gate_proj(x), _mlp.up_proj(x))
                    return _mlp.down_proj(fused)

                mlp.forward = _mlp_forward
                saved.append((mlp, prev))

            if warmup_on_install:
                dev = _device_of(model)
                if dev.type == "cuda":
                    dtype = next((p.dtype for p in model.parameters() if p.is_floating_point()), torch.bfloat16)
                    seen_widths: set[tuple[int, float, bool]] = set()
                    for mod, eps, off, cast in rms_targets:
                        key = (int(mod.weight.shape[0]), off, cast)
                        if key in seen_widths:
                            continue
                        seen_widths.add(key)
                        sample_x = torch.randn((1, key[0]), device=dev, dtype=dtype)
                        rms_fn(sample_x, mod.weight, eps, weight_offset=off, cast_before_weight=cast)
                    if mlp_targets:
                        w = int(mlp_targets[0].gate_proj.out_features)
                        sample_g = torch.randn((1, w), device=dev, dtype=dtype)
                        swiglu_fn(sample_g, sample_g)
                    _sync_if_cuda(dev)
        except Exception:
            for mod, prev in reversed(saved):
                _restore_forward(mod, prev)
            raise

        def undo() -> None:
            for mod, prev in reversed(saved):
                _restore_forward(mod, prev)

        return undo

    return install


def _make_attn_installer(impl: str) -> Callable[[torch.nn.Module], Callable[[], None]]:
    def install(model: torch.nn.Module) -> Callable[[], None]:
        if not hasattr(model, "set_attn_implementation"):
            raise RuntimeError("Model does not support `set_attn_implementation`")
        prev = getattr(model.config, "_attn_implementation", None)
        model.set_attn_implementation(impl)

        def undo() -> None:
            if prev is not None:
                model.set_attn_implementation(prev)

        return undo

    return install


# Verified Hugging Face Kernels Hub per-op catalog for Colab torch 2.14+cu130 (x86_64 Linux).
# Build trees verified against https://huggingface.co/api/kernels/kernels-community/* (2026-11-26).
PER_OP_CATALOG: dict[str, tuple[dict[str, Any], ...]] = {
    "rmsnorm": (
        {"id": "hub_liger_rms", "repo": "kernels-community/liger-kernels", "version": 4, "min_sm": 75, "build": "torch-cuda"},
        {"id": "hub_layer_norm", "repo": "kernels-community/layer-norm", "version": 1, "min_sm": 80, "build": "torch214-cu130"},
        {"id": "hub_tinygrad_rms", "repo": "kernels-community/tinygrad-rms", "version": 1, "min_sm": 80, "build": "torch214-cu130"},
        {"id": "aten_rms_exact", "repo": "torch", "version": 0, "min_sm": 70, "build": "builtin"},
    ),
    "swiglu": (
        {"id": "hub_liger_swiglu", "repo": "kernels-community/liger-kernels", "version": 4, "min_sm": 75, "build": "torch-cuda"},
        {"id": "hub_activation_silu_mul", "repo": "kernels-community/activation", "version": 1, "min_sm": 75, "build": "torch-stable-abi210-cu130"},
    ),
    "attention": (
        {"id": "hub_flash_attn2", "repo": "kernels-community/flash-attn2", "version": 4, "min_sm": 80, "build": "torch-stable-abi210-cu130"},
    ),
    "rotary": (
        {"id": "hub_rotary", "repo": "kernels-community/rotary", "version": 2, "min_sm": 80, "build": "torch214-cu130"},
        {"id": "hub_liger_rotary", "repo": "kernels-community/liger-kernels", "version": 4, "min_sm": 75, "build": "torch-cuda"},
    ),
    "gdn": (
        {"id": "hub_fla", "repo": "kernels-community/fla", "version": 2, "min_sm": 75, "build": "torch-cuda"},
    ),
    "causal_conv1d": (
        {"id": "hub_causal_conv1d", "repo": "kernels-community/causal-conv1d", "version": 3, "min_sm": 75, "build": "torch-stable-abi210-cu130"},
    ),
    "mamba": (
        {"id": "hub_mamba_ssm", "repo": "kernels-community/mamba-ssm", "version": 5, "min_sm": 80, "build": "torch214-cu130"},
    ),
    "fp8_linear": (
        {"id": "hub_finegrained_fp8", "repo": "kernels-community/finegrained-fp8", "version": 4, "min_sm": 89, "build": "torch-cuda"},
        {"id": "hub_fp8_fbgemm", "repo": "kernels-community/fp8-fbgemm", "version": 1, "min_sm": 89, "build": "torch-cuda"},
    ),
}


def _hub_attr(mod: Any, *paths: str) -> Any:
    for path in paths:
        cur = mod
        ok = True
        for part in path.split("."):
            cur = getattr(cur, part, None)
            if cur is None:
                ok = False
                break
        if ok and cur is not None:
            return cur
    return None


def _wrap_fla_symbol(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Adapt transformers `cu_seq_lens_q` kwarg to FLA's `cu_seqlens` (mirrors fla@v2/layers.py)."""
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        if "cu_seq_lens_q" in kwargs and "cu_seqlens" not in kwargs:
            kwargs["cu_seqlens"] = kwargs.pop("cu_seq_lens_q")
        return fn(*args, **kwargs)
    return wrapped


def _wrap_causal_conv1d_fn(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Adapt transformers kwargs (`seq_idx` + extra kwargs) to causal-conv1d@v3."""
    @functools.wraps(fn)
    def wrapped(hidden_states, weight, bias=None, activation=None, **kwargs):
        seq_idx = kwargs.pop("seq_idx", None)
        return fn(x=hidden_states, weight=weight, bias=bias, activation=activation, seq_idx=seq_idx)
    return wrapped


def _make_hub_symbols_installer(repo, version, modules, mapping, *, require_cuda: bool = True):
    """Bind published operators to the upstream call sites used by this model."""
    def install(model):
        bundle = _hub(repo, version)
        bindings = {name: _hub_attr(bundle, exported) for name, exported in mapping.items()}
        missing = [k for k, v in bindings.items() if v is None]
        if missing:
            raise AttributeError(f"kernels-community/{repo}@v{version} missing exports: {missing}")
        old = [(mod, name, getattr(mod, name)) for mod in modules for name in bindings if hasattr(mod, name)]
        for mod, name, original in old:
            symbol = bindings[name]
            if name == "apply_rotary_pos_emb":
                wrapped = _partial_rotary(symbol, original, require_cuda=require_cuda)
            elif repo == "fla" and name in ("chunk_gated_delta_rule", "fused_recurrent_gated_delta_rule"):
                wrapped = _wrap_fla_symbol(symbol)
            elif repo == "causal-conv1d" and name == "causal_conv1d_fn":
                wrapped = _wrap_causal_conv1d_fn(symbol)
            else:
                wrapped = symbol
            setattr(mod, name, wrapped)

        def undo():
            for mod, name, value in reversed(old):
                setattr(mod, name, value)

        return undo
    return install


def _make_fla_installer(modules, mapping, *, require_cuda: bool = True):
    """Install FLA GDN functions AND `FusedRMSNormGated` on gated RMSNorm submodules."""
    sym_installer = _make_hub_symbols_installer("fla", 2, modules, mapping, require_cuda=require_cuda) if mapping else None

    def install(model):
        undos: list[Callable[[], None]] = []
        try:
            if sym_installer is not None:
                undos.append(sym_installer(model))
            gated_mods = _discover_gated_rmsnorms(model)
            if gated_mods:
                bundle = _hub("fla", 2)
                norm_fn = _hub_attr(bundle, "modules.fused_norm_gate.rms_norm_gated", "rms_norm_gated")
                norm_cls = _hub_attr(bundle, "layers.FusedRMSNormGated")
                if norm_fn is not None or norm_cls is not None:
                    saved: list[tuple[torch.nn.Module, tuple[bool, Any]]] = []
                    for mod, eps, act in gated_mods:
                        prev = _save_forward(mod)
                        orig = mod.forward

                        def _gated_fwd(
                            hidden_states,
                            gate=None,
                            _m=mod,
                            _orig=orig,
                            _eps=eps,
                            _act=act,
                            _fn=norm_fn,
                            _cls=norm_cls,
                        ):
                            if require_cuda and not hidden_states.is_cuda:
                                return _orig(hidden_states, gate)
                            if _fn is not None:
                                return _fn(
                                    hidden_states, gate, _m.weight, None, _act,
                                    residual=None, eps=_eps, prenorm=False, residual_in_fp32=False,
                                )
                            return _cls.forward(_m, hidden_states, gate)

                        mod.forward = _gated_fwd
                        saved.append((mod, prev))

                    def _undo_gated():
                        for mod, prev in reversed(saved):
                            _restore_forward(mod, prev)

                    undos.append(_undo_gated)
        except Exception:
            for fn in reversed(undos):
                try:
                    fn()
                except Exception:
                    pass
            raise

        def undo():
            for fn in reversed(undos):
                try:
                    fn()
                except Exception:
                    pass

        return undo
    return install


def _partial_rotary(kernel, eager, *, require_cuda: bool = False):
    """Wrap a full-dim RoPE kernel to handle both 5-arg and 6-arg `position_ids` + partial rotary dims."""
    def apply(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
        if isinstance(position_ids, int):
            unsqueeze_dim = position_ids
            position_ids = None
        dims = int(cos.shape[-1])
        if (
            (require_cuda and not q.is_cuda)
            or dims == 0
            or dims % 2
            or dims > min(q.shape[-1], k.shape[-1])
        ):
            if position_ids is not None:
                return eager(q, k, cos, sin, position_ids, unsqueeze_dim)
            return eager(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)
        q_in = q[..., :dims].contiguous()
        k_in = k[..., :dims].contiguous()
        try:
            q_rot, k_rot = kernel(q_in, k_in, cos, sin, unsqueeze_dim=unsqueeze_dim)
        except TypeError:
            q_rot, k_rot = kernel(q_in, k_in, cos, sin, unsqueeze_dim)
        if q.shape[-1] == k.shape[-1] == dims:
            return q_rot, k_rot
        return torch.cat((q_rot, q[..., dims:]), dim=-1), torch.cat((k_rot, k[..., dims:]), dim=-1)

    return apply


def _finegrained_fp8_installer(model):
    from transformers.integrations import finegrained_fp8 as integration

    hub = _hub("finegrained-fp8", 4)
    candidate = integration.FineGrainedFP8(matmul=hub.matmul_2d, batched_matmul=hub.matmul_batched,
                                            grouped_matmul=hub.matmul_grouped)
    prior = integration.load_finegrained_fp8_kernel
    integration.load_finegrained_fp8_kernel = lambda: candidate

    def undo():
        integration.load_finegrained_fp8_kernel = prior

    return undo


def _hub_rms_builder(repo):
    if repo == "liger-kernels":
        bundle = _hub(repo, 4)
        rms_fn = _hub_attr(bundle, "rms_norm.LigerRMSNormFunction", "layers.LigerRMSNormFunction", "LigerRMSNormFunction")
        if rms_fn is None:
            raise AttributeError("kernels-community/liger-kernels@v4 missing LigerRMSNormFunction")

        def apply(x, weight, eps, *, weight_offset=0., cast_before_weight=False):
            mode = "gemma" if (weight_offset != 0.0 or not cast_before_weight) else "llama"
            w = weight if weight.dtype == x.dtype else weight.to(x.dtype)
            return rms_fn.apply(x.contiguous(), w, float(eps), float(weight_offset), mode, False, None)

        return apply
    if repo == "tinygrad-rms":
        norm = _hub(repo, 1).tinygrad_rms_norm_simple

        def apply(x, weight, eps, *, weight_offset=0., cast_before_weight=False):
            w = (weight.float() + float(weight_offset)).to(x.dtype) if weight_offset else weight.to(x.dtype)
            return norm(x.contiguous(), float(eps)) * w
    else:
        norm = _hub(repo, 1).layers.LlamaRMSNorm.forward

        def apply(x, weight, eps, *, weight_offset=0., cast_before_weight=False):
            w = (weight.float() + float(weight_offset)).to(x.dtype) if weight_offset else weight.to(x.dtype)
            owner = SimpleNamespace(weight=w, variance_epsilon=float(eps))
            dims = x.shape
            return norm(owner, x.contiguous().reshape(1, -1, dims[-1])).reshape(dims)

    return apply


def _hub_liger_swiglu_builder():
    bundle = _hub("liger-kernels", 4)
    fn = _hub_attr(bundle, "swiglu.LigerSiLUMulFunction", "layers.LigerSiLUMulFunction", "LigerSiLUMulFunction")
    if fn is None:
        raise AttributeError("kernels-community/liger-kernels@v4 missing LigerSiLUMulFunction")
    return lambda g, u, _fn=fn: _fn.apply(g, u)


def _make_published_flash2_installer():
    def install(model):
        from transformers import AttentionInterface
        from transformers.integrations.flash_attention import flash_attention_forward
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
        from transformers import modeling_flash_attention_utils as fa

        hub = _hub("flash-attn2", 4)
        name = "bistro_flash_attn2"
        AttentionInterface.register(name, flash_attention_forward)
        ALL_MASK_ATTENTION_FUNCTIONS.register(name, ALL_MASK_ATTENTION_FUNCTIONS["flash_attention_2"])
        fields = ("_loaded_implementation", "_flash_fn", "_flash_varlen_fn", "_flash_with_kvcache_fn",
                  "_pad_fn", "_unpad_fn", "_process_flash_kwargs_fn", "_process_with_kvcache_kwargs_fn")
        previous = {k: getattr(fa, k) for k in fields}
        rewind = _make_attn_installer(name)
        original = fa._lazy_imports

        def load(implementation, *args, **kwargs):
            if implementation != name:
                return original(implementation, *args, **kwargs)
            return (hub.flash_attn_func, hub.flash_attn_varlen_func, hub.flash_attn_with_kvcache,
                    fa._pad_input, fa._unpad_input)

        fa._lazy_imports = load
        try:
            undo_attn = rewind(model)
        except Exception:
            fa._lazy_imports = original
            for field, value in previous.items():
                setattr(fa, field, value)
            raise

        def undo():
            try:
                undo_attn()
            finally:
                fa._lazy_imports = original
                for field, value in previous.items():
                    setattr(fa, field, value)

        return undo
    return install


def compose_candidates(
    candidates: Sequence[Candidate],
    *,
    id: str = "hub_per_op_map",
    label: str = "Hub per-op kernel map",
    hook_safe: bool | None = None,
    best_effort: bool = False,
) -> Candidate:
    """Compose non-overlapping per-op Candidates into one reversible atomic Candidate."""
    parts = list(candidates)
    if not parts:
        raise ValueError("compose_candidates requires at least one candidate")

    def install(model: torch.nn.Module) -> Callable[[], None]:
        undos: list[Callable[[], None]] = []
        installed_ids: list[str] = []
        try:
            for cand in parts:
                try:
                    undos.append(cand.install(model))
                    installed_ids.append(cand.id)
                except Exception:
                    if best_effort:
                        continue
                    raise
            if not undos:
                raise RuntimeError(f"{id}: no component candidates succeeded")
        except Exception:
            for fn in reversed(undos):
                try:
                    fn()
                except Exception:
                    pass
            raise

        def undo() -> None:
            first_err: Exception | None = None
            for fn in reversed(undos):
                try:
                    fn()
                except Exception as exc:
                    if first_err is None:
                        first_err = exc
            if first_err is not None:
                raise first_err

        undo.installed_ids = tuple(installed_ids)  # type: ignore[attr-defined]
        return undo

    combined_version = "+".join(f"{c.id}@{c.version}" for c in parts)
    targets = tuple(dict.fromkeys(t for c in parts for t in getattr(c, "targets", ("host",))))
    return Candidate(
        id=id,
        label=label,
        version=combined_version,
        install=install,
        hook_safe=all(c.hook_safe for c in parts) if hook_safe is None else bool(hook_safe),
        targets=targets or ("host",),
    )


def recommended_hub_op_map(
    model: torch.nn.Module,
    *,
    capability: int = 89,
    available_ids: Sequence[str] | None = None,
) -> list[dict[str, str]]:
    """Select one non-overlapping Hub/ATen arm per applicable op slot for `model`."""
    avail = set(available_ids) if available_ids is not None else None

    def pick(op: str, preferred: Sequence[str]) -> dict[str, str] | None:
        for cid in preferred:
            if avail is None or cid in avail:
                return {"op": op, "candidate_id": cid}
        return None

    chosen: list[dict[str, str]] = []
    if _discover_rmsnorms(model):
        row = pick("rmsnorm", ("aten_rms_exact", "hub_liger_rms", "hub_layer_norm", "hub_tinygrad_rms"))
        if row:
            chosen.append(row)
    if _discover_swiglu_mlps(model):
        row = pick("swiglu", ("hub_liger_swiglu", "hub_activation_silu_mul"))
        if row:
            chosen.append(row)
    if capability >= 80 and hasattr(model, "set_attn_implementation"):
        row = pick("attention", ("hub_flash_attn2",))
        if row:
            chosen.append(row)
    if find_rotary_modules(model):
        row = pick("rotary", ("hub_rotary", "hub_liger_rotary") if capability >= 80 else ("hub_liger_rotary",))
        if row:
            chosen.append(row)
    mod_names = {type(m).__module__ for m in model.modules()}
    host_mods = [sys.modules[n] for n in sorted(mod_names) if n in sys.modules]
    if _discover_gated_rmsnorms(model) or any(
        hasattr(m, "chunk_gated_delta_rule") or hasattr(m, "fused_recurrent_gated_delta_rule") for m in host_mods
    ):
        row = pick("gdn", ("hub_fla",))
        if row:
            chosen.append(row)
    if any(hasattr(m, "causal_conv1d_fn") or hasattr(m, "causal_conv1d_update") for m in host_mods):
        row = pick("causal_conv1d", ("hub_causal_conv1d",))
        if row:
            chosen.append(row)
    if capability >= 80 and any(hasattr(m, "mamba_inner_fn") or hasattr(m, "mamba_selective_scan") for m in host_mods):
        row = pick("mamba", ("hub_mamba_ssm",))
        if row:
            chosen.append(row)
    if capability >= 89 and "transformers.integrations.finegrained_fp8" in mod_names:
        row = pick("fp8_linear", ("hub_finegrained_fp8",))
        if row:
            chosen.append(row)
    return chosen


def _published_op_arms(model, capability, versions, timings):
    names = {type(mod).__module__ for mod in model.modules()}
    modules = [sys.modules[name] for name in sorted(names) if name in sys.modules]
    rotary_mods = [pm for pm, _ in find_rotary_modules(model)]
    arms = []

    def add(ident, repo, version, label, installer, hook_safe=False):
        arms.append(Candidate(id=ident, label=label, version=f"kernels:{versions['kernels']}|{repo}:v{version}",
                              install=installer, setup_seconds=timings.get(ident, ()),
                              hook_safe=hook_safe, targets=("host", "bytes")))

    # Universal Triton liger-kernels@v4 works on both T4 (sm75) and L4 (sm89+)
    if capability >= 75:
        if _discover_rmsnorms(model):
            add("hub_liger_rms", "liger-kernels", 4, "Hub liger-kernels RMSNorm",
                _make_leaf_patcher(functools.partial(_hub_rms_builder, "liger-kernels"), None), hook_safe=True)
        if _discover_swiglu_mlps(model):
            add("hub_liger_swiglu", "liger-kernels", 4, "Hub liger-kernels SwiGLU (zero-copy)",
                _make_leaf_patcher(None, _hub_liger_swiglu_builder), hook_safe=False)
        if rotary_mods:
            add("hub_liger_rotary", "liger-kernels", 4, "Hub liger-kernels RoPE",
                _make_hub_symbols_installer("liger-kernels", 4, rotary_mods, {"apply_rotary_pos_emb": "liger_rotary_pos_emb"}))

    if capability >= 80:
        if _discover_rmsnorms(model):
            for repo in ("layer-norm", "tinygrad-rms"):
                add("hub_" + repo.replace("-", "_"), repo, 1, f"Hub {repo} RMSNorm",
                    _make_leaf_patcher(functools.partial(_hub_rms_builder, repo), None), hook_safe=True)
        add("hub_flash_attn2", "flash-attn2", 4, "Hub FlashAttention-2", _make_published_flash2_installer())
    if capability >= 89 and "transformers.integrations.finegrained_fp8" in names:
        add("hub_finegrained_fp8", "finegrained-fp8", 4, "Hub fine-grained FP8 GEMM", _finegrained_fp8_installer, hook_safe=True)
    if capability == 89 and not getattr(model, "is_quantized", False):
        add("hub_fp8_fbgemm", "fp8-fbgemm", 1, "Hub rowwise FP8 quantizer + CUTLASS GEMM",
            make_fp8_candidate(model, mode="hub_fbgemm").install)

    # FLA (universal Triton, sm >= 75) + causal-conv1d (cu130 ABI, sm >= 75)
    fla_map = {"chunk_gated_delta_rule": "chunk_gated_delta_rule",
               "fused_recurrent_gated_delta_rule": "fused_recurrent_gated_delta_rule"}
    fla_present = {k: v for k, v in fla_map.items() if any(hasattr(mod, k) for mod in modules)}
    if capability >= 75 and (fla_present or _discover_gated_rmsnorms(model)):
        add("hub_fla", "fla", 2, "Hub FLA GatedDeltaNet + FusedRMSNormGated",
            _make_fla_installer(modules, fla_present))

    conv_map = {"causal_conv1d_fn": "causal_conv1d_fn", "causal_conv1d_update": "causal_conv1d_update"}
    conv_present = {k: v for k, v in conv_map.items() if any(hasattr(mod, k) for mod in modules)}
    if capability >= 75 and conv_present:
        add("hub_causal_conv1d", "causal-conv1d", 3, "Hub causal-conv1d",
            _make_hub_symbols_installer("causal-conv1d", 3, modules, conv_present))

    symbols = (
        ("rotary", 2, {"apply_rotary_pos_emb": "apply_rotary_transformers"}),
        ("mamba-ssm", 5, {"mamba_inner_fn": "mamba_inner_fn", "mamba_selective_scan": "selective_scan_fn",
                          "mamba_selective_state_update": "selective_state_update",
                          "mamba_split_conv1d_scan_combined": "mamba_split_conv1d_scan_combined",
                          "mamba_chunk_scan_combined": "mamba_chunk_scan_combined"}),
    )
    for repo, version, mapping in symbols:
        target_mods = rotary_mods if repo == "rotary" else modules
        present = {name: export for name, export in mapping.items() if any(hasattr(mod, name) for mod in target_mods)}
        if capability >= 80 and present:
            add("hub_" + repo.replace("-", "_"), repo, version, f"Hub {repo}",
                _make_hub_symbols_installer(repo, version, target_mods, present))
    return arms


def _clone_model_output(out: Any) -> Any:
    if isinstance(out, torch.Tensor):
        return out.clone()
    if isinstance(out, tuple):
        return tuple(v.clone() if isinstance(v, torch.Tensor) else v for v in out)
    if isinstance(out, dict):
        cloned = {
            k: (v.clone() if k == "logits" and isinstance(v, torch.Tensor) else v)
            for k, v in out.items()
        }
        try:
            return type(out)(**cloned)
        except Exception:
            return cloned
    return out


def _clone_dynamic_cache(cache: Any) -> None:
    if cache is None or not hasattr(cache, "layers"):
        return
    for layer in cache.layers:
        if getattr(layer, "is_initialized", False) and not hasattr(layer, "max_cache_len"):
            if isinstance(getattr(layer, "keys", None), torch.Tensor):
                layer.keys = layer.keys.clone()
            if isinstance(getattr(layer, "values", None), torch.Tensor):
                layer.values = layer.values.clone()


def _cache_has_uninitialized_static(cache: Any) -> bool:
    if cache is None:
        return False
    for layer in getattr(cache, "layers", ()):
        if hasattr(layer, "max_cache_len") and not getattr(layer, "is_initialized", True):
            return True
    return False


def _ensure_static_addresses(cache: Any) -> None:
    mark = getattr(getattr(torch, "_dynamo", None), "mark_static_address", None)
    if mark is None or cache is None:
        return
    for layer in getattr(cache, "layers", ()):
        if not hasattr(layer, "max_cache_len") or not getattr(layer, "is_initialized", False):
            continue
        for attr in ("keys", "values", "cumulative_length"):
            t = getattr(layer, attr, None)
            if isinstance(t, torch.Tensor):
                mark(t)


def _make_compile_installer(
    compiled_cache: dict[tuple[Any, ...], Callable[..., Any]],
    *,
    mode: str,
    use_static_cache: bool,
    cache_len: int,
    decode_only: bool = True,
) -> Callable[[torch.nn.Module], Callable[[], None]]:
    def install(model: torch.nn.Module) -> Callable[[], None]:
        had_fwd, prev_fwd = _save_forward(model)
        gen_cfg = getattr(model, "generation_config", None)
        had_cache_impl = gen_cfg is not None and hasattr(gen_cfg, "cache_implementation")
        prev_cache_impl = getattr(gen_cfg, "cache_implementation", None)
        prev_max_len = getattr(gen_cfg, "max_cache_len", None) if gen_cfg is not None else None
        mark_step = getattr(getattr(torch, "compiler", None), "cudagraph_mark_step_begin", None)

        base_forward = model.forward
        key = (
            f"{mode}|static={use_static_cache}|deconly={decode_only}",
            id(model),
            id(getattr(base_forward, "__func__", base_forward)),
        )
        try:
            compiled = compiled_cache.get(key)
            if compiled is None:
                compiled = torch.compile(
                    base_forward,
                    mode=mode,
                    dynamic=not use_static_cache,
                    fullgraph=False,
                )
                compiled_cache[key] = compiled

            use_cg = mode == "reduce-overhead"

            def _guarded_forward(*args: Any, **kwargs: Any) -> Any:
                past = kwargs.get("past_key_values")
                ids = kwargs.get("input_ids") if "input_ids" in kwargs else (args[0] if args else None)
                seq_len = int(ids.shape[-1]) if isinstance(ids, torch.Tensor) and ids.ndim >= 1 else 2

                # Run prefill and uninitialized StaticCache setup outside Dynamo so
                # StaticLayer.lazy_initialization calls mark_static_address cleanly.
                if (decode_only or use_cg or use_static_cache) and (
                    past is None or seq_len != 1 or _cache_has_uninitialized_static(past)
                ):
                    out = base_forward(*args, **kwargs)
                    if use_static_cache:
                        _ensure_static_addresses(past)
                    return out

                if use_cg and mark_step is not None and _device_of(model).type == "cuda":
                    mark_step()
                out = compiled(*args, **kwargs)
                if use_cg:
                    cloned = _clone_model_output(out)
                    del out
                    if not use_static_cache:
                        _clone_dynamic_cache(past)
                    return cloned
                return out

            model.forward = _guarded_forward if (use_cg or use_static_cache) else compiled
            if use_static_cache:
                if gen_cfg is None:
                    raise RuntimeError("StaticCache mode requires `model.generation_config`")
                gen_cfg.cache_implementation = "static"
                gen_cfg.max_cache_len = int(cache_len)
        except Exception:
            _restore_forward(model, (had_fwd, prev_fwd))
            if hasattr(model, "_bistro_static_cache"):
                delattr(model, "_bistro_static_cache")
            if gen_cfg is not None and had_cache_impl:
                gen_cfg.cache_implementation = prev_cache_impl
                gen_cfg.max_cache_len = prev_max_len
            raise

        def undo() -> None:
            _restore_forward(model, (had_fwd, prev_fwd))
            if hasattr(model, "_bistro_static_cache"):
                delattr(model, "_bistro_static_cache")
            if gen_cfg is not None and had_cache_impl:
                gen_cfg.cache_implementation = prev_cache_impl
                gen_cfg.max_cache_len = prev_max_len

        return undo

    return install


def verify_hooks_under_arm(
    model: torch.nn.Module,
    candidate: Candidate,
    sample_ids: torch.Tensor,
) -> tuple[bool, dict[str, Any]]:
    """Verify descendant capture sites (`bistro.interp.hooks`) & backward hooks stay active."""
    from bistro.interp.hooks import locate, site_target

    sites = locate(model)
    fired: list[str] = []
    grad_fired = False
    handles = []
    was_training = model.training
    undo = None
    try:
        model.eval()
        undo = candidate.install(model)
        layer_idx = sites.n_layers - 1 if sites.n_layers else 0
        for site in ("resid_pre", "attn_out", "mlp_post", "mlp_out", "resid_post"):
            mod, kind = site_target(sites, layer_idx, site)
            if kind == "pre":
                handles.append(mod.register_forward_pre_hook(lambda *_a, _s=site: fired.append(_s)))
            else:
                handles.append(mod.register_forward_hook(lambda *_a, _s=site: fired.append(_s)))

        target_param = next((p for p in model.parameters() if p.is_floating_point()), None)
        if target_param is not None:
            block = sites.blocks[layer_idx]
            handles.append(block.register_full_backward_hook(lambda *_a: _mark_grad()))

        def _mark_grad() -> None:
            nonlocal grad_fired
            grad_fired = True

        out = model(input_ids=sample_ids.to(_device_of(model)), use_cache=False)
        logits = getattr(out, "logits", out[0])
        if target_param is not None and logits.requires_grad:
            logits[:, -1, :].float().sum().backward()
            model.zero_grad(set_to_none=True)
        else:
            grad_fired = True

        expected = ["resid_pre", "attn_out", "mlp_post", "mlp_out", "resid_post"]
        ok = all(s in fired for s in expected) and grad_fired
        return ok, {"fired": fired, "backward_ok": grad_fired}
    except Exception as exc:
        return False, {"error": f"{type(exc).__name__}: {exc}", "fired": fired}
    finally:
        for h in handles:
            try:
                h.remove()
            except Exception:
                pass
        if undo is not None:
            try:
                undo()
            except Exception:
                pass
        model.train(was_training)


def build_cuda_candidates(
    model: torch.nn.Module,
    *,
    cache_len: int = 1024,
    include_hub: bool = True,
    include_compile: bool = True,
    include_triton: bool = True,
    include_helion: bool = True,
    helion_effort: str = "quick",
    prove_hooks: bool = False,
    sample_ids: torch.Tensor | None = None,
    setup_timings: dict[str, tuple[tuple[str, float], ...]] | None = None,
) -> list[Candidate]:
    """Construct reversible CUDA candidate arms matching `kernel_chooser.Candidate`."""
    env = cuda_environment(model)
    v = env["versions"]
    timings = setup_timings or {}
    compiled_cache: dict[tuple[str, int], Callable[..., Any]] = {}
    arms: list[Candidate] = []

    cur_attn = getattr(getattr(model, "config", None), "_attn_implementation", None)
    if cur_attn and cur_attn != "sdpa":
        arms.append(Candidate(
            id="attn_sdpa",
            label="SDPA",
            version=f"torch:{v['torch']}",
            install=_make_attn_installer("sdpa"),
            setup_seconds=timings.get("attn_sdpa", ()),
            hook_safe=True,
        ))

    if hasattr(F, "rms_norm") and _discover_rmsnorms(model):
        arms.append(Candidate(
            id="aten_rms_exact",
            label="PyTorch ATen RMSNorm (exact)",
            version=f"torch:{v['torch']}|aten_rms_norm",
            install=_make_leaf_patcher(lambda: _aten_rms_exact, None),
            setup_seconds=timings.get("aten_rms_exact", ()),
            hook_safe=True,
            targets=("host",),
            expected_reduction=0.35,
        ))

    if include_hub and v["kernels"]:
        if _discover_swiglu_mlps(model):
            arms.append(Candidate(
                id="hub_activation_silu_mul",
                label="Hub kernels-community/activation (silu_and_mul)",
                version=f"kernels:{v['kernels']}|activation:v1",
                install=_make_leaf_patcher(
                    None,
                    lambda: (
                        lambda g, u, _k=_load_hub_activation(): _k.silu_and_mul(
                            torch.empty_like(g), torch.cat([g, u], dim=-1)
                        )
                    ),
                ),
                setup_seconds=timings.get("hub_activation_silu_mul", ()),
                hook_safe=False,
                targets=("host",),
                expected_reduction=0.25,
            ))
        cap_int = int((env.get("cc") or "sm_0").removeprefix("sm_"))
        arms.extend(_published_op_arms(model, cap_int, v, timings))
        by_id = {c.id: c for c in arms}
        op_map = recommended_hub_op_map(model, capability=cap_int, available_ids=tuple(by_id))
        map_parts = [by_id[row["candidate_id"]] for row in op_map if row["candidate_id"] in by_id]
        if len(map_parts) >= 2:
            arms.append(compose_candidates(
                map_parts,
                id="hub_per_op_map",
                label="Hub per-op map (" + " + ".join(r["op"] + ":" + r["candidate_id"] for r in op_map) + ")",
            ))

    if include_compile:
        arms.append(Candidate(
            id="compile_default",
            label="torch.compile · default",
            version=f"torch:{v['torch']}|mode=default|dynamic=True",
            install=_make_compile_installer(compiled_cache, mode="default", use_static_cache=False, cache_len=cache_len),
            setup_seconds=timings.get("compile_default", ()),
            hook_safe=False,
            targets=("bytes", "host"),
            expected_reduction=0.50,
        ))
        arms.append(Candidate(
            id="compile_reduce_overhead",
            label="torch.compile · reduce-overhead",
            version=f"torch:{v['torch']}|mode=reduce-overhead|dynamic=True",
            install=_make_compile_installer(
                compiled_cache, mode="reduce-overhead", use_static_cache=False, cache_len=cache_len
            ),
            setup_seconds=timings.get("compile_reduce_overhead", ()),
            hook_safe=False,
            targets=("bytes", "host"),
            expected_reduction=0.40,
        ))
        arms.append(Candidate(
            id="compile_static",
            label="torch.compile · default + StaticCache",
            version=f"torch:{v['torch']}|mode=default|static={cache_len}",
            install=_make_compile_installer(
                compiled_cache, mode="default", use_static_cache=True, cache_len=cache_len
            ),
            setup_seconds=timings.get("compile_static", ()),
            hook_safe=False,
            targets=("bytes", "host"),
            expected_reduction=0.50,
        ))
        arms.append(Candidate(
            id="compile_static_cudagraph",
            label="torch.compile · reduce-overhead + StaticCache",
            version=f"torch:{v['torch']}|mode=reduce-overhead|static={cache_len}",
            install=_make_compile_installer(
                compiled_cache, mode="reduce-overhead", use_static_cache=True, cache_len=cache_len
            ),
            setup_seconds=timings.get("compile_static_cudagraph", ()),
            hook_safe=False,
            targets=("bytes", "host"),
            expected_reduction=0.50,
        ))

    if include_triton and v["triton"]:
        triton_arm = Candidate(
            id="triton_cuda",
            label="Triton CUDA (RMSNorm + SwiGLU)",
            version=f"triton:{v['triton']}|rmsnorm+swiglu",
            install=_make_leaf_patcher(
                lambda: _lazy_triton_kernels()[0],
                lambda: _lazy_triton_kernels()[1],
                warmup_on_install=False,
            ),
            setup_seconds=timings.get("triton_cuda", ()),
            hook_safe=False,
            targets=("host",),
            expected_reduction=0.25,
        )
        if prove_hooks and sample_ids is not None:
            ok, _ = verify_hooks_under_arm(model, triton_arm, sample_ids)
            triton_arm = Candidate(
                id=triton_arm.id,
                label=triton_arm.label,
                version=triton_arm.version,
                install=triton_arm.install,
                setup_seconds=triton_arm.setup_seconds,
                hook_safe=ok,
                targets=triton_arm.targets,
                expected_reduction=triton_arm.expected_reduction,
            )
        arms.append(triton_arm)

    if include_helion and v["helion"] and v["triton"]:
        helion_arm = Candidate(
            id="helion_triton",
            label=f"Helion Triton ({helion_effort})",
            version=f"helion:{v['helion']}|triton:{v['triton']}|effort={helion_effort}",
            install=_make_leaf_patcher(
                lambda: _lazy_helion_kernels(effort=helion_effort, static_shapes=False)[0],
                lambda: _lazy_helion_kernels(effort=helion_effort, static_shapes=False)[1],
                warmup_on_install=False,
            ),
            setup_seconds=timings.get("helion_triton", ()),
            hook_safe=False,
            targets=("host",),
            expected_reduction=0.15,
        )
        arms.append(helion_arm)

    return arms


def _build_cache_for_replay(model: torch.nn.Module, max_len: int) -> tuple[Any, bool]:
    from transformers.cache_utils import DynamicCache, StaticCache

    cfg = model.config.get_text_config(decoder=True) if hasattr(model.config, "get_text_config") else model.config
    impl = getattr(getattr(model, "generation_config", None), "cache_implementation", None)
    if impl == "static":
        target_len = max(int(max_len), int(getattr(getattr(model, "generation_config", None), "max_cache_len", 0) or 0))
        cached = getattr(model, "_bistro_static_cache", None)
        cached_cap = getattr(cached, "_bistro_max_len", 0) or max(
            [getattr(lyr, "max_cache_len", 0) for lyr in getattr(cached, "layers", ())] or [0]
        )
        if cached is not None and cached_cap >= target_len:
            with torch.inference_mode():
                cached.reset()
            return cached, True
        sc = StaticCache(config=cfg, max_cache_len=target_len)
        sc._bistro_max_len = target_len
        model._bistro_static_cache = sc
        return sc, True
    return DynamicCache(config=cfg), False


def _trace_window(
    phase: str,
    units: int,
    passes: int,
    wall_s: float,
    host_s: float,
    wait_s: float,
    device_s: float | None,
) -> dict[str, Any]:
    wall = max(1e-9, float(wall_s))
    idle_host = min(wall, max(0.0, float(host_s)))
    observed: dict[str, float] = {"host_completion_wait": round(max(0.0, float(wait_s)), 9)}
    if device_s is not None and device_s >= 0.0:
        observed["device_interval"] = round(float(device_s), 9)
    return {
        "schema": 1,
        "phase": phase,
        "tokens": int(units),
        "wall_s": wall,
        "terms_s": {"host": idle_host},
        "counts": {
            "syncs": 1,
            "target_passes": int(passes),
            "draft_passes": 0,
            "launched_tokens": int(units),
        },
        "observed_s": observed,
        "source": (
            "Torch CUDA synchronized replay. Host attribution covers phase setup before kernel submission; "
            "device_interval uses CUDA events when available; syncs counts explicit end-of-phase fences."
        ),
    }


def replay_plain(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int = 64,
    eos_token_id: int | None = None,
    stop_on_eos: bool = False,
    cancelled: Callable[[], bool] | None = None,
    forced_prefix: Sequence[int] = (),
    full_logits: bool = False,
) -> Replay:
    """Run one synchronized greedy prefill + decode pass returning logits, tokens, and K2 traces."""
    dev = _device_of(model)
    ids = input_ids.to(dev)
    with torch.inference_mode():
        forced = ids.new_tensor(forced_prefix) if forced_prefix else None
    prompt_len = int(ids.shape[1])
    total_len = prompt_len + int(max_new_tokens)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    env = cuda_environment(model)
    cache, is_static = _build_cache_for_replay(model, total_len)
    cache_pos = torch.arange(prompt_len, device=dev)
    mark_step = getattr(getattr(torch, "compiler", None), "cudagraph_mark_step_begin", None)
    markers = (
        tuple(torch.cuda.Event(enable_timing=True) for _ in range(4))
        if dev.type == "cuda"
        else ()
    )
    generated: list[torch.Tensor] = []

    def _mark(idx: int) -> None:
        if markers:
            markers[idx].record()

    def _elapsed(idx_a: int, idx_b: int) -> float | None:
        if not markers:
            return None
        try:
            ms = markers[idx_a].elapsed_time(markers[idx_b])
            return ms / 1000.0 if ms >= 0.0 else None
        except Exception:
            return None

    if cancelled is not None and cancelled():
        raise InterruptedError("Compile timing cancelled")
    _sync_if_cuda(dev)
    t0 = time.perf_counter()
    with torch.inference_mode():
        prefill_submit = time.perf_counter()
        _mark(0)
        if mark_step is not None and dev.type == "cuda":
            mark_step()
        prefill_out = model(
            input_ids=ids,
            past_key_values=cache,
            cache_position=cache_pos,
            use_cache=True,
        )
        prefill_logits = prefill_out.logits[:, -1, :].detach().clone()
        del prefill_out
        next_tok = prefill_logits.argmax(dim=-1, keepdim=True)
        if forced is not None:
            next_tok = forced[:1].view(1, 1)
        _mark(1)
        wait_prefill_t = time.perf_counter()
        _sync_if_cuda(dev)
        t_prefill = time.perf_counter()
        generated.append(next_tok.squeeze(-1))
        last_logits = prefill_logits
        logit_rows = [prefill_logits[0]] if full_logits else None

        decode_submit = time.perf_counter()
        _mark(2)
        pos = prompt_len
        decode_steps = 1
        while decode_steps < max_new_tokens:
            if cancelled is not None and cancelled():
                raise InterruptedError("Compile timing cancelled")
            if stop_on_eos and eos_token_id is not None and int(next_tok.item()) == int(eos_token_id):
                break
            if mark_step is not None and dev.type == "cuda":
                mark_step()
            step_pos = torch.tensor([pos], device=dev) if is_static else None
            kw: dict[str, Any] = {"input_ids": next_tok, "past_key_values": cache, "use_cache": True}
            if step_pos is not None:
                kw["cache_position"] = step_pos
            step_out = model(**kw)
            last_logits = step_out.logits[:, -1, :].detach().clone()
            if logit_rows is not None:
                logit_rows.append(last_logits[0])
            del step_out
            next_tok = last_logits.argmax(dim=-1, keepdim=True)
            if forced is not None and decode_steps < forced.numel():
                # A fresh tensor, like argmax's, so a compiled forward sees no storage-offset change.
                next_tok = forced[decode_steps:decode_steps + 1].view(1, 1).clone()
            generated.append(next_tok.squeeze(-1))
            pos += 1
            decode_steps += 1
        _mark(3)
        wait_decode_t = time.perf_counter()
        _sync_if_cuda(dev)
        t_end = time.perf_counter()

    prefill_s = max(1e-9, t_prefill - t0)
    total_s = max(1e-9, t_end - t0)
    decode_s = max(1e-9, t_end - t_prefill)
    n_gen = len(generated)
    decode_tokens = max(0, n_gen - 1)

    peak_alloc = int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0
    peak_res = int(torch.cuda.max_memory_reserved(dev)) if dev.type == "cuda" else 0
    w_bytes = env["weight_bytes"]
    bw = env["bandwidth_gb_s"]
    roofline = (bw * 1e9 / w_bytes) if (bw and w_bytes > 0) else None
    actual_decode_tok_s = (decode_tokens / decode_s) if decode_tokens > 0 else 0.0

    token_stream = torch.cat(generated, dim=0).detach().to("cpu", dtype=torch.int64)
    oracle_logits = torch.stack(logit_rows if logit_rows is not None else [prefill_logits[0], last_logits[0]]).detach()

    windows: list[dict[str, Any]] = [
        _trace_window(
            "prefill",
            prompt_len,
            1,
            prefill_s,
            prefill_submit - t0,
            t_prefill - wait_prefill_t,
            _elapsed(0, 1),
        )
    ]
    if decode_tokens > 0:
        windows.append(
            _trace_window(
                "decode",
                decode_tokens,
                decode_tokens,
                decode_s,
                decode_submit - t_prefill,
                t_end - wait_decode_t,
                _elapsed(2, 3),
            )
        )

    metrics: dict[str, Any] = {
        "prompt_tokens": prompt_len,
        "generated_tokens": n_gen,
        "kv_cache_mode": "static" if is_static else "dynamic",
        "attn_impl": str(getattr(model.config, "_attn_implementation", "") or ""),
        "ttft_s": round(prefill_s, 6),
        "prefill_s": round(prefill_s, 6),
        "decode_s": round(decode_s, 6),
        "prefill_tok_s": round(prompt_len / prefill_s, 2),
        "decode_tok_s": round(actual_decode_tok_s, 2),
        "end_to_end_tok_s": round(n_gen / total_s, 2),
        "peak_alloc_bytes": peak_alloc,
        "peak_reserved_bytes": peak_res,
        "weight_bytes": w_bytes,
    }
    if roofline is not None:
        metrics["roofline_weight_tok_s"] = round(roofline, 2)
        metrics["bw_utilization"] = round(actual_decode_tok_s / roofline, 4)

    return Replay(
        outputs=oracle_logits,
        tokens=token_stream,
        seconds=total_s,
        units=n_gen,
        metrics=metrics,
        trace=windows,
        history=token_stream if forced is not None else None,
    )


def measure_loaded_compile(model, ids, *, max_new_tokens, cancelled=None):
    """Time the armed forward and its own eager reference with fresh full caches."""
    from statistics import median
    from .tuner import alignment_receipt, compare_alignment

    saved = _save_forward(model)
    model.forward = model._bistro_eager_forward
    try:
        eager = replay_plain(model, ids, max_new_tokens=max_new_tokens, cancelled=cancelled, full_logits=True)
    finally:
        _restore_forward(model, saved)

    replay_kw = dict(max_new_tokens=max_new_tokens, cancelled=cancelled, forced_prefix=eager.tokens.tolist())
    first = replay_plain(model, ids, **replay_kw, full_logits=True)
    if eager.units != first.units or first.history is None or not torch.equal(eager.tokens, first.history):
        raise ValueError("Compile alignment needs the eager token history and matching work counts")
    reading = alignment_receipt(compare_alignment(eager.outputs, first.outputs))
    steady = [replay_plain(model, ids, **replay_kw) for _ in range(3)]
    return {
        "status": "measured",
        "mode": model._bistro_compiled,
        "prompt_tokens": int(ids.shape[-1]),
        "new_tokens": max_new_tokens,
        "first_request_s": first.seconds,
        "eager_decode_tok_s": eager.metrics["decode_tok_s"],
        "steady_decode_tok_s": median(r.metrics["decode_tok_s"] for r in steady),
        "alignment": reading,
    }


def _summarize_profiler_phase(
    prof: Any,
    *,
    phase: str,
    tokens: int,
    passes: int,
    wall_s: float,
    wait_s: float,
) -> dict[str, Any]:
    from torch.profiler import DeviceType
    from .perf.trace import attribute_intervals

    wall = max(1e-9, float(wall_s))
    raw_events = prof.events() if hasattr(prof, "events") else []
    origin_us: float | None = None
    for evt in raw_events:
        tr = getattr(evt, "time_range", None)
        if tr is not None and tr.start > 0:
            origin_us = tr.start if origin_us is None else min(origin_us, tr.start)
    origin_us = origin_us or 0.0

    cuda_intervals: list[tuple[float, float]] = []
    kernel_sum_us = 0.0
    kernel_count = 0
    launch_count = 0
    launch_cpu_us = 0.0
    sync_count = 0

    for evt in raw_events:
        tr = getattr(evt, "time_range", None)
        dev_type = getattr(evt, "device_type", None)
        name_l = str(getattr(evt, "name", "") or "").lower()
        cnt = int(getattr(evt, "count", 1) or 1)
        if dev_type == DeviceType.CUDA:
            kernel_count += cnt
            elapsed_us = tr.elapsed_us() if tr is not None else float(getattr(evt, "device_time_total", 0.0) or 0.0)
            kernel_sum_us += max(0.0, float(elapsed_us))
            if tr is not None and tr.end > tr.start:
                s = max(0.0, min(wall, (tr.start - origin_us) * 1e-6))
                e = max(s, min(wall, (tr.end - origin_us) * 1e-6))
                if e > s:
                    cuda_intervals.append((s, e))
        else:
            if "launchkernel" in name_l or "culaunch" in name_l:
                launch_count += cnt
                launch_cpu_us += float(getattr(evt, "cpu_time_total", 0.0) or 0.0)
            elif "streamsynchronize" in name_l or "devicesynchronize" in name_l:
                sync_count += cnt

    cuda_intervals.sort()
    merged: list[tuple[float, float]] = []
    for s, e in cuda_intervals:
        if not merged or s > merged[-1][1]:
            merged.append((s, e))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))

    gpu_union_s = sum(e - s for s, e in merged)
    # Complement of GPU kernel intervals within [0, wall] is CPU/host orchestration or fence idle gap.
    tagged: list[tuple[float, float, str]] = []
    cursor = 0.0
    for s, e in merged:
        if s > cursor:
            tagged.append((cursor, s, "host"))
        tagged.append((s, e, "bytes"))
        cursor = e
    if cursor < wall:
        tagged.append((cursor, wall, "host"))

    terms = attribute_intervals(wall, tagged, observed=("bytes", "host"))
    return {
        "schema": 1,
        "phase": phase,
        "tokens": int(tokens),
        "wall_s": wall,
        "terms_s": {
            "bytes": float(terms["bytes"] or 0.0),
            "host": float(terms["host"] or 0.0),
        },
        "counts": {
            "launches": int(launch_count or kernel_count),
            "syncs": max(1, int(sync_count)),
            "target_passes": int(passes),
            "draft_passes": 0,
            "launched_tokens": int(tokens),
        },
        "observed_s": {
            "gpu_kernel_union_s": round(gpu_union_s, 9),
            "gpu_kernel_sum_s": round(kernel_sum_us * 1e-6, 9),
            "cuda_launch_cpu_s": round(launch_cpu_us * 1e-6, 9),
            "host_completion_wait": round(max(0.0, wait_s), 9),
        },
        "source": (
            "torch.profiler CPU+CUDA timeline; unioned CUDA device kernel intervals attributed to `bytes` "
            "(weight/KV traversal) and inter-kernel/fence gaps attributed to `host`."
        ),
    }


def profile_cuda_replay_k2(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int = 32,
    machine_facts: dict[str, Any] | None = None,
    cache_dir: Any = None,
    settings: dict[str, Any] | None = None,
    dtype: str = "bfloat16",
) -> dict[str, Any]:
    """Capture K2 `Machine`, `Workload`, `Trace`, `Bound`, and `account` rows via `torch.profiler`."""
    from torch.profiler import ProfilerActivity, profile
    from .perf import machine as perf_machine, trace as perf_validate_trace, account as perf_account, bound as perf_bound, workload as perf_workload

    dev = _device_of(model)
    backend_name = "cuda" if dev.type == "cuda" else "cpu"
    if machine_facts is None and cache_dir is not None:
        machine_facts = perf_machine.probe(backend_name, cache_dir)
    facts, weights, geometry = perf_workload.torch_checkpoint(model, settings or {}, backend_name, dtype)

    ids = input_ids.to(dev)
    prompt_len = int(ids.shape[1])
    total_len = prompt_len + int(max_new_tokens)
    cache, is_static = _build_cache_for_replay(model, total_len)
    cache_pos = torch.arange(prompt_len, device=dev)
    mark_step = getattr(getattr(torch, "compiler", None), "cudagraph_mark_step_begin", None)
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if dev.type == "cuda" else [])

    traces: list[dict[str, Any]] = []
    with torch.inference_mode():
        _sync_if_cuda(dev)
        with profile(activities=acts, record_shapes=False) as prof_pre:
            t0 = time.perf_counter()
            if mark_step is not None and dev.type == "cuda":
                mark_step()
            out = model(input_ids=ids, past_key_values=cache, cache_position=cache_pos, use_cache=True)
            next_tok = out.logits[:, -1, :].detach().clone().argmax(dim=-1, keepdim=True)
            tw0 = time.perf_counter()
            _sync_if_cuda(dev)
            t1 = time.perf_counter()
        traces.append(
            _summarize_profiler_phase(
                prof_pre, phase="prefill", tokens=prompt_len, passes=1, wall_s=t1 - t0, wait_s=t1 - tw0
            )
        )

        decode_steps = max(0, int(max_new_tokens) - 1)
        if decode_steps > 0:
            _sync_if_cuda(dev)
            with profile(activities=acts, record_shapes=False) as prof_dec:
                td0 = time.perf_counter()
                pos = prompt_len
                for _ in range(decode_steps):
                    if mark_step is not None and dev.type == "cuda":
                        mark_step()
                    kw: dict[str, Any] = {"input_ids": next_tok, "past_key_values": cache, "use_cache": True}
                    if is_static:
                        kw["cache_position"] = torch.tensor([pos], device=dev)
                    step_out = model(**kw)
                    next_tok = step_out.logits[:, -1, :].detach().clone().argmax(dim=-1, keepdim=True)
                    pos += 1
                twd = time.perf_counter()
                _sync_if_cuda(dev)
                td1 = time.perf_counter()
            traces.append(
                _summarize_profiler_phase(
                    prof_dec, phase="decode", tokens=decode_steps, passes=decode_steps, wall_s=td1 - td0, wait_s=td1 - twd
                )
            )

    workloads: dict[str, Any] = {}
    bounds: dict[str, Any] = {}
    performance: dict[str, Any] = {}
    for row in traces:
        ph = row["phase"]
        tok_n = row["tokens"]
        ctx = 0 if ph == "prefill" else prompt_len
        wk = perf_workload.checkpoint(
            facts,
            weights,
            geometry,
            phase=ph,
            tokens=tok_n,
            context=ctx,
            target_passes=row["counts"]["target_passes"],
            launches=row["counts"]["launches"],
            syncs=row["counts"]["syncs"],
        )
        fl = perf_bound(wk, machine_facts)
        workloads[ph] = wk
        bounds[ph] = fl
        performance[ph] = perf_account(row, fl)

    return {
        "machine": machine_facts,
        "traces": traces,
        "workloads": workloads,
        "bounds": bounds,
        "performance": performance,
    }


def make_fp8_candidate(
    model: torch.nn.Module,
    *,
    mode: str = "weight_only",
    compile_mode: str | None = None,
    use_static_cache: bool = False,
    cache_len: int = 1024,
) -> Candidate:
    """Create a reversible FP8 Linear candidate for Ada."""
    env = cuda_environment(model)
    v = env["versions"]
    compiled_cache: dict[tuple[Any, ...], Callable[..., Any]] = {}

    def install(m: torch.nn.Module) -> Callable[[], None]:
        dev = _device_of(m)
        quantize_row = _hub("fp8-fbgemm", 1).quantize_fp8_per_row if mode == "hub_fbgemm" else None
        targets: list[tuple[torch.nn.Linear, tuple[bool, Any]]] = []
        for full_name, mod in m.named_modules():
            if not isinstance(mod, torch.nn.Linear):
                continue
            leaf = full_name.rsplit(".", 1)[-1]
            if leaf in ("lm_head", "embed_tokens") or any(
                part in ("visual", "vision_tower", "vision_model", "multi_modal_projector") for part in full_name.split(".")
            ):
                continue
            if mod.weight.ndim != 2 or not mod.weight.is_floating_point():
                continue
            out_f, in_f = int(mod.weight.shape[0]), int(mod.weight.shape[1])
            if in_f % 16 != 0 or out_f % 16 != 0:
                continue
            targets.append((mod, _save_forward(mod)))
        if not targets:
            raise RuntimeError("No FP8-aligned decoder Linear modules found")

        scaled_mm_mode = "tensor"
        use_fast_accum = False
        saved_state: list[tuple[torch.nn.Linear, torch.Tensor, tuple[bool, Any], torch.device]] = []
        compile_undo: Callable[[], None] | None = None
        try:
            fp8_dtype = torch.float8_e4m3fn
            if mode in ("scaled_mm", "hub_fbgemm"):
                probe_a = torch.zeros((1, 16), device=dev, dtype=fp8_dtype)
                probe_b = torch.zeros((16, 16), device=dev, dtype=fp8_dtype).t()
                s_a1 = torch.ones((1, 1) if quantize_row else (1,), device=dev, dtype=torch.float32)
                s_b = torch.ones((1, 16) if quantize_row else (1,), device=dev, dtype=torch.float32)
                probe_ok = False
                for fast_acc in (True, False):
                    try:
                        torch._scaled_mm(probe_a, probe_b, scale_a=s_a1, scale_b=s_b, out_dtype=torch.bfloat16,
                                         use_fast_accum=fast_acc)
                        scaled_mm_mode = "direct_m1"
                        use_fast_accum = fast_acc
                        probe_ok = True
                        break
                    except Exception:
                        continue
                if not probe_ok:
                    probe_a16 = torch.zeros((16, 16), device=dev, dtype=fp8_dtype)
                    s_a16 = torch.ones((16, 1) if quantize_row else (1,), device=dev, dtype=torch.float32)
                    for fast_acc in (True, False):
                        try:
                            torch._scaled_mm(probe_a16, probe_b, scale_a=s_a16, scale_b=s_b, out_dtype=torch.bfloat16,
                                             use_fast_accum=fast_acc)
                            scaled_mm_mode = "pad16"
                            use_fast_accum = fast_acc
                            probe_ok = True
                            break
                        except Exception:
                            continue
                    if not probe_ok:
                        raise RuntimeError(f"torch._scaled_mm probe failed for mode={mode}")

            for mod, prev_fwd in targets:
                orig_w = mod._parameters.pop("weight", None)
                if orig_w is None:
                    continue
                orig_dev = orig_w.device
                orig_dtype = orig_w.dtype
                cpu_backup = orig_w.detach().to("cpu") if orig_dev.type == "cuda" else orig_w.detach().clone()
                saved_state.append((mod, cpu_backup, prev_fwd, orig_dev))

                w_fp32 = orig_w.detach().float()
                del orig_w
                if mode in ("scaled_mm", "hub_fbgemm"):
                    scale = (w_fp32.abs().amax(-1, keepdim=True) if quantize_row else w_fp32.abs().amax()) / 448.
                    scale = scale.clamp(min=1e-12)
                    w_fp8 = (w_fp32 / scale).clamp(-448., 448.).to(fp8_dtype)
                    del w_fp32
                    w_fp8_col = w_fp8.contiguous().t()
                    del w_fp8
                    bias_ref = mod.bias
                    mod.register_buffer("_fp8_weight", w_fp8_col, persistent=False)
                    mod.register_buffer("_fp8_scale", scale.t().contiguous() if quantize_row else scale, persistent=False)

                    def _scaled_mm_fwd(
                        x: torch.Tensor,
                        _m: torch.nn.Linear = mod,
                        _pad16: bool = (scaled_mm_mode == "pad16"),
                        _fast: bool = use_fast_accum,
                    ) -> torch.Tensor:
                        x_shape = x.shape
                        x_2d = x.reshape(-1, x_shape[-1])
                        m_rows = int(x_2d.shape[0])
                        if quantize_row:
                            x_fp8, s_a = quantize_row(x_2d.contiguous())
                            s_a = s_a.float().reshape(-1, 1).contiguous()
                        else:
                            s_a = (x_2d.detach().float().abs().amax() / 448.0).clamp(min=1e-12).to(torch.float32)
                            x_fp8 = (x_2d.float() / s_a).clamp(-448.0, 448.0).to(fp8_dtype)
                        if _pad16 and m_rows < 16:
                            pad = torch.zeros((16, x_fp8.shape[1]), device=x.device, dtype=fp8_dtype)
                            pad[:m_rows].copy_(x_fp8)
                            if quantize_row:
                                s_pad = torch.ones((16, 1), device=x.device, dtype=torch.float32)
                                s_pad[:m_rows].copy_(s_a)
                            else:
                                s_pad = s_a
                            out_2d = torch._scaled_mm(
                                pad,
                                _m._fp8_weight,
                                scale_a=s_pad,
                                scale_b=_m._fp8_scale,
                                out_dtype=x.dtype,
                                use_fast_accum=_fast,
                            )[:m_rows]
                        else:
                            out_2d = torch._scaled_mm(
                                x_fp8,
                                _m._fp8_weight,
                                scale_a=s_a,
                                scale_b=_m._fp8_scale,
                                out_dtype=x.dtype,
                                use_fast_accum=_fast,
                            )
                        if bias_ref is not None:
                            out_2d = out_2d + bias_ref
                        return out_2d.reshape(*x_shape[:-1], out_2d.shape[-1])

                    mod.forward = _scaled_mm_fwd
                else:
                    scale_row = (w_fp32.abs().amax(dim=-1, keepdim=True) / 448.0).clamp(min=1e-12)
                    w_fp8 = (w_fp32 / scale_row).clamp(-448.0, 448.0).to(fp8_dtype)
                    del w_fp32
                    scale_cast = scale_row.to(dtype=orig_dtype, device=orig_dev)
                    bias_ref = mod.bias
                    mod.register_buffer("_fp8_weight", w_fp8.contiguous(), persistent=False)
                    mod.register_buffer("_fp8_scale", scale_cast, persistent=False)

                    def _wo_fwd(x: torch.Tensor, _m: torch.nn.Linear = mod, _b: Any = bias_ref) -> torch.Tensor:
                        w_deq = _m._fp8_weight.to(x.dtype) * _m._fp8_scale
                        return F.linear(x, w_deq, _b)

                    mod.forward = _wo_fwd

            targets.clear()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

            if compile_mode:
                c_inst = _make_compile_installer(
                    compiled_cache, mode=compile_mode, use_static_cache=use_static_cache, cache_len=cache_len
                )
                compile_undo = c_inst(m)
        except Exception:
            if compile_undo is not None:
                try:
                    compile_undo()
                except Exception:
                    pass
            for mod, cpu_w, prev_fwd, orig_dev in reversed(saved_state):
                mod._buffers.pop("_fp8_weight", None)
                mod._buffers.pop("_fp8_scale", None)
                mod.register_parameter("weight", torch.nn.Parameter(cpu_w.to(orig_dev), requires_grad=False))
                _restore_forward(mod, prev_fwd)
            saved_state.clear()
            raise

        def undo() -> None:
            if compile_undo is not None:
                compile_undo()
            for mod, cpu_w, prev_fwd, orig_dev in reversed(saved_state):
                mod._buffers.pop("_fp8_weight", None)
                mod._buffers.pop("_fp8_scale", None)
                mod.register_parameter("weight", torch.nn.Parameter(cpu_w.to(orig_dev), requires_grad=False))
                _restore_forward(mod, prev_fwd)
            saved_state.clear()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        return undo

    cid = f"fp8_{mode}" + (f"_{compile_mode}" if compile_mode else "")
    lbl = f"FP8 E4M3 ({mode}" + (f" + {compile_mode}" if compile_mode else "") + ")"
    ver = f"torch:{v['torch']}|fp8_e4m3fn|{mode}|{compile_mode or 'eager'}"
    return Candidate(id=cid, label=lbl, version=ver, install=install, hook_safe=False)


def replay_prompt_lookup(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int = 128,
    num_output_tokens: int = 10,
    max_matching_ngram_size: int = 2,
    eos_token_id: int | None = None,
    stop_on_eos: bool = False,
) -> tuple[Replay, dict[str, Any]]:
    """Run synchronized greedy Prompt Lookup speculative decoding on DynamicCache or StaticCache."""
    from transformers.generation.candidate_generator import PromptLookupCandidateGenerator

    dev = _device_of(model)
    ids = input_ids.to(dev)
    prompt_len = int(ids.shape[1])
    total_len = prompt_len + int(max_new_tokens) + int(num_output_tokens) + 4
    cache, is_static = _build_cache_for_replay(model, total_len)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    gen = PromptLookupCandidateGenerator(
        eos_token_id=torch.tensor([eos_token_id], device=dev) if eos_token_id is not None else None,
        num_output_tokens=int(num_output_tokens),
        max_matching_ngram_size=int(max_matching_ngram_size),
        max_length=prompt_len + int(max_new_tokens),
    )

    mark_step = getattr(getattr(torch, "compiler", None), "cudagraph_mark_step_begin", None)
    seq = ids.clone()
    generated: list[torch.Tensor] = []
    steps = passes = drafted = accepted = 0
    t_draft = t_verify = t_fix = 0.0

    _sync_if_cuda(dev)
    t0 = time.perf_counter()
    with torch.inference_mode():
        if mark_step is not None and dev.type == "cuda":
            mark_step()
        pre_pos = torch.arange(prompt_len, device=dev)
        pre_out = model(input_ids=seq, past_key_values=cache, cache_position=pre_pos, use_cache=True)
        pre_logits = pre_out.logits[:, -1, :].detach().clone()
        del pre_out
        next_tok = pre_logits.argmax(dim=-1, keepdim=True)
        _sync_if_cuda(dev)
        t_prefill = time.perf_counter()
        generated.append(next_tok.squeeze(-1))
        seq = torch.cat([seq, next_tok], dim=1)
        last_logits = pre_logits
        passes = 1
        cur_kv_len = prompt_len

        while len(generated) < max_new_tokens:
            if stop_on_eos and eos_token_id is not None and int(next_tok.item()) == int(eos_token_id):
                break
            remaining = max_new_tokens - len(generated)
            td0 = time.perf_counter()
            gen.max_length = int(seq.shape[1]) + min(int(num_output_tokens), remaining)
            cand_ids, _ = gen.get_candidates(seq)
            k_prop = int(cand_ids.shape[1] - seq.shape[1]) if cand_ids is not None else 0
            k_prop = min(k_prop, max(0, remaining - 1))
            t_draft += time.perf_counter() - td0

            tv0 = time.perf_counter()
            if k_prop > 0:
                draft = cand_ids[:, seq.shape[1]:seq.shape[1] + k_prop]
                verify_ids = torch.cat([next_tok, draft], dim=1)
                drafted += k_prop
            else:
                draft = None
                verify_ids = next_tok
            vlen = int(verify_ids.shape[1])
            vpos = torch.arange(cur_kv_len, cur_kv_len + vlen, device=dev)
            if mark_step is not None and dev.type == "cuda":
                mark_step()
            vout = model(input_ids=verify_ids, past_key_values=cache, cache_position=vpos, use_cache=True)
            vlogits = vout.logits.detach().clone()
            del vout
            _sync_if_cuda(dev)
            t_verify += time.perf_counter() - tv0
            passes += 1
            steps += 1

            tf0 = time.perf_counter()
            if k_prop > 0 and draft is not None:
                pred = vlogits[0, :k_prop, :].argmax(dim=-1)
                d_flat = draft[0]
                neq = (pred != d_flat).nonzero(as_tuple=True)[0]
                n_acc = int(neq[0].item()) if neq.numel() > 0 else k_prop
                accepted += n_acc
                bonus_logits = vlogits[:, n_acc, :]
                bonus_tok = bonus_logits.argmax(dim=-1, keepdim=True)
                emitted = torch.cat([d_flat[:n_acc], bonus_tok.squeeze(-1)], dim=0)
                for tok_1 in emitted:
                    generated.append(tok_1.unsqueeze(0))
                seq = torch.cat([seq, emitted.unsqueeze(0)], dim=1)
                last_logits = bonus_logits
                next_tok = bonus_tok
                keep_kv = cur_kv_len + 1 + n_acc
                if keep_kv < cur_kv_len + vlen:
                    if is_static:
                        for layer in getattr(cache, "layers", ()):
                            cl = getattr(layer, "cumulative_length", None)
                            if isinstance(cl, torch.Tensor):
                                cl.fill_(keep_kv)
                    elif hasattr(cache, "crop"):
                        cache.crop(keep_kv - (cur_kv_len + vlen))
                cur_kv_len = keep_kv
            else:
                last_logits = vlogits[:, -1, :]
                next_tok = last_logits.argmax(dim=-1, keepdim=True)
                generated.append(next_tok.squeeze(-1))
                seq = torch.cat([seq, next_tok], dim=1)
                cur_kv_len += 1
            t_fix += time.perf_counter() - tf0

        _sync_if_cuda(dev)
        t_end = time.perf_counter()

    prefill_s = max(1e-9, t_prefill - t0)
    decode_s = max(1e-9, t_end - t_prefill)
    total_s = max(1e-9, t_end - t0)
    n_gen = len(generated)
    decode_tokens = max(0, n_gen - 1)
    token_stream = torch.cat([t.reshape(-1) for t in generated], dim=0).detach().to("cpu", dtype=torch.int64)
    oracle_logits = torch.stack([pre_logits[0], last_logits[0]], dim=0).detach()
    peak_alloc = int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0
    rounds = max(1, steps)
    spec_stats = {
        "passes": passes,
        "steps": steps,
        "drafted_tokens": drafted,
        "accepted_tokens": accepted,
        "acceptance_rate": round(accepted / drafted, 4) if drafted else 0.0,
        "mean_tok_per_check": round((accepted + steps) / rounds, 3),
        "draft_time_s": round(t_draft, 5),
        "verify_time_s": round(t_verify, 5),
        "rollback_time_s": round(t_fix, 5),
        "draft_ms_per_round": round((t_draft / rounds) * 1000.0, 3),
        "verify_ms_per_round": round((t_verify / rounds) * 1000.0, 3),
        "kv_cache_mode": "static" if is_static else "dynamic",
    }
    rep = Replay(
        outputs=oracle_logits,
        tokens=token_stream,
        seconds=total_s,
        units=n_gen,
        metrics={
            "prompt_tokens": prompt_len,
            "generated_tokens": n_gen,
            "ttft_s": round(prefill_s, 6),
            "decode_s": round(decode_s, 6),
            "decode_tok_s": round(decode_tokens / decode_s, 2),
            "end_to_end_tok_s": round(n_gen / total_s, 2),
            "peak_alloc_bytes": peak_alloc,
            "kv_cache_mode": "static" if is_static else "dynamic",
        },
    )
    return rep, spec_stats


def build_plain_case(
    input_ids: torch.Tensor,
    *,
    name: str = "plain",
    max_new_tokens: int = 64,
    eos_token_id: int | None = None,
    stop_on_eos: bool = False,
    workload: Any = None,
) -> Case:
    """Create a `kernel_chooser.Case` wrapping `replay_plain` with fixed deterministic inputs."""
    def run(model, history=()):
        return replay_plain(model, input_ids, max_new_tokens=max_new_tokens, eos_token_id=eos_token_id,
                            stop_on_eos=stop_on_eos, forced_prefix=history, full_logits=True)

    return Case(
        name=name,
        run=run,
        mode="inference",
        workload=workload,
        teacher_force=run,
    )


__all__ = [
    "PER_OP_CATALOG",
    "activate",
    "build_cuda_candidates",
    "build_cuda_model_key",
    "build_plain_case",
    "choose",
    "compose_candidates",
    "cuda_environment",
    "find_rmsnorm_modules",
    "find_rotary_modules",
    "make_fp8_candidate",
    "model_weight_bytes",
    "profile_cuda_replay_k2",
    "recommended_hub_op_map",
    "replay_plain",
    "replay_prompt_lookup",
    "resolved_revision",
    "verify_hooks_under_arm",
]
