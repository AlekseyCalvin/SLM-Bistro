"""Universal Metal Flash Attention (UMFA) bridge for PyTorch on MPS.

Wraps the compiled `universal-metal-flash-attention` Swift FFI + PyTorch C++
extension (`metal_sdpa_extension`) and exposes three Transformers
`AttentionInterface` implementations:
  - `umfa`: exact FP16/BF16/FP32 Metal Flash Attention
  - `umfa_int8`: quantized INT8 Metal Flash Attention (dequantize-on-load)
  - `umfa_int4`: quantized INT4 Metal Flash Attention (dequantize-on-load)

When UMFA is not built, Metal is unavailable, or a shape/mask/compiler limit is
hit (for example macOS 26 runtime JIT rejecting `__asm` without MetalToolchain),
each function falls back cleanly to Bistro's verified `exact` / SDPA path and
records the reason in `status()`.
"""
from __future__ import annotations

import ctypes
import sys
import threading
from pathlib import Path
from typing import Any

import torch

from bistro.telemetry import log_space

REPO_ROOT = next(
    (p for p in Path(__file__).resolve().parents if (p / "universal-metal-flash-attention-main").is_dir()),
    Path(__file__).resolve().parents[4],
)
UMFA_ROOT = REPO_ROOT / "universal-metal-flash-attention-main"
UMFA_EXT_DIR = UMFA_ROOT / "examples" / "pytorch-custom-op-ffi"
UMFA_SWIFT_RELEASE = UMFA_ROOT / ".build" / "arm64-apple-macosx" / "release"
UMFA_SWIFT_DEBUG = UMFA_ROOT / ".build" / "arm64-apple-macosx" / "debug"

_LOCK = threading.Lock()
_LOADED = False
_EXT: Any = None
_LOAD_ERROR: str = ""
_RUNTIME_ERROR: str = ""
_NOTED: set[str] = set()


def _note_once(key: str, msg: str) -> None:
    with _LOCK:
        if key in _NOTED:
            return
        _NOTED.add(key)
    log_space("UMFA", msg)


def _load_extension():
    global _LOADED, _EXT, _LOAD_ERROR
    with _LOCK:
        if _LOADED:
            return _EXT
        _LOADED = True
        try:
            for d in (UMFA_SWIFT_RELEASE, UMFA_SWIFT_DEBUG):
                dylib = d / "libMFAFFI.dylib"
                if dylib.is_file():
                    ctypes.CDLL(str(dylib), mode=ctypes.RTLD_GLOBAL)
                    break
            if UMFA_EXT_DIR.is_dir() and str(UMFA_EXT_DIR) not in sys.path:
                sys.path.insert(0, str(UMFA_EXT_DIR))
            import metal_sdpa_extension as ext  # type: ignore
            _EXT = ext
        except Exception as exc:
            _EXT = None
            _LOAD_ERROR = f"{type(exc).__name__}: {exc}"
        return _EXT


def is_built() -> bool:
    return any(UMFA_EXT_DIR.glob("metal_sdpa_extension*.so")) and (
        (UMFA_SWIFT_RELEASE / "libMFAFFI.dylib").is_file()
        or (UMFA_SWIFT_DEBUG / "libMFAFFI.dylib").is_file()
    )


# Claude, 2026-11-21, on this Mac (torch 2.16.0.dev20261109): importing the extension replaces torch's
# scaled_dot_product_attention for the whole process, and its in-stream path calls MPSHooks::commitStream() off the MPS
# stream's dispatch queue, which this torch asserts on (EXC_BREAKPOINT in dispatch_assert_queue). The first attention
# call of any model then kills the process, so the extension loads only on an explicit opt-in until that is fixed.
OPT_IN = "BISTRO_UMFA"


def is_available() -> bool:
    import os
    if os.environ.get(OPT_IN) != "1":
        _note_once("opt-in", "Metal Flash Attention is built but not loaded: its operator override traps on this torch "
                   f"build's MPS stream (set {OPT_IN}=1 to test it in a separate process)")
        return False
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        return False
    ext = _load_extension()
    if ext is None:
        return False
    try:
        return bool(ext.is_metal_available())
    except Exception:
        return False


def status() -> dict[str, Any]:
    ext = _load_extension()
    ver = None
    metal_ok = False
    if ext is not None:
        try:
            ver = tuple(ext.get_version())
        except Exception:
            ver = None
        try:
            metal_ok = bool(ext.is_metal_available())
        except Exception:
            metal_ok = False
    return {
        "built": is_built(),
        "loaded": ext is not None,
        "metal_available": metal_ok,
        "mps_available": bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
        "version": ver,
        "load_error": _LOAD_ERROR or None,
        "runtime_error": _RUNTIME_ERROR or None,
    }


def _can_use_umfa(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> bool:
    return (
        query.device.type == "mps"
        and key.device.type == "mps"
        and value.device.type == "mps"
        and query.dim() == 4
        and query.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and is_available()
    )


def _call_umfa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    attn_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
    precision: str | None = None,
) -> torch.Tensor:
    global _RUNTIME_ERROR
    ext = _load_extension()
    if ext is None:
        raise RuntimeError(f"UMFA extension not loaded: {_LOAD_ERROR}")
    torch.mps.synchronize()
    q = query.contiguous()
    k = key.contiguous()
    v = value.contiguous()
    gqa = k.shape[1] != q.shape[1]
    if precision in ("int8", "int4"):
        # Quantized path requires matching head counts and no custom additive mask
        if gqa and q.shape[1] % k.shape[1] == 0:
            rep = q.shape[1] // k.shape[1]
            k = k.repeat_interleave(rep, dim=1).contiguous()
            v = v.repeat_interleave(rep, dim=1).contiguous()
        if attn_mask is not None:
            raise RuntimeError("UMFA quantized attention does not accept an explicit attention_mask")
        out = ext.quantized_scaled_dot_product_attention(
            q, k, v, precision=precision, is_causal=bool(is_causal), scale=scale
        )
    else:
        mask = attn_mask.contiguous() if attn_mask is not None else None
        out = ext.metal_scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=float(dropout_p),
            is_causal=bool(is_causal), scale=scale, enable_gqa=gqa,
        )
    if not torch.isfinite(out).all():
        raise RuntimeError("UMFA returned non-finite output")
    return out


def _make_attention_fn(name: str, precision: str | None):
    def _attn(module, query, key, value, attention_mask, dropout=0.0, scaling=None, softcap=None, s_aux=None, **kwargs):
        from .. import attention

        # If a K1 fused compressed cache layer is attached, honor it directly
        layer = getattr(key, "_bistro_fused_layer", None)
        if layer is not None and softcap is None and s_aux is None and not kwargs.get("output_attentions"):
            causal = bool(getattr(module, "is_causal", True))
            out = layer.attend(query, attention_mask=attention_mask, scaling=scaling, is_causal=causal, **kwargs)
            return out.transpose(1, 2).contiguous(), None

        want_w = bool(kwargs.get("output_attentions"))
        mask = attention_mask
        if mask is not None and mask.shape[-1] != key.shape[-2]:
            mask = mask[..., : key.shape[-2]]
        causal = mask is None and query.shape[2] > 1 and getattr(module, "is_causal", True)

        if softcap is None and s_aux is None and not want_w and _can_use_umfa(query, key, value):
            try:
                out = _call_umfa(
                    query, key, value, attn_mask=mask,
                    dropout_p=dropout if module.training else 0.0,
                    is_causal=causal, scale=scaling, precision=precision,
                )
                attention.STATS[name] = attention.STATS.get(name, 0) + 1
                return out.transpose(1, 2).contiguous(), None
            except Exception as exc:
                global _RUNTIME_ERROR
                _RUNTIME_ERROR = f"{type(exc).__name__}: {str(exc)[:180]}"
                attention.STATS["fallback"] += 1
                _note_once(f"{name}:{type(module).__name__}", f"{name} fell back in {type(module).__name__} ({_RUNTIME_ERROR})")

        out, w = attention.exact(
            query, key, value, mask=mask, scale=scaling, causal=causal, softcap=softcap,
            sinks=s_aux, dropout=dropout, training=module.training, return_weights=want_w,
        )
        attention.STATS["exact"] += 1
        return out.transpose(1, 2).contiguous(), w

    _attn.__name__ = f"{name}_attention"
    return _attn


umfa_attention = _make_attention_fn("umfa", None)
umfa_int8_attention = _make_attention_fn("umfa_int8", "int8")
umfa_int4_attention = _make_attention_fn("umfa_int4", "int4")

IMPLEMENTATIONS = {
    "umfa": umfa_attention,
    "umfa_int8": umfa_int8_attention,
    "umfa_int4": umfa_int4_attention,
}
