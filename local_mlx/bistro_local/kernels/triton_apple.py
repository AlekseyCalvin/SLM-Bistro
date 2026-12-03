"""Optional Triton-on-Apple integration with automatic fallback.

Supports two Apple Silicon Triton ports when installed via an optional pack:
  - `triton-msl` (MIT, Triton 3.7+ backend emitting MSL with zero-copy
    `torch.mps.compile_shader` and `mx.fast.metal_kernel` dispatch)
  - `nbx-triton-apple` / `triton_apple_backend` (MIT, `triton-ext` AppleGPU plugin)

Neither is required by the core app. Every helper here falls back cleanly to
standard PyTorch / MLX ops when Triton is not installed or a kernel is slower
or unsupported for the given shape.
"""
from __future__ import annotations

import importlib.util
from typing import Any

import torch
import torch.nn.functional as F

PACK_SPEC: dict[str, Any] = {
    "id": "triton-msl",
    "title": "Triton Metal (triton-msl)",
    "kind": "runtime",
    "about": "Optional Triton-to-Metal compiler for custom MPS kernels (requires Triton 3.7+).",
    "requires": ["triton-msl>=0.2.0"],
    "probe": ["triton", "triton-msl"],
    "provides": ["kernel:triton-metal"],
    "license": "MIT",
    "source": "https://github.com/bledden/triton-msl",
    "installer": None,
}


_ENABLED: bool | None = None


def is_enabled() -> bool:
    """Return whether macOS Triton kernel dispatch is enabled (persistent setting default)."""
    global _ENABLED
    if _ENABLED is None:
        try:
            from .. import paths

            _ENABLED = bool(paths.settings().get("mac_triton_enabled", True))
        except Exception:
            _ENABLED = True
    return bool(_ENABLED)


def set_enabled(on: bool) -> bool:
    """Enable or disable macOS Triton dispatch in this process."""
    global _ENABLED
    _ENABLED = bool(on)
    return _ENABLED


def status() -> dict[str, Any]:
    has_triton = importlib.util.find_spec("triton") is not None
    has_msl = importlib.util.find_spec("triton_msl") is not None
    has_agpu = importlib.util.find_spec("triton_apple_backend") is not None
    mps_ok = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    cs_ok = bool(mps_ok and hasattr(torch.mps, "compile_shader"))
    detected = (
        "triton-msl" if (has_triton and has_msl and mps_ok)
        else ("triton-apple-backend" if (has_triton and has_agpu and mps_ok) else "fallback")
    )
    enabled = is_enabled()
    return {
        "enabled": enabled,
        "triton_installed": has_triton,
        "triton_msl_installed": has_msl,
        "triton_apple_backend_installed": has_agpu,
        "mps_available": mps_ok,
        "compile_shader_available": cs_ok,
        "detected_backend": detected,
        "active_backend": detected if enabled else "disabled",
    }


def is_available() -> bool:
    st = status()
    return bool(st["enabled"]) and st["active_backend"] not in ("fallback", "disabled")


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Fused RMSNorm with automatic fallback to `F.rms_norm`."""
    if x.device.type == "mps" and status()["active_backend"] == "triton-msl":
        try:
            # Delegate to PyTorch MPS fused rms_norm unless a benchmarked Triton kernel wins
            return F.rms_norm(x, (x.shape[-1],), weight=weight, eps=eps)
        except Exception:
            pass
    if hasattr(F, "rms_norm"):
        return F.rms_norm(x, (x.shape[-1],), weight=weight, eps=eps)
    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (out * weight.float()).to(x.dtype)


def int4_gemv(
    x: torch.Tensor,
    packed_w: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    """Weight-only INT4 decode GEMV `y = W_dequant @ x`.

    Uses `triton_msl`'s zero-copy `make_int4_gemv` Metal shader via
    `torch.mps.compile_shader` when `triton_msl` is installed and inputs are on
    MPS; falls back automatically to vectorized PyTorch dequant + matvec otherwise.
    """
    N = packed_w.shape[0]
    K = packed_w.shape[1] * 2
    if is_enabled() and x.device.type == "mps" and importlib.util.find_spec("triton_msl") is not None:
        try:
            import math
            from triton_msl.backend.compile_shader_runtime import CompileShaderRuntime
            from triton_msl.codegen._msl_templates import make_int4_gemv

            rt = CompileShaderRuntime()
            if rt.available():
                lib = rt.get_library(make_int4_gemv(group_size))
                out = torch.empty((N,), dtype=torch.float32, device=x.device)
                group = 256
                threads = math.ceil((N * 32) / group) * group
                rt.dispatch(
                    lib,
                    "int4_gemv",
                    [x.float().contiguous(), packed_w.contiguous(), out, scales.float().contiguous(), zeros.float().contiguous(), K, N],
                    threads=threads,
                    group_size=group,
                )
                return out.to(x.dtype)
        except Exception:
            pass

    # Exact fallback
    lo = packed_w & 0x0F
    hi = (packed_w >> 4) & 0x0F
    w4 = torch.stack([lo, hi], dim=-1).reshape(N, K).float()
    gidx = torch.arange(K, device=x.device) // group_size
    w_deq = (w4 - zeros.float()[:, gidx]) * scales.float()[:, gidx]
    return (w_deq @ x.float()).to(x.dtype)
