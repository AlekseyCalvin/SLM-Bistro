"""Metal trial kernels. Import only in an explicit Helion trial or admitted adapter."""
from __future__ import annotations

import helion
import helion.language as hl
import torch

SETTINGS = {"backend": "metal", "static_shapes": True, "autotune_effort": "none"}


def _rms_norm(x, scale, epsilon):
    out = torch.empty_like(x)
    for rows in hl.tile(x.shape[0]):
        v = x[rows, :].float()
        normalized = v * torch.rsqrt(v.square().mean(-1, keepdim=True) + epsilon)
        out[rows, :] = (normalized * scale[:].float()).to(x.dtype)
    return out


@helion.kernel(**SETTINGS)
def softmax(x):
    out = torch.empty_like(x)
    for rows in hl.tile(x.shape[0]):
        v = x[rows, :].float()
        numerator = (v - v.amax(-1, keepdim=True)).exp()
        out[rows, :] = (numerator / numerator.sum(-1, keepdim=True)).to(x.dtype)
    return out


@helion.kernel(**SETTINGS)
def layer_norm(x, scale, bias, epsilon):
    out = torch.empty_like(x)
    for rows in hl.tile(x.shape[0]):
        v = x[rows, :].float()
        centered = v - v.mean(-1, keepdim=True)
        normalized = centered * torch.rsqrt(centered.square().mean(-1, keepdim=True) + epsilon)
        out[rows, :] = (normalized * scale[:].float() + bias[:].float()).to(x.dtype)
    return out


@helion.kernel(**SETTINGS)
def matmul(lhs, rhs):
    m, k = lhs.shape
    n = rhs.shape[1]
    out = torch.empty((m, n), device=lhs.device, dtype=lhs.dtype)
    for rows, cols in hl.tile([m, n]):
        accum = hl.zeros([rows, cols], dtype=torch.float32)
        for inner in hl.tile(k):
            accum = hl.dot(lhs[rows, inner], rhs[inner, cols], acc=accum)
        out[rows, cols] = accum.to(out.dtype)
    return out


@helion.kernel(**SETTINGS)
def gated_rms_norm(x, gate, scale, epsilon):
    # The Qwen3.5 eager path rounds after normalization and before its FP32
    # SiLU gate. Preserve that rounding boundary in the fused expression.
    out = torch.empty_like(x)
    for rows in hl.tile(x.shape[0]):
        v = x[rows, :].float()
        normalized = v * torch.rsqrt(v.square().mean(-1, keepdim=True) + epsilon)
        weighted = (normalized.to(x.dtype) * scale[:]).float()
        out[rows, :] = (weighted * torch.nn.functional.silu(gate[rows, :].float())).to(x.dtype)
    return out


rms_norm = helion.kernel(_rms_norm, **SETTINGS)
rms_norm_aot = helion.aot_kernel(_rms_norm, **SETTINGS)
rms_norm_quick = helion.kernel(_rms_norm, **{**SETTINGS, "autotune_effort": "quick", "autotune_max_generations": 2})
