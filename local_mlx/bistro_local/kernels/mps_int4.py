"""Weight-only 4-bit linear layers for torch on MPS.

Decode (one token) runs a Metal GEMV after triton-msl's `make_int4_gemv` (MIT, Blake Ledden): one SIMD group per
output row, lanes stride the packed weights, `simd_sum` reduces. Neon's K3 measured that kernel 2.18x faster than
MLX's 4-bit matmul at 4096x4096 (0.153 against 0.333 ms). This version reads eight weights per lane per step, takes
the model's half or float activations directly and adds the bias in place, so a layer is one launch.
Longer inputs (prefill) dequantize the layer's weight for that call and use the dense matmul.

Weights are quantized per group along K with an asymmetric scale and zero point (the GPTQ / AWQ layout):
w ≈ (q - z) * s with q in 0..15. Compiled with `torch.mps.compile_shader`, on PyTorch's MPS stream.
"""
from __future__ import annotations

from functools import lru_cache

import torch
import torch.nn as nn
import torch.nn.functional as F

GROUP = 128
_TYPES = {torch.float16: "half", torch.float32: "float"}

_KERNEL = """
kernel void int4_gemv_{T}(
    device const {T}* input  [[buffer(0)]],
    device const uint* weight [[buffer(1)]],
    device {T}* output       [[buffer(2)]],
    device const float* scales [[buffer(3)]],
    device const float* zeros  [[buffer(4)]],
    device const {T}* bias   [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    constant uint& N [[buffer(7)]],
    constant uint& G [[buffer(8)]],
    uint gid  [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{{
    uint n = gid / 32u;
    if (n >= N) return;
    uint words = K / 8u;
    uint ng = K / G;
    device const uint* row = weight + n * words;
    device const float* s_row = scales + n * ng;
    device const float* z_row = zeros + n * ng;
    float acc = 0.0f;
    for (uint b = lane; b < words; b += 32u) {{
        uint packed = row[b];
        uint k0 = 8u * b;
        uint g = k0 / G;
        float dot = 0.0f, xs = 0.0f;
        for (uint j = 0u; j < 8u; ++j) {{
            float x = float(input[k0 + j]);
            dot += x * float((packed >> (4u * j)) & 0xFu);
            xs += x;
        }}
        acc += s_row[g] * (dot - z_row[g] * xs);
    }}
    acc = simd_sum(acc);
    if (lane == 0u) output[n] = {T}(acc + float(bias[n]));
}}
"""


def available() -> bool:
    return bool(hasattr(torch, "mps") and torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader"))


@lru_cache(maxsize=1)
def _library():
    source = "#include <metal_stdlib>\nusing namespace metal;\n" + "".join(_KERNEL.format(T=t) for t in _TYPES.values())
    return torch.mps.compile_shader(source)


def _group(k, group):
    for g in (group, 128, 64, 32):
        if k % g == 0 and g % 8 == 0:
            return g
    return None


CLIPS = (1.0, .95, .9, .85, .8, .75)   # range shrink factors tried per group
ROWS = 2048                             # rows quantized per step, so temporaries stay small on large layers


def quantize(weight, g, search=True):
    """Per-group asymmetric 4-bit codes. With `search`, each group keeps the clipped range (of CLIPS) with the least
    squared error, the round-to-nearest refinement llama.cpp and AWQ also use: outliers stop stretching the grid."""
    n, k = weight.shape
    codes = torch.empty(n, k, dtype=torch.uint8, device=weight.device)
    scales = torch.empty(n, k // g, dtype=torch.float32, device=weight.device)
    zeros = torch.empty_like(scales)
    for r in range(0, n, ROWS):
        w = weight[r:r + ROWS].float().reshape(-1, k // g, g)
        lo, hi = w.amin(-1).clamp(max=0), w.amax(-1).clamp(min=0)
        best = None
        for c in (CLIPS if search else (1.0,)):
            s = ((hi - lo) * c / 15).clamp_min(1e-8)
            z = (-lo * c / s).round().clamp(0, 15)
            q = (w / s[..., None] + z[..., None]).round().clamp(0, 15)
            err = ((q - z[..., None]) * s[..., None] - w).square().sum(-1)
            if best is None:
                best, bq, bs, bz = err, q, s, z
            else:
                take = err < best
                best = torch.where(take, err, best)
                bq = torch.where(take[..., None], q, bq)
                bs, bz = torch.where(take, s, bs), torch.where(take, z, bz)
        codes[r:r + ROWS] = bq.reshape(-1, k).to(torch.uint8)
        scales[r:r + ROWS], zeros[r:r + ROWS] = bs, bz
    return codes, scales, zeros


class Int4Linear(nn.Module):
    """A Linear layer stored as 4-bit groups; decode uses the Metal GEMV, prefill the dequantized weight."""

    def __init__(self, linear: nn.Linear, group: int = GROUP, search: bool = True):
        super().__init__()
        weight = linear.weight.detach()
        n, k = weight.shape
        g = _group(k, group)
        if g is None:
            raise ValueError(f"in_features {k} is not a multiple of 32")
        self.in_features, self.out_features, self.group, self.dtype = k, n, g, weight.dtype
        q, scale, zero = quantize(weight, g, search)
        packed = (q[:, 0::2] | (q[:, 1::2] << 4)).contiguous()
        self.register_buffer("packed", packed.view(torch.int32).reshape(n, k // 8).contiguous())
        self.register_buffer("scales", scale.contiguous())
        self.register_buffer("zeros", zero.contiguous())
        bias = linear.bias.detach() if linear.bias is not None else torch.zeros(n, dtype=weight.dtype, device=weight.device)
        self.register_buffer("bias", bias.contiguous())
        self.has_bias = linear.bias is not None

    def dequantize(self, dtype=None):
        n, k, g = self.out_features, self.in_features, self.group
        b = self.packed.contiguous().view(torch.uint8).reshape(n, k // 2)
        q = torch.stack((b & 15, b >> 4), -1).reshape(n, k // g, g).float()
        return ((q - self.zeros[..., None]) * self.scales[..., None]).reshape(n, k).to(dtype or self.dtype)

    def forward(self, x):
        t = _TYPES.get(x.dtype)
        if x.device.type == "mps" and t and x.numel() == self.in_features:
            x = x.contiguous()
            y = torch.empty(*x.shape[:-1], self.out_features, device=x.device, dtype=x.dtype)
            bias = self.bias if self.bias.dtype == x.dtype else self.bias.to(x.dtype)
            getattr(_library(), "int4_gemv_" + t)(x, self.packed, y, self.scales, self.zeros, bias,
                                                  self.in_features, self.out_features, self.group,
                                                  threads=self.out_features * 32, group_size=256)
            return y
        return F.linear(x, self.dequantize(x.dtype), self.bias.to(x.dtype) if self.has_bias else None)

    def extra_repr(self):
        return f"in_features={self.in_features}, out_features={self.out_features}, group={self.group}, bits=4"


def quantize_linears(model: nn.Module, group: int = GROUP, skip=("lm_head",), search: bool = True, *, on_layer=None) -> int:
    """Replace eligible nn.Linear modules in place, reporting each completed replacement."""
    layers = []
    for name, module in model.named_modules():
        for child_name, child in module.named_children():
            full = f"{name}.{child_name}" if name else child_name
            if type(child) is not nn.Linear or any(full == s or full.endswith("." + s) for s in skip):
                continue
            if _group(child.in_features, group) is not None:
                layers.append((module, child_name))
    total = len(layers)
    if on_layer is not None and total:
        on_layer(0, total)
    for index, (module, child_name) in enumerate(layers, 1):
        setattr(module, child_name, Int4Linear(getattr(module, child_name), group, search))
        if on_layer is not None:
            on_layer(index, total)
    return total
