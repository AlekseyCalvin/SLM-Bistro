"""Verify-shape (2-8 row) affine-quantized matmul for MLX.

Port of `MTPLX-main/mtplx/verify_kernels.py` (Apache-2.0, Copyright 2026
Youssof Altoukhi; "Powered by MTPLX", https://github.com/youssofal/mtplx),
split-K morphology. Stock `mx.quantized_matmul` is tuned for M=1 decode and
large-M prefill; the 2-8 rows of a speculative verify window underuse memory
bandwidth, and at a huge N (`lm_head`) the tiny-tile grid thrashes the
scheduler. The kernel gives each threadgroup's simdgroups the same 4 output
columns, splits K across them, and reduces through threadgroup memory:

  * one 32-bit pack (8 weights) per lane iteration for 4/8-bit, one 16-value
    "hexpack" (3 words) for 6-bit, so weight loads stay coalesced 32-bit and
    activation loads stay `vec<T,8>`;
  * no per-pack dequant buffer: the weight is rebuilt in registers from
    `scale * q + bias`, exactly the affine dequantization MLX stores;
  * fp32 accumulation, `simd_sum`, then K_PARTS partials summed once.

Numerics differ from stock only in accumulation order (fp32 in both), so the
result is in the same tail-ULP class; `tests/test_mlx_fast.py` checks KL and
top-1 against `quantized_matmul` and the timing receipt decides the default.
"""
from __future__ import annotations

from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn

from . import bump, enabled
from .metal import available, kernel, tag

ROWS = (2, 3, 4, 5, 6, 7, 8)
BITS = (4, 6, 8)
GROUPS = (32, 64, 128)
MAX_ROWS = 8

#: (bits, rows) where the kernel measured faster than stock `quantized_matmul`
#: in-graph on the M3 / MLX 0.32.4 (receipt: tests/gpu/mlx_fast_kernels_results.json).
#: 4-bit at 8 rows spills (32 accumulators, 0.35x) and 8-bit never clears the
#: dispatch cost, so both keep the stock kernel.
FAST_SHAPES = {(4, 4), (4, 5), (4, 6), (4, 7), (6, 6), (6, 7), (6, 8)}
#: K/N floor from the same sweep: at K=1024/N=1024 the kernel is neutral
#: (0.92-1.04x), below it the launch cost wins (0.57-0.76x). bf16 loads are
#: twice the bytes per element of the fp16 probe and only pay above N=8192, so
#: bf16 is held to a vocabulary-sized N (measured 1.12-1.65x there).
MIN_K = 1024
MIN_N = 2048
MIN_N_BF16 = 8192

_HEX6 = (
    "(wa & 0x3Fu)",
    "((wa >> 6) & 0x3Fu)",
    "((wa >> 12) & 0x3Fu)",
    "((wa >> 18) & 0x3Fu)",
    "((wa >> 24) & 0x3Fu)",
    "(((wa >> 30) & 0x3u) | ((wb & 0xFu) << 2))",
    "((wb >> 4) & 0x3Fu)",
    "((wb >> 10) & 0x3Fu)",
    "((wb >> 16) & 0x3Fu)",
    "((wb >> 22) & 0x3Fu)",
    "(((wb >> 28) & 0xFu) | ((wc & 0x3u) << 4))",
    "((wc >> 2) & 0x3Fu)",
    "((wc >> 8) & 0x3Fu)",
    "((wc >> 14) & 0x3Fu)",
    "((wc >> 20) & 0x3Fu)",
    "((wc >> 26) & 0x3Fu)",
)


def _pack_block(m: int, bits: int) -> str:
    out = ["int k_base = pack * {u};", "int gi = k_base / GS;"]
    u = 16 if bits == 6 else 8
    out[0] = f"int k_base = pack * {u};"
    for r in range(m):
        out.append(f"Vec8 v{r} = xv[({r} * K + k_base) / 8];")
        if bits == 6:
            out.append(f"Vec8 u{r} = xv[({r} * K + k_base) / 8 + 1];")
    if bits == 6:
        for j in range(4):
            out.append(f"uint32_t wa{j} = w_q[(n0 + {j}) * K_by_w + pack * 3];"
                       f" uint32_t wb{j} = w_q[(n0 + {j}) * K_by_w + pack * 3 + 1];"
                       f" uint32_t wc{j} = w_q[(n0 + {j}) * K_by_w + pack * 3 + 2];")
    elif bits == 4:
        for j in range(4):
            out.append(f"uint32_t p{j} = w_q[(n0 + {j}) * K_by_p + pack];")
    else:
        for j in range(4):
            out.append(f"uint32_t pa{j} = w_q[(n0 + {j}) * K_by_w + pack * 2];"
                       f" uint32_t pb{j} = w_q[(n0 + {j}) * K_by_w + pack * 2 + 1];")
    for j in range(4):
        out.append(f"float s{j} = float(scales[(n0 + {j}) * K_by_gs + gi]);"
                   f" float b{j} = float(biases[(n0 + {j}) * K_by_gs + gi]);")
    for j in range(4):
        if bits == 6:
            out.append("{")
            out.append(f"    uint32_t wa = wa{j}; uint32_t wb = wb{j}; uint32_t wc = wc{j};")
            out.append(f"    float s = s{j}; float b = b{j};")
            for ki, expr in enumerate(_HEX6):
                out.append(f"    float w{ki} = float{expr} * s + b;")
                v = f"v{{r}}[{ki}]" if ki < 8 else f"u{{r}}[{ki - 8}]"
                for r in range(m):
                    out.append(f"    acc[{j} * {m} + {r}] += float({v.format(r=r)}) * w{ki};")
            out.append("}")
        elif bits == 4:
            out.append("{")
            out.append(f"    uint32_t packed = p{j}; float s = s{j}; float b = b{j};")
            out.append("    for (int ki = 0; ki < 8; ++ki) {")
            out.append("        float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;")
            for r in range(m):
                out.append(f"        acc[{j} * {m} + {r}] += float(v{r}[ki]) * wv;")
            out.append("    }")
            out.append("}")
        else:
            out.append("{")
            out.append(f"    uint32_t pa = pa{j}; uint32_t pb = pb{j}; float s = s{j}; float b = b{j};")
            out.append("    for (int ki = 0; ki < 4; ++ki) {")
            out.append("        float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;")
            out.append("        float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;")
            for r in range(m):
                out.append(f"        acc[{j} * {m} + {r}] += float(v{r}[ki]) * wa;")
                out.append(f"        acc[{j} * {m} + {r}] += float(v{r}[ki + 4]) * wb;")
            out.append("    }")
            out.append("}")
    return "\n            ".join(out)


@lru_cache(maxsize=None)
def _ksplit(m: int, bits: int, group_size: int, dtype, k_parts: int, kconst: int = 0):
    n_acc = 4 * m
    pack_unit = 16 if bits == 6 else 8
    words = "3 * (K / 16)" if bits == 6 else "K / 4"
    if kconst:
        decl = (f"constexpr int K = {kconst};\n"
                f"        constexpr int K_by_p = K / {pack_unit};\n"
                f"        constexpr int K_by_w = {words};\n"
                f"        constexpr int K_by_gs = K / GS;\n"
                f"        constexpr int per_part = K_by_p / K_PARTS;")
    else:
        decl = (f"int K = int(K_size);\n"
                f"        int K_by_p = K / {pack_unit};\n"
                f"        int K_by_w = {words};\n"
                f"        int K_by_gs = K / GS;\n"
                f"        int per_part = K_by_p / K_PARTS;")
    source = f"""
        using namespace metal;
        constexpr int GS = {group_size};
        constexpr int K_PARTS = {k_parts};
        constexpr int MROWS = {m};

        uint part = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        {decl}
        int N = int(N_size);
        int n0 = int(tg_n) * 4;
        int p_start = int(part) * per_part;
        int p_end = (int(part) == K_PARTS - 1) ? K_by_p : p_start + per_part;

        float acc[{n_acc}];
        _Pragma("unroll")
        for (int i = 0; i < {n_acc}; ++i) {{
            acc[i] = 0.0f;
        }}

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        for (int pack = p_start + int(lane); pack < p_end; pack += 32) {{
            {_pack_block(m, bits)}
        }}

        _Pragma("unroll")
        for (int i = 0; i < {n_acc}; ++i) {{
            acc[i] = simd_sum(acc[i]);
        }}

        threadgroup float partials[K_PARTS * {n_acc}];
        if (lane == 0) {{
            _Pragma("unroll")
            for (int i = 0; i < {n_acc}; ++i) {{
                partials[int(part) * {n_acc} + i] = acc[i];
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (part == 0 && lane < {n_acc}) {{
            float total = 0.0f;
            _Pragma("unroll")
            for (int p = 0; p < K_PARTS; ++p) {{
                total += partials[p * {n_acc} + int(lane)];
            }}
            int j = int(lane) / {m};
            int row = int(lane) - j * {m};
            y[row * N + n0 + j] = T(total);
        }}
    """
    name = (f"bistro_mlxfast_vk_m{m}_q{bits}_kp{k_parts}{f'_k{kconst}' if kconst else ''}"
            f"_gs{group_size}_{tag(dtype)}")
    return kernel(("qmm", m, bits, group_size, tag(dtype), k_parts, kconst), name,
                  ["x", "w_q", "scales", "biases", "K_size", "N_size"], ["y"], source)


def eligible_module(module) -> bool:
    if not isinstance(module, nn.QuantizedLinear):
        return False
    if int(getattr(module, "bits", 0) or 0) not in BITS:
        return False
    if int(getattr(module, "group_size", 0) or 0) not in GROUPS:
        return False
    if str(getattr(module, "mode", "affine")) != "affine":
        return False
    if getattr(module, "biases", None) is None:
        return False
    bits = int(module.bits)
    k = int(module.weight.shape[1]) * 32 // bits
    n = int(module.weight.shape[0])
    return k % 64 == 0 and n % 4 == 0 and k > 0 and n > 0


def fast_shape(bits: int, rows: int, k: int | None = None, n: int | None = None) -> bool:
    """Whether the verify kernel is the measured winner at this shape."""
    if (int(bits), int(rows)) not in FAST_SHAPES:
        return False
    if k is None or n is None:
        return True
    k, n = int(k), int(n)
    return k >= MIN_K and n >= MIN_N and (k >= 2048 or n >= 4096)


def _plan(module):
    """Promoted rows for this module, cached on it (False when it never engages)."""
    if not eligible_module(module):
        return False
    bits = int(module.bits)
    k = int(module.weight.shape[1]) * 32 // bits
    n = int(module.weight.shape[0])
    rows = {m for m in ROWS if (bits, m) in FAST_SHAPES and k >= 512 and n >= MIN_N}
    if not rows:
        return False
    return (frozenset(rows), k, n, bits, int(module.group_size))


def fast_qmm(x, module):
    """`x @ module.weight.T` (+ bias) through the verify kernel, or None."""
    plan = getattr(module, "_bistro_mlxfast_qmm", None)
    if plan is None:
        plan = _plan(module)
        try:
            module._bistro_mlxfast_qmm = plan
        except Exception:
            pass
    if not plan:
        return None
    rows, k, n, bits, group_size = plan
    if x.ndim < 2 or int(x.shape[-2]) not in rows or int(x.shape[-1]) != k:
        return None
    if x.dtype not in (mx.bfloat16, mx.float16) or module.scales.dtype != x.dtype or module.biases.dtype != x.dtype:
        return None
    if x.dtype == mx.bfloat16:
        if n < MIN_N_BF16 or k < 512:
            return None
    elif k < MIN_K or n < MIN_N or (k < 2048 and n < 4096):
        return None
    m = int(x.shape[-2])
    leading = x.shape[:-2]
    batch = 1
    for d in leading:
        batch *= int(d)
    if batch != 1:
        return None
    x2 = mx.contiguous(x.reshape(m, k))
    k_parts = 2 if n >= 4096 else 4
    if (k // (16 if bits == 6 else 8)) % k_parts:
        return None
    (y,) = _ksplit(m, bits, group_size, x.dtype, k_parts)(
        inputs=[x2, module.weight, module.scales, module.biases, k, n],
        template=[("T", x.dtype)], grid=(32 * k_parts, n // 4, 1), threadgroup=(32 * k_parts, 1, 1),
        output_shapes=[(m, n)], output_dtypes=[x.dtype])
    if "bias" in module:
        y = y + module["bias"]
    return y.reshape(*leading, m, n)


def install() -> str:
    """Patch `nn.QuantizedLinear.__call__` behind the `qmm` switch (idempotent)."""
    cls = nn.QuantizedLinear
    original = cls.__call__
    if getattr(original, "_bistro_mlx_fast", False):
        return "already installed"

    def __call__(self, x):
        if enabled("qmm") and getattr(x, "ndim", 0) >= 2:
            out = fast_qmm(x, self)
            if out is not None:
                bump("qmm", "engage")
                return out
        return original(self, x)

    __call__._bistro_mlx_fast = True
    __call__._bistro_original = original
    cls.__call__ = __call__
    return "installed"
