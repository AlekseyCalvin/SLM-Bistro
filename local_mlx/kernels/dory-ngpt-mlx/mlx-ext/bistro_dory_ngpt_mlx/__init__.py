"""`kernels >= 0.19` `[mlx-noarch]` Metal kernels for Dory nGPT operations.

Implements single-pass `float32`-accumulated SIMD-group Metal kernels matching
`bistro_local/mlx_models/dory.py:61-83`:
  - `justnorm(x)` (`eps = 1e-6`)
  - `loop_inject(state, input_h)`
  - `slerp_norm(res, out, alpha)`

Host-safe on import: imports no `mlx.core` at module top level so headless CPU
hosts and tests can inspect schemas and run NumPy reference checks (`ref_*`).
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np

EPS = 1e-6
_SLERP_REG_ITEMS = 16
_SLERP_MAX_AXIS = 256 * _SLERP_REG_ITEMS  # 4096 (covers Dory 4B hidden_size=2560)

_KERNEL_CACHE: dict[tuple, Any] = {}


def metal_available() -> bool:
    try:
        import mlx.core as mx

        return bool(mx.metal.is_available())
    except Exception:
        return False


def ref_justnorm(x: np.ndarray, eps: float = EPS) -> np.ndarray:
    """Exact NumPy float32-accumulated reference matching `dory.justnorm`."""
    arr = np.asarray(x)
    xf = arr.astype(np.float32, copy=False)
    denom = np.sqrt(np.sum(xf * xf, axis=-1, keepdims=True) + float(eps))
    return (xf / denom).astype(arr.dtype)


def ref_loop_inject(state: np.ndarray, input_h: np.ndarray, eps: float = EPS) -> np.ndarray:
    """Exact NumPy float32-accumulated reference matching `dory.loop_inject`."""
    st = np.asarray(state)
    ih = np.asarray(input_h)
    return ref_justnorm(st.astype(np.float32) + ih.astype(np.float32), eps=eps).astype(st.dtype)


def ref_slerp_norm(res: np.ndarray, out: np.ndarray, alpha: np.ndarray, eps: float = EPS) -> np.ndarray:
    """Exact NumPy float32-accumulated reference matching `dory.slerp_norm`."""
    r = np.asarray(res)
    o = np.asarray(out)
    al = np.asarray(alpha, dtype=np.float32)
    a = ref_justnorm(r.astype(np.float32), eps=eps)
    b = ref_justnorm(o.astype(np.float32), eps=eps)
    return ref_justnorm(a + al * (b - a), eps=eps).astype(r.dtype)


def _dtype_tag(mx, dtype) -> str:
    return {mx.float16: "fp16", mx.bfloat16: "bf16", mx.float32: "fp32"}.get(dtype, "unk")


def _get_kernel(key: tuple, name: str, input_names: list[str], output_names: list[str], header: str, source: str):
    import mlx.core as mx

    kern = _KERNEL_CACHE.get(key)
    if kern is None:
        kern = mx.fast.metal_kernel(
            name=name,
            input_names=input_names,
            output_names=output_names,
            header=header,
            source=source,
        )
        _KERNEL_CACHE[key] = kern
    return kern


_REDUCE_HEADER = f"""
    using namespace metal;
    constant constexpr int SIMD_SIZE = 32;
    constant constexpr float NGPT_EPS = {EPS}f;
"""


def _norm_kernel(dtype, tag: str, add_inputs: bool):
    op_kind = "loop_inject" if add_inputs else "justnorm"
    in_names = ["a", "b", "axis_size"] if add_inputs else ["a", "axis_size"]
    load_expr = (
        "(static_cast<float>(a[row_offset + col]) + static_cast<float>(b[row_offset + col]))"
        if add_inputs
        else "static_cast<float>(a[row_offset + col])"
    )
    source = f"""
        uint row = threadgroup_position_in_grid.x;
        uint lid = thread_position_in_threadgroup.x;
        uint lsize = threads_per_threadgroup.x;
        uint simd_lane_id = thread_index_in_simdgroup;
        uint simd_group_id = simdgroup_index_in_threadgroup;

        threadgroup float local_sums[SIMD_SIZE];
        threadgroup float local_inv[1];

        uint axis = uint(axis_size);
        size_t row_offset = size_t(row) * size_t(axis);
        float acc = 0.0f;
        for (uint col = lid; col < axis; col += lsize) {{
          float f = {load_expr};
          acc += f * f;
        }}
        acc = simd_sum(acc);
        if (simd_group_id == 0) local_sums[simd_lane_id] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_lane_id == 0) local_sums[simd_group_id] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_group_id == 0) {{
          acc = simd_sum(local_sums[simd_lane_id]);
          if (simd_lane_id == 0) local_inv[0] = metal::precise::rsqrt(acc + NGPT_EPS);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = local_inv[0];
        for (uint col = lid; col < axis; col += lsize) {{
          float f = {load_expr};
          out[row_offset + col] = static_cast<T>(f * inv);
        }}
    """
    return _get_kernel(
        (op_kind, tag),
        f"bistro_ngpt_{op_kind}_{tag}",
        in_names,
        ["out"],
        _REDUCE_HEADER,
        source,
    )


def _slerp_kernel(dtype, tag: str, threads: int):
    source = f"""
        uint row = threadgroup_position_in_grid.x;
        uint lid = thread_position_in_threadgroup.x;
        uint lsize = threads_per_threadgroup.x;
        uint simd_lane_id = thread_index_in_simdgroup;
        uint simd_group_id = simdgroup_index_in_threadgroup;

        threadgroup float local_sr[SIMD_SIZE];
        threadgroup float local_so[SIMD_SIZE];
        threadgroup float local_invs[2];

        uint axis = uint(axis_size);
        size_t row_offset = size_t(row) * size_t(axis);

        float rv[{_SLERP_REG_ITEMS}];
        float ov[{_SLERP_REG_ITEMS}];
        float sr = 0.0f;
        float so = 0.0f;
        int k = 0;
        for (uint col = lid; col < axis; col += lsize) {{
          float rf = static_cast<float>(res[row_offset + col]);
          float of = static_cast<float>(out[row_offset + col]);
          rv[k] = rf;
          ov[k] = of;
          sr += rf * rf;
          so += of * of;
          ++k;
        }}
        sr = simd_sum(sr);
        so = simd_sum(so);
        if (simd_group_id == 0) {{
          local_sr[simd_lane_id] = 0.0f;
          local_so[simd_lane_id] = 0.0f;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_lane_id == 0) {{
          local_sr[simd_group_id] = sr;
          local_so[simd_group_id] = so;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_group_id == 0) {{
          float tr = simd_sum(local_sr[simd_lane_id]);
          float to = simd_sum(local_so[simd_lane_id]);
          if (simd_lane_id == 0) {{
            local_invs[0] = metal::precise::rsqrt(tr + NGPT_EPS);
            local_invs[1] = metal::precise::rsqrt(to + NGPT_EPS);
          }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ir = local_invs[0];
        float io = local_invs[1];

        float su = 0.0f;
        k = 0;
        for (uint col = lid; col < axis; col += lsize) {{
          float a = rv[k] * ir;
          float b = ov[k] * io;
          float u = a + alpha[col] * (b - a);
          rv[k] = u;
          su += u * u;
          ++k;
        }}
        su = simd_sum(su);
        if (simd_group_id == 0) local_sr[simd_lane_id] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_lane_id == 0) local_sr[simd_group_id] = su;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_group_id == 0) {{
          float tu = simd_sum(local_sr[simd_lane_id]);
          if (simd_lane_id == 0) local_invs[0] = metal::precise::rsqrt(tu + NGPT_EPS);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float iu = local_invs[0];

        k = 0;
        for (uint col = lid; col < axis; col += lsize) {{
          y[row_offset + col] = static_cast<T>(rv[k] * iu);
          ++k;
        }}
    """
    return _get_kernel(
        ("slerp_norm", tag, threads),
        f"bistro_ngpt_slerp_{tag}_{threads}",
        ["res", "out", "alpha", "axis_size"],
        ["y"],
        _REDUCE_HEADER,
        source,
    )


def _rows_and_axis(x) -> tuple[tuple[int, ...], int, int]:
    leading = tuple(int(d) for d in x.shape[:-1])
    axis = int(x.shape[-1])
    rows = 1
    for d in leading:
        rows *= d
    return leading, rows, axis


def _pick_threads(axis: int) -> int:
    return 32 if axis <= 512 else 256


def justnorm(x):
    """L2 unit-sphere normalization along the last axis (float32 accumulation)."""
    import mlx.core as mx

    tag = _dtype_tag(mx, x.dtype)
    if x.ndim < 1 or tag == "unk" or not metal_available():
        xf = x.astype(mx.float32)
        return (xf * mx.rsqrt(mx.sum(xf * xf, axis=-1, keepdims=True) + EPS)).astype(x.dtype)
    leading, n_rows, axis = _rows_and_axis(x)
    if n_rows == 0 or axis == 0:
        return x
    threads = _pick_threads(axis)
    x2 = mx.contiguous(x.reshape(n_rows, axis))
    (y2,) = _norm_kernel(x.dtype, tag, add_inputs=False)(
        inputs=[x2, axis],
        template=[("T", x.dtype)],
        grid=(threads * n_rows, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(n_rows, axis)],
        output_dtypes=[x.dtype],
    )
    return y2.reshape(*leading, axis)


def loop_inject(state, input_h):
    """Fused residual add + float32 L2 unit-sphere normalization."""
    import mlx.core as mx

    tag = _dtype_tag(mx, state.dtype)
    if state.ndim < 1 or tuple(state.shape) != tuple(input_h.shape) or input_h.dtype != state.dtype or tag == "unk" or not metal_available():
        return justnorm((state + input_h).astype(mx.float32)).astype(state.dtype)
    leading, n_rows, axis = _rows_and_axis(state)
    if n_rows == 0 or axis == 0:
        return state
    threads = _pick_threads(axis)
    s2 = mx.contiguous(state.reshape(n_rows, axis))
    i2 = mx.contiguous(input_h.reshape(n_rows, axis))
    (y2,) = _norm_kernel(state.dtype, tag, add_inputs=True)(
        inputs=[s2, i2, axis],
        template=[("T", state.dtype)],
        grid=(threads * n_rows, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(n_rows, axis)],
        output_dtypes=[state.dtype],
    )
    return y2.reshape(*leading, axis)


def slerp_norm(res, out, alpha):
    """Single-kernel nGPT normalized spherical step `justnorm(justnorm(res) + alpha * (justnorm(out) - justnorm(res)))`."""
    import mlx.core as mx

    tag = _dtype_tag(mx, res.dtype)
    leading, n_rows, axis = _rows_and_axis(res)
    eligible = (
        metal_available()
        and tag != "unk"
        and res.ndim >= 1
        and tuple(res.shape) == tuple(out.shape)
        and out.dtype == res.dtype
        and 0 < axis <= _SLERP_MAX_AXIS
        and tuple(alpha.shape) == (axis,)
    )
    if not eligible:
        a = res.astype(mx.float32)
        a = a * mx.rsqrt(mx.sum(a * a, axis=-1, keepdims=True) + EPS)
        b = out.astype(mx.float32)
        b = b * mx.rsqrt(mx.sum(b * b, axis=-1, keepdims=True) + EPS)
        u = a + alpha.astype(mx.float32) * (b - a)
        return (u * mx.rsqrt(mx.sum(u * u, axis=-1, keepdims=True) + EPS)).astype(res.dtype)
    if n_rows == 0:
        return res
    threads = _pick_threads(axis)
    r2 = mx.contiguous(res.reshape(n_rows, axis))
    o2 = mx.contiguous(out.reshape(n_rows, axis))
    al = mx.contiguous(alpha.astype(mx.float32))
    (y2,) = _slerp_kernel(res.dtype, tag, threads)(
        inputs=[r2, o2, al, axis],
        template=[("T", res.dtype)],
        grid=(threads * n_rows, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(n_rows, axis)],
        output_dtypes=[res.dtype],
    )
    return y2.reshape(*leading, axis)
