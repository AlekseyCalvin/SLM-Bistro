"""Fused `h = x + residual; normed = rms_norm(h, weight, eps)` for tiny row counts.

Port of `MTPLX-main/mtplx/kernels/fused_norm.py` (Apache-2.0, Copyright 2026
Youssof Altoukhi; "Powered by MTPLX", https://github.com/youssofal/mtplx),
including its exact-fit variant. The point is dispatch: four kernels (add,
square-reduce, rsqrt, scale) collapse into one, and the add's rounding to the
activation dtype is kept so the result matches the stock pair.

Bitwise contract (verified in `tests/gpu/mlx_fast_norm.py` and
`tests/test_mlx_fast.py`): the residual is added in the input dtype, squared in
float32, reduced with one `simd_sum` per simdgroup and combined through
threadgroup memory, then `precise::rsqrt(acc / axis + eps)`; the writeback is
`weight * T(float(h) * inv)` — the order MLX's own `rms_single_row` uses.
"""
from __future__ import annotations

from functools import lru_cache

import mlx.core as mx

from . import bump
from .metal import available, kernel, rows, tag


def eligible(x, residual, weight) -> bool:
    if x is None or residual is None or weight is None:
        return False
    if x.dtype not in (mx.bfloat16, mx.float16):
        return False
    if residual.dtype != x.dtype or weight.dtype != x.dtype:
        return False
    if tuple(x.shape) != tuple(residual.shape):
        return False
    if x.ndim < 2 or weight.ndim != 1:
        return False
    if int(x.shape[-1]) != int(weight.shape[0]):
        return False
    return int(x.shape[-1]) > 0


@lru_cache(maxsize=None)
def _looped(dtype, axis: int):
    header = """
        using namespace metal;
        constant constexpr int SIMD_SIZE = 32;
        constant constexpr int N_READS = 4;
    """
    source = """
        uint row = threadgroup_position_in_grid.x;
        uint lid = thread_position_in_threadgroup.x;
        uint lsize = threads_per_threadgroup.x;
        uint simd_lane_id = thread_index_in_simdgroup;
        uint simd_group_id = simdgroup_index_in_threadgroup;

        threadgroup float local_inv_mean[1];
        threadgroup float local_sums[SIMD_SIZE];

        int axis = int(axis_size);
        size_t row_offset = size_t(row) * size_t(axis);
        float acc = 0.0f;

        for (uint r = 0; r < uint(axis); r += lsize * N_READS) {
          uint base = r + lid * N_READS;
          for (int i = 0; i < N_READS; ++i) {
            uint idx = base + uint(i);
            if (idx < uint(axis)) {
              T h_val = x[row_offset + idx] + residual[row_offset + idx];
              acc += float(h_val) * float(h_val);
            }
          }
        }

        acc = simd_sum(acc);
        if (simd_group_id == 0) {
          local_sums[simd_lane_id] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_lane_id == 0) {
          local_sums[simd_group_id] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_group_id == 0) {
          acc = simd_sum(local_sums[simd_lane_id]);
          if (simd_lane_id == 0) {
            local_inv_mean[0] = metal::precise::rsqrt(acc / float(axis) + eps);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = 0; r < uint(axis); r += lsize * N_READS) {
          uint base = r + lid * N_READS;
          for (int i = 0; i < N_READS; ++i) {
            uint idx = base + uint(i);
            if (idx < uint(axis)) {
              T h_val = x[row_offset + idx] + residual[row_offset + idx];
              h[row_offset + idx] = h_val;
              normed[row_offset + idx] =
                weight[idx] * static_cast<T>(float(h_val) * local_inv_mean[0]);
            }
          }
        }
    """
    return kernel(("norm-looped", axis, tag(dtype)), f"bistro_mlxfast_add_rmsnorm_{tag(dtype)}_{axis}",
                  ["x", "residual", "weight", "eps", "axis_size"], ["h", "normed"], source, header)


@lru_cache(maxsize=None)
def _exact(dtype, axis: int):
    header = f"""
        using namespace metal;
        constant constexpr int SIMD_SIZE = 32;
        constant constexpr int N_READS = 4;
        constant constexpr int AXIS = {axis};
    """
    source = """
        uint row = threadgroup_position_in_grid.x;
        uint lid = thread_position_in_threadgroup.x;
        uint simd_lane_id = thread_index_in_simdgroup;
        uint simd_group_id = simdgroup_index_in_threadgroup;

        threadgroup float local_inv_mean[1];
        threadgroup float local_sums[SIMD_SIZE];

        size_t row_offset = size_t(row) * size_t(AXIS);
        uint base = lid * N_READS;

        T h_vals[N_READS];
        float acc = 0.0f;
        for (int i = 0; i < N_READS; ++i) {
          T h_val = x[row_offset + base + i] + residual[row_offset + base + i];
          h_vals[i] = h_val;
          float f = static_cast<float>(h_val);
          acc += f * f;
        }

        acc = simd_sum(acc);
        if (simd_group_id == 0) {
          local_sums[simd_lane_id] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_lane_id == 0) {
          local_sums[simd_group_id] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_group_id == 0) {
          acc = simd_sum(local_sums[simd_lane_id]);
          if (simd_lane_id == 0) {
            local_inv_mean[0] = metal::precise::rsqrt(acc / float(AXIS) + eps);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float inv = local_inv_mean[0];
        for (int i = 0; i < N_READS; ++i) {
          uint idx = base + uint(i);
          T h_val = h_vals[i];
          h[row_offset + idx] = h_val;
          normed[row_offset + idx] = weight[idx] * static_cast<T>(float(h_val) * inv);
        }
    """
    return kernel(("norm-exact", axis, tag(dtype)), f"bistro_mlxfast_add_rmsnorm_exact_{tag(dtype)}_{axis}",
                  ["x", "residual", "weight", "eps"], ["h", "normed"], source, header)


def _exact_threads(axis: int) -> int | None:
    if axis <= 0 or axis % (32 * 4) != 0:
        return None
    threads = axis // 4
    return threads if threads <= 1024 else None


def fused_add_rmsnorm(x, residual, weight, eps: float, *, threadgroup_size: int | None = None):
    """`(x + residual, rms_norm(x + residual, weight, eps))`, or the stock pair."""
    if not available() or not eligible(x, residual, weight):
        bump("norm", "bypass")
        h = x + residual
        return h, mx.fast.rms_norm(h, weight, eps).astype(x.dtype)

    leading = x.shape[:-1]
    axis = int(x.shape[-1])
    n = rows(x)
    x2 = x.reshape(n, axis)
    r2 = residual.reshape(n, axis)
    exact = _exact_threads(axis) if threadgroup_size is None else None
    if exact is not None:
        h, normed = _exact(x.dtype, axis)(
            inputs=[x2, r2, weight, float(eps)], template=[("T", x.dtype)],
            grid=(exact * n, 1, 1), threadgroup=(exact, 1, 1),
            output_shapes=[(n, axis), (n, axis)], output_dtypes=[x.dtype, x.dtype])
    else:
        threads = 1024 if threadgroup_size is None else int(threadgroup_size)
        h, normed = _looped(x.dtype, axis)(
            inputs=[x2, r2, weight, float(eps), axis], template=[("T", x.dtype)],
            grid=(threads * n, 1, 1), threadgroup=(threads, 1, 1),
            output_shapes=[(n, axis), (n, axis)], output_dtypes=[x.dtype, x.dtype])
    bump("norm", "engage")
    return h.reshape(*leading, axis), normed.reshape(*leading, axis)
