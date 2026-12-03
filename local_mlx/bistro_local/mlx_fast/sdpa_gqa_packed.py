"""Packed-row GQA attention for a 2-8 row verify window over a long KV cache.

Port of `MTPLX-main/mtplx/kernels/sdpa_gqa_packed.py` and its reduce kernel
from `MTPLX-main/mtplx/kernels/sdpa_2pass_paged.py` (Apache-2.0, Copyright
2026 Youssof Altoukhi; "Powered by MTPLX", https://github.com/youssofal/mtplx).

Why: MLX's fused SDPA sends q_len 2..8 to `sdpa_vector_2pass` with a
`(32, gqa, q_len)` threadgroup, so every (gqa x q_len) simdgroup loads the
*same* KV rows. This kernel keeps the q=1 topology — `(32, gqa, 1)`, one KV
row streamed once per simdgroup — and carries all `q_len` query rows in
registers, packing their score reductions into one `float4` butterfly and (for
rows 4..7) a second bank. Two passes: per-block unnormalized partials with a
running max, then a log-sum-exp reduce (`_reduce`).

Semantics are tail-causal: query row `j` attends to KV row `n <= offset - qlen
+ j`, which is exactly `mx.fast.scaled_dot_product_attention(..., mask="causal")`
over a cache that already holds the pending rows. Rows `>= offset` (the
capacity padding of `mlx_lm`'s `KVCache`) are never read, and the full buffers
are passed so the kernel does not force a copy of a sliced view.
"""
from __future__ import annotations

import sys
from functools import lru_cache

import mlx.core as mx

from . import bump, enabled, note
from .metal import available, kernel, tag

HEAD_DIMS = (64, 96, 128, 256)
MIN_CAPACITY = 0     # engage at every length the contract allows (timing receipt decides)


def _blocks(capacity: int) -> int:
    if capacity >= 65536:
        return 1024
    if capacity >= 16384:
        return 512
    return 256


def _partials_dtype(dtype):
    # Unnormalized partials overflow fp16 at 65504 (MTPLX issue #526); fp32 there,
    # bf16 keeps fp32's exponent range.
    return mx.float32 if dtype == mx.float16 else dtype


@lru_cache(maxsize=None)
def _partials(q_len: int, head_dim: int, gqa: int, dtype):
    qh = q_len - 4 if q_len > 4 else 0
    source = """
        constexpr int BD = 32;
        constexpr int qk_per_thread = D / BD;
        constexpr int v_per_thread = V / BD;
        constexpr int QH = (QL > 4) ? (QL - 4) : 0;

        typedef float U;

        const int kv_head_idx = threadgroup_position_in_grid.x;
        const int block_idx = threadgroup_position_in_grid.z;
        const int gqa_idx = thread_position_in_threadgroup.y;
        const int simd_lid = thread_index_in_simdgroup;
        const int n_kv = static_cast<int>(offset[0]);

        const int q_head_idx = kv_head_idx * GQA_F + gqa_idx;

        thread U q[QL][qk_per_thread];
        thread U o[QL][v_per_thread];
        float4 max_score = Limits<U>::finite_min;
        float4 sum_exp = 0.0f;
        float4 max_score2 = Limits<U>::finite_min;
        float4 sum_exp2 = 0.0f;

        for (int j = 0; j < QL; ++j) {
            const device InT* q_ptr = queries
                + (q_head_idx * QL + j) * D + simd_lid * qk_per_thread;
            for (int i = 0; i < qk_per_thread; ++i) {
                q[j][i] = static_cast<U>(scale) * static_cast<U>(q_ptr[i]);
            }
            for (int i = 0; i < v_per_thread; ++i) {
                o[j][i] = 0.0f;
            }
        }

        const device InT* k_ptr = keys
            + (size_t)kv_head_idx * k_head_seq * D
            + (size_t)block_idx * D + simd_lid * qk_per_thread;
        const device InT* v_ptr = values
            + (size_t)kv_head_idx * v_head_seq * D
            + (size_t)block_idx * D + simd_lid * v_per_thread;

        const int n_full = n_kv - QL;

        for (int n = block_idx; n <= n_full; n += blocks) {
            U k_vec[qk_per_thread];
            for (int i = 0; i < qk_per_thread; ++i) {
                k_vec[i] = static_cast<U>(k_ptr[i]);
            }
            float4 score = 0.0f;
            float4 score2 = 0.0f;
            for (int i = 0; i < qk_per_thread; ++i) {
                score.x += q[0][i] * k_vec[i];
                if (QL > 1) score.y += q[1][i] * k_vec[i];
                if (QL > 2) score.z += q[2][i] * k_vec[i];
                if (QL > 3) score.w += q[3][i] * k_vec[i];
                if (QH > 0) score2.x += q[4][i] * k_vec[i];
                if (QH > 1) score2.y += q[5][i] * k_vec[i];
                if (QH > 2) score2.z += q[6][i] * k_vec[i];
                if (QH > 3) score2.w += q[7][i] * k_vec[i];
            }
            for (int off = 16; off > 0; off >>= 1) {
                score += simd_shuffle_xor(score, off);
                if (QH > 0) score2 += simd_shuffle_xor(score2, off);
            }
            float4 new_max = metal::max(max_score, score);
            float4 factor = fast::exp(max_score - new_max);
            float4 exp_score = fast::exp(score - new_max);
            max_score = new_max;
            sum_exp = sum_exp * factor + exp_score;
            float4 factor2 = 1.0f;
            float4 exp_score2 = 0.0f;
            if (QH > 0) {
                float4 new_max2 = metal::max(max_score2, score2);
                factor2 = fast::exp(max_score2 - new_max2);
                exp_score2 = fast::exp(score2 - new_max2);
                max_score2 = new_max2;
                sum_exp2 = sum_exp2 * factor2 + exp_score2;
            }
            for (int i = 0; i < v_per_thread; ++i) {
                const U v = static_cast<U>(v_ptr[i]);
                o[0][i] = o[0][i] * factor.x + exp_score.x * v;
                if (QL > 1) o[1][i] = o[1][i] * factor.y + exp_score.y * v;
                if (QL > 2) o[2][i] = o[2][i] * factor.z + exp_score.z * v;
                if (QL > 3) o[3][i] = o[3][i] * factor.w + exp_score.w * v;
                if (QH > 0) o[4][i] = o[4][i] * factor2.x + exp_score2.x * v;
                if (QH > 1) o[5][i] = o[5][i] * factor2.y + exp_score2.y * v;
                if (QH > 2) o[6][i] = o[6][i] * factor2.z + exp_score2.z * v;
                if (QH > 3) o[7][i] = o[7][i] * factor2.w + exp_score2.w * v;
            }
            k_ptr += (size_t)blocks * D;
            v_ptr += (size_t)blocks * D;
        }

        {
            const int first = n_full + 1;
            int n0 = block_idx;
            if (n0 < first) {
                const int steps = (first - n0 + blocks - 1) / blocks;
                n0 += steps * blocks;
            }
            const device InT* k_tail = keys
                + (size_t)kv_head_idx * k_head_seq * D
                + (size_t)n0 * D + simd_lid * qk_per_thread;
            const device InT* v_tail = values
                + (size_t)kv_head_idx * v_head_seq * D
                + (size_t)n0 * D + simd_lid * v_per_thread;
            for (int n = n0; n < n_kv; n += blocks) {
                U k_vec[qk_per_thread];
                for (int i = 0; i < qk_per_thread; ++i) {
                    k_vec[i] = static_cast<U>(k_tail[i]);
                }
                float4 score = 0.0f;
                float4 score2 = 0.0f;
                for (int i = 0; i < qk_per_thread; ++i) {
                    score.x += q[0][i] * k_vec[i];
                    if (QL > 1) score.y += q[1][i] * k_vec[i];
                    if (QL > 2) score.z += q[2][i] * k_vec[i];
                    if (QL > 3) score.w += q[3][i] * k_vec[i];
                    if (QH > 0) score2.x += q[4][i] * k_vec[i];
                    if (QH > 1) score2.y += q[5][i] * k_vec[i];
                    if (QH > 2) score2.z += q[6][i] * k_vec[i];
                    if (QH > 3) score2.w += q[7][i] * k_vec[i];
                }
                for (int off = 16; off > 0; off >>= 1) {
                    score += simd_shuffle_xor(score, off);
                    if (QH > 0) score2 += simd_shuffle_xor(score2, off);
                }
                float4 vis;
                vis.x = (n <= n_kv - QL + 0) ? 1.0f : 0.0f;
                vis.y = (QL > 1 && n <= n_kv - QL + 1) ? 1.0f : 0.0f;
                vis.z = (QL > 2 && n <= n_kv - QL + 2) ? 1.0f : 0.0f;
                vis.w = (QL > 3 && n <= n_kv - QL + 3) ? 1.0f : 0.0f;
                score = score * vis + (1.0f - vis) * Limits<U>::finite_min;
                float4 new_max = metal::max(max_score, score);
                float4 factor = fast::exp(max_score - new_max);
                float4 exp_score = fast::exp(score - new_max) * vis;
                max_score = new_max;
                sum_exp = sum_exp * factor + exp_score;
                float4 factor2 = 1.0f;
                float4 exp_score2 = 0.0f;
                if (QH > 0) {
                    float4 vis2;
                    vis2.x = (n <= n_kv - QL + 4) ? 1.0f : 0.0f;
                    vis2.y = (QH > 1 && n <= n_kv - QL + 5) ? 1.0f : 0.0f;
                    vis2.z = (QH > 2 && n <= n_kv - QL + 6) ? 1.0f : 0.0f;
                    vis2.w = (QH > 3 && n <= n_kv - QL + 7) ? 1.0f : 0.0f;
                    score2 = score2 * vis2 + (1.0f - vis2) * Limits<U>::finite_min;
                    float4 new_max2 = metal::max(max_score2, score2);
                    factor2 = fast::exp(max_score2 - new_max2);
                    exp_score2 = fast::exp(score2 - new_max2) * vis2;
                    max_score2 = new_max2;
                    sum_exp2 = sum_exp2 * factor2 + exp_score2;
                }
                for (int i = 0; i < v_per_thread; ++i) {
                    const U v = static_cast<U>(v_tail[i]);
                    o[0][i] = o[0][i] * factor.x + exp_score.x * v;
                    if (QL > 1) o[1][i] = o[1][i] * factor.y + exp_score.y * v;
                    if (QL > 2) o[2][i] = o[2][i] * factor.z + exp_score.z * v;
                    if (QL > 3) o[3][i] = o[3][i] * factor.w + exp_score.w * v;
                    if (QH > 0) o[4][i] = o[4][i] * factor2.x + exp_score2.x * v;
                    if (QH > 1) o[5][i] = o[5][i] * factor2.y + exp_score2.y * v;
                    if (QH > 2) o[6][i] = o[6][i] * factor2.z + exp_score2.z * v;
                    if (QH > 3) o[7][i] = o[7][i] * factor2.w + exp_score2.w * v;
                }
                k_tail += (size_t)blocks * D;
                v_tail += (size_t)blocks * D;
            }
        }

        for (int j = 0; j < QL; ++j) {
            const int o_offset = q_head_idx * QL + j;
            device PartT* p = partials
                + ((size_t)o_offset * blocks + block_idx) * V
                + simd_lid * v_per_thread;
            for (int i = 0; i < v_per_thread; ++i) {
                p[i] = static_cast<PartT>(o[j][i]);
            }
            if (simd_lid == 0) {
                const float se = (j < 4) ? sum_exp[j] : sum_exp2[j - 4];
                const float ms = (j < 4) ? max_score[j] : max_score2[j - 4];
                sums[o_offset * blocks + block_idx] = se;
                maxs[o_offset * blocks + block_idx] = ms;
            }
        }
    """
    return kernel(("gqa-partials", q_len, head_dim, gqa), f"bistro_mlxfast_gqa_partials_q{q_len}_d{head_dim}_g{gqa}",
                  ["queries", "keys", "values", "offset", "k_head_seq", "v_head_seq", "scale", "blocks"],
                  ["partials", "sums", "maxs"], source)


@lru_cache(maxsize=None)
def _reduce(head_dim: int, dtype):
    source = """
        constexpr int BN = 32;
        constexpr int BD = 32;
        constexpr int elem_per_thread = V / BD;

        typedef float U;

        thread U o[elem_per_thread] = {0};
        threadgroup U outputs[BN * BD];

        const int head_idx = threadgroup_position_in_grid.x;
        const int q_seq_idx = threadgroup_position_in_grid.y;
        const int q_offset = head_idx * threadgroups_per_grid.y + q_seq_idx;
        partials += q_offset * blocks * V + simdgroup_index_in_threadgroup * V
            + thread_index_in_simdgroup * elem_per_thread;
        sums += q_offset * blocks;
        maxs += q_offset * blocks;
        out += q_offset * V + simdgroup_index_in_threadgroup * elem_per_thread;

        U sum_exp_score = 0.0f;
        U max_score = Limits<U>::finite_min;

        for (int b = 0; b < blocks / BN; ++b) {
            max_score = metal::max(max_score, maxs[thread_index_in_simdgroup + BN * b]);
        }
        max_score = simd_max(max_score);

        for (int b = 0; b < blocks / BN; ++b) {
            U factor = fast::exp(maxs[thread_index_in_simdgroup + BN * b] - max_score);
            sum_exp_score += factor * sums[thread_index_in_simdgroup + BN * b];
        }
        sum_exp_score = simd_sum(sum_exp_score);

        for (int b = 0; b < blocks / BN; ++b) {
            U factor = fast::exp(maxs[simdgroup_index_in_threadgroup] - max_score);
            for (int i = 0; i < elem_per_thread; ++i) {
                o[i] += factor * static_cast<U>(partials[i]);
            }
            maxs += BN;
            sums += BN;
            partials += BN * V;
        }

        for (int i = 0; i < elem_per_thread; ++i) {
            outputs[thread_index_in_simdgroup * BD + simdgroup_index_in_threadgroup] = o[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            o[i] = simd_sum(outputs[simdgroup_index_in_threadgroup * BD + thread_index_in_simdgroup]);
            o[i] = sum_exp_score == 0.0f ? o[i] : (o[i] / sum_exp_score);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (thread_index_in_simdgroup == 0) {
            for (int i = 0; i < elem_per_thread; ++i) {
                out[i] = static_cast<InT>(o[i]);
            }
        }
    """
    return kernel(("gqa-reduce", head_dim, tag(dtype)), f"bistro_mlxfast_gqa_reduce_d{head_dim}_{tag(dtype)}",
                  ["partials", "sums", "maxs", "blocks"], ["out"], source)


def sdpa_gqa_packed(queries, keys, values, offset: int, scale: float):
    """Tail-causal SDPA over the first `offset` rows of full KV buffers, or None.

    `keys`/`values` must be the whole allocated `[B, Hk, capacity, D]` buffers
    (`mlx_lm`'s `KVCache.keys` / `.values`), not `[..., :offset, :]` views.
    """
    if not available():
        note("gqa", "no metal")
        return None
    if queries.ndim != 4 or keys.ndim != 4 or values.ndim != 4:
        note("gqa", "ndim")
        return None
    bsz, hq, q_len, d = (int(v) for v in queries.shape)
    if bsz != 1 or not 2 <= q_len <= 8:
        note("gqa", f"bsz/q_len {bsz}/{q_len}")
        return None
    hk = int(keys.shape[1])
    capacity = int(keys.shape[2])
    if int(values.shape[1]) != hk or int(values.shape[2]) != capacity:
        note("gqa", "kv layout")
        return None
    if int(keys.shape[3]) != d or int(values.shape[3]) != d or d not in HEAD_DIMS:
        note("gqa", f"head_dim {d}")
        return None
    if hk <= 0 or hq % hk or 32 * (hq // hk) > 1024:
        note("gqa", "gqa heads")
        return None
    if queries.dtype not in (mx.bfloat16, mx.float16):
        note("gqa", f"dtype {tag(queries.dtype)}")
        return None
    if keys.dtype != queries.dtype or values.dtype != queries.dtype:
        note("gqa", "kv dtype")
        return None
    if not 0 < int(offset) <= capacity or int(offset) < q_len:
        note("gqa", f"offset {offset}")
        return None
    if capacity < MIN_CAPACITY:
        note("gqa", f"capacity {capacity}")
        return None
    blocks = _blocks(capacity)
    gqa = hq // hk
    pdt = _partials_dtype(queries.dtype)
    off = mx.array([int(offset)], dtype=mx.int32)
    partials, sums, maxs = _partials(q_len, d, gqa, queries.dtype)(
        inputs=[queries, keys, values, off, capacity, capacity, float(scale), int(blocks)],
        template=[("InT", queries.dtype), ("PartT", pdt), ("D", d), ("V", d), ("GQA_F", gqa), ("QL", q_len)],
        grid=(hk * 32, gqa, blocks), threadgroup=(32, gqa, 1),
        output_shapes=[(bsz, hq, q_len, blocks, d), (bsz, hq, q_len, blocks), (bsz, hq, q_len, blocks)],
        output_dtypes=[pdt, mx.float32, mx.float32])
    (out,) = _reduce(d, queries.dtype)(
        inputs=[partials, sums, maxs, int(blocks)], template=[("InT", queries.dtype), ("V", d)],
        grid=(bsz * hq * 1024, q_len, 1), threadgroup=(1024, 1, 1),
        output_shapes=[queries.shape], output_dtypes=[queries.dtype])
    bump("gqa", "engage")
    return out


_STOCK = None


def _attention(queries, keys, values, cache, scale, mask=None, sinks=None):
    global _STOCK
    # `mask` is `None`, the string "causal", or an mx.array (a windowed mask).
    # Never compare an array with `in`: mlx raises before the fallback.
    simple_mask = mask is None or (isinstance(mask, str) and mask == "causal")
    if enabled("gqa") and sinks is None and simple_mask:
        try:
            from mlx_lm.models.cache import KVCache

            if type(cache) is KVCache and not hasattr(cache, "bits") and cache.keys is not None:
                q_len = int(queries.shape[2])
                if MIN_CAPACITY <= cache.offset and cache.keys.shape[0] == 1 and 2 <= q_len <= 8:
                    out = sdpa_gqa_packed(queries, cache.keys, cache.values, cache.offset, scale)
                    if out is not None:
                        return out
        except Exception as exc:  # a fork never breaks a chat
            note("gqa", f"{type(exc).__name__}: {exc}")
    return _STOCK(queries, keys, values, cache=cache, scale=scale, mask=mask, sinks=sinks)


def install() -> str:
    """Wrap `mlx_lm`'s `scaled_dot_product_attention` behind the `gqa` switch."""
    global _STOCK
    import mlx_lm.models.base as base

    stock = base.scaled_dot_product_attention
    if getattr(stock, "_bistro_mlx_fast", False):
        return "already installed"
    _STOCK = stock
    _attention._bistro_mlx_fast = True
    patched = 0
    for name, module in list(sys.modules.items()):
        if not name.startswith("mlx_lm.models"):
            continue
        if getattr(module, "scaled_dot_product_attention", None) is stock:
            module.scaled_dot_product_attention = _attention
            patched += 1
    base.scaled_dot_product_attention = _attention
    return f"installed ({patched} modules)"
