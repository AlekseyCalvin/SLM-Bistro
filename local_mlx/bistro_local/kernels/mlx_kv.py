"""Fused compressed-KV Metal attention kernels and mlx-lm cache classes for MLX.

Implements:
- `FusedAffineKVCache`: packed affine K/V cache supporting symmetric int4 (`k4v4`),
  asymmetric `k8v4`, `k16v4`, `k8v2`, and exact `k16v16` (used for boundary layers),
  with pre-allocated step growth, online-softmax Metal kernels (single-pass and
  Split-K), GQA, causal chunked prefill, sliding windows, and sparse V dequant.
- `FusedPolarKVCache`: recursive PolarQuant (4-bit nibble-packed or 5-bit, symmetric
  or asymmetric K8/FP16 + Polar V) with Metal encode and fused top-down SIMD decode.
- `FusedQJLKVCache`: 1-bit Johnson-Lindenstrauss key sketching (XNOR + popcount in
  Metal registers) + packed int4 V cache (optional / measured).
- `patch_mlx_attention(model)`: idempotently hooks `scaled_dot_product_attention` so
  any mlx-lm model dispatches to `cache.attend(...)` when given one of these caches.

All cache classes follow mlx-lm's cache protocol:
`update_and_fetch`, `state`, `meta_state`, `from_state`, `trim`, `is_trimmable`,
`size`, `empty`, `nbytes`, `make_mask`.
"""
from __future__ import annotations

import math
import os
import sys
from functools import lru_cache
from typing import Any

import mlx.core as mx

from . import msl_sources as M

SPLIT_K_THRESHOLD = 512
SPLIT_K_CHUNK = 512
CACHE_STEP = 256
TAIL_TOKENS = 256       # newest tokens kept exact; older ones pack in blocks (MLX copies a buffer per write)
TAIL_BLOCK = 512        # decoded tokens accumulated before one packed append
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
PREFILL_MIN_SQ = 16
PREFILL_DEQUANT_BUDGET_BYTES = 128 << 20  # 128 MiB max transient per-layer FP16 K+V buffer


# ─────────────────────────────────────────────────────────────────────────────
# Compiled MLX Metal kernel caches
# ─────────────────────────────────────────────────────────────────────────────

@lru_cache(maxsize=64)
def _affine_single_kernel(head_dim: int, k_bits: int, v_bits: int, group_size: int):
    header, body = M.affine_sdpa_single_body(head_dim, k_bits, v_bits, group_size)
    return mx.fast.metal_kernel(
        name=f"bistro_sdpa_a_{head_dim}_k{k_bits}_v{v_bits}_g{group_size}",
        input_names=["Q", "K_q", "K_scales", "K_biases", "V_q", "V_scales", "V_biases", "params", "fparams"],
        output_names=["O"],
        header=header,
        source=body,
    )


@lru_cache(maxsize=64)
def _affine_partial_kernel(head_dim: int, k_bits: int, v_bits: int, group_size: int):
    header, body = M.affine_sdpa_partial_body(head_dim, k_bits, v_bits, group_size)
    return mx.fast.metal_kernel(
        name=f"bistro_sdpa_ap_{head_dim}_k{k_bits}_v{v_bits}_g{group_size}",
        input_names=["Q", "K_q", "K_scales", "K_biases", "V_q", "V_scales", "V_biases", "params", "fparams"],
        output_names=["partial_out", "partial_max", "partial_sum"],
        header=header,
        source=body,
    )


@lru_cache(maxsize=64)
def _affine_v2_single_kernel(
    head_dim: int, k_bits: int, v_bits: int, group_size: int, simds: int, slices: int, h_per_simd: int
):
    header, body = M.affine_gqa_v2_single_body(head_dim, k_bits, v_bits, group_size, h_per_simd, simds=simds, slices=slices)
    return mx.fast.metal_kernel(
        name=f"bistro_sdpa_v2_{head_dim}_k{k_bits}_v{v_bits}_g{group_size}_s{simds}_sl{slices}_h{h_per_simd}",
        input_names=["Q", "K_q", "K_scales", "K_biases", "V_q", "V_scales", "V_biases", "params", "fparams"],
        output_names=["O"],
        header=header,
        source=body,
    )


@lru_cache(maxsize=64)
def _affine_v2_partial_kernel(
    head_dim: int, k_bits: int, v_bits: int, group_size: int, simds: int, slices: int, h_per_simd: int, exact_tail: bool = False
):
    header, body = M.affine_gqa_v2_partial_body(head_dim, k_bits, v_bits, group_size, h_per_simd, simds=simds, slices=slices,
                                               exact_tail=exact_tail)
    return mx.fast.metal_kernel(
        name=f"bistro_sdpa_v2p_{head_dim}_k{k_bits}_v{v_bits}_g{group_size}_s{simds}_sl{slices}_h{h_per_simd}_t{int(exact_tail)}",
        input_names=["Q", "K_q", "K_scales", "K_biases", "V_q", "V_scales", "V_biases", "params", "fparams"]
                    + (["K_tail", "V_tail"] if exact_tail else []),
        output_names=["partial_out", "partial_max", "partial_sum"],
        header=header,
        source=body,
    )


@lru_cache(maxsize=32)
def _splitk_reduce_exp2_kernel(head_dim: int):
    header, body = M.splitk_reduce_exp2_body(head_dim)
    return mx.fast.metal_kernel(
        name=f"bistro_sdpa_red2_{head_dim}",
        input_names=["partial_out", "partial_max", "partial_sum", "rparams"],
        output_names=["O"],
        header=header,
        source=body,
    )


@lru_cache(maxsize=64)
def _affine_dequant_fp16_kernel(head_dim: int, bits: int, group_size: int):
    header, body = M.affine_dequant_fp16_body(head_dim, bits, group_size)
    return mx.fast.metal_kernel(
        name=f"bistro_deq_f16_{head_dim}_b{bits}_g{group_size}",
        input_names=["packed", "scales", "biases", "dparams"],
        output_names=["out"],
        header=header,
        source=body,
    )


@lru_cache(maxsize=32)
def _splitk_reduce_kernel(head_dim: int):
    header, body = M.splitk_reduce_body(head_dim)
    return mx.fast.metal_kernel(
        name=f"bistro_sdpa_reduce_{head_dim}",
        input_names=["partial_out", "partial_max", "partial_sum", "rparams"],
        output_names=["O"],
        header=header,
        source=body,
    )


@lru_cache(maxsize=32)
def _polar_encode_kernel(head_dim: int, bits: int, packed_4bit: bool):
    header, body = M.polar_encode_body(head_dim, bits, packed_4bit)
    return mx.fast.metal_kernel(
        name=f"bistro_polar_enc_{head_dim}_b{bits}_{int(packed_4bit)}",
        input_names=["inp", "eparams"],
        output_names=["angles_out", "norms_out"],
        header=header,
        source=body,
    )


@lru_cache(maxsize=32)
def _polar_single_kernel(head_dim: int, bits: int, packed_4bit: bool, k_mode: str, k_group: int):
    header, body = M.polar_sdpa_single_body(head_dim, bits, packed_4bit, k_mode=k_mode, k_group_size=k_group)
    return mx.fast.metal_kernel(
        name=f"bistro_sdpa_p_{head_dim}_b{bits}_{int(packed_4bit)}_{k_mode}_g{k_group}",
        input_names=["Q", "K_q", "K_aux", "K_bias", "V_angles", "V_norms", "params", "fparams"],
        output_names=["O"],
        header=header,
        source=body,
    )


@lru_cache(maxsize=32)
def _polar_partial_kernel(head_dim: int, bits: int, packed_4bit: bool, k_mode: str, k_group: int):
    header, body = M.polar_sdpa_partial_body(head_dim, bits, packed_4bit, k_mode=k_mode, k_group_size=k_group)
    return mx.fast.metal_kernel(
        name=f"bistro_sdpa_pp_{head_dim}_b{bits}_{int(packed_4bit)}_{k_mode}_g{k_group}",
        input_names=["Q", "K_q", "K_aux", "K_bias", "V_angles", "V_norms", "params", "fparams"],
        output_names=["partial_out", "partial_max", "partial_sum"],
        header=header,
        source=body,
    )


@lru_cache(maxsize=32)
def _qjl_single_kernel(head_dim: int, v_group: int):
    header, body = M.qjl_sdpa_single_body(head_dim, v_group_size=v_group)
    return mx.fast.metal_kernel(
        name=f"bistro_sdpa_qjl_{head_dim}_g{v_group}",
        input_names=["Q_sk", "Q_norms", "K_sk", "K_norms", "V_q", "V_scales", "V_biases", "params", "fparams"],
        output_names=["O"],
        header=header,
        source=body,
    )


@lru_cache(maxsize=32)
def _qjl_partial_kernel(head_dim: int, v_group: int):
    header, body = M.qjl_sdpa_partial_body(head_dim, v_group_size=v_group)
    return mx.fast.metal_kernel(
        name=f"bistro_sdpa_qjlp_{head_dim}_g{v_group}",
        input_names=["Q_sk", "Q_norms", "K_sk", "K_norms", "V_q", "V_scales", "V_biases", "params", "fparams"],
        output_names=["partial_out", "partial_max", "partial_sum"],
        header=header,
        source=body,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Packing / Quantization Helpers (MLX)
# ─────────────────────────────────────────────────────────────────────────────

def quantize_pack_affine(x: mx.array, bits: int, group_size: int) -> tuple[mx.array, mx.array, mx.array]:
    """Quantize `[B, H, S, D]` tensor along last dim into `(packed, scales, biases)`.

    Formula: `x_hat = q * scale + bias` where `q in [0, (1<<bits)-1]`.
    `scales` and `biases` are float16; `packed` is uint8 (or float16 when `bits == 16`).
    """
    if bits == 16:
        dummy = mx.zeros((1,), dtype=mx.float16)
        return x.astype(mx.float16), dummy, dummy

    B, H, S, D = x.shape
    if D % group_size != 0:
        raise ValueError(f"head_dim {D} is not divisible by group_size {group_size}")
    n_groups = D // group_size
    xf = x.astype(mx.float32).reshape(B, H, S, n_groups, group_size)
    lo = mx.min(xf, axis=-1, keepdims=True)
    hi = mx.max(xf, axis=-1, keepdims=True)
    qmax = float((1 << bits) - 1)
    scale = mx.maximum((hi - lo) / qmax, mx.array(1e-8, dtype=mx.float32))
    q = mx.clip(mx.round((xf - lo) / scale), 0.0, qmax).astype(mx.uint8).reshape(B, H, S, D)
    scales = scale.squeeze(-1).astype(mx.float16)
    biases = lo.squeeze(-1).astype(mx.float16)

    if bits == 8:
        packed = q
    elif bits == 4:
        pairs = q.reshape(B, H, S, D // 2, 2)
        packed = mx.bitwise_or(pairs[..., 0], mx.left_shift(pairs[..., 1], mx.array(4, dtype=mx.uint8)))
    elif bits == 2:
        quads = q.reshape(B, H, S, D // 4, 4)
        packed = mx.bitwise_or(
            mx.bitwise_or(quads[..., 0], mx.left_shift(quads[..., 1], mx.array(2, dtype=mx.uint8))),
            mx.bitwise_or(
                mx.left_shift(quads[..., 2], mx.array(4, dtype=mx.uint8)),
                mx.left_shift(quads[..., 3], mx.array(6, dtype=mx.uint8)),
            ),
        )
    else:
        raise ValueError(f"Unsupported bits: {bits}")
    return packed, scales, biases


def dequantize_unpack_affine(
    packed: mx.array,
    scales: mx.array,
    biases: mx.array,
    bits: int,
    group_size: int,
    head_dim: int,
) -> mx.array:
    """Reference unpack + dequantize matching `msl_sources.py` exactly."""
    if bits == 16:
        return packed.astype(mx.float32)
    B, H, S, _ = packed.shape
    if bits == 8:
        q = packed
    elif bits == 4:
        lo = mx.bitwise_and(packed, mx.array(0x0F, dtype=mx.uint8))
        hi = mx.right_shift(packed, mx.array(4, dtype=mx.uint8))
        q = mx.stack([lo, hi], axis=-1).reshape(B, H, S, head_dim)
    elif bits == 2:
        c0 = mx.bitwise_and(packed, mx.array(0x03, dtype=mx.uint8))
        c1 = mx.bitwise_and(mx.right_shift(packed, mx.array(2, dtype=mx.uint8)), mx.array(0x03, dtype=mx.uint8))
        c2 = mx.bitwise_and(mx.right_shift(packed, mx.array(4, dtype=mx.uint8)), mx.array(0x03, dtype=mx.uint8))
        c3 = mx.bitwise_and(mx.right_shift(packed, mx.array(6, dtype=mx.uint8)), mx.array(0x03, dtype=mx.uint8))
        q = mx.stack([c0, c1, c2, c3], axis=-1).reshape(B, H, S, head_dim)
    else:
        raise ValueError(f"Unsupported bits: {bits}")
    n_groups = head_dim // group_size
    qf = q.astype(mx.float32).reshape(B, H, S, n_groups, group_size)
    sc = scales.astype(mx.float32)[..., None]
    bi = biases.astype(mx.float32)[..., None]
    return (qf * sc + bi).reshape(B, H, S, head_dim)


def polar_encode_mlx(x: mx.array, bits: int = 4, packed_4bit: bool = True) -> tuple[mx.array, mx.array]:
    """Encode `[B, H, S, D]` tensor to `(angles, norms)` via PolarQuant Metal kernel."""
    B, H, S, D = x.shape
    N = B * H * S
    angle_bytes = (D // 2) if packed_4bit else (D - 1)
    kern = _polar_encode_kernel(D, bits, packed_4bit)
    inp = x.astype(mx.float32).reshape(N, D)
    eparams = mx.array([N], dtype=mx.int32)
    tg = min(64, max(1, N))
    grid_x = ((N + tg - 1) // tg) * tg
    angles, norms = kern(
        inputs=[inp, eparams],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(N, angle_bytes), (N,)],
        output_dtypes=[mx.uint8, mx.float32],
    )
    return angles.reshape(B, H, S, angle_bytes), norms.reshape(B, H, S)


@lru_cache(maxsize=32)
def _qjl_proj_matrix(sketch_dim: int, head_dim: int, seed: int) -> mx.array:
    """Deterministic Rademacher {-1, +1} projection matrix `[m, D]` in float32."""
    key = mx.random.key(seed)
    r = mx.random.uniform(shape=(sketch_dim, head_dim), key=key)
    return mx.where(r >= 0.5, mx.array(1.0, dtype=mx.float32), mx.array(-1.0, dtype=mx.float32))


def qjl_encode_mlx(x: mx.array, sketch_dim: int, seed: int = 42) -> tuple[mx.array, mx.array]:
    """Encode `[B, H, S, D]` tensor into 1-bit packed QJL sketches `(sketches_int32, norms_fp32)`."""
    B, H, S, D = x.shape
    proj = _qjl_proj_matrix(sketch_dim, D, seed)
    xf = x.astype(mx.float32)
    norms = mx.sqrt(mx.sum(xf * xf, axis=-1))
    projected = mx.matmul(xf, proj.T)
    bits = (projected >= 0.0).astype(mx.uint32)
    words = sketch_dim // 32
    bit_w = mx.left_shift(mx.ones((1, 1, 1, 1, 32), dtype=mx.uint32), mx.arange(32, dtype=mx.uint32))
    packed_u32 = mx.sum(bits.reshape(B, H, S, words, 32) * bit_w, axis=-1)
    return packed_u32.view(mx.int32), norms


# ─────────────────────────────────────────────────────────────────────────────
# Fused SDPA Dispatchers
# ─────────────────────────────────────────────────────────────────────────────

def _choose_split_k(Hq: int, Sq: int, Skv: int) -> tuple[bool, int, int]:
    """Choose Split-K when decode parallelism is low and KV sequence is long."""
    if Skv <= SPLIT_K_THRESHOLD or (Hq * Sq) >= 256:
        return False, 1, Skv
    chunk_size = SPLIT_K_CHUNK
    num_chunks = (Skv + chunk_size - 1) // chunk_size
    if num_chunks > 64:
        num_chunks = 64
        chunk_size = (Skv + num_chunks - 1) // num_chunks
    return True, num_chunks, chunk_size


def fast_dequant_affine_mlx(
    packed: mx.array,
    scales: mx.array,
    biases: mx.array,
    bits: int,
    group_size: int,
    head_dim: int,
    t_start: int,
    t_len: int,
) -> mx.array:
    """Decode `[B, Hkv, t_start : t_start + t_len]` packed affine K/V to contiguous float16 in 1 Metal launch."""
    if bits == 16:
        return packed[:, :, t_start : t_start + t_len].astype(mx.float16)
    B, Hkv, kv_stride = packed.shape[0], packed.shape[1], packed.shape[2]
    if M.can_use_affine_dequant_fp16(head_dim, bits, group_size):
        b_hkv = B * Hkv
        total_vecs = b_hkv * t_len
        n_tgs = (total_vecs + 3) // 4
        dparams = mx.array([b_hkv, kv_stride, t_start, t_len], dtype=mx.int32)
        kern = _affine_dequant_fp16_kernel(head_dim, bits, group_size)
        (out_f16,) = kern(
            inputs=[packed, scales, biases, dparams],
            grid=(n_tgs * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(B, Hkv, t_len, head_dim)],
            output_dtypes=[mx.float16],
        )
        return out_f16
    sl = slice(t_start, t_start + t_len)
    return dequantize_unpack_affine(
        packed[:, :, sl], scales[:, :, sl], biases[:, :, sl], bits, group_size, head_dim
    ).astype(mx.float16)


def _can_fast_prefill(B: int, Hkv: int, Sq: int, t_len: int, D: int) -> bool:
    return Sq >= PREFILL_MIN_SQ and (2 * B * Hkv * t_len * D * 2) <= PREFILL_DEQUANT_BUDGET_BYTES


def fused_affine_prefill_mlx(
    queries: mx.array,
    k_packed: mx.array,
    k_scales: mx.array,
    k_biases: mx.array,
    v_packed: mx.array,
    v_scales: mx.array,
    v_biases: mx.array,
    *,
    k_bits: int,
    v_bits: int,
    group_size: int,
    scale: float,
    seq_len_kv: int,
    is_causal: bool = True,
    window_size: int = 0,
    sinks: Any = None,
) -> mx.array:
    """Fast prefill fork: 1-launch MSL FP16 dequant (exact held encoding) + hardware-tiled Flash SDPA."""
    B, _Hq, Sq, D = queries.shape
    q_offset = seq_len_kv - Sq
    t_start = max(0, q_offset - window_size + 1) if window_size > 0 else 0
    t_len = seq_len_kv - t_start

    k_f16 = fast_dequant_affine_mlx(k_packed, k_scales, k_biases, k_bits, group_size, D, t_start, t_len)
    v_f16 = fast_dequant_affine_mlx(v_packed, v_scales, v_biases, v_bits, group_size, D, t_start, t_len)
    if queries.dtype != mx.float16:
        k_f16 = k_f16.astype(queries.dtype)
        v_f16 = v_f16.astype(queries.dtype)

    if window_size > 0:
        k_pos = mx.arange(t_start, seq_len_kv)[None, :]
        q_pos = mx.arange(q_offset, seq_len_kv)[:, None]
        keep = (k_pos <= q_pos) if is_causal else mx.ones((Sq, t_len), dtype=mx.bool_)
        keep = keep & (k_pos > (q_pos - window_size))
        return mx.fast.scaled_dot_product_attention(queries, k_f16, v_f16, scale=scale, mask=keep, sinks=sinks)

    mask_arg = "causal" if is_causal else None
    return mx.fast.scaled_dot_product_attention(queries, k_f16, v_f16, scale=scale, mask=mask_arg, sinks=sinks)


def fused_affine_sdpa_v2(
    queries: mx.array,
    k_packed: mx.array,
    k_scales: mx.array,
    k_biases: mx.array,
    v_packed: mx.array,
    v_scales: mx.array,
    v_biases: mx.array,
    *,
    k_bits: int,
    v_bits: int,
    group_size: int,
    scale: float,
    seq_len_kv: int,
    is_causal: bool = True,
    window_size: int = 0,
    sparse_v_thresh: float = 1e-6,
    fast_prefill: bool = True,
) -> mx.array:
    """Multi-simdgroup cooperative zero-spill GQA affine SDPA v2 + 1-launch dequant fast prefill."""
    B, Hq, Sq, D = queries.shape
    Hkv = k_packed.shape[1]
    q_offset = seq_len_kv - Sq
    t_start = max(0, q_offset - window_size + 1) if window_size > 0 else 0
    t_len = seq_len_kv - t_start
    if fast_prefill and _can_fast_prefill(B, Hkv, Sq, t_len, D):
        return fused_affine_prefill_mlx(
            queries, k_packed, k_scales, k_biases, v_packed, v_scales, v_biases,
            k_bits=k_bits, v_bits=v_bits, group_size=group_size, scale=scale,
            seq_len_kv=seq_len_kv, is_causal=is_causal, window_size=window_size,
        )

    if Hkv <= 0 or Hq % Hkv != 0 or not M.can_use_affine_gqa_v2(D, k_bits, v_bits, group_size):
        return fused_affine_sdpa(
            queries, k_packed, k_scales, k_biases, v_packed, v_scales, v_biases,
            k_bits=k_bits, v_bits=v_bits, group_size=group_size, scale=scale,
            seq_len_kv=seq_len_kv, is_causal=is_causal, window_size=window_size,
            sparse_v_thresh=sparse_v_thresh,
        )

    gqa_ratio = Hq // Hkv
    simds, slices, h_per_simd, head_tiles = M.gqa_v2_config(D, gqa_ratio)
    tg_size = simds * M.SIMD_SIZE
    kv_stride = k_packed.shape[2]
    q_f32 = queries.astype(mx.float32)
    fparams = mx.array([float(scale), float(sparse_v_thresh)], dtype=mx.float32)

    use_splitk, num_chunks, chunk_size = M.choose_split_k_v2(
        B, Hkv, head_tiles, Sq, seq_len_kv, simds, slices, window_size=window_size
    )
    if not use_splitk:
        params = mx.array(
            [Hq, Hkv, Sq, seq_len_kv, q_offset, int(is_causal), int(window_size), kv_stride],
            dtype=mx.int32,
        )
        kern = _affine_v2_single_kernel(D, k_bits, v_bits, group_size, simds, slices, h_per_simd)
        (out_f32,) = kern(
            inputs=[q_f32, k_packed, k_scales, k_biases, v_packed, v_scales, v_biases, params, fparams],
            grid=(Hkv * head_tiles * Sq * tg_size, B, 1),
            threadgroup=(tg_size, 1, 1),
            output_shapes=[(B, Hq, Sq, D)],
            output_dtypes=[mx.float32],
        )
        return out_f32.astype(queries.dtype)

    params = mx.array(
        [Hq, Hkv, Sq, seq_len_kv, q_offset, int(is_causal), int(window_size), kv_stride, num_chunks, chunk_size],
        dtype=mx.int32,
    )
    pkern = _affine_v2_partial_kernel(D, k_bits, v_bits, group_size, simds, slices, h_per_simd)
    p_out, p_max, p_sum = pkern(
        inputs=[q_f32, k_packed, k_scales, k_biases, v_packed, v_scales, v_biases, params, fparams],
        grid=(Hkv * head_tiles * Sq * num_chunks * tg_size, B, 1),
        threadgroup=(tg_size, 1, 1),
        output_shapes=[(B, Hq, Sq, num_chunks, D), (B, Hq, Sq, num_chunks), (B, Hq, Sq, num_chunks)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    rparams = mx.array([Hq, Sq, num_chunks], dtype=mx.int32)
    rkern = _splitk_reduce_exp2_kernel(D)
    (out_f32,) = rkern(
        inputs=[p_out, p_max, p_sum, rparams],
        grid=(Hq * Sq * M.SIMD_SIZE, B, 1),
        threadgroup=(M.SIMD_SIZE, 1, 1),
        output_shapes=[(B, Hq, Sq, D)],
        output_dtypes=[mx.float32],
    )
    return out_f32.astype(queries.dtype)


def _parse_causal_window(mask: Any, Sq: int, Skv: int, window_size: int | None) -> tuple[int, int]:
    is_causal = 1 if (mask == "causal" or (mask is None and Sq > 1) or window_size) else (0 if mask is None and Sq == 1 else 1)
    if mask is None and Sq == 1:
        is_causal = 1 if window_size else 0
    return is_causal, int(window_size or 0)


def fused_affine_sdpa(
    queries: mx.array,
    k_packed: mx.array,
    k_scales: mx.array,
    k_biases: mx.array,
    v_packed: mx.array,
    v_scales: mx.array,
    v_biases: mx.array,
    *,
    k_bits: int,
    v_bits: int,
    group_size: int,
    scale: float,
    seq_len_kv: int,
    is_causal: bool = True,
    window_size: int = 0,
    sparse_v_thresh: float = 1e-6,
) -> mx.array:
    """Run fused affine compressed-KV SDPA (single-pass or chained Split-K)."""
    B, Hq, Sq, D = queries.shape
    Hkv = k_packed.shape[1]
    kv_stride = k_packed.shape[2]
    q_offset = seq_len_kv - Sq
    q_f32 = queries.astype(mx.float32)
    fparams = mx.array([float(scale), float(sparse_v_thresh)], dtype=mx.float32)

    use_splitk, num_chunks, chunk_size = _choose_split_k(Hq, Sq, seq_len_kv)
    if not use_splitk:
        params = mx.array(
            [Hq, Hkv, Sq, seq_len_kv, q_offset, int(is_causal), int(window_size), kv_stride],
            dtype=mx.int32,
        )
        kern = _affine_single_kernel(D, k_bits, v_bits, group_size)
        (out_f32,) = kern(
            inputs=[q_f32, k_packed, k_scales, k_biases, v_packed, v_scales, v_biases, params, fparams],
            grid=(Hq * Sq * M.SIMD_SIZE, B, 1),
            threadgroup=(M.SIMD_SIZE, 1, 1),
            output_shapes=[(B, Hq, Sq, D)],
            output_dtypes=[mx.float32],
        )
        return out_f32.astype(queries.dtype)

    params = mx.array(
        [Hq, Hkv, Sq, seq_len_kv, q_offset, int(is_causal), int(window_size), kv_stride, num_chunks, chunk_size],
        dtype=mx.int32,
    )
    pkern = _affine_partial_kernel(D, k_bits, v_bits, group_size)
    p_out, p_max, p_sum = pkern(
        inputs=[q_f32, k_packed, k_scales, k_biases, v_packed, v_scales, v_biases, params, fparams],
        grid=(Hq * Sq * num_chunks * M.SIMD_SIZE, B, 1),
        threadgroup=(M.SIMD_SIZE, 1, 1),
        output_shapes=[(B, Hq, Sq, num_chunks, D), (B, Hq, Sq, num_chunks), (B, Hq, Sq, num_chunks)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    rparams = mx.array([Hq, Sq, num_chunks], dtype=mx.int32)
    rkern = _splitk_reduce_kernel(D)
    (out_f32,) = rkern(
        inputs=[p_out, p_max, p_sum, rparams],
        grid=(Hq * Sq * M.SIMD_SIZE, B, 1),
        threadgroup=(M.SIMD_SIZE, 1, 1),
        output_shapes=[(B, Hq, Sq, D)],
        output_dtypes=[mx.float32],
    )
    return out_f32.astype(queries.dtype)


def fused_polar_sdpa(
    queries: mx.array,
    k_q: mx.array,
    k_aux: mx.array,
    k_bias: mx.array,
    v_angles: mx.array,
    v_norms: mx.array,
    *,
    bits: int,
    packed_4bit: bool,
    k_mode: str,
    k_group: int,
    scale: float,
    seq_len_kv: int,
    is_causal: bool = True,
    window_size: int = 0,
    sparse_v_thresh: float = 1e-6,
) -> mx.array:
    """Run fused PolarQuant SDPA (single-pass or chained Split-K)."""
    B, Hq, Sq, D = queries.shape
    Hkv = v_angles.shape[1]
    kv_stride = v_angles.shape[2]
    q_offset = seq_len_kv - Sq
    q_f32 = queries.astype(mx.float32)
    fparams = mx.array([float(scale), float(sparse_v_thresh)], dtype=mx.float32)

    use_splitk, num_chunks, chunk_size = _choose_split_k(Hq, Sq, seq_len_kv)
    if not use_splitk:
        params = mx.array(
            [Hq, Hkv, Sq, seq_len_kv, q_offset, int(is_causal), int(window_size), kv_stride],
            dtype=mx.int32,
        )
        kern = _polar_single_kernel(D, bits, packed_4bit, k_mode, k_group)
        (out_f32,) = kern(
            inputs=[q_f32, k_q, k_aux, k_bias, v_angles, v_norms, params, fparams],
            grid=(Hq * Sq * M.SIMD_SIZE, B, 1),
            threadgroup=(M.SIMD_SIZE, 1, 1),
            output_shapes=[(B, Hq, Sq, D)],
            output_dtypes=[mx.float32],
        )
        return out_f32.astype(queries.dtype)

    params = mx.array(
        [Hq, Hkv, Sq, seq_len_kv, q_offset, int(is_causal), int(window_size), kv_stride, num_chunks, chunk_size],
        dtype=mx.int32,
    )
    pkern = _polar_partial_kernel(D, bits, packed_4bit, k_mode, k_group)
    p_out, p_max, p_sum = pkern(
        inputs=[q_f32, k_q, k_aux, k_bias, v_angles, v_norms, params, fparams],
        grid=(Hq * Sq * num_chunks * M.SIMD_SIZE, B, 1),
        threadgroup=(M.SIMD_SIZE, 1, 1),
        output_shapes=[(B, Hq, Sq, num_chunks, D), (B, Hq, Sq, num_chunks), (B, Hq, Sq, num_chunks)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    rparams = mx.array([Hq, Sq, num_chunks], dtype=mx.int32)
    rkern = _splitk_reduce_kernel(D)
    (out_f32,) = rkern(
        inputs=[p_out, p_max, p_sum, rparams],
        grid=(Hq * Sq * M.SIMD_SIZE, B, 1),
        threadgroup=(M.SIMD_SIZE, 1, 1),
        output_shapes=[(B, Hq, Sq, D)],
        output_dtypes=[mx.float32],
    )
    return out_f32.astype(queries.dtype)


def fused_qjl_sdpa(
    queries: mx.array,
    k_sketches: mx.array,
    k_norms: mx.array,
    v_packed: mx.array,
    v_scales: mx.array,
    v_biases: mx.array,
    *,
    sketch_dim: int,
    seed: int,
    v_group: int,
    scale: float,
    seq_len_kv: int,
    is_causal: bool = True,
    window_size: int = 0,
    sparse_v_thresh: float = 1e-6,
) -> mx.array:
    """Run fused QJL 1-bit K sketch + int4 V SDPA (single-pass or chained Split-K)."""
    B, Hq, Sq, D = queries.shape
    Hkv = k_sketches.shape[1]
    kv_stride = k_sketches.shape[2]
    sw = sketch_dim // 32
    q_offset = seq_len_kv - Sq
    q_sk, q_norms = qjl_encode_mlx(queries, sketch_dim, seed)
    fparams = mx.array([float(scale), float(sparse_v_thresh)], dtype=mx.float32)

    use_splitk, num_chunks, chunk_size = _choose_split_k(Hq, Sq, seq_len_kv)
    if not use_splitk:
        params = mx.array(
            [Hq, Hkv, Sq, seq_len_kv, q_offset, int(is_causal), int(window_size), kv_stride, sketch_dim, sw],
            dtype=mx.int32,
        )
        kern = _qjl_single_kernel(D, v_group)
        (out_f32,) = kern(
            inputs=[q_sk, q_norms, k_sketches, k_norms, v_packed, v_scales, v_biases, params, fparams],
            grid=(Hq * Sq * M.SIMD_SIZE, B, 1),
            threadgroup=(M.SIMD_SIZE, 1, 1),
            output_shapes=[(B, Hq, Sq, D)],
            output_dtypes=[mx.float32],
        )
        return out_f32.astype(queries.dtype)

    params = mx.array(
        [Hq, Hkv, Sq, seq_len_kv, q_offset, int(is_causal), int(window_size), kv_stride, sketch_dim, sw, num_chunks, chunk_size],
        dtype=mx.int32,
    )
    pkern = _qjl_partial_kernel(D, v_group)
    p_out, p_max, p_sum = pkern(
        inputs=[q_sk, q_norms, k_sketches, k_norms, v_packed, v_scales, v_biases, params, fparams],
        grid=(Hq * Sq * num_chunks * M.SIMD_SIZE, B, 1),
        threadgroup=(M.SIMD_SIZE, 1, 1),
        output_shapes=[(B, Hq, Sq, num_chunks, D), (B, Hq, Sq, num_chunks), (B, Hq, Sq, num_chunks)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    rparams = mx.array([Hq, Sq, num_chunks], dtype=mx.int32)
    rkern = _splitk_reduce_kernel(D)
    (out_f32,) = rkern(
        inputs=[p_out, p_max, p_sum, rparams],
        grid=(Hq * Sq * M.SIMD_SIZE, B, 1),
        threadgroup=(M.SIMD_SIZE, 1, 1),
        output_shapes=[(B, Hq, Sq, D)],
        output_dtypes=[mx.float32],
    )
    return out_f32.astype(queries.dtype)


# ─────────────────────────────────────────────────────────────────────────────
# MLX-LM Protocol Cache Classes
# ─────────────────────────────────────────────────────────────────────────────

def _grow_buf(buf: mx.array | None, new_part: mx.array, prev: int, step: int = CACHE_STEP) -> mx.array:
    """Pre-allocated growth along axis 2 (`seq` axis) with in-place slice write."""
    num_steps = new_part.shape[2]
    needed = prev + num_steps
    if buf is None or needed > buf.shape[2]:
        alloc = ((needed + step - 1) // step) * step
        if buf is None:
            buf = mx.zeros((*new_part.shape[:2], alloc, *new_part.shape[3:]), dtype=new_part.dtype)
        else:
            extra = alloc - prev
            tail = mx.zeros((*new_part.shape[:2], extra, *new_part.shape[3:]), dtype=buf.dtype)
            buf = mx.concatenate([buf[:, :, :prev], tail], axis=2)
    buf[:, :, prev : prev + num_steps] = new_part
    return buf


def _exp2(x: mx.array) -> mx.array:
    """2**x without a dedicated primitive in this MLX build."""
    return mx.exp(x * LN2)


class _FusedCacheBase:
    """Shared mlx-lm cache protocol (`state`, `meta_state`, `trim`, `is_trimmable`, `make_mask`)."""

    step = CACHE_STEP

    def __init__(self, window_size: int = 0, sparse_v_thresh: float = 1e-6):
        self.offset = 0
        self.window_size = int(window_size or 0)
        self.sparse_v_thresh = float(sparse_v_thresh)

    def size(self) -> int:
        return self.offset

    def empty(self) -> bool:
        return self.offset == 0

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        n = min(self.offset, max(0, int(n)))
        self.offset -= n
        return n

    def make_mask(self, N: int, return_array: bool = False, window_size: int | None = None):
        from mlx_lm.models.cache import create_attention_mask
        w = window_size if window_size is not None else (self.window_size or None)
        return create_attention_mask(N, offset=self.offset, return_array=return_array, window_size=w)

    @classmethod
    def from_state(cls, state, meta_state=None):
        obj = cls.__new__(cls)
        if meta_state is not None:
            obj.meta_state = meta_state
        obj.state = state
        return obj


class FusedAffineKVCache(_FusedCacheBase):
    """Pre-allocated packed affine K/V cache with fused Metal SDPA.

    Supports symmetric (`k4v4`), asymmetric (`k8v4`, `k16v4`, `k8v2`), and exact
    16-bit (`k16v16`, used on protected boundary layers via `mx.fast.scaled_dot_product_attention`).
    """

    def __init__(
        self,
        k_bits: int = 8,
        v_bits: int = 4,
        group_size: int = 32,
        window_size: int = 0,
        sparse_v_thresh: float = 1e-6,
        kernel_version: str = "v1",
        fast_prefill: bool | None = None,
        start: int = 0,
    ):
        super().__init__(window_size=window_size, sparse_v_thresh=sparse_v_thresh)
        self.k_bits = M._validate_affine_bits(k_bits)
        self.v_bits = M._validate_affine_bits(v_bits)
        self.group_size = int(group_size)
        self.kernel_version = str(kernel_version or "v1")
        if fast_prefill is None:
            self.fast_prefill = (self.kernel_version == "v2") or (os.environ.get("BISTRO_FUSED_FAST_PREFILL", "") == "1")
        else:
            self.fast_prefill = bool(fast_prefill)
        self.k_q: mx.array | None = None
        self.k_scales: mx.array | None = None
        self.k_biases: mx.array | None = None
        self.v_q: mx.array | None = None
        self.v_scales: mx.array | None = None
        self.v_biases: mx.array | None = None
        self._head_dim: int = 0
        # A deferred start keeps the prefix exact and packs it in one conversion at `start`; 0 packs from the
        # first token. The measured automatic default uses the point where the fused kernel stops losing.
        self.start = max(0, int(start))
        self.converted = self.start <= 0
        self.k_exact: mx.array | None = None
        self.v_exact: mx.array | None = None
        # MLX arrays are immutable, so writing into the packed buffer copies it. Decoded tokens wait in a small
        # exact tail and join the packed buffer once per TAIL_TOKENS steps; attention merges the two parts.
        self.packed = 0
        self.pending = 0
        self.k_tail: mx.array | None = None
        self.v_tail: mx.array | None = None

    def _set_group(self):
        gs = min(self.group_size, self._head_dim)
        while self._head_dim % gs != 0 and gs > 8:
            gs //= 2
        self.group_size = gs

    def _pack_append(self, keys: mx.array, values: mx.array):
        """Quantize a block and append it to the packed buffers (one whole-buffer copy per block)."""
        prev = self.packed
        kq, ks, kb = quantize_pack_affine(keys, self.k_bits, self.group_size)
        vq, vs, vb = quantize_pack_affine(values, self.v_bits, self.group_size)
        self.k_q = _grow_buf(self.k_q, kq, prev, self.step)
        if self.k_bits < 16:
            self.k_scales = _grow_buf(self.k_scales, ks, prev, self.step)
            self.k_biases = _grow_buf(self.k_biases, kb, prev, self.step)
        else:
            self.k_scales, self.k_biases = ks, kb
        self.v_q = _grow_buf(self.v_q, vq, prev, self.step)
        if self.v_bits < 16:
            self.v_scales = _grow_buf(self.v_scales, vs, prev, self.step)
            self.v_biases = _grow_buf(self.v_biases, vb, prev, self.step)
        else:
            self.v_scales, self.v_biases = vs, vb
        self.packed = prev + keys.shape[2]

    def _pack_oldest(self, n: int):
        """Move the oldest `n` tail tokens into the packed main and shift the tail left."""
        if n <= 0:
            return
        self._pack_append(self.k_tail[:, :, :n], self.v_tail[:, :, :n])
        rest = self.pending - n
        if rest:
            capacity = max(rest, TAIL_TOKENS + TAIL_BLOCK)
            kt = mx.zeros((*self.k_tail.shape[:2], capacity, self.k_tail.shape[3]), dtype=self.k_tail.dtype)
            vt = mx.zeros((*self.v_tail.shape[:2], capacity, self.v_tail.shape[3]), dtype=self.v_tail.dtype)
            kt[:, :, :rest] = self.k_tail[:, :, n:n + rest]
            vt[:, :, :rest] = self.v_tail[:, :, n:n + rest]
            self.k_tail, self.v_tail = kt, vt
        else:
            self.k_tail = self.v_tail = None
        self.pending = rest

    def _evict(self):
        """Keep the newest TAIL_TOKENS exact, packing older ones in TAIL_BLOCK chunks."""
        over = self.pending - TAIL_TOKENS
        if over < TAIL_BLOCK:
            return
        self._pack_oldest((over // TAIL_BLOCK) * TAIL_BLOCK)

    def _tail_append(self, keys: mx.array, values: mx.array):
        need = self.pending + keys.shape[2]
        if self.k_tail is None or need > self.k_tail.shape[2]:
            capacity = max(need, TAIL_TOKENS + TAIL_BLOCK,
                           self.k_tail.shape[2] * 2 if self.k_tail is not None else 0)
            kt = mx.zeros((*keys.shape[:2], capacity, keys.shape[3]), dtype=keys.dtype)
            vt = mx.zeros((*values.shape[:2], capacity, values.shape[3]), dtype=values.dtype)
            if self.pending:
                kt[:, :, : self.pending] = self.k_tail[:, :, : self.pending]
                vt[:, :, : self.pending] = self.v_tail[:, :, : self.pending]
            self.k_tail, self.v_tail = kt, vt
        self.k_tail[:, :, self.pending:need] = keys
        self.v_tail[:, :, self.pending:need] = values
        self.pending = need

    def _convert(self):
        """Keep the exact prefix as the tail and pack it down to the newest TAIL_TOKENS."""
        if self.converted:
            return
        self.converted = True
        if self.k_exact is None or not self.offset:
            self.packed = self.pending = 0
            return
        self.k_tail = mx.contiguous(self.k_exact[:, :, : self.offset])
        self.v_tail = mx.contiguous(self.v_exact[:, :, : self.offset])
        self.pending, self.packed = self.offset, 0
        self._evict()
        self.k_exact = self.v_exact = None

    def update_and_fetch(self, keys: mx.array, values: mx.array):
        num_steps = keys.shape[2]
        self._head_dim = keys.shape[-1]
        self._set_group()
        if not self.converted:
            self.k_exact = _grow_buf(self.k_exact, keys, self.offset, self.step)
            self.v_exact = _grow_buf(self.v_exact, values, self.offset, self.step)
            self.offset += num_steps
            if self.offset >= self.start:
                self._convert()
                return self.keys_and_values()
            return self.k_exact[:, :, : self.offset], self.v_exact[:, :, : self.offset]
        if self.k_bits == 16 and self.v_bits == 16:
            self._pack_append(keys, values)
            self.offset += num_steps
            return self.keys_and_values()
        if num_steps > 1:
            # A prompt chunk: pack it whole; the exact tail is for decoded tokens and would only add a
            # chunk-by-tail merge to prefill.
            if self.pending:
                self._pack_oldest(self.pending)
            self._pack_append(keys, values)
            self.offset += num_steps
            return self.keys_and_values()
        self._tail_append(keys, values)
        self.offset += num_steps
        self._evict()
        return self.keys_and_values()

    def keys_and_values(self):
        if not self.converted:
            return self.k_exact[:, :, : self.offset], self.v_exact[:, :, : self.offset]
        if self.k_bits == 16 and self.v_bits == 16:
            return self.k_q[:, :, : self.offset], self.v_q[:, :, : self.offset]
        return (self.k_q, self.k_scales, self.k_biases), (self.v_q, self.v_scales, self.v_biases)

    def _assembled(self):
        """Decode the packed main and join the exact tail; the reference path for unusual masks or geometry."""
        parts = []
        if self.packed:
            k = dequantize_unpack_affine(
                self.k_q[:, :, : self.packed],
                self.k_scales[:, :, : self.packed] if self.k_bits < 16 else self.k_scales,
                self.k_biases[:, :, : self.packed] if self.k_bits < 16 else self.k_biases,
                self.k_bits, self.group_size, self._head_dim)
            v = dequantize_unpack_affine(
                self.v_q[:, :, : self.packed],
                self.v_scales[:, :, : self.packed] if self.v_bits < 16 else self.v_scales,
                self.v_biases[:, :, : self.packed] if self.v_bits < 16 else self.v_biases,
                self.v_bits, self.group_size, self._head_dim)
            parts.append((k, v))
        if self.pending:
            parts.append((self.k_tail[:, :, : self.pending].astype(mx.float32),
                          self.v_tail[:, :, : self.pending].astype(mx.float32)))
        k = mx.concatenate([p[0] for p in parts], axis=2) if len(parts) > 1 else parts[0][0]
        v = mx.concatenate([p[1] for p in parts], axis=2) if len(parts) > 1 else parts[0][1]
        return k, v

    def _attend_tail(self, queries: mx.array, *, scale: float, mask: Any = None, sinks: Any = None) -> mx.array:
        """Decode attention over the packed main plus the exact tail, merged in the log2 softmax domain."""
        B, Hq, Sq, D = queries.shape
        is_causal, win = _parse_causal_window(mask, Sq, self.offset, self.window_size)
        if isinstance(mask, mx.array) or self.packed == 0 or self.k_q is None or not M.can_use_affine_gqa_v2(
                D, self.k_bits, self.v_bits, self.group_size):
            k, v = self._assembled()
            return mx.fast.scaled_dot_product_attention(queries, k.astype(queries.dtype), v.astype(queries.dtype),
                                                        scale=scale, mask=mask, sinks=sinks)
        if Sq == 1 and not win and sinks is None:
            return self._fused_exact_tail(queries, scale)
        Hkv = self.k_q.shape[1]
        gqa = Hq // Hkv
        simds, slices, h_per_simd, head_tiles = M.gqa_v2_config(D, gqa)
        use_split, parts, chunk = M.choose_split_k_v2(B, Hkv, head_tiles, Sq, self.packed, simds, slices,
                                                      window_size=win)
        parts = min(63, max(1, parts))
        chunk = chunk if use_split else self.packed
        params = mx.array([Hq, Hkv, Sq, self.packed, self.offset - Sq, int(is_causal), int(win),
                           self.k_q.shape[2], parts, chunk], dtype=mx.int32)
        fparams = mx.array([float(scale), float(self.sparse_v_thresh)], dtype=mx.float32)
        kern = _affine_v2_partial_kernel(D, self.k_bits, self.v_bits, self.group_size, simds, slices, h_per_simd)
        p_out, p_max, p_sum = kern(
            inputs=[queries.astype(mx.float32), self.k_q, self.k_scales, self.k_biases,
                    self.v_q, self.v_scales, self.v_biases, params, fparams],
            grid=(Hkv * head_tiles * Sq * parts * simds * M.SIMD_SIZE, B, 1),
            threadgroup=(simds * M.SIMD_SIZE, 1, 1),
            output_shapes=[(B, Hq, Sq, parts, D), (B, Hq, Sq, parts), (B, Hq, Sq, parts)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
        k_t = self.k_tail[:, :, : self.pending].astype(mx.float32)
        v_t = self.v_tail[:, :, : self.pending].astype(mx.float32)
        q = queries.astype(mx.float32).reshape(B, Hkv, gqa * Sq, D)
        scores = mx.matmul(q, k_t.swapaxes(-1, -2)) * (scale * LOG2E)
        scores = scores.reshape(B, Hq, Sq, self.pending)
        if Sq > 1 or win:
            qpos = mx.arange(self.offset - Sq, self.offset)[:, None]
            kpos = mx.arange(self.packed, self.offset)[None, :]
            keep = (kpos <= qpos) if is_causal else mx.ones((Sq, self.pending), dtype=mx.bool_)
            if win:
                keep = keep & (kpos > qpos - win)
            scores = mx.where(keep[None, None], scores, -float("inf"))
        t_max = scores.max(axis=-1, keepdims=True)
        weights = _exp2(scores - t_max)
        t_sum = weights.sum(axis=-1, keepdims=True)
        weighted = mx.matmul(weights.reshape(B, Hkv, gqa * Sq, self.pending), v_t).reshape(B, Hq, Sq, D)
        m = mx.maximum(p_max.max(axis=-1, keepdims=True), t_max)
        p_w = _exp2(p_max - m)
        t_w = _exp2(t_max - m)
        out = (p_out * p_w[..., None]).sum(axis=-2) + weighted * t_w
        total = (p_sum * p_w).sum(axis=-1, keepdims=True) + t_sum * t_w
        if sinks is not None:
            total = total + _exp2(sinks.astype(mx.float32).reshape(1, -1, 1, 1) * LOG2E - m)
        return (out / mx.maximum(total, 1e-30)).astype(queries.dtype)

    def _fused_exact_tail(self, queries, scale):
        """Dispatch packed and exact partitions together, then normalize once."""
        batch, heads, _, dim = queries.shape
        kv_heads = self.k_q.shape[1]
        simds, slices, per_simd, tiles = M.gqa_v2_config(dim, heads // kv_heads)
        _, prefix_parts, _ = M.choose_split_k_v2(batch, kv_heads, tiles, 1, self.packed, simds, slices)
        tail_parts = math.ceil(self.pending / 256)
        prefix_parts = min(64 - tail_parts, max(1, prefix_parts))
        parts = prefix_parts + tail_parts
        params = mx.array([heads, kv_heads, 1, self.packed, self.offset - 1, 0, 0,
                           self.k_q.shape[2], parts, prefix_parts, self.pending, self.k_tail.shape[2]], mx.int32)
        fparams = mx.array([scale, self.sparse_v_thresh], mx.float32)
        kernel = _affine_v2_partial_kernel(dim, self.k_bits, self.v_bits, self.group_size,
                                           simds, slices, per_simd, exact_tail=True)
        tg = simds * M.SIMD_SIZE
        shape = (batch, heads, 1, parts)
        partials = kernel(
            inputs=[queries, self.k_q, self.k_scales, self.k_biases, self.v_q, self.v_scales, self.v_biases,
                    params, fparams, self.k_tail, self.v_tail],
            grid=(kv_heads * tiles * parts * tg, batch, 1), threadgroup=(tg, 1, 1),
            output_shapes=[(*shape, dim), shape, shape], output_dtypes=[mx.float32] * 3,
        )
        (out,) = _splitk_reduce_exp2_kernel(dim)(
            inputs=[*partials, mx.array([heads, 1, parts], mx.int32)],
            grid=(heads * M.SIMD_SIZE, batch, 1), threadgroup=(M.SIMD_SIZE, 1, 1),
            output_shapes=[queries.shape], output_dtypes=[mx.float32],
        )
        return out.astype(queries.dtype)

    def attend(self, queries: mx.array, keys, values, *, scale: float, mask: Any = None, sinks: Any = None) -> mx.array:
        if not self.converted:
            k = self.k_exact[:, :, : self.offset]
            v = self.v_exact[:, :, : self.offset]
            if k.dtype != queries.dtype:
                k, v = k.astype(queries.dtype), v.astype(queries.dtype)
            return mx.fast.scaled_dot_product_attention(queries, k, v, scale=scale, mask=mask, sinks=sinks)
        if self.k_bits == 16 and self.v_bits == 16:
            k_full = self.k_q[:, :, : self.offset].astype(queries.dtype)
            v_full = self.v_q[:, :, : self.offset].astype(queries.dtype)
            return mx.fast.scaled_dot_product_attention(queries, k_full, v_full, scale=scale, mask=mask, sinks=sinks)
        if self.pending:
            return self._attend_tail(queries, scale=scale, mask=mask, sinks=sinks)
        if sinks is not None or (mask is not None and not isinstance(mask, str)):
            # Non-standard array masks (e.g. arbitrary padding or sinks): dequantize to exact reference
            k_full = dequantize_unpack_affine(
                self.k_q[:, :, : self.offset],
                self.k_scales[:, :, : self.offset] if self.k_bits < 16 else self.k_scales,
                self.k_biases[:, :, : self.offset] if self.k_bits < 16 else self.k_biases,
                self.k_bits, self.group_size, self._head_dim,
            ).astype(queries.dtype)
            v_full = dequantize_unpack_affine(
                self.v_q[:, :, : self.offset],
                self.v_scales[:, :, : self.offset] if self.v_bits < 16 else self.v_scales,
                self.v_biases[:, :, : self.offset] if self.v_bits < 16 else self.v_biases,
                self.v_bits, self.group_size, self._head_dim,
            ).astype(queries.dtype)
            return mx.fast.scaled_dot_product_attention(queries, k_full, v_full, scale=scale, mask=mask, sinks=sinks)

        is_causal, win = _parse_causal_window(mask, queries.shape[2], self.offset, self.window_size)
        B, _Hq, Sq, D = queries.shape
        Hkv = self.k_q.shape[1]
        q_offset = self.offset - Sq
        t_start = max(0, q_offset - win + 1) if win > 0 else 0
        t_len = self.offset - t_start
        use_fp = bool(getattr(self, "fast_prefill", False))
        if use_fp and _can_fast_prefill(B, Hkv, Sq, t_len, D):
            return fused_affine_prefill_mlx(
                queries,
                self.k_q, self.k_scales, self.k_biases,
                self.v_q, self.v_scales, self.v_biases,
                k_bits=self.k_bits,
                v_bits=self.v_bits,
                group_size=self.group_size,
                scale=scale,
                seq_len_kv=self.offset,
                is_causal=bool(is_causal),
                window_size=win,
            )
        if getattr(self, "kernel_version", "v1") == "v2":
            return fused_affine_sdpa_v2(
                queries,
                self.k_q, self.k_scales, self.k_biases,
                self.v_q, self.v_scales, self.v_biases,
                k_bits=self.k_bits,
                v_bits=self.v_bits,
                group_size=self.group_size,
                scale=scale,
                seq_len_kv=self.offset,
                is_causal=bool(is_causal),
                window_size=win,
                sparse_v_thresh=self.sparse_v_thresh,
                fast_prefill=use_fp,
            )
        return fused_affine_sdpa(
            queries,
            self.k_q, self.k_scales, self.k_biases,
            self.v_q, self.v_scales, self.v_biases,
            k_bits=self.k_bits,
            v_bits=self.v_bits,
            group_size=self.group_size,
            scale=scale,
            seq_len_kv=self.offset,
            is_causal=bool(is_causal),
            window_size=win,
            sparse_v_thresh=self.sparse_v_thresh,
        )

    @property
    def nbytes(self) -> int:
        if not self.converted:
            return sum(a.nbytes for a in (self.k_exact, self.v_exact) if a is not None)
        arrs = [a for a in (self.k_q, self.v_q, self.k_scales, self.k_biases,
                            self.v_scales, self.v_biases, self.k_tail, self.v_tail) if a is not None]
        return sum(a.nbytes for a in arrs)

    def trim(self, n: int) -> int:
        total = min(self.offset, max(0, int(n)))
        if total == 0:
            return 0
        self.offset -= total
        drop = total
        if self.pending:
            take = min(drop, self.pending)
            self.pending -= take
            drop -= take
        if drop:
            self.packed = max(0, self.packed - drop)
        return total

    @property
    def meta_state(self):
        return (
            self.offset, self.k_bits, self.v_bits, self.group_size,
            self.window_size, self._head_dim, self.sparse_v_thresh,
            getattr(self, "kernel_version", "v1"),
            int(bool(getattr(self, "fast_prefill", False))),
            self.start, int(self.converted), self.packed, self.pending,
        )

    @meta_state.setter
    def meta_state(self, v):
        if len(v) >= 13:
            (self.offset, self.k_bits, self.v_bits, self.group_size, self.window_size, self._head_dim,
             self.sparse_v_thresh, kv_ver, fp, start, converted, packed, pending) = v[:13]
            self.start, self.converted = int(start), bool(converted)
            self.packed, self.pending = int(packed), int(pending)
        elif len(v) >= 11:
            (self.offset, self.k_bits, self.v_bits, self.group_size, self.window_size, self._head_dim,
             self.sparse_v_thresh, kv_ver, fp, start, converted) = v[:11]
            self.start, self.converted = int(start), bool(converted)
            self.packed, self.pending = self.offset, 0
        elif len(v) >= 9:
            self.offset, self.k_bits, self.v_bits, self.group_size, self.window_size, self._head_dim, self.sparse_v_thresh, kv_ver, fp = v[:9]
            self.start, self.converted, self.packed, self.pending = 0, True, self.offset, 0
        elif len(v) >= 8:
            self.offset, self.k_bits, self.v_bits, self.group_size, self.window_size, self._head_dim, self.sparse_v_thresh, kv_ver = v[:8]
            self.start, self.converted, self.packed, self.pending = 0, True, self.offset, 0
        else:
            self.offset, self.k_bits, self.v_bits, self.group_size, self.window_size, self._head_dim, self.sparse_v_thresh = v[:7]
            self.start, self.converted, self.packed, self.pending = 0, True, self.offset, 0
        if len(v) >= 9:
            self.kernel_version = str(kv_ver or "v1")
            self.fast_prefill = bool(fp)
        elif len(v) >= 8:
            self.kernel_version = str(kv_ver or "v1")
            self.fast_prefill = (self.kernel_version == "v2")
        else:
            self.kernel_version = "v1"
            self.fast_prefill = False

    @property
    def state(self):
        if not self.converted:
            sl = slice(0, self.offset)
            return (self.k_exact[:, :, sl], None, None, self.v_exact[:, :, sl], None, None, *self.meta_state)
        if self.k_q is None:
            kt = self.k_tail[:, :, : self.pending] if self.pending else None
            vt = self.v_tail[:, :, : self.pending] if self.pending else None
            return (None, None, None, None, None, None, kt, vt, *self.meta_state)
        sl = slice(0, self.packed)
        ks = self.k_scales[:, :, sl] if self.k_bits < 16 else self.k_scales
        kb = self.k_biases[:, :, sl] if self.k_bits < 16 else self.k_biases
        vs = self.v_scales[:, :, sl] if self.v_bits < 16 else self.v_scales
        vb = self.v_biases[:, :, sl] if self.v_bits < 16 else self.v_biases
        kt = self.k_tail[:, :, : self.pending] if self.pending else None
        vt = self.v_tail[:, :, : self.pending] if self.pending else None
        return (self.k_q[:, :, sl], ks, kb, self.v_q[:, :, sl], vs, vb, kt, vt, *self.meta_state)

    @state.setter
    def state(self, v):
        wide = len(v) >= 21          # 8 arrays + 13 meta fields
        meta = v[8:] if wide else v[6:]
        converted = bool(meta[10]) if len(meta) >= 11 else True
        if not converted:
            self.k_exact, self.v_exact = v[0], v[3]
            self.k_q = self.k_scales = self.k_biases = None
            self.v_q = self.v_scales = self.v_biases = None
            self.k_tail = self.v_tail = None
        elif wide:
            (self.k_q, self.k_scales, self.k_biases, self.v_q, self.v_scales, self.v_biases,
             self.k_tail, self.v_tail) = v[:8]
            self.k_exact = self.v_exact = None
        else:
            self.k_q, self.k_scales, self.k_biases, self.v_q, self.v_scales, self.v_biases = v[:6]
            self.k_exact = self.v_exact = self.k_tail = self.v_tail = None
        self.meta_state = meta


class FusedPolarKVCache(_FusedCacheBase):
    """Fused PolarQuant KV cache (4-bit nibble-packed or 5-bit; symmetric or asym K8/FP16 + Polar V)."""

    def __init__(
        self,
        bits: int = 4,
        k_mode: str = "polar",
        k_group: int = 32,
        window_size: int = 0,
        sparse_v_thresh: float = 1e-6,
    ):
        super().__init__(window_size=window_size, sparse_v_thresh=sparse_v_thresh)
        self.bits = int(bits)
        self.packed_4bit = (self.bits == 4)
        self.k_mode = str(k_mode)
        self.k_group = int(k_group)
        self.k_q: mx.array | None = None
        self.k_aux: mx.array | None = None
        self.k_bias: mx.array | None = None
        self.v_angles: mx.array | None = None
        self.v_norms: mx.array | None = None
        self._head_dim: int = 0

    def update_and_fetch(self, keys: mx.array, values: mx.array):
        prev = self.offset
        num_steps = keys.shape[2]
        self._head_dim = keys.shape[-1]

        if self.k_mode == "polar":
            kq, kn = polar_encode_mlx(keys, bits=self.bits, packed_4bit=self.packed_4bit)
            self.k_q = _grow_buf(self.k_q, kq, prev, self.step)
            self.k_aux = _grow_buf(self.k_aux, kn, prev, self.step)
            self.k_bias = mx.zeros((1,), dtype=mx.float16)
        elif self.k_mode == "int8":
            gs = min(self.k_group, self._head_dim)
            while self._head_dim % gs != 0 and gs > 8:
                gs //= 2
            self.k_group = gs
            kq, ks, kb = quantize_pack_affine(keys, 8, gs)
            self.k_q = _grow_buf(self.k_q, kq, prev, self.step)
            self.k_aux = _grow_buf(self.k_aux, ks, prev, self.step)
            self.k_bias = _grow_buf(self.k_bias, kb, prev, self.step)
        else:  # fp16
            self.k_q = _grow_buf(self.k_q, keys.astype(mx.float16), prev, self.step)
            self.k_aux = mx.zeros((1,), dtype=mx.float16)
            self.k_bias = mx.zeros((1,), dtype=mx.float16)

        va, vn = polar_encode_mlx(values, bits=self.bits, packed_4bit=self.packed_4bit)
        self.v_angles = _grow_buf(self.v_angles, va, prev, self.step)
        self.v_norms = _grow_buf(self.v_norms, vn, prev, self.step)

        self.offset = prev + num_steps
        return (self.k_q, self.k_aux, self.k_bias), (self.v_angles, self.v_norms)

    def attend(self, queries: mx.array, keys, values, *, scale: float, mask: Any = None, sinks: Any = None) -> mx.array:
        is_causal, win = _parse_causal_window(mask, queries.shape[2], self.offset, self.window_size)
        return fused_polar_sdpa(
            queries,
            self.k_q, self.k_aux, self.k_bias,
            self.v_angles, self.v_norms,
            bits=self.bits,
            packed_4bit=self.packed_4bit,
            k_mode=self.k_mode,
            k_group=self.k_group,
            scale=scale,
            seq_len_kv=self.offset,
            is_causal=bool(is_causal),
            window_size=win,
            sparse_v_thresh=self.sparse_v_thresh,
        )

    @property
    def nbytes(self) -> int:
        if self.v_angles is None:
            return 0
        arrs = [self.k_q, self.v_angles, self.v_norms]
        if self.k_mode in ("polar", "int8"):
            arrs.append(self.k_aux)
        if self.k_mode == "int8":
            arrs.append(self.k_bias)
        return sum(a.nbytes for a in arrs if a is not None)

    @property
    def meta_state(self):
        return (self.offset, self.bits, int(self.packed_4bit), self.k_mode, self.k_group, self.window_size, self._head_dim, self.sparse_v_thresh)

    @meta_state.setter
    def meta_state(self, v):
        self.offset, self.bits, p4, self.k_mode, self.k_group, self.window_size, self._head_dim, self.sparse_v_thresh = v
        self.packed_4bit = bool(p4)

    @property
    def state(self):
        if self.v_angles is None:
            return (None, None, None, None, None, *self.meta_state)
        sl = slice(0, self.offset)
        ka = self.k_aux[:, :, sl] if self.k_mode in ("polar", "int8") else self.k_aux
        kb = self.k_bias[:, :, sl] if self.k_mode == "int8" else self.k_bias
        return (self.k_q[:, :, sl], ka, kb, self.v_angles[:, :, sl], self.v_norms[:, :, sl], *self.meta_state)

    @state.setter
    def state(self, v):
        self.k_q, self.k_aux, self.k_bias, self.v_angles, self.v_norms = v[:5]
        if len(v) > 5:
            self.meta_state = v[5:]


class FusedQJLKVCache(_FusedCacheBase):
    """Fused QJL 1-bit key sketch (XNOR + popcount) + packed int4 V cache (experimental / measured)."""

    def __init__(
        self,
        sketch_ratio: int = 2,
        v_group: int = 32,
        seed: int = 42,
        window_size: int = 0,
        sparse_v_thresh: float = 1e-6,
    ):
        super().__init__(window_size=window_size, sparse_v_thresh=sparse_v_thresh)
        self.sketch_ratio = max(1, int(sketch_ratio))
        self.v_group = int(v_group)
        self.seed = int(seed)
        self.sketch_dim = 0
        self.k_sketches: mx.array | None = None
        self.k_norms: mx.array | None = None
        self.v_q: mx.array | None = None
        self.v_scales: mx.array | None = None
        self.v_biases: mx.array | None = None
        self._head_dim: int = 0

    def update_and_fetch(self, keys: mx.array, values: mx.array):
        prev = self.offset
        num_steps = keys.shape[2]
        self._head_dim = keys.shape[-1]
        self.sketch_dim = min(768, max(64, ((self._head_dim * self.sketch_ratio + 31) // 32) * 32))
        gs = min(self.v_group, self._head_dim)
        while self._head_dim % gs != 0 and gs > 8:
            gs //= 2
        self.v_group = gs

        k_sk, k_n = qjl_encode_mlx(keys, self.sketch_dim, self.seed)
        vq, vs, vb = quantize_pack_affine(values, 4, gs)

        self.k_sketches = _grow_buf(self.k_sketches, k_sk, prev, self.step)
        self.k_norms = _grow_buf(self.k_norms, k_n, prev, self.step)
        self.v_q = _grow_buf(self.v_q, vq, prev, self.step)
        self.v_scales = _grow_buf(self.v_scales, vs, prev, self.step)
        self.v_biases = _grow_buf(self.v_biases, vb, prev, self.step)
        self.offset = prev + num_steps
        return (self.k_sketches, self.k_norms), (self.v_q, self.v_scales, self.v_biases)

    def attend(self, queries: mx.array, keys, values, *, scale: float, mask: Any = None, sinks: Any = None) -> mx.array:
        is_causal, win = _parse_causal_window(mask, queries.shape[2], self.offset, self.window_size)
        return fused_qjl_sdpa(
            queries,
            self.k_sketches, self.k_norms,
            self.v_q, self.v_scales, self.v_biases,
            sketch_dim=self.sketch_dim,
            seed=self.seed,
            v_group=self.v_group,
            scale=scale,
            seq_len_kv=self.offset,
            is_causal=bool(is_causal),
            window_size=win,
            sparse_v_thresh=self.sparse_v_thresh,
        )

    @property
    def nbytes(self) -> int:
        if self.k_sketches is None:
            return 0
        return sum(a.nbytes for a in (self.k_sketches, self.k_norms, self.v_q, self.v_scales, self.v_biases) if a is not None)

    @property
    def meta_state(self):
        return (self.offset, self.sketch_ratio, self.sketch_dim, self.v_group, self.seed, self.window_size, self._head_dim, self.sparse_v_thresh)

    @meta_state.setter
    def meta_state(self, v):
        self.offset, self.sketch_ratio, self.sketch_dim, self.v_group, self.seed, self.window_size, self._head_dim, self.sparse_v_thresh = v

    @property
    def state(self):
        if self.k_sketches is None:
            return (None, None, None, None, None, *self.meta_state)
        sl = slice(0, self.offset)
        return (
            self.k_sketches[:, :, sl], self.k_norms[:, :, sl],
            self.v_q[:, :, sl], self.v_scales[:, :, sl], self.v_biases[:, :, sl],
            *self.meta_state,
        )

    @state.setter
    def state(self, v):
        self.k_sketches, self.k_norms, self.v_q, self.v_scales, self.v_biases = v[:5]
        if len(v) > 5:
            self.meta_state = v[5:]


# ─────────────────────────────────────────────────────────────────────────────
# Attention Patch & Serialization Registration
# ─────────────────────────────────────────────────────────────────────────────

def _register_cache_classes() -> None:
    """Register fused cache classes in `mlx_lm.models.cache` so `load_prompt_cache` resolves them."""
    try:
        from mlx_lm.models import cache as cache_mod
        for cls in (FusedAffineKVCache, FusedPolarKVCache, FusedQJLKVCache):
            setattr(cache_mod, cls.__name__, cls)
    except Exception:
        pass


def patch_mlx_attention(model) -> bool:
    """Idempotently hook `scaled_dot_product_attention` on `mlx_lm.models.base` and `model`'s module
    so fused caches execute their Metal kernels directly without touching stock `KVCache` paths."""
    _register_cache_classes()
    from mlx_lm.models import base as base_mod

    orig_base = getattr(base_mod.scaled_dot_product_attention, "_bistro_fused_orig", base_mod.scaled_dot_product_attention)

    def _dispatch_sdpa(queries, keys, values, cache, scale, mask, sinks=None):
        if cache is not None and hasattr(cache, "attend"):
            return cache.attend(queries, keys, values, scale=scale, mask=mask, sinks=sinks)
        if sinks is not None:
            return orig_base(queries, keys, values, cache=cache, scale=scale, mask=mask, sinks=sinks)
        return orig_base(queries, keys, values, cache=cache, scale=scale, mask=mask)

    _dispatch_sdpa._bistro_fused_orig = orig_base
    base_mod.scaled_dot_product_attention = _dispatch_sdpa

    # Patch every model module that imported `scaled_dot_product_attention` by value
    patched = False
    mod_names = {type(model).__module__}
    for sub in ("model", "language_model"):
        inner = getattr(model, sub, None)
        if inner is not None:
            mod_names.add(type(inner).__module__)
            if hasattr(inner, "layers") and inner.layers:
                mod_names.add(type(inner.layers[0]).__module__)
    if hasattr(model, "layers") and model.layers:
        mod_names.add(type(model.layers[0]).__module__)

    for mname in mod_names:
        mod = sys.modules.get(mname)
        if mod is not None and hasattr(mod, "scaled_dot_product_attention"):
            cur = getattr(mod, "scaled_dot_product_attention")
            orig = getattr(cur, "_bistro_fused_orig", cur)

            def _mod_sdpa(queries, keys, values, cache, scale, mask, sinks=None, _orig=orig):
                if cache is not None and hasattr(cache, "attend"):
                    return cache.attend(queries, keys, values, scale=scale, mask=mask, sinks=sinks)
                if sinks is not None:
                    return _orig(queries, keys, values, cache=cache, scale=scale, mask=mask, sinks=sinks)
                return _orig(queries, keys, values, cache=cache, scale=scale, mask=mask)

            _mod_sdpa._bistro_fused_orig = orig
            setattr(mod, "scaled_dot_product_attention", _mod_sdpa)
            patched = True
    return patched


def is_boundary_layer(layer_index: int, n_layers: int, boundary_layers: int = 2) -> bool:
    """True if `layer_index` is among the first or last `boundary_layers` transformer blocks."""
    b = max(0, int(boundary_layers))
    if b == 0 or n_layers <= 2 * b:
        return False
    return layer_index < b or layer_index >= (n_layers - b)


def make_mlx_cache(fmt_id: str, model, layer_index: int, n_layers: int, settings: dict | None = None):
    """Build an MLX fused cache for `layer_index` according to `fmt_id` and `settings`."""
    _register_cache_classes()
    s = dict(settings or {})
    boundary = int(s.get("boundary_layers", 2))
    window = int(s.get("window", 0) or 0)
    sparse_v = float(s.get("sparse_v_thresh", 1e-6))
    group = int(s.get("group", 32) or 32)

    fast_prefill = s.get("fast_prefill", None)
    start = int(s.get("start", 0) or 0)

    if is_boundary_layer(layer_index, n_layers, boundary) and fmt_id != "fused_k16v4":
        return FusedAffineKVCache(k_bits=16, v_bits=16, group_size=group, window_size=window, sparse_v_thresh=0.0)

    if fmt_id == "fused_k8v4":
        return FusedAffineKVCache(k_bits=8, v_bits=4, group_size=group, window_size=window, sparse_v_thresh=sparse_v, fast_prefill=fast_prefill, start=start)
    if fmt_id == "fused_k8v4_v2":
        return FusedAffineKVCache(k_bits=8, v_bits=4, group_size=group, window_size=window, sparse_v_thresh=sparse_v, kernel_version="v2", fast_prefill=(True if fast_prefill is None else bool(fast_prefill)), start=start)
    if fmt_id == "fused_k8v8":
        return FusedAffineKVCache(k_bits=8, v_bits=8, group_size=group, window_size=window, sparse_v_thresh=sparse_v, kernel_version="v2", fast_prefill=(True if fast_prefill is None else bool(fast_prefill)), start=start)
    if fmt_id == "fused_k16v4":
        return FusedAffineKVCache(k_bits=16, v_bits=4, group_size=group, window_size=window, sparse_v_thresh=sparse_v, fast_prefill=fast_prefill, start=start)
    if fmt_id == "fused_int4":
        return FusedAffineKVCache(k_bits=4, v_bits=4, group_size=group, window_size=window, sparse_v_thresh=sparse_v, fast_prefill=fast_prefill, start=start)
    if fmt_id == "fused_k8v2":
        return FusedAffineKVCache(k_bits=8, v_bits=2, group_size=group, window_size=window, sparse_v_thresh=sparse_v, fast_prefill=fast_prefill, start=start)
    if fmt_id == "fused_polar4":
        return FusedPolarKVCache(bits=4, k_mode="polar", k_group=group, window_size=window, sparse_v_thresh=sparse_v)
    if fmt_id == "fused_k8_polar4":
        return FusedPolarKVCache(bits=4, k_mode="int8", k_group=group, window_size=window, sparse_v_thresh=sparse_v)
    if fmt_id == "fused_polar5":
        return FusedPolarKVCache(bits=5, k_mode="polar", k_group=group, window_size=window, sparse_v_thresh=sparse_v)
    if fmt_id == "fused_qjl":
        return FusedQJLKVCache(
            sketch_ratio=int(s.get("sketch_ratio", 2) or 2),
            v_group=group,
            seed=int(s.get("seed", 42) or 42),
            window_size=window,
            sparse_v_thresh=sparse_v,
        )
    raise ValueError(f"Unknown fused MLX KV format: {fmt_id}")
