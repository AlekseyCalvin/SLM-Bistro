"""Shared Metal Shading Language (MSL) kernel generators for compressed KV-cache attention.

Ported and generalized from `turboquant-llama3.170B` (arXiv:2604.16957, MIT) and
`turboquant_plus` (Apache-2.0, asymmetric K/V, boundary protection, sparse V dequant):

- Fused packed affine K/V SDPA (`k_bits` in {16, 8, 4}, `v_bits` in {16, 8, 4, 2}):
  single-pass (short KV or multi-query chunked prefill) and two-phase Split-K
  (long-context decode), online softmax in float32, GQA, causal masking, optional
  sliding window, arbitrary head_dim, and attention-gated sparse V dequantization.
- Fused PolarQuant SDPA (`polar4` bit-packed nibbles and `polar5` byte-per-angle,
  symmetric or asymmetric `k_bits` in {16, 8} + Polar V), with exact top-down SIMD
  tree decode for arbitrary power-of-2 head_dim (32, 64, 128, 256).
- Fused QJL 1-bit key sketch (XNOR + popcount) + packed int4 V SDPA, single-pass
  and Split-K.

Every kernel body is emitted in a form consumable by both:
  - MLX `mx.fast.metal_kernel(header=..., source=...)`
  - PyTorch MPS `torch.mps.compile_shader(full_msl)`
"""
from __future__ import annotations

import math

SIMD_SIZE = 32
INNER_BLOCK = 32  # BN for online softmax tiling

_COMMON_HEADER = """
constant constexpr float BISTRO_PI = 3.14159265358979323846f;
constant constexpr float BISTRO_LOG2E = 1.4426950408889634074f;
constant constexpr int BISTRO_BN = 32;
constant constexpr int BISTRO_SIMD = 32;
"""

_GQA_V2_HEADER = _COMMON_HEADER + """
#define BISTRO_UNROLL _Pragma("clang loop unroll(full)")

// Clean-room LUT-free uint8/uint4 -> float unpack using IEEE fp16(1024.0) mantissa injection (0x6400, ULP=1).
inline float4 bistro_byte4_floats(uint32_t w) {
  half2 even = as_type<half2>((w & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
  half2 odd  = as_type<half2>(((w >> 8) & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
  return float4(float(even.x), float(odd.x), float(even.y), float(odd.y));
}

inline float2 bistro_byte2_floats(uchar2 p) {
  uint32_t u = (uint32_t(p.x) | (uint32_t(p.y) << 16)) | 0x64006400u;
  half2 h = as_type<half2>(u) - half2(1024.0h);
  return float2(float(h.x), float(h.y));
}

inline float2 bistro_nibble2_floats(uint8_t b) {
  uint32_t u = (uint32_t(b & 0x0fu) | (uint32_t((b >> 4) & 0x0fu) << 16)) | 0x64006400u;
  half2 h = as_type<half2>(u) - half2(1024.0h);
  return float2(float(h.x), float(h.y));
}

inline float4 bistro_nibble4_floats(uchar2 p) {
  float2 a = bistro_nibble2_floats(p.x);
  float2 b = bistro_nibble2_floats(p.y);
  return float4(a.x, a.y, b.x, b.y);
}

// Legacy 4-value halving-exchange helper kept for direct reference checks.
inline float4 bistro_reduce4(float v0, float v1, float v2, float v3, uint lane) {
  bool hi16 = (lane & 16u) != 0u;
  float r0 = metal::simd_shuffle_xor(hi16 ? v0 : v2, ushort(16));
  float r1 = metal::simd_shuffle_xor(hi16 ? v1 : v3, ushort(16));
  float a = (hi16 ? v2 : v0) + r0;
  float b = (hi16 ? v3 : v1) + r1;

  bool hi8 = (lane & 8u) != 0u;
  float r2 = metal::simd_shuffle_xor(hi8 ? a : b, ushort(8));
  float c = (hi8 ? b : a) + r2;

  c += metal::simd_shuffle_xor(c, ushort(4));
  c += metal::simd_shuffle_xor(c, ushort(2));
  c += metal::simd_shuffle_xor(c, ushort(1));

  return float4(
      metal::simd_broadcast(c, ushort(0)),
      metal::simd_broadcast(c, ushort(8)),
      metal::simd_broadcast(c, ushort(16)),
      metal::simd_broadcast(c, ushort(24)));
}

// Transposed halving-exchange simdgroup reductions for H x 4 scores (H in {1, 2, 3, 4}).
// Every loop bound and array index is a compile-time constant so Metal keeps y[] purely in registers.
inline void bistro_score_sums4_1(thread float (&sc)[1][4], uint lane) {
  float4 r = bistro_reduce4(sc[0][0], sc[0][1], sc[0][2], sc[0][3], lane);
  sc[0][0] = r.x; sc[0][1] = r.y; sc[0][2] = r.z; sc[0][3] = r.w;
}

inline void bistro_score_sums4_2(thread float (&sc)[2][4], uint lane) {
  float y[8];
  y[0] = sc[0][0]; y[1] = sc[0][1]; y[2] = sc[0][2]; y[3] = sc[0][3];
  y[4] = sc[1][0]; y[5] = sc[1][1]; y[6] = sc[1][2]; y[7] = sc[1][3];
  bool hi16 = (lane & 16u) != 0u;
  BISTRO_UNROLL
  for (uint i = 0u; i < 4u; ++i) {
    float keep = hi16 ? y[i + 4u] : y[i];
    float send = hi16 ? y[i] : y[i + 4u];
    y[i] = keep + metal::simd_shuffle_xor(send, ushort(16));
  }
  bool hi8 = (lane & 8u) != 0u;
  BISTRO_UNROLL
  for (uint i = 0u; i < 2u; ++i) {
    float keep = hi8 ? y[i + 2u] : y[i];
    float send = hi8 ? y[i] : y[i + 2u];
    y[i] = keep + metal::simd_shuffle_xor(send, ushort(8));
  }
  bool hi4 = (lane & 4u) != 0u;
  float keep4 = hi4 ? y[1] : y[0];
  float send4 = hi4 ? y[0] : y[1];
  float acc = keep4 + metal::simd_shuffle_xor(send4, ushort(4));
  acc += metal::simd_shuffle_xor(acc, ushort(2));
  acc += metal::simd_shuffle_xor(acc, ushort(1));
  BISTRO_UNROLL
  for (uint j = 0u; j < 8u; ++j) {
    sc[j >> 2][j & 3u] = metal::simd_shuffle(acc, ushort(j << 2));
  }
}

inline void bistro_score_sums4_3(thread float (&sc)[3][4], uint lane) {
  float y[16];
  BISTRO_UNROLL
  for (uint i = 0u; i < 12u; ++i) y[i] = sc[i >> 2][i & 3u];
  y[12] = 0.0f; y[13] = 0.0f; y[14] = 0.0f; y[15] = 0.0f;
  bool hi16 = (lane & 16u) != 0u;
  BISTRO_UNROLL
  for (uint i = 0u; i < 8u; ++i) {
    float keep = hi16 ? y[i + 8u] : y[i];
    float send = hi16 ? y[i] : y[i + 8u];
    y[i] = keep + metal::simd_shuffle_xor(send, ushort(16));
  }
  bool hi8 = (lane & 8u) != 0u;
  BISTRO_UNROLL
  for (uint i = 0u; i < 4u; ++i) {
    float keep = hi8 ? y[i + 4u] : y[i];
    float send = hi8 ? y[i] : y[i + 4u];
    y[i] = keep + metal::simd_shuffle_xor(send, ushort(8));
  }
  bool hi4 = (lane & 4u) != 0u;
  BISTRO_UNROLL
  for (uint i = 0u; i < 2u; ++i) {
    float keep = hi4 ? y[i + 2u] : y[i];
    float send = hi4 ? y[i] : y[i + 2u];
    y[i] = keep + metal::simd_shuffle_xor(send, ushort(4));
  }
  bool hi2 = (lane & 2u) != 0u;
  float keep2 = hi2 ? y[1] : y[0];
  float send2 = hi2 ? y[0] : y[1];
  float acc = keep2 + metal::simd_shuffle_xor(send2, ushort(2));
  acc += metal::simd_shuffle_xor(acc, ushort(1));
  BISTRO_UNROLL
  for (uint j = 0u; j < 12u; ++j) {
    sc[j >> 2][j & 3u] = metal::simd_shuffle(acc, ushort(j << 1));
  }
}

inline void bistro_score_sums4_4(thread float (&sc)[4][4], uint lane) {
  float y[16];
  BISTRO_UNROLL
  for (uint i = 0u; i < 16u; ++i) y[i] = sc[i >> 2][i & 3u];
  bool hi16 = (lane & 16u) != 0u;
  BISTRO_UNROLL
  for (uint i = 0u; i < 8u; ++i) {
    float keep = hi16 ? y[i + 8u] : y[i];
    float send = hi16 ? y[i] : y[i + 8u];
    y[i] = keep + metal::simd_shuffle_xor(send, ushort(16));
  }
  bool hi8 = (lane & 8u) != 0u;
  BISTRO_UNROLL
  for (uint i = 0u; i < 4u; ++i) {
    float keep = hi8 ? y[i + 4u] : y[i];
    float send = hi8 ? y[i] : y[i + 4u];
    y[i] = keep + metal::simd_shuffle_xor(send, ushort(8));
  }
  bool hi4 = (lane & 4u) != 0u;
  BISTRO_UNROLL
  for (uint i = 0u; i < 2u; ++i) {
    float keep = hi4 ? y[i + 2u] : y[i];
    float send = hi4 ? y[i] : y[i + 2u];
    y[i] = keep + metal::simd_shuffle_xor(send, ushort(4));
  }
  bool hi2 = (lane & 2u) != 0u;
  float keep2 = hi2 ? y[1] : y[0];
  float send2 = hi2 ? y[0] : y[1];
  float acc = keep2 + metal::simd_shuffle_xor(send2, ushort(2));
  acc += metal::simd_shuffle_xor(acc, ushort(1));
  BISTRO_UNROLL
  for (uint j = 0u; j < 16u; ++j) {
    sc[j >> 2][j & 3u] = metal::simd_shuffle(acc, ushort(j << 1));
  }
}
"""


def _validate_affine_bits(bits: int) -> int:
    if bits not in (2, 4, 8, 16):
        raise ValueError(f"Unsupported affine bit width: {bits} (expected 2, 4, 8, or 16)")
    return bits


def _elems_per_thread(head_dim: int) -> int:
    if head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError(f"head_dim must be a positive even integer, got {head_dim}")
    return (head_dim + SIMD_SIZE - 1) // SIMD_SIZE


def _packed_bytes_per_vec(head_dim: int, bits: int) -> int:
    if bits == 16:
        return head_dim  # elements of half
    if bits == 8:
        return head_dim
    if bits == 4:
        return (head_dim + 1) // 2
    if bits == 2:
        return (head_dim + 3) // 4
    raise ValueError(f"Unsupported bits: {bits}")


def _dequant_load_snippet(prefix: str, bits: int, head_dim: int, group_size: int, ept: int, dst_arr: str) -> str:
    """Emit MSL code that loads `ept` elements for `lane_id` from K or V into `dst_arr[ept]`."""
    p_upper = prefix.upper()
    lines: list[str] = []
    if bits == 16:
        lines.append(f"const int {prefix}_off = kv_vec * {head_dim};")
        for e in range(ept):
            lines.append(f"{{ int idx = start_elem + {e}; {dst_arr}[{e}] = (idx < {head_dim}) ? float({p_upper}_q[{prefix}_off + idx]) : 0.0f; }}")
        return "\n        ".join(lines)

    n_groups = (head_dim + group_size - 1) // group_size
    packed_w = _packed_bytes_per_vec(head_dim, bits)
    lines.append(f"const int {prefix}_q_off = kv_vec * {packed_w};")
    lines.append(f"const int {prefix}_s_off = kv_vec * {n_groups};")

    # Fast path when all elements owned by a thread fall in a single group
    single_group = (group_size >= ept) and (group_size % ept == 0) and (head_dim % SIMD_SIZE == 0)
    if single_group:
        lines.append(f"const int {prefix}_g = start_elem / {group_size};")
        lines.append(f"const float {prefix}_sc = float({p_upper}_scales[{prefix}_s_off + {prefix}_g]);")
        lines.append(f"const float {prefix}_bi = float({p_upper}_biases[{prefix}_s_off + {prefix}_g]);")
        if bits == 8:
            for e in range(ept):
                lines.append(f"{dst_arr}[{e}] = metal::fma(float({p_upper}_q[{prefix}_q_off + start_elem + {e}]), {prefix}_sc, {prefix}_bi);")
        elif bits == 4:
            # ept is even whenever head_dim % 64 == 0; handle odd ept too
            for e in range(0, ept, 2):
                if e + 1 < ept:
                    lines.append(f"{{ uint8_t b = {p_upper}_q[{prefix}_q_off + ((start_elem + {e}) >> 1)];")
                    lines.append(f"  {dst_arr}[{e}] = metal::fma(float(b & 0xFu), {prefix}_sc, {prefix}_bi);")
                    lines.append(f"  {dst_arr}[{e + 1}] = metal::fma(float((b >> 4) & 0xFu), {prefix}_sc, {prefix}_bi); }}")
                else:
                    lines.append(f"{{ int idx = start_elem + {e}; uint8_t b = {p_upper}_q[{prefix}_q_off + (idx >> 1)];")
                    lines.append(f"  float qv = float((idx & 1) ? ((b >> 4) & 0xFu) : (b & 0xFu));")
                    lines.append(f"  {dst_arr}[{e}] = metal::fma(qv, {prefix}_sc, {prefix}_bi); }}")
        elif bits == 2:
            for e in range(ept):
                lines.append(f"{{ int idx = start_elem + {e}; uint8_t b = {p_upper}_q[{prefix}_q_off + (idx >> 2)];")
                lines.append(f"  float qv = float((b >> ((idx & 3) * 2)) & 0x3u);")
                lines.append(f"  {dst_arr}[{e}] = metal::fma(qv, {prefix}_sc, {prefix}_bi); }}")
        return "\n        ".join(lines)

    # General path for arbitrary head_dim / group_size
    for e in range(ept):
        lines.append(f"{{ int idx = start_elem + {e};")
        lines.append(f"  if (idx < {head_dim}) {{")
        lines.append(f"    int g = idx / {group_size};")
        lines.append(f"    float sc = float({p_upper}_scales[{prefix}_s_off + g]);")
        lines.append(f"    float bi = float({p_upper}_biases[{prefix}_s_off + g]);")
        if bits == 8:
            lines.append(f"    float qv = float({p_upper}_q[{prefix}_q_off + idx]);")
        elif bits == 4:
            lines.append(f"    uint8_t b = {p_upper}_q[{prefix}_q_off + (idx >> 1)];")
            lines.append(f"    float qv = float((idx & 1) ? ((b >> 4) & 0xFu) : (b & 0xFu));")
        else:
            lines.append(f"    uint8_t b = {p_upper}_q[{prefix}_q_off + (idx >> 2)];")
            lines.append(f"    float qv = float((b >> ((idx & 3) * 2)) & 0x3u);")
        lines.append(f"    {dst_arr}[{e}] = metal::fma(qv, sc, bi);")
        lines.append("  } else {")
        lines.append(f"    {dst_arr}[{e}] = 0.0f;")
        lines.append("  } }")
    return "\n        ".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Fused Packed Affine K/V SDPA (Single-Pass + Split-K Phase 1 & Phase 2)
# ─────────────────────────────────────────────────────────────────────────────

def affine_sdpa_single_body(head_dim: int, k_bits: int, v_bits: int, group_size: int) -> tuple[str, str]:
    """Return `(header, body)` for single-pass fused affine SDPA.

    Inputs:
      Q: float32 [B, Hq, Sq, D]
      K_q: half [B, Hkv, Skv, D] if k_bits==16 else uint8 [B, Hkv, Skv, packed_k]
      K_scales: half [B, Hkv, Skv, n_groups_k] (or dummy [1] when k_bits==16)
      K_biases: half [B, Hkv, Skv, n_groups_k] (or dummy [1] when k_bits==16)
      V_q: half [B, Hkv, Skv, D] if v_bits==16 else uint8 [B, Hkv, Skv, packed_v]
      V_scales: half [B, Hkv, Skv, n_groups_v] (or dummy [1] when v_bits==16)
      V_biases: half [B, Hkv, Skv, n_groups_v] (or dummy [1] when v_bits==16)
      params: int32 [8] = {Hq, Hkv, Sq, Skv, q_offset, is_causal, window_size, kv_stride}
      fparams: float32 [2] = {attn_scale, sparse_v_thresh}
    Outputs:
      O: float32 [B, Hq, Sq, D]
    Grid: threadgroups (Hq * Sq, B, 1), threadgroup (32, 1, 1) -> threads (Hq * Sq * 32, B, 1).
    """
    _validate_affine_bits(k_bits)
    _validate_affine_bits(v_bits)
    ept = _elems_per_thread(head_dim)
    k_load = _dequant_load_snippet("k", k_bits, head_dim, group_size, ept, "k_val")
    v_load = _dequant_load_snippet("v", v_bits, head_dim, group_size, ept, "v_val")

    body = f"""
    const int Hq = params[0];
    const int Hkv = params[1];
    const int Sq = params[2];
    const int Skv = params[3];
    const int q_offset = params[4];
    const int is_causal = params[5];
    const int window_size = params[6];
    const int kv_stride = params[7];
    const float scale = fparams[0];
    const float sparse_thresh = fparams[1];

    const int lane_id = int(thread_index_in_simdgroup);
    const int batch_idx = int(threadgroup_position_in_grid.y);
    const int flat_qh = int(threadgroup_position_in_grid.x);
    const int q_head = flat_qh / Sq;
    const int q_pos = flat_qh % Sq;
    if (q_head >= Hq) return;

    const int gqa_ratio = Hq / Hkv;
    const int kv_head = q_head / gqa_ratio;
    const int start_elem = lane_id * {ept};

    const int q_base = ((batch_idx * Hq + q_head) * Sq + q_pos) * {head_dim};
    float q_local[{ept}];
    for (int e = 0; e < {ept}; ++e) {{
      int idx = start_elem + e;
      q_local[e] = (idx < {head_dim}) ? (Q[q_base + idx] * scale) : 0.0f;
    }}

    const int q_abs = q_offset + q_pos;
    int kv_hi = is_causal ? metal::min(Skv, q_abs + 1) : Skv;
    int kv_lo = (window_size > 0) ? metal::max(0, q_abs - window_size + 1) : 0;
    if (kv_hi < kv_lo) kv_hi = kv_lo;

    float max_score = -INFINITY;
    float sum_exp = 0.0f;
    float out_accum[{ept}];
    for (int e = 0; e < {ept}; ++e) out_accum[e] = 0.0f;

    const int kv_base = (batch_idx * Hkv + kv_head) * kv_stride;

    for (int block_start = kv_lo; block_start < kv_hi; block_start += BISTRO_BN) {{
      const int block_len = metal::min(BISTRO_BN, kv_hi - block_start);

      float scores[BISTRO_BN];
      for (int bn = 0; bn < block_len; ++bn) {{
        const int kv_vec = kv_base + block_start + bn;
        float k_val[{ept}];
        {k_load}
        float dot = 0.0f;
        for (int e = 0; e < {ept}; ++e) dot = metal::fma(q_local[e], k_val[e], dot);
        scores[bn] = metal::simd_sum(dot);
      }}

      float block_max = -INFINITY;
      for (int bn = 0; bn < block_len; ++bn) block_max = metal::max(block_max, scores[bn]);
      float new_max = metal::max(max_score, block_max);
      float correction = (max_score == -INFINITY) ? 0.0f : metal::exp(max_score - new_max);
      sum_exp *= correction;
      for (int e = 0; e < {ept}; ++e) out_accum[e] *= correction;

      float block_sum = 0.0f;
      float exp_scores[BISTRO_BN];
      for (int bn = 0; bn < block_len; ++bn) {{
        float es = metal::exp(scores[bn] - new_max);
        exp_scores[bn] = es;
        block_sum += es;
      }}
      sum_exp += block_sum;
      max_score = new_max;

      const float gate = sparse_thresh * metal::max(1.0f, sum_exp);
      for (int bn = 0; bn < block_len; ++bn) {{
        float w = exp_scores[bn];
        if (sparse_thresh > 0.0f && w < gate) continue;
        const int kv_vec = kv_base + block_start + bn;
        float v_val[{ept}];
        {v_load}
        for (int e = 0; e < {ept}; ++e) out_accum[e] = metal::fma(w, v_val[e], out_accum[e]);
      }}
    }}

    const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    for (int e = 0; e < {ept}; ++e) {{
      int idx = start_elem + e;
      if (idx < {head_dim}) O[q_base + idx] = out_accum[e] * inv_sum;
    }}
    """
    return _COMMON_HEADER, body


def affine_sdpa_partial_body(head_dim: int, k_bits: int, v_bits: int, group_size: int) -> tuple[str, str]:
    """Return `(header, body)` for Split-K Phase 1 over KV chunks.

    params: int32 [10] = {Hq, Hkv, Sq, Skv, q_offset, is_causal, window_size, kv_stride, num_chunks, chunk_size}
    fparams: float32 [2] = {attn_scale, sparse_v_thresh}
    Outputs:
      partial_out: float32 [B, Hq, Sq, num_chunks, D]
      partial_max: float32 [B, Hq, Sq, num_chunks]
      partial_sum: float32 [B, Hq, Sq, num_chunks]
    Grid: threadgroups (Hq * Sq * num_chunks, B, 1), threadgroup (32, 1, 1).
    """
    _validate_affine_bits(k_bits)
    _validate_affine_bits(v_bits)
    ept = _elems_per_thread(head_dim)
    k_load = _dequant_load_snippet("k", k_bits, head_dim, group_size, ept, "k_val")
    v_load = _dequant_load_snippet("v", v_bits, head_dim, group_size, ept, "v_val")

    body = f"""
    const int Hq = params[0];
    const int Hkv = params[1];
    const int Sq = params[2];
    const int Skv = params[3];
    const int q_offset = params[4];
    const int is_causal = params[5];
    const int window_size = params[6];
    const int kv_stride = params[7];
    const int num_chunks = params[8];
    const int chunk_size = params[9];
    const float scale = fparams[0];
    const float sparse_thresh = fparams[1];

    const int lane_id = int(thread_index_in_simdgroup);
    const int batch_idx = int(threadgroup_position_in_grid.y);
    const int flat_idx = int(threadgroup_position_in_grid.x);
    const int chunk_idx = flat_idx % num_chunks;
    const int flat_qh = flat_idx / num_chunks;
    const int q_head = flat_qh / Sq;
    const int q_pos = flat_qh % Sq;
    if (q_head >= Hq) return;

    const int gqa_ratio = Hq / Hkv;
    const int kv_head = q_head / gqa_ratio;
    const int start_elem = lane_id * {ept};

    const int q_abs = q_offset + q_pos;
    int kv_hi = is_causal ? metal::min(Skv, q_abs + 1) : Skv;
    int kv_lo = (window_size > 0) ? metal::max(0, q_abs - window_size + 1) : 0;

    int chunk_start = metal::max(kv_lo, chunk_idx * chunk_size);
    int chunk_end = metal::min(kv_hi, (chunk_idx + 1) * chunk_size);

    const int po_base = (((batch_idx * Hq + q_head) * Sq + q_pos) * num_chunks + chunk_idx) * {head_dim};
    const int ps_base = ((batch_idx * Hq + q_head) * Sq + q_pos) * num_chunks + chunk_idx;

    if (chunk_start >= chunk_end) {{
      for (int e = 0; e < {ept}; ++e) {{
        int idx = start_elem + e;
        if (idx < {head_dim}) partial_out[po_base + idx] = 0.0f;
      }}
      if (lane_id == 0) {{
        partial_max[ps_base] = -INFINITY;
        partial_sum[ps_base] = 0.0f;
      }}
      return;
    }}

    const int q_base = ((batch_idx * Hq + q_head) * Sq + q_pos) * {head_dim};
    float q_local[{ept}];
    for (int e = 0; e < {ept}; ++e) {{
      int idx = start_elem + e;
      q_local[e] = (idx < {head_dim}) ? (Q[q_base + idx] * scale) : 0.0f;
    }}

    float max_score = -INFINITY;
    float sum_exp = 0.0f;
    float out_accum[{ept}];
    for (int e = 0; e < {ept}; ++e) out_accum[e] = 0.0f;

    const int kv_base = (batch_idx * Hkv + kv_head) * kv_stride;

    for (int block_start = chunk_start; block_start < chunk_end; block_start += BISTRO_BN) {{
      const int block_len = metal::min(BISTRO_BN, chunk_end - block_start);

      float scores[BISTRO_BN];
      for (int bn = 0; bn < block_len; ++bn) {{
        const int kv_vec = kv_base + block_start + bn;
        float k_val[{ept}];
        {k_load}
        float dot = 0.0f;
        for (int e = 0; e < {ept}; ++e) dot = metal::fma(q_local[e], k_val[e], dot);
        scores[bn] = metal::simd_sum(dot);
      }}

      float block_max = -INFINITY;
      for (int bn = 0; bn < block_len; ++bn) block_max = metal::max(block_max, scores[bn]);
      float new_max = metal::max(max_score, block_max);
      float correction = (max_score == -INFINITY) ? 0.0f : metal::exp(max_score - new_max);
      sum_exp *= correction;
      for (int e = 0; e < {ept}; ++e) out_accum[e] *= correction;

      float block_sum = 0.0f;
      float exp_scores[BISTRO_BN];
      for (int bn = 0; bn < block_len; ++bn) {{
        float es = metal::exp(scores[bn] - new_max);
        exp_scores[bn] = es;
        block_sum += es;
      }}
      sum_exp += block_sum;
      max_score = new_max;

      const float gate = sparse_thresh * metal::max(1.0f, sum_exp);
      for (int bn = 0; bn < block_len; ++bn) {{
        float w = exp_scores[bn];
        if (sparse_thresh > 0.0f && w < gate) continue;
        const int kv_vec = kv_base + block_start + bn;
        float v_val[{ept}];
        {v_load}
        for (int e = 0; e < {ept}; ++e) out_accum[e] = metal::fma(w, v_val[e], out_accum[e]);
      }}
    }}

    for (int e = 0; e < {ept}; ++e) {{
      int idx = start_elem + e;
      if (idx < {head_dim}) partial_out[po_base + idx] = out_accum[e];
    }}
    if (lane_id == 0) {{
      partial_max[ps_base] = max_score;
      partial_sum[ps_base] = sum_exp;
    }}
    """
    return _COMMON_HEADER, body


def splitk_reduce_body(head_dim: int) -> tuple[str, str]:
    """Return `(header, body)` for Split-K Phase 2 reduction (shared by affine, polar, and QJL).

    Inputs:
      partial_out: float32 [B, Hq, Sq, num_chunks, D]
      partial_max: float32 [B, Hq, Sq, num_chunks]
      partial_sum: float32 [B, Hq, Sq, num_chunks]
      rparams: int32 [3] = {Hq, Sq, num_chunks}
    Outputs:
      O: float32 [B, Hq, Sq, D]
    Grid: threadgroups (Hq * Sq, B, 1), threadgroup (32, 1, 1).
    """
    ept = _elems_per_thread(head_dim)
    body = f"""
    const int Hq = rparams[0];
    const int Sq = rparams[1];
    const int num_chunks = rparams[2];

    const int lane_id = int(thread_index_in_simdgroup);
    const int batch_idx = int(threadgroup_position_in_grid.y);
    const int flat_qh = int(threadgroup_position_in_grid.x);
    const int q_head = flat_qh / Sq;
    const int q_pos = flat_qh % Sq;
    if (q_head >= Hq) return;

    const int start_elem = lane_id * {ept};
    const int ps_base = ((batch_idx * Hq + q_head) * Sq + q_pos) * num_chunks;
    const int po_base = ps_base * {head_dim};

    float global_max = -INFINITY;
    for (int c = 0; c < num_chunks; ++c) {{
      float pm = partial_max[ps_base + c];
      if (partial_sum[ps_base + c] > 0.0f && metal::isfinite(pm)) {{
        global_max = metal::max(global_max, pm);
      }}
    }}

    float total_sum = 0.0f;
    float combined[{ept}];
    for (int e = 0; e < {ept}; ++e) combined[e] = 0.0f;

    if (metal::isfinite(global_max)) {{
      for (int c = 0; c < num_chunks; ++c) {{
        float ps = partial_sum[ps_base + c];
        float pm = partial_max[ps_base + c];
        if (ps <= 0.0f || !metal::isfinite(pm)) continue;
        float corr = metal::exp(pm - global_max);
        total_sum += ps * corr;
        int chunk_out = po_base + c * {head_dim};
        for (int e = 0; e < {ept}; ++e) {{
          int idx = start_elem + e;
          if (idx < {head_dim}) {{
            combined[e] = metal::fma(partial_out[chunk_out + idx], corr, combined[e]);
          }}
        }}
      }}
    }}

    const float inv_sum = (total_sum > 0.0f) ? (1.0f / total_sum) : 0.0f;
    const int out_base = ((batch_idx * Hq + q_head) * Sq + q_pos) * {head_dim};
    for (int e = 0; e < {ept}; ++e) {{
      int idx = start_elem + e;
      if (idx < {head_dim}) O[out_base + idx] = combined[e] * inv_sum;
    }}
    """
    return _COMMON_HEADER, body


# ─────────────────────────────────────────────────────────────────────────────
# 1b. Multi-Simdgroup Zero-Spill GQA-Shared Affine K/V SDPA v2 + Prefill Dequant
# ─────────────────────────────────────────────────────────────────────────────

def gqa_v2_config(head_dim: int, gqa_ratio: int) -> tuple[int, int, int, int]:
    """Return `(simds, slices, heads_per_simd, head_tiles)` for a zero-spill cooperative threadgroup.

    Enforces `H * (D / 32) <= 8` (`q + out <= 16` floats/lane) so Apple GPU keeps 100% of
    query/output accumulators in registers with zero stack spilling, while `GROUPS = SIMDS / SLICES`
    simdgroups cooperatively split KV and merge in threadgroup SRAM.
    """
    ept = head_dim // SIMD_SIZE
    max_h = 4 if ept <= 2 else (2 if ept == 4 else 1)
    g = max(1, int(gqa_ratio))
    if g <= max_h:
        return 4, 1, g, 1
    if g <= 2 * max_h:
        return 4, 2, (g + 1) // 2, 1
    if g <= 4 * max_h:
        return 8, 4, (g + 3) // 4, 1
    head_tiles = (g + 4 * max_h - 1) // (4 * max_h)
    return 8, 4, max_h, head_tiles


def gqa_v2_tile_size(head_dim: int, gqa_ratio: int) -> int:
    """Heads per simdgroup slice for `head_dim` and `gqa_ratio` (backwards-compatible helper)."""
    return gqa_v2_config(head_dim, gqa_ratio)[2]


def choose_split_k_v2(
    batch: int,
    hkv: int,
    head_tiles: int,
    sq: int,
    skv: int,
    simds: int,
    slices: int,
    window_size: int = 0,
) -> tuple[bool, int, int]:
    """Occupancy-aware Split-K planner for cooperative multi-simdgroup decode.

    Targets >= 128 threadgroups (>= 512 active simdgroups on Apple M3) at long contexts
    while ensuring at least 64 keys per KV-splitting simdgroup and at most 64 global partitions.
    """
    eff_kv = min(int(skv), int(window_size)) if window_size > 0 else int(skv)
    groups = max(1, int(simds) // max(1, int(slices)))
    base_tgs = max(1, int(batch) * int(hkv) * int(head_tiles) * int(sq))
    target_tgs = 128
    min_part_keys = max(64, 64 * groups)
    if eff_kv < 2 * min_part_keys or base_tgs >= target_tgs:
        return False, 1, max(1, eff_kv)
    max_parts = min(64, max(1, eff_kv // min_part_keys))
    want_parts = max(1, (target_tgs + base_tgs - 1) // base_tgs)
    parts = min(max_parts, want_parts)
    if parts <= 1:
        return False, 1, max(1, eff_kv)
    chunk_size = (eff_kv + parts - 1) // parts
    return True, parts, chunk_size


def can_use_affine_gqa_v2(head_dim: int, k_bits: int, v_bits: int, group_size: int) -> bool:
    """True when zero-dequant single-group-per-lane GQA v2 applies cleanly."""
    if k_bits not in (8, 4) or v_bits not in (8, 4, 2):
        return False
    if head_dim <= 0 or head_dim % SIMD_SIZE != 0:
        return False
    ept = head_dim // SIMD_SIZE
    return ept in (1, 2, 4, 8) and group_size >= ept and (group_size % ept == 0) and (head_dim % group_size == 0)


def can_use_affine_dequant_fp16(head_dim: int, bits: int, group_size: int) -> bool:
    """True when 1-launch coalesced MSL `affine_dequant_fp16` applies cleanly."""
    if bits not in (8, 4, 2):
        return False
    if head_dim <= 0 or head_dim % SIMD_SIZE != 0:
        return False
    ept = head_dim // SIMD_SIZE
    return ept in (1, 2, 4, 8) and group_size >= ept and (group_size % ept == 0) and (head_dim % group_size == 0)


def _unpack_codes_v2_snippet(prefix: str, bits: int, head_dim: int, ept: int, dst: str, q_buf: str | None = None) -> str:
    """Emit zero-dequant code-only load into `float {dst}[{ept}]` using mantissa half2 unpack."""
    p_upper = q_buf if q_buf is not None else f"{prefix.upper()}_q"
    packed_w = _packed_bytes_per_vec(head_dim, bits)
    lines: list[str] = []
    if bits == 8:
        lines.append(f"const uint32_t {prefix}_off = kv_vec * {packed_w}u + uint32_t(start_elem);")
        if ept == 1:
            lines.append(f"{dst}[0] = float({p_upper}[{prefix}_off]);")
        elif ept == 2:
            lines.append(f"uchar2 {prefix}_b2 = *(device const uchar2*)({p_upper} + {prefix}_off);")
            lines.append(f"float2 {prefix}_f2 = bistro_byte2_floats({prefix}_b2);")
            lines.append(f"{dst}[0] = {prefix}_f2.x; {dst}[1] = {prefix}_f2.y;")
        elif ept == 4:
            lines.append(f"uint32_t {prefix}_w = *(device const uint32_t*)({p_upper} + {prefix}_off);")
            lines.append(f"float4 {prefix}_f4 = bistro_byte4_floats({prefix}_w);")
            lines.append(f"{dst}[0] = {prefix}_f4.x; {dst}[1] = {prefix}_f4.y; {dst}[2] = {prefix}_f4.z; {dst}[3] = {prefix}_f4.w;")
        elif ept == 8:
            lines.append(f"uint2 {prefix}_w2 = *(device const uint2*)({p_upper} + {prefix}_off);")
            lines.append(f"float4 {prefix}_f0 = bistro_byte4_floats({prefix}_w2.x);")
            lines.append(f"float4 {prefix}_f1 = bistro_byte4_floats({prefix}_w2.y);")
            lines.append(f"{dst}[0] = {prefix}_f0.x; {dst}[1] = {prefix}_f0.y; {dst}[2] = {prefix}_f0.z; {dst}[3] = {prefix}_f0.w;")
            lines.append(f"{dst}[4] = {prefix}_f1.x; {dst}[5] = {prefix}_f1.y; {dst}[6] = {prefix}_f1.z; {dst}[7] = {prefix}_f1.w;")
        return "\n          ".join(lines)

    if bits == 4:
        lines.append(f"const uint32_t {prefix}_off = kv_vec * {packed_w}u + uint32_t(start_elem >> 1);")
        if ept == 1:
            lines.append(f"uint8_t {prefix}_b = {p_upper}[{prefix}_off];")
            lines.append(f"{dst}[0] = float((start_elem & 1) ? (({prefix}_b >> 4) & 0xFu) : ({prefix}_b & 0xFu));")
        elif ept == 2:
            lines.append(f"uint8_t {prefix}_b = {p_upper}[{prefix}_off];")
            lines.append(f"float2 {prefix}_f2 = bistro_nibble2_floats({prefix}_b);")
            lines.append(f"{dst}[0] = {prefix}_f2.x; {dst}[1] = {prefix}_f2.y;")
        elif ept == 4:
            lines.append(f"uchar2 {prefix}_b2 = *(device const uchar2*)({p_upper} + {prefix}_off);")
            lines.append(f"float4 {prefix}_f4 = bistro_nibble4_floats({prefix}_b2);")
            lines.append(f"{dst}[0] = {prefix}_f4.x; {dst}[1] = {prefix}_f4.y; {dst}[2] = {prefix}_f4.z; {dst}[3] = {prefix}_f4.w;")
        elif ept == 8:
            lines.append(f"uchar4 {prefix}_b4 = *(device const uchar4*)({p_upper} + {prefix}_off);")
            lines.append(f"float4 {prefix}_f0 = bistro_nibble4_floats(uchar2({prefix}_b4.x, {prefix}_b4.y));")
            lines.append(f"float4 {prefix}_f1 = bistro_nibble4_floats(uchar2({prefix}_b4.z, {prefix}_b4.w));")
            lines.append(f"{dst}[0] = {prefix}_f0.x; {dst}[1] = {prefix}_f0.y; {dst}[2] = {prefix}_f0.z; {dst}[3] = {prefix}_f0.w;")
            lines.append(f"{dst}[4] = {prefix}_f1.x; {dst}[5] = {prefix}_f1.y; {dst}[6] = {prefix}_f1.z; {dst}[7] = {prefix}_f1.w;")
        return "\n          ".join(lines)

    # bits == 2
    lines.append(f"const uint32_t {prefix}_row = kv_vec * {packed_w}u;")
    for e in range(ept):
        lines.append(f"{{ uint32_t idx = uint32_t(start_elem + {e}); uint8_t b = {p_upper}[{prefix}_row + (idx >> 2)]; {dst}[{e}] = float((b >> ((idx & 3u) * 2u)) & 0x3u); }}")
    return "\n          ".join(lines)


def _affine_gqa_v2_loop_body(
    head_dim: int,
    k_bits: int,
    v_bits: int,
    group_size: int,
    simds: int,
    slices: int,
    heads_per_simd: int,
    *,
    is_partial: bool,
    exact_tail: bool = False,
) -> str:
    """Multi-simdgroup cooperative zero-spill GQA-shared affine SDPA body (single-pass or Split-K Phase 1).

    Threadgroup layout (`SIMDS * 32` threads):
      - `slice_id = simd_id % SLICES` owns compile-time constant `H` heads in this KV head group.
      - `group_id = simd_id / SLICES` owns contiguous sub-range `group_id` of `GROUPS = SIMDS / SLICES`
        over the partition's KV tokens; all `GROUPS` merge in `threadgroup` SRAM before writing ONE
        global output/partial per `(head, partition)`.
    """
    ept = head_dim // SIMD_SIZE
    n_groups = head_dim // group_size
    if heads_per_simd not in (1, 2, 3, 4):
        raise ValueError(f"heads_per_simd must be in 1..4, got {heads_per_simd}")
    if simds % slices != 0:
        raise ValueError(f"simds ({simds}) must be divisible by slices ({slices})")
    groups = simds // slices
    heads_per_tg = slices * heads_per_simd
    def load(side):
        bits = k_bits if side == "k" else v_bits
        code = f"{side}_code"
        unpack = _unpack_codes_v2_snippet(side, bits, head_dim, ept, code)
        upper = side.upper()
        setup = f"""
        const uint32_t qi = kv_vec * {n_groups}u + uint32_t(grp_idx);
        {side}_sc = float({upper}_scales[qi]);
        {side}_bi = float({upper}_biases[qi]);
        {unpack}
        """
        decl = f"float {side}_sc, {side}_bi, {code}[{ept}];"
        if not exact_tail:
            return decl + setup
        return decl + f"""
        if (tail_part) {{
          {side}_sc = 1.0f;
          {side}_bi = 0.0f;
          const int row = (batch_idx * Hkv + kv_head) * tail_stride + int(kv_vec - kv_base);
          BISTRO_UNROLL
          for (int e = 0; e < {ept}; ++e)
            {code}[e] = float({upper}_tail[row * {head_dim} + start_elem + e]);
        }} else {{
          {setup}
        }}
        """
    k_load, v_load = load("k"), load("v")
    reduce_fn = f"bistro_score_sums4_{heads_per_simd}"

    if not is_partial:
        setup = f"""
    const int Hq = params[0];
    const int Hkv = params[1];
    const int Sq = params[2];
    const int Skv = params[3];
    const int q_offset = params[4];
    const int is_causal = params[5];
    const int window_size = params[6];
    const int kv_stride = params[7];
    const float scale = fparams[0];
    const float sparse_thresh = fparams[1];

    const uint lane_u = thread_index_in_simdgroup;
    const uint simd_u = simdgroup_index_in_threadgroup;
    const int lane_id = int(lane_u);
    const uint slice_id = simd_u % {slices}u;
    const uint group_id = simd_u / {slices}u;

    const int batch_idx = int(threadgroup_position_in_grid.y);
    const int flat = int(threadgroup_position_in_grid.x);
    const int gqa_ratio = Hq / Hkv;
    const int head_tiles = (gqa_ratio + {heads_per_tg} - 1) / {heads_per_tg};

    const int q_pos = flat % Sq;
    const int tmp = flat / Sq;
    const int h_tile = tmp % head_tiles;
    const int kv_head = tmp / head_tiles;
    if (kv_head >= Hkv) return;

    const int kv_head_end = (kv_head + 1) * gqa_ratio;
    const int q_head_base = kv_head * gqa_ratio + h_tile * {heads_per_tg} + int(slice_id) * {heads_per_simd};
    const int start_elem = lane_id * {ept};
    const int grp_idx = start_elem / {group_size};

    const int q_abs = q_offset + q_pos;
    int part_end = is_causal ? metal::min(Skv, q_abs + 1) : Skv;
    int part_start = (window_size > 0) ? metal::max(0, q_abs - window_size + 1) : 0;
    if (part_end < part_start) part_end = part_start;
        """
        empty_return = ""
    else:
        setup = f"""
    const int Hq = params[0];
    const int Hkv = params[1];
    const int Sq = params[2];
    const int Skv = params[3];
    const int q_offset = params[4];
    const int is_causal = params[5];
    const int window_size = params[6];
    const int kv_stride = params[7];
    const int num_chunks = params[8];
    const float scale = fparams[0];
    const float sparse_thresh = fparams[1];

    const uint lane_u = thread_index_in_simdgroup;
    const uint simd_u = simdgroup_index_in_threadgroup;
    const int lane_id = int(lane_u);
    const uint slice_id = simd_u % {slices}u;
    const uint group_id = simd_u / {slices}u;

    const int batch_idx = int(threadgroup_position_in_grid.y);
    const int flat = int(threadgroup_position_in_grid.x);
    const int gqa_ratio = Hq / Hkv;
    const int head_tiles = (gqa_ratio + {heads_per_tg} - 1) / {heads_per_tg};

    const int chunk_idx = flat % num_chunks;
    const int tmp0 = flat / num_chunks;
    const int q_pos = tmp0 % Sq;
    const int tmp1 = tmp0 / Sq;
    const int h_tile = tmp1 % head_tiles;
    const int kv_head = tmp1 / head_tiles;
    if (kv_head >= Hkv) return;

    const int kv_head_end = (kv_head + 1) * gqa_ratio;
    const int q_head_base = kv_head * gqa_ratio + h_tile * {heads_per_tg} + int(slice_id) * {heads_per_simd};
    const int start_elem = lane_id * {ept};
    const int grp_idx = start_elem / {group_size};

    const int q_abs = q_offset + q_pos;
    int kv_hi = is_causal ? metal::min(Skv, q_abs + 1) : Skv;
    int kv_lo = (window_size > 0) ? metal::max(0, q_abs - window_size + 1) : 0;
    if (kv_hi < kv_lo) kv_hi = kv_lo;
    const int active_kv = kv_hi - kv_lo;
    const int p_span = (active_kv + num_chunks - 1) / num_chunks;
    int part_start = kv_lo + chunk_idx * p_span;
    int part_end = metal::min(kv_hi, part_start + p_span);
        """
        if exact_tail:
            setup += """
    const int prefix_parts = params[9];
    const int tail_length = params[10];
    const int tail_stride = params[11];
    const bool tail_part = chunk_idx >= prefix_parts;
    if (tail_part) {
      const int tail_span = (tail_length + num_chunks - prefix_parts - 1) / (num_chunks - prefix_parts);
      part_start = (chunk_idx - prefix_parts) * tail_span;
      part_end = metal::min(part_start + tail_span, tail_length);
    } else {
      const int prefix_span = (Skv + prefix_parts - 1) / prefix_parts;
      part_start = chunk_idx * prefix_span;
      part_end = metal::min(Skv, part_start + prefix_span);
    }
            """
        empty_return = f"""
    if (part_start >= part_end) {{
      if (group_id == 0u) {{
        BISTRO_UNROLL
        for (uint h = 0u; h < {heads_per_simd}u; ++h) {{
          const int qh = q_head_base + int(h);
          if (qh < kv_head_end) {{
            const int ps_base = ((batch_idx * Hq + qh) * Sq + q_pos) * num_chunks + chunk_idx;
            const int po_base = ps_base * {head_dim} + start_elem;
            BISTRO_UNROLL
            for (uint e = 0u; e < {ept}u; ++e) partial_out[po_base + int(e)] = 0.0f;
            if (lane_u == 0u) {{
              partial_max[ps_base] = -INFINITY;
              partial_sum[ps_base] = 0.0f;
            }}
          }}
        }}
      }}
      return;
    }}
        """

    if groups == 1:
        if not is_partial:
            publish = f"""
    BISTRO_UNROLL
    for (uint h = 0u; h < {heads_per_simd}u; ++h) {{
      const int qh = q_head_base + int(h);
      if (qh < kv_head_end) {{
        const float inv_sum = (sum_exp[h] > 0.0f) ? (1.0f / sum_exp[h]) : 0.0f;
        const int out_base = ((batch_idx * Hq + qh) * Sq + q_pos) * {head_dim} + start_elem;
        const float vb = v_bias[h];
        BISTRO_UNROLL
        for (uint e = 0u; e < {ept}u; ++e) {{
          O[out_base + int(e)] = (out_accum[h][e] + vb) * inv_sum;
        }}
      }}
    }}
            """
        else:
            publish = f"""
    BISTRO_UNROLL
    for (uint h = 0u; h < {heads_per_simd}u; ++h) {{
      const int qh = q_head_base + int(h);
      if (qh < kv_head_end) {{
        const int ps_base = ((batch_idx * Hq + qh) * Sq + q_pos) * num_chunks + chunk_idx;
        const int po_base = ps_base * {head_dim} + start_elem;
        const float vb = v_bias[h];
        BISTRO_UNROLL
        for (uint e = 0u; e < {ept}u; ++e) {{
          partial_out[po_base + int(e)] = out_accum[h][e] + vb;
        }}
        if (lane_u == 0u) {{
          partial_max[ps_base] = max_score[h];
          partial_sum[ps_base] = sum_exp[h];
        }}
      }}
    }}
            """
    else:
        if not is_partial:
            store_merged = f"""
        const int qh = q_head_base + int(h);
        if (qh < kv_head_end) {{
          const float inv_sum = (slice_sum > 0.0f) ? (1.0f / slice_sum) : 0.0f;
          const int out_base = ((batch_idx * Hq + qh) * Sq + q_pos) * {head_dim} + start_elem;
          BISTRO_UNROLL
          for (uint e = 0u; e < {ept}u; ++e) {{
            O[out_base + int(e)] = merged[e] * inv_sum;
          }}
        }}
            """
        else:
            store_merged = f"""
        const int qh = q_head_base + int(h);
        if (qh < kv_head_end) {{
          const int ps_base = ((batch_idx * Hq + qh) * Sq + q_pos) * num_chunks + chunk_idx;
          const int po_base = ps_base * {head_dim} + start_elem;
          BISTRO_UNROLL
          for (uint e = 0u; e < {ept}u; ++e) {{
            partial_out[po_base + int(e)] = merged[e];
          }}
          if (lane_u == 0u) {{
            partial_max[ps_base] = slice_max;
            partial_sum[ps_base] = slice_sum;
          }}
        }}
            """
        tg_decls = f"""
    threadgroup float tg_max[{simds * heads_per_simd}];
    threadgroup float tg_sum[{simds * heads_per_simd}];
    threadgroup float tg_out[{simds * head_dim}];
        """
        publish = f"""
    if (lane_u == 0u) {{
      BISTRO_UNROLL
      for (uint h = 0u; h < {heads_per_simd}u; ++h) {{
        tg_max[simd_u * {heads_per_simd}u + h] = max_score[h];
        tg_sum[simd_u * {heads_per_simd}u + h] = sum_exp[h];
      }}
    }}
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    BISTRO_UNROLL
    for (uint h = 0u; h < {heads_per_simd}u; ++h) {{
      const float vb = v_bias[h];
      BISTRO_UNROLL
      for (uint e = 0u; e < {ept}u; ++e) {{
        tg_out[simd_u * {head_dim}u + uint(start_elem) + e] = out_accum[h][e] + vb;
      }}
      metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
      if (group_id == 0u) {{
        float slice_max = -INFINITY;
        BISTRO_UNROLL
        for (uint g = 0u; g < {groups}u; ++g) {{
          const uint s_idx = (g * {slices}u + slice_id) * {heads_per_simd}u + h;
          if (tg_sum[s_idx] > 0.0f) {{
            slice_max = metal::max(slice_max, tg_max[s_idx]);
          }}
        }}
        float slice_sum = 0.0f;
        float merged[{ept}];
        BISTRO_UNROLL
        for (uint e = 0u; e < {ept}u; ++e) merged[e] = 0.0f;
        BISTRO_UNROLL
        for (uint g = 0u; g < {groups}u; ++g) {{
          const uint sg_g = g * {slices}u + slice_id;
          const uint s_idx = sg_g * {heads_per_simd}u + h;
          const float dg = tg_sum[s_idx];
          if (dg > 0.0f) {{
            const float wg = metal::fast::exp2(tg_max[s_idx] - slice_max);
            slice_sum = metal::fma(dg, wg, slice_sum);
            const uint col_off = sg_g * {head_dim}u + uint(start_elem);
            BISTRO_UNROLL
            for (uint e = 0u; e < {ept}u; ++e) {{
              merged[e] = metal::fma(tg_out[col_off + e], wg, merged[e]);
            }}
          }}
        }}
        {store_merged}
      }}
      if (h + 1u < {heads_per_simd}u) {{
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
      }}
    }}
        """

    if groups == 1:
        tg_decls = ""

    return f"""
    {tg_decls}
    {setup}
    {empty_return}

    const float scale_log2e = scale * BISTRO_LOG2E;
    float q_local[{heads_per_simd}][{ept}];
    float q_sum[{heads_per_simd}];
    float max_score[{heads_per_simd}];
    float sum_exp[{heads_per_simd}];
    float v_bias[{heads_per_simd}];
    float out_accum[{heads_per_simd}][{ept}];

    BISTRO_UNROLL
    for (uint h = 0u; h < {heads_per_simd}u; ++h) {{
      max_score[h] = -INFINITY;
      sum_exp[h] = 0.0f;
      v_bias[h] = 0.0f;
      float qs = 0.0f;
      const int qh = q_head_base + int(h);
      if (qh < kv_head_end) {{
        const int q_base = ((batch_idx * Hq + qh) * Sq + q_pos) * {head_dim} + start_elem;
        BISTRO_UNROLL
        for (uint e = 0u; e < {ept}u; ++e) {{
          float qv = Q[q_base + int(e)] * scale_log2e;
          q_local[h][e] = qv;
          qs += qv;
        }}
      }} else {{
        BISTRO_UNROLL
        for (uint e = 0u; e < {ept}u; ++e) q_local[h][e] = 0.0f;
      }}
      q_sum[h] = qs;
      BISTRO_UNROLL
      for (uint e = 0u; e < {ept}u; ++e) out_accum[h][e] = 0.0f;
    }}

    const int part_len = part_end - part_start;
    const int grp_span = (part_len + {groups} - 1) / {groups};
    const int sub_start = part_start + int(group_id) * grp_span;
    const int sub_end = metal::min(part_end, sub_start + grp_span);
    const int main_end = (sub_end > sub_start) ? (sub_start + ((sub_end - sub_start) & ~3)) : sub_start;
    const uint32_t kv_base = uint32_t((batch_idx * Hkv + kv_head) * kv_stride);

    // ── Hot loop: fixed 4-key batches, 100% compile-time unrolled indices (zero stack spill!) ──
    for (int t = sub_start; t < main_end; t += 4) {{
      float score[{heads_per_simd}][4];

      // 1. Load each K vector ONCE and score all H slice heads with zero-dequant algebraic absorption
      BISTRO_UNROLL
      for (uint j = 0u; j < 4u; ++j) {{
        const uint32_t kv_vec = kv_base + uint32_t(t) + j;
        {k_load}
        BISTRO_UNROLL
        for (uint h = 0u; h < {heads_per_simd}u; ++h) {{
          float dot = 0.0f;
          BISTRO_UNROLL
          for (uint e = 0u; e < {ept}u; ++e) dot = metal::fma(q_local[h][e], k_code[e], dot);
          score[h][j] = metal::fma(k_sc, dot, k_bi * q_sum[h]);
        }}
      }}

      // 2. Transposed halving-exchange simdgroup reduction of all H x 4 scores
      {reduce_fn}(score, lane_u);

      // 3. Online softmax in exp2 domain (in-place overwrite of score[h][j] with probabilities)
      BISTRO_UNROLL
      for (uint h = 0u; h < {heads_per_simd}u; ++h) {{
        const float bmax = metal::max(metal::max(score[h][0], score[h][1]), metal::max(score[h][2], score[h][3]));
        const float nmax = metal::max(max_score[h], bmax);
        const float carry = (sum_exp[h] > 0.0f) ? metal::fast::exp2(max_score[h] - nmax) : 0.0f;
        sum_exp[h] *= carry;
        v_bias[h] *= carry;
        BISTRO_UNROLL
        for (uint e = 0u; e < {ept}u; ++e) out_accum[h][e] *= carry;

        float bsum = 0.0f;
        BISTRO_UNROLL
        for (uint j = 0u; j < 4u; ++j) {{
          const float p = metal::fast::exp2(score[h][j] - nmax);
          score[h][j] = p;
          bsum += p;
        }}
        sum_exp[h] += bsum;
        max_score[h] = nmax;
      }}

      // 4. Load active V vectors ONCE across all H slice heads with algebraic bias carry
      BISTRO_UNROLL
      for (uint j = 0u; j < 4u; ++j) {{
        bool active_j = (sparse_thresh <= 0.0f);
        if (!active_j) {{
          BISTRO_UNROLL
          for (uint h = 0u; h < {heads_per_simd}u; ++h) {{
            if (score[h][j] >= sparse_thresh * metal::max(1.0f, sum_exp[h])) active_j = true;
          }}
        }}
        if (active_j) {{
          const uint32_t kv_vec = kv_base + uint32_t(t) + j;
          {v_load}
          BISTRO_UNROLL
          for (uint h = 0u; h < {heads_per_simd}u; ++h) {{
            const float p = score[h][j];
            v_bias[h] = metal::fma(p, v_bi, v_bias[h]);
            const float ws = p * v_sc;
            BISTRO_UNROLL
            for (uint e = 0u; e < {ept}u; ++e) out_accum[h][e] = metal::fma(ws, v_code[e], out_accum[h][e]);
          }}
        }}
      }}
    }}

    // ── Tail loop: remaining 0..3 tokens ──
    for (int t = main_end; t < sub_end; ++t) {{
      const uint32_t kv_vec = kv_base + uint32_t(t);
      {k_load}

      float prob[{heads_per_simd}];
      bool active_t = (sparse_thresh <= 0.0f);
      BISTRO_UNROLL
      for (uint h = 0u; h < {heads_per_simd}u; ++h) {{
        float dot = 0.0f;
        BISTRO_UNROLL
        for (uint e = 0u; e < {ept}u; ++e) dot = metal::fma(q_local[h][e], k_code[e], dot);
        const float sc = metal::simd_sum(metal::fma(k_sc, dot, k_bi * q_sum[h]));
        const float nmax = metal::max(max_score[h], sc);
        const float carry = (sum_exp[h] > 0.0f) ? metal::fast::exp2(max_score[h] - nmax) : 0.0f;
        sum_exp[h] *= carry;
        v_bias[h] *= carry;
        BISTRO_UNROLL
        for (uint e = 0u; e < {ept}u; ++e) out_accum[h][e] *= carry;
        const float p = metal::fast::exp2(sc - nmax);
        sum_exp[h] += p;
        max_score[h] = nmax;
        prob[h] = p;
        if (sparse_thresh > 0.0f && p >= sparse_thresh * metal::max(1.0f, sum_exp[h])) active_t = true;
      }}
      if (active_t) {{
        {v_load}
        BISTRO_UNROLL
        for (uint h = 0u; h < {heads_per_simd}u; ++h) {{
          const float p = prob[h];
          v_bias[h] = metal::fma(p, v_bi, v_bias[h]);
          const float ws = p * v_sc;
          BISTRO_UNROLL
          for (uint e = 0u; e < {ept}u; ++e) out_accum[h][e] = metal::fma(ws, v_code[e], out_accum[h][e]);
        }}
      }}
    }}

    {publish}
    """


def affine_gqa_v2_single_body(
    head_dim: int,
    k_bits: int,
    v_bits: int,
    group_size: int,
    heads_per_simd: int,
    simds: int = 4,
    slices: int = 1,
) -> tuple[str, str]:
    """Return `(header, body)` for single-pass cooperative multi-simdgroup GQA affine SDPA v2.

    Grid: threadgroups `(Hkv * head_tiles * Sq, B, 1)`, threadgroup `(simds * 32, 1, 1)`.
    """
    if not can_use_affine_gqa_v2(head_dim, k_bits, v_bits, group_size):
        raise ValueError(f"affine_gqa_v2 unsupported for D={head_dim}, k={k_bits}, v={v_bits}, g={group_size}")
    return _GQA_V2_HEADER, _affine_gqa_v2_loop_body(
        head_dim, k_bits, v_bits, group_size, int(simds), int(slices), int(heads_per_simd), is_partial=False
    )


def affine_gqa_v2_partial_body(
    head_dim: int,
    k_bits: int,
    v_bits: int,
    group_size: int,
    heads_per_simd: int,
    simds: int = 4,
    slices: int = 1,
    *,
    exact_tail: bool = False,
) -> tuple[str, str]:
    """Return `(header, body)` for Split-K Phase 1 cooperative multi-simdgroup GQA affine SDPA v2.

    Grid: threadgroups `(Hkv * head_tiles * Sq * num_chunks, B, 1)`, threadgroup `(simds * 32, 1, 1)`.
    Pairs with `splitk_reduce_exp2_body(head_dim)` for Phase 2 (exp2 domain).
    """
    if not can_use_affine_gqa_v2(head_dim, k_bits, v_bits, group_size):
        raise ValueError(f"affine_gqa_v2 unsupported for D={head_dim}, k={k_bits}, v={v_bits}, g={group_size}")
    return _GQA_V2_HEADER, _affine_gqa_v2_loop_body(
        head_dim, k_bits, v_bits, group_size, int(simds), int(slices), int(heads_per_simd), is_partial=True,
        exact_tail=exact_tail,
    )


def splitk_reduce_exp2_body(head_dim: int) -> tuple[str, str]:
    """Fast exp2-domain Split-K Phase 2 reduction (cooperative 32-lane weights in SRAM, <= 64 chunks).

    Inputs:
      partial_out: float32 [B, Hq, Sq, num_chunks, D]
      partial_max: float32 [B, Hq, Sq, num_chunks]  (log2 domain)
      partial_sum: float32 [B, Hq, Sq, num_chunks]
      rparams: int32 [3] = {Hq, Sq, num_chunks}
    Outputs:
      O: float32 [B, Hq, Sq, D]
    Grid: threadgroups `(Hq * Sq, B, 1)`, threadgroup `(32, 1, 1)`.
    """
    ept = _elems_per_thread(head_dim)
    body = f"""
    threadgroup float w_buf[64];

    const int Hq = rparams[0];
    const int Sq = rparams[1];
    const int num_chunks = rparams[2];

    const uint lane_u = thread_index_in_simdgroup;
    const int lane_id = int(lane_u);
    const int batch_idx = int(threadgroup_position_in_grid.y);
    const int flat_qh = int(threadgroup_position_in_grid.x);
    const int q_head = flat_qh / Sq;
    const int q_pos = flat_qh % Sq;
    if (q_head >= Hq) return;

    const int start_elem = lane_id * {ept};
    const int ps_base = ((batch_idx * Hq + q_head) * Sq + q_pos) * num_chunks;
    const int po_base = ps_base * {head_dim};

    float lmax = -INFINITY;
    for (int c = lane_id; c < num_chunks; c += 32) {{
      if (partial_sum[ps_base + c] > 0.0f) {{
        lmax = metal::max(lmax, partial_max[ps_base + c]);
      }}
    }}
    const float global_max = metal::simd_max(lmax);

    float lsum = 0.0f;
    for (int c = lane_id; c < num_chunks; c += 32) {{
      const float ps = partial_sum[ps_base + c];
      float w = 0.0f;
      if (ps > 0.0f) {{
        w = metal::fast::exp2(partial_max[ps_base + c] - global_max);
        lsum = metal::fma(ps, w, lsum);
      }}
      w_buf[c] = w;
    }}
    const float total_sum = metal::simd_sum(lsum);
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    float combined[{ept}];
    BISTRO_UNROLL
    for (uint e = 0u; e < {ept}u; ++e) combined[e] = 0.0f;

    if (total_sum > 0.0f) {{
      for (int c = 0; c < num_chunks; ++c) {{
        const float w = w_buf[c];
        if (w > 0.0f) {{
          const int chunk_out = po_base + c * {head_dim} + start_elem;
          BISTRO_UNROLL
          for (uint e = 0u; e < {ept}u; ++e) {{
            if (start_elem + int(e) < {head_dim}) {{
              combined[e] = metal::fma(partial_out[chunk_out + int(e)], w, combined[e]);
            }}
          }}
        }}
      }}
    }}

    const float inv_sum = (total_sum > 0.0f) ? (1.0f / total_sum) : 0.0f;
    const int out_base = ((batch_idx * Hq + q_head) * Sq + q_pos) * {head_dim} + start_elem;
    BISTRO_UNROLL
    for (uint e = 0u; e < {ept}u; ++e) {{
      if (start_elem + int(e) < {head_dim}) {{
        O[out_base + int(e)] = combined[e] * inv_sum;
      }}
    }}
    """
    return _GQA_V2_HEADER, body


def affine_dequant_fp16_body(
    head_dim: int,
    bits: int,
    group_size: int,
    *,
    out_dtype: str = "float16",
) -> tuple[str, str]:
    """1-launch coalesced Metal dequantization kernel (`uint8` packed affine -> contiguous `half` or `bfloat`).

    Used by the fused-format prefill fork to materialize one ephemeral layer of FP16/BF16 K/V at
    memory-bandwidth speed (~0.07 ms/layer at 4K) before calling hardware-tiled Flash SDPA.
    Direct `bfloat` output avoids an extra full-tensor FP16->BF16 allocation & copy on BF16 models.

    Inputs:
      packed: uint8 [B, Hkv, kv_stride, packed_w]
      scales: half [B, Hkv, kv_stride, n_groups]
      biases: half [B, Hkv, kv_stride, n_groups]
      dparams: int32 [4] = {B_Hkv, kv_stride, t_start, t_len}
    Outputs:
      out: half (or bfloat) [B, Hkv, t_len, D]
    Grid: threadgroups `(ceil(B_Hkv * t_len / 4), 1, 1)`, threadgroup `(128, 1, 1)`.
    """
    if not can_use_affine_dequant_fp16(head_dim, bits, group_size):
        raise ValueError(f"affine_dequant_fp16 unsupported for D={head_dim}, bits={bits}, g={group_size}")
    if out_dtype not in ("float16", "bfloat16"):
        raise ValueError(f"affine_dequant_fp16 unsupported out_dtype={out_dtype!r}")
    ept = head_dim // SIMD_SIZE
    n_groups = head_dim // group_size
    unpack_code = _unpack_codes_v2_snippet("x", bits, head_dim, ept, "c_val", q_buf="packed")

    st_s = "bfloat" if out_dtype == "bfloat16" else "half"
    st_2 = f"{st_s}2"
    st_4 = f"{st_s}4"

    if ept == 1:
        store_lines = f"out[out_off] = {st_s}(metal::fma(c_val[0], sc, bi));"
    elif ept == 2:
        store_lines = (
            f"*(device {st_2}*)(out + out_off) = "
            f"{st_2}({st_s}(metal::fma(c_val[0], sc, bi)), {st_s}(metal::fma(c_val[1], sc, bi)));"
        )
    elif ept == 4:
        store_lines = (
            f"*(device {st_4}*)(out + out_off) = {st_4}("
            f"{st_s}(metal::fma(c_val[0], sc, bi)), {st_s}(metal::fma(c_val[1], sc, bi)), "
            f"{st_s}(metal::fma(c_val[2], sc, bi)), {st_s}(metal::fma(c_val[3], sc, bi)));"
        )
    else:  # ept == 8
        store_lines = (
            f"*(device {st_4}*)(out + out_off) = {st_4}("
            f"{st_s}(metal::fma(c_val[0], sc, bi)), {st_s}(metal::fma(c_val[1], sc, bi)), "
            f"{st_s}(metal::fma(c_val[2], sc, bi)), {st_s}(metal::fma(c_val[3], sc, bi)));\n"
            f"    *(device {st_4}*)(out + out_off + 4u) = {st_4}("
            f"{st_s}(metal::fma(c_val[4], sc, bi)), {st_s}(metal::fma(c_val[5], sc, bi)), "
            f"{st_s}(metal::fma(c_val[6], sc, bi)), {st_s}(metal::fma(c_val[7], sc, bi)));"
        )

    body = f"""
    const uint b_hkv = uint(dparams[0]);
    const uint kv_stride = uint(dparams[1]);
    const uint t_start = uint(dparams[2]);
    const uint t_len = uint(dparams[3]);
    const uint total_vecs = b_hkv * t_len;

    const uint vec_idx = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
    if (vec_idx >= total_vecs) return;

    const uint lane_u = thread_index_in_simdgroup;
    const uint bh = vec_idx / t_len;
    const uint t_rel = vec_idx % t_len;
    const uint kv_vec = bh * kv_stride + t_start + t_rel;
    const int start_elem = int(lane_u * {ept}u);
    const uint grp_idx = uint(start_elem) / {group_size}u;

    const uint s_idx = kv_vec * {n_groups}u + grp_idx;
    const float sc = float(scales[s_idx]);
    const float bi = float(biases[s_idx]);

    float c_val[{ept}];
    {unpack_code}

    const uint out_off = vec_idx * {head_dim}u + uint(start_elem);
    {store_lines}
    """
    return _GQA_V2_HEADER, body


# ─────────────────────────────────────────────────────────────────────────────
# 2. PolarQuant Encode + Fused PolarQuant SDPA (4-bit packed & 5-bit, sym/asym)
# ─────────────────────────────────────────────────────────────────────────────

def _check_polar_dim(head_dim: int) -> tuple[int, int, list[int]]:
    if head_dim < 32 or head_dim > 256 or (head_dim & (head_dim - 1)) != 0:
        raise ValueError(f"PolarQuant requires power-of-2 head_dim in [32, 256], got {head_dim}")
    n_levels = int(math.log2(head_dim))
    offsets = []
    off = 0
    d = head_dim
    while d > 1:
        offsets.append(off)
        off += d // 2
        d //= 2
    return n_levels, head_dim // SIMD_SIZE, offsets


def _polar_decode_helper(head_dim: int, bits: int, packed_4bit: bool) -> str:
    n_levels, ept, offsets = _check_polar_dim(head_dim)
    k = int(math.log2(ept))  # 0 for D=32, 1 for D=64, 2 for D=128, 3 for D=256
    n_bins = 1 << bits
    bin_width = (2.0 * math.pi) / float(n_bins)
    off_csv = ", ".join(str(x) for x in offsets)

    if packed_4bit:
        fetch_angle = (
            "inline float bistro_read_polar_angle(device const uint8_t* ang, int pos) {\n"
            "  uint8_t b = ang[pos >> 1];\n"
            "  uint8_t bin = (pos & 1) ? ((b >> 4) & 0xFu) : (b & 0xFu);\n"
            f"  return (float(bin) + 0.5f) * {bin_width:.9g}f - BISTRO_PI;\n"
            "}\n"
        )
    else:
        fetch_angle = (
            "inline float bistro_read_polar_angle(device const uint8_t* ang, int pos) {\n"
            "  uint8_t bin = ang[pos];\n"
            f"  return (float(bin) + 0.5f) * {bin_width:.9g}f - BISTRO_PI;\n"
            "}\n"
        )

    # Top-down decode from root level (n_levels - 1) down to level k (giving 1 radius per lane),
    # then expand bottom k levels into ept = 2^k leaf values in `out[ept]`.
    expand_lines = []
    if k == 0:
        expand_lines.append("  out[0] = radius;")
    else:
        expand_lines.append(f"  float cur[{ept}];")
        expand_lines.append("  cur[0] = radius;")
        for step in range(k):
            lvl = k - 1 - step
            n_in = 1 << step
            expand_lines.append(f"  for (int i = {n_in - 1}; i >= 0; --i) {{")
            expand_lines.append(f"    int pair_idx = (lane_id << {step}) + i;")
            expand_lines.append(f"    float th = bistro_read_polar_angle(ang, POLAR_OFF[{lvl}] + pair_idx);")
            expand_lines.append("    float r = cur[i];")
            expand_lines.append("    cur[2 * i] = r * metal::cos(th);")
            expand_lines.append("    cur[2 * i + 1] = r * metal::sin(th);")
            expand_lines.append("  }")
        for e in range(ept):
            expand_lines.append(f"  out[{e}] = cur[{e}];")
    expand_code = "\n".join(expand_lines)

    return (
        _COMMON_HEADER
        + f"constant constexpr int POLAR_OFF[{n_levels}] = {{{off_csv}}};\n"
        + fetch_angle
        + f"""
inline void bistro_decode_polar(device const uint8_t* ang, float norm, int lane_id, thread float* out) {{
  float radius = norm;
  for (int L = {n_levels - 1}; L >= {k}; --L) {{
    int out_idx = lane_id >> (L - {k});
    int pair_idx = out_idx >> 1;
    int child_side = out_idx & 1;
    float th = bistro_read_polar_angle(ang, POLAR_OFF[L] + pair_idx);
    radius = child_side ? (radius * metal::sin(th)) : (radius * metal::cos(th));
  }}
{expand_code}
}}
"""
    )


def polar_encode_body(head_dim: int, bits: int, packed_4bit: bool) -> tuple[str, str]:
    """Return `(header, body)` for PolarQuant encode kernel.

    Inputs:
      inp: float32 [N, D]
      eparams: int32 [1] = {N}
    Outputs:
      angles_out: uint8 [N, angle_bytes]  (angle_bytes = D//2 if packed_4bit else D-1)
      norms_out: float32 [N]
    Grid: threads (N, 1, 1), threadgroup (min(N, 64), 1, 1).
    """
    _check_polar_dim(head_dim)
    n_angles = head_dim - 1
    angle_bytes = (head_dim // 2) if packed_4bit else n_angles
    n_bins = 1 << bits
    bin_width = (2.0 * math.pi) / float(n_bins)

    if packed_4bit:
        pack_finish = f"""
    for (int i = 0; i < {angle_bytes}; ++i) {{
      uint8_t lo = tmp_ang[2 * i];
      uint8_t hi = (2 * i + 1 < {n_angles}) ? tmp_ang[2 * i + 1] : 0u;
      angles_out[tid * {angle_bytes} + i] = uint8_t((lo & 0xFu) | ((hi & 0xFu) << 4));
    }}
        """
    else:
        pack_finish = f"""
    for (int i = 0; i < {n_angles}; ++i) {{
      angles_out[tid * {n_angles} + i] = tmp_ang[i];
    }}
        """

    body = f"""
    const int N = eparams[0];
    const int tid = int(thread_position_in_grid.x);
    if (tid >= N) return;

    device const float* vec = inp + tid * {head_dim};
    float rad_a[{head_dim}];
    float rad_b[{head_dim // 2}];
    uint8_t tmp_ang[{n_angles}];

    for (int i = 0; i < {head_dim}; ++i) rad_a[i] = vec[i];

    int angle_off = 0;
    int cur_dim = {head_dim};
    bool use_a = true;
    while (cur_dim > 1) {{
      int n_pairs = cur_dim >> 1;
      for (int p = 0; p < n_pairs; ++p) {{
        float x0 = use_a ? rad_a[2 * p] : rad_b[2 * p];
        float x1 = use_a ? rad_a[2 * p + 1] : rad_b[2 * p + 1];
        float r = metal::sqrt(metal::fma(x0, x0, x1 * x1));
        float th = metal::atan2(x1, x0);
        int bin = int(metal::floor((th + BISTRO_PI) / {bin_width:.9g}f));
        bin = metal::clamp(bin, 0, {n_bins - 1});
        tmp_ang[angle_off + p] = uint8_t(bin);
        if (use_a) rad_b[p] = r; else rad_a[p] = r;
      }}
      angle_off += n_pairs;
      cur_dim = n_pairs;
      use_a = !use_a;
    }}

    norms_out[tid] = use_a ? rad_a[0] : rad_b[0];
    {pack_finish}
    """
    return _COMMON_HEADER, body


def polar_sdpa_single_body(
    head_dim: int,
    bits: int,
    packed_4bit: bool,
    k_mode: str = "polar",
    k_group_size: int = 32,
) -> tuple[str, str]:
    """Return `(header, body)` for single-pass fused PolarQuant SDPA.

    `k_mode`:
      - `"polar"`: K is also PolarQuant (`K_q` = angles, `K_aux` = norms [float32], `K_bias` unused dummy)
      - `"int8"`:  K is affine int8 (`K_q` = uint8 [D], `K_aux` = half scales, `K_bias` = half biases)
      - `"fp16"`:  K is fp16 (`K_q` = half [D], `K_aux`/`K_bias` unused dummy)
    V is always PolarQuant (`V_angles`, `V_norms`).
    """
    _, ept, _ = _check_polar_dim(head_dim)
    header = _polar_decode_helper(head_dim, bits, packed_4bit)
    angle_bytes = (head_dim // 2) if packed_4bit else (head_dim - 1)

    if k_mode == "polar":
        k_load = f"bistro_decode_polar(K_q + kv_vec * {angle_bytes}, K_aux[kv_vec], lane_id, k_val);"
    elif k_mode == "int8":
        n_groups = (head_dim + k_group_size - 1) // k_group_size
        k_load = (
            f"const int k_q_off = kv_vec * {head_dim}; const int k_s_off = kv_vec * {n_groups};\n"
            f"        for (int e = 0; e < {ept}; ++e) {{ int idx = start_elem + e; int g = idx / {k_group_size};\n"
            f"          k_val[e] = metal::fma(float(K_q[k_q_off + idx]), float(K_aux[k_s_off + g]), float(K_bias[k_s_off + g])); }}"
        )
    elif k_mode == "fp16":
        k_load = (
            f"const int k_off = kv_vec * {head_dim};\n"
            f"        for (int e = 0; e < {ept}; ++e) k_val[e] = float(K_q[k_off + start_elem + e]);"
        )
    else:
        raise ValueError(f"Unsupported polar k_mode: {k_mode}")

    body = f"""
    const int Hq = params[0];
    const int Hkv = params[1];
    const int Sq = params[2];
    const int Skv = params[3];
    const int q_offset = params[4];
    const int is_causal = params[5];
    const int window_size = params[6];
    const int kv_stride = params[7];
    const float scale = fparams[0];
    const float sparse_thresh = fparams[1];

    const int lane_id = int(thread_index_in_simdgroup);
    const int batch_idx = int(threadgroup_position_in_grid.y);
    const int flat_qh = int(threadgroup_position_in_grid.x);
    const int q_head = flat_qh / Sq;
    const int q_pos = flat_qh % Sq;
    if (q_head >= Hq) return;

    const int gqa_ratio = Hq / Hkv;
    const int kv_head = q_head / gqa_ratio;
    const int start_elem = lane_id * {ept};

    const int q_base = ((batch_idx * Hq + q_head) * Sq + q_pos) * {head_dim};
    float q_local[{ept}];
    for (int e = 0; e < {ept}; ++e) q_local[e] = Q[q_base + start_elem + e] * scale;

    const int q_abs = q_offset + q_pos;
    int kv_hi = is_causal ? metal::min(Skv, q_abs + 1) : Skv;
    int kv_lo = (window_size > 0) ? metal::max(0, q_abs - window_size + 1) : 0;
    if (kv_hi < kv_lo) kv_hi = kv_lo;

    float max_score = -INFINITY;
    float sum_exp = 0.0f;
    float out_accum[{ept}];
    for (int e = 0; e < {ept}; ++e) out_accum[e] = 0.0f;

    const int kv_base = (batch_idx * Hkv + kv_head) * kv_stride;

    for (int block_start = kv_lo; block_start < kv_hi; block_start += BISTRO_BN) {{
      const int block_len = metal::min(BISTRO_BN, kv_hi - block_start);

      float scores[BISTRO_BN];
      for (int bn = 0; bn < block_len; ++bn) {{
        const int kv_vec = kv_base + block_start + bn;
        float k_val[{ept}];
        {k_load}
        float dot = 0.0f;
        for (int e = 0; e < {ept}; ++e) dot = metal::fma(q_local[e], k_val[e], dot);
        scores[bn] = metal::simd_sum(dot);
      }}

      float block_max = -INFINITY;
      for (int bn = 0; bn < block_len; ++bn) block_max = metal::max(block_max, scores[bn]);
      float new_max = metal::max(max_score, block_max);
      float correction = (max_score == -INFINITY) ? 0.0f : metal::exp(max_score - new_max);
      sum_exp *= correction;
      for (int e = 0; e < {ept}; ++e) out_accum[e] *= correction;

      float block_sum = 0.0f;
      float exp_scores[BISTRO_BN];
      for (int bn = 0; bn < block_len; ++bn) {{
        float es = metal::exp(scores[bn] - new_max);
        exp_scores[bn] = es;
        block_sum += es;
      }}
      sum_exp += block_sum;
      max_score = new_max;

      const float gate = sparse_thresh * metal::max(1.0f, sum_exp);
      for (int bn = 0; bn < block_len; ++bn) {{
        float w = exp_scores[bn];
        if (sparse_thresh > 0.0f && w < gate) continue;
        const int kv_vec = kv_base + block_start + bn;
        float v_val[{ept}];
        bistro_decode_polar(V_angles + kv_vec * {angle_bytes}, V_norms[kv_vec], lane_id, v_val);
        for (int e = 0; e < {ept}; ++e) out_accum[e] = metal::fma(w, v_val[e], out_accum[e]);
      }}
    }}

    const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    for (int e = 0; e < {ept}; ++e) O[q_base + start_elem + e] = out_accum[e] * inv_sum;
    """
    return header, body


def polar_sdpa_partial_body(
    head_dim: int,
    bits: int,
    packed_4bit: bool,
    k_mode: str = "polar",
    k_group_size: int = 32,
) -> tuple[str, str]:
    """Return `(header, body)` for Split-K Phase 1 fused PolarQuant SDPA."""
    _, ept, _ = _check_polar_dim(head_dim)
    header = _polar_decode_helper(head_dim, bits, packed_4bit)
    angle_bytes = (head_dim // 2) if packed_4bit else (head_dim - 1)

    if k_mode == "polar":
        k_load = f"bistro_decode_polar(K_q + kv_vec * {angle_bytes}, K_aux[kv_vec], lane_id, k_val);"
    elif k_mode == "int8":
        n_groups = (head_dim + k_group_size - 1) // k_group_size
        k_load = (
            f"const int k_q_off = kv_vec * {head_dim}; const int k_s_off = kv_vec * {n_groups};\n"
            f"        for (int e = 0; e < {ept}; ++e) {{ int idx = start_elem + e; int g = idx / {k_group_size};\n"
            f"          k_val[e] = metal::fma(float(K_q[k_q_off + idx]), float(K_aux[k_s_off + g]), float(K_bias[k_s_off + g])); }}"
        )
    else:
        k_load = (
            f"const int k_off = kv_vec * {head_dim};\n"
            f"        for (int e = 0; e < {ept}; ++e) k_val[e] = float(K_q[k_off + start_elem + e]);"
        )

    body = f"""
    const int Hq = params[0];
    const int Hkv = params[1];
    const int Sq = params[2];
    const int Skv = params[3];
    const int q_offset = params[4];
    const int is_causal = params[5];
    const int window_size = params[6];
    const int kv_stride = params[7];
    const int num_chunks = params[8];
    const int chunk_size = params[9];
    const float scale = fparams[0];
    const float sparse_thresh = fparams[1];

    const int lane_id = int(thread_index_in_simdgroup);
    const int batch_idx = int(threadgroup_position_in_grid.y);
    const int flat_idx = int(threadgroup_position_in_grid.x);
    const int chunk_idx = flat_idx % num_chunks;
    const int flat_qh = flat_idx / num_chunks;
    const int q_head = flat_qh / Sq;
    const int q_pos = flat_qh % Sq;
    if (q_head >= Hq) return;

    const int gqa_ratio = Hq / Hkv;
    const int kv_head = q_head / gqa_ratio;
    const int start_elem = lane_id * {ept};

    const int q_abs = q_offset + q_pos;
    int kv_hi = is_causal ? metal::min(Skv, q_abs + 1) : Skv;
    int kv_lo = (window_size > 0) ? metal::max(0, q_abs - window_size + 1) : 0;
    int chunk_start = metal::max(kv_lo, chunk_idx * chunk_size);
    int chunk_end = metal::min(kv_hi, (chunk_idx + 1) * chunk_size);

    const int po_base = (((batch_idx * Hq + q_head) * Sq + q_pos) * num_chunks + chunk_idx) * {head_dim};
    const int ps_base = ((batch_idx * Hq + q_head) * Sq + q_pos) * num_chunks + chunk_idx;

    if (chunk_start >= chunk_end) {{
      for (int e = 0; e < {ept}; ++e) partial_out[po_base + start_elem + e] = 0.0f;
      if (lane_id == 0) {{
        partial_max[ps_base] = -INFINITY;
        partial_sum[ps_base] = 0.0f;
      }}
      return;
    }}

    const int q_base = ((batch_idx * Hq + q_head) * Sq + q_pos) * {head_dim};
    float q_local[{ept}];
    for (int e = 0; e < {ept}; ++e) q_local[e] = Q[q_base + start_elem + e] * scale;

    float max_score = -INFINITY;
    float sum_exp = 0.0f;
    float out_accum[{ept}];
    for (int e = 0; e < {ept}; ++e) out_accum[e] = 0.0f;

    const int kv_base = (batch_idx * Hkv + kv_head) * kv_stride;

    for (int block_start = chunk_start; block_start < chunk_end; block_start += BISTRO_BN) {{
      const int block_len = metal::min(BISTRO_BN, chunk_end - block_start);

      float scores[BISTRO_BN];
      for (int bn = 0; bn < block_len; ++bn) {{
        const int kv_vec = kv_base + block_start + bn;
        float k_val[{ept}];
        {k_load}
        float dot = 0.0f;
        for (int e = 0; e < {ept}; ++e) dot = metal::fma(q_local[e], k_val[e], dot);
        scores[bn] = metal::simd_sum(dot);
      }}

      float block_max = -INFINITY;
      for (int bn = 0; bn < block_len; ++bn) block_max = metal::max(block_max, scores[bn]);
      float new_max = metal::max(max_score, block_max);
      float correction = (max_score == -INFINITY) ? 0.0f : metal::exp(max_score - new_max);
      sum_exp *= correction;
      for (int e = 0; e < {ept}; ++e) out_accum[e] *= correction;

      float block_sum = 0.0f;
      float exp_scores[BISTRO_BN];
      for (int bn = 0; bn < block_len; ++bn) {{
        float es = metal::exp(scores[bn] - new_max);
        exp_scores[bn] = es;
        block_sum += es;
      }}
      sum_exp += block_sum;
      max_score = new_max;

      const float gate = sparse_thresh * metal::max(1.0f, sum_exp);
      for (int bn = 0; bn < block_len; ++bn) {{
        float w = exp_scores[bn];
        if (sparse_thresh > 0.0f && w < gate) continue;
        const int kv_vec = kv_base + block_start + bn;
        float v_val[{ept}];
        bistro_decode_polar(V_angles + kv_vec * {angle_bytes}, V_norms[kv_vec], lane_id, v_val);
        for (int e = 0; e < {ept}; ++e) out_accum[e] = metal::fma(w, v_val[e], out_accum[e]);
      }}
    }}

    for (int e = 0; e < {ept}; ++e) partial_out[po_base + start_elem + e] = out_accum[e];
    if (lane_id == 0) {{
      partial_max[ps_base] = max_score;
      partial_sum[ps_base] = sum_exp;
    }}
    """
    return header, body


# ─────────────────────────────────────────────────────────────────────────────
# 3. Fused QJL 1-bit Key Sketch (XNOR + popcount) + Packed Int4 V SDPA
# ─────────────────────────────────────────────────────────────────────────────

def qjl_sdpa_single_body(head_dim: int, v_group_size: int = 32) -> tuple[str, str]:
    """Return `(header, body)` for single-pass fused QJL SDPA (XNOR+popcount K + int4 V).

    Inputs:
      Q_sk: int32 [B, Hq, Sq, sketch_words]  (reinterpreted as uint32 bits)
      Q_norms: float32 [B, Hq, Sq]
      K_sk: int32 [B, Hkv, Skv, sketch_words]
      K_norms: float32 [B, Hkv, Skv]
      V_q: uint8 [B, Hkv, Skv, D//2]
      V_scales: half [B, Hkv, Skv, n_groups_v]
      V_biases: half [B, Hkv, Skv, n_groups_v]
      params: int32 [10] = {Hq, Hkv, Sq, Skv, q_offset, is_causal, window_size, kv_stride, sketch_dim, sketch_words}
      fparams: float32 [2] = {attn_scale, sparse_v_thresh}
    Outputs:
      O: float32 [B, Hq, Sq, D]
    """
    ept = _elems_per_thread(head_dim)
    v_load = _dequant_load_snippet("v", 4, head_dim, v_group_size, ept, "v_val")

    body = f"""
    const int Hq = params[0];
    const int Hkv = params[1];
    const int Sq = params[2];
    const int Skv = params[3];
    const int q_offset = params[4];
    const int is_causal = params[5];
    const int window_size = params[6];
    const int kv_stride = params[7];
    const int m = params[8];
    const int sw = params[9];
    const float scale = fparams[0];
    const float sparse_thresh = fparams[1];

    const int lane_id = int(thread_index_in_simdgroup);
    const int batch_idx = int(threadgroup_position_in_grid.y);
    const int flat_qh = int(threadgroup_position_in_grid.x);
    const int q_head = flat_qh / Sq;
    const int q_pos = flat_qh % Sq;
    if (q_head >= Hq) return;

    const int gqa_ratio = Hq / Hkv;
    const int kv_head = q_head / gqa_ratio;
    const int start_elem = lane_id * {ept};

    const int q_flat = (batch_idx * Hq + q_head) * Sq + q_pos;
    const int q_sk_base = q_flat * sw;
    const int wpt = (sw + BISTRO_SIMD - 1) / BISTRO_SIMD;
    uint32_t q_sk[24];
    for (int t = 0; t < wpt; ++t) {{
      int w = lane_id + t * BISTRO_SIMD;
      q_sk[t] = (w < sw) ? as_type<uint32_t>(Q_sk[q_sk_base + w]) : 0u;
    }}
    const float q_norm = Q_norms[q_flat];
    const float inv_m = 1.0f / float(m);

    const int q_abs = q_offset + q_pos;
    int kv_hi = is_causal ? metal::min(Skv, q_abs + 1) : Skv;
    int kv_lo = (window_size > 0) ? metal::max(0, q_abs - window_size + 1) : 0;
    if (kv_hi < kv_lo) kv_hi = kv_lo;

    float max_score = -INFINITY;
    float sum_exp = 0.0f;
    float out_accum[{ept}];
    for (int e = 0; e < {ept}; ++e) out_accum[e] = 0.0f;

    const int kv_base = (batch_idx * Hkv + kv_head) * kv_stride;

    for (int block_start = kv_lo; block_start < kv_hi; block_start += BISTRO_BN) {{
      const int block_len = metal::min(BISTRO_BN, kv_hi - block_start);

      float scores[BISTRO_BN];
      for (int bn = 0; bn < block_len; ++bn) {{
        const int kv_vec = kv_base + block_start + bn;
        const int k_sk_base = kv_vec * sw;
        int local_match = 0;
        for (int t = 0; t < wpt; ++t) {{
          int w = lane_id + t * BISTRO_SIMD;
          if (w < sw) {{
            uint32_t kw = as_type<uint32_t>(K_sk[k_sk_base + w]);
            local_match += int(metal::popcount(~(q_sk[t] ^ kw)));
          }}
        }}
        int total_match = metal::simd_sum(local_match);
        float k_norm = K_norms[kv_vec];
        scores[bn] = (q_norm * k_norm * inv_m) * float(2 * total_match - m) * scale;
      }}

      float block_max = -INFINITY;
      for (int bn = 0; bn < block_len; ++bn) block_max = metal::max(block_max, scores[bn]);
      float new_max = metal::max(max_score, block_max);
      float correction = (max_score == -INFINITY) ? 0.0f : metal::exp(max_score - new_max);
      sum_exp *= correction;
      for (int e = 0; e < {ept}; ++e) out_accum[e] *= correction;

      float block_sum = 0.0f;
      float exp_scores[BISTRO_BN];
      for (int bn = 0; bn < block_len; ++bn) {{
        float es = metal::exp(scores[bn] - new_max);
        exp_scores[bn] = es;
        block_sum += es;
      }}
      sum_exp += block_sum;
      max_score = new_max;

      const float gate = sparse_thresh * metal::max(1.0f, sum_exp);
      for (int bn = 0; bn < block_len; ++bn) {{
        float w = exp_scores[bn];
        if (sparse_thresh > 0.0f && w < gate) continue;
        const int kv_vec = kv_base + block_start + bn;
        float v_val[{ept}];
        {v_load}
        for (int e = 0; e < {ept}; ++e) out_accum[e] = metal::fma(w, v_val[e], out_accum[e]);
      }}
    }}

    const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    const int out_base = q_flat * {head_dim};
    for (int e = 0; e < {ept}; ++e) {{
      int idx = start_elem + e;
      if (idx < {head_dim}) O[out_base + idx] = out_accum[e] * inv_sum;
    }}
    """
    return _COMMON_HEADER, body


def qjl_sdpa_partial_body(head_dim: int, v_group_size: int = 32) -> tuple[str, str]:
    """Return `(header, body)` for Split-K Phase 1 fused QJL SDPA."""
    ept = _elems_per_thread(head_dim)
    v_load = _dequant_load_snippet("v", 4, head_dim, v_group_size, ept, "v_val")

    body = f"""
    const int Hq = params[0];
    const int Hkv = params[1];
    const int Sq = params[2];
    const int Skv = params[3];
    const int q_offset = params[4];
    const int is_causal = params[5];
    const int window_size = params[6];
    const int kv_stride = params[7];
    const int m = params[8];
    const int sw = params[9];
    const int num_chunks = params[10];
    const int chunk_size = params[11];
    const float scale = fparams[0];
    const float sparse_thresh = fparams[1];

    const int lane_id = int(thread_index_in_simdgroup);
    const int batch_idx = int(threadgroup_position_in_grid.y);
    const int flat_idx = int(threadgroup_position_in_grid.x);
    const int chunk_idx = flat_idx % num_chunks;
    const int flat_qh = flat_idx / num_chunks;
    const int q_head = flat_qh / Sq;
    const int q_pos = flat_qh % Sq;
    if (q_head >= Hq) return;

    const int gqa_ratio = Hq / Hkv;
    const int kv_head = q_head / gqa_ratio;
    const int start_elem = lane_id * {ept};

    const int q_abs = q_offset + q_pos;
    int kv_hi = is_causal ? metal::min(Skv, q_abs + 1) : Skv;
    int kv_lo = (window_size > 0) ? metal::max(0, q_abs - window_size + 1) : 0;
    int chunk_start = metal::max(kv_lo, chunk_idx * chunk_size);
    int chunk_end = metal::min(kv_hi, (chunk_idx + 1) * chunk_size);

    const int q_flat = (batch_idx * Hq + q_head) * Sq + q_pos;
    const int ps_base = q_flat * num_chunks + chunk_idx;
    const int po_base = ps_base * {head_dim};

    if (chunk_start >= chunk_end) {{
      for (int e = 0; e < {ept}; ++e) {{
        int idx = start_elem + e;
        if (idx < {head_dim}) partial_out[po_base + idx] = 0.0f;
      }}
      if (lane_id == 0) {{
        partial_max[ps_base] = -INFINITY;
        partial_sum[ps_base] = 0.0f;
      }}
      return;
    }}

    const int q_sk_base = q_flat * sw;
    const int wpt = (sw + BISTRO_SIMD - 1) / BISTRO_SIMD;
    uint32_t q_sk[24];
    for (int t = 0; t < wpt; ++t) {{
      int w = lane_id + t * BISTRO_SIMD;
      q_sk[t] = (w < sw) ? as_type<uint32_t>(Q_sk[q_sk_base + w]) : 0u;
    }}
    const float q_norm = Q_norms[q_flat];
    const float inv_m = 1.0f / float(m);

    float max_score = -INFINITY;
    float sum_exp = 0.0f;
    float out_accum[{ept}];
    for (int e = 0; e < {ept}; ++e) out_accum[e] = 0.0f;

    const int kv_base = (batch_idx * Hkv + kv_head) * kv_stride;

    for (int block_start = chunk_start; block_start < chunk_end; block_start += BISTRO_BN) {{
      const int block_len = metal::min(BISTRO_BN, chunk_end - block_start);

      float scores[BISTRO_BN];
      for (int bn = 0; bn < block_len; ++bn) {{
        const int kv_vec = kv_base + block_start + bn;
        const int k_sk_base = kv_vec * sw;
        int local_match = 0;
        for (int t = 0; t < wpt; ++t) {{
          int w = lane_id + t * BISTRO_SIMD;
          if (w < sw) {{
            uint32_t kw = as_type<uint32_t>(K_sk[k_sk_base + w]);
            local_match += int(metal::popcount(~(q_sk[t] ^ kw)));
          }}
        }}
        int total_match = metal::simd_sum(local_match);
        float k_norm = K_norms[kv_vec];
        scores[bn] = (q_norm * k_norm * inv_m) * float(2 * total_match - m) * scale;
      }}

      float block_max = -INFINITY;
      for (int bn = 0; bn < block_len; ++bn) block_max = metal::max(block_max, scores[bn]);
      float new_max = metal::max(max_score, block_max);
      float correction = (max_score == -INFINITY) ? 0.0f : metal::exp(max_score - new_max);
      sum_exp *= correction;
      for (int e = 0; e < {ept}; ++e) out_accum[e] *= correction;

      float block_sum = 0.0f;
      float exp_scores[BISTRO_BN];
      for (int bn = 0; bn < block_len; ++bn) {{
        float es = metal::exp(scores[bn] - new_max);
        exp_scores[bn] = es;
        block_sum += es;
      }}
      sum_exp += block_sum;
      max_score = new_max;

      const float gate = sparse_thresh * metal::max(1.0f, sum_exp);
      for (int bn = 0; bn < block_len; ++bn) {{
        float w = exp_scores[bn];
        if (sparse_thresh > 0.0f && w < gate) continue;
        const int kv_vec = kv_base + block_start + bn;
        float v_val[{ept}];
        {v_load}
        for (int e = 0; e < {ept}; ++e) out_accum[e] = metal::fma(w, v_val[e], out_accum[e]);
      }}
    }}

    for (int e = 0; e < {ept}; ++e) {{
      int idx = start_elem + e;
      if (idx < {head_dim}) partial_out[po_base + idx] = out_accum[e];
    }}
    if (lane_id == 0) {{
      partial_max[ps_base] = max_score;
      partial_sum[ps_base] = sum_exp;
    }}
    """
    return _COMMON_HEADER, body


# ─────────────────────────────────────────────────────────────────────────────
# 4. Standalone MSL Wrapper for `torch.mps.compile_shader`
# ─────────────────────────────────────────────────────────────────────────────

def wrap_for_compile_shader(
    kernel_name: str,
    header: str,
    body: str,
    params_spec: list[tuple[str, str]],
) -> str:
    """Wrap `(header, body)` into a complete MSL source for `torch.mps.compile_shader`.

    `params_spec`: list of `(ctype, name)` in exact `[[buffer(i)]]` order, e.g.
    `[("device const float*", "Q"), ("device const uint8_t*", "K_q"), ..., ("device float*", "O")]`.
    """
    arg_lines = [f"    {ctype} {name} [[buffer({i})]]" for i, (ctype, name) in enumerate(params_spec)]
    arg_lines.extend([
        "    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]",
        "    uint3 thread_position_in_grid [[thread_position_in_grid]]",
        "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]",
        "    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]",
        "    uint thread_index_in_threadgroup [[thread_index_in_threadgroup]]",
    ])
    sig = ",\n".join(arg_lines)
    return (
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        f"{header}\n"
        f"kernel void {kernel_name}(\n{sig}) {{\n"
        f"{body}\n"
        "}\n"
    )
