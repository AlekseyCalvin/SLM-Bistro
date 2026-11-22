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
constant constexpr int BISTRO_BN = 32;
constant constexpr int BISTRO_SIMD = 32;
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
