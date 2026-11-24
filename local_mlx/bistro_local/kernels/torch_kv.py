"""Fused compressed-KV Metal attention kernels and Transformers Cache layers for PyTorch on MPS.

Reuses the exact MSL kernel bodies from `bistro_local.kernels.msl_sources` via
`torch.mps.compile_shader` (zero-copy on MPS tensors, on PyTorch's MPS stream).
Provides an exact PyTorch reference fallback on CPU (or when MPS is absent) so
every cache format can be tested identically on CPU and GPU.
"""
from __future__ import annotations

import math
import os
import time
from functools import lru_cache
from typing import Any

import torch
import torch.nn.functional as F
from transformers.cache_utils import Cache, CacheLayerMixin

from . import msl_sources as M

SPLIT_K_THRESHOLD = 512
SPLIT_K_CHUNK = 512
CACHE_STEP = 256
PREFILL_MIN_SQ = 16
PREFILL_DEQUANT_BUDGET_BYTES = 128 << 20  # 128 MiB max transient per-layer FP16 K+V buffer

# Opt-in stage profiler for prefill diagnostics (None = zero overhead on normal runs)
PREFILL_PROFILE: dict[str, Any] | None = None
_DEQUANT_SCRATCH: dict[tuple[str, torch.dtype, str], torch.Tensor] = {}


def start_prefill_profile(*, sync_mps: bool = True) -> dict[str, Any]:
    global PREFILL_PROFILE
    PREFILL_PROFILE = {
        "sync_mps": bool(sync_mps),
        "update_s": 0.0,
        "dequant_s": 0.0,
        "sdpa_s": 0.0,
        "interior_calls": 0,
        "boundary_calls": 0,
        "bf16_shader_calls": 0,
        "fp16_fallback_calls": 0,
        "t_len_sum": 0,
    }
    return PREFILL_PROFILE


def stop_prefill_profile() -> dict[str, Any] | None:
    global PREFILL_PROFILE
    p = PREFILL_PROFILE
    PREFILL_PROFILE = None
    return p


def _prof_sync(dev: torch.device) -> None:
    if dev.type == "mps" and PREFILL_PROFILE is not None and PREFILL_PROFILE.get("sync_mps"):
        torch.mps.synchronize()


def _get_dequant_out(
    shape: tuple[int, int, int, int],
    dtype: torch.dtype,
    device: torch.device,
    scratch_tag: str | None,
) -> torch.Tensor:
    if scratch_tag is None or torch.is_grad_enabled():
        return torch.empty(shape, dtype=dtype, device=device)
    need = 1
    for d in shape:
        need *= d
    key = (str(device), dtype, scratch_tag)
    buf = _DEQUANT_SCRATCH.get(key)
    if buf is None or buf.numel() < need:
        buf = torch.empty((need,), dtype=dtype, device=device)
        _DEQUANT_SCRATCH[key] = buf
    return buf[:need].view(shape)


def _mps_shader_available() -> bool:
    return bool(
        hasattr(torch, "mps")
        and torch.backends.mps.is_available()
        and hasattr(torch.mps, "compile_shader")
    )


# ─────────────────────────────────────────────────────────────────────────────
# Compiled MPS shader caches (zero-copy `torch.mps.compile_shader`)
# ─────────────────────────────────────────────────────────────────────────────

@lru_cache(maxsize=64)
def _compile_affine_single(head_dim: int, k_bits: int, v_bits: int, group_size: int):
    header, body = M.affine_sdpa_single_body(head_dim, k_bits, v_bits, group_size)
    k_ct = "device const half*" if k_bits == 16 else "device const uint8_t*"
    v_ct = "device const half*" if v_bits == 16 else "device const uint8_t*"
    kname = f"bistro_mps_sdpa_a_{head_dim}_k{k_bits}_v{v_bits}_g{group_size}"
    msl = M.wrap_for_compile_shader(
        kname,
        header,
        body,
        [
            ("device const float*", "Q"),
            (k_ct, "K_q"),
            ("device const half*", "K_scales"),
            ("device const half*", "K_biases"),
            (v_ct, "V_q"),
            ("device const half*", "V_scales"),
            ("device const half*", "V_biases"),
            ("device const int*", "params"),
            ("device const float*", "fparams"),
            ("device float*", "O"),
        ],
    )
    return torch.mps.compile_shader(msl), kname


@lru_cache(maxsize=64)
def _compile_affine_partial(head_dim: int, k_bits: int, v_bits: int, group_size: int):
    header, body = M.affine_sdpa_partial_body(head_dim, k_bits, v_bits, group_size)
    k_ct = "device const half*" if k_bits == 16 else "device const uint8_t*"
    v_ct = "device const half*" if v_bits == 16 else "device const uint8_t*"
    kname = f"bistro_mps_sdpa_ap_{head_dim}_k{k_bits}_v{v_bits}_g{group_size}"
    msl = M.wrap_for_compile_shader(
        kname,
        header,
        body,
        [
            ("device const float*", "Q"),
            (k_ct, "K_q"),
            ("device const half*", "K_scales"),
            ("device const half*", "K_biases"),
            (v_ct, "V_q"),
            ("device const half*", "V_scales"),
            ("device const half*", "V_biases"),
            ("device const int*", "params"),
            ("device const float*", "fparams"),
            ("device float*", "partial_out"),
            ("device float*", "partial_max"),
            ("device float*", "partial_sum"),
        ],
    )
    return torch.mps.compile_shader(msl), kname


@lru_cache(maxsize=64)
def _compile_affine_v2_single(
    head_dim: int, k_bits: int, v_bits: int, group_size: int, simds: int, slices: int, h_per_simd: int
):
    header, body = M.affine_gqa_v2_single_body(
        head_dim, k_bits, v_bits, group_size, h_per_simd, simds=simds, slices=slices
    )
    kname = f"bistro_mps_sdpa_v2_{head_dim}_k{k_bits}_v{v_bits}_g{group_size}_s{simds}_sl{slices}_h{h_per_simd}"
    msl = M.wrap_for_compile_shader(
        kname,
        header,
        body,
        [
            ("device const float*", "Q"),
            ("device const uint8_t*", "K_q"),
            ("device const half*", "K_scales"),
            ("device const half*", "K_biases"),
            ("device const uint8_t*", "V_q"),
            ("device const half*", "V_scales"),
            ("device const half*", "V_biases"),
            ("device const int*", "params"),
            ("device const float*", "fparams"),
            ("device float*", "O"),
        ],
    )
    return torch.mps.compile_shader(msl), kname


@lru_cache(maxsize=64)
def _compile_affine_v2_partial(
    head_dim: int, k_bits: int, v_bits: int, group_size: int, simds: int, slices: int, h_per_simd: int
):
    header, body = M.affine_gqa_v2_partial_body(
        head_dim, k_bits, v_bits, group_size, h_per_simd, simds=simds, slices=slices
    )
    kname = f"bistro_mps_sdpa_v2p_{head_dim}_k{k_bits}_v{v_bits}_g{group_size}_s{simds}_sl{slices}_h{h_per_simd}"
    msl = M.wrap_for_compile_shader(
        kname,
        header,
        body,
        [
            ("device const float*", "Q"),
            ("device const uint8_t*", "K_q"),
            ("device const half*", "K_scales"),
            ("device const half*", "K_biases"),
            ("device const uint8_t*", "V_q"),
            ("device const half*", "V_scales"),
            ("device const half*", "V_biases"),
            ("device const int*", "params"),
            ("device const float*", "fparams"),
            ("device float*", "partial_out"),
            ("device float*", "partial_max"),
            ("device float*", "partial_sum"),
        ],
    )
    return torch.mps.compile_shader(msl), kname


@lru_cache(maxsize=32)
def _compile_splitk_reduce_exp2(head_dim: int):
    header, body = M.splitk_reduce_exp2_body(head_dim)
    kname = f"bistro_mps_sdpa_red2_{head_dim}"
    msl = M.wrap_for_compile_shader(
        kname,
        header,
        body,
        [
            ("device const float*", "partial_out"),
            ("device const float*", "partial_max"),
            ("device const float*", "partial_sum"),
            ("device const int*", "rparams"),
            ("device float*", "O"),
        ],
    )
    return torch.mps.compile_shader(msl), kname


@lru_cache(maxsize=64)
def _compile_affine_dequant(head_dim: int, bits: int, group_size: int, out_dtype_name: str = "float16"):
    header, body = M.affine_dequant_fp16_body(head_dim, bits, group_size, out_dtype=out_dtype_name)
    tag = "bf16" if out_dtype_name == "bfloat16" else "f16"
    out_ct = "device bfloat*" if out_dtype_name == "bfloat16" else "device half*"
    kname = f"bistro_mps_deq_{tag}_{head_dim}_b{bits}_g{group_size}"
    msl = M.wrap_for_compile_shader(
        kname,
        header,
        body,
        [
            ("device const uint8_t*", "packed"),
            ("device const half*", "scales"),
            ("device const half*", "biases"),
            ("device const int*", "dparams"),
            (out_ct, "out"),
        ],
    )
    return torch.mps.compile_shader(msl), kname


@lru_cache(maxsize=64)
def _compile_affine_dequant_fp16(head_dim: int, bits: int, group_size: int):
    return _compile_affine_dequant(head_dim, bits, group_size, "float16")


@lru_cache(maxsize=64)
def _try_compile_affine_dequant_bf16(head_dim: int, bits: int, group_size: int):
    try:
        return _compile_affine_dequant(head_dim, bits, group_size, "bfloat16")
    except Exception:
        return None


@lru_cache(maxsize=32)
def _compile_splitk_reduce(head_dim: int):
    header, body = M.splitk_reduce_body(head_dim)
    kname = f"bistro_mps_sdpa_red_{head_dim}"
    msl = M.wrap_for_compile_shader(
        kname,
        header,
        body,
        [
            ("device const float*", "partial_out"),
            ("device const float*", "partial_max"),
            ("device const float*", "partial_sum"),
            ("device const int*", "rparams"),
            ("device float*", "O"),
        ],
    )
    return torch.mps.compile_shader(msl), kname


@lru_cache(maxsize=32)
def _compile_polar_encode(head_dim: int, bits: int, packed_4bit: bool):
    header, body = M.polar_encode_body(head_dim, bits, packed_4bit)
    kname = f"bistro_mps_polar_enc_{head_dim}_b{bits}_{int(packed_4bit)}"
    msl = M.wrap_for_compile_shader(
        kname,
        header,
        body,
        [
            ("device const float*", "inp"),
            ("device const int*", "eparams"),
            ("device uint8_t*", "angles_out"),
            ("device float*", "norms_out"),
        ],
    )
    return torch.mps.compile_shader(msl), kname


@lru_cache(maxsize=32)
def _compile_polar_single(head_dim: int, bits: int, packed_4bit: bool, k_mode: str, k_group: int):
    header, body = M.polar_sdpa_single_body(head_dim, bits, packed_4bit, k_mode=k_mode, k_group_size=k_group)
    k_q_ct = "device const half*" if k_mode == "fp16" else "device const uint8_t*"
    k_aux_ct = "device const float*" if k_mode == "polar" else "device const half*"
    kname = f"bistro_mps_sdpa_p_{head_dim}_b{bits}_{int(packed_4bit)}_{k_mode}_g{k_group}"
    msl = M.wrap_for_compile_shader(
        kname,
        header,
        body,
        [
            ("device const float*", "Q"),
            (k_q_ct, "K_q"),
            (k_aux_ct, "K_aux"),
            ("device const half*", "K_bias"),
            ("device const uint8_t*", "V_angles"),
            ("device const float*", "V_norms"),
            ("device const int*", "params"),
            ("device const float*", "fparams"),
            ("device float*", "O"),
        ],
    )
    return torch.mps.compile_shader(msl), kname


@lru_cache(maxsize=32)
def _compile_polar_partial(head_dim: int, bits: int, packed_4bit: bool, k_mode: str, k_group: int):
    header, body = M.polar_sdpa_partial_body(head_dim, bits, packed_4bit, k_mode=k_mode, k_group_size=k_group)
    k_q_ct = "device const half*" if k_mode == "fp16" else "device const uint8_t*"
    k_aux_ct = "device const float*" if k_mode == "polar" else "device const half*"
    kname = f"bistro_mps_sdpa_pp_{head_dim}_b{bits}_{int(packed_4bit)}_{k_mode}_g{k_group}"
    msl = M.wrap_for_compile_shader(
        kname,
        header,
        body,
        [
            ("device const float*", "Q"),
            (k_q_ct, "K_q"),
            (k_aux_ct, "K_aux"),
            ("device const half*", "K_bias"),
            ("device const uint8_t*", "V_angles"),
            ("device const float*", "V_norms"),
            ("device const int*", "params"),
            ("device const float*", "fparams"),
            ("device float*", "partial_out"),
            ("device float*", "partial_max"),
            ("device float*", "partial_sum"),
        ],
    )
    return torch.mps.compile_shader(msl), kname


@lru_cache(maxsize=32)
def _compile_qjl_single(head_dim: int, v_group: int):
    header, body = M.qjl_sdpa_single_body(head_dim, v_group_size=v_group)
    kname = f"bistro_mps_sdpa_qjl_{head_dim}_g{v_group}"
    msl = M.wrap_for_compile_shader(
        kname,
        header,
        body,
        [
            ("device const int*", "Q_sk"),
            ("device const float*", "Q_norms"),
            ("device const int*", "K_sk"),
            ("device const float*", "K_norms"),
            ("device const uint8_t*", "V_q"),
            ("device const half*", "V_scales"),
            ("device const half*", "V_biases"),
            ("device const int*", "params"),
            ("device const float*", "fparams"),
            ("device float*", "O"),
        ],
    )
    return torch.mps.compile_shader(msl), kname


@lru_cache(maxsize=32)
def _compile_qjl_partial(head_dim: int, v_group: int):
    header, body = M.qjl_sdpa_partial_body(head_dim, v_group_size=v_group)
    kname = f"bistro_mps_sdpa_qjlp_{head_dim}_g{v_group}"
    msl = M.wrap_for_compile_shader(
        kname,
        header,
        body,
        [
            ("device const int*", "Q_sk"),
            ("device const float*", "Q_norms"),
            ("device const int*", "K_sk"),
            ("device const float*", "K_norms"),
            ("device const uint8_t*", "V_q"),
            ("device const half*", "V_scales"),
            ("device const half*", "V_biases"),
            ("device const int*", "params"),
            ("device const float*", "fparams"),
            ("device float*", "partial_out"),
            ("device float*", "partial_max"),
            ("device float*", "partial_sum"),
        ],
    )
    return torch.mps.compile_shader(msl), kname


# ─────────────────────────────────────────────────────────────────────────────
# Packing / Quantization Helpers (Torch, works on CPU & MPS)
# ─────────────────────────────────────────────────────────────────────────────

def quantize_pack_affine(x: torch.Tensor, bits: int, group_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = x.device
    if bits == 16:
        dummy = torch.zeros(1, dtype=torch.float16, device=dev)
        return x.to(torch.float16).contiguous(), dummy, dummy
    B, H, S, D = x.shape
    n_groups = D // group_size
    xf = x.float().reshape(B, H, S, n_groups, group_size)
    lo = xf.amin(dim=-1, keepdim=True)
    hi = xf.amax(dim=-1, keepdim=True)
    qmax = float((1 << bits) - 1)
    scale = torch.clamp((hi - lo) / qmax, min=1e-8)
    q = torch.clamp(torch.round((xf - lo) / scale), 0.0, qmax).to(torch.uint8).reshape(B, H, S, D)
    scales = scale.squeeze(-1).to(torch.float16).contiguous()
    biases = lo.squeeze(-1).to(torch.float16).contiguous()
    if bits == 8:
        packed = q.contiguous()
    elif bits == 4:
        pairs = q.reshape(B, H, S, D // 2, 2)
        packed = (pairs[..., 0] | (pairs[..., 1] << 4)).contiguous()
    elif bits == 2:
        quads = q.reshape(B, H, S, D // 4, 4)
        packed = (quads[..., 0] | (quads[..., 1] << 2) | (quads[..., 2] << 4) | (quads[..., 3] << 6)).contiguous()
    else:
        raise ValueError(f"Unsupported bits: {bits}")
    return packed, scales, biases


def dequantize_unpack_affine(
    packed: torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor,
    bits: int,
    group_size: int,
    head_dim: int,
) -> torch.Tensor:
    if bits == 16:
        return packed.float()
    B, H, S, _ = packed.shape
    if bits == 8:
        q = packed
    elif bits == 4:
        lo = packed & 0x0F
        hi = (packed >> 4) & 0x0F
        q = torch.stack([lo, hi], dim=-1).reshape(B, H, S, head_dim)
    elif bits == 2:
        c0 = packed & 0x03
        c1 = (packed >> 2) & 0x03
        c2 = (packed >> 4) & 0x03
        c3 = (packed >> 6) & 0x03
        q = torch.stack([c0, c1, c2, c3], dim=-1).reshape(B, H, S, head_dim)
    else:
        raise ValueError(f"Unsupported bits: {bits}")
    n_groups = head_dim // group_size
    qf = q.float().reshape(B, H, S, n_groups, group_size)
    return (qf * scales.float().unsqueeze(-1) + biases.float().unsqueeze(-1)).reshape(B, H, S, head_dim)


def polar_encode_torch(x: torch.Tensor, bits: int = 4, packed_4bit: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    B, H, S, D = x.shape
    N = B * H * S
    angle_bytes = (D // 2) if packed_4bit else (D - 1)
    if x.device.type == "mps" and _mps_shader_available():
        lib, kname = _compile_polar_encode(D, bits, packed_4bit)
        inp = x.float().contiguous().view(N, D)
        eparams = torch.tensor([N], dtype=torch.int32, device=x.device)
        angles = torch.empty((N, angle_bytes), dtype=torch.uint8, device=x.device)
        norms = torch.empty((N,), dtype=torch.float32, device=x.device)
        tg = min(64, max(1, N))
        grid_x = ((N + tg - 1) // tg) * tg
        getattr(lib, kname)(inp, eparams, angles, norms, threads=grid_x, group_size=tg)
        return angles.view(B, H, S, angle_bytes), norms.view(B, H, S)

    # Exact PyTorch vectorized fallback (CPU / non-MPS)
    n_bins = 1 << bits
    bw = (2.0 * math.pi) / n_bins
    cur = x.float().reshape(N, D)
    ang_parts = []
    d = D
    while d > 1:
        x0, x1 = cur[:, 0::2], cur[:, 1::2]
        r = torch.sqrt(x0 * x0 + x1 * x1)
        th = torch.atan2(x1, x0)
        b = torch.clamp(torch.floor((th + math.pi) / bw).to(torch.int64), 0, n_bins - 1).to(torch.uint8)
        ang_parts.append(b)
        cur = r
        d //= 2
    norms = cur.squeeze(-1)
    raw = torch.cat(ang_parts, dim=-1)  # [N, D-1]
    if packed_4bit:
        padded = F.pad(raw, (0, 1))
        pairs = padded.view(N, D // 2, 2)
        angles = (pairs[..., 0] | (pairs[..., 1] << 4)).contiguous()
    else:
        angles = raw.contiguous()
    return angles.view(B, H, S, angle_bytes), norms.view(B, H, S)


def polar_decode_torch(angles: torch.Tensor, norms: torch.Tensor, head_dim: int, bits: int = 4, packed_4bit: bool = True) -> torch.Tensor:
    B, H, S, _ = angles.shape
    N = B * H * S
    n_bins = 1 << bits
    bw = (2.0 * math.pi) / n_bins
    if packed_4bit:
        lo = angles & 0x0F
        hi = (angles >> 4) & 0x0F
        raw = torch.stack([lo, hi], dim=-1).reshape(N, head_dim)[:, : head_dim - 1]
    else:
        raw = angles.reshape(N, head_dim - 1)
    n_levels, _, offsets = M._check_polar_dim(head_dim)
    cur = norms.float().reshape(N, 1)
    for lvl in range(n_levels - 1, -1, -1):
        n_pairs = head_dim >> (lvl + 1)
        off = offsets[lvl]
        th = (raw[:, off : off + n_pairs].float() + 0.5) * bw - math.pi
        c = cur * torch.cos(th)
        s = cur * torch.sin(th)
        cur = torch.stack([c, s], dim=-1).reshape(N, n_pairs * 2)
    return cur.view(B, H, S, head_dim)


@lru_cache(maxsize=32)
def _qjl_proj_torch(sketch_dim: int, head_dim: int, seed: int, device_str: str) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    r = torch.rand((sketch_dim, head_dim), generator=g, dtype=torch.float32)
    proj = torch.where(r >= 0.5, 1.0, -1.0)
    return proj.to(device=device_str)


def qjl_encode_torch(x: torch.Tensor, sketch_dim: int, seed: int = 42) -> tuple[torch.Tensor, torch.Tensor]:
    B, H, S, D = x.shape
    proj = _qjl_proj_torch(sketch_dim, D, seed, str(x.device))
    xf = x.float()
    norms = torch.linalg.vector_norm(xf, dim=-1)
    projected = xf @ proj.T
    bits = (projected >= 0.0).to(torch.int64)
    words = sketch_dim // 32
    shifts = torch.arange(32, dtype=torch.int64, device=x.device).view(1, 1, 1, 1, 32)
    packed_i64 = (bits.view(B, H, S, words, 32) << shifts).sum(dim=-1)
    # Two's complement wrap to int32 bit pattern (matches uint32 bitwise representation)
    packed_i32 = (packed_i64 & 0xFFFFFFFF).to(torch.uint32).view(torch.int32).contiguous()
    return packed_i32, norms.contiguous()


# ─────────────────────────────────────────────────────────────────────────────
# Fused SDPA Dispatchers (MPS compile_shader + exact CPU fallback)
# ─────────────────────────────────────────────────────────────────────────────

# Kernel arguments live in small device tensors. Making one per call costs about 160 us on MPS (a host copy that
# waits), more than the attention itself at a few thousand tokens; refilling only the entries that changed costs a
# few us. Calls run in stream order, so a later refill never overtakes an earlier kernel that reads the tensor.
_ARGS: dict = {}


def _args(dev, tag, values, dtype=torch.int32):
    key = (str(dev), tag, dtype, len(values))
    hit = _ARGS.get(key)
    if hit is None:
        tensor = torch.tensor(values, dtype=dtype, device=dev)
        _ARGS[key] = (tensor, list(values))
        return tensor
    tensor, last = hit
    for i, value in enumerate(values):
        if value != last[i]:
            tensor[i].fill_(value)
            last[i] = value
    return tensor


def _choose_split_k(Hq: int, Sq: int, Skv: int) -> tuple[bool, int, int]:
    if Skv <= SPLIT_K_THRESHOLD or (Hq * Sq) >= 256:
        return False, 1, Skv
    chunk_size = SPLIT_K_CHUNK
    num_chunks = (Skv + chunk_size - 1) // chunk_size
    if num_chunks > 64:
        num_chunks = 64
        chunk_size = (Skv + num_chunks - 1) // num_chunks
    return True, num_chunks, chunk_size


def fast_dequant_affine_torch(
    packed: torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor,
    bits: int,
    group_size: int,
    head_dim: int,
    t_start: int,
    t_len: int,
    *,
    out_dtype: torch.dtype = torch.float16,
    scratch_tag: str | None = None,
) -> torch.Tensor:
    """Decode `[B, Hkv, t_start : t_start + t_len]` packed affine K/V to contiguous FP16 or BF16."""
    if bits == 16:
        return packed[:, :, t_start : t_start + t_len].to(out_dtype).contiguous()
    B, Hkv, kv_stride = packed.shape[0], packed.shape[1], packed.shape[2]
    if packed.device.type == "mps" and _mps_shader_available() and M.can_use_affine_dequant_fp16(head_dim, bits, group_size):
        b_hkv = B * Hkv
        total_vecs = b_hkv * t_len
        n_tgs = (total_vecs + 3) // 4
        dparams = _args(packed.device, "deq_dparams", [b_hkv, kv_stride, t_start, t_len])
        if out_dtype == torch.bfloat16:
            bf_compiled = _try_compile_affine_dequant_bf16(head_dim, bits, group_size)
            if bf_compiled is not None:
                if PREFILL_PROFILE is not None:
                    PREFILL_PROFILE["bf16_shader_calls"] += 1
                lib, kname = bf_compiled
                out = _get_dequant_out((B, Hkv, t_len, head_dim), torch.bfloat16, packed.device, scratch_tag)
                getattr(lib, kname)(
                    packed, scales, biases, dparams, out,
                    threads=(n_tgs * 128, 1, 1),
                    group_size=(128, 1, 1),
                )
                return out
        if PREFILL_PROFILE is not None:
            PREFILL_PROFILE["fp16_fallback_calls"] += 1
        out = _get_dequant_out((B, Hkv, t_len, head_dim), torch.float16, packed.device, scratch_tag)
        lib, kname = _compile_affine_dequant_fp16(head_dim, bits, group_size)
        getattr(lib, kname)(
            packed, scales, biases, dparams, out,
            threads=(n_tgs * 128, 1, 1),
            group_size=(128, 1, 1),
        )
        return out.to(out_dtype) if out_dtype != torch.float16 else out
    sl = slice(t_start, t_start + t_len)
    out_f32 = dequantize_unpack_affine(
        packed[:, :, sl], scales[:, :, sl], biases[:, :, sl], bits, group_size, head_dim
    )
    return out_f32.to(out_dtype) if out_dtype != torch.float32 else out_f32


def _can_fast_prefill_torch(B: int, Hkv: int, Sq: int, t_len: int, D: int) -> bool:
    return Sq >= PREFILL_MIN_SQ and (2 * B * Hkv * t_len * D * 2) <= PREFILL_DEQUANT_BUDGET_BYTES


def fused_affine_prefill_torch(
    queries: torch.Tensor,
    k_packed: torch.Tensor,
    k_scales: torch.Tensor,
    k_biases: torch.Tensor,
    v_packed: torch.Tensor,
    v_scales: torch.Tensor,
    v_biases: torch.Tensor,
    *,
    k_bits: int,
    v_bits: int,
    group_size: int,
    scale: float,
    seq_len_kv: int,
    is_causal: bool = True,
    window_size: int = 0,
    attention_mask: torch.Tensor | None = None,
    dequant_scratch: bool = False,
) -> torch.Tensor:
    """Fast prefill fork on Torch MPS/CPU: 1-launch FP16/BF16 dequant (exact held encoding) + native Flash SDPA."""
    B, Hq, Sq, D = queries.shape
    Hkv = k_packed.shape[1]
    dev = queries.device
    q_offset = seq_len_kv - Sq
    t_start = max(0, q_offset - window_size + 1) if window_size > 0 else 0
    t_len = seq_len_kv - t_start
    prof = PREFILL_PROFILE

    if prof is not None:
        _prof_sync(dev)
        t_deq0 = time.perf_counter()
    target_dt = queries.dtype if queries.dtype in (torch.float16, torch.bfloat16) else torch.float32
    k_d = fast_dequant_affine_torch(
        k_packed, k_scales, k_biases, k_bits, group_size, D, t_start, t_len,
        out_dtype=target_dt, scratch_tag=("k" if dequant_scratch else None),
    )
    v_d = fast_dequant_affine_torch(
        v_packed, v_scales, v_biases, v_bits, group_size, D, t_start, t_len,
        out_dtype=target_dt, scratch_tag=("v" if dequant_scratch else None),
    )
    if queries.dtype != k_d.dtype:
        k_d = k_d.to(queries.dtype)
        v_d = v_d.to(queries.dtype)
    if prof is not None:
        _prof_sync(dev)
        prof["dequant_s"] += time.perf_counter() - t_deq0
        prof["interior_calls"] += 1
        prof["t_len_sum"] += int(t_len)

    attn_mask = attention_mask
    use_is_causal = False
    if attn_mask is not None:
        if t_start > 0 and attn_mask.shape[-1] == seq_len_kv:
            attn_mask = attn_mask[..., t_start:]
        if window_size > 0:
            q_idx = torch.arange(q_offset, seq_len_kv, device=dev)[:, None]
            k_idx = torch.arange(t_start, seq_len_kv, device=dev)[None, :]
            win_keep = k_idx > (q_idx - window_size)
            if attn_mask.dtype == torch.bool:
                attn_mask = attn_mask & win_keep
            else:
                attn_mask = attn_mask.masked_fill(~win_keep, float("-inf"))
    else:
        if window_size > 0:
            q_idx = torch.arange(q_offset, seq_len_kv, device=dev)[:, None]
            k_idx = torch.arange(t_start, seq_len_kv, device=dev)[None, :]
            keep = (k_idx <= q_idx) if is_causal else torch.ones((Sq, t_len), dtype=torch.bool, device=dev)
            attn_mask = keep & (k_idx > (q_idx - window_size))
        elif is_causal and seq_len_kv == Sq:
            use_is_causal = True
        elif is_causal and seq_len_kv > Sq:
            q_idx = torch.arange(q_offset, seq_len_kv, device=dev)[:, None]
            k_idx = torch.arange(seq_len_kv, device=dev)[None, :]
            attn_mask = k_idx <= q_idx

    if prof is not None:
        _prof_sync(dev)
        t_sd0 = time.perf_counter()
    out = F.scaled_dot_product_attention(
        queries, k_d, v_d,
        attn_mask=attn_mask,
        scale=scale,
        is_causal=use_is_causal,
        enable_gqa=(Hq != Hkv),
    )
    if prof is not None:
        _prof_sync(dev)
        prof["sdpa_s"] += time.perf_counter() - t_sd0
    return out


def fused_affine_sdpa_v2_torch(
    queries: torch.Tensor,
    k_packed: torch.Tensor,
    k_scales: torch.Tensor,
    k_biases: torch.Tensor,
    v_packed: torch.Tensor,
    v_scales: torch.Tensor,
    v_biases: torch.Tensor,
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
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    B, Hq, Sq, D = queries.shape
    Hkv = k_packed.shape[1]
    kv_stride = k_packed.shape[2]
    q_offset = seq_len_kv - Sq
    t_start = max(0, q_offset - window_size + 1) if window_size > 0 else 0
    t_len = seq_len_kv - t_start

    if queries.device.type != "mps" or not _mps_shader_available():
        return fused_affine_sdpa_torch(
            queries, k_packed, k_scales, k_biases, v_packed, v_scales, v_biases,
            k_bits=k_bits, v_bits=v_bits, group_size=group_size, scale=scale,
            seq_len_kv=seq_len_kv, is_causal=is_causal, window_size=window_size,
            sparse_v_thresh=sparse_v_thresh,
        )
    if fast_prefill and _can_fast_prefill_torch(B, Hkv, Sq, t_len, D):
        return fused_affine_prefill_torch(
            queries, k_packed, k_scales, k_biases, v_packed, v_scales, v_biases,
            k_bits=k_bits, v_bits=v_bits, group_size=group_size, scale=scale,
            seq_len_kv=seq_len_kv, is_causal=is_causal, window_size=window_size,
            attention_mask=attention_mask,
        )
    if Hkv <= 0 or Hq % Hkv != 0 or not M.can_use_affine_gqa_v2(D, k_bits, v_bits, group_size):
        return fused_affine_sdpa_torch(
            queries, k_packed, k_scales, k_biases, v_packed, v_scales, v_biases,
            k_bits=k_bits, v_bits=v_bits, group_size=group_size, scale=scale,
            seq_len_kv=seq_len_kv, is_causal=is_causal, window_size=window_size,
            sparse_v_thresh=sparse_v_thresh,
        )

    gqa_ratio = Hq // Hkv
    simds, slices, h_per_simd, head_tiles = M.gqa_v2_config(D, gqa_ratio)
    tg_size = simds * M.SIMD_SIZE
    dev = queries.device
    q_f32 = queries.float().contiguous()
    fparams = _args(dev, "v2_fparams", [float(scale), float(sparse_v_thresh)], torch.float32)
    out_f32 = torch.empty((B, Hq, Sq, D), dtype=torch.float32, device=dev)

    use_splitk, num_chunks, chunk_size = M.choose_split_k_v2(
        B, Hkv, head_tiles, Sq, seq_len_kv, simds, slices, window_size=window_size
    )
    if not use_splitk:
        params = _args(dev, "v2_params", [Hq, Hkv, Sq, seq_len_kv, q_offset, int(is_causal), int(window_size), kv_stride])
        lib, kname = _compile_affine_v2_single(D, k_bits, v_bits, group_size, simds, slices, h_per_simd)
        getattr(lib, kname)(
            q_f32, k_packed, k_scales, k_biases, v_packed, v_scales, v_biases, params, fparams, out_f32,
            threads=(Hkv * head_tiles * Sq * tg_size, B, 1),
            group_size=(tg_size, 1, 1),
        )
        return out_f32.to(queries.dtype)

    params = _args(dev, "v2_params_sk", [Hq, Hkv, Sq, seq_len_kv, q_offset, int(is_causal), int(window_size), kv_stride, num_chunks, chunk_size])
    p_out = torch.empty((B, Hq, Sq, num_chunks, D), dtype=torch.float32, device=dev)
    p_max = torch.empty((B, Hq, Sq, num_chunks), dtype=torch.float32, device=dev)
    p_sum = torch.empty((B, Hq, Sq, num_chunks), dtype=torch.float32, device=dev)
    plib, pkname = _compile_affine_v2_partial(D, k_bits, v_bits, group_size, simds, slices, h_per_simd)
    getattr(plib, pkname)(
        q_f32, k_packed, k_scales, k_biases, v_packed, v_scales, v_biases, params, fparams, p_out, p_max, p_sum,
        threads=(Hkv * head_tiles * Sq * num_chunks * tg_size, B, 1),
        group_size=(tg_size, 1, 1),
    )
    rparams = _args(dev, "v2_rparams", [Hq, Sq, num_chunks])
    rlib, rkname = _compile_splitk_reduce_exp2(D)
    getattr(rlib, rkname)(
        p_out, p_max, p_sum, rparams, out_f32,
        threads=(Hq * Sq * M.SIMD_SIZE, B, 1),
        group_size=(M.SIMD_SIZE, 1, 1),
    )
    return out_f32.to(queries.dtype)


def _ref_attention_f32(q: torch.Tensor, k_f32: torch.Tensor, v_f32: torch.Tensor, scale: float, is_causal: bool, window_size: int) -> torch.Tensor:
    B, Hq, Sq, D = q.shape
    Hkv, Skv = k_f32.shape[1], k_f32.shape[2]
    gqa = Hq // Hkv
    kf = k_f32.repeat_interleave(gqa, dim=1) if gqa > 1 else k_f32
    vf = v_f32.repeat_interleave(gqa, dim=1) if gqa > 1 else v_f32
    scores = torch.matmul(q.float(), kf.transpose(-1, -2)) * scale
    q_off = Skv - Sq
    q_idx = torch.arange(q_off, q_off + Sq, device=q.device)[:, None]
    k_idx = torch.arange(Skv, device=q.device)[None, :]
    keep = torch.ones((Sq, Skv), dtype=torch.bool, device=q.device)
    if is_causal:
        keep = keep & (k_idx <= q_idx)
    if window_size > 0:
        keep = keep & (k_idx > (q_idx - window_size))
    scores = scores.masked_fill(~keep[None, None], float("-inf"))
    w = scores.softmax(dim=-1).nan_to_num(0.0)
    return torch.matmul(w, vf).to(q.dtype)


def fused_affine_sdpa_torch(
    queries: torch.Tensor,
    k_packed: torch.Tensor,
    k_scales: torch.Tensor,
    k_biases: torch.Tensor,
    v_packed: torch.Tensor,
    v_scales: torch.Tensor,
    v_biases: torch.Tensor,
    *,
    k_bits: int,
    v_bits: int,
    group_size: int,
    scale: float,
    seq_len_kv: int,
    is_causal: bool = True,
    window_size: int = 0,
    sparse_v_thresh: float = 1e-6,
) -> torch.Tensor:
    B, Hq, Sq, D = queries.shape
    Hkv = k_packed.shape[1]
    kv_stride = k_packed.shape[2]

    if queries.device.type != "mps" or not _mps_shader_available():
        k_f32 = dequantize_unpack_affine(
            k_packed[:, :, :seq_len_kv],
            k_scales[:, :, :seq_len_kv] if k_bits < 16 else k_scales,
            k_biases[:, :, :seq_len_kv] if k_bits < 16 else k_biases,
            k_bits, group_size, D,
        )
        v_f32 = dequantize_unpack_affine(
            v_packed[:, :, :seq_len_kv],
            v_scales[:, :, :seq_len_kv] if v_bits < 16 else v_scales,
            v_biases[:, :, :seq_len_kv] if v_bits < 16 else v_biases,
            v_bits, group_size, D,
        )
        return _ref_attention_f32(queries, k_f32, v_f32, scale, is_causal, window_size)

    dev = queries.device
    q_f32 = queries.float().contiguous()
    q_offset = seq_len_kv - Sq
    fparams = _args(dev, "fparams", [float(scale), float(sparse_v_thresh)], torch.float32)
    out_f32 = torch.empty((B, Hq, Sq, D), dtype=torch.float32, device=dev)

    use_splitk, num_chunks, chunk_size = _choose_split_k(Hq, Sq, seq_len_kv)
    if not use_splitk:
        params = _args(dev, "params", [Hq, Hkv, Sq, seq_len_kv, q_offset, int(is_causal), int(window_size), kv_stride])
        lib, kname = _compile_affine_single(D, k_bits, v_bits, group_size)
        getattr(lib, kname)(
            q_f32, k_packed, k_scales, k_biases, v_packed, v_scales, v_biases, params, fparams, out_f32,
            threads=(Hq * Sq * M.SIMD_SIZE, B, 1),
            group_size=(M.SIMD_SIZE, 1, 1),
        )
        return out_f32.to(queries.dtype)

    params = _args(dev, "params", [Hq, Hkv, Sq, seq_len_kv, q_offset, int(is_causal), int(window_size), kv_stride, num_chunks, chunk_size])
    p_out = torch.empty((B, Hq, Sq, num_chunks, D), dtype=torch.float32, device=dev)
    p_max = torch.empty((B, Hq, Sq, num_chunks), dtype=torch.float32, device=dev)
    p_sum = torch.empty((B, Hq, Sq, num_chunks), dtype=torch.float32, device=dev)
    plib, pkname = _compile_affine_partial(D, k_bits, v_bits, group_size)
    getattr(plib, pkname)(
        q_f32, k_packed, k_scales, k_biases, v_packed, v_scales, v_biases, params, fparams, p_out, p_max, p_sum,
        threads=(Hq * Sq * num_chunks * M.SIMD_SIZE, B, 1),
        group_size=(M.SIMD_SIZE, 1, 1),
    )
    rparams = _args(dev, "rparams", [Hq, Sq, num_chunks])
    rlib, rkname = _compile_splitk_reduce(D)
    getattr(rlib, rkname)(
        p_out, p_max, p_sum, rparams, out_f32,
        threads=(Hq * Sq * M.SIMD_SIZE, B, 1),
        group_size=(M.SIMD_SIZE, 1, 1),
    )
    return out_f32.to(queries.dtype)


def fused_polar_sdpa_torch(
    queries: torch.Tensor,
    k_q: torch.Tensor,
    k_aux: torch.Tensor,
    k_bias: torch.Tensor,
    v_angles: torch.Tensor,
    v_norms: torch.Tensor,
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
) -> torch.Tensor:
    B, Hq, Sq, D = queries.shape
    Hkv = v_angles.shape[1]
    kv_stride = v_angles.shape[2]

    if queries.device.type != "mps" or not _mps_shader_available():
        if k_mode == "polar":
            k_f32 = polar_decode_torch(k_q[:, :, :seq_len_kv], k_aux[:, :, :seq_len_kv], D, bits=bits, packed_4bit=packed_4bit)
        elif k_mode == "int8":
            k_f32 = dequantize_unpack_affine(k_q[:, :, :seq_len_kv], k_aux[:, :, :seq_len_kv], k_bias[:, :, :seq_len_kv], 8, k_group, D)
        else:
            k_f32 = k_q[:, :, :seq_len_kv].float()
        v_f32 = polar_decode_torch(v_angles[:, :, :seq_len_kv], v_norms[:, :, :seq_len_kv], D, bits=bits, packed_4bit=packed_4bit)
        return _ref_attention_f32(queries, k_f32, v_f32, scale, is_causal, window_size)

    dev = queries.device
    q_f32 = queries.float().contiguous()
    q_offset = seq_len_kv - Sq
    fparams = _args(dev, "fparams", [float(scale), float(sparse_v_thresh)], torch.float32)
    out_f32 = torch.empty((B, Hq, Sq, D), dtype=torch.float32, device=dev)

    use_splitk, num_chunks, chunk_size = _choose_split_k(Hq, Sq, seq_len_kv)
    if not use_splitk:
        params = _args(dev, "params", [Hq, Hkv, Sq, seq_len_kv, q_offset, int(is_causal), int(window_size), kv_stride])
        lib, kname = _compile_polar_single(D, bits, packed_4bit, k_mode, k_group)
        getattr(lib, kname)(
            q_f32, k_q, k_aux, k_bias, v_angles, v_norms, params, fparams, out_f32,
            threads=(Hq * Sq * M.SIMD_SIZE, B, 1),
            group_size=(M.SIMD_SIZE, 1, 1),
        )
        return out_f32.to(queries.dtype)

    params = _args(dev, "params", [Hq, Hkv, Sq, seq_len_kv, q_offset, int(is_causal), int(window_size), kv_stride, num_chunks, chunk_size])
    p_out = torch.empty((B, Hq, Sq, num_chunks, D), dtype=torch.float32, device=dev)
    p_max = torch.empty((B, Hq, Sq, num_chunks), dtype=torch.float32, device=dev)
    p_sum = torch.empty((B, Hq, Sq, num_chunks), dtype=torch.float32, device=dev)
    plib, pkname = _compile_polar_partial(D, bits, packed_4bit, k_mode, k_group)
    getattr(plib, pkname)(
        q_f32, k_q, k_aux, k_bias, v_angles, v_norms, params, fparams, p_out, p_max, p_sum,
        threads=(Hq * Sq * num_chunks * M.SIMD_SIZE, B, 1),
        group_size=(M.SIMD_SIZE, 1, 1),
    )
    rparams = _args(dev, "rparams", [Hq, Sq, num_chunks])
    rlib, rkname = _compile_splitk_reduce(D)
    getattr(rlib, rkname)(
        p_out, p_max, p_sum, rparams, out_f32,
        threads=(Hq * Sq * M.SIMD_SIZE, B, 1),
        group_size=(M.SIMD_SIZE, 1, 1),
    )
    return out_f32.to(queries.dtype)


def fused_qjl_sdpa_torch(
    queries: torch.Tensor,
    k_sketches: torch.Tensor,
    k_norms: torch.Tensor,
    v_packed: torch.Tensor,
    v_scales: torch.Tensor,
    v_biases: torch.Tensor,
    *,
    sketch_dim: int,
    seed: int,
    v_group: int,
    scale: float,
    seq_len_kv: int,
    is_causal: bool = True,
    window_size: int = 0,
    sparse_v_thresh: float = 1e-6,
) -> torch.Tensor:
    B, Hq, Sq, D = queries.shape
    Hkv = k_sketches.shape[1]
    kv_stride = k_sketches.shape[2]
    sw = sketch_dim // 32
    q_sk, q_norms = qjl_encode_torch(queries, sketch_dim, seed)

    if queries.device.type != "mps" or not _mps_shader_available():
        # Reference XNOR+popcount on CPU
        gqa = Hq // Hkv
        k_sk = k_sketches[:, :, :seq_len_kv]
        k_n = k_norms[:, :, :seq_len_kv]
        if gqa > 1:
            k_sk = k_sk.repeat_interleave(gqa, dim=1)
            k_n = k_n.repeat_interleave(gqa, dim=1)
        xnor = ~(q_sk[:, :, :, None, :] ^ k_sk[:, :, None, :, :])
        # Byte popcount via lookup table
        u32 = xnor.view(torch.uint32).to(torch.int64) & 0xFFFFFFFF
        lut = _args(queries.device, "popcount", [bin(i).count("1") for i in range(256)])
        matches = (
            lut[(u32 & 0xFF)]
            + lut[((u32 >> 8) & 0xFF)]
            + lut[((u32 >> 16) & 0xFF)]
            + lut[((u32 >> 24) & 0xFF)]
        ).sum(dim=-1).float()
        scores = (q_norms[:, :, :, None] * k_n[:, :, None, :] / float(sketch_dim)) * (2.0 * matches - float(sketch_dim)) * scale
        q_off = seq_len_kv - Sq
        q_idx = torch.arange(q_off, q_off + Sq, device=queries.device)[:, None]
        k_idx = torch.arange(seq_len_kv, device=queries.device)[None, :]
        keep = torch.ones((Sq, seq_len_kv), dtype=torch.bool, device=queries.device)
        if is_causal:
            keep = keep & (k_idx <= q_idx)
        if window_size > 0:
            keep = keep & (k_idx > (q_idx - window_size))
        scores = scores.masked_fill(~keep[None, None], float("-inf"))
        w = scores.softmax(dim=-1).nan_to_num(0.0)
        v_f32 = dequantize_unpack_affine(
            v_packed[:, :, :seq_len_kv], v_scales[:, :, :seq_len_kv], v_biases[:, :, :seq_len_kv], 4, v_group, D
        )
        vf = v_f32.repeat_interleave(gqa, dim=1) if gqa > 1 else v_f32
        return torch.matmul(w, vf).to(queries.dtype)

    dev = queries.device
    q_offset = seq_len_kv - Sq
    fparams = _args(dev, "fparams", [float(scale), float(sparse_v_thresh)], torch.float32)
    out_f32 = torch.empty((B, Hq, Sq, D), dtype=torch.float32, device=dev)

    use_splitk, num_chunks, chunk_size = _choose_split_k(Hq, Sq, seq_len_kv)
    if not use_splitk:
        params = _args(dev, "params", [Hq, Hkv, Sq, seq_len_kv, q_offset, int(is_causal), int(window_size), kv_stride, sketch_dim, sw])
        lib, kname = _compile_qjl_single(D, v_group)
        getattr(lib, kname)(
            q_sk, q_norms, k_sketches, k_norms, v_packed, v_scales, v_biases, params, fparams, out_f32,
            threads=(Hq * Sq * M.SIMD_SIZE, B, 1),
            group_size=(M.SIMD_SIZE, 1, 1),
        )
        return out_f32.to(queries.dtype)

    params = _args(dev, "params", [Hq, Hkv, Sq, seq_len_kv, q_offset, int(is_causal), int(window_size), kv_stride, sketch_dim, sw, num_chunks, chunk_size])
    p_out = torch.empty((B, Hq, Sq, num_chunks, D), dtype=torch.float32, device=dev)
    p_max = torch.empty((B, Hq, Sq, num_chunks), dtype=torch.float32, device=dev)
    p_sum = torch.empty((B, Hq, Sq, num_chunks), dtype=torch.float32, device=dev)
    plib, pkname = _compile_qjl_partial(D, v_group)
    getattr(plib, pkname)(
        q_sk, q_norms, k_sketches, k_norms, v_packed, v_scales, v_biases, params, fparams, p_out, p_max, p_sum,
        threads=(Hq * Sq * num_chunks * M.SIMD_SIZE, B, 1),
        group_size=(M.SIMD_SIZE, 1, 1),
    )
    rparams = _args(dev, "rparams", [Hq, Sq, num_chunks])
    rlib, rkname = _compile_splitk_reduce(D)
    getattr(rlib, rkname)(
        p_out, p_max, p_sum, rparams, out_f32,
        threads=(Hq * Sq * M.SIMD_SIZE, B, 1),
        group_size=(M.SIMD_SIZE, 1, 1),
    )
    return out_f32.to(queries.dtype)


# ─────────────────────────────────────────────────────────────────────────────
# Transformers CacheLayerMixin Subclasses
# ─────────────────────────────────────────────────────────────────────────────

def _grow_tensor(buf: torch.Tensor | None, part: torch.Tensor, prev: int, step: int = CACHE_STEP) -> torch.Tensor:
    n = part.shape[2]
    needed = prev + n
    if buf is None or needed > buf.shape[2]:
        cur = buf.shape[2] if buf is not None else 0
        if cur == 0:
            alloc = ((needed + step - 1) // step) * step
        else:
            # Geometric growth capped at 2048-token stride: eliminates O(N^2) MPS realloc+copy
            # across 8K+ chunked prefill while landing exactly on 4K / 8K multiples.
            alloc = cur
            while alloc < needed:
                alloc += min(alloc, 2048)
            alloc = ((alloc + step - 1) // step) * step
        new_buf = torch.empty((*part.shape[:2], alloc, *part.shape[3:]), dtype=part.dtype, device=part.device)
        if buf is not None and prev > 0:
            new_buf[:, :, :prev].copy_(buf[:, :, :prev])
        buf = new_buf
    buf[:, :, prev : prev + n].copy_(part)
    return buf


class _FusedTorchLayerBase(CacheLayerMixin):
    is_sliding = False
    is_croppable = True

    def __init__(self, window_size: int = 0, sparse_v_thresh: float = 1e-6):
        super().__init__()
        self.seq_len = 0
        self.head_dim = 0
        self.window_size = int(window_size or 0)
        self.sparse_v_thresh = float(sparse_v_thresh)

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        self.dtype = key_states.dtype
        self.device = key_states.device
        self.head_dim = key_states.shape[-1]
        self.is_initialized = True

    def get_seq_length(self) -> int:
        return self.seq_len

    def get_max_length(self) -> int:
        return -1

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return self.seq_len + query_length, 0

    def crop(self, max_length: int) -> None:
        if max_length < 0:
            max_length = max(0, self.seq_len + max_length)
        self.seq_len = min(self.seq_len, max(0, int(max_length)))

    def batch_repeat_interleave(self, repeats: int) -> None:
        pass

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        pass


class FusedAffineTorchLayer(_FusedTorchLayerBase):
    """Transformers Cache layer backed by packed affine K/V tensors + fused MPS kernel."""

    def __init__(
        self,
        k_bits: int = 8,
        v_bits: int = 4,
        group_size: int = 32,
        window_size: int = 0,
        sparse_v_thresh: float = 1e-6,
        kernel_version: str = "v1",
        fast_prefill: bool | None = None,
        dequant_scratch: bool = False,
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
        self.dequant_scratch = bool(dequant_scratch)
        self.k_q: torch.Tensor | None = None
        self.k_scales: torch.Tensor | None = None
        self.k_biases: torch.Tensor | None = None
        self.v_q: torch.Tensor | None = None
        self.v_scales: torch.Tensor | None = None
        self.v_biases: torch.Tensor | None = None

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        gs = min(self.group_size, self.head_dim)
        while self.head_dim % gs != 0 and gs > 8:
            gs //= 2
        self.group_size = gs

        prof = PREFILL_PROFILE
        if prof is not None:
            _prof_sync(key_states.device)
            t_u0 = time.perf_counter()

        prev = self.seq_len
        n = key_states.shape[-2]
        if self.k_bits == 16 and self.v_bits == 16:
            # Pure 16-bit boundary layers stay in native 16-bit dtype (avoids BF16->FP16->BF16 copy every chunk)
            store_dt = key_states.dtype if key_states.dtype in (torch.float16, torch.bfloat16) else torch.float16
            self.k_q = _grow_tensor(self.k_q, key_states.to(store_dt).contiguous(), prev)
            self.v_q = _grow_tensor(self.v_q, value_states.to(store_dt).contiguous(), prev)
            self.seq_len = prev + n
            k_out = self.k_q[:, :, : self.seq_len]
            v_out = self.v_q[:, :, : self.seq_len]
            if k_out.dtype != key_states.dtype:
                k_out = k_out.to(key_states.dtype)
                v_out = v_out.to(value_states.dtype)
            self.keys, self.values = k_out, v_out
            if prof is not None:
                _prof_sync(key_states.device)
                prof["update_s"] += time.perf_counter() - t_u0
                prof["boundary_calls"] += 1
            return k_out, v_out

        kq, ks, kb = quantize_pack_affine(key_states, self.k_bits, self.group_size)
        vq, vs, vb = quantize_pack_affine(value_states, self.v_bits, self.group_size)
        self.k_q = _grow_tensor(self.k_q, kq, prev)
        self.k_scales = _grow_tensor(self.k_scales, ks, prev) if self.k_bits < 16 else ks
        self.k_biases = _grow_tensor(self.k_biases, kb, prev) if self.k_bits < 16 else kb
        self.v_q = _grow_tensor(self.v_q, vq, prev)
        self.v_scales = _grow_tensor(self.v_scales, vs, prev) if self.v_bits < 16 else vs
        self.v_biases = _grow_tensor(self.v_biases, vb, prev) if self.v_bits < 16 else vb
        self.seq_len = prev + n
        if prof is not None:
            _prof_sync(key_states.device)
            prof["update_s"] += time.perf_counter() - t_u0

        # Return packed views whose shape[:3] == (B, Hkv, Skv), tagged for fused attention dispatch
        k_handle = self.k_q[:, :, : self.seq_len]
        v_handle = self.v_q[:, :, : self.seq_len]
        k_handle._bistro_fused_layer = self
        self.keys, self.values = k_handle, v_handle
        return k_handle, v_handle

    def attend(self, query: torch.Tensor, attention_mask=None, scaling=None, is_causal: bool = True, **kwargs) -> torch.Tensor:
        scale = float(scaling) if scaling is not None else (query.shape[-1] ** -0.5)
        if self.k_bits == 16 and self.v_bits == 16:
            k_full = self.k_q[:, :, : self.seq_len].to(query.dtype)
            v_full = self.v_q[:, :, : self.seq_len].to(query.dtype)
            return F.scaled_dot_product_attention(
                query, k_full, v_full, attn_mask=attention_mask, scale=scale,
                is_causal=is_causal and attention_mask is None and query.shape[2] > 1,
                enable_gqa=(query.shape[1] != k_full.shape[1]),
            )
        if attention_mask is not None and attention_mask.ndim >= 2:
            # Check if mask has non-causal padding (e.g. left-padded batch); fall back to dequant + SDPA
            if query.shape[0] > 1:
                k_f = dequantize_unpack_affine(
                    self.k_q[:, :, : self.seq_len],
                    self.k_scales[:, :, : self.seq_len] if self.k_bits < 16 else self.k_scales,
                    self.k_biases[:, :, : self.seq_len] if self.k_bits < 16 else self.k_biases,
                    self.k_bits, self.group_size, self.head_dim,
                ).to(query.dtype)
                v_f = dequantize_unpack_affine(
                    self.v_q[:, :, : self.seq_len],
                    self.v_scales[:, :, : self.seq_len] if self.v_bits < 16 else self.v_scales,
                    self.v_biases[:, :, : self.seq_len] if self.v_bits < 16 else self.v_biases,
                    self.v_bits, self.group_size, self.head_dim,
                ).to(query.dtype)
                return F.scaled_dot_product_attention(
                    query, k_f, v_f, attn_mask=attention_mask, scale=scale,
                    enable_gqa=(query.shape[1] != k_f.shape[1]),
                )
        B, _Hq, Sq, D = query.shape
        Hkv = self.k_q.shape[1]
        q_offset = self.seq_len - Sq
        t_start = max(0, q_offset - self.window_size + 1) if self.window_size > 0 else 0
        t_len = self.seq_len - t_start
        use_fp = bool(getattr(self, "fast_prefill", False))
        if use_fp and _can_fast_prefill_torch(B, Hkv, Sq, t_len, D):
            return fused_affine_prefill_torch(
                query, self.k_q, self.k_scales, self.k_biases, self.v_q, self.v_scales, self.v_biases,
                k_bits=self.k_bits, v_bits=self.v_bits, group_size=self.group_size, scale=scale,
                seq_len_kv=self.seq_len, is_causal=is_causal, window_size=self.window_size,
                attention_mask=attention_mask, dequant_scratch=bool(getattr(self, "dequant_scratch", False)),
            )
        if getattr(self, "kernel_version", "v1") == "v2":
            return fused_affine_sdpa_v2_torch(
                query, self.k_q, self.k_scales, self.k_biases, self.v_q, self.v_scales, self.v_biases,
                k_bits=self.k_bits, v_bits=self.v_bits, group_size=self.group_size, scale=scale,
                seq_len_kv=self.seq_len, is_causal=is_causal, window_size=self.window_size,
                sparse_v_thresh=self.sparse_v_thresh, fast_prefill=use_fp, attention_mask=attention_mask,
            )
        return fused_affine_sdpa_torch(
            query, self.k_q, self.k_scales, self.k_biases, self.v_q, self.v_scales, self.v_biases,
            k_bits=self.k_bits, v_bits=self.v_bits, group_size=self.group_size, scale=scale,
            seq_len_kv=self.seq_len, is_causal=is_causal, window_size=self.window_size,
            sparse_v_thresh=self.sparse_v_thresh,
        )

    @property
    def nbytes(self) -> int:
        tensors = [self.k_q, self.v_q]
        if self.k_bits < 16:
            tensors.extend([self.k_scales, self.k_biases])
        if self.v_bits < 16:
            tensors.extend([self.v_scales, self.v_biases])
        return sum(t.numel() * t.element_size() for t in tensors if t is not None)


class FusedPolarTorchLayer(_FusedTorchLayerBase):
    """Transformers Cache layer backed by PolarQuant (4-bit packed or 5-bit, sym or asym K8/FP16)."""

    def __init__(self, bits: int = 4, k_mode: str = "polar", k_group: int = 32, window_size: int = 0, sparse_v_thresh: float = 1e-6):
        super().__init__(window_size=window_size, sparse_v_thresh=sparse_v_thresh)
        self.bits = int(bits)
        self.packed_4bit = (self.bits == 4)
        self.k_mode = str(k_mode)
        self.k_group = int(k_group)
        self.k_q: torch.Tensor | None = None
        self.k_aux: torch.Tensor | None = None
        self.k_bias: torch.Tensor | None = None
        self.v_angles: torch.Tensor | None = None
        self.v_norms: torch.Tensor | None = None

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        prev = self.seq_len
        n = key_states.shape[-2]
        dev = key_states.device

        if self.k_mode == "polar":
            kq, kn = polar_encode_torch(key_states, bits=self.bits, packed_4bit=self.packed_4bit)
            self.k_q = _grow_tensor(self.k_q, kq, prev)
            self.k_aux = _grow_tensor(self.k_aux, kn, prev)
            self.k_bias = torch.zeros(1, dtype=torch.float16, device=dev)
        elif self.k_mode == "int8":
            gs = min(self.k_group, self.head_dim)
            while self.head_dim % gs != 0 and gs > 8:
                gs //= 2
            self.k_group = gs
            kq, ks, kb = quantize_pack_affine(key_states, 8, gs)
            self.k_q = _grow_tensor(self.k_q, kq, prev)
            self.k_aux = _grow_tensor(self.k_aux, ks, prev)
            self.k_bias = _grow_tensor(self.k_bias, kb, prev)
        else:
            self.k_q = _grow_tensor(self.k_q, key_states.to(torch.float16), prev)
            self.k_aux = torch.zeros(1, dtype=torch.float16, device=dev)
            self.k_bias = torch.zeros(1, dtype=torch.float16, device=dev)

        va, vn = polar_encode_torch(value_states, bits=self.bits, packed_4bit=self.packed_4bit)
        self.v_angles = _grow_tensor(self.v_angles, va, prev)
        self.v_norms = _grow_tensor(self.v_norms, vn, prev)
        self.seq_len = prev + n

        k_handle = self.k_q[:, :, : self.seq_len]
        v_handle = self.v_angles[:, :, : self.seq_len]
        k_handle._bistro_fused_layer = self
        self.keys, self.values = k_handle, v_handle
        return k_handle, v_handle

    def attend(self, query: torch.Tensor, attention_mask=None, scaling=None, is_causal: bool = True, **kwargs) -> torch.Tensor:
        scale = float(scaling) if scaling is not None else (query.shape[-1] ** -0.5)
        return fused_polar_sdpa_torch(
            query, self.k_q, self.k_aux, self.k_bias, self.v_angles, self.v_norms,
            bits=self.bits, packed_4bit=self.packed_4bit, k_mode=self.k_mode, k_group=self.k_group,
            scale=scale, seq_len_kv=self.seq_len, is_causal=is_causal, window_size=self.window_size,
            sparse_v_thresh=self.sparse_v_thresh,
        )

    @property
    def nbytes(self) -> int:
        tensors = [self.k_q, self.v_angles, self.v_norms]
        if self.k_mode in ("polar", "int8"):
            tensors.append(self.k_aux)
        if self.k_mode == "int8":
            tensors.append(self.k_bias)
        return sum(t.numel() * t.element_size() for t in tensors if t is not None)


class FusedQJLTorchLayer(_FusedTorchLayerBase):
    """Transformers Cache layer backed by QJL 1-bit K sketch + int4 V."""

    def __init__(self, sketch_ratio: int = 2, v_group: int = 32, seed: int = 42, window_size: int = 0, sparse_v_thresh: float = 1e-6):
        super().__init__(window_size=window_size, sparse_v_thresh=sparse_v_thresh)
        self.sketch_ratio = max(1, int(sketch_ratio))
        self.v_group = int(v_group)
        self.seed = int(seed)
        self.sketch_dim = 0
        self.k_sketches: torch.Tensor | None = None
        self.k_norms: torch.Tensor | None = None
        self.v_q: torch.Tensor | None = None
        self.v_scales: torch.Tensor | None = None
        self.v_biases: torch.Tensor | None = None

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        self.sketch_dim = min(768, max(64, ((self.head_dim * self.sketch_ratio + 31) // 32) * 32))
        gs = min(self.v_group, self.head_dim)
        while self.head_dim % gs != 0 and gs > 8:
            gs //= 2
        self.v_group = gs

        prev = self.seq_len
        n = key_states.shape[-2]
        k_sk, k_n = qjl_encode_torch(key_states, self.sketch_dim, self.seed)
        vq, vs, vb = quantize_pack_affine(value_states, 4, gs)
        self.k_sketches = _grow_tensor(self.k_sketches, k_sk, prev)
        self.k_norms = _grow_tensor(self.k_norms, k_n, prev)
        self.v_q = _grow_tensor(self.v_q, vq, prev)
        self.v_scales = _grow_tensor(self.v_scales, vs, prev)
        self.v_biases = _grow_tensor(self.v_biases, vb, prev)
        self.seq_len = prev + n

        k_handle = self.k_sketches[:, :, : self.seq_len]
        v_handle = self.v_q[:, :, : self.seq_len]
        k_handle._bistro_fused_layer = self
        self.keys, self.values = k_handle, v_handle
        return k_handle, v_handle

    def attend(self, query: torch.Tensor, attention_mask=None, scaling=None, is_causal: bool = True, **kwargs) -> torch.Tensor:
        scale = float(scaling) if scaling is not None else (query.shape[-1] ** -0.5)
        return fused_qjl_sdpa_torch(
            query, self.k_sketches, self.k_norms, self.v_q, self.v_scales, self.v_biases,
            sketch_dim=self.sketch_dim, seed=self.seed, v_group=self.v_group, scale=scale,
            seq_len_kv=self.seq_len, is_causal=is_causal, window_size=self.window_size,
            sparse_v_thresh=self.sparse_v_thresh,
        )

    @property
    def nbytes(self) -> int:
        tensors = [self.k_sketches, self.k_norms, self.v_q, self.v_scales, self.v_biases]
        return sum(t.numel() * t.element_size() for t in tensors if t is not None)


def _is_boundary(layer_index: int, n_layers: int, boundary: int) -> bool:
    b = max(0, int(boundary))
    return b > 0 and n_layers > 2 * b and (layer_index < b or layer_index >= n_layers - b)


def make_torch_cache_layer(fmt_id: str, model, layer_index: int, n_layers: int, settings: dict | None = None) -> CacheLayerMixin:
    s = dict(settings or {})
    boundary = int(s.get("boundary_layers", 2))
    window = int(s.get("window", 0) or 0)
    sparse_v = float(s.get("sparse_v_thresh", 1e-6))
    group = int(s.get("group", 32) or 32)

    fast_prefill = s.get("fast_prefill", None)
    deq_scratch = bool(s.get("dequant_scratch", False))

    if _is_boundary(layer_index, n_layers, boundary) and fmt_id != "fused_k16v4":
        return FusedAffineTorchLayer(k_bits=16, v_bits=16, group_size=group, window_size=window, sparse_v_thresh=0.0)
    if fmt_id == "fused_k8v4":
        return FusedAffineTorchLayer(k_bits=8, v_bits=4, group_size=group, window_size=window, sparse_v_thresh=sparse_v, fast_prefill=fast_prefill, dequant_scratch=deq_scratch)
    if fmt_id == "fused_k8v4_v2":
        return FusedAffineTorchLayer(k_bits=8, v_bits=4, group_size=group, window_size=window, sparse_v_thresh=sparse_v, kernel_version="v2", fast_prefill=(True if fast_prefill is None else bool(fast_prefill)), dequant_scratch=deq_scratch)
    if fmt_id == "fused_k16v4":
        return FusedAffineTorchLayer(k_bits=16, v_bits=4, group_size=group, window_size=window, sparse_v_thresh=sparse_v, fast_prefill=fast_prefill, dequant_scratch=deq_scratch)
    if fmt_id == "fused_int4":
        return FusedAffineTorchLayer(k_bits=4, v_bits=4, group_size=group, window_size=window, sparse_v_thresh=sparse_v, fast_prefill=fast_prefill, dequant_scratch=deq_scratch)
    if fmt_id == "fused_k8v2":
        return FusedAffineTorchLayer(k_bits=8, v_bits=2, group_size=group, window_size=window, sparse_v_thresh=sparse_v, fast_prefill=fast_prefill, dequant_scratch=deq_scratch)
    if fmt_id == "fused_polar4":
        return FusedPolarTorchLayer(bits=4, k_mode="polar", k_group=group, window_size=window, sparse_v_thresh=sparse_v)
    if fmt_id == "fused_k8_polar4":
        return FusedPolarTorchLayer(bits=4, k_mode="int8", k_group=group, window_size=window, sparse_v_thresh=sparse_v)
    if fmt_id == "fused_polar5":
        return FusedPolarTorchLayer(bits=5, k_mode="polar", k_group=group, window_size=window, sparse_v_thresh=sparse_v)
    if fmt_id == "fused_qjl":
        return FusedQJLTorchLayer(
            sketch_ratio=int(s.get("sketch_ratio", 2) or 2),
            v_group=group,
            seed=int(s.get("seed", 42) or 42),
            window_size=window,
            sparse_v_thresh=sparse_v,
        )
    raise ValueError(f"Unknown fused Torch KV format: {fmt_id}")


def make_torch_cache(fmt_id: str, model, settings: dict | None = None) -> Cache:
    """Build a complete Transformers `Cache` across all decoder layers for `fmt_id`."""
    cfg = getattr(model, "config", None)
    dec = cfg.get_text_config(decoder=True) if hasattr(cfg, "get_text_config") else cfg
    n_layers = int(getattr(dec, "num_hidden_layers", 0) or getattr(dec, "n_layer", 0) or 1)
    layers = [make_torch_cache_layer(fmt_id, model, i, n_layers, settings) for i in range(n_layers)]
    return Cache(layers=layers)


def patch_torch_attention(model, fmt_id: str | None = None) -> bool:
    """Ensure `bistro` attention (which automatically dispatches fused KV layers) is active on `model`."""
    from .. import attention
    attention.register()
    if hasattr(model, "set_attn_implementation"):
        try:
            model.set_attn_implementation(attention.NAME)
            return True
        except Exception:
            return False
    return False
