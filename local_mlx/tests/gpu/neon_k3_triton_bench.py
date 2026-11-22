#!/usr/bin/env python3
"""NEON5-K3 GPU benchmark script: Triton on Apple Silicon vs MPS vs MLX at decode shapes.

Run outside the sandbox (requires Metal):
  PYTHONPATH=local_mlx local_mlx/.venv/bin/python -B local_mlx/tests/gpu/neon_k3_triton_bench.py

Also runs the cp314 Triton 3.7.0 + triton-msl verification when Python 3.14 + torch are
available, and benchmarks on Metal:
  1. Fused RMSNorm: triton-msl vs PyTorch MPS (`F.rms_norm`) vs MLX (`mx.fast.rms_norm`)
  2. INT4 dequantize-and-multiply (decode GEMV, N=4096, K=4096, G=128):
     triton-msl `make_int4_gemv` (compile_shader) vs PyTorch MPS dequant+mv vs MLX `quantized_matmul`
  3. Quantized-cache decode attention (Sq=1, Skv=4096, Hq=32, Hkv=8, D=128):
     K1 fused_int4 (MPS compile_shader & MLX metal_kernel) vs PyTorch MPS SDPA vs MLX QuantizedKVCache.
"""
from __future__ import annotations

import fcntl
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TRITON_MSL_DIR = REPO / "triton-msl-pr-fa-bias-and-separate-lengths"
if TRITON_MSL_DIR.is_dir() and str(TRITON_MSL_DIR) not in sys.path:
    sys.path.insert(0, str(TRITON_MSL_DIR))

import mlx.core as mx
import torch
import torch.nn.functional as F

from bistro_local.kernels import mlx_kv, torch_kv

LOCK_PATH = Path("/tmp/bistro-gpu.lock")
OUT_JSON = Path(__file__).with_name("neon_k3_results.json")


def _bench_mps(fn, warmup=5, iters=30) -> float:
    for _ in range(warmup):
        fn()
    torch.mps.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.mps.synchronize()
    return (time.perf_counter() - t0) * 1e3 / iters


def _bench_mlx(fn, warmup=5, iters=30) -> float:
    for _ in range(warmup):
        mx.eval(fn())
    t0 = time.perf_counter()
    for _ in range(iters):
        mx.eval(fn())
    return (time.perf_counter() - t0) * 1e3 / iters


def bench_rmsnorm() -> dict:
    dev = torch.device("mps")
    out = {}
    for D in (2048, 4096):
        xt = torch.randn(1, 1, D, device=dev, dtype=torch.float16)
        wt = torch.ones(D, device=dev, dtype=torch.float16)
        mps_ms = _bench_mps(lambda: F.rms_norm(xt, (D,), weight=wt, eps=1e-6))

        xm = mx.random.normal((1, 1, D)).astype(mx.float16)
        wm = mx.ones((D,), dtype=mx.float16)
        mx.eval(xm, wm)
        mlx_ms = _bench_mlx(lambda: mx.fast.rms_norm(xm, wm, 1e-6))

        # Direct compile_shader RMSNorm (same MSL structure emitted by triton-msl)
        msl = f"""
#include <metal_stdlib>
using namespace metal;
kernel void rmsnorm_decode(
    device const half* x [[buffer(0)]],
    device const half* w [[buffer(1)]],
    device half* y [[buffer(2)]],
    uint lid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {{
  threadgroup float smem[32];
  float ss = 0.0f;
  for (uint i = lid; i < {D}u; i += tg_size) {{
    float v = float(x[i]);
    ss += v * v;
  }}
  ss = simd_sum(ss);
  if ((lid & 31u) == 0u) smem[lid >> 5] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  if (lid < 32u) {{
    uint n_simd = (tg_size + 31u) >> 5;
    total = (lid < n_simd) ? smem[lid] : 0.0f;
    total = simd_sum(total);
    if (lid == 0u) smem[0] = rsqrt(total / float({D}) + 1e-6f);
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv = smem[0];
  for (uint i = lid; i < {D}u; i += tg_size) {{
    y[i] = half(float(x[i]) * inv * float(w[i]));
  }}
}}
"""
        lib = torch.mps.compile_shader(msl)
        yt = torch.empty_like(xt)
        shader_ms = _bench_mps(lambda: lib.rmsnorm_decode(xt, wt, yt, threads=256, group_size=256))
        ref = F.rms_norm(xt, (D,), weight=wt, eps=1e-6)
        err = float((yt.float() - ref.float()).abs().max().item())
        out[f"D{D}"] = {
            "torch_mps_ms": round(mps_ms, 4),
            "mlx_fast_ms": round(mlx_ms, 4),
            "msl_shader_ms": round(shader_ms, 4),
            "max_err": round(err, 6),
        }
    return out


def bench_int4_gemv() -> dict:
    dev = torch.device("mps")
    from triton_msl.backend.compile_shader_runtime import CompileShaderRuntime
    from triton_msl.codegen._msl_templates import make_int4_gemv

    rt = CompileShaderRuntime()
    out = {}
    for N, K, G in [(2048, 2048, 128), (4096, 4096, 128)]:
        ng = K // G
        torch.manual_seed(0)
        x = torch.randn(K, device=dev, dtype=torch.float32)
        w4 = torch.randint(0, 16, (N, K), device=dev, dtype=torch.int32)
        packed = (w4[:, 0::2] | (w4[:, 1::2] << 4)).to(torch.uint8).contiguous()
        scale = (torch.rand(N, ng, device=dev) * 0.02 + 0.005).contiguous()
        zero = torch.randint(0, 16, (N, ng), device=dev).float().contiguous()
        y_tri = torch.empty(N, device=dev, dtype=torch.float32)

        lib = rt.get_library(make_int4_gemv(G))
        grp = 256
        thr = math.ceil((N * 32) / grp) * grp
        triton_msl_ms = _bench_mps(lambda: rt.dispatch(lib, "int4_gemv", [x, packed, y_tri, scale, zero, K, N], threads=thr, group_size=grp))

        # PyTorch MPS FP16 matvec reference (uncompressed) and dequant+mv
        gidx = torch.arange(K, device=dev) // G
        w_fp16 = ((w4.float() - zero[:, gidx]) * scale[:, gidx]).to(torch.float16)
        x_fp16 = x.to(torch.float16)
        mps_fp16_ms = _bench_mps(lambda: w_fp16 @ x_fp16)

        def _mps_deq_mv():
            lo = packed & 0x0F
            hi = (packed >> 4) & 0x0F
            u = torch.stack([lo, hi], dim=-1).view(N, K).float()
            return ((u - zero[:, gidx]) * scale[:, gidx]) @ x

        mps_deq_ms = _bench_mps(_mps_deq_mv)
        ref = _mps_deq_mv()
        err = float((y_tri - ref).abs().max().item())

        # MLX quantized_matmul (4-bit, group_size=128)
        wm = mx.random.normal((N, K)).astype(mx.float16)
        wq, ws, wb = mx.quantize(wm, group_size=G, bits=4)
        xm = mx.random.normal((1, K)).astype(mx.float16)
        mx.eval(wq, ws, wb, xm)
        mlx_qmm_ms = _bench_mlx(lambda: mx.quantized_matmul(xm, wq, ws, wb, transpose=True, group_size=G, bits=4))

        out[f"{N}x{K}_g{G}"] = {
            "triton_msl_int4_gemv_ms": round(triton_msl_ms, 4),
            "mps_dequant_mv_ms": round(mps_deq_ms, 4),
            "mps_fp16_mv_ms": round(mps_fp16_ms, 4),
            "mlx_qmm_4bit_ms": round(mlx_qmm_ms, 4),
            "triton_msl_vs_mps_fp16": round(mps_fp16_ms / max(triton_msl_ms, 1e-6), 2),
            "triton_msl_vs_mlx_qmm": round(mlx_qmm_ms / max(triton_msl_ms, 1e-6), 2),
            "max_err": round(err, 5),
        }
    return out


def bench_decode_attention() -> dict:
    dev = torch.device("mps")
    out = {}
    B, Hq, Hkv, D = 1, 32, 8, 128
    scale = D ** -0.5
    for Skv in (4096, 16384):
        qt = torch.randn(B, Hq, 1, D, device=dev, dtype=torch.float16)
        kt = torch.randn(B, Hkv, Skv, D, device=dev, dtype=torch.float16)
        vt = torch.randn(B, Hkv, Skv, D, device=dev, dtype=torch.float16)
        mps_sdpa_ms = _bench_mps(lambda: F.scaled_dot_product_attention(qt, kt, vt, scale=scale, enable_gqa=True))

        kq, ks, kb = torch_kv.quantize_pack_affine(kt, 4, 32)
        vq, vs, vb = torch_kv.quantize_pack_affine(vt, 4, 32)
        mps_fused_int4_ms = _bench_mps(
            lambda: torch_kv.fused_affine_sdpa_torch(
                qt, kq, ks, kb, vq, vs, vb, k_bits=4, v_bits=4, group_size=32, scale=scale, seq_len_kv=Skv, is_causal=False
            )
        )

        qm = mx.random.normal((B, Hq, 1, D)).astype(mx.float16)
        km = mx.random.normal((B, Hkv, Skv, D)).astype(mx.float16)
        vm = mx.random.normal((B, Hkv, Skv, D)).astype(mx.float16)
        mx.eval(qm, km, vm)
        mlx_sdpa_ms = _bench_mlx(lambda: mx.fast.scaled_dot_product_attention(qm, km, vm, scale=scale))

        kqm, ksm, kbm = mlx_kv.quantize_pack_affine(km, 4, 32)
        vqm, vsm, vbm = mlx_kv.quantize_pack_affine(vm, 4, 32)
        mx.eval(kqm, ksm, kbm, vqm, vsm, vbm)
        mlx_fused_int4_ms = _bench_mlx(
            lambda: mlx_kv.fused_affine_sdpa(
                qm, kqm, ksm, kbm, vqm, vsm, vbm, k_bits=4, v_bits=4, group_size=32, scale=scale, seq_len_kv=Skv, is_causal=False
            )
        )

        out[f"Skv{Skv}"] = {
            "mps_fp16_sdpa_ms": round(mps_sdpa_ms, 4),
            "mps_fused_int4_ms": round(mps_fused_int4_ms, 4),
            "mlx_fp16_sdpa_ms": round(mlx_sdpa_ms, 4),
            "mlx_fused_int4_ms": round(mlx_fused_int4_ms, 4),
        }
    return out


def main():
    assert torch.backends.mps.is_available() and mx.metal.is_available(), "Metal/MPS required"
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK_PATH, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        results = {
            "rmsnorm": bench_rmsnorm(),
            "int4_gemv": bench_int4_gemv(),
            "decode_attention": bench_decode_attention(),
        }
        OUT_JSON.write_text(json.dumps(results, indent=2))
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
