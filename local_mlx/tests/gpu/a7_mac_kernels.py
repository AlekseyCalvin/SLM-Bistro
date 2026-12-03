"""Metal host verification for A7 (Mac track: MLX `[mlx-noarch]`, `metal-flash-sdpa` 2.16, macOS Triton).

Acquires `/tmp/bistro-gpu.lock` (`p1_matrix.lock()`) and writes receipt to
`local_mlx/tests/gpu/a7_mac_kernels_results.json`.

Run on a Metal host:
  PYTHONPATH=local_mlx:. local_mlx/.venv/bin/python -B local_mlx/tests/gpu/a7_mac_kernels.py
"""
from __future__ import annotations

import json
from pathlib import Path
import statistics
import sys
import time

REPO = Path(__file__).resolve().parents[3]
KERNELS = REPO / "local_mlx" / "kernels"
for p in (
    str(KERNELS / "dory-ngpt-mlx" / "mlx-ext"),
    str(KERNELS / "metal-flash-sdpa-torch216" / "torch-ext"),
    str(KERNELS / "metal-flash-sdpa-torch216"),
    str(KERNELS / "apple-triton-build"),
    str(REPO / "local_mlx"),
    str(REPO),
):
    if p not in sys.path:
        sys.path.insert(0, p)

from local_mlx.tests.gpu.p1_matrix import lock as acquire_gpu_lock  # noqa: E402


def _bench_mlx(fn, reps: int = 20, samples: int = 7, warm: int = 3) -> float:
    import mlx.core as mx

    for _ in range(warm):
        mx.eval(fn())
    mx.synchronize()
    times = []
    for _ in range(samples):
        t0 = time.perf_counter()
        acc = None
        for _ in range(reps):
            acc = fn()
        mx.eval(acc)
        mx.synchronize()
        times.append((time.perf_counter() - t0) * 1e3 / reps)
    return float(statistics.median(times))


def verify_dory_ngpt_mlx() -> dict:
    import mlx.core as mx
    import bistro_dory_ngpt_mlx as ngpt
    from bistro_local.mlx_models import dory

    assert ngpt.metal_available(), "Metal device required for MLX check"
    cases = []
    mx.random.seed(17)
    for dt_name, dt in (("float16", mx.float16), ("bfloat16", mx.bfloat16)):
        for rows in (1, 8):
            dim = 2560
            res = mx.random.normal((1, rows, dim)).astype(dt)
            out = mx.random.normal((1, rows, dim)).astype(dt)
            alpha = mx.abs(mx.random.normal((dim,)) * 0.05).astype(mx.float32)
            mx.eval(res, out, alpha)

            k_j = ngpt.justnorm(res)
            r_j = dory.justnorm(res)
            k_i = ngpt.loop_inject(res, out)
            r_i = dory.loop_inject(res, out)
            k_s = ngpt.slerp_norm(res, out, alpha)
            r_s = dory.slerp_norm(res, out, alpha)
            mx.eval(k_j, r_j, k_i, r_i, k_s, r_s)

            err_j = float(mx.max(mx.abs(k_j.astype(mx.float32) - r_j.astype(mx.float32))).item())
            err_i = float(mx.max(mx.abs(k_i.astype(mx.float32) - r_i.astype(mx.float32))).item())
            err_s = float(mx.max(mx.abs(k_s.astype(mx.float32) - r_s.astype(mx.float32))).item())
            tol = 2e-2 if dt == mx.bfloat16 else 5e-3
            assert err_j <= tol, f"justnorm error {err_j} > {tol} ({dt_name}, rows={rows})"
            assert err_i <= tol, f"loop_inject error {err_i} > {tol} ({dt_name}, rows={rows})"
            assert err_s <= tol, f"slerp_norm error {err_s} > {tol} ({dt_name}, rows={rows})"

            stock_s_ms = _bench_mlx(lambda: dory.slerp_norm(res, out, alpha))
            metal_s_ms = _bench_mlx(lambda: ngpt.slerp_norm(res, out, alpha))
            cases.append({
                "dtype": dt_name,
                "rows": rows,
                "dim": dim,
                "max_err_justnorm": err_j,
                "max_err_loop_inject": err_i,
                "max_err_slerp_norm": err_s,
                "stock_compile_slerp_ms": stock_s_ms,
                "metal_kernel_slerp_ms": metal_s_ms,
                "speedup": (stock_s_ms / metal_s_ms) if metal_s_ms > 0 else 0.0,
            })
    return {"ok": True, "cases": cases}


def verify_metal_flash_sdpa_torch216() -> dict:
    import torch
    import torch.nn.functional as F
    import rebuild
    import bistro_metal_flash_sdpa as mfs

    assert torch.backends.mps.is_available(), "PyTorch MPS required"
    build_res = rebuild.build_local_shim()
    assert build_res["ok"], build_res
    ext = mfs.load_native_shim()
    assert ext is not None
    abi = mfs.probe_native_abi()

    # Verify queue-safe Metal compute dispatch on torch 2.16 MPS stream (no endKernelCoalescing / forced commit).
    src = torch.arange(4096, device="mps", dtype=torch.float32)
    dst = torch.empty_like(src)
    assert ext.safe_stream_copy_smoke(dst, src)
    torch.mps.synchronize()
    assert torch.equal(dst.cpu(), src.cpu()), "safe_stream_copy_smoke mismatch"

    # Probe local UMFA libMFAFFI.dylib if present on disk
    ffi_lib = REPO / "universal-metal-flash-attention-main" / ".build" / "arm64-apple-macosx" / "release" / "libMFAFFI.dylib"
    ffi_probe = ext.probe_mfa_ffi(str(ffi_lib)) if ffi_lib.is_file() else {"present": False}

    # Check @v2 SDPA math + packed varlen + GQA on MPS tensors
    torch.manual_seed(7)
    q = torch.randn(1, 32, 8, 128, device="mps", dtype=torch.float16)
    k = torch.randn(1, 32, 2, 128, device="mps", dtype=torch.float16)
    v = torch.randn(1, 32, 2, 128, device="mps", dtype=torch.float16)
    out = mfs.flash_attn_func(q, k, v, causal=True)
    ref = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2).repeat_interleave(4, dim=1),
        v.transpose(1, 2).repeat_interleave(4, dim=1),
        is_causal=True,
    ).transpose(1, 2)
    torch.mps.synchronize()
    max_err = float((out - ref).abs().max().item())
    assert max_err < 5e-3, f"MPS flash_attn_func max_err={max_err}"

    return {
        "ok": True,
        "abi": abi,
        "safe_stream_copy_smoke": True,
        "mps_flash_attn_max_err": max_err,
        "umfa_ffi_probe": ffi_probe,
    }


def verify_triton_and_zero_abi() -> dict:
    import torch
    import audit as triton_audit
    from bistro_local.kernels import mps_int4, triton_apple

    triton_st = triton_apple.status()
    abi = triton_audit.check_nbx_torch_abi(REPO)
    compile_probe = triton_audit.compile_metal_torch_probe(REPO)
    assert compile_probe["ok"], compile_probe

    # Also verify active zero-ABI Metal compile_shader replacement (`mps_int4`) executes on MPS.
    assert mps_int4.available()
    torch.manual_seed(0)
    lin = torch.nn.Linear(256, 256, bias=True, device="mps", dtype=torch.float16).eval()
    seq = torch.nn.Sequential(lin)
    x = torch.randn(256, device="mps", dtype=torch.float16)
    with torch.no_grad():
        ref_y = seq(x).clone()
        n_replaced = mps_int4.quantize_linears(seq, group=128)
        assert n_replaced == 1, f"expected 1 replaced Linear, got {n_replaced}"
        yq = seq(x)
        torch.mps.synchronize()
        q_err = float((yq - ref_y).abs().max().item())
    return {
        "ok": True,
        "triton_apple_status": triton_st,
        "nbx_torch_abi": abi,
        "metal_torch_compile_probe": compile_probe,
        "mps_int4_smoke_shape": list(yq.shape),
        "mps_int4_max_err": q_err,
    }


def main() -> None:
    gpu_lock = acquire_gpu_lock()
    try:
        receipt = {
            "dory_ngpt_mlx": verify_dory_ngpt_mlx(),
            "metal_flash_sdpa_torch216": verify_metal_flash_sdpa_torch216(),
            "triton_and_zero_abi": verify_triton_and_zero_abi(),
        }
        out_path = Path(__file__).with_name("a7_mac_kernels_results.json")
        out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print("A7_RECEIPT", json.dumps(receipt), flush=True)
    finally:
        gpu_lock.rmdir()


if __name__ == "__main__":
    main()
