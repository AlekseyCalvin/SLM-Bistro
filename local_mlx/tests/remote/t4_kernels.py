"""Kernel-only Colab driver. Upload this file and local_mlx/kernels together.

The row KL ceilings mirror bistro_local/tuner.py:248. Model-level teacher-forced
alignment belongs to the S1 driver.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest

PREFILL = ((1, 1024, 1024), (1, 4096, 4096), (1, 16384, 16384))
DECODE = ((1, 1, 4096), (1, 1, 32768), (8, 1, 4096))
ORNITH_NK = ((8192, 4096), (1024, 4096), (4096, 4096), (12288, 4096), (4096, 12288))
MATMUL_ROWS = (1, 4, 8, 512, 4096)
PYTHON_PROJECTS = ("faturing", "fp8-w8a16-turing", "mtp-input")


def source_paths(root):
    return [
        root / "faturing/V2.4_d256",
        *(root / project / "torch-ext" for project in PYTHON_PROJECTS),
    ]


def write_receipt(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".tmp")
    partial.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    partial.replace(path)


def alignment(ref, result):
    import torch

    p, q = ref.float(), result.float()
    lp, lq = p.log_softmax(-1), q.log_softmax(-1)
    kl = (lp.exp() * (lp - lq)).sum(-1).clamp_min(0)
    values = {
        "abs_max": (p - q).abs().max().item(),
        "mean_kl": kl.mean().item(), "max_row_kl": kl.max().item(),
        "same_row_top1": (p.argmax(-1) == q.argmax(-1)).float().mean().item(),
    }
    if not all(math.isfinite(v) for v in values.values()):
        raise AssertionError("non-finite kernel output or alignment metrics")
    if values["mean_kl"] > 0.08 or values["max_row_kl"] > 0.12 or values["same_row_top1"] < 0.90:
        raise AssertionError(f"kernel row parity failed: {values}")
    return values


def fp8_weights(shape):
    import torch

    # Generate through FP32 so creating the fixture needs no hardware FP8 ops.
    return torch.randn(shape, device="cuda").to(torch.float8_e4m3fn)


def linear_cases(report_case):
    import torch
    import torch.nn.functional as F
    from bench_d256 import time_graphs
    from bistro_fp8_w8a16_turing import linear

    # Exercise every small-M dispatch and both tail masks before timing.
    odd_weight = fp8_weights((101, 1153))
    odd_scale = torch.full((101, 1), 0.01, device="cuda")
    odd_reference = (odd_weight.float() * odd_scale).half()
    odd_bias = torch.randn(101, device="cuda", dtype=torch.float16)
    for m in range(1, 10):
        odd_input = torch.randn(1153, m, device="cuda", dtype=torch.float16).t()
        torch.testing.assert_close(
            linear(odd_input, odd_weight, odd_scale, odd_bias),
            F.linear(odd_input, odd_reference, odd_bias), atol=8e-3, rtol=6e-3,
        )
    del odd_weight, odd_scale, odd_reference, odd_input, odd_bias

    for n, k in ORNITH_NK:
        weight = fp8_weights((n, k))
        scale = torch.empty(n, device="cuda").uniform_(0.008, 0.02)
        dequant = (weight.float() * scale[:, None]).half()
        for m in MATMUL_ROWS:
            torch.cuda.reset_peak_memory_stats()
            x = torch.randn((m, k), dtype=torch.float16, device="cuda")
            # Test optional bias on the odd row shape too, without changing
            # the unbiased Ornith timings below.
            bias = torch.randn(n, dtype=x.dtype, device=x.device)
            if m == 4:
                torch.testing.assert_close(
                    linear(x, weight, scale, bias), F.linear(x, dequant, bias),
                    atol=8e-3, rtol=6e-3,
                )
            start = time.perf_counter()
            out = linear(x, weight, scale)
            torch.cuda.synchronize()
            first_s = time.perf_counter() - start
            torch.testing.assert_close(out, F.linear(x, dequant), atol=8e-3, rtol=6e-3)
            parity = alignment(F.linear(x, dequant), out)
            timings = time_graphs({
                "w8a16": lambda: linear(x, weight, scale),
                "fp16_cublas": lambda: F.linear(x, dequant),
            })
            for name, measure in timings.items():
                measure["rows_per_s"] = 1000 * m / measure["median_ms"]
                measure["effective_weight_gb_s"] = (
                    (1 if name == "w8a16" else 2) * n * k / (measure["median_ms"] * 1e6)
                )
            report_case(
                "linear",
                {"m": m, "n": n, "k": k, "first_launch_s": first_s, "parity": parity,
                 "timings": timings,
                 "w8a16_fraction_of_300_gb_s": timings["w8a16"]["effective_weight_gb_s"] / 300.0,
                 "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                 "peak_reserved_bytes": torch.cuda.max_memory_reserved()},
            )


def drafter_cases(report_case, gpu):
    import torch
    import torch.nn.functional as F
    from bench_d256 import time_graphs
    from bistro_mtp_input import norm_concat

    eps = 1e-6
    dtypes = (torch.float16, torch.bfloat16) if gpu == "sm89" else (torch.float16,)
    for dtype in dtypes:
        for m in (1, 4, 8):
            torch.cuda.reset_peak_memory_stats()
            embedding, hidden = [torch.randn(m, 4096, device="cuda", dtype=dtype) for _ in range(2)]
            ew, hw = [torch.randn(4096, device="cuda", dtype=dtype) * 0.1 for _ in range(2)]
            fc = torch.randn(4096, 8192, device="cuda", dtype=dtype) * 8192 ** -0.5

            def rms(x, w):
                x = x.float()
                return (x * x.square().mean(-1, keepdim=True).add(eps).rsqrt() * (1 + w.float())).to(dtype)

            def reference():
                return torch.cat([rms(embedding, ew), rms(hidden, hw)], dim=-1)

            def fused():
                return norm_concat(embedding, hidden, ew, hw, eps, eps)

            start = time.perf_counter()
            actual = fused()
            torch.cuda.synchronize()
            first_s = time.perf_counter() - start
            expected = reference()
            tolerance = 0.002 if dtype == torch.float16 else 0.015
            torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
            parity = alignment(F.linear(expected, fc), F.linear(actual, fc))
            report_case(
                "mtp_input",
                {"m": m, "dtype": str(dtype), "first_launch_s": first_s, "post_fc_parity": parity,
                 "timings": time_graphs({
                     "fused": fused,
                     "two_rms_then_cat": reference,
                     "fused_plus_fc": lambda: F.linear(fused(), fc),
                     "two_rms_cat_plus_fc": lambda: F.linear(reference(), fc),
                 }),
                 "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                 "peak_reserved_bytes": torch.cuda.max_memory_reserved()},
            )


def run(args, paths):
    clock_start = time.perf_counter()
    report = {
        "driver": "t4_kernels", "scope": "kernel-only; full-model TTFT, verifier acceptance and context fit belong to S1",
        "cases": {}, "environment": {}, "setup_seconds": {}, "status": "running",
        "max_tested_contiguous_kv_tokens": None,
        "limits": {"deadline_seconds": args.deadline, "requested_arch": args.gpu},
    }

    def add_case(group, row):
        report["cases"].setdefault(group, []).append(row)
        write_receipt(args.receipt, report)
        print(json.dumps({group: row}, allow_nan=False), flush=True)

    def deadline(signum, frame):
        raise TimeoutError(f"T1 driver exceeded {args.deadline} seconds")

    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(args.deadline)
    try:
        for path in paths:
            sys.path.insert(0, str(path))
        with tempfile.TemporaryDirectory(prefix="bistro-t1-wheel-") as wheel_dir:
            start = time.perf_counter()
            import torch
            import triton

            torch.cuda.init()
            major, minor = torch.cuda.get_device_capability()
            if f"sm{major}{minor}" != args.gpu:
                raise RuntimeError(f"Expected {args.gpu}, found sm{major}{minor}")
            report["environment"] = {
                "python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
                "triton": triton.__version__, "gpu": torch.cuda.get_device_name(),
                "device_total_bytes": torch.cuda.get_device_properties(0).total_memory,
                "triton_cache_dir": os.environ.get("TRITON_CACHE_DIR"),
            }
            report["setup_seconds"]["torch_triton_import_and_cuda_init"] = time.perf_counter() - start
            torch.manual_seed(75)
            failed = {}

            def run_attention():
                if args.wheel:
                    start = time.perf_counter()
                    subprocess.run(
                        [sys.executable, "-m", "pip", "install", "--no-deps", "--target", wheel_dir, args.wheel],
                        check=True, timeout=min(180, args.deadline),
                    )
                    report["setup_seconds"]["wheel_fetch_install"] = time.perf_counter() - start
                    sys.path.insert(0, wheel_dir)
                start = time.perf_counter()
                from bistro_faturing import wheel
                from bench_d256 import attention_case

                fa = wheel()
                report["setup_seconds"]["faturing_import"] = time.perf_counter() - start
                suite = unittest.defaultTestLoader.discover(str(paths[0] / "tests"))
                result = unittest.TextTestRunner(verbosity=2).run(suite)
                report["attention_tests"] = {"run": result.testsRun, "failures": len(result.failures),
                                             "errors": len(result.errors), "skips": len(result.skipped)}
                if not result.wasSuccessful() or not result.testsRun or result.skipped:
                    raise AssertionError("D256 attention correctness suite failed")
                with torch.inference_mode():
                    for batch, sq, sk in (*PREFILL, *DECODE):
                        row = attention_case(fa, batch, sq, sk)
                        report["max_tested_contiguous_kv_tokens"] = max(
                            sk, report["max_tested_contiguous_kv_tokens"] or 0,
                        )
                        add_case("attention", row)

            handlers = {"attention": run_attention, "linear": lambda: linear_cases(add_case),
                        "mtp": lambda: drafter_cases(add_case, args.gpu)}
            for section in dict.fromkeys(args.sections):
                try:
                    if section == "attention":
                        handlers[section]()
                    else:
                        with torch.inference_mode():
                            handlers[section]()
                except TimeoutError:
                    raise
                except Exception as exc:
                    failed[section] = f"{type(exc).__name__}: {exc}"
                    report["failed_sections"] = failed
                    write_receipt(args.receipt, report)
                    print(json.dumps({section: {"error": failed[section]}}), flush=True)
            if failed:
                raise RuntimeError(f"Failed sections: {', '.join(failed)}")
        report["status"] = "passed"
    except BaseException as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        signal.alarm(0)
        report["elapsed_seconds"] = time.perf_counter() - clock_start
        write_receipt(args.receipt, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernels-root", type=Path, default=Path(__file__).resolve().parents[2] / "kernels")
    parser.add_argument("--receipt", type=Path, default=Path("t4-kernels-receipt.json"))
    parser.add_argument("--wheel", help="Path or release URL for the V2.4 D256 wheel; omit if installed")
    parser.add_argument("--gpu", choices=("sm75", "sm89"), default="sm75")
    parser.add_argument("--sections", nargs="+", choices=("attention", "linear", "mtp"), default=["attention", "linear", "mtp"])
    parser.add_argument("--deadline", type=int, default=1500)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not 0 < args.deadline <= 1500:
        parser.error("--deadline must be in (0, 1500] seconds")
    if args.gpu == "sm89" and args.sections != ["mtp"]:
        parser.error("sm89 covers the MTP fusion only; use --sections mtp")
    paths = source_paths(args.kernels_root)
    missing = [str(path) for path in paths if not path.is_dir()]
    if missing:
        parser.error(f"missing kernel sources: {missing}")
    if args.dry_run:
        print(json.dumps({"prefill_bqk": PREFILL, "decode_bqk": DECODE, "linear_nk": ORNITH_NK,
                          "linear_m": MATMUL_ROWS, "sections": args.sections, "gpu": args.gpu}))
    else:
        run(args, paths)


if __name__ == "__main__":
    main()
