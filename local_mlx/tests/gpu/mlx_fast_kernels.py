"""Receipts for the M3 ports of MTPLX's verify kernels (kernels + timing).

Run on a Metal host:

    local_mlx/.venv/bin/python local_mlx/tests/gpu/mlx_fast_kernels.py --json OUT.json

Correctness is checked against the stock MLX operation, in the same dtype, on
the same inputs:

  * verify qmm: `QuantizedLinear(x)` vs the split-K kernel, per promoted shape;
  * packed GQA: `mx.fast.scaled_dot_product_attention(..., mask="causal")` vs
    the two-pass packed kernel over capacity-padded KV buffers;
  * fused add+RMSNorm: the stock `(x + r, rms_norm(...))` pair, exact equality.

Timing interleaves the arms and repeats each op inside one graph, so a
per-dispatch CPU cost does not masquerade as kernel time. Every number is
written to the JSON receipt.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time

import mlx.core as mx
import mlx.nn as nn

from bistro_local.mlx_fast import fused_norm as FN
from bistro_local.mlx_fast import sdpa_gqa_packed as GQA
from bistro_local.mlx_fast import verify_qmm as VQ


def bench(run, reps: int = 10, samples: int = 8, warm: int = 2) -> float:
    for _ in range(warm):
        mx.eval(run())
    mx.synchronize()
    times = []
    for _ in range(samples):
        t = time.perf_counter()
        mx.eval(run())
        mx.synchronize()
        times.append(time.perf_counter() - t)
    return statistics.median(times) * 1e3 / reps


def _module(K, N, bits, gs, dtype, bias=False):
    ql = nn.QuantizedLinear(K, N, bias=bias, group_size=gs, bits=bits)
    w, s, *b = mx.quantize(mx.random.normal((N, K)).astype(dtype), gs, bits)
    ql.weight, ql.scales = w, s
    ql.biases = b[0] if b else None
    if bias:
        ql.bias = mx.zeros((N,), dtype=dtype)
    return ql


def _km(bits, gs, K, N, m, dtype):
    ql = _module(K, N, bits, gs, dtype)
    x = mx.random.normal((1, m, K)).astype(dtype)
    a = ql(x).astype(mx.float32)
    y = VQ.fast_qmm(x, ql)
    if y is None:
        return {"engaged": False}
    b = y.astype(mx.float32)
    mx.eval(a, b)
    import numpy as np

    aa, bb = np.array(a), np.array(b)
    return {"engaged": True, "max_abs": float(np.abs(aa - bb).max()),
            "max_rel": float(np.abs(aa - bb).max() / (np.abs(aa).max() + 1e-9)),
            "top1": float((aa.argmax(-1) == bb.argmax(-1)).mean())}


def qmm_section(dtype) -> dict:
    cases = []
    for bits, gs in ((4, 64), (6, 64), (8, 64), (4, 128), (4, 32)):
        for K, N in ((4096, 4096), (4096, 12288), (2048, 2048)):
            for m in (2, 3, 4, 5, 6, 7, 8):
                r = _km(bits, gs, K, N, m, dtype)
                r.update(bits=bits, group_size=gs, K=K, N=N, rows=m, fast_shape=VQ.fast_shape(bits, m))
                cases.append(r)
    timing = []
    for bits, gs, K, N in ((4, 64, 4096, 4096), (4, 64, 4096, 12288), (6, 64, 4096, 12288)):
        ql = _module(K, N, bits, gs, dtype)
        for m in (2, 4, 6, 8):
            x = mx.random.normal((1, m, K)).astype(dtype)
            stock = bench(lambda: [ql(x) for _ in range(10)])
            if VQ.fast_qmm(x, ql) is None:
                timing.append({"bits": bits, "K": K, "N": N, "rows": m, "stock_ms": stock, "fast_ms": None})
                continue
            fast = bench(lambda: [VQ.fast_qmm(x, ql) for _ in range(10)])
            timing.append({"bits": bits, "K": K, "N": N, "rows": m, "stock_ms": stock, "fast_ms": fast,
                           "ratio": stock / fast})
    engaged = [c for c in cases if c.get("engaged")]
    # fair alignment (AGENTS.md §16.14): top-1 plus a relative-error bound one
    # dtype epsilon wide, not a bit-exactness check
    tol = 1e-2 if dtype == mx.bfloat16 else 2e-3
    bad = [c for c in engaged if c["top1"] < 0.999 or c["max_rel"] > tol]
    return {"cases": cases, "timing": timing, "bad": bad,
            "max_rel": max((c["max_rel"] for c in engaged), default=0.0),
            "min_top1": min((c["top1"] for c in engaged), default=1.0)}


def gqa_section(dtype) -> dict:
    cases = []
    timing = []
    for hq, hk, D in ((16, 4, 256), (8, 2, 128), (32, 8, 64)):
        for S in (1024, 4096, 16384):
            for q in (2, 3, 4, 5, 8):
                qq = mx.random.normal((1, hq, q, D)).astype(dtype)
                K = mx.random.normal((1, hk, S, D)).astype(dtype)
                V = mx.random.normal((1, hk, S, D)).astype(dtype)
                scale = D ** -0.5
                ref = mx.fast.scaled_dot_product_attention(qq, K, V, scale=scale, mask="causal").astype(mx.float32)
                out = GQA.sdpa_gqa_packed(qq, K, V, S, scale)
                if out is None:
                    cases.append({"engaged": False, "hq": hq, "hk": hk, "D": D, "S": S, "q": q})
                    continue
                import numpy as np

                d = np.abs(np.array(ref) - np.array(out.astype(mx.float32)))
                cases.append({"engaged": True, "hq": hq, "hk": hk, "D": D, "S": S, "q": q,
                              "max_abs": float(d.max()), "ref_scale": float(abs(np.array(ref)).max())})
                if hq in (16, 8) and q in (4, 8) and S in (4096, 16384):
                    stock = bench(lambda: [mx.fast.scaled_dot_product_attention(qq, K, V, scale=scale, mask="causal")
                                           for _ in range(6)], reps=6)
                    fast = bench(lambda: [GQA.sdpa_gqa_packed(qq, K, V, S, scale) for _ in range(6)], reps=6)
                    timing.append({"hq": hq, "hk": hk, "D": D, "S": S, "q": q, "stock_ms": stock,
                                   "fast_ms": fast, "ratio": stock / fast})
    engaged = [c for c in cases if c.get("engaged")]
    tol = 2e-3 if dtype == mx.bfloat16 else 2e-4
    bad = [c for c in engaged if c["max_abs"] > tol * max(1.0, c["ref_scale"] / 0.2)]
    return {"cases": cases, "timing": timing, "bad": bad,
            "max_abs": max((c["max_abs"] for c in engaged), default=0.0)}


def norm_section(dtype) -> dict:
    import numpy as np

    cases = []
    timing = []
    for hidden in (1024, 2048, 3072, 4096, 5120):
        for rows in (1, 2, 4, 8):
            x = mx.random.normal((1, rows, hidden)).astype(dtype)
            r = mx.random.normal((1, rows, hidden)).astype(dtype)
            w = (mx.random.normal((hidden,)) * 0.1 + 1).astype(dtype)
            h0 = x + r
            n0 = mx.fast.rms_norm(h0, w, 1e-6)
            h1, n1 = FN.fused_add_rmsnorm(x, r, w, 1e-6)
            mx.eval(h0, n0, h1, n1)
            exact_h = bool(np.array((h0 == h1).all()))
            diff = float(np.abs(np.array(n0.astype(mx.float32)) - np.array(n1.astype(mx.float32))).max())
            cases.append({"hidden": hidden, "rows": rows, "h_exact": exact_h, "norm_max_abs": diff})
            if rows in (1, 4):
                stock = bench(lambda: [(lambda h: mx.fast.rms_norm(h, w, 1e-6))(x + r) for _ in range(30)], reps=30)
                fast = bench(lambda: [FN.fused_add_rmsnorm(x, r, w, 1e-6) for _ in range(30)], reps=30)
                timing.append({"hidden": hidden, "rows": rows, "stock_ms": stock, "fast_ms": fast,
                               "ratio": stock / fast})
    return {"cases": cases, "timing": timing,
            "all_exact": all(c["h_exact"] and c["norm_max_abs"] == 0.0 for c in cases)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="")
    ap.add_argument("--dtype", default="float16", choices=("float16", "bfloat16"))
    args = ap.parse_args()
    if not mx.metal.is_available():
        print("no Metal device")
        return 2
    from p1_matrix import lock   # the shared GPU lock (Round B rule)

    lease = lock()
    try:
        return _run(args)
    finally:
        lease.rmdir()


def _run(args) -> int:
    dtype = mx.float16 if args.dtype == "float16" else mx.bfloat16
    mx.random.seed(0)
    out = {"dtype": args.dtype, "device": str(mx.default_device()),
           "qmm": qmm_section(dtype), "gqa": gqa_section(dtype), "norm": norm_section(dtype)}
    q = out["qmm"]
    print(f"qmm: {len([c for c in q['cases'] if c.get('engaged')])} engaged, max_rel {q['max_rel']:.2e}, "
          f"min_top1 {q['min_top1']:.3f}, bad {len(q['bad'])}")
    for t in q["timing"]:
        if t.get("fast_ms"):
            print(f"  bits{t['bits']} N{t['N']} m{t['rows']}: stock {t['stock_ms']:.3f} fast {t['fast_ms']:.3f} "
                  f"({t['ratio']:.2f}x)")
    g = out["gqa"]
    print(f"gqa: max_abs {g['max_abs']:.3g}, bad {len(g['bad'])}")
    for t in g["timing"]:
        print(f"  hq{t['hq']} S{t['S']} q{t['q']}: stock {t['stock_ms']:.3f} packed {t['fast_ms']:.3f} "
              f"({t['ratio']:.2f}x)")
    n = out["norm"]
    print(f"norm: exact {n['all_exact']}")
    for t in n["timing"]:
        print(f"  hidden{t['hidden']} rows{t['rows']}: stock {t['stock_ms']:.4f} fused {t['fast_ms']:.4f} "
              f"({t['ratio']:.2f}x)")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=1)
        print("receipt:", args.json)
    ok = not q["bad"] and not g["bad"] and n["all_exact"]
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
