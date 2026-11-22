"""Torch-CPU quantization schemes vs MLX at 7B layer shapes, with weights too large for the caches.

Builds L distinct Llama-7B-shaped layers (q, k, v, o: 4096x4096; gate, up: 11008x4096; down: 4096x11008) per scheme,
times one decode pass (M=1) and one 128-token prefill chunk over them, and reports the per-layer time scaled to 32
layers (attention math, norms and the head are left out). Run: python bench/bench_cpu_quant.py [layers] [threads...]
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bistro import cpu_kernels as CK  # noqa: E402
from bistro_local import cpu_quant as CQ  # noqa: E402

CQ.install()
H, I = 4096, 11008
SHAPES = [(H, H)] * 4 + [(I, H)] * 2 + [(H, I)]   # [out, in]
L = int(sys.argv[1]) if len(sys.argv) > 1 else 3
THREADS = [int(t) for t in sys.argv[2:]] or [4]


def timeit(fn, n):
    fn()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t) / n


def build(kind):
    mods = []
    for _ in range(L):
        for N, K in SHAPES:
            w = torch.randn(N, K) * 0.02
            lin = torch.nn.Linear(K, N, bias=False)
            lin.weight.data = w
            if kind == "bf16":
                m = lin.to(torch.bfloat16)
            elif kind == "dynamic_int8":
                m = torch.nn.Sequential(lin)
                CK.dynamic_int8_inplace(m)
            else:
                m = CK.SCHEMES[kind].from_linear(lin)
            mods.append(m)
            del w, lin
    gc.collect()
    return mods


def nbytes(mods):
    seen, n = set(), 0
    for m in mods:
        for t in list(m.parameters()) + list(m.buffers()):
            if id(t) not in seen:
                seen.add(id(t))
                n += t.numel() * t.element_size()
        for sub in m.modules():   # torch.ao dynamic Linear keeps its packed weight outside params/buffers
            if isinstance(sub, torch.ao.nn.quantized.dynamic.Linear):
                n += sub.weight().int_repr().numel() + 8 * sub.out_features
    return n


def run_torch(kind, threads):
    torch.set_num_threads(threads)
    mods = build(kind)
    dt = torch.bfloat16 if kind == "bf16" or kind.endswith("weight_only") else torch.float32
    x1 = {K: torch.randn(1, K, dtype=dt) for K in (H, I)}
    xp = {K: torch.randn(128, K, dtype=dt) for K in (H, I)}
    pairs = list(zip(mods, [K for _, K in SHAPES] * L))
    with torch.inference_mode():
        dec = timeit(lambda: [m(x1[K]) for m, K in pairs], 10) / L
        pre = timeit(lambda: [m(xp[K]) for m, K in pairs], 2) / L
    size = nbytes(mods) / L
    del mods, pairs
    gc.collect()
    return dict(kind=kind, threads=threads, layer_ms=dec * 1e3, gbs=size / dec / 1e9, prefill_layer_ms=pre * 1e3,
                gb_7b=size * 32 / 1e9, tok_s_7b=1 / (dec * 32), prefill_tok_s_7b=128 / (pre * 32))


def run_mlx(bits):
    import mlx.core as mx
    ws = []
    for _ in range(L):
        for N, K in SHAPES:
            q = mx.quantize((mx.random.normal((N, K)) * 0.02).astype(mx.bfloat16), group_size=64, bits=bits)
            mx.eval(q)
            ws.append((q[0], q[1], q[2], K))
    x1 = {K: mx.random.normal((1, K)).astype(mx.bfloat16) for K in (H, I)}
    xp = {K: mx.random.normal((128, K)).astype(mx.bfloat16) for K in (H, I)}

    def pas(x):
        out = [mx.quantized_matmul(x[K], w, s, b, transpose=True, group_size=64, bits=bits) for w, s, b, K in ws]
        mx.eval(out)
    dec = timeit(lambda: pas(x1), 10) / L
    pre = timeit(lambda: pas(xp), 2) / L
    size = sum(a.nbytes for t in ws for a in t[:3]) / L
    del ws
    mx.clear_cache()
    return dict(kind=f"MLX q{bits} (GPU)", threads=0, layer_ms=dec * 1e3, gbs=size / dec / 1e9,
                prefill_layer_ms=pre * 1e3, gb_7b=size * 32 / 1e9, tok_s_7b=1 / (dec * 32), prefill_tok_s_7b=128 / (pre * 32))


if __name__ == "__main__":
    rows = []
    jobs = [(run_mlx, b) for b in (4, 8)]   # MLX first: right after the torch rows it measured at half speed
    kinds = ["bf16", "int8_weight_only", "int4_weight_only", "dynamic_int8"] + ([CQ.NAME] if CQ.available() else [])
    jobs += [(run_torch, k, th) for th in THREADS for k in kinds]
    for fn, *args in jobs:
        r = fn(*args)
        rows.append(r)
        print(json.dumps(r), flush=True)
    print(f"\n{'scheme':24s} {'thr':>3s} {'7B GB':>6s} {'ms/layer':>8s} {'GB/s':>6s} {'7B tok/s':>8s} {'7B prefill tok/s':>16s}")
    for r in rows:
        print(f"{r['kind']:24s} {r['threads']:3d} {r['gb_7b']:6.2f} {r['layer_ms']:8.3f} {r['gbs']:6.1f} "
              f"{r['tok_s_7b']:8.2f} {r['prefill_tok_s_7b']:16.1f}")
