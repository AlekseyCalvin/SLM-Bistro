"""Attention implementations on MPS: torch SDPA, eager math, query-chunked SDPA, flex_attention (if it runs), and
attention-mps-torch (if installed). Prints ms per call and max |error| against an fp32 eager reference.
Run: python bench/bench_mps_attention.py"""
from __future__ import annotations

import json
import math
import sys
import time

import torch
import torch.nn.functional as F

DEV = "mps"


def sync():
    torch.mps.synchronize()


def eager(q, k, v, mask=None, causal=False):
    s = (q @ k.transpose(-1, -2)).float() * (1.0 / math.sqrt(q.shape[-1]))
    if causal:
        Lq, Lk = q.shape[-2], k.shape[-2]
        s = s.masked_fill(torch.ones(Lq, Lk, dtype=torch.bool, device=q.device).triu(Lk - Lq + 1), float("-inf"))
    if mask is not None:
        s = s.masked_fill(~mask, float("-inf")) if mask.dtype == torch.bool else s + mask.float()
    return (s.softmax(-1).to(q.dtype) @ v)


def chunked(q, k, v, mask=None, causal=False, block=512):
    Lq, Lk = q.shape[-2], k.shape[-2]
    if Lq <= block:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal and mask is None and Lq == Lk)
    out = []
    for i in range(0, Lq, block):
        qi = q[..., i:i + block, :]
        m = None if mask is None else mask[..., i:i + block, :]
        if causal:
            rows = torch.arange(i, i + qi.shape[-2], device=q.device)[:, None] + (Lk - Lq)
            cm = torch.arange(Lk, device=q.device)[None, :] <= rows
            m = cm if m is None else (m & cm if m.dtype == torch.bool else m.masked_fill(~cm, float("-inf")))
        out.append(F.scaled_dot_product_attention(qi, k, v, attn_mask=m))
    return torch.cat(out, dim=-2)


def sdpa(q, k, v, mask=None, causal=False):
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal and mask is None)


IMPLS = {"sdpa": sdpa, "eager": eager, "chunked": chunked}
try:
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention

    def flex(q, k, v, mask=None, causal=False):
        if mask is not None:
            raise NotImplementedError("bench: flex with a tensor mask")
        bm = None
        if causal:
            off = k.shape[-2] - q.shape[-2]
            bm = create_block_mask(lambda b, h, qi, ki: ki <= qi + off, None, None, q.shape[-2], k.shape[-2], device=DEV)
        return flex_attention(q, k, v, block_mask=bm)
    IMPLS["flex"] = flex
except Exception as e:
    print("flex_attention import failed:", e)
try:
    import attention_mps  # noqa: F401

    def ext(q, k, v, mask=None, causal=False):
        if causal and mask is None:
            mask = torch.zeros(q.shape[-2], k.shape[-2], device=DEV, dtype=q.dtype).masked_fill(
                torch.ones(q.shape[-2], k.shape[-2], dtype=torch.bool, device=DEV).triu(k.shape[-2] - q.shape[-2] + 1),
                float("-inf"))[None, None].expand(q.shape[0], q.shape[1], -1, -1).contiguous()
        return torch.ops.custom_ops.attention_mps_graph(q, k, v, mask)
    IMPLS["attention_mps"] = ext
except Exception:
    pass


def bench(fn, *a, n=10, **kw):
    fn(*a, **kw)
    sync()
    t = time.perf_counter()
    for _ in range(n):
        fn(*a, **kw)
    sync()
    return (time.perf_counter() - t) / n * 1e3


CASES = [  # (label, B, Hq, Hkv, Lq, Lk, D, causal, mask)
    ("decode 2k", 1, 16, 16, 1, 2048, 64, False, None),
    ("decode 8k", 1, 16, 16, 1, 8192, 128, False, None),
    ("decode 8k GQA 16/2", 1, 16, 2, 1, 8192, 128, False, None),
    ("prefill 512 causal", 1, 16, 16, 512, 512, 64, True, None),
    ("prefill 2k causal", 1, 16, 16, 2048, 2048, 64, True, None),
    ("prefill 2k causal D128", 1, 16, 16, 2048, 2048, 128, True, None),
    ("prefill 4k causal GQA", 1, 16, 4, 4096, 4096, 128, True, None),
    ("prefill 2k pad mask B4", 4, 8, 8, 2048, 2048, 64, False, "bool"),
    ("prefill 8k causal", 1, 8, 8, 8192, 8192, 64, True, None),
    ("train 1k causal fwd+bwd", 4, 12, 12, 1024, 1024, 64, True, "train"),
]

if __name__ == "__main__":
    dtypes = [getattr(torch, d) for d in (sys.argv[1:] or ["float16", "bfloat16"])]
    torch.manual_seed(0)
    for dt in dtypes:
        for label, B, Hq, Hkv, Lq, Lk, D, causal, mk in CASES:
            q = torch.randn(B, Hq, Lq, D, device=DEV, dtype=dt)
            k = torch.randn(B, Hkv, Lk, D, device=DEV, dtype=dt)
            v = torch.randn(B, Hkv, Lk, D, device=DEV, dtype=dt)
            if Hkv != Hq:   # every impl gets expanded K/V except SDPA's own GQA row
                kx, vx = k.repeat_interleave(Hq // Hkv, 1), v.repeat_interleave(Hq // Hkv, 1)
            else:
                kx, vx = k, v
            mask = None
            if mk == "bool":
                mask = torch.ones(B, 1, Lq, Lk, dtype=torch.bool, device=DEV)
                for b in range(B):
                    mask[b, ..., : (b * Lk) // 8] = False   # left padding
            row = {"case": label, "dtype": str(dt).replace("torch.", "")}
            with torch.no_grad():
                ref = eager(q.float(), kx.float(), vx.float(), mask, causal) if mk != "train" else None
            for name, fn in IMPLS.items():
                try:
                    if mk == "train":
                        qq, kk, vv = (t.clone().requires_grad_(True) for t in (q, kx, vx))

                        def step():
                            o = fn(qq, kk, vv, None, causal)
                            o.float().square().mean().backward()
                        row[name] = round(bench(step, n=5), 3)
                        continue
                    with torch.no_grad():
                        ms = bench(fn, q, kx, vx, mask, causal)
                        out = fn(q, kx, vx, mask, causal)
                    err = (out.float() - ref).abs().nan_to_num(1e9).max().item()
                    row[name] = f"{ms:.3f} ms (err {err:.1e})"
                except Exception as e:
                    row[name] = f"{type(e).__name__}: {str(e)[:60]}"
            if Hkv != Hq and mk != "train":
                try:
                    with torch.no_grad():
                        ms = bench(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=True))
                    row["sdpa enable_gqa"] = f"{ms:.3f} ms"
                except Exception as e:
                    row["sdpa enable_gqa"] = f"{type(e).__name__}: {str(e)[:60]}"
            print(json.dumps(row), flush=True)
            del q, k, v, kx, vx
            torch.mps.empty_cache()
