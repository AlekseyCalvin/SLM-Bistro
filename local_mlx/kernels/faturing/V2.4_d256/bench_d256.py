"""SDPA oracle and D256 CUDA-graph microbench, runnable after wheel install."""

import argparse
import json
import statistics
import time

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

SCALE = 0.0625


def qkv(batch, sq, sk, q_heads=16, kv_heads=4, dim=256):
    return tuple(
        torch.randn(batch, length, heads, dim, dtype=torch.float16, device="cuda")
        for length, heads in ((sq, q_heads), (sk, kv_heads), (sk, kv_heads))
    )


def sdpa_reference(q, k, v, causal, scale=SCALE, *, efficient=False):
    """Contiguous [B,S,H,D], bottom-right mask for rectangular attention."""
    q = q.transpose(1, 2)
    repeat = q.shape[1] // k.shape[2]
    k, v = (x.transpose(1, 2).repeat_interleave(repeat, dim=1) for x in (k, v))
    return sdpa_prepared(q, k, v, causal, scale, efficient=efficient)


def sdpa_prepared(q, k, v, causal, scale, *, efficient=False):
    sq, sk = q.shape[-2], k.shape[-2]
    mask = None
    if causal and sq not in (1, sk):
        q_pos = torch.arange(sq, device=q.device) + sk - sq
        k_pos = torch.arange(sk, device=q.device)
        mask = k_pos[None, :] <= q_pos[:, None]
    backend = SDPBackend.EFFICIENT_ATTENTION if efficient else SDPBackend.MATH
    with sdpa_kernel(backend):
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=causal and sq == sk, scale=scale,
        )
    return out.transpose(1, 2)


def probability_values(v):
    """Write one-hot V. For Sk > D, this projects probabilities into D buckets."""
    sk, dim = v.shape[1], v.shape[-1]
    buckets = torch.arange(sk, device=v.device) % dim
    values = torch.zeros(sk, dim, device=v.device, dtype=v.dtype)
    values.scatter_(1, buckets[:, None], 1)
    return values[None, :, None, :].expand_as(v).contiguous()


def probability_kl(reference, actual):
    """KL of softmax rows (or their bucket marginals), excluding fully masked rows."""
    p, q = reference.float(), actual.float()
    valid = p.sum(-1) > 0
    p, q = p[valid], q[valid]
    if not p.numel():
        return {"mean": 0.0, "max": 0.0}
    p = p / p.sum(-1, keepdim=True)
    q = q.clamp_min(1e-12)
    q = q / q.sum(-1, keepdim=True)
    rows = (p * (p.clamp_min(1e-12).log() - q.log())).sum(-1).clamp_min(0)
    return {"mean": rows.mean().item(), "max": rows.max().item()}


def time_graphs(arms, *, samples=7, repeats=5):
    """Warm, capture, then interleave CUDA-event replay timings."""
    torch.cuda.synchronize()
    graphs, held, warm, capture, medians = {}, {}, {}, {}, {}
    for name, fn in arms.items():
        start = time.perf_counter()
        held[name] = fn()
        torch.cuda.synchronize()
        warm[name] = time.perf_counter() - start
        graph = torch.cuda.CUDAGraph()
        start = time.perf_counter()
        with torch.cuda.graph(graph):
            held[name] = fn()
        torch.cuda.synchronize()
        capture[name] = time.perf_counter() - start
        graphs[name] = graph
        medians[name] = []
    start_event = torch.cuda.Event(enable_timing=True)
    stop_event = torch.cuda.Event(enable_timing=True)
    for sample in range(samples):
        ordered = list(graphs) if sample % 2 == 0 else list(reversed(graphs))
        for name in ordered:
            start_event.record()
            for _ in range(repeats):
                graphs[name].replay()
            stop_event.record()
            stop_event.synchronize()
            medians[name].append(start_event.elapsed_time(stop_event) / repeats)
    return {
        name: {
            "warm_call_s": warm[name], "graph_capture_s": capture[name],
            "median_ms": statistics.median(ms), "min_ms": min(ms), "max_ms": max(ms),
        }
        for name, ms in medians.items()
    }


def attention_case(fa, batch, sq, sk, causal=True):
    torch.cuda.reset_peak_memory_stats()
    q, k, v = qkv(batch, sq, sk)
    out, lse = fa.allocate_fwd_buffers(q)
    repeat = q.shape[2] // k.shape[2]
    qt = q.transpose(1, 2)
    kt, vt = (x.transpose(1, 2).repeat_interleave(repeat, dim=1) for x in (k, v))

    def run_fa():
        return fa.flash_attn_func_into(q, k, v, out, lse, softmax_scale=SCALE, causal=causal)

    def run_sdpa():
        return sdpa_prepared(qt, kt, vt, causal, SCALE, efficient=True)

    # Efficient SDPA keeps the full prefill reference within VRAM.
    expected = run_sdpa()
    candidate = run_fa()
    torch.testing.assert_close(candidate, expected, rtol=3e-3, atol=3e-3)
    error = (candidate.float() - expected.float()).abs().max().item()
    del expected

    # Test actual probabilities via one-hot V, using the same output kernel.
    # Long prefill uses representative rows. A single query at the end of
    # each selected causal prefix has the same support as in the full call.
    torch.cuda.synchronize()
    lse_error = 0.0
    kl_rows = []
    for index in sorted({0, sq // 2, sq - 1}):
        allowed = min(sk, sk - sq + index + 1) if causal else sk
        if allowed <= 0:
            continue
        qi = q[:, index:index + 1].contiguous()
        ki = k[:, :allowed].contiguous()
        values = probability_values(v[:, :allowed])
        pi, li = fa.allocate_fwd_buffers(qi)
        fa.flash_attn_func_into(qi, ki, values, pi, li, softmax_scale=SCALE, causal=False)
        ref = sdpa_reference(qi, ki, values, False)
        kl_rows.append(probability_kl(ref, pi))
        # LSE checks raw QK scores on the full-call row, independent of V.
        qg = qi.squeeze(1).reshape(batch, k.shape[2], repeat, q.shape[-1]).float()
        logits = torch.matmul(qg, ki.transpose(1, 2).float().transpose(-1, -2)) * SCALE
        lse_ref = logits.logsumexp(dim=-1).reshape(batch, q.shape[2])
        lse_error = max(lse_error, (lse[:, :, index] - lse_ref).abs().max().item())
    kl = {"mean": statistics.mean(x["mean"] for x in kl_rows), "max": max(x["max"] for x in kl_rows)}
    if kl["mean"] > 0.08 or kl["max"] > 0.12 or lse_error > 3e-3:
        raise AssertionError(f"D256 softmax mismatch: KL={kl}, LSE max error={lse_error}")
    timings = time_graphs({"faturing": run_fa, "sdpa_efficient": run_sdpa}, repeats=3)
    for result in timings.values():
        result["query_tokens_per_s"] = 1000 * batch * sq / result["median_ms"]
    return {
        "batch": batch, "sq": sq, "sk": sk, "causal": causal,
        "abs_max": error, "lse_abs_max": lse_error, "softmax_kl": kl,
        "softmax_kl_scope": "exact rows" if sk <= q.shape[-1] else "sampled rows, 256-bucket marginals",
        "timings": timings,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }


def main():
    import flash_attention_interface as fa

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--non-causal", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(256)
    with torch.inference_mode():
        for sq, sk in ((1024, 1024), (4096, 4096), (16384, 16384), (1, 4096), (1, 32768)):
            print(json.dumps(attention_case(fa, args.batch, sq, sk, not args.non_causal)), flush=True)


if __name__ == "__main__":
    main()
