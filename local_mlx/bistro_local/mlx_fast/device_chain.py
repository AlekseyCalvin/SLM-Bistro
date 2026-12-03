"""Device-side draft chains: pick a token on the GPU, confirm it on the host.

Follows `MTPLX-main/mtplx/qwen4_draft_device_chain.py` (Apache-2.0, Copyright
2026 Youssof Altoukhi; "Powered by MTPLX", https://github.com/youssofal/mtplx),
reduced to what an MTP draft needs.

The problem it removes: a sampled draft loop is serial because depth `d+1`'s
forward consumes the token depth `d` drew, and that draw waits on an `mx.eval`
of the whole vocab row. The chain draws the depth's uniform on the host,
computes the nucleus filter and inverse-CDF pick *lazily on the device*, and
feeds the pick straight into the next depth's embedding, so all depths
materialise in one `mx.eval`.

Exactness: the proposal distribution `q` is ours; speculative verification
samples the *target* `p` and emits only tokens drawn from `p` (accept iff the
target draw equals the draft, otherwise resample), so the emitted sequence's
law is `p` whatever `q` is. The host still re-derives every pick in float64 to
report device/host agreement (`confirm`); a disagreement cuts the chain and
the caller falls back to a serial read for that depth.
"""
from __future__ import annotations

import numpy as np

import mlx.core as mx

from . import bump


def uniforms(n: int):
    return mx.random.uniform(0.0, 1.0, (int(n),))


def support(logits, *, temperature: float = 1.0, top_k: int = 0):
    """`(ids, probs)` of the draft support, value-desc and id-asc ordered."""
    row = logits.reshape(-1).astype(mx.float32)
    temp = max(float(temperature), 1e-5)
    scaled = row * (1.0 / temp)
    k = int(top_k) if 0 < int(top_k) < int(row.shape[0]) else int(row.shape[0])
    if k < int(row.shape[0]):
        keep = mx.argpartition(-scaled, kth=k - 1)[:k]
    else:
        keep = mx.arange(int(row.shape[0]))
    vals = mx.take(scaled, keep)
    probs = mx.exp(vals - mx.logsumexp(vals))
    order = mx.argsort(-probs)
    return mx.take(keep, order), mx.take(probs, order)


def pick_lazy(ids, probs, uniform, *, top_p: float = 1.0):
    """Lazy inverse-CDF pick over the value-desc support, ids ascending first."""
    p = probs
    if 0.0 < float(top_p) < 1.0:
        before = mx.cumsum(p) - p
        p = mx.where(before < float(top_p), p, 0.0)
    order = mx.argsort(ids)
    ids = mx.take(ids, order)
    p = mx.take(p, order)
    cdf = mx.cumsum(p)
    cdf = cdf / cdf[-1]
    idx = mx.minimum(mx.sum(cdf <= uniform), int(ids.shape[0]) - 1)
    return mx.take(ids, idx)


def confirm(ids, probs, uniform: float, *, top_p: float = 1.0) -> int:
    """The same pick in host float64 (the authority for the receipt)."""
    ids_np = np.asarray(ids, dtype=np.int64).reshape(-1)
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    if 0.0 < float(top_p) < 1.0:
        before = np.concatenate(([0.0], np.cumsum(p[:-1])))
        p = np.where(before < float(top_p), p, 0.0)
    order = np.argsort(ids_np, kind="stable")
    ids_np, p = ids_np[order], p[order]
    total = p.sum()
    if not np.isfinite(total) or total <= 0:
        return -1
    cdf = np.cumsum(p) / total
    return int(ids_np[min(int(np.searchsorted(cdf, float(uniform), side="right")), ids_np.shape[0] - 1)])


def greedy(logits) -> mx.array:
    """Lazy argmax token id, shaped (1,) for an embedding lookup."""
    bump("chain", "greedy")
    return mx.argmax(logits.reshape(-1)).reshape(1)
