"""The lfm3-kv800 "800h" KV cache rules for LFM3-1.7B on MLX, as a quality simulation.

lfm3-kv800 (riceharvest/lfm3-kv800, darioooooo0o/LFM3-1.7B-Base-KV800) keeps about 800 bytes of attention cache per
token instead of 12,288. Of LFM3's six full-attention layers it changes two (2 and 18) into 4 sink tokens plus the
newest 256, and in the other four (6, 10, 14, 22) replaces keys and values older than the exact window by:
  K: 2-bit asymmetric per channel over aligned 256-token groups, before RoPE, fp8 e4m3 low/scale per (head, channel);
  V: 1-bit per token over 256-dim groups (two heads) after a per-head 128x128 Hadamard rotation, fp8 low/scale.
Group g is quantized once the cache holds 256 g + 384 tokens, so the newest 128 to 383 tokens stay exact.

Here the quantized groups are stored dequantized (the same values the kv800 kernels compute with), so outputs match
what the 800h cache would give while memory stays that of a normal cache: it answers "what does this rule cost on my
task?" before anyone writes Metal kernels for it. Keys come from the cache post-RoPE; a group is rotated back to
pre-RoPE, quantized, and rotated forward again (RoPE is a per-position rotation, so this equals quantizing the
pre-RoPE keys). fp8 rounding of the scales is emulated. Batch 1, text prompts shorter than the 260-token window in
the first prefill chunk (longer prompts are fine on the four quantized layers; the window layers then rely on
mlx-vlm's rotating-cache mask).
"""
from __future__ import annotations

import mlx.core as mx

QUANT_LAYERS, WINDOW_LAYERS = (6, 10, 14, 22), (2, 18)
BLK, LAG, NSINK, WIN = 256, 128, 4, 256


def _f8(x):
    """Round to float8 e4m3 (3 mantissa bits, max 448), keeping the float32 type."""
    a = mx.abs(x)
    e = mx.floor(mx.log2(mx.maximum(a, 2.0 ** -9)))
    q = mx.power(2.0, mx.maximum(e, -6.0) - 3.0)
    return mx.clip(mx.round(x / q) * q, -448.0, 448.0)


def _hadamard(n=128):
    h = mx.array([[1.0]])
    while h.shape[0] < n:
        h = mx.concatenate([mx.concatenate([h, h], 1), mx.concatenate([h, -h], 1)], 0)
    return h / n ** 0.5


_H = None


def fake_quant_k(k):
    """k (B, H, 256, D) pre-RoPE -> 2-bit per (head, channel) over the 256 tokens, dequantized."""
    x = k.astype(mx.float32)
    lo, hi = x.min(axis=2, keepdims=True), x.max(axis=2, keepdims=True)
    lo8 = _f8(lo)
    sc8 = mx.maximum(_f8(mx.maximum((hi - lo) / 3, 1e-8)), 1e-8)
    c = mx.clip(mx.round((x - lo8) / sc8), 0, 3)
    return (c * sc8 + lo8).astype(k.dtype)


def fake_quant_v(v):
    """v (B, H, T, D) -> Hadamard per head, 1-bit per token over pairs of heads, dequantized and rotated back."""
    global _H
    if _H is None:
        _H = _hadamard(v.shape[-1])
    B, H, T, D = v.shape
    y = v.astype(mx.float32) @ _H                                    # (B, H, T, D)
    g = y.transpose(0, 2, 1, 3).reshape(B, T, H // 2, 2 * D)        # (B, T, groups, 256)
    lo, hi = g.min(axis=-1, keepdims=True), g.max(axis=-1, keepdims=True)
    lo8 = _f8(lo)
    sc8 = mx.maximum(_f8(mx.maximum(hi - lo, 1e-8)), 1e-8)
    b = mx.clip(mx.round((g - lo8) / sc8), 0, 1)
    d = (b * sc8 + lo8).reshape(B, T, H, D).transpose(0, 2, 1, 3)
    return (d @ _H).astype(v.dtype)


def _cache_classes():
    from mlx_vlm.models.cache import KVCache, RotatingKVCache
    return KVCache, RotatingKVCache


def make_kv800_cache(rope):
    KVCache, _ = _cache_classes()

    class KV800Cache(KVCache):
        """A KV cache that rewrites each complete 256-token group by the 800h rule once it leaves the exact window."""

        def __init__(self):
            super().__init__()
            self.done = 0          # groups already rewritten

        def update_and_fetch(self, keys, values):
            k, v = super().update_and_fetch(keys, values)
            n = self.offset
            target = max(0, (n - LAG) // BLK)       # group g is due once n >= 256 g + 384
            if target > self.done:
                s, e = self.done * BLK, target * BLK
                pos = mx.arange(s, e)
                kk = self.keys[..., s:e, :]
                pre = rope(kk, position_ids=-pos)   # rotate back to pre-RoPE
                q = _per_groups(pre, fake_quant_k)
                self.keys[..., s:e, :] = rope(q, position_ids=pos)
                self.values[..., s:e, :] = fake_quant_v(self.values[..., s:e, :])
                self.done = target
                k, v = self.keys[..., :n, :], self.values[..., :n, :]
            return k, v

    return KV800Cache()


def _per_groups(x, fn):
    """Apply fn to each aligned 256-token slice of x (B, H, T, D), T a multiple of 256."""
    parts = [fn(x[..., i:i + BLK, :]) for i in range(0, x.shape[2], BLK)]
    return mx.concatenate(parts, axis=2) if len(parts) > 1 else parts[0]


def install(model) -> dict:
    """Make the language model's caches follow the 800h rule. Returns what was changed; `remove()` undoes it."""
    lm = getattr(model, "language_model", model)
    layers = lm.layers
    full = [i for i, l in enumerate(layers) if getattr(l, "layer_type", "") == "full_attention"]
    if full != [2, 6, 10, 14, 18, 22]:
        raise ValueError(f"the 800h layout is defined for LFM3-1.7B (full attention at 2, 6, 10, 14, 18, 22), not {full}")
    _, RotatingKVCache = _cache_classes()
    original = lm.make_cache

    def make_cache():
        caches = original()
        for i in WINDOW_LAYERS:
            caches[i] = RotatingKVCache(max_size=NSINK + WIN, keep=NSINK)
        for i in QUANT_LAYERS:
            caches[i] = make_kv800_cache(layers[i].self_attn.rope if hasattr(layers[i], "self_attn") else layers[i].attn.rope)
        return caches

    lm.make_cache = make_cache
    lm._kv800_original = original
    return {"window": WINDOW_LAYERS, "quantized": QUANT_LAYERS, "bytes_per_token": 800}


def remove(model) -> None:
    lm = getattr(model, "language_model", model)
    if hasattr(lm, "_kv800_original"):
        lm.make_cache = lm._kv800_original
        del lm._kv800_original
