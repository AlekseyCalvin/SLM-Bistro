"""Model-cache bindings for rotated codebooks and age-tiered affine storage."""
from __future__ import annotations

import mlx.core as mx
from mlx_lm.models.cache import KVCache, _BaseCache

from ..kv_formats import AGE_BLOCK, AGE_MIDDLE, AGE_RECENT
from ..kernels.mlx_kv import _grow_buf
from .mlx_cache import PackedMLXCache


def make_turbo_layer(_model, _index, _count, settings):
    from mlx_vlm.models.base import scaled_dot_product_attention
    from mlx_vlm.turboquant import TurboQuantKVCache

    class FusedTurboCache(TurboQuantKVCache):
        def attend(self, queries, keys, values, *, scale, mask=None, sinks=None):
            return scaled_dot_product_attention(queries, keys, values, self, scale, mask, sinks)

    bits = settings["v_bits"]
    return FusedTurboCache(bits=bits, key_bits=settings["k_bits"], value_bits=bits)


class AgeTieredKVCache(_BaseCache):
    """Keep a small recent FP16 tail and lower precision in aligned age bands."""

    def __init__(self, group):
        self.recent = KVCache()
        self.middle = self._tier(group, 4)
        self.old = self._tier(group, 2)
        self.offset = self.old_tokens = 0

    @staticmethod
    def _tier(group, bits):
        return PackedMLXCache(dict(group=group, k_bits=bits, v_bits=bits, start=0, codec="affine"))

    @staticmethod
    def _append(tier, keys, values):
        tier.widths = keys.shape[-1], values.shape[-1]
        tier.keys = tuple(_grow_buf(a, b, tier.offset, AGE_BLOCK)
                          for a, b in zip(tier.keys or (None,) * 3, tier._encode(keys, tier.kbits)))
        tier.values = tuple(_grow_buf(a, b, tier.offset, AGE_BLOCK)
                            for a, b in zip(tier.values or (None,) * 3, tier._encode(values, tier.vbits)))
        tier.offset += keys.shape[-2]

    @staticmethod
    def _decode(tier, length):
        return (tier._decode(tier._cut(tier.keys, 0, length), tier.kbits, tier.widths[0]),
                tier._decode(tier._cut(tier.values, 0, length), tier.vbits, tier.widths[1]))

    def update_and_fetch(self, keys, values):
        self.recent.update_and_fetch(keys, values)
        self.offset += keys.shape[-2]
        recent_drop = max(0, (self.recent.offset - AGE_RECENT) // AGE_BLOCK) * AGE_BLOCK
        if recent_drop:
            k, v = self.recent.keys_and_values()
            self._append(self.middle, k[..., :recent_drop, :], v[..., :recent_drop, :])
            self.recent.keys, self.recent.values = k[..., recent_drop:, :], v[..., recent_drop:, :]
            self.recent.offset -= recent_drop
        middle_drop = max(0, (self.offset - AGE_MIDDLE) // AGE_BLOCK) * AGE_BLOCK - self.old_tokens
        if middle_drop:
            self._append(self.old, *self._decode(self.middle, middle_drop))
            keep = self.middle.offset
            self.middle.keys = tuple(mx.contiguous(x[..., middle_drop:keep, :]) for x in self.middle.keys)
            self.middle.values = tuple(mx.contiguous(x[..., middle_drop:keep, :]) for x in self.middle.values)
            self.middle.offset -= middle_drop
            self.old_tokens += middle_drop
        return None, None

    def attend(self, queries, keys, values, *, scale, mask=None, sinks=None):
        pairs = [self._decode(tier, tier.offset) for tier in (self.old, self.middle) if tier.offset]
        if self.recent.offset:
            pairs.append(self.recent.keys_and_values())
        k, v = (mx.concatenate(list(parts), axis=-2).astype(queries.dtype) for parts in zip(*pairs))
        return mx.fast.scaled_dot_product_attention(queries, k, v, scale=scale, mask=mask, sinks=sinks)

    def make_mask(self, n, window_size=None, return_array=False):
        from mlx_lm.models.cache import create_attention_mask
        return create_attention_mask(n, offset=self.offset, window_size=window_size, return_array=return_array)

    @property
    def state(self):
        packed = tuple(x for tier in (self.old, self.middle) if tier.offset for x in (*tier.keys, *tier.values))
        return packed + (self.recent.keys_and_values() if self.recent.offset else ())

    @property
    def nbytes(self):
        return self.old.nbytes + self.middle.nbytes + self.recent.nbytes

    def size(self):
        return self.offset

    def empty(self):
        return self.offset == 0

    def is_trimmable(self):
        return False


def make_age_layer(_model, _index, _count, settings):
    return AgeTieredKVCache(settings["group"])
