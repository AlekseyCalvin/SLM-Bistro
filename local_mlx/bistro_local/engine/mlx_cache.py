"""Asymmetric packed cache storage with chronological sliding masks.

Returns ordinary arrays to attention, including models that call SDPA directly or use sinks.
The accelerated symmetric and extension formats can supply their own attention dispatch.
"""
from __future__ import annotations

import copy
import io
import sys
from functools import lru_cache

import mlx.core as mx
from mlx_lm.models import cache as lm_cache
from .kv_store import DiskPages, PAGE_TOKENS


class PackedMLXCache(lm_cache._BaseCache):
    def __init__(self, settings, window=0, keep=0):
        self.window = window
        self.keep = keep
        self.offset = 0
        self.widths = (0, 0)
        self.group = settings["group"]
        self.kbits, self.vbits = settings["k_bits"], settings["v_bits"]
        self.start = settings["start"]
        self.codec = settings["codec"]
        self.converted = not self.start or self.kbits == self.vbits == 16
        self.keys = self.values = None
        self.resident_tokens = settings.get("resident_tokens") if not window else None
        self.disk = None
        self.spilled = []

    def _encode(self, x, bits, turbo=False):
        if bits == 16:
            return (x,)
        if turbo:
            return self._turbo_encode(x, bits)
        width = (x.shape[-1] + self.group - 1) // self.group * self.group
        extra = width - x.shape[-1]
        if extra:
            x = mx.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, extra)])
        return mx.quantize(x, bits=bits, group_size=self.group)

    def _decode(self, x, bits, width, turbo=False):
        if bits == 16 or len(x) == 1:
            return x[0]
        if turbo:
            return self._turbo_decode(x, bits, width)
        return mx.dequantize(*x, bits=bits, group_size=self.group, dtype=x[1].dtype)[..., :width]

    def _turbo_encode(self, x, bits):
        from .kv_codebook import centroid_values

        dtype = x.dtype
        width = 1 << (x.shape[-1] - 1).bit_length()
        x = mx.pad(x.astype(mx.float32), [(0, 0)] * (x.ndim - 1) + [(0, width - x.shape[-1])])
        norm = mx.linalg.norm(x, axis=-1, keepdims=True)
        levels = mx.array(centroid_values(bits))
        edges = (levels[:-1] + levels[1:]) / 2
        signs = _signs(width)
        transformed = mx.hadamard_transform(x * signs) / mx.maximum(norm, 1e-12) * width**.5
        indices = (transformed[..., None] > edges).sum(-1).astype(mx.uint32)
        reconstruction = mx.linalg.norm(levels[indices], axis=-1, keepdims=True)
        return _pack(indices, bits), (norm / mx.maximum(reconstruction, 1e-12)).astype(dtype)

    def _turbo_decode(self, x, bits, width):
        from .kv_codebook import centroid_values

        packed, scale = x
        codes = _unpack(packed, bits)
        restored = mx.hadamard_transform(mx.array(centroid_values(bits))[codes])
        return (restored * _signs(codes.shape[-1]) * scale)[..., :width].astype(scale.dtype)

    def _cut(self, side, lo, hi):
        return tuple(x[..., lo:hi, :] for x in side)

    def _join(self, left, right):
        if left is None:
            return right
        if right is None:
            return left
        return tuple(mx.concatenate((a, b), axis=-2) for a, b in zip(left, right))

    def _tail(self, left, last):
        if left is None or left[0].shape[-2] <= self.keep + last:
            return left
        end = left[0].shape[-2]
        head = self._cut(left, 0, self.keep) if self.keep else None
        return self._join(head, self._cut(left, end - last, end))

    def update_and_fetch(self, keys, values):
        q = keys.shape[-2]
        self.widths = (keys.shape[-1], values.shape[-1])
        if not self.window and self.keys is not None:
            tail_len = self.keys[0].shape[-2]
            if self.spilled:
                spilled_tokens = len(self.spilled) * PAGE_TOKENS
                if self.offset < spilled_tokens:
                    raise ValueError("PackedMLXCache offset rewound behind spilled disk pages")
                keep_tail = self.offset - spilled_tokens
                if keep_tail < tail_len:
                    self.keys = self._cut(self.keys, 0, keep_tail)
                    self.values = self._cut(self.values, 0, keep_tail)
            elif self.offset == 0:
                self.keys = self.values = None
            elif self.offset < tail_len:
                self.keys = self._cut(self.keys, 0, self.offset)
                self.values = self._cut(self.values, 0, self.offset)
        self.offset += q
        if not self.converted and self.offset >= self.start:
            self.converted = True
            if self.keys is not None:
                self.keys = self._encode(self.keys[0], self.kbits)
                self.values = self._encode(self.values[0], self.vbits, self.codec == "turbo")
        kb, vb = (self.kbits, self.vbits) if self.converted else (16, 16)
        history = max(0, self.window - self.keep - 1)
        prior_k = self._tail(self.keys, history) if self.window else self.keys
        prior_v = self._tail(self.values, history) if self.window else self.values
        active_k = self._join(prior_k, self._encode(keys, kb))
        active_v = self._join(prior_v, self._encode(values, vb, self.codec == "turbo"))
        if self.window:
            self.keys = self._tail(active_k, self.window - self.keep)
            self.values = self._tail(active_v, self.window - self.keep)
        else:
            self.keys, self.values = active_k, active_v
            self._spill()
            if self.spilled:
                # The patched dispatcher reads the complete prefix from this object.
                active_k, active_v = self._cut(self.keys, -q, None), self._cut(self.values, -q, None)
        return (self._decode(active_k, kb, self.widths[0]),
                self._decode(active_v, vb, self.widths[1], self.codec == "turbo"))

    def _spill(self):
        if self.resident_tokens is None or not self.converted:
            return
        length = self.keys[0].shape[-2]
        old = max(0, length - max(PAGE_TOKENS, self.resident_tokens))
        old = min(length - 1, (old + PAGE_TOKENS - 1) // PAGE_TOKENS * PAGE_TOKENS)
        old -= old % PAGE_TOKENS
        if old <= 0:
            return
        if self.disk is None:
            self.disk = DiskPages(lambda path, arrays: mx.save_safetensors(str(path), arrays), lambda p: p.read_bytes())
        for start in range(0, old, PAGE_TOKENS):
            end = start + PAGE_TOKENS
            block = {f"{side}{i}": mx.contiguous(x) for side, parts in (("k", self.keys), ("v", self.values))
                     for i, x in enumerate(self._cut(parts, start, end))}
            mx.eval(block)
            nbytes = sum(x.nbytes for x in block.values())
            self.spilled.append((self.disk.write(block, nbytes), nbytes))
        self.keys, self.values = (tuple(mx.contiguous(x) for x in self._cut(side, old, length))
                                 for side in (self.keys, self.values))
        mx.eval(self.keys, self.values)

    def _disk_parts(self):
        for i, (path, nbytes) in enumerate(self.spilled):
            next_path = self.spilled[i + 1][0] if i + 1 < len(self.spilled) else None
            raw = self.disk.read_page(path, nbytes, next_path)
            tensors = mx.load(io.BytesIO(raw), format="safetensors")
            yield (tuple(tensors[f"k{j}"] for j in range(3) if f"k{j}" in tensors),
                   tuple(tensors[f"v{j}"] for j in range(3) if f"v{j}" in tensors))

    def stored_parts(self):
        start = 0
        for kp, vp in self._disk_parts():
            yield start, kp, vp
            start += PAGE_TOKENS
        for pos in range(0, self.keys[0].shape[-2], PAGE_TOKENS):
            yield start + pos, self._cut(self.keys, pos, pos + PAGE_TOKENS), self._cut(self.values, pos, pos + PAGE_TOKENS)

    def decoded_bytes(self):
        """One layer's keys and values once decoded for attention."""
        if self.keys is None:
            return 0
        heads, item = self.keys[0].shape[1], self.keys[-1].dtype.size
        return self.offset * heads * sum(self.widths) * item

    def assembled(self):
        """Every stored token decoded at once: the same arrays the resident cache hands attention, so a spilled
        cache answers exactly as a resident one."""
        pages = [*self._disk_parts(), (self.keys, self.values)]
        join = lambda side: tuple(mx.concatenate([p[side][j] for p in pages], axis=-2) for j in range(len(pages[0][side])))
        return (self._decode(join(0), self.kbits, self.widths[0]),
                self._decode(join(1), self.vbits, self.widths[1], self.codec == "turbo"))

    def __del__(self):
        if getattr(self, "disk", None) is not None:
            self.disk.close()

    def make_mask(self, N, window_size=None, return_array=False):
        if not self.window:
            return lm_cache.create_attention_mask(N, self.offset, return_array, window_size)
        size = min(window_size, self.window) if window_size else self.window
        history = min(self.offset, self.window - 1)
        sink = min(self.keep, history)
        start = self.offset - history + sink
        query = mx.arange(self.offset, self.offset + N)[:, None]
        positions = mx.concatenate((mx.arange(sink), mx.arange(start, self.offset + N)))[None, :]
        return (query >= positions) & ((query < positions + size - sink) | (positions < sink))

    @property
    def state(self):
        return (self.keys, self.values, self.offset, list(self.widths), self.group, self.kbits, self.vbits,
                self.start, self.codec, self.converted, self.window, self.keep, self.resident_tokens)

    @state.setter
    def state(self, value):
        (self.keys, self.values, self.offset, self.widths, self.group, self.kbits, self.vbits,
         self.start, self.codec, self.converted, self.window, self.keep, *extra) = value
        self.resident_tokens = extra[0] if extra else None
        self.disk = None
        self.spilled = []
        if self.keys is not None:
            self.keys, self.values = tuple(self.keys), tuple(self.values)

    @property
    def nbytes(self):
        return sum(x.nbytes for x in (*self.keys, *self.values)) if self.keys is not None else 0

    def size(self):
        return min(self.offset, self.window) if self.window else self.offset

    def empty(self):
        return self.keys is None

    def is_trimmable(self):
        # A rolling cache cannot promise rollback across the next draft step.
        return not self.window and not self.spilled

    def trim(self, n):
        n = max(0, min(n, self.offset))
        if not self.is_trimmable() or n == 0:
            return 0
        self.offset -= n
        self.keys, self.values = self._cut(self.keys, 0, self.offset), self._cut(self.values, 0, self.offset)
        return n

    def prefix_page(self, start, end):
        out = copy.copy(self)
        out.offset = end - start
        out.keys, out.values = (tuple(mx.contiguous(t) for t in self._cut(part, start, end))
                                 for part in (self.keys, self.values))
        return out

    def append_prefix_page(self, page):
        if self.widths != page.widths or self.state[4:] != page.state[4:]:
            raise ValueError("Prefix page layout differs from its first page")
        self.keys = self._join(self.keys, page.keys)
        self.values = self._join(self.values, page.values)
        self.offset += page.offset


@lru_cache(maxsize=32)
def _signs(width):
    # Fixed Rademacher signs, deterministic across restores and separate processes.
    import numpy as np
    rng = np.random.default_rng(43)
    return mx.array(rng.integers(0, 2, size=width, dtype=np.int32) * 2 - 1)


def _pack(codes, bits):
    unit = 8 if bits == 3 else 8 // bits
    codes = codes.reshape(*codes.shape[:-1], -1, unit)
    word = (codes << (bits * mx.arange(unit, dtype=mx.uint32))).sum(-1)
    if bits == 3:
        word = (word[..., None] >> mx.arange(0, 24, 8, dtype=mx.uint32)).flatten(-2)
    return word.astype(mx.uint8)


def _unpack(payload, bits):
    word = payload.astype(mx.uint32)
    if bits == 3:
        word = (word.reshape(*word.shape[:-1], -1, 3) << mx.arange(0, 24, 8, dtype=mx.uint32)).sum(-1)
    unit = 8 if bits == 3 else 8 // bits
    shift = bits * mx.arange(unit, dtype=mx.uint32)
    return ((word[..., None] >> shift) & ((1 << bits) - 1)).flatten(-2).astype(mx.uint32)


def register_cache_type():
    # mlx-lm resolves saved cache types from its cache module's namespace.
    lm_cache.PackedMLXCache = PackedMLXCache
    lm_cache.VeloxRVQCache = VeloxRVQCache


def make_layer(model, layer_index, n_layers, settings):
    original = settings["original"]
    if getattr(original, "preserve_auxiliary_kv_state", False):
        return original
    if type(original).__name__ not in ("KVCache", "RotatingKVCache", "ConcatenateKVCache"):
        return original
    rotate = getattr(original, "max_size", 0)
    keep = getattr(original, "keep", 0)
    if settings["window"]:
        if not rotate:
            keep = min(4, settings["window"] - 1)
        rotate = min(rotate, settings["window"]) if rotate else settings["window"]
        keep = min(keep, rotate - 1)
    if settings["codec"] == "full" and not rotate and not settings.get("prefix_pages") and settings.get("resident_tokens") is None:
        return original
    return PackedMLXCache(settings, rotate, keep)


def build(model, caches, settings):
    from .. import kv_formats, paths

    register_cache_type()
    selected = kv_formats.get(settings["format"]) or kv_formats.FULL
    if selected.codec == "kv800":
        from ..kv800_cache import build as build_kv800
        return build_kv800(model, caches)
    trim_sliding = paths.settings().get("kv_trim_sliding", True)
    n = settings.get("boundary_layers") or 0
    attention = ("KVCache", "RotatingKVCache", "ConcatenateKVCache", "CacheList")
    indices = [i for i, cache in enumerate(caches) if type(cache).__name__ in attention]
    protect = set(indices[:n] + indices[-n:]) if n else set()
    if settings.get("resident_tokens") is not None and not install_live_attention(model):
        settings = {**settings, "resident_tokens": None}
    prefix_pages = settings.get("reuse") and settings.get("cold_gb") and not settings.get("start")

    def layer(original, i):
        if hasattr(original, "caches"):
            original.caches = tuple(layer(c, i) for c in original.caches)
            return original
        if type(original).__name__ not in attention:
            # Recurrent and convolution state (LFM2, Mamba and other hybrids' ArraysCache) is not a key/value
            # cache: it keeps its own type, which the model's masks and updates depend on.
            return original
        fmt = kv_formats.FULL if i in protect else selected
        if fmt.codec in ("turbo-fused", "age") and (
                getattr(original, "max_size", 0) or settings["window"]):
            fmt = kv_formats.FULL
        if fmt.codec == "full" and type(original).__name__ == "RotatingKVCache" and not trim_sliding:
            return original
        if not fmt.make_cache:
            return original
        params = dict(settings, backend=settings.get("backend", "mlx"), original=original, k_bits=fmt.k_bits,
                      v_bits=fmt.v_bits, codec=fmt.codec, prefix_pages=prefix_pages)
        if fmt.codec == "extension":
            params.update(group=fmt.group, window=getattr(original, "max_size", 0) or params["window"],
                          boundary_layers=0)
        result = fmt.make_cache(model, i, len(caches), params)
        return result

    if selected.attention is not None:
        selected.attention(model)
    return [layer(cache, i) for i, cache in enumerate(caches)]


# A spilled layer is reassembled for the model's own attention kernel while its decoded K/V stay under this size;
# past it, attention streams the pages with an online softmax (same values, different rounding).
EXACT_ATTENTION_BYTES = 1 << 30


def live_attention(queries, cache, scale, mask, sinks=None):
    """Use online FP32 softmax over each quantized page and the resident tail."""
    query = queries.astype(mx.float32)
    q_start = cache.offset - queries.shape[-2]
    maximum = normalizer = weighted = None
    for start, pk, pv in cache.stored_parts():
        k = cache._decode(pk, cache.kbits, cache.widths[0])
        v = cache._decode(pv, cache.vbits, cache.widths[1], cache.codec == "turbo")
        groups = query.shape[1] // k.shape[1]
        key = mx.repeat(k.astype(mx.float32), groups, axis=1)
        value = mx.repeat(v.astype(mx.float32), groups, axis=1)
        scores = (query * scale) @ key.swapaxes(-1, -2)
        end = start + key.shape[-2]
        if isinstance(mask, str):
            causal = mx.arange(q_start, cache.offset)[:, None] >= mx.arange(start, end)[None, :]
            scores = mx.where(causal, scores, -float("inf"))
        elif mask is not None:
            window = mask[..., start:end]
            scores = mx.where(window, scores, -float("inf")) if window.dtype == mx.bool_ else scores + window
        block_max = scores.max(axis=-1, keepdims=True)
        if maximum is None:
            maximum = block_max if sinks is None else mx.maximum(block_max, sinks.astype(mx.float32).reshape(1, -1, 1, 1))
            safe_max = mx.where(mx.isfinite(maximum), maximum, 0)
            weights = mx.exp(scores - safe_max)
            weighted = weights @ value
            normalizer = weights.sum(axis=-1, keepdims=True)
            if sinks is not None:
                normalizer = normalizer + mx.exp(sinks.reshape(1, -1, 1, 1) - safe_max)
        else:
            prev, maximum = maximum, mx.maximum(maximum, block_max)
            safe_max = mx.where(mx.isfinite(maximum), maximum, 0)
            update = mx.exp(prev - safe_max)
            weights = mx.exp(scores - safe_max)
            normalizer = normalizer * update + weights.sum(axis=-1, keepdims=True)
            weighted = weighted * update + weights @ value
        mx.eval(maximum, normalizer, weighted)
    return (weighted / mx.maximum(normalizer, 1e-30)).astype(queries.dtype)


def install_live_attention(model):
    """Intercept the standard mlx-lm attention call only for an actively paged cache."""
    names = {type(model).__module__}
    modules = getattr(model, "named_modules", None)
    if modules is not None:
        names.update(type(mod).__module__ for _, mod in modules())
    patched = False
    for name in names:
        module = sys.modules.get(name)
        original = getattr(module, "scaled_dot_product_attention", None)
        if original is None:
            continue
        patched = True
        if getattr(original, "_bistro_live", False):
            continue

        def attention(queries, keys, values, cache, scale, mask, sinks=None, _original=original):
            if isinstance(cache, PackedMLXCache) and cache.spilled:
                if cache.decoded_bytes() > EXACT_ATTENTION_BYTES:
                    return live_attention(queries, cache, scale, mask, sinks)
                keys, values = cache.assembled()
            if sinks is None:
                return _original(queries, keys, values, cache, scale, mask)
            return _original(queries, keys, values, cache, scale, mask, sinks=sinks)

        attention._bistro_live = True
        module.scaled_dot_product_attention = attention
    return patched


class VeloxRVQCache(lm_cache._BaseCache):
    """Adapt VeloxQuant's packed RVQ keys and its cache metadata to mlx-lm 0.32."""

    def __init__(self, bits):
        self.bits_per_stage = bits
        self.inner = None
        self.width = 0

    def _initialise(self, width):
        from types import SimpleNamespace
        from veloxquant_mlx.cache.turboquant_rvq_cache import TurboQuantRVQKVCache

        self.width = width
        self.inner = TurboQuantRVQKVCache(SimpleNamespace(head_dim=width, seed=43,
                                                          bit_width_inlier=self.bits_per_stage))

    @property
    def offset(self):
        return self.inner.offset if self.inner else 0

    def update_and_fetch(self, keys, values):
        if self.inner is None:
            self._initialise(keys.shape[-1])
        return self.inner.update_and_fetch(keys, values)

    def make_mask(self, N, window_size=None, return_array=False):
        return lm_cache.create_attention_mask(N, self.offset, return_array, window_size)

    @property
    def state(self):
        return self.bits_per_stage, self.width, self.offset, self.inner.state if self.inner else None

    @state.setter
    def state(self, state):
        self.bits_per_stage, width, offset, layer = state
        self.inner = None
        self.width = width
        if width:
            self._initialise(width)
            self.inner.state = layer
            self.inner.offset = offset

    @property
    def nbytes(self):
        return self.inner.nbytes if self.inner else 0

    def empty(self):
        return not self.offset

    def size(self):
        return self.offset

    def is_trimmable(self):
        return True

    def trim(self, n):
        return self.inner.trim(n) if self.inner else 0


def make_velox_layer(model, layer_index, n_layers, settings):
    original = settings["original"]
    if type(original).__name__ not in ("KVCache", "ConcatenateKVCache") or settings["window"]:
        return original
    lm_cache.VeloxRVQCache = VeloxRVQCache
    return VeloxRVQCache(settings["k_bits"] // 2)
