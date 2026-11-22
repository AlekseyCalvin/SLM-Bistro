"""KV cache growth in larger increments for long generations (mlx-lm and mlx-vlm caches).

The stock caches grow by `step` (256) tokens, and every growth allocates a new buffer and copies the whole cache into
it: about 256 full copies over a 64K-token answer. Here the increment doubles with the cache up to MAX_STEP tokens
(about 20 copies for 64K), and MLX's pool of freed buffers is cleared right after a growth, so the old copy does not
linger. The cached keys and values are unchanged; greedy tokens were checked identical against the stock caches
(2026-11-15, LFM3, fp16 and 8-bit KV, 2,132 positions across several growths).

The pool itself is bounded by MANAGER's MLX cache setting (`mx.set_cache_limit` in the worker and the MLX engine).
Without that bound (a bare script), each growth leaves a dead copy that no later request fits, and a 64K run collected
~9 GB of them on a 16 GB Mac and swapped.
"""
from __future__ import annotations

BASE_STEP, MAX_STEP = 256, 4096


def _capacity(cache) -> int:
    k = getattr(cache, "keys", None)
    if k is None:
        return 0
    if isinstance(k, (tuple, list)):
        k = k[0]
    return int(k.shape[-2])


def _wrap(cls):
    if getattr(cls, "_bistro_growth", False):
        return
    orig = cls.update_and_fetch

    def update_and_fetch(self, keys, values):
        cap = _capacity(self)
        grows = int(getattr(self, "offset", 0)) + int(keys.shape[-2]) > cap
        if grows:
            self.step = max(BASE_STEP, min(MAX_STEP, cap))
        out = orig(self, keys, values)
        if grows and cap:
            import mlx.core as mx
            mx.clear_cache()
        return out

    cls.update_and_fetch = update_and_fetch
    cls._bistro_growth = True


def install() -> list[str]:
    """Patch every growable KV cache class that is importable. Idempotent; returns the patched class paths."""
    done = []
    for mod_name in ("mlx_lm.models.cache", "mlx_vlm.models.cache"):
        try:
            mod = __import__(mod_name, fromlist=["_"])
        except Exception:
            continue
        for name in ("KVCache", "QuantizedKVCache", "ChunkedKVCache"):
            cls = getattr(mod, name, None)
            if cls is not None and hasattr(cls, "update_and_fetch") and hasattr(cls, "step"):
                _wrap(cls)
                done.append(f"{mod_name}.{name}")
    return done


def make_layer(model, layer_index, n_layers, settings):
    from .engine.mlx_cache import make_layer as build
    return build(model, layer_index, n_layers, settings)
