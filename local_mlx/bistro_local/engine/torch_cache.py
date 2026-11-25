"""Turn-local Transformers cache ownership and prefix reuse."""
from __future__ import annotations

from functools import lru_cache

from .. import kv_formats, paths, progress


@lru_cache(maxsize=1)
def _compiled_layer():
    from transformers.cache_utils import DynamicLayer

    class CompiledDynamicLayer(DynamicLayer):
        def update(self, *args, **kwargs):
            fresh = not self.is_initialized
            keys, values = super().update(*args, **kwargs)
            if fresh:
                self.keys, self.values = keys.contiguous(), values.contiguous()
            return keys, values

    return CompiledDynamicLayer


def compile_layout(cache):
    """Store the decode layout on the first update, preserving prefill's operands."""
    from transformers.cache_utils import DynamicLayer

    if not cache.layers or any(type(layer) is not DynamicLayer or layer.is_initialized for layer in cache.layers):
        return False
    layer_type = _compiled_layer()
    cache.layers[:] = [layer_type() for _ in cache.layers]
    return True


def compatible(cache):
    from transformers.cache_utils import DynamicLayer

    layers = getattr(cache, "layers", ())
    return bool(layers) and all(type(layer) in (DynamicLayer, _compiled_layer()) for layer in layers)


def _transformers_layer(codec, settings, layer):
    from transformers.cache_utils import HQQQuantizedLayer, QuantoQuantizedLayer

    # Stock adapter semantics are preserved on full attention, including its exact residual tail.
    if codec == "quanto":
        from ..quanto_ext import prepare
        prepare()
    cls = QuantoQuantizedLayer if codec == "quanto" else HQQQuantizedLayer
    axis = 0 if codec == "quanto" else 1
    return cls(nbits=settings["k_bits"], axis_key=axis, axis_value=axis, q_group_size=settings["group"],
               residual_length=max(128, settings["start"]))


def make_layer(model, layer_index, n_layers, settings):
    from transformers.cache_utils import DynamicLayer, DynamicSlidingWindowLayer
    from .torch_paged import PagedLayer

    layer = settings["original"]
    if type(layer) not in (DynamicLayer, DynamicSlidingWindowLayer):
        return layer
    sliding = type(layer) is DynamicSlidingWindowLayer
    codec = settings["codec"]
    if codec == "fp8":
        from transformers.cache_utils import Fp8QuantizedLayer
        return layer if sliding else Fp8QuantizedLayer()
    if codec in ("quanto", "hqq"):
        return layer if sliding else _transformers_layer(codec, settings, layer)
    trim = paths.settings().get("kv_trim_sliding", True)
    window = getattr(layer, "sliding_window", 0) if trim else 0
    if settings["window"]:
        window = min(window, settings["window"]) if window else settings["window"]
    if codec == "full" and not settings.get("pages") and not settings["window"] and (trim or not sliding):
        return layer
    return PagedLayer(settings, settings.get("disk_pages"), window, sliding=sliding)


def build(bundle, kv, *, pages=False):
    from transformers.cache_utils import DynamicCache
    from .torch_paged import disk_pages, fused_decode_supported, install_online_attention

    backend = bundle.runtime.replace(" · ", "-").lower()
    selected = kv_formats.get(kv.get("format")) or kv_formats.FULL
    originals = DynamicCache(config=bundle.config)
    if not originals.layers:
        return originals
    from transformers.cache_utils import DynamicLayer, DynamicSlidingWindowLayer

    ordinals = [i for i, layer in enumerate(originals.layers) if type(layer) in (DynamicLayer, DynamicSlidingWindowLayer)]
    n = kv.get("boundary_layers") or 0
    protect = set(ordinals[:n] + ordinals[-n:]) if n else set()
    disk = disk_pages() if pages and kv.get("disk") and kv.get("resident_tokens") is not None else None
    online = False
    fused = fused_decode_supported(selected, bundle.model)
    if (disk and selected.codec in ("full", "affine", "turbo")) or fused:
        family = getattr(bundle.config, "model_type", "")
        try:
            online = install_online_attention(bundle.model, family)
        except (AttributeError, TypeError, ValueError, NotImplementedError):
            pass
    fused = fused and online
    for i in ordinals:
        layer = originals.layers[i]
        fmt = kv_formats.FULL if i in protect else selected
        if fmt.make_cache:
            settings = dict(kv, backend=backend, original=layer, codec=fmt.codec, k_bits=fmt.k_bits, v_bits=fmt.v_bits,
                            disk_pages=disk, pages=pages, online_attention=online,
                            fused_decode=fused)
            if fmt.codec == "extension":
                window = getattr(layer, "sliding_window", 0)
                if settings["window"]:
                    window = min(window, settings["window"]) if window else settings["window"]
                settings.update(group=fmt.group, window=window, boundary_layers=0)
            originals.layers[i] = fmt.make_cache(bundle.model, i, len(originals.layers), settings)
    originals._bistro_disk = disk
    if selected.attention is not None:
        selected.attention(bundle.model)
    return originals


def _prefix_store(bundle, kv):
    from .kv_store import PrefixPages
    return PrefixPages("torch", bundle._engine_cache_sig, int(kv["cold_gb"] * (1 << 30)))


def acquire(bundle, ids, settings, kwargs):
    """Attach the selected cache, leaving one prompt token for fresh logits."""
    from transformers.cache_utils import DynamicCache
    from ..kernel_chooser import exact_forward
    from .torch_paged import PagedLayer, restore_prefix

    kv = getattr(bundle, "_engine_kv", {})
    if kv and (exact_forward(getattr(bundle, "model", None)) or not paths.settings().get("kv_prefix_reuse", True)):
        kv = dict(kv, reuse=False)
    if getattr(settings, "num_beams", 1) > 1 or getattr(bundle.config, "is_encoder_decoder", False):
        return 0
    if not kv:
        return 0
    fmt = kv_formats.get(kv.get("format")) or kv_formats.FULL
    gpu_host = getattr(bundle, "runtime", "") == "torch · cuda" and kv.get("host_offload")
    if gpu_host:
        kwargs["past_key_values"] = DynamicCache(config=bundle.config, offloading=True)
        return 0
    # Exact stock caches retain the existing fast hot path for short prompts.
    expect = len(ids) + int(kwargs.get("max_new_tokens") or 0)
    resident = kv.get("resident_tokens")
    live = kv.get("disk") and resident is not None and expect > resident
    cold = kv.get("reuse") and kv.get("cold_gb") and hasattr(bundle, "_engine_cache_sig")
    pages = bool(live or (cold and fmt.codec in ("full", "affine", "turbo") and expect >= 256))
    new = build(bundle, kv, pages=pages)
    reused = 0
    if kv.get("reuse") and compatible(new):
        source = getattr(bundle, "_engine_prefix", None)
        bundle._engine_prefix = None
        if source:
            cached_ids, previous = source
            for a, b in zip(cached_ids, ids[:-1]):
                if a != b:
                    break
                reused += 1
            if reused:
                length = previous.get_seq_length()
                if length > reused:
                    previous.crop(reused - length)
                new = previous
    elif cold and new.layers and all(isinstance(l, PagedLayer) and not l.window and l.converted for l in new.layers):
        reused = restore_prefix(new, _prefix_store(bundle, kv), ids)
    kwargs["past_key_values"] = new
    kwargs["use_cache"] = True
    kwargs["return_dict_in_generate"] = True
    return reused


def save(bundle, ids, result, max_bytes):
    from ..kernel_chooser import exact_forward
    from .torch_paged import PagedLayer, save_prefix

    kv = getattr(bundle, "_engine_kv", {})
    cache = getattr(result, "past_key_values", None)
    if (exact_forward(getattr(bundle, "model", None)) or not paths.settings().get("kv_prefix_reuse", True)
            or not kv.get("reuse") or cache is None or not hasattr(result, "sequences")):
        return
    length = cache.get_seq_length()
    if length < 2 or int(result.sequences.shape[0]) != 1:
        return
    tokens = result.sequences[0, :length].tolist()
    if kv.get("cold_gb") and hasattr(bundle, "_engine_cache_sig") and cache.layers and all(
            isinstance(l, PagedLayer) and not l.window and l.converted and not l.start for l in cache.layers):
        try:
            save_prefix(cache, _prefix_store(bundle, kv), tokens)
        except (OSError, RuntimeError, ValueError) as exc:
            progress.activity("warning", "A prefix page could not be saved", reason=str(exc))
    if compatible(cache):
        size = sum(x.numel() * x.element_size() for layer in cache.layers
                   for x in (layer.keys, layer.values) if x is not None)
        if size <= max_bytes:
            bundle._engine_prefix = (tokens, cache)


def close(cache):
    disk = getattr(cache, "_bistro_disk", None)
    if disk is None:
        return {}
    usage = dict(kv_ssd_read_bytes=disk.read, kv_ssd_written_bytes=disk.written)
    disk.close()
    return usage
