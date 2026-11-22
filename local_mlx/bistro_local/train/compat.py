"""Entry-code compatibility fixes. No framework imports in the idle host."""
from __future__ import annotations

import inspect


def reset_prompt_cache(cache):
    """Reset in place: callers in mlx-lm-lora discard the return value.

    Reconstruct with the cache's own constructor settings, preserving window, quantization,
    padding and recurrent-state shape. This also covers nested CacheLists and tuples.
    """
    if cache is None:
        return None
    if isinstance(cache, (list, tuple)):
        for c in cache:
            reset_prompt_cache(c)
        return cache
    if hasattr(cache, "caches"):
        for c in cache.caches:
            reset_prompt_cache(c)
        return cache
    reset = getattr(cache, "reset", None)
    if callable(reset):
        reset()
        return cache
    params = inspect.signature(type(cache)).parameters
    kw = {}
    for name, p in params.items():
        if name == "size" and (not hasattr(cache, name) or callable(getattr(cache, name))) and hasattr(cache, "state"):
            kw[name] = len(cache.state)
        elif hasattr(cache, name):
            value = getattr(cache, name)
            kw[name] = value.tolist() if name == "left_padding" and hasattr(value, "tolist") else value
        elif p.default is inspect.Parameter.empty and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            raise ValueError(f"Cannot reset {type(cache).__name__}: missing constructor setting {name}")
    fresh = type(cache)(**kw)
    cache.__dict__.clear()
    cache.__dict__.update(fresh.__dict__)
    return cache


def install_quanto_unpack():
    """Use Quanto's tensor implementation on macOS; no C++ compiler or Ninja on launch.

    These two extensions implement only unpack. CUDA and hosted CPU kernels are untouched.
    """
    import sys
    if sys.platform != "darwin":
        return
    from types import SimpleNamespace
    from optimum.quanto.library.extensions.extension import _extensions
    import torch
    # torch.library.impl decorators in this Quanto version leave the Python name
    # bound to None. Use the equivalent public tensor operations directly.
    def unpack(packed, bits):
        if bits not in (2, 4):
            raise ValueError('Quanto packing uses 2 or 4 bits')
        parts = [((packed.to(torch.int32) // (2 ** (bits * i))) & ((1 << bits) - 1)).to(torch.uint8)
                 for i in range(8 // bits)]
        return torch.cat(parts)
    for key in ("quanto_cpp", "quanto_mps"):
        if key in _extensions:
            _extensions[key]._lib = SimpleNamespace(unpack=unpack)


def install_remote_code():
    """All Transformers auto loaders in this child allow remote code, including references."""
    import transformers
    from transformers.models.auto.auto_factory import _BaseAutoModelClass
    from transformers.models.auto.tokenization_auto import AutoTokenizer
    from transformers.models.auto.configuration_auto import AutoConfig
    from transformers.models.auto.processing_auto import AutoProcessor
    for cls in (_BaseAutoModelClass, AutoTokenizer, AutoConfig, AutoProcessor):
        if cls.__dict__.get("_bistro_remote_code"):
            continue
        original = cls.from_pretrained.__func__
        def load(subcls, *a, _original=original, **kw):
            kw["trust_remote_code"] = True
            return _original(subcls, *a, **kw)
        cls.from_pretrained = classmethod(load)
        cls._bistro_remote_code = True
