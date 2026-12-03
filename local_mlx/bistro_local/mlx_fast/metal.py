"""Metal kernel plumbing shared by the `mlx_fast` ports (lazy MLX import)."""
from __future__ import annotations

import mlx.core as mx

_CACHE: dict[tuple, object] = {}


def available() -> bool:
    """Metal kernels need an Apple GPU; every caller falls back otherwise."""
    try:
        return bool(mx.metal.is_available())
    except Exception:
        return False


def tag(dtype) -> str:
    return {mx.bfloat16: "bf16", mx.float16: "fp16", mx.float32: "fp32"}.get(dtype, "unk")


def kernel(key: tuple, name: str, inputs, outputs, source: str, header: str = ""):
    """`mx.fast.metal_kernel` with a cache keyed by the generated source.

    MLX caches compiled binaries per kernel *name*, so a different template or
    source must get a different name; the key includes everything that is
    baked into the source.
    """
    entry = _CACHE.get(key)
    if entry is None:
        entry = mx.fast.metal_kernel(name=name, input_names=list(inputs), output_names=list(outputs),
                                     source=source, header=header)
        _CACHE[key] = entry
    return entry


def rows(x) -> int:
    n = 1
    for d in x.shape[:-1]:
        n *= int(d)
    return n
