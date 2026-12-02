"""Single-token target arithmetic inside a Qwen3 affine-KV verify block."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_map
from mlx_lm.models import qwen3

_verify_rows = ContextVar("dflash_affine_verify_rows", default=False)


def _quantized_rows(projection, x):
    # The 3-D weight prevents MLX from flattening the token batch into the
    # matrix's row dimension. Batch broadcasts these same weights to M=1
    # multiplies, so each token uses the decode kernel's accumulation.
    biases = projection.get("biases")
    return mx.quantized_matmul(
        x.transpose(1, 0, 2), projection.weight[None], projection.scales[None],
        None if biases is None else biases[None], transpose=True,
        group_size=projection.group_size, bits=projection.bits, mode=projection.mode,
    ).transpose(1, 0, 2)


class _RowLinear(nn.QuantizedLinear):
    def __call__(self, x):
        if not _verify_rows.get() or x.ndim != 3 or x.shape[0] != 1 or x.shape[1] == 1:
            return super().__call__(x)
        out = _quantized_rows(self, x)
        return out + self.bias if "bias" in self else out


class _RowEmbedding(nn.QuantizedEmbedding):
    def as_linear(self, x):
        if not _verify_rows.get() or x.ndim != 3 or x.shape[0] != 1 or x.shape[1] == 1:
            return super().as_linear(x)
        return _quantized_rows(self, x)


def _row_projection(layer):
    cls = {nn.QuantizedLinear: _RowLinear, nn.QuantizedEmbedding: _RowEmbedding}.get(type(layer))
    if cls is None:
        return layer
    # Preserve the parameter objects, freeze state and all quantization metadata.
    replacement = cls.__new__(cls)
    dict.update(replacement, layer)
    vars(replacement).update(vars(layer))
    return replacement


def install(model):
    """Equip the affected target with a scoped verifier route."""
    if type(model) is not qwen3.Model:
        return False
    if not getattr(model, "_bistro_dflash_affine_rows", False):
        model.update_modules(tree_map(_row_projection, model.leaf_modules(), is_leaf=nn.Module.is_module))
        model._bistro_dflash_affine_rows = True

    if not getattr(qwen3, "_bistro_dflash_affine_attention", False):
        original = qwen3.scaled_dot_product_attention

        @wraps(original)
        def attention(queries, keys, values, cache, scale, mask, sinks=None):
            width = queries.shape[-2]
            if not _verify_rows.get() or width == 1 or not isinstance(mask, str) or mask != "causal":
                return original(queries, keys, values, cache, scale, mask, sinks=sinks)
            # Each row sees the same key/value extent and one-query SDPA
            # dispatch as it would after a one-token append during decode.
            prefix = keys.shape[-2] - width
            return mx.concatenate([
                original(queries[..., row:row + 1, :], keys[..., :end, :], values[..., :end, :],
                         cache, scale, None, sinks=sinks)
                for row, end in enumerate(range(prefix + 1, prefix + width + 1))
            ], axis=-2)

        qwen3.scaled_dot_product_attention = attention
        qwen3._bistro_dflash_affine_attention = True
    return True


@contextmanager
def verification():
    token = _verify_rows.set(True)
    try:
        yield
    finally:
        _verify_rows.reset(token)
