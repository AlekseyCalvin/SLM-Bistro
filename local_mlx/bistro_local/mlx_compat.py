"""Loader fixes for checkpoints that the installed mlx-lm refuses although it can run them. `install(config)` runs
before each MLX load: it wraps the loading model class's `sanitize`, touches only the weights that would otherwise be
refused, and leaves every other checkpoint as mlx-lm loads it. Idempotent.

Two kinds of fix:
- Names. Some conversions keep their source code's module names where mlx-lm uses its own (`ALIASES`). After mlx-lm's
  own sanitize, a key the model would reject is renamed when an alias turns it into a parameter the model has and the
  checkpoint does not already hold. Pure renames: the stored layout must already be the model's. `stored_names()` gives
  the same aliases in reverse, so expert offloading reads such tensors straight from the shards.
- Values the installed sanitize refuses outright (`_dequantize_mla_kv_b`)."""
from __future__ import annotations

import re

# (stored name, model name) for conversions that keep other module names. rapid-mlx/Ling-3.0-tiny-MLX-4bit
# (2026-11-23): experts pre-stacked as `mlp.experts.<proj>`, short convolutions as `<x>_conv1d.conv.weight`.
ALIASES = [
    (r"(.*)\.experts\.(gate_proj|up_proj|down_proj)\.(weight|scales|biases)$", r"\1.switch_mlp.\2.\3"),
    (r"(.*_conv1d)\.conv\.(weight|bias)$", r"\1.\2"),
]
_REVERSE = [
    (r"(.*)\.switch_mlp\.(gate_proj|up_proj|down_proj)\.(weight|scales|biases)$", r"\1.experts.\2.\3"),
    (r"(.*_conv1d)\.(weight|bias)$", r"\1.conv.\2"),
]


def _base(key: str) -> str:
    return re.sub(r"\.(scales|biases)$", ".weight", key)


def reconcile(model, weights: dict) -> dict:
    from mlx.utils import tree_flatten
    params = {k for k, _ in tree_flatten(model.parameters())}
    for key in [k for k in weights if _base(k) not in params]:
        for stored, wanted in ALIASES:
            new = re.sub(stored, wanted, key)
            if new != key and _base(new) in params and new not in weights:
                weights[new] = weights.pop(key)
                break
    return weights


def stored_names(key: str) -> list[str]:
    """Other names a checkpoint may store model parameter `key` under."""
    return [n for pattern, template in _REVERSE if (n := re.sub(pattern, template, key)) != key]


def _dequantize_mla_kv_b(weights: dict, kv_lora_rank: int) -> dict:
    """An MLA `kv_b_proj` stored affine-quantized becomes its exact float weight, so sanitize can split it into
    `embed_q` / `unembed_out` as for a float checkpoint. Those two then stay float (they have no scales, and mlx-lm
    quantizes only modules whose scales the checkpoint holds): exact, where re-quantizing the transposed half would
    regroup it (mlx-lm's DeepSeek V3 path). The cost is two small float matrices per attention layer."""
    import mlx.core as mx
    for key in [k for k in weights if k.endswith(".kv_b_proj.scales")]:
        prefix = key[: -len(".scales")]
        if prefix + ".biases" not in weights:   # not affine: leave it for the original to refuse plainly
            continue
        w, scales, biases = weights.pop(prefix + ".weight"), weights.pop(key), weights.pop(prefix + ".biases")
        weights[prefix + ".weight"] = mx.dequantize(w, scales, biases, group_size=kv_lora_rank // scales.shape[-1],
                                                    bits=w.shape[-1] * 32 // kv_lora_rank, mode="affine")
    return weights


def _before(module_name: str):
    # mlx-lm 0.32.2 bailing_moe_v3 (Ling / Ring 3.0, `bailing_hybrid`) raises on a quantized kv_b_proj; its DeepSeek V3
    # loader handles the same layout.
    if module_name.endswith("bailing_moe_v3"):
        return lambda self, w: (_dequantize_mla_kv_b(w, int(self.args.kv_lora_rank))
                                if any(k.endswith(".kv_b_proj.scales") for k in w) else w)
    return None


def install(config: dict | None) -> None:
    import inspect
    try:
        from mlx_lm.utils import _get_classes
        Model, _ = _get_classes(dict(config or {}))
    except Exception:   # unknown or remote-code architectures load as mlx-lm decides
        return
    original = inspect.getattr_static(Model, "sanitize", None)
    if getattr(original, "_bistro_fix", False) or isinstance(original, (staticmethod, classmethod)):
        return
    before = _before(Model.__module__)

    def sanitize(self, weights):
        if before is not None:
            weights = before(self, weights)
        if original is not None:
            weights = original(self, weights)
        return reconcile(self, weights)

    sanitize._bistro_fix = True
    Model.sanitize = sanitize
