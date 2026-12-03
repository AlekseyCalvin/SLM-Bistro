"""TurboQuant weight storage: rotated Lloyd–Max codes, rebuilt into float weights at load.

The KV path already codes each cache vector with a fixed Hadamard rotation and the Lloyd–Max levels for a unit
Gaussian. This applies the same transform to the rows of every quantized matrix: the rotation spreads each row's
energy over all coordinates, so one tiny codebook fits every layer, and the row norm restores the scale. The saved
folder holds the packed codes instead of the matrix; loading decodes them once, so inference runs on the ordinary
float kernels and keeps their speed. The saving is on disk (roughly `bits/16` of the float matrix), not in RAM.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import mlx.core as mx

from . import paths
from .engine.kv_codebook import centroid_values
from .engine.mlx_cache import _pack, _signs, _unpack

SKIP = re.compile(r"(^|\.)(vision_tower|vision_model|visual|audio_tower|audio_model|audio_encoder|"
                  r"multi_modal_projector|mm_projector|projector|vision_encoder|lm_head)(\.|$)")
ROWS = 4096
SIDECAR = "bistro_turboquant.json"


def _padded(width: int) -> int:
    return 1 << (max(1, width) - 1).bit_length()


def encode(w: mx.array, bits: int):
    """[N, K] float weights → (packed uint8 codes, per-row scale, padded width, original shape)."""
    shape = tuple(w.shape)
    k = shape[-1]
    width = _padded(k)
    codes, scales = [], []
    levels = mx.array(centroid_values(bits))
    edges = (levels[:-1] + levels[1:]) / 2
    signs = _signs(width)
    for start in range(0, shape[0], ROWS):
        x = w[start:start + ROWS].astype(mx.float32)
        if width != k:
            x = mx.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, width - k)])
        norm = mx.linalg.norm(x, axis=-1, keepdims=True)
        transformed = mx.hadamard_transform(x * signs) / mx.maximum(norm, 1e-12) * width ** .5
        indices = (transformed[..., None] > edges).sum(-1).astype(mx.uint32)
        scale = norm / mx.maximum(mx.linalg.norm(levels[indices], axis=-1, keepdims=True), 1e-12)
        codes.append(_pack(indices, bits))
        scales.append(scale.astype(w.dtype))
        mx.eval(codes[-1], scales[-1])
    return mx.concatenate(codes, axis=0), mx.concatenate(scales, axis=0), width, shape


def decode(codes, scale, bits: int, width: int, shape, dtype) -> mx.array:
    levels = mx.array(centroid_values(bits))
    rows = []
    for start in range(0, shape[0], ROWS):
        payload = codes[start:start + ROWS]
        indices = _unpack(payload, bits)
        restored = mx.hadamard_transform(levels[indices])
        rows.append((restored * _signs(width) * scale[start:start + ROWS]).astype(dtype)[..., :shape[-1]])
        mx.eval(rows[-1])
    return mx.concatenate(rows, axis=0)


def quantize(model, bits: int, report=None) -> dict:
    """Encode every matrix in place, leave the decoded weights for inference, return the codes."""
    out = {}
    for name, module in model.named_modules():
        weight = getattr(module, "weight", None)
        if SKIP.search(name) or weight is None or weight.ndim != 2 or not hasattr(module, "to_quantized"):
            continue
        if weight.shape[-1] < 32:
            continue
        codes, scale, width, shape = encode(weight, bits)
        module.weight = decode(codes, scale, bits, width, shape, weight.dtype)
        out[name] = dict(codes=codes, scale=scale, bits=bits, width=width, shape=list(shape),
                         dtype=str(weight.dtype).replace("mlx.core.", ""))
        if report:
            report()
    if not out:
        raise ValueError("TurboQuant found no matrix weights to code in this model")
    return {"turbo": out, "scheme": f"mlx turbo{bits}", "bits": bits,
            "matrices": len(out), "rows": sum(m["shape"][0] for m in out.values())}


def is_artifact(path) -> bool:
    return (Path(path) / SIDECAR).is_file()


def scheme_of(path) -> str:
    meta = json.loads((Path(path) / SIDECAR).read_text())
    bits = next(iter(meta["tensors"].values()))["bits"]
    return f"stored TurboQuant {bits}-bit (rotated codebook, rebuilt as float)"


def load(path, *, model_config=None):
    """Build the model from its config, load the float tensors, and decode every coded matrix."""
    from mlx_lm.utils import load_config, load_model

    path = Path(path)
    meta = json.loads((path / SIDECAR).read_text())
    config = load_config(path)
    model, config = load_model(path, lazy=True, strict=False, model_config=model_config, trust_remote_code=True)
    tensors = mx.load(str(path / "turboquant.safetensors"))
    for name, row in meta["tensors"].items():
        bits, width, shape = int(row["bits"]), int(row["width"]), tuple(row["shape"])
        codes = tensors[f"{name}.codes"]
        scale = tensors[f"{name}.scale"]
        dtype = getattr(mx, row.get("dtype", "float16"), mx.float16)
        model.load_weights([(f"{name}.weight", decode(codes, scale, bits, width, shape, dtype))], strict=False)
    return model, config


def save(model, config, tokenizer, source, repo, scheme, out, *, revision="", processor=None, plan=None,
         offer_delete=True):
    """Write the codes, the untouched tensors, config and tokenizer; verify the folder independently."""
    from mlx_lm.utils import save_config

    from . import progress as P
    from . import workspace as W
    from .quantized_artifacts import copy_aux, staging
    from .quant_store import destination as named_destination

    turbo = (plan or {}).get("turbo") or {}
    if not turbo:
        return None
    folder = Path(out) if out else named_destination(repo, scheme, revision)
    if P.verified_output(folder):
        return folder
    import copy
    from mlx.utils import tree_flatten

    cfg = copy.deepcopy(config)
    cfg.pop("quantization", None)
    cfg.pop("quantization_config", None)
    with staging(folder) as pending:
        coded = {f"{name}.codes": row["codes"] for name, row in turbo.items()}
        coded.update({f"{name}.scale": row["scale"] for name, row in turbo.items()})
        mx.save_safetensors(str(pending / "turboquant.safetensors"), coded)
        keep = {k: v for k, v in tree_flatten(model.parameters())
                if not any(k == f"{name}.weight" for name in turbo)}
        if keep:
            mx.save_safetensors(str(pending / "model.safetensors"), keep)
        (pending / SIDECAR).write_text(json.dumps(
            {"scheme": scheme, "tensors": {name: {k: row[k] for k in ("bits", "width", "shape", "dtype")}
                                            for name, row in turbo.items()}}, indent=1))
        copy_aux(source, pending)
        save_config(cfg, pending / "config.json", keep_vision_config=True)
        tokenizer.save_pretrained(str(pending))
        if processor is not None and processor is not tokenizer and hasattr(processor, "save_pretrained"):
            processor.save_pretrained(str(pending))
        (pending / "bistro_complete.json").write_text(json.dumps({"source": repo, "scheme": scheme}))
    if offer_delete:
        P.pending_delete(repo, folder)
        W.add(str(folder), "model", metadata={"quantized_from": repo, "runtime": "mlx"})
    return folder
