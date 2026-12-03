"""Calibrated MLX weight quantizers: GPTQ, AWQ and DWQ.

They are slower than the affine formats because each one runs the model over calibration text first, so they are
offered only when the model fits in RAM with the working copy they need. The result is an ordinary mlx-lm quantized
checkpoint: the saver writes it, and later loads open it without repeating the calibration.
"""
from __future__ import annotations

import re

from . import dyn_quant
from .progress import stage


def _rows(tokenizer, count: int, length: int):
    """(mlx array [count, length], rows) of token ids.

    mlx-lm's own calibration text is used first (the same file its GPTQ and AWQ commands download on first use); the
    kit's short prose is the offline fallback. GPTQ needs real multi-token continuations: a padded, repeated short
    prompt made its Hessians meaningless in the first probe.
    """
    import mlx.core as mx
    import numpy as np

    try:
        from mlx_lm.quant.gptq import load_data

        data = load_data(tokenizer, count, length)
        return data, data.tolist()
    except Exception:
        pass
    tok = getattr(tokenizer, "tokenizer", tokenizer)
    if type(tok).__name__ == "TokenizerWrapper":
        tok = tok._tokenizer
    pad = getattr(tok, "pad_token_id", None)
    if pad is None:
        pad = getattr(tok, "eos_token_id", 0) or 0
    texts = dyn_quant.calibration_ids(tokenizer, limit=length)
    if not texts:
        raise ValueError("Calibrated quantization needs calibration text the tokenizer can encode")
    rows = []
    for i in range(count):
        ids = list(texts[i % len(texts)])[:length]
        rows.append(ids + [pad] * (length - len(ids)))
    return mx.array(np.asarray(rows, dtype=np.int32)), rows


def _parse(name: str) -> tuple[str, int, int]:
    """`gptq4`, `gptq4-g32`, `awq3`, `dwq4` → (kind, bits, group)."""
    m = re.fullmatch(r"(gptq|awq|dwq)(\d)(?:-g(32|64|128))?", name)
    if not m:
        raise ValueError(f"Unknown calibrated MLX format: {name}")
    return m[1], int(m[2]), int(m[3] or 64)


def run(model, name: str, tokenizer, config: dict, report=None):
    """Apply one calibrated quantizer in place or on a copy; returns (model, summary)."""
    kind, bits, group = _parse(name)
    if kind == "gptq":
        from mlx_lm.quant.gptq import gptq_quantize

        data, _ = _rows(tokenizer, count=16, length=256)
        stage("quantize", completed=0, total=1, unit="calibration", detail=f"{name}: Hessians and rounding")
        model, quant = gptq_quantize(model, data, bits, group, 6, group)
        stage("quantize", completed=1, total=1, unit="calibration", detail=f"{name} done")
    elif kind == "awq":
        from mlx_lm.quant.awq import AWQ_MODEL_CONFIGS, awq_quantize, update_config

        model_type = str(config.get("model_type") or "")
        awq_config = AWQ_MODEL_CONFIGS.get(model_type)
        if awq_config is None:
            raise ValueError(f"AWQ has no arrangement for `{model_type}` checkpoints")
        data, _ = _rows(tokenizer, count=8, length=256)
        stage("quantize", completed=0, total=1, unit="calibration", detail=f"{name}: activation scales")
        awq_quantize(model, data, awq_config, bits=bits, group_size=group, embed_bits=4, embed_group_size=32)
        config = update_config(model, config)
        quant = config.get("quantization") or {"bits": bits, "group_size": group}
        stage("quantize", completed=1, total=1, unit="calibration", detail=f"{name} done")
    else:
        import copy

        from mlx.optimizers import Adam
        from mlx_lm.quant.dwq import dwq_quantize, quantize_model

        # quantize_model mutates its argument; keep the float teacher beside the student for the KL targets.
        teacher = copy.deepcopy(model)
        student, plan = quantize_model(model, config, group_size=group, bits=bits)
        # quantize_model returns the whole model config with a per-layer `quantization`; keep just that mapping.
        quant = plan.get("quantization", plan) if isinstance(plan, dict) else plan
        data, rows = _rows(tokenizer, count=8, length=128)
        train = [(row, 0) for row in rows[:6]]
        valid = [(row, 0) for row in rows[6:8]]

        def target_fn(batch, idx, split):
            return teacher(batch)

        stage("quantize", completed=0, total=6, unit="steps", detail=f"{name}: distilled scales")
        dwq_quantize(student, target_fn, Adam(learning_rate=1e-5, bias_correction=True), train, valid,
                     batch_size=1, max_seq_length=128, seed=0)
        del teacher
        model = student
        stage("quantize", completed=6, total=6, unit="steps", detail=f"{name} done")
    config["quantization"] = quant
    config["quantization_config"] = quant
    if report:
        report()
    bpw = bits + 32 / group
    return model, {"scheme": name, "kind": kind, "bits": bits, "group_size": group, "bpw": round(bpw, 3),
                   "calibration_tokens": 16 * 256}
