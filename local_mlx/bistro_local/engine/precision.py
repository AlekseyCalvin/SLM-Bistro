"""Portable precision names and the translations each kernel understands."""
from __future__ import annotations

import hashlib
import json
import re

from ..registration import GROUPS

FLOATS = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}
TORCH_QUANTS = {
    "dynamic_int8": "Dynamic INT8",
    "dynamic_fp16": "Dynamic FP16",
    "dynamic_int4": "Dynamic INT4",
    "int8_weight_only": "Weight-only INT8",
    "int4_weight_only": "Weight-only INT4",
    "quanto_int8": "Quanto INT8",
    "quanto_int4": "Quanto INT4",
}
# torch on MPS: 4-bit weights in groups along K, decoded by a Metal GEMV (kernels/mps_int4.py)
MPS_QUANTS = {"mps_int4": 64, "mps_int4-g32": 32, "mps_int4-g128": 128}
MLX_DYNAMIC = {"dyn4": 4, "dyn6": 6}
MLX_MIXED = ("mixed_2_6", "mixed_3_4", "mixed_3_6", "mixed_4_6")
MLX_FLOAT = {"mxfp4": (4, 32), "nvfp4": (4, 16), "mxfp8": (8, 32)}
TORCH_EXTRAS = {"bitsandbytes_nf4", "bitsandbytes_int8", "torchao_int4", "torchao_int8", "hqq_int4", "hqq_int8"}
AFFINE = re.compile(r"^q([234568])(?:-g(32|64|128))?$")


def mlx_format(name):
    if name in MLX_FLOAT:
        bits, group = MLX_FLOAT[name]
        return {"bits": bits, "group_size": group, "mode": name}
    m = AFFINE.fullmatch(name)
    if m:
        return {"bits": int(m[1]), "group_size": int(m[2] or 64), "mode": "affine"}
    return None


def plan_value(value):
    if isinstance(value, dict):
        plan = value
    elif isinstance(value, str) and "plan:" in value:
        plan = json.loads(value.split("plan:", 1)[1])
    else:
        return None
    return {k: v for k, v in plan.items() if k in (*GROUPS, "act") and v not in ("", None, "keep", "auto")}


def canonical(value):
    plan = plan_value(value)
    if plan is not None:
        if not any(k in GROUPS for k in plan):
            return "keep"
        return "plan:" + json.dumps(plan, sort_keys=True, separators=(",", ":"))
    return "keep" if value in (None, "", "none") else value


def suffix(value, *, bits=None):
    value = str(value or "keep").lower()
    if "plan:" in value:
        return "mixed-" + hashlib.sha256(canonical(value).encode()).hexdigest()[:8]
    if value.startswith("mlx "):
        name = value[4:]
        if name in MLX_DYNAMIC:
            return f"mlx-{MLX_DYNAMIC[name]}bit-dyn"
        config = mlx_format(name)
        if config and config["mode"] == "affine":
            g = config["group_size"]
            return f"mlx-{config['bits']}bit" + (f"-g{g}" if g != 64 else "")
    if value in ("mlx", "affine") and bits:
        return f"mlx-{bits}bit"
    return re.sub(r"[^\w.-]+", "-", value).strip("-").replace("_", "-")


def mlx_part(value):
    if not isinstance(value, str):
        return None
    if value.startswith(("mlx ", "int")):
        value = "q" + value[3:] if value.startswith("int") else value[4:]
    return mlx_format(value)


def normalize_precision(value, backend):
    """Return (dtype, kernel scheme, explanation of a setting the kernel cannot apply)."""
    value = canonical(value)
    if value == "keep":
        return "auto", "none", ""
    if value in FLOATS and backend != "llama.cpp":
        return FLOATS[value], "none", ""
    calibrated = re.fullmatch(r"mlx (?:gptq[248](?:-g(?:32|64|128))?|awq[34]|dwq4|turbo[234])", value)
    if backend == "mlx":
        plan = plan_value(value)
        if plan is not None and all(mlx_part(v) for k, v in plan.items() if k != "act"):
            return "auto", "mlx " + value, ("MLX affine weights use the checkpoint activation dtype." if "act" in plan else "")
        if value.startswith("mlx ") and (mlx_format(value[4:]) or value[4:] in (*MLX_MIXED, *MLX_DYNAMIC)
                                          or calibrated):
            return "auto", value, ""
    if backend == "torch-cpu" and (value in TORCH_QUANTS or plan_value(value) is not None):
        return "auto", value, ""
    if backend == "torch-cpu" and value in TORCH_EXTRAS:
        return "auto", value, ""
    if backend == "torch-mps" and (value in MPS_QUANTS or value in ("quanto_int8", "quanto_int4")
                                    or value in TORCH_EXTRAS):
        return "float16", value, ""   # the kernel reads half (or float) activations
    if backend == "torch-cuda" and (value in TORCH_EXTRAS or value == "fp8"):
        return "auto", value, ""
    if backend == "llama.cpp" and value in ("bf16", "fp16", "fp32"):
        return "auto", {"bf16": "BF16", "fp16": "F16", "fp32": "F32"}[value], ""
    if backend == "llama.cpp" and re.fullmatch(r"(?:IQ|Q|TQ)[A-Z0-9_]+|F16|BF16|F32", value.upper()):
        return "auto", value.upper(), ""
    return "auto", "none", f"{value} runs on another backend, so this {backend} load keeps the stored precision."
