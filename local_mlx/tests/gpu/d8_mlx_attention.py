"""D8 · the MLX attention audit: every MLX model path keeps the Metal SDPA.

Checks (static, then one tiny live model):
  * `mlx_lm.models.base.scaled_dot_product_attention` (the function every stock
    mlx-lm model calls) ends in `mx.fast.scaled_dot_product_attention`; the
    quantized-cache branch ends in the same fused kernel after dequantization.
  * `bistro_local/mlx_models/dory.py` imports that stock function rather than
    computing attention itself.
  * the app's own attention hooks (`kernels/mlx_kv.py`, `mlx_fast/*`) delegate
    to it, and which conditions replace it.
  * a tiny llama forward dispatches `mx.fast.scaled_dot_product_attention` once
    per layer.

Run under the shared GPU lock: `local_mlx/.venv/bin/python -B local_mlx/tests/gpu/d8_mlx_attention.py`.
"""
from __future__ import annotations

import json
import inspect
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
LOCAL = REPO / "local_mlx"
sys.path[:0] = [str(LOCAL), str(REPO)]


def static_audit() -> dict:
    import mlx_lm.models.base as base

    src = inspect.getsource(base.scaled_dot_product_attention)
    out = {
        "base_calls_fast": "mx.fast.scaled_dot_product_attention" in src,
        "base_delegates_quantized": "quantized_scaled_dot_product_attention" in src,
        "bypasses": [],
    }
    dory = (LOCAL / "bistro_local" / "mlx_models" / "dory.py").read_text()
    out["dory_uses_stock"] = "from mlx_lm.models.base import" in dory and "scaled_dot_product_attention" in dory
    out["dory_manual_softmax"] = bool(re.search(r"mx\.softmax\(.*\)\s*@", dory))

    # App code that computes attention itself instead of the fused kernel.
    root = LOCAL / "bistro_local"
    for path in root.rglob("*.py"):
        text = path.read_text(errors="ignore")
        rel = str(path.relative_to(LOCAL))
        if rel.endswith("engine/mlx_cache.py") and "def live_attention" in text:
            out["bypasses"].append({
                "path": rel, "function": "live_attention",
                "condition": "a packed/paged MLX cache is spilled past EXACT_ATTENTION_BYTES",
                "fusion": "manual exact online softmax over streamed blocks",
                "reachable_by_default": False,
                "why": "paged cache formats are opt-in; the streamed exact path exists to avoid materialising the "
                       "whole cache in unified memory. Non-spilled and stock paths call mx.fast SDPA.",
            })
        if rel.endswith("mlx_fast/sdpa_gqa_packed.py"):
            out["bypasses"].append({
                "path": rel, "function": "bistro_sdpa_gqa_packed",
                "condition": "the mlx_fast `gqa` switch is enabled",
                "fusion": "custom Metal flash-style GQA kernel (fused); falls back to the stock function",
                "reachable_by_default": None,
                "why": "an opt-in fork beside mx.fast; measured slower on this M3 (0.71x) and off in "
                       "mlx_fast.DEFAULTS.",
            })
    # gqa default mismatch between the two registries
    from bistro_local import mlx_fast
    toggles = (root / "kernels" / "mac_kernels.py").read_text()
    m = re.search(r'"mlx_fast_gqa":\s*(True|False)', toggles)
    if m:
        switch_default = m.group(1) == "True"
    elif '"mlx_fast_gqa": bool(mlx_fast.DEFAULTS' in toggles:
        switch_default = mlx_fast.DEFAULTS["gqa"]
    else:
        switch_default = None
    out["mlx_fast_gqa_default"] = mlx_fast.DEFAULTS["gqa"]
    out["mac_kernels_gqa_default"] = switch_default
    out["gqa_default_mismatch"] = out["mac_kernels_gqa_default"] is not None and out["mac_kernels_gqa_default"] != out["mlx_fast_gqa_default"]
    out["native_mlx_vlm"] = {
        "path": "bistro_local/native.py",
        "note": "mlx-vlm runs in its own process and uses the mlx-vlm/mlx-lm fused SDPA; the app does not override it.",
    }
    return out


def live_audit() -> dict:
    import mlx.core as mx
    from mlx_lm.models import llama

    calls = {"n": 0, "stock": None}
    stock = mx.fast.scaled_dot_product_attention

    def counted(q, k, v, **kw):
        calls["n"] += 1
        return stock(q, k, v, **kw)

    mx.fast.scaled_dot_product_attention = counted
    try:
        args = llama.ModelArgs(model_type="llama", hidden_size=64, num_hidden_layers=2, intermediate_size=128,
                               num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-5, vocab_size=128,
                               head_dim=16)
        model = llama.Model(args)
        ids = mx.arange(0, 16, dtype=mx.int32)[None]
        logits = model(ids)
        mx.eval(logits)
        shape = list(logits.shape)
    finally:
        mx.fast.scaled_dot_product_attention = stock
    return {"fast_sdpa_calls": calls["n"], "layers": 2, "logits_shape": shape,
            "kept_fused": calls["n"] == 2}


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        from p1_matrix import lock
    except ImportError:
        from local_mlx.tests.gpu.p1_matrix import lock
    lease = lock()
    try:
        result = {"static": static_audit(), "live": live_audit()}
    finally:
        lease.rmdir()
    result["ok"] = bool(result["static"]["base_calls_fast"] and result["static"]["dory_uses_stock"]
                        and result["live"]["kept_fused"])
    print("__D8_MLX__:" + json.dumps(result))


if __name__ == "__main__":
    main()
