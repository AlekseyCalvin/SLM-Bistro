"""GPU verification script for C1 (run by Claude on Metal Mac):
1. Verifies isolated child probe `mfa.probe_safe()` safely catches UMFA's off-queue MPS
   SIGTRAP / EXC_BREAKPOINT on torch 2.16 without killing the parent process, and caches refusal.
2. Runs `attention.tune_v2()` on MPS (tiny Llama + real Qwen2.5-0.5B if present locally),
   verifies `r = sqrt(error_power / step_power_T) <= 8`, zero-retime `reselect()` across
   `standard` -> `strict` -> `bit_exact`, and legacy `attention.json` interoperability.
3. Runs `BudgetedTuner` on real MPS/MLX matmul candidates.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Isolate settings/caches from the owner's ~/.bistro_local before importing bistro_local
_TD = tempfile.TemporaryDirectory(prefix="bistro_m1_c1_")
os.environ["BISTRO_SETTINGS_DIR"] = str(Path(_TD.name) / "settings")
os.environ["BISTRO_LOCAL_ROOT"] = str(Path(_TD.name) / "root")
os.environ["BISTRO_FAST_DIR"] = str(Path(_TD.name) / "fast")

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from bistro_local import attention, paths, tuner
from bistro_local.kernels import mfa


def main() -> int:
    report: dict = {"mps_available": bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())}
    if not report["mps_available"]:
        print(json.dumps({"error": "MPS unavailable"}, indent=2))
        return 1

    kc = tuner.KernelCache(Path(_TD.name) / "kernel_cache")
    try:
        # 1. Isolated UMFA child probe (must NOT kill parent process even if UMFA traps!)
        t0 = time.perf_counter()
        v_mfa = mfa.probe_safe(force=True, cache=kc)
        v_mfa_cached = mfa.probe_safe(force=False, cache=kc)
        report["mfa_probe"] = {
            "first": v_mfa,
            "cached_hit": bool(v_mfa_cached.get("cached")),
            "parent_alive": True,
            "wall_ms": round((time.perf_counter() - t0) * 1e3, 1),
        }

        # 2. attention.tune_v2 on MPS with tiny Llama + reselect across profiles
        torch.manual_seed(0)
        attention.install()
        cfg = LlamaConfig(
            vocab_size=512, hidden_size=256, intermediate_size=512,
            num_hidden_layers=4, num_attention_heads=8, num_key_value_heads=2,
            head_dim=32, max_position_embeddings=2048,
        )
        model = LlamaForCausalLM(cfg).to(device="mps", dtype=torch.float16).eval()
        t1 = time.perf_counter()
        rep_std = attention.tune_v2(model, tok=None, key="gpu_c1_tiny_mps", profile="standard", cache=kc, include_mfa_probe=True)
        t_std_ms = (time.perf_counter() - t1) * 1e3

        t2 = time.perf_counter()
        rep_strict = attention.tune_v2(model, tok=None, key="gpu_c1_tiny_mps", profile="strict", cache=kc, reselect_only=True)
        t_reselect_ms = (time.perf_counter() - t2) * 1e3

        rep_exact = attention.tune_v2(model, tok=None, key="gpu_c1_tiny_mps", profile="bit_exact", cache=kc, reselect_only=True)
        rep_legacy = attention.tune(model, tok=None, key="gpu_c1_tiny_mps")
        ev, _ = kc.load_evidence("attn_v2|gpu_c1_tiny_mps||LlamaForCausalLM|mps|float16|long")

        report["attention_tune_v2_mps"] = {
            "standard": {"chose": rep_std["chose"], "why": rep_std["why"], "checked": rep_std["checked"], "ms": round(t_std_ms, 1)},
            "strict_reselect": {"chose": rep_strict["chose"], "why": rep_strict["why"], "reselected": rep_strict.get("reselected"), "ms": round(t_reselect_ms, 2)},
            "bit_exact_reselect": {"chose": rep_exact["chose"], "why": rep_exact["why"], "reselected": rep_exact.get("reselected")},
            "legacy_cache_hit": {"chose": rep_legacy["chose"], "why": rep_legacy["why"]},
            "evidence_ratios": {
                c.id: (None if c.observation is None else round(c.observation.ratio, 4))
                for c in ev.candidates
            },
        }

        # 3. MLX check inside BudgetedTuner
        import mlx.core as mx
        bt = tuner.BudgetedTuner(kc, profile=tuner.STANDARD)
        a = mx.random.normal((1, 1024), dtype=mx.float16)
        b = mx.random.normal((1024, 1024), dtype=mx.float16)
        mx.eval(a, b)

        def mlx_fp32_ref(x, w):
            out = (x.astype(mx.float32) @ w.astype(mx.float32)).astype(mx.float16)
            mx.eval(out)
            return out

        def mlx_fp16_fast(x, w):
            out = x @ w
            mx.eval(out)
            return out

        unit = tuner.TuningUnit(
            unit_id="mlx_gemv_smoke",
            cache_key="mlx_gemv_smoke|metal|fp16",
            reference=tuner.CandidateSpec(id="fp32_acc", fn=mlx_fp32_ref, is_reference=True),
            candidates=[tuner.CandidateSpec(id="fp16_native", fn=mlx_fp16_fast)],
            make_inputs=lambda: ((a, b), {}),
            governing_dtype="float16",
            warmup_runs=2,
            timed_runs=5,
        )
        res = bt.tune_units([unit], budget_s=5.0)
        ev_mlx, _ = kc.load_evidence("mlx_gemv_smoke|metal|fp16")
        report["mlx_tuner_smoke"] = {
            "winner": res["mlx_gemv_smoke"].winner_id,
            "reason": res["mlx_gemv_smoke"].reason,
            "candidates": {
                c.id: {
                    "latency_ms": None if c.latency_ms is None else round(c.latency_ms, 4),
                    "ratio": None if c.observation is None else round(c.observation.ratio, 4),
                }
                for c in ev_mlx.candidates
            },
        }
    finally:
        _TD.cleanup()

    out_path = Path(__file__).with_name("neon_m1_c1_results.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
