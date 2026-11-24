"""GPU verification & benchmark script for B1 (`fused_k8v4_v2`) on MLX Metal and Torch MPS.

Run outside the sandbox (requires Metal, serialized via `/tmp/bistro-gpu.lock`):
  local_mlx/.venv/bin/python local_mlx/tests/gpu/neon_m1_b1_k8v4_v2.py

Verifies against C1's acceptance gate (`tuner.compare_outputs` + `BudgetedTuner`):
  1. Synthetic kernel parity on MLX & Torch MPS across D=64/128, GQA 1/3/4/7, short/odd-tail/
     Split-K 4K/Split-K 32K/causal-prefill/sliding-window/sparse_thresh=1e-6 vs both
     dequantize-then-SDPA reference and `fused_k8v4` (v1).
  2. Micro-benchmark decode latency at 4K & 32K on MLX and Torch MPS (`v1` vs `v2` vs FP16 SDPA).
  3. Real checkpoint `kv_formats` teacher-forced 24-position KL & top-1 agreement + 4K and 32K
     decode tok/s on both MLX and Torch MPS (preferring cached Qwen2.5-0.5B-Instruct / SmolLM2).
"""
from __future__ import annotations

import fcntl
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Isolate settings before importing bistro_local
_TD = tempfile.TemporaryDirectory(prefix="bistro_m1_b1_")
os.environ["BISTRO_SETTINGS_DIR"] = str(Path(_TD.name) / "settings")
os.environ["BISTRO_LOCAL_ROOT"] = str(Path(_TD.name) / "root")
os.environ["BISTRO_FAST_DIR"] = str(Path(_TD.name) / "fast")

import numpy as np
import torch
import torch.nn.functional as F

from bistro_local import attention, tuner
from bistro_local.kernels import kv, mlx_kv, torch_kv

LOCK_PATH = Path("/tmp/bistro-gpu.lock")
OUT_JSON = Path(__file__).with_name("neon_m1_b1_results.json")

PROBE_TEXT = (
    "A refrigerator does not make cold; it moves heat. A compressor squeezes a refrigerant gas until it is "
    "hot, and the hot gas sheds that heat through the coils at the back of the cabinet. The cooled liquid "
    "then passes through a narrow valve into the evaporator, where the pressure drops and the liquid boils. "
    "Write a short explanation of how a reference counting file system stores a new block. "
    "A gardener planted peas in rows of seven. Explain what changes when two rows are removed."
)


def _is_standard_hf_weights(d: Path) -> bool:
    if not ((d / "config.json").is_file() and list(d.glob("*.safetensors"))):
        return False
    try:
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        return "quantization" not in cfg and "quantization_config" not in cfg
    except Exception:
        return False


def _find_checkpoint() -> Path | None:
    """Locate a cached unquantized small GQA model loadable by BOTH MLX and Torch (prefer Qwen2.5-0.5B-Instruct)."""
    names = [
        "models--Qwen--Qwen2.5-0.5B-Instruct",
        "Qwen/Qwen2.5-0.5B-Instruct",
        "models--Qwen--Qwen2.5-0.5B",
        "models--HuggingFaceTB--SmolLM2-360M-Instruct",
        "HuggingFaceTB/SmolLM2-360M-Instruct",
        "models--HuggingFaceTB--SmolLM2-135M-Instruct",
        "HuggingFaceTB/SmolLM2-135M-Instruct",
    ]
    roots = [
        Path.home() / ".bistro_local/data/models",
        Path.home() / ".bistro_local/data/lms",
        Path.home() / ".bistro_local/data/hub",
        Path.home() / ".cache/huggingface/hub",
        Path("/Volumes/soonRICO/bistro_local/models"),
        Path("/Volumes/soonRICO/bistro_local/hub"),
    ]
    for name in names:
        for r in roots:
            if not r.is_dir():
                continue
            d = r / name
            if _is_standard_hf_weights(d):
                return d
            snaps = d / "snapshots"
            if snaps.is_dir():
                for s in sorted(snaps.iterdir()):
                    if _is_standard_hf_weights(s):
                        return s
    return None


def _kl_and_agree(ref_logits: np.ndarray, cand_logits: np.ndarray) -> tuple[float, float]:
    r = ref_logits.astype(np.float64)
    c = cand_logits.astype(np.float64)
    r = r - r.max(axis=-1, keepdims=True)
    c = c - c.max(axis=-1, keepdims=True)
    rlp = r - np.log(np.exp(r).sum(axis=-1, keepdims=True))
    clp = c - np.log(np.exp(c).sum(axis=-1, keepdims=True))
    kl = float(np.mean(np.sum(np.exp(rlp) * (rlp - clp), axis=-1)))
    agree = float(np.mean(ref_logits.argmax(axis=-1) == cand_logits.argmax(axis=-1)))
    return kl, agree


def _bench_mps_synthetic() -> dict:
    dev = torch.device("mps")
    torch.manual_seed(42)
    parity = {}
    cases = [
        ("D64_G7_short", 14, 2, 1, 128, 64, False, 0, 0.0),
        ("D64_G7_odd131", 14, 2, 1, 131, 64, False, 0, 0.0),
        ("D64_G7_splitk4k", 14, 2, 1, 4096, 64, False, 0, 1e-6),
        ("D64_G3_verify4", 15, 5, 4, 192, 64, True, 0, 0.0),
        ("D64_G3_prefill", 15, 5, 64, 192, 64, True, 0, 0.0),
        ("D128_G4_splitk4k", 32, 8, 1, 4096, 128, False, 0, 0.0),
        ("D128_G4_win64", 16, 4, 1, 512, 128, True, 64, 1e-6),
        ("D128_G4_prefill_win64", 16, 4, 32, 256, 128, True, 64, 0.0),
        ("D128_G1_short", 8, 8, 1, 256, 128, False, 0, 0.0),
    ]
    for name, Hq, Hkv, Sq, Skv, D, causal, win, sth in cases:
        q = torch.randn(1, Hq, Sq, D, device=dev, dtype=torch.float16)
        k = torch.randn(1, Hkv, Skv, D, device=dev, dtype=torch.float16)
        v = torch.randn(1, Hkv, Skv, D, device=dev, dtype=torch.float16)
        kq, ks, kb = torch_kv.quantize_pack_affine(k, 8, 32)
        vq, vs, vb = torch_kv.quantize_pack_affine(v, 4, 32)
        scale = D ** -0.5

        out_v1 = torch_kv.fused_affine_sdpa_torch(
            q, kq, ks, kb, vq, vs, vb, k_bits=8, v_bits=4, group_size=32, scale=scale,
            seq_len_kv=Skv, is_causal=causal, window_size=win, sparse_v_thresh=sth,
        )
        out_v2 = torch_kv.fused_affine_sdpa_v2_torch(
            q, kq, ks, kb, vq, vs, vb, k_bits=8, v_bits=4, group_size=32, scale=scale,
            seq_len_kv=Skv, is_causal=causal, window_size=win, sparse_v_thresh=sth,
        )
        k_deq = torch_kv.dequantize_unpack_affine(kq, ks, kb, 8, 32, D)
        v_deq = torch_kv.dequantize_unpack_affine(vq, vs, vb, 4, 32, D)
        ref_deq = torch_kv._ref_attention_f32(q, k_deq, v_deq, scale, causal, win)
        torch.mps.synchronize()

        obs_v1 = tuner.compare_outputs(out_v1, out_v2, governing_dtype="float16")
        obs_deq = tuner.compare_outputs(ref_deq, out_v2, governing_dtype="float16")
        ok_v1, _ = tuner.admit(obs_v1, tuner.STRICT)
        ok_deq, _ = tuner.admit(obs_deq, tuner.STRICT)
        parity[name] = {
            "r_vs_v1": round(obs_v1.ratio, 4),
            "r_vs_deq": round(obs_deq.ratio, 4),
            "max_abs_vs_v1": round(obs_v1.max_abs_diff, 6),
            "pass_strict": bool(ok_v1 and ok_deq),
        }
        assert ok_v1 and ok_deq, f"MPS parity failed on {name}: {parity[name]}"

    # Microkernel decode speed at 4K and 32K + C1 BudgetedTuner selection on MPS
    kc_mps = tuner.KernelCache(Path(_TD.name) / "b1_kc_mps")
    bt_mps = tuner.BudgetedTuner(kc_mps, profile=tuner.STRICT)

    def _mps_ret(x):
        torch.mps.synchronize()
        return x

    micro = {}
    for label, Hq, Hkv, D in [("qwen05b_G7_D64", 14, 2, 64), ("qwen3_G4_D128", 32, 8, 128)]:
        for Skv in (4096, 32768):
            q = torch.randn(1, Hq, 1, D, device=dev, dtype=torch.float16)
            k = torch.randn(1, Hkv, Skv, D, device=dev, dtype=torch.float16)
            v = torch.randn(1, Hkv, Skv, D, device=dev, dtype=torch.float16)
            kq, ks, kb = torch_kv.quantize_pack_affine(k, 8, 32)
            vq, vs, vb = torch_kv.quantize_pack_affine(v, 4, 32)
            scale = D ** -0.5

            def _time(fn, iters=20):
                for _ in range(4):
                    fn()
                torch.mps.synchronize()
                t0 = time.perf_counter()
                for _ in range(iters):
                    fn()
                torch.mps.synchronize()
                return (time.perf_counter() - t0) * 1e3 / iters

            ms_fp16 = _time(lambda: F.scaled_dot_product_attention(q, k, v, scale=scale, enable_gqa=(Hq != Hkv)))
            ms_v1 = _time(lambda: torch_kv.fused_affine_sdpa_torch(
                q, kq, ks, kb, vq, vs, vb, k_bits=8, v_bits=4, group_size=32, scale=scale, seq_len_kv=Skv, is_causal=False, sparse_v_thresh=1e-6,
            ))
            ms_v2 = _time(lambda: torch_kv.fused_affine_sdpa_v2_torch(
                q, kq, ks, kb, vq, vs, vb, k_bits=8, v_bits=4, group_size=32, scale=scale, seq_len_kv=Skv, is_causal=False, sparse_v_thresh=1e-6,
            ))
            unit = tuner.TuningUnit(
                unit_id=f"mps_{label}_{Skv}",
                cache_key=f"mps_{label}_{Skv}",
                reference=tuner.CandidateSpec(
                    id="fused_k8v4",
                    is_reference=True,
                    fn=lambda: _mps_ret(torch_kv.fused_affine_sdpa_torch(
                        q, kq, ks, kb, vq, vs, vb, k_bits=8, v_bits=4, group_size=32, scale=scale, seq_len_kv=Skv, is_causal=False, sparse_v_thresh=1e-6,
                    )),
                ),
                candidates=[
                    tuner.CandidateSpec(
                        id="fused_k8v4_v2",
                        fn=lambda: _mps_ret(torch_kv.fused_affine_sdpa_v2_torch(
                            q, kq, ks, kb, vq, vs, vb, k_bits=8, v_bits=4, group_size=32, scale=scale, seq_len_kv=Skv, is_causal=False, sparse_v_thresh=1e-6,
                        )),
                    )
                ],
                make_inputs=lambda: ((), {}),
                governing_dtype="float16",
                warmup_runs=2,
                timed_runs=5,
            )
            ch = bt_mps.tune_units([unit], budget_s=5.0)[unit.unit_id]
            micro[f"{label}_Skv{Skv}"] = {
                "fp16_ms": round(ms_fp16, 4),
                "v1_ms": round(ms_v1, 4),
                "v2_ms": round(ms_v2, 4),
                "v2_vs_v1_speedup": round(ms_v1 / max(ms_v2, 1e-6), 2),
                "v2_vs_fp16_speedup": round(ms_fp16 / max(ms_v2, 1e-6), 2),
                "c1_winner": ch.winner_id,
                "c1_reason": ch.reason,
            }
            del q, k, v, kq, ks, kb, vq, vs, vb
            torch.mps.empty_cache()

    # Microkernel prefill speed (Sq=512, Skv=4096 causal chunk) in FP16 + BF16 direct dequant check
    for label, Hq, Hkv, D, dt in [
        ("smollm2_G3_D64", 15, 5, 64, torch.float16),
        ("smollm2_bf16_G3_D64", 15, 5, 64, torch.bfloat16),
        ("qwen3_G4_D128", 32, 8, 128, torch.float16),
    ]:
        Sq, Skv = 512, 4096
        q = torch.randn(1, Hq, Sq, D, device=dev, dtype=dt)
        k = torch.randn(1, Hkv, Skv, D, device=dev, dtype=dt)
        v = torch.randn(1, Hkv, Skv, D, device=dev, dtype=dt)
        kq, ks, kb = torch_kv.quantize_pack_affine(k, 8, 32)
        vq, vs, vb = torch_kv.quantize_pack_affine(v, 4, 32)
        scale = D ** -0.5
        q_idx = torch.arange(Skv - Sq, Skv, device=dev)[:, None]
        k_idx = torch.arange(Skv, device=dev)[None, :]
        cmask = k_idx <= q_idx

        if dt == torch.bfloat16:
            out_bf_v1 = torch_kv.fused_affine_sdpa_torch(
                q, kq, ks, kb, vq, vs, vb, k_bits=8, v_bits=4, group_size=32, scale=scale, seq_len_kv=Skv, is_causal=True, sparse_v_thresh=0.0,
            )
            out_bf_v2 = torch_kv.fused_affine_sdpa_v2_torch(
                q, kq, ks, kb, vq, vs, vb, k_bits=8, v_bits=4, group_size=32, scale=scale, seq_len_kv=Skv, is_causal=True, sparse_v_thresh=0.0,
            )
            torch.mps.synchronize()
            obs_bf = tuner.compare_outputs(out_bf_v1, out_bf_v2, governing_dtype="bfloat16")
            ok_bf, _ = tuner.admit(obs_bf, tuner.STRICT)
            parity["D64_G3_bf16_prefill"] = {
                "r_vs_v1": round(obs_bf.ratio, 4),
                "max_abs_vs_v1": round(obs_bf.max_abs_diff, 6),
                "pass_strict": bool(ok_bf),
            }
            assert ok_bf, f"MPS BF16 direct-dequant prefill parity failed: {parity['D64_G3_bf16_prefill']}"

        def _time_p(fn, iters=10):
            for _ in range(3):
                fn()
            torch.mps.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            torch.mps.synchronize()
            return (time.perf_counter() - t0) * 1e3 / iters

        ms_fp16 = _time_p(lambda: F.scaled_dot_product_attention(q, k, v, attn_mask=cmask, scale=scale, enable_gqa=(Hq != Hkv)))
        ms_v1 = _time_p(lambda: torch_kv.fused_affine_sdpa_torch(
            q, kq, ks, kb, vq, vs, vb, k_bits=8, v_bits=4, group_size=32, scale=scale, seq_len_kv=Skv, is_causal=True, sparse_v_thresh=1e-6,
        ))
        ms_v2 = _time_p(lambda: torch_kv.fused_affine_sdpa_v2_torch(
            q, kq, ks, kb, vq, vs, vb, k_bits=8, v_bits=4, group_size=32, scale=scale, seq_len_kv=Skv, is_causal=True, sparse_v_thresh=1e-6,
        ))
        micro[f"prefill_{label}_Sq{Sq}_Skv{Skv}"] = {
            "fp16_ms": round(ms_fp16, 4),
            "v1_ms": round(ms_v1, 4),
            "v2_ms": round(ms_v2, 4),
            "v2_vs_v1_speedup": round(ms_v1 / max(ms_v2, 1e-6), 2),
            "v2_vs_fp16_speedup": round(ms_fp16 / max(ms_v2, 1e-6), 2),
        }
        del q, k, v, kq, ks, kb, vq, vs, vb, cmask
        torch.mps.empty_cache()

    return {"parity": parity, "micro_decode": micro}


def _bench_mlx_synthetic() -> dict:
    import mlx.core as mx

    mx.random.seed(42)

    def _ref_mlx(q, k, v, scale, causal, win):
        B, Hq, Sq, D = q.shape
        Hkv, Skv = k.shape[1], k.shape[2]
        gqa = Hq // Hkv
        qf, kf, vf = q.astype(mx.float32), k.astype(mx.float32), v.astype(mx.float32)
        if gqa > 1:
            kf = mx.repeat(kf, gqa, axis=1)
            vf = mx.repeat(vf, gqa, axis=1)
        scores = mx.matmul(qf, kf.transpose(0, 1, 3, 2)) * scale
        q_off = Skv - Sq
        q_idx = mx.arange(q_off, q_off + Sq)[:, None]
        k_idx = mx.arange(Skv)[None, :]
        mask = mx.ones((Sq, Skv), dtype=mx.bool_)
        if causal:
            mask = mask & (k_idx <= q_idx)
        if win > 0:
            mask = mask & (k_idx > (q_idx - win))
        scores = mx.where(mask[None, None], scores, mx.array(-1e9, dtype=mx.float32))
        return mx.matmul(mx.softmax(scores, axis=-1), vf).astype(q.dtype)

    parity = {}
    cases = [
        ("D64_G7_short", 14, 2, 1, 128, 64, False, 0, 0.0),
        ("D64_G7_odd131", 14, 2, 1, 131, 64, False, 0, 0.0),
        ("D64_G7_splitk4k", 14, 2, 1, 4096, 64, False, 0, 1e-6),
        ("D64_G3_verify4", 15, 5, 4, 192, 64, True, 0, 0.0),
        ("D64_G3_prefill", 15, 5, 64, 192, 64, True, 0, 0.0),
        ("D128_G4_splitk4k", 32, 8, 1, 4096, 128, False, 0, 0.0),
        ("D128_G4_win64", 16, 4, 1, 512, 128, True, 64, 1e-6),
        ("D128_G4_prefill_win64", 16, 4, 32, 256, 128, True, 64, 0.0),
        ("D128_G1_short", 8, 8, 1, 256, 128, False, 0, 0.0),
    ]
    for name, Hq, Hkv, Sq, Skv, D, causal, win, sth in cases:
        q = mx.random.normal((1, Hq, Sq, D)).astype(mx.float16)
        k = mx.random.normal((1, Hkv, Skv, D)).astype(mx.float16)
        v = mx.random.normal((1, Hkv, Skv, D)).astype(mx.float16)
        kq, ks, kb = mlx_kv.quantize_pack_affine(k, 8, 32)
        vq, vs, vb = mlx_kv.quantize_pack_affine(v, 4, 32)
        mx.eval(q, kq, ks, kb, vq, vs, vb)
        scale = D ** -0.5

        out_v1 = mlx_kv.fused_affine_sdpa(
            q, kq, ks, kb, vq, vs, vb, k_bits=8, v_bits=4, group_size=32, scale=scale,
            seq_len_kv=Skv, is_causal=causal, window_size=win, sparse_v_thresh=sth,
        )
        out_v2 = mlx_kv.fused_affine_sdpa_v2(
            q, kq, ks, kb, vq, vs, vb, k_bits=8, v_bits=4, group_size=32, scale=scale,
            seq_len_kv=Skv, is_causal=causal, window_size=win, sparse_v_thresh=sth,
        )
        k_deq = mlx_kv.dequantize_unpack_affine(kq, ks, kb, 8, 32, D)
        v_deq = mlx_kv.dequantize_unpack_affine(vq, vs, vb, 4, 32, D)
        ref_deq = _ref_mlx(q, k_deq, v_deq, scale, causal, win)
        mx.eval(out_v1, out_v2, ref_deq)

        obs_v1 = tuner.compare_outputs(out_v1, out_v2, governing_dtype="float16")
        obs_deq = tuner.compare_outputs(ref_deq, out_v2, governing_dtype="float16")
        ok_v1, _ = tuner.admit(obs_v1, tuner.STRICT)
        ok_deq, _ = tuner.admit(obs_deq, tuner.STRICT)
        parity[name] = {
            "r_vs_v1": round(obs_v1.ratio, 4),
            "r_vs_deq": round(obs_deq.ratio, 4),
            "max_abs_vs_v1": round(obs_v1.max_abs_diff, 6),
            "pass_strict": bool(ok_v1 and ok_deq),
        }
        assert ok_v1 and ok_deq, f"MLX parity failed on {name}: {parity[name]}"

    # Microkernel decode speed at 4K and 32K + C1 BudgetedTuner selection
    kc = tuner.KernelCache(Path(_TD.name) / "b1_kc")
    bt = tuner.BudgetedTuner(kc, profile=tuner.STRICT)
    micro = {}
    for label, Hq, Hkv, D in [("qwen05b_G7_D64", 14, 2, 64), ("qwen3_G4_D128", 32, 8, 128)]:
        for Skv in (4096, 32768):
            q = mx.random.normal((1, Hq, 1, D)).astype(mx.float16)
            k = mx.random.normal((1, Hkv, Skv, D)).astype(mx.float16)
            v = mx.random.normal((1, Hkv, Skv, D)).astype(mx.float16)
            kq, ks, kb = mlx_kv.quantize_pack_affine(k, 8, 32)
            vq, vs, vb = mlx_kv.quantize_pack_affine(v, 4, 32)
            mx.eval(q, k, v, kq, ks, kb, vq, vs, vb)
            scale = D ** -0.5

            def _time(fn, iters=20):
                for _ in range(4):
                    mx.eval(fn())
                t0 = time.perf_counter()
                for _ in range(iters):
                    mx.eval(fn())
                return (time.perf_counter() - t0) * 1e3 / iters

            ms_fp16 = _time(lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=scale))
            ms_v1 = _time(lambda: mlx_kv.fused_affine_sdpa(
                q, kq, ks, kb, vq, vs, vb, k_bits=8, v_bits=4, group_size=32, scale=scale, seq_len_kv=Skv, is_causal=False, sparse_v_thresh=1e-6,
            ))
            ms_v2 = _time(lambda: mlx_kv.fused_affine_sdpa_v2(
                q, kq, ks, kb, vq, vs, vb, k_bits=8, v_bits=4, group_size=32, scale=scale, seq_len_kv=Skv, is_causal=False, sparse_v_thresh=1e-6,
            ))
            unit = tuner.TuningUnit(
                unit_id=f"mlx_{label}_{Skv}",
                cache_key=f"mlx_{label}_{Skv}",
                reference=tuner.CandidateSpec(
                    id="fused_k8v4",
                    is_reference=True,
                    fn=lambda: _eval_ret(mlx_kv.fused_affine_sdpa(
                        q, kq, ks, kb, vq, vs, vb, k_bits=8, v_bits=4, group_size=32, scale=scale, seq_len_kv=Skv, is_causal=False, sparse_v_thresh=1e-6,
                    )),
                ),
                candidates=[
                    tuner.CandidateSpec(
                        id="fused_k8v4_v2",
                        fn=lambda: _eval_ret(mlx_kv.fused_affine_sdpa_v2(
                            q, kq, ks, kb, vq, vs, vb, k_bits=8, v_bits=4, group_size=32, scale=scale, seq_len_kv=Skv, is_causal=False, sparse_v_thresh=1e-6,
                        )),
                    )
                ],
                make_inputs=lambda: ((), {}),
                governing_dtype="float16",
                warmup_runs=2,
                timed_runs=5,
            )
            ch = bt.tune_units([unit], budget_s=5.0)[unit.unit_id]
            micro[f"{label}_Skv{Skv}"] = {
                "fp16_ms": round(ms_fp16, 4),
                "v1_ms": round(ms_v1, 4),
                "v2_ms": round(ms_v2, 4),
                "v2_vs_v1_speedup": round(ms_v1 / max(ms_v2, 1e-6), 2),
                "v2_vs_fp16_speedup": round(ms_fp16 / max(ms_v2, 1e-6), 2),
                "c1_winner": ch.winner_id,
                "c1_reason": ch.reason,
            }
            del q, k, v, kq, ks, kb, vq, vs, vb
            mx.clear_cache()

    # Microkernel prefill speed (Sq=512, Skv=4096 causal chunk)
    for label, Hq, Hkv, D in [("smollm2_G3_D64", 15, 5, 64), ("qwen3_G4_D128", 32, 8, 128)]:
        Sq, Skv = 512, 4096
        q = mx.random.normal((1, Hq, Sq, D)).astype(mx.float16)
        k = mx.random.normal((1, Hkv, Skv, D)).astype(mx.float16)
        v = mx.random.normal((1, Hkv, Skv, D)).astype(mx.float16)
        kq, ks, kb = mlx_kv.quantize_pack_affine(k, 8, 32)
        vq, vs, vb = mlx_kv.quantize_pack_affine(v, 4, 32)
        mx.eval(q, k, v, kq, ks, kb, vq, vs, vb)
        scale = D ** -0.5

        def _time_p(fn, iters=10):
            for _ in range(3):
                mx.eval(fn())
            t0 = time.perf_counter()
            for _ in range(iters):
                mx.eval(fn())
            return (time.perf_counter() - t0) * 1e3 / iters

        ms_fp16 = _time_p(lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal"))
        ms_v1 = _time_p(lambda: mlx_kv.fused_affine_sdpa(
            q, kq, ks, kb, vq, vs, vb, k_bits=8, v_bits=4, group_size=32, scale=scale, seq_len_kv=Skv, is_causal=True, sparse_v_thresh=1e-6,
        ))
        ms_v2 = _time_p(lambda: mlx_kv.fused_affine_sdpa_v2(
            q, kq, ks, kb, vq, vs, vb, k_bits=8, v_bits=4, group_size=32, scale=scale, seq_len_kv=Skv, is_causal=True, sparse_v_thresh=1e-6,
        ))
        micro[f"prefill_{label}_Sq{Sq}_Skv{Skv}"] = {
            "fp16_ms": round(ms_fp16, 4),
            "v1_ms": round(ms_v1, 4),
            "v2_ms": round(ms_v2, 4),
            "v2_vs_v1_speedup": round(ms_v1 / max(ms_v2, 1e-6), 2),
            "v2_vs_fp16_speedup": round(ms_fp16 / max(ms_v2, 1e-6), 2),
        }
        del q, k, v, kq, ks, kb, vq, vs, vb
        mx.clear_cache()

    return {"parity": parity, "micro_decode": micro}


def _eval_ret(x):
    import mlx.core as mx
    mx.eval(x)
    return x


def _diagnose_mps_8k_prefill(t_model, t_ids: list[int], dev) -> dict:
    """Isolate the exact MPS 8K prefill mechanism before slow v1 runs:
      1. Synthetic BF16 prefill scaling across Skv in {1024, 2048, 4096, 6144, 8192}
         splitting `fp16_sdpa_ms`, `dequant_only_ms`, `v2_total_ms`, and `bf16_shader_active`.
      2. Interleaved real-model 8K prefill (`fp16`, `v2`, `v2_scratch` x 2 repeats) BEFORE v1,
         separating thermal throttling from intrinsic context scaling.
      3. Per-chunk 8K stage breakdown (`chunk 0..15`, `Skv = 512..8192`) for `fp16` and `v2`:
         `chunk_ms`, `update_ms`, `dequant_ms`, `sdpa_ms`, `other_ms`, shader counters, and MPS memory.
    """
    import statistics

    diag: dict = {}

    # 1. Synthetic BF16 prefill sweep (SmolLM2 shape: Hq=15, Hkv=5, D=64, Sq=512)
    bf16_k_ok = torch_kv._try_compile_affine_dequant_bf16(64, 8, 32) is not None
    bf16_v_ok = torch_kv._try_compile_affine_dequant_bf16(64, 4, 32) is not None
    diag["bf16_direct_shader_active"] = {"k8": bf16_k_ok, "v4": bf16_v_ok}

    sweep = {}
    Hq, Hkv, Sq, D = 15, 5, 512, 64
    scale = D ** -0.5
    for Skv in (1024, 2048, 4096, 6144, 8192):
        q = torch.randn(1, Hq, Sq, D, device=dev, dtype=torch.bfloat16)
        k = torch.randn(1, Hkv, Skv, D, device=dev, dtype=torch.bfloat16)
        v = torch.randn(1, Hkv, Skv, D, device=dev, dtype=torch.bfloat16)
        kq, ks, kb = torch_kv.quantize_pack_affine(k, 8, 32)
        vq, vs, vb = torch_kv.quantize_pack_affine(v, 4, 32)
        q_idx = torch.arange(Skv - Sq, Skv, device=dev)[:, None]
        k_idx = torch.arange(Skv, device=dev)[None, :]
        cmask = (k_idx <= q_idx)[None, None]  # [1, 1, Sq, Skv] bool (matches transformers 4D mask)

        def _tm(fn, iters=8):
            for _ in range(2):
                fn()
            torch.mps.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            torch.mps.synchronize()
            return (time.perf_counter() - t0) * 1e3 / iters

        fp16_ms = _tm(lambda: F.scaled_dot_product_attention(q, k, v, attn_mask=cmask, scale=scale, enable_gqa=True))
        deq_ms = _tm(lambda: (
            torch_kv.fast_dequant_affine_torch(kq, ks, kb, 8, 32, D, 0, Skv, out_dtype=torch.bfloat16),
            torch_kv.fast_dequant_affine_torch(vq, vs, vb, 4, 32, D, 0, Skv, out_dtype=torch.bfloat16),
        ))
        v2_ms = _tm(lambda: torch_kv.fused_affine_prefill_torch(
            q, kq, ks, kb, vq, vs, vb,
            k_bits=8, v_bits=4, group_size=32, scale=scale, seq_len_kv=Skv, is_causal=True, attention_mask=cmask,
        ))
        v2_scr_ms = _tm(lambda: torch_kv.fused_affine_prefill_torch(
            q, kq, ks, kb, vq, vs, vb,
            k_bits=8, v_bits=4, group_size=32, scale=scale, seq_len_kv=Skv, is_causal=True, attention_mask=cmask,
            dequant_scratch=True,
        ))
        sweep[str(Skv)] = {
            "fp16_sdpa_ms": round(fp16_ms, 4),
            "dequant_only_ms": round(deq_ms, 4),
            "v2_total_ms": round(v2_ms, 4),
            "v2_scratch_ms": round(v2_scr_ms, 4),
            "v2_vs_fp16": round(fp16_ms / max(v2_ms, 1e-6), 3),
        }
        del q, k, v, kq, ks, kb, vq, vs, vb, cmask
        torch.mps.empty_cache()
    diag["synthetic_bf16_sweep"] = sweep

    # 2. Interleaved 8K real-model prefill (BEFORE slow v1!) + scratch parity check
    ctx_len = 8192
    pids = (t_ids * ((ctx_len // max(1, len(t_ids))) + 1))[:ctx_len]
    xp = torch.tensor([pids], device=dev)

    def _run_8k(mode: str, *, profile_chunks: bool = False):
        if mode == "fp16":
            cache_obj = None
        elif mode == "v2_scratch":
            cache_obj = torch_kv.make_torch_cache("fused_k8v4_v2", t_model, {"boundary_layers": 2, "dequant_scratch": True})
        else:
            cache_obj = torch_kv.make_torch_cache("fused_k8v4_v2", t_model, {"boundary_layers": 2})

        chunk_rows = []
        with torch.inference_mode():
            torch.mps.synchronize()
            t_all0 = time.perf_counter()
            pkv = cache_obj
            for ci, i in enumerate(range(0, ctx_len, 512)):
                if profile_chunks:
                    p = torch_kv.start_prefill_profile(sync_mps=True)
                    torch.mps.synchronize()
                    tc0 = time.perf_counter()
                o = t_model(xp[:, i : i + 512], past_key_values=pkv, use_cache=True, logits_to_keep=1)
                pkv = o.past_key_values
                if profile_chunks:
                    torch.mps.synchronize()
                    ch_ms = (time.perf_counter() - tc0) * 1e3
                    torch_kv.stop_prefill_profile()
                    upd_ms = p["update_s"] * 1e3
                    deq_ms = p["dequant_s"] * 1e3
                    sd_ms = p["sdpa_s"] * 1e3
                    chunk_rows.append({
                        "chunk": ci,
                        "skv": i + 512,
                        "chunk_ms": round(ch_ms, 2),
                        "update_ms": round(upd_ms, 2),
                        "dequant_ms": round(deq_ms, 2),
                        "sdpa_ms": round(sd_ms, 2),
                        "other_ms": round(max(0.0, ch_ms - upd_ms - deq_ms - sd_ms), 2),
                        "bf16_shader_calls": int(p["bf16_shader_calls"]),
                        "fp16_fallback_calls": int(p["fp16_fallback_calls"]),
                        "mps_current_mb": round(torch.mps.current_allocated_memory() / (1 << 20), 1),
                        "mps_driver_mb": round(torch.mps.driver_allocated_memory() / (1 << 20), 1),
                    })
            torch.mps.synchronize()
            total_s = time.perf_counter() - t_all0
            last_lg = o.logits[0, -1].float().cpu().numpy()
        del cache_obj, pkv, o
        torch.mps.empty_cache()
        return ctx_len / max(total_s, 1e-6), total_s, last_lg, chunk_rows

    interleaved: dict[str, list[float]] = {"fp16": [], "v2": [], "v2_scratch": []}
    last_lgs: dict[str, np.ndarray] = {}
    for _rep in range(3):
        for mode in ("fp16", "v2", "v2_scratch"):
            tps, _s, lg, _ = _run_8k(mode, profile_chunks=False)
            interleaved[mode].append(round(tps, 1))
            last_lgs[mode] = lg

    obs_scr = tuner.compare_outputs(last_lgs["v2"], last_lgs["v2_scratch"], governing_dtype="bfloat16")
    diag["interleaved_8k_before_v1"] = {
        mode: {
            "median_tps": round(statistics.median(vals), 1),
            "runs_tps": vals,
        }
        for mode, vals in interleaved.items()
    }
    diag["v2_scratch_vs_v2_max_abs"] = round(obs_scr.max_abs_diff, 7)
    assert obs_scr.max_abs_diff <= 1e-4, f"dequant_scratch diverged from fresh v2: {obs_scr}"

    # 3. Per-chunk 8K stage breakdown (`fp16` vs `v2` vs `v2_scratch`)
    fp16_sync_tps, fp16_sync_s, _, fp16_chunks = _run_8k("fp16", profile_chunks=True)
    v2_sync_tps, v2_sync_s, _, v2_chunks = _run_8k("v2", profile_chunks=True)
    v2s_sync_tps, v2s_sync_s, _, v2s_chunks = _run_8k("v2_scratch", profile_chunks=True)

    def _sum_chunks(rows):
        return {
            "total_ms": round(sum(r["chunk_ms"] for r in rows), 1),
            "update_ms": round(sum(r["update_ms"] for r in rows), 1),
            "dequant_ms": round(sum(r["dequant_ms"] for r in rows), 1),
            "sdpa_ms": round(sum(r["sdpa_ms"] for r in rows), 1),
            "other_ms": round(sum(r["other_ms"] for r in rows), 1),
            "peak_driver_mb": round(max((r["mps_driver_mb"] for r in rows), default=0.0), 1),
            "peak_current_mb": round(max((r["mps_current_mb"] for r in rows), default=0.0), 1),
            "bf16_shader_calls": sum(r["bf16_shader_calls"] for r in rows),
            "fp16_fallback_calls": sum(r["fp16_fallback_calls"] for r in rows),
        }

    diag["per_chunk_8k_breakdown"] = {
        "fp16": {"synced_tps": round(fp16_sync_tps, 1), "totals": _sum_chunks(fp16_chunks), "chunks": fp16_chunks},
        "v2": {"synced_tps": round(v2_sync_tps, 1), "totals": _sum_chunks(v2_chunks), "chunks": v2_chunks},
        "v2_scratch": {"synced_tps": round(v2s_sync_tps, 1), "totals": _sum_chunks(v2s_chunks), "chunks": v2s_chunks},
    }
    return diag


def _bench_real_models(model_path: Path) -> dict:
    """Teacher-forced 24-position KL & top-1 agreement + 4K & 32K decode tok/s on both MLX and Torch MPS."""
    out: dict = {"model": str(model_path.name)}

    # --- MLX real model ---
    import mlx.core as mx
    import mlx_lm
    from mlx_lm.models.cache import KVCache, QuantizedKVCache

    model, tok = mlx_lm.load(str(model_path))
    mlx_kv.patch_mlx_attention(model)
    n_layers = len(model.layers)
    max_ctx = int(getattr(getattr(model, "args", None), "max_position_embeddings", 8192) or 8192)
    base_ids = tok.encode(PROBE_TEXT)
    probe_ids = (base_ids * ((256 // max(1, len(base_ids))) + 1))[:256]

    def _mlx_teacher_forced(caches):
        # Prefill 232 tokens, then 24 single-token teacher-forced decode steps (exact kv_formats protocol)
        x_pre = mx.array([probe_ids[:-24]], dtype=mx.int32)
        lg = model(x_pre, cache=caches)[:, -1:, :]
        mx.eval(lg)
        rows = [np.array(lg[0].astype(mx.float32))]
        for tok_id in probe_ids[-24:-1]:
            lg = model(mx.array([[tok_id]], dtype=mx.int32), cache=caches)[:, -1:, :]
            mx.eval(lg)
            rows.append(np.array(lg[0].astype(mx.float32)))
        return np.concatenate(rows, axis=0)  # [24, V]

    ref_mlx_lg = _mlx_teacher_forced([KVCache() for _ in range(n_layers)])
    v1_mlx_lg = _mlx_teacher_forced([mlx_kv.make_mlx_cache("fused_k8v4", model, i, n_layers, {"boundary_layers": 2}) for i in range(n_layers)])
    v2_mlx_lg = _mlx_teacher_forced([mlx_kv.make_mlx_cache("fused_k8v4_v2", model, i, n_layers, {"boundary_layers": 2}) for i in range(n_layers)])

    kl_v1_fp, ag_v1_fp = _kl_and_agree(ref_mlx_lg, v1_mlx_lg)
    kl_v2_fp, ag_v2_fp = _kl_and_agree(ref_mlx_lg, v2_mlx_lg)
    kl_v2_v1, ag_v2_v1 = _kl_and_agree(v1_mlx_lg, v2_mlx_lg)
    obs_v2_v1 = tuner.compare_outputs(v1_mlx_lg, v2_mlx_lg, governing_dtype="float16")

    mlx_bench = {}
    lengths = [4096, 32768] if max_ctx >= 32768 else [4096, min(8192, max_ctx)]
    for ctx_len in lengths:
        pids = (base_ids * ((ctx_len // max(1, len(base_ids))) + 1))[:ctx_len]
        xp = mx.array([pids], dtype=mx.int32)
        mlx_bench[str(ctx_len)] = {}
        for fmt in ("fp16", "qkv_8bit", "fused_k8v4", "fused_k8v4_fast_prefill", "fused_k8v4_v2"):
            if fmt == "fp16":
                caches = [KVCache() for _ in range(n_layers)]
            elif fmt == "qkv_8bit":
                caches = [QuantizedKVCache(group_size=64, bits=8) for _ in range(n_layers)]
            elif fmt == "fused_k8v4_fast_prefill":
                caches = [mlx_kv.make_mlx_cache("fused_k8v4", model, i, n_layers, {"boundary_layers": 2, "fast_prefill": True}) for i in range(n_layers)]
            else:
                caches = [mlx_kv.make_mlx_cache(fmt, model, i, n_layers, {"boundary_layers": 2}) for i in range(n_layers)]
            t0 = time.perf_counter()
            for i in range(0, ctx_len, 512):
                o = model(xp[:, i : i + 512], cache=caches)
                mx.eval(o)
            pre_tps = ctx_len / max(time.perf_counter() - t0, 1e-6)
            nxt = mx.argmax(o[:, -1, :], axis=-1, keepdims=True)
            for _ in range(2):
                o = model(nxt, cache=caches)
                nxt = mx.argmax(o[:, -1, :], axis=-1, keepdims=True)
                mx.eval(nxt)
            best_dec = 0.0
            for _ in range(2):
                t1 = time.perf_counter()
                for _ in range(16):
                    o = model(nxt, cache=caches)
                    nxt = mx.argmax(o[:, -1, :], axis=-1, keepdims=True)
                    mx.eval(nxt)
                best_dec = max(best_dec, 16.0 / max(time.perf_counter() - t1, 1e-6))
            kv_mb = sum(c.nbytes for c in caches) / (1024 * 1024)
            mlx_bench[str(ctx_len)][fmt] = {
                "prefill_tps": round(pre_tps, 1),
                "decode_tps": round(best_dec, 1),
                "kv_mb": round(kv_mb, 2),
            }
            del caches
            mx.clear_cache()

    out["mlx"] = {
        "max_ctx": max_ctx,
        "probe_24": {
            "v1_vs_fp16": {"kl": round(kl_v1_fp, 6), "top1_agree": round(ag_v1_fp, 4)},
            "v2_vs_fp16": {"kl": round(kl_v2_fp, 6), "top1_agree": round(ag_v2_fp, 4)},
            "v2_vs_v1": {"kl": round(kl_v2_v1, 6), "top1_agree": round(ag_v2_v1, 4), "c1_r_fp16": round(obs_v2_v1.ratio, 4)},
        },
        "bench": mlx_bench,
    }
    del model
    mx.clear_cache()

    # --- Torch MPS real model ---
    from transformers import AutoModelForCausalLM, AutoTokenizer

    attention.install()
    dev = torch.device("mps")
    t_tok = AutoTokenizer.from_pretrained(str(model_path))
    t_model = AutoModelForCausalLM.from_pretrained(str(model_path), dtype=torch.bfloat16).to(dev).eval()
    t_model.set_attn_implementation("bistro")
    t_ids = t_tok.encode(PROBE_TEXT)
    t_probe = (t_ids * ((256 // max(1, len(t_ids))) + 1))[:256]

    def _mps_teacher_forced(cache_obj):
        with torch.inference_mode():
            o = t_model(torch.tensor([t_probe[:-24]], device=dev), past_key_values=cache_obj, use_cache=True)
            rows = [o.logits[0, -1:].float().cpu().numpy()]
            pkv = o.past_key_values
            for tid in t_probe[-24:-1]:
                o = t_model(torch.tensor([[tid]], device=dev), past_key_values=pkv, use_cache=True)
                rows.append(o.logits[0, -1:].float().cpu().numpy())
                pkv = o.past_key_values
            return np.concatenate(rows, axis=0)

    ref_mps_lg = _mps_teacher_forced(None)
    v1_mps_lg = _mps_teacher_forced(torch_kv.make_torch_cache("fused_k8v4", t_model, {"boundary_layers": 2}))
    v2_mps_lg = _mps_teacher_forced(torch_kv.make_torch_cache("fused_k8v4_v2", t_model, {"boundary_layers": 2}))
    torch.mps.empty_cache()

    m_kl_v1, m_ag_v1 = _kl_and_agree(ref_mps_lg, v1_mps_lg)
    m_kl_v2, m_ag_v2 = _kl_and_agree(ref_mps_lg, v2_mps_lg)
    m_kl_21, m_ag_21 = _kl_and_agree(v1_mps_lg, v2_mps_lg)
    m_obs_21 = tuner.compare_outputs(v1_mps_lg, v2_mps_lg, governing_dtype="bfloat16")

    # Run the MPS 8K prefill diagnosis BEFORE slow v1 cooks the GPU (captures thermal vs intrinsic!)
    mps_8k_diag = _diagnose_mps_8k_prefill(t_model, t_ids, dev)

    mps_bench = {}
    for ctx_len in lengths:
        pids = (t_ids * ((ctx_len // max(1, len(t_ids))) + 1))[:ctx_len]
        xp = torch.tensor([pids], device=dev)
        mps_bench[str(ctx_len)] = {}
        # Run fast formats BEFORE slow v1 so v1's 34-second burn does not thermally distort v2 vs fp16;
        # at 8K also append `fp16_after_v1` to directly measure thermal throttling after v1!
        fmts = ("fp16", "fused_k8v4_fast_prefill", "fused_k8v4_v2", "fused_k8v4") + (
            ("fp16_after_v1",) if ctx_len >= 8192 else ()
        )
        for fmt in fmts:
            def _make_c(f=fmt):
                if f in ("fp16", "fp16_after_v1"):
                    return None
                if f == "fused_k8v4_fast_prefill":
                    return torch_kv.make_torch_cache("fused_k8v4", t_model, {"boundary_layers": 2, "fast_prefill": True})
                return torch_kv.make_torch_cache(f, t_model, {"boundary_layers": 2})

            pre_trials: list[float] = []
            best_dec = 0.0
            n_pre_trials = 1 if fmt in ("fused_k8v4", "fp16_after_v1") else 2
            with torch.inference_mode():
                for tr in range(n_pre_trials):
                    cache_obj = _make_c()
                    torch.mps.synchronize()
                    t0 = time.perf_counter()
                    pkv = cache_obj
                    for i in range(0, ctx_len, 512):
                        o = t_model(xp[:, i : i + 512], past_key_values=pkv, use_cache=True, logits_to_keep=1)
                        pkv = o.past_key_values
                    torch.mps.synchronize()
                    pre_trials.append(ctx_len / max(time.perf_counter() - t0, 1e-6))
                    if tr == n_pre_trials - 1 and fmt != "fp16_after_v1":
                        nxt = o.logits[:, -1:].argmax(-1)
                        for _ in range(2):
                            o = t_model(nxt, past_key_values=pkv, use_cache=True, logits_to_keep=1)
                            pkv = o.past_key_values
                            nxt = o.logits[:, -1:].argmax(-1)
                        torch.mps.synchronize()
                        for _ in range(2):
                            t1 = time.perf_counter()
                            for _ in range(16):
                                o = t_model(nxt, past_key_values=pkv, use_cache=True, logits_to_keep=1)
                                pkv = o.past_key_values
                                nxt = o.logits[:, -1:].argmax(-1)
                            torch.mps.synchronize()
                            best_dec = max(best_dec, 16.0 / max(time.perf_counter() - t1, 1e-6))
                    del cache_obj, pkv, o
                    torch.mps.empty_cache()
            mps_bench[str(ctx_len)][fmt] = {
                "prefill_tps": round(max(pre_trials), 1),
                "prefill_trials": [round(x, 1) for x in pre_trials],
                "decode_tps": round(best_dec, 1),
            }

    out["mps"] = {
        "probe_24": {
            "v1_vs_fp16": {"kl": round(m_kl_v1, 6), "top1_agree": round(m_ag_v1, 4)},
            "v2_vs_fp16": {"kl": round(m_kl_v2, 6), "top1_agree": round(m_ag_v2, 4)},
            "v2_vs_v1": {"kl": round(m_kl_21, 6), "top1_agree": round(m_ag_21, 4), "c1_r_bf16": round(m_obs_21.ratio, 4)},
        },
        "mps_8k_prefill_diag": mps_8k_diag,
        "bench": mps_bench,
    }
    del t_model
    torch.mps.empty_cache()
    return out


def main() -> int:
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK_PATH, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            report = {
                "mps_synthetic": _bench_mps_synthetic(),
                "mlx_synthetic": _bench_mlx_synthetic(),
            }
            ckpt = _find_checkpoint()
            if ckpt is not None:
                report["real_model"] = _bench_real_models(ckpt)
            else:
                report["real_model"] = {"skipped": "no locally cached Qwen2.5-0.5B or SmolLM2 checkpoint found"}
            OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps(report, indent=2))
        finally:
            _TD.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
