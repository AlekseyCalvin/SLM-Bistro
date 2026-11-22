#!/usr/bin/env python3
"""NEON5-K2 GPU verification and benchmark script (Torch MPS: UMFA + compile_shader fused KV).

Run outside the sandbox (requires Metal/MPS):
  PYTHONPATH=local_mlx local_mlx/.venv/bin/python -B local_mlx/tests/gpu/neon_k2_torch_mps.py

Checks:
  1. UMFA (`umfa`, `umfa_int8`, `umfa_int4`) status, correctness vs PyTorch SDPA on MPS, and speed
  2. K1 fused compressed-KV Metal shaders on MPS via `torch.mps.compile_shader` (single-pass,
     Split-K, chunked causal prefill, sliding window, affine + PolarQuant + QJL)
  3. `attention.py:tune` on a locally cached SmolLM2 model on MPS (left-padded KL gate + speed)
  4. Real-model decode & prefill comparison with `fused_k8v4`, `fused_int4`, `fused_polar4` on MPS.
"""
from __future__ import annotations

import fcntl
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from bistro_local import attention
from bistro_local.kernels import kv, mfa, torch_kv

LOCK_PATH = Path("/tmp/bistro-gpu.lock")
OUT_JSON = Path(__file__).with_name("neon_k2_results.json")


def _find_small_model() -> Path | None:
    candidates = [
        "models--HuggingFaceTB--SmolLM2-360M-Instruct",
        "models--HuggingFaceTB--SmolLM2-360M",
        "models--HuggingFaceTB--SmolLM2-135M-Instruct",
        "models--HuggingFaceTB--SmolLM2-135M",
    ]
    roots = [Path.home() / ".cache/huggingface/hub", Path("/Volumes/soonRICO/bistro_local/models")]
    for r in roots:
        if not r.is_dir():
            continue
        for c in candidates:
            d = r / c
            if (d / "snapshots").is_dir():
                for s in sorted((d / "snapshots").iterdir()):
                    if (s / "config.json").is_file() and list(s.glob("*.safetensors")):
                        return s
            sub = r / c.replace("models--", "").replace("--", "/")
            if (sub / "config.json").is_file() and list(sub.glob("*.safetensors")):
                return sub
    return None


def test_umfa_kernels() -> dict:
    rep = {"status": mfa.status(), "benchmarks": {}}
    if not mfa.is_available():
        return rep
    dev = torch.device("mps")
    torch.manual_seed(0)
    for S, D, dt in [(512, 64, torch.float16), (1024, 128, torch.float16), (2048, 128, torch.bfloat16)]:
        q = torch.randn(1, 8, S, D, device=dev, dtype=dt)
        k = torch.randn(1, 8, S, D, device=dev, dtype=dt)
        v = torch.randn(1, 8, S, D, device=dev, dtype=dt)
        ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        torch.mps.synchronize()

        # Time PyTorch SDPA
        for _ in range(3):
            F.scaled_dot_product_attention(q, k, v, is_causal=True)
        torch.mps.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            F.scaled_dot_product_attention(q, k, v, is_causal=True)
        torch.mps.synchronize()
        sdpa_ms = (time.perf_counter() - t0) * 100.0

        row = {"sdpa_ms": round(sdpa_ms, 3)}
        for mode, prec in [("umfa", None), ("umfa_int8", "int8"), ("umfa_int4", "int4")]:
            try:
                out = mfa._call_umfa(q, k, v, is_causal=True, precision=prec)
                torch.mps.synchronize()
                err = float((out.float() - ref.float()).abs().max().item())
                for _ in range(2):
                    mfa._call_umfa(q, k, v, is_causal=True, precision=prec)
                torch.mps.synchronize()
                t1 = time.perf_counter()
                for _ in range(10):
                    mfa._call_umfa(q, k, v, is_causal=True, precision=prec)
                torch.mps.synchronize()
                ms = (time.perf_counter() - t1) * 100.0
                row[mode] = {"ms": round(ms, 3), "speedup_vs_sdpa": round(sdpa_ms / max(ms, 1e-6), 2), "max_err": round(err, 5)}
            except Exception as exc:
                row[mode] = {"error": f"{type(exc).__name__}: {str(exc)[:180]}"}
        rep["benchmarks"][f"S{S}_D{D}_{str(dt).replace('torch.', '')}"] = row
    return rep


def test_mps_compile_shader_kv() -> dict:
    dev = torch.device("mps")
    torch.manual_seed(42)
    rep = {}
    for D in (64, 128):
        B, Hq, Hkv = 1, 16, 4
        scale = D ** -0.5
        for label, Sq, Skv, causal, win in [
            ("decode_short", 1, 128, False, 0),
            ("decode_splitk", 1, 2048, False, 0),
            ("prefill_chunk", 64, 192, True, 0),
            ("window_decode", 1, 512, True, 64),
        ]:
            q = torch.randn(B, Hq, Sq, D, device=dev, dtype=torch.float16)
            k = torch.randn(B, Hkv, Skv, D, device=dev, dtype=torch.float16)
            v = torch.randn(B, Hkv, Skv, D, device=dev, dtype=torch.float16)

            for kb, vb in ((8, 4), (16, 4), (4, 4), (8, 2)):
                kq, ks, kb_ = torch_kv.quantize_pack_affine(k, kb, 32)
                vq, vs, vb_ = torch_kv.quantize_pack_affine(v, vb, 32)
                out = torch_kv.fused_affine_sdpa_torch(
                    q, kq, ks, kb_, vq, vs, vb_,
                    k_bits=kb, v_bits=vb, group_size=32, scale=scale,
                    seq_len_kv=Skv, is_causal=causal, window_size=win, sparse_v_thresh=0.0,
                )
                torch.mps.synchronize()
                k_deq = torch_kv.dequantize_unpack_affine(kq, ks, kb_, kb, 32, D)
                v_deq = torch_kv.dequantize_unpack_affine(vq, vs, vb_, vb, 32, D)
                ref = torch_kv._ref_attention_f32(q, k_deq, v_deq, scale, causal, win)
                err = float((out.float() - ref.float()).abs().max().item())
                key = f"D{D}_{label}_k{kb}v{vb}"
                rep[key] = {"max_err_vs_deq": round(err, 6)}
                assert err < 5e-3, f"MPS shader mismatch {key}: {err}"

            # Polar4 & QJL
            kq, ka = torch_kv.polar_encode_torch(k, bits=4, packed_4bit=True)
            va, vn = torch_kv.polar_encode_torch(v, bits=4, packed_4bit=True)
            dummy = torch.zeros(1, dtype=torch.float16, device=dev)
            out_p = torch_kv.fused_polar_sdpa_torch(
                q, kq, ka, dummy, va, vn, bits=4, packed_4bit=True, k_mode="polar", k_group=32,
                scale=scale, seq_len_kv=Skv, is_causal=causal, window_size=win, sparse_v_thresh=0.0,
            )
            torch.mps.synchronize()
            ref_fp = torch_kv._ref_attention_f32(q, k.float(), v.float(), scale, causal, win)
            rep[f"D{D}_{label}_polar4"] = {"max_err_vs_fp16": round(float((out_p.float() - ref_fp.float()).abs().max().item()), 5)}

            k_sk, k_n = torch_kv.qjl_encode_torch(k, D * 2, 42)
            vq, vs, vb_ = torch_kv.quantize_pack_affine(v, 4, 32)
            out_q = torch_kv.fused_qjl_sdpa_torch(
                q, k_sk, k_n, vq, vs, vb_, sketch_dim=D * 2, seed=42, v_group=32,
                scale=scale, seq_len_kv=Skv, is_causal=causal, window_size=win, sparse_v_thresh=0.0,
            )
            torch.mps.synchronize()
            rep[f"D{D}_{label}_qjl"] = {"max_err_vs_fp16": round(float((out_q.float() - ref_fp.float()).abs().max().item()), 5)}
    return rep


def test_tune_and_model_mps(model_path: Path) -> dict:
    attention.install()
    dev = torch.device("mps")
    tok = AutoTokenizer.from_pretrained(str(model_path))
    model = AutoModelForCausalLM.from_pretrained(str(model_path), dtype=torch.bfloat16).to(dev).eval()
    tune_rep = attention.tune(model, tok=tok, key=f"neon_k2_{model_path.name}_nocache")

    # Verify fused KV caches on MPS with real model
    ids = tok(attention.PROBE_TEXT, return_tensors="pt").input_ids.to(dev)
    model.set_attn_implementation("bistro")
    with torch.inference_mode():
        ref = model.generate(ids, max_new_tokens=16, do_sample=False)
        ref_logits = model(ids).logits[:, -1].float().log_softmax(-1)
        ref_p = ref_logits.exp()

    kv_rep = {}
    for fmt_id in ("fused_k8v4", "fused_int4", "fused_polar4"):
        cache = torch_kv.make_torch_cache(fmt_id, model, settings={"boundary_layers": 2})
        with torch.inference_mode():
            out = model(ids, past_key_values=cache, use_cache=True)
            lp = out.logits[:, -1].float().log_softmax(-1)
            kl = float((ref_p * (ref_logits - lp)).sum(-1).mean().item())
            # 16 greedy decode steps
            nxt = out.logits[:, -1:].argmax(-1)
            gen = [int(nxt.item())]
            t0 = time.perf_counter()
            for _ in range(15):
                o = model(nxt, past_key_values=cache, use_cache=True)
                nxt = o.logits[:, -1:].argmax(-1)
                gen.append(int(nxt.item()))
            torch.mps.synchronize()
            dt = time.perf_counter() - t0
        ref_gen = ref[0, ids.shape[1] : ids.shape[1] + 16].tolist()
        kv_rep[fmt_id] = {
            "kl_next_token": round(kl, 5),
            "greedy_match_16": f"{sum(a == b for a, b in zip(ref_gen, gen))}/16",
            "decode_tps": round(15.0 / max(dt, 1e-6), 1),
            "kv_bytes": sum(l.nbytes for l in cache.layers),
        }
    return {"model": model_path.name, "tune": tune_rep, "fused_kv": kv_rep}


def main():
    assert torch.backends.mps.is_available(), "PyTorch MPS is not available in this environment"
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK_PATH, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        results = {
            "torch": torch.__version__,
            "umfa": test_umfa_kernels(),
            "mps_fused_kv": test_mps_compile_shader_kv(),
        }
        mp = _find_small_model()
        results["real_model"] = test_tune_and_model_mps(mp) if mp else {"skipped": "no cached small model"}
        OUT_JSON.write_text(json.dumps(results, indent=2))
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
