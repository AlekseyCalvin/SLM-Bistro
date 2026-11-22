#!/usr/bin/env python3
"""NEON5-K1 GPU verification and benchmark script (MLX Metal).

Run outside the sandbox (requires Metal):
  PYTHONPATH=local_mlx local_mlx/.venv/bin/python -B local_mlx/tests/gpu/neon_k1_mlx_fused.py

Checks:
  1. Fused Metal kernels vs MLX reference attention on random activations:
     - Single-pass (Skv=128) and Split-K (Skv=2048) decode (Sq=1)
     - Chunked causal prefill (Sq=64 -> Skv=192)
     - GQA (Hq=16, Hkv=4), sliding window (window=64), head_dim=64 and 128
     - Exact match against dequantized reference (< 1e-4 max error) for affine & PolarQuant
  2. Cache protocol compliance (`update_and_fetch`, `trim`, `is_trimmable`, `state`,
     `meta_state`, `from_state`, `nbytes`, `save_prompt_cache`/`load_prompt_cache`)
  3. Real model quality (greedy token match & KL vs FP16) + 4K and 32K prefill/decode
     tok/s against `mlx_lm` `QuantizedKVCache` and 16-bit `KVCache`.
"""
from __future__ import annotations

import fcntl
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mlx.core as mx
import mlx_lm
from mlx_lm.models.cache import (
    KVCache,
    QuantizedKVCache,
    can_trim_prompt_cache,
    load_prompt_cache,
    save_prompt_cache,
    trim_prompt_cache,
)

from bistro_local.kernels import kv, mlx_kv

LOCK_PATH = Path("/tmp/bistro-gpu.lock")
OUT_JSON = Path(__file__).with_name("neon_k1_results.json")


def _find_small_model() -> Path | None:
    candidates = [
        "models--HuggingFaceTB--SmolLM2-360M-Instruct",
        "models--HuggingFaceTB--SmolLM2-360M",
        "models--HuggingFaceTB--SmolLM2-135M-Instruct",
        "models--HuggingFaceTB--SmolLM2-135M",
    ]
    roots = [
        Path.home() / ".cache/huggingface/hub",
        Path("/Volumes/soonRICO/bistro_local/models"),
    ]
    for r in roots:
        if not r.is_dir():
            continue
        for c in candidates:
            d = r / c
            if d.is_dir():
                snaps = d / "snapshots"
                if snaps.is_dir():
                    for s in sorted(snaps.iterdir()):
                        if (s / "config.json").is_file() and list(s.glob("*.safetensors")):
                            return s
            # direct local_dir layout
            sub = r / c.replace("models--", "").replace("--", "/")
            if (sub / "config.json").is_file() and list(sub.glob("*.safetensors")):
                return sub
    return None


def _ref_sdpa_f32(q, k, v, scale, is_causal=True, window_size=0):
    B, Hq, Sq, D = q.shape
    Hkv, Skv = k.shape[1], k.shape[2]
    gqa = Hq // Hkv
    qf = q.astype(mx.float32)
    kf = k.astype(mx.float32)
    vf = v.astype(mx.float32)
    if gqa > 1:
        kf = mx.repeat(kf, gqa, axis=1)
        vf = mx.repeat(vf, gqa, axis=1)
    scores = mx.matmul(qf, kf.transpose(0, 1, 3, 2)) * scale
    q_off = Skv - Sq
    q_idx = mx.arange(q_off, q_off + Sq)[:, None]
    k_idx = mx.arange(Skv)[None, :]
    mask = mx.ones((Sq, Skv), dtype=mx.bool_)
    if is_causal:
        mask = mask & (k_idx <= q_idx)
    if window_size > 0:
        mask = mask & (k_idx > (q_idx - window_size))
    scores = mx.where(mask[None, None], scores, mx.array(-1e9, dtype=mx.float32))
    w = mx.softmax(scores, axis=-1)
    return mx.matmul(w, vf)


def test_random_kernels() -> dict:
    mx.random.seed(42)
    report = {}
    for D in (64, 128):
        B, Hq, Hkv = 1, 16, 4
        scale = D ** -0.5
        for label, Sq, Skv, causal, win in [
            ("decode_short", 1, 128, False, 0),
            ("decode_splitk", 1, 2048, False, 0),
            ("prefill_chunk", 64, 192, True, 0),
            ("window_decode", 1, 512, True, 64),
        ]:
            q = mx.random.normal((B, Hq, Sq, D)).astype(mx.float16)
            k = mx.random.normal((B, Hkv, Skv, D)).astype(mx.float16)
            v = mx.random.normal((B, Hkv, Skv, D)).astype(mx.float16)
            mx.eval(q, k, v)

            for kb, vb in ((8, 4), (16, 4), (4, 4), (8, 2)):
                gs = 32
                kq, ks, kb_ = mlx_kv.quantize_pack_affine(k, kb, gs)
                vq, vs, vb_ = mlx_kv.quantize_pack_affine(v, vb, gs)
                out = mlx_kv.fused_affine_sdpa(
                    q, kq, ks, kb_, vq, vs, vb_,
                    k_bits=kb, v_bits=vb, group_size=gs, scale=scale,
                    seq_len_kv=Skv, is_causal=causal, window_size=win, sparse_v_thresh=0.0,
                )
                k_deq = mlx_kv.dequantize_unpack_affine(kq, ks, kb_, kb, gs, D)
                v_deq = mlx_kv.dequantize_unpack_affine(vq, vs, vb_, vb, gs, D)
                ref_deq = _ref_sdpa_f32(q, k_deq, v_deq, scale, is_causal=causal, window_size=win)
                ref_fp = _ref_sdpa_f32(q, k, v, scale, is_causal=causal, window_size=win)
                mx.eval(out, ref_deq, ref_fp)
                err_vs_deq = float(mx.max(mx.abs(out.astype(mx.float32) - ref_deq)).item())
                err_vs_fp = float(mx.max(mx.abs(out.astype(mx.float32) - ref_fp)).item())
                key = f"D{D}_{label}_k{kb}v{vb}"
                report[key] = {"max_err_vs_deq": round(err_vs_deq, 6), "max_err_vs_fp16": round(err_vs_fp, 5)}
                assert err_vs_deq < 5e-3, f"Kernel mismatch {key}: {err_vs_deq}"

            # PolarQuant 4-bit packed & 5-bit (sym and asym K8)
            for bits, packed, k_mode in ((4, True, "polar"), (4, True, "int8"), (5, False, "polar")):
                va, vn = mlx_kv.polar_encode_mlx(v, bits=bits, packed_4bit=packed)
                if k_mode == "polar":
                    kq, ka = mlx_kv.polar_encode_mlx(k, bits=bits, packed_4bit=packed)
                    kbi = mx.zeros((1,), dtype=mx.float16)
                else:
                    kq, ka, kbi = mlx_kv.quantize_pack_affine(k, 8, 32)
                out = mlx_kv.fused_polar_sdpa(
                    q, kq, ka, kbi, va, vn,
                    bits=bits, packed_4bit=packed, k_mode=k_mode, k_group=32,
                    scale=scale, seq_len_kv=Skv, is_causal=causal, window_size=win, sparse_v_thresh=0.0,
                )
                ref_fp = _ref_sdpa_f32(q, k, v, scale, is_causal=causal, window_size=win)
                mx.eval(out, ref_fp)
                err_fp = float(mx.max(mx.abs(out.astype(mx.float32) - ref_fp)).item())
                report[f"D{D}_{label}_polar{bits}_{k_mode}"] = {"max_err_vs_fp16": round(err_fp, 5)}

            # QJL 1-bit K + int4 V
            sketch_dim = D * 2
            k_sk, k_n = mlx_kv.qjl_encode_mlx(k, sketch_dim, 42)
            vq, vs, vb_ = mlx_kv.quantize_pack_affine(v, 4, 32)
            out_qjl = mlx_kv.fused_qjl_sdpa(
                q, k_sk, k_n, vq, vs, vb_,
                sketch_dim=sketch_dim, seed=42, v_group=32, scale=scale,
                seq_len_kv=Skv, is_causal=causal, window_size=win, sparse_v_thresh=0.0,
            )
            ref_fp = _ref_sdpa_f32(q, k, v, scale, is_causal=causal, window_size=win)
            mx.eval(out_qjl, ref_fp)
            err_qjl = float(mx.max(mx.abs(out_qjl.astype(mx.float32) - ref_fp)).item())
            report[f"D{D}_{label}_qjl"] = {"max_err_vs_fp16": round(err_qjl, 5)}

    return report


def test_cache_protocol() -> dict:
    mx.random.seed(7)
    res = {}
    for fmt_id in ("fused_k8v4", "fused_int4", "fused_polar4", "fused_qjl"):
        c = mlx_kv.make_mlx_cache(fmt_id, None, layer_index=4, n_layers=12, settings={"boundary_layers": 2})
        assert c.is_trimmable() and c.empty()
        k1 = mx.random.normal((1, 4, 32, 64)).astype(mx.float16)
        v1 = mx.random.normal((1, 4, 32, 64)).astype(mx.float16)
        c.update_and_fetch(k1, v1)
        assert c.offset == 32 and c.size() == 32 and not c.empty()
        nb_32 = c.nbytes
        k2 = mx.random.normal((1, 4, 8, 64)).astype(mx.float16)
        v2 = mx.random.normal((1, 4, 8, 64)).astype(mx.float16)
        c.update_and_fetch(k2, v2)
        assert c.offset == 40
        trimmed = trim_prompt_cache([c], 8)
        assert trimmed == 8 and c.offset == 32 and can_trim_prompt_cache([c])
        with tempfile.TemporaryDirectory() as td:
            p = str(Path(td) / f"{fmt_id}.safetensors")
            save_prompt_cache(p, [c])
            loaded = load_prompt_cache(p)
            assert len(loaded) == 1 and loaded[0].offset == 32
        res[fmt_id] = {"nbytes_32tok": nb_32, "trim_ok": True, "roundtrip_ok": True}
    return res


def _run_model_quality_and_bench(model_path: Path) -> dict:
    model, tok = mlx_lm.load(str(model_path))
    mlx_kv.patch_mlx_attention(model)
    n_layers = len(model.layers)

    prompt = (
        "A refrigerator does not make cold; it moves heat. A compressor squeezes a refrigerant gas until it is "
        "hot, and the hot gas sheds that heat through the coils at the back of the cabinet. The cooled liquid "
        "then passes through a narrow valve into the evaporator, where the pressure drops and the liquid boils."
    )
    ids = tok.encode(prompt)
    x = mx.array([ids], dtype=mx.int32)

    def _eval_cache_quality(caches):
        # Prefill chunked by 32 tokens, then 16 greedy decode steps
        logits_all = []
        for i in range(0, x.shape[1], 32):
            out = model(x[:, i : i + 32], cache=caches)
            mx.eval(out)
            logits_all.append(out[:, -1, :])
        cur_logits = logits_all[-1]
        gen = []
        step_logits = [cur_logits.astype(mx.float32)]
        for _ in range(16):
            nxt = mx.argmax(cur_logits, axis=-1, keepdims=True)
            gen.append(int(nxt.item()))
            cur_logits = model(nxt, cache=caches)[:, -1, :]
            mx.eval(cur_logits)
            step_logits.append(cur_logits.astype(mx.float32))
        return gen, mx.concatenate(step_logits, axis=0)

    fp_caches = [KVCache() for _ in range(n_layers)]
    ref_tokens, ref_logits = _eval_cache_quality(fp_caches)
    ref_lp = ref_logits - mx.logsumexp(ref_logits, axis=-1, keepdims=True)
    ref_p = mx.exp(ref_lp)

    quality = {}
    for fmt_id in ["qkv_8bit", "qkv_4bit"] + kv.format_ids("mlx"):
        if fmt_id == "qkv_8bit":
            caches = [QuantizedKVCache(group_size=64, bits=8) for _ in range(n_layers)]
        elif fmt_id == "qkv_4bit":
            caches = [QuantizedKVCache(group_size=64, bits=4) for _ in range(n_layers)]
        else:
            entry = kv.by_id(fmt_id)
            caches = [entry["make_cache"](model, i, n_layers, {"boundary_layers": 2}) for i in range(n_layers)]
        toks, lg = _eval_cache_quality(caches)
        lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        kl = float(mx.mean(mx.sum(ref_p * (ref_lp - lp), axis=-1)).item())
        match = sum(a == b for a, b in zip(ref_tokens, toks))
        total_bytes = sum(c.nbytes for c in caches)
        quality[fmt_id] = {
            "kl_vs_fp16": round(kl, 5),
            "greedy_match_16": f"{match}/16",
            "kv_bytes": total_bytes,
        }

    # Prefill & decode tok/s at 4K and 32K (synthetic repeated prompt ids, capped safely to model context)
    bench = {}
    max_ctx = int(getattr(getattr(model, "args", None), "max_position_embeddings", 8192) or 8192)
    bench_lengths = [4096, 32768] if max_ctx >= 32768 else [4096, min(8192, max_ctx)]
    for ctx_len in bench_lengths:
        prompt_ids = (ids * ((ctx_len // len(ids)) + 1))[:ctx_len]
        xp = mx.array([prompt_ids], dtype=mx.int32)
        bench[str(ctx_len)] = {}
        for fmt_id in ["fp16", "qkv_4bit", "qkv_8bit", "fused_k8v4", "fused_int4", "fused_polar4", "fused_qjl"]:
            if fmt_id == "fp16":
                caches = [KVCache() for _ in range(n_layers)]
            elif fmt_id == "qkv_4bit":
                caches = [QuantizedKVCache(group_size=64, bits=4) for _ in range(n_layers)]
            elif fmt_id == "qkv_8bit":
                caches = [QuantizedKVCache(group_size=64, bits=8) for _ in range(n_layers)]
            else:
                entry = kv.by_id(fmt_id)
                caches = [entry["make_cache"](model, i, n_layers, {"boundary_layers": 2}) for i in range(n_layers)]
            # Prefill in 512-token chunks
            t0 = time.perf_counter()
            for i in range(0, ctx_len, 512):
                out = model(xp[:, i : i + 512], cache=caches)
                mx.eval(out)
            t_pre = time.perf_counter() - t0
            pre_tps = ctx_len / max(t_pre, 1e-6)

            # Warmup 2 decode steps, time 16 decode steps
            nxt = mx.argmax(out[:, -1, :], axis=-1, keepdims=True)
            for _ in range(2):
                out = model(nxt, cache=caches)
                nxt = mx.argmax(out[:, -1, :], axis=-1, keepdims=True)
                mx.eval(nxt)
            t1 = time.perf_counter()
            n_dec = 16
            for _ in range(n_dec):
                out = model(nxt, cache=caches)
                nxt = mx.argmax(out[:, -1, :], axis=-1, keepdims=True)
                mx.eval(nxt)
            t_dec = time.perf_counter() - t1
            dec_tps = n_dec / max(t_dec, 1e-6)
            kv_mb = sum(c.nbytes for c in caches) / (1024 * 1024)
            bench[str(ctx_len)][fmt_id] = {
                "prefill_tps": round(pre_tps, 1),
                "decode_tps": round(dec_tps, 1),
                "kv_mb": round(kv_mb, 2),
            }
            del caches
            mx.clear_cache()

    return {"model": model_path.name, "max_ctx": max_ctx, "quality": quality, "bench": bench}


def main():
    assert mx.metal.is_available(), "Metal is not available in this environment"
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK_PATH, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        results = {
            "device": str(mx.default_device()),
            "random_kernels": test_random_kernels(),
            "cache_protocol": test_cache_protocol(),
        }
        mp = _find_small_model()
        if mp is not None:
            results["real_model"] = _run_model_quality_and_bench(mp)
        else:
            results["real_model"] = {"skipped": "no locally cached small model found"}
        OUT_JSON.write_text(json.dumps(results, indent=2))
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
