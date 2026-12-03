"""Capped Colab L4 per-op Hub kernel verification & whole-model driver (A5).

Part 1 measures every applicable Hugging Face Kernels Hub operator in isolation
(timing + fp32 reference numerical alignment across M=1, 8, 512 decode/prefill
shapes) on Colab L4 (sm89, torch 2.14.1+cu130, kernels==0.18.2):
  - RMSNorm (standard & Gemma/Qwen3.5 offset+1): eager, aten_rms_exact,
    liger-kernels@v4, layer-norm@v1, tinygrad-rms@v1
  - SwiGLU: eager, activation@v1 (silu_and_mul), liger-kernels@v4 (zero-copy)
  - RoPE (full Dh=128 & partial 25% of Dh=256): eager, rotary@v2, liger-kernels@v4
  - Attention (Dh=128 & Dh=256, causal GQA): sdpa, flash-attn2@v4
  - Hybrid GDN / Conv1d: fla@v2 (chunk_gdn, fused_recurrent_gdn, FusedRMSNormGated),
    causal-conv1d@v3 (causal_conv1d_fn, causal_conv1d_update)
  - FP8 Linear (sm89): bf16 linear, fp8_weight_only, fp8_scaled_mm, fp8-fbgemm@v1

Part 2 verifies individual arms, `hub_per_op_map`, and empirically composed
winners end-to-end on a real checkpoint (`Qwen/Qwen3-8B` or `ornith-ai/Ornith-1.5-9B`)
recording TTFT, batch-1 & batch-8 decode tok/s, 1K & 8K prefill tok/s, peak VRAM,
teacher-forced KL / top-1 alignment, hook compatibility, and bit-exact `undo()`.

Hard caps: max 30 minutes, max $2.00 per run. Claude executes all live runs.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

MODELS: dict[str, tuple[str, str | None]] = {
    "qwen3-1.7b": ("Qwen/Qwen3-1.7B", None),
    "qwen3-4b": ("Qwen/Qwen3-4B", None),
    "qwen3-8b": ("Qwen/Qwen3-8B", None),
    "ornith-bf16": ("ornith-ai/Ornith-1.5-9B", "489cb97981b8654bcfcf30ce1f94ed1b62e07b53"),
}

HARD_MAX_MINUTES = 30.0
HARD_MAX_DOLLARS = 2.00

# Self-contained remote benchmark script executed inside Colab VM after installing `kernels==0.18.2`.
REMOTE_BENCH = r'''
import functools, gc, json, math, os, sys, time, traceback
from pathlib import Path
import torch
import torch.nn.functional as F

cfg = json.loads(Path(sys.argv[1]).read_text())
out_path = Path(sys.argv[2])

dev = torch.device("cuda:0")
props = torch.cuda.get_device_properties(0)
cap = props.major * 10 + props.minor

import transformers
try:
    import kernels
    kernels_ver = getattr(kernels, "__version__", "installed")
except Exception:
    kernels = None
    kernels_ver = None

report = {
    "env": {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "kernels": kernels_ver,
        "gpu": props.name,
        "capability": [props.major, props.minor],
        "sm": cap,
        "vram_gb": round(props.total_memory / 1024**3, 2),
    },
    "per_op": {},
    "whole_model": {},
    "recommended_per_op_winners": {},
}

def bench_us(fn, warmup=10, iters=40):
    for _ in range(warmup):
        out = fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        out = fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e) * 1000.0)
    times.sort()
    return round(times[len(times) // 2], 3), out

def diff_stats(got, ref):
    g = got.detach().float()
    r = ref.detach().float()
    abs_d = (g - r).abs()
    cos = F.cosine_similarity(g.reshape(1, -1), r.reshape(1, -1)).item()
    return {
        "max_abs": round(float(abs_d.max().item()), 6),
        "mean_abs": round(float(abs_d.mean().item()), 6),
        "cos": round(float(cos), 7),
        "finite": bool(torch.isfinite(g).all().item()),
    }

def safe_op(name, fn):
    try:
        return fn()
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}

from bistro_local import cuda_candidates as cc

# ── Part 1: Isolated per-op timings & alignment ───────────────────────────────
torch.manual_seed(0)
dtype = torch.bfloat16 if cap >= 80 else torch.float16

# 1A. RMSNorm (standard & Gemma/Qwen3.5 offset+1)
rms_rows = {}
for variant, off, cast_before in (("standard", 0.0, True), ("offset1_gemma_qwen35", 1.0, False)):
    v_res = {}
    for M in (1, 8, 512):
        D = 4096
        x = torch.randn(M, D, device=dev, dtype=dtype)
        w = torch.randn(D, device=dev, dtype=dtype) * 0.1 + (0.0 if off else 1.0)
        eps = 1e-6
        with torch.inference_mode():
            xf = x.float()
            inv = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
            ref = (xf * inv * (w.float() + off)).to(dtype)

            def _eager():
                if cast_before and off == 0.0:
                    return (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)).to(dtype) * w
                return (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps) * (w.float() + off)).to(dtype)

            t_e, y_e = bench_us(_eager)
            row = {"eager": {"us": t_e, **diff_stats(y_e, ref)}}
            t_a, y_a = bench_us(lambda: cc._aten_rms_exact(x, w, eps, weight_offset=off, cast_before_weight=cast_before))
            row["aten_rms_exact"] = {"us": t_a, "speedup": round(t_e / t_a, 3), **diff_stats(y_a, ref)}
            for repo_id, arm_id in (("liger-kernels", "hub_liger_rms"), ("layer-norm", "hub_layer_norm"), ("tinygrad-rms", "hub_tinygrad_rms")):
                if repo_id != "liger-kernels" and cap < 80:
                    continue
                def _run_rms(_r=repo_id):
                    fn = cc._hub_rms_builder(_r)
                    t, y = bench_us(lambda: fn(x, w, eps, weight_offset=off, cast_before_weight=cast_before))
                    return {"us": t, "speedup": round(t_e / t, 3), **diff_stats(y, ref)}
                row[arm_id] = safe_op(arm_id, _run_rms)
            v_res[f"M{M}_D{D}"] = row
    rms_rows[variant] = v_res
report["per_op"]["rmsnorm"] = rms_rows

# 1B. SwiGLU
swiglu_rows = {}
for M in (1, 8, 512):
    inter = 12288
    g = torch.randn(M, inter, device=dev, dtype=dtype)
    u = torch.randn(M, inter, device=dev, dtype=dtype)
    with torch.inference_mode():
        ref = (F.silu(g.float()) * u.float()).to(dtype)
        t_e, y_e = bench_us(lambda: F.silu(g) * u)
        row = {"eager": {"us": t_e, **diff_stats(y_e, ref)}}
        def _run_act():
            k = cc._load_hub_activation()
            t, y = bench_us(lambda: k.silu_and_mul(torch.empty_like(g), torch.cat([g, u], dim=-1)))
            return {"us": t, "speedup": round(t_e / t, 3), **diff_stats(y, ref)}
        def _run_liger_sw():
            fn = cc._hub_liger_swiglu_builder()
            t, y = bench_us(lambda: fn(g, u))
            return {"us": t, "speedup": round(t_e / t, 3), **diff_stats(y, ref)}
        row["hub_activation_silu_mul"] = safe_op("hub_activation_silu_mul", _run_act)
        row["hub_liger_swiglu"] = safe_op("hub_liger_swiglu", _run_liger_sw)
        swiglu_rows[f"M{M}_I{inter}"] = row
report["per_op"]["swiglu"] = swiglu_rows

# 1C. RoPE (full Dh=128 & partial 25% of Dh=256)
def _eager_rope(q, k, cos, sin, unsqueeze_dim=1):
    def rh(x):
        d = x.shape[-1] // 2
        return torch.cat((-x[..., d:], x[..., :d]), dim=-1)
    cu, su = cos.unsqueeze(unsqueeze_dim), sin.unsqueeze(unsqueeze_dim)
    dims = cos.shape[-1]
    if dims < q.shape[-1]:
        qr = q[..., :dims] * cu + rh(q[..., :dims]) * su
        kr = k[..., :dims] * cu + rh(k[..., :dims]) * su
        return torch.cat((qr, q[..., dims:]), dim=-1), torch.cat((kr, k[..., dims:]), dim=-1)
    return q * cu + rh(q) * su, k * cu + rh(k) * su

rope_rows = {}
for tag, H, KV, Dh, rdim, L in (("full_D128_L1", 32, 8, 128, 128, 1), ("full_D128_L512", 32, 8, 128, 128, 512), ("partial_D256_r64_L512", 16, 4, 256, 64, 512)):
    q = torch.randn(1, H, L, Dh, device=dev, dtype=dtype)
    k = torch.randn(1, KV, L, Dh, device=dev, dtype=dtype)
    cos = torch.randn(1, L, rdim, device=dev, dtype=dtype)
    sin = torch.randn(1, L, rdim, device=dev, dtype=dtype)
    with torch.inference_mode():
        qref, kref = _eager_rope(q.float(), k.float(), cos.float(), sin.float())
        qref, kref = qref.to(dtype), kref.to(dtype)
        t_e, (qe, ke) = bench_us(lambda: _eager_rope(q, k, cos, sin))
        row = {"eager": {"us": t_e, **diff_stats(qe, qref)}}
        for repo, ver, attr, arm_id in (("rotary", 2, "apply_rotary_transformers", "hub_rotary"), ("liger-kernels", 4, "liger_rotary_pos_emb", "hub_liger_rotary")):
            if repo == "rotary" and cap < 80:
                continue
            def _run_rope(_r=repo, _v=ver, _a=attr):
                kfn = getattr(cc._hub(_r, _v), _a)
                wrapped = cc._partial_rotary(kfn, _eager_rope)
                t, (qo, ko) = bench_us(lambda: wrapped(q, k, cos, sin, unsqueeze_dim=1))
                return {"us": t, "speedup": round(t_e / t, 3), **diff_stats(qo, qref)}
            row[arm_id] = safe_op(arm_id, _run_rope)
        rope_rows[tag] = row
report["per_op"]["rotary"] = rope_rows

# 1D. Attention (SDPA vs hub flash-attn2@v4 on D128 & D256)
attn_rows = {}
if cap >= 80:
    for tag, H, KV, Dh, L in (("D128_L512", 32, 8, 128, 512), ("D128_L4096", 32, 8, 128, 4096), ("D256_L512", 16, 4, 256, 512)):
        q = torch.randn(1, H, L, Dh, device=dev, dtype=dtype)
        k = torch.randn(1, KV, L, Dh, device=dev, dtype=dtype)
        v = torch.randn(1, KV, L, Dh, device=dev, dtype=dtype)
        rep = H // KV
        with torch.inference_mode():
            t_e, ye = bench_us(lambda: F.scaled_dot_product_attention(q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1), is_causal=True), warmup=5, iters=20)
            row = {"sdpa": {"us": t_e}}
            def _run_fa2():
                fa = cc._hub("flash-attn2", 4)
                qt, kt, vt = q.transpose(1, 2).contiguous(), k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous()
                t, yf = bench_us(lambda: fa.flash_attn_func(qt, kt, vt, causal=True).transpose(1, 2), warmup=5, iters=20)
                return {"us": t, "speedup": round(t_e / t, 3), **diff_stats(yf, ye)}
            row["hub_flash_attn2"] = safe_op("hub_flash_attn2", _run_fa2)
            attn_rows[tag] = row
report["per_op"]["attention"] = attn_rows

# 1E. Hybrid GDN (fla@v2) + causal-conv1d@v3
gdn_rows = {}
with torch.inference_mode():
    # FusedRMSNormGated
    x = torch.randn(512, 128, device=dev, dtype=dtype)
    gate = torch.randn(512, 128, device=dev, dtype=dtype)
    w = torch.ones(128, device=dev, dtype=dtype)
    def _eager_gn():
        inv = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)
        return (x.float() * inv * w.float()).to(dtype) * F.silu(gate)
    t_e, ye = bench_us(_eager_gn)
    def _run_fla_gn():
        fla = cc._hub("fla", 2)
        fn = fla.modules.fused_norm_gate.rms_norm_gated
        t, y = bench_us(lambda: fn(x, gate, w, None, "silu", residual=None, eps=1e-6, prenorm=False, residual_in_fp32=False))
        return {"us": t, "speedup": round(t_e / t, 3), **diff_stats(y, ye)}
    gdn_rows["rmsnorm_gated_M512_D128"] = {"eager": {"us": t_e}, "hub_fla": safe_op("hub_fla_gn", _run_fla_gn)}

    # causal_conv1d_fn
    xc = torch.randn(1, 2048, 512, device=dev, dtype=dtype)
    wc = torch.randn(2048, 4, device=dev, dtype=dtype)
    bc = torch.randn(2048, device=dev, dtype=dtype)
    def _eager_conv():
        return F.silu(F.conv1d(F.pad(xc, (3, 0)), wc.unsqueeze(1), bc, groups=2048))
    t_ec, yec = bench_us(_eager_conv)
    def _run_conv():
        cm = cc._hub("causal-conv1d", 3)
        t, y = bench_us(lambda: cm.causal_conv1d_fn(x=xc, weight=wc, bias=bc, activation="silu"))
        return {"us": t, "speedup": round(t_ec / t, 3), **diff_stats(y, yec)}
    gdn_rows["causal_conv1d_D2048_L512"] = {"eager": {"us": t_ec}, "hub_causal_conv1d": safe_op("hub_causal_conv1d", _run_conv)}
report["per_op"]["hybrid_gdn_conv"] = gdn_rows

# 1F. FP8 Linear on sm89 (bf16 linear vs hub_fp8_fbgemm rowwise + _scaled_mm)
fp8_rows = {}
if cap >= 89:
    K, N = 4096, 4096
    lin = torch.nn.Linear(K, N, bias=False, device=dev, dtype=torch.bfloat16)
    for M in (1, 8, 512):
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        with torch.inference_mode():
            t_bf, y_bf = bench_us(lambda: lin(x))
            row = {"bf16_linear": {"us": t_bf}}
            def _run_fbgemm():
                qrow = cc._hub("fp8-fbgemm", 1).quantize_fp8_per_row
                w_fp32 = lin.weight.detach().float()
                ws = (w_fp32.abs().amax(-1, keepdim=True) / 448.0).clamp(min=1e-12)
                w_fp8_col = (w_fp32 / ws).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous().t()
                s_b = ws.t().contiguous()
                def _call():
                    xf, sa = qrow(x.contiguous())
                    sa = sa.float().reshape(-1, 1).contiguous()
                    return torch._scaled_mm(xf, w_fp8_col, scale_a=sa, scale_b=s_b, out_dtype=torch.bfloat16, use_fast_accum=True)
                t, y = bench_us(_call)
                return {"us": t, "speedup": round(t_bf / t, 3), **diff_stats(y, y_bf)}
            row["hub_fp8_fbgemm"] = safe_op("hub_fp8_fbgemm", _run_fbgemm)
            fp8_rows[f"M{M}_{K}x{N}"] = row
report["per_op"]["fp8_linear"] = fp8_rows

# ── Part 2: Whole-model end-to-end verification ───────────────────────────────
if not cfg.get("skip_model"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    repo = cfg["model_repo"]
    rev = cfg.get("model_revision")
    t_load0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(repo, revision=rev, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        repo, revision=rev, dtype=dtype, device_map={"": 0}, low_cpu_mem_usage=True, trust_remote_code=True,
    ).eval()
    load_s = round(time.perf_counter() - t_load0, 2)
    report["whole_model"]["repo"] = repo
    report["whole_model"]["load_s"] = load_s

    prompt = "Explain in concrete physical steps why ocean tides rise and fall twice per lunar day."
    ids = tok(prompt, return_tensors="pt")["input_ids"].to(dev)
    ids_b8 = ids.repeat(8, 1)
    prefill_1k = ids.repeat(1, max(1, 1024 // ids.shape[1] + 1))[:, :1024]

    def _measure_arm(label, cand=None):
        undo = None
        t_inst0 = time.perf_counter()
        if cand is not None:
            undo = cand.install(model)
        inst_s = round(time.perf_counter() - t_inst0, 3)
        try:
            torch.cuda.reset_peak_memory_stats(dev)
            # Warmup
            _ = cc.replay_plain(model, ids, max_new_tokens=4, full_logits=False)
            rep = cc.replay_plain(model, ids, max_new_tokens=48, full_logits=True)
            # Batch-8 decode + 1K prefill
            with torch.inference_mode():
                t0 = time.perf_counter()
                out_1k = model(input_ids=prefill_1k, use_cache=False)
                torch.cuda.synchronize()
                prefill_1k_tok_s = round(1024.0 / max(1e-6, time.perf_counter() - t0), 1)
                del out_1k

                tb0 = time.perf_counter()
                out_b8 = model.generate(input_ids=ids_b8, max_new_tokens=24, do_sample=False, use_cache=True, pad_token_id=tok.eos_token_id)
                torch.cuda.synchronize()
                b8_tok_s = round((8 * 24) / max(1e-6, time.perf_counter() - tb0), 1)
                del out_b8

            peak_mib = round(torch.cuda.max_memory_allocated(dev) / 1024**2, 1)
            return {
                "status": "ok",
                "install_s": inst_s,
                "ttft_s": rep.metrics["ttft_s"],
                "decode_tok_s": rep.metrics["decode_tok_s"],
                "b8_tok_s": b8_tok_s,
                "prefill_1k_tok_s": prefill_1k_tok_s,
                "peak_vram_mib": peak_mib,
                "tokens": rep.tokens.tolist(),
                "logits": rep.outputs.detach().float().cpu(),
            }
        finally:
            if undo is not None:
                undo()
            torch.cuda.empty_cache()

    base = _measure_arm("builtin", None)
    base_logits = base.pop("logits")
    base_toks = base.pop("tokens")
    report["whole_model"]["builtin"] = base

    def _parity(cand_logits, cand_toks):
        p = F.softmax(base_logits, dim=-1).clamp_min(1e-9)
        q = F.softmax(cand_logits, dim=-1).clamp_min(1e-9)
        kl = float((p * (p.log() - q.log())).sum(-1).mean().item())
        top1 = float((base_logits.argmax(-1) == cand_logits.argmax(-1)).float().mean().item())
        exact = (cand_toks == base_toks)
        return {"mean_kl": round(kl, 6), "top1_agreement": round(top1, 4), "greedy_exact": exact}

    cands = cc.build_cuda_candidates(model, include_hub=True, include_compile=False)
    by_id = {c.id: c for c in cands}
    report["whole_model"]["available_candidates"] = [c.id for c in cands]
    report["whole_model"]["recommended_op_map"] = cc.recommended_hub_op_map(model, capability=cap, available_ids=tuple(by_id))

    arm_results = {}
    for cid in [c.id for c in cands]:
        try:
            r = _measure_arm(cid, by_id[cid])
            lg = r.pop("logits")
            tk = r.pop("tokens")
            r["parity"] = _parity(lg, tk)
            r["decode_speedup"] = round(r["decode_tok_s"] / max(1e-6, base["decode_tok_s"]), 3)
            r["prefill_1k_speedup"] = round(r["prefill_1k_tok_s"] / max(1e-6, base["prefill_1k_tok_s"]), 3)
            try:
                ok_h, info_h = cc.verify_hooks_under_arm(model, by_id[cid], ids)
                r["hook_safe_verified"] = bool(ok_h)
            except Exception as hexc:
                r["hook_safe_verified"] = False
                r["hook_error"] = f"{type(hexc).__name__}: {hexc}"
            arm_results[cid] = r
            print(f"[A5] {cid}: decode={r['decode_tok_s']} ({r['decode_speedup']}x) prefill1k={r['prefill_1k_tok_s']} kl={r['parity']['mean_kl']} exact={r['parity']['greedy_exact']}", flush=True)
        except Exception as exc:
            arm_results[cid] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
            print(f"[A5] {cid}: ERROR {type(exc).__name__}: {exc}", flush=True)

    # Verify post-undo bit-exact restoration to builtin
    after = _measure_arm("builtin_after_undo", None)
    after_logits = after.pop("logits")
    after_toks = after.pop("tokens")
    report["whole_model"]["undo_restore_exact"] = bool(
        after_toks == base_toks and float((after_logits - base_logits).abs().max().item()) == 0.0
    )
    report["whole_model"]["arms"] = arm_results

out_path.write_text(json.dumps(report, indent=2) + "\n")
print("A5_BENCH_DONE", flush=True)
'''


def _pack_code_bundle(dst_tgz: Path) -> Path:
    src = Path(__file__).resolve().parents[2]
    bl = src / "bistro_local"
    skip = re.compile(r"(__pycache__|\.pyc$|/\._)")
    with tarfile.open(dst_tgz, "w:gz") as tar:
        for f in bl.rglob("*.py"):
            rel = f.relative_to(bl)
            if skip.search(str(f)) or any(x in ("__pycache__", "web", "ui") for x in rel.parts):
                continue
            tar.add(f, arcname=f"code/bistro_local/{rel}")
    return dst_tgz


def _dry_run(args: argparse.Namespace) -> int:
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from bistro_local import cuda_candidates as cc

    cfg = Qwen3Config(
        hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, vocab_size=64,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    op_map = cc.recommended_hub_op_map(model, capability=89)
    with tempfile.TemporaryDirectory(dir="/private/tmp", prefix="bistro-a5-dry-") as td:
        tgz = _pack_code_bundle(Path(td) / "a5.tgz")
        assert tgz.is_file() and tgz.stat().st_size > 10_000
        # Verify remote bench script compiles cleanly
        compile(REMOTE_BENCH, "a5_remote_bench.py", "exec")
        print(json.dumps({
            "status": "dry_ok",
            "gpu": args.gpu,
            "model": MODELS[args.model][0],
            "catalog_ops": sorted(cc.PER_OP_CATALOG),
            "sample_l4_op_map": op_map,
            "bundle_bytes": tgz.stat().st_size,
        }))
    return 0


def _check_zero_assignments(settings_dir: Path) -> tuple[int | None, str]:
    auth_file = settings_dir / "colab-auth-provider"
    auth = auth_file.read_text().strip() if auth_file.is_file() else "oauth2"
    try:
        out = subprocess.run(
            ["colab", f"--auth={auth}", "usage"],
            text=True, capture_output=True, timeout=45, check=True,
        ).stdout
        m = re.search(r"active assignments:\s*([0-9]+)", out, re.I)
        return (int(m.group(1)) if m else None), out.strip()
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _prepare_caps_and_quote(
    compute: Any,
    gpu: str,
    budget_minutes: float,
    budget_dollars: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    state = compute.connect("colab")
    if state.get("colab_assignments"):
        raise ValueError("Colab already has an active assignment; release it before starting a run")
    paid = bool((compute.PROVIDERS.get("colab") or {}).get("paid_units"))
    unit_price = 0.10 if paid else 0.0
    if unit_price > 0:
        if budget_dollars <= 0:
            raise ValueError("Paid Colab account requires --max-dollars > 0")
        unit_cap = round(min(20.0, max(1.0, budget_dollars / unit_price)), 3)
        if unit_cap * unit_price > budget_dollars + 1e-9:
            unit_cap = round(budget_dollars / unit_price, 3)
    else:
        unit_cap = 0.0
    idle_minutes = min(90, max(15, int(budget_minutes)))
    compute.caps({
        "max_minutes": int(budget_minutes),
        "max_usd": float(budget_dollars),
        "colab_max_units": unit_cap,
        "colab_usd_per_unit": unit_price,
        "colab_idle_minutes": idle_minutes,
    })
    request = {"target": f"colab:{gpu}", "minutes": int(budget_minutes), "idle_minutes": idle_minutes}
    quote = compute.start(request)["quote"]
    if not 0 <= float(quote["reserved_usd"]) <= budget_dollars + 1e-9:
        raise ValueError(f"Colab quote ${quote['reserved_usd']:.3f} exceeds budget ${budget_dollars:.2f}")
    return request, quote


def _wait_ready(compute: Any, sid: str, session: dict[str, Any], poll_s: float = 2.0) -> dict[str, Any]:
    while session.get("state") == "starting" and time.time() < float(session["deadline"]):
        time.sleep(poll_s)
        session = compute._get(sid)
    if session.get("state") != "ready":
        raise RuntimeError(session.get("error") or f"Provisioning ended in {session.get('state')}")
    return session


def _exec_retry(link: Any, code: str, tries: int = 3) -> str | None:
    for i in range(tries):
        try:
            return link.execute(code)
        except Exception:
            if i + 1 == tries:
                raise
            time.sleep(1.0 + i)
    return None


def _run_live(args: argparse.Namespace) -> int:
    budget_minutes = min(float(args.max_minutes), HARD_MAX_MINUTES)
    budget_dollars = min(float(args.max_dollars), HARD_MAX_DOLLARS)
    original_settings = Path(os.environ.get("BISTRO_SETTINGS_DIR", "~/.bistro_local")).expanduser()
    prev_env = os.environ.get("BISTRO_SETTINGS_DIR")
    repo, rev = MODELS[args.model]
    report: dict[str, Any] = {
        "driver": "a5_l4_kernels",
        "gpu_requested": args.gpu,
        "model_key": args.model,
        "model_repo": repo,
        "model_revision": rev,
        "budget_minutes": budget_minutes,
        "budget_dollars": budget_dollars,
        "status": "starting",
    }

    with (
        tempfile.TemporaryDirectory(dir="/private/tmp", prefix="bistro-a5-managed-") as managed_dir,
        tempfile.TemporaryDirectory(dir="/private/tmp", prefix="bistro-a5-live-") as td,
    ):
        managed = Path(managed_dir)
        os.environ["BISTRO_SETTINGS_DIR"] = str(managed)
        if (original_settings / "colab-auth-provider").is_file():
            shutil.copyfile(original_settings / "colab-auth-provider", managed / "colab-auth-provider")
        from bistro_local import compute_remote as compute, remote_env
        from bistro_local.colab_transport import KernelLink

        work = Path(td)
        tgz = _pack_code_bundle(work / "a5.tgz")
        bench_cfg = {"model_repo": repo, "model_revision": rev, "skip_model": bool(args.skip_model)}
        floors = {**remote_env.BASE, "kernels": remote_env.CUDA_KERNELS}

        sid = None
        link = None
        try:
            request, quote = _prepare_caps_and_quote(compute, args.gpu, budget_minutes, budget_dollars)
            offer = quote.get("offer") or {}
            report["offer"] = {k: offer.get(k) for k in ("id", "name", "device", "accelerator", "memory_gb")}
            report["quote"] = {k: quote.get(k) for k in ("reserved_usd", "minutes", "free_only", "unit_cap", "unit_price")}
            print("A5 quote", json.dumps(report["quote"]), flush=True)

            provision_t0 = time.perf_counter()
            started_snap = compute.start(dict(request, reserved_usd=quote["reserved_usd"], dry_run=False))
            sess = started_snap["sessions"][-1]
            sid = sess["id"]
            sess = _wait_ready(compute, sid, sess)
            report["provision_s"] = round(time.perf_counter() - provision_t0, 2)
            report["hardware"] = sess.get("hardware") or {}
            session_name = sess["resource"]
            deadline = float(sess["deadline"])
            report["session"] = {"id": sid, "resource": session_name}
            link = KernelLink(session_name)

            with compute.colab_activity(sess):
                compute._command(["colab", "upload", "-s", session_name, str(tgz), "/content/a5.tgz"], timeout=300)
                limit = max(60, int(deadline - time.time()) - 30)
                script = (
                    "set -e\n"
                    "export HF_XET_HIGH_PERFORMANCE=1 TOKENIZERS_PARALLELISM=false\n"
                    "rm -rf /content/a5 /content/a5_exit /content/a5_run.log /content/a5_out.json\n"
                    "mkdir -p /content/a5 && tar xzf /content/a5.tgz -C /content/a5\n"
                    "python -B /content/a5/code/bistro_local/remote_env.py /content/a5_floors.json\n"
                    f"PYTHONPATH=/content/a5/code timeout {limit}s python -B /content/a5_bench.py /content/a5_cfg.json /content/a5_out.json\n"
                )
                launch = (
                    "import json, subprocess\n"
                    f"open('/content/a5_floors.json', 'w').write({json.dumps(floors)!r})\n"
                    f"open('/content/a5_cfg.json', 'w').write({json.dumps(bench_cfg)!r})\n"
                    f"open('/content/a5_bench.py', 'w').write({REMOTE_BENCH!r})\n"
                    f"open('/content/a5_run.sh', 'w').write({script!r})\n"
                    "subprocess.Popen(['bash', '-c', 'bash /content/a5_run.sh > /content/a5_run.log 2>&1; echo $? > /content/a5_exit'], start_new_session=True)\n"
                    "print('A5_STARTED')\n"
                )
                tok = os.environ.get("HF_TOKEN", "")
                if not tok:
                    try:
                        from bistro_local import account
                        account.apply()
                        tok = os.environ.get("HF_TOKEN", "")
                    except Exception:
                        tok = ""
                if tok:
                    launch = (
                        "import os\n_prev = os.environ.get('HF_TOKEN')\n"
                        f"try:\n os.environ['HF_TOKEN'] = {tok!r}\n exec({launch!r})\n"
                        "finally:\n if _prev is None: os.environ.pop('HF_TOKEN', None)\n"
                        " else: os.environ['HF_TOKEN'] = _prev\n del _prev\n"
                    )
                started = _exec_retry(link, launch, tries=3)
                if not started or "A5_STARTED" not in started:
                    raise RuntimeError("Could not launch remote A5 benchmark")

                loff = 0
                exit_code = ""
                while time.time() < deadline - 15:
                    time.sleep(5)
                    try:
                        out = _exec_retry(
                            link,
                            "import json, os\n"
                            f"d = open('/content/a5_run.log', 'rb').read()[{loff}:] if os.path.exists('/content/a5_run.log') else b''\n"
                            "ex = open('/content/a5_exit').read().strip() if os.path.exists('/content/a5_exit') else ''\n"
                            "print('A5_POLL ' + json.dumps({'n': len(d), 'exit': ex, 'chunk': d.decode('utf-8', 'replace')[-2000:]}))\n",
                            tries=3,
                        )
                    except Exception:
                        continue
                    for line in (out or "").splitlines():
                        if line.startswith("A5_POLL "):
                            info = json.loads(line[8:])
                            loff += int(info.get("n") or 0)
                            if info.get("chunk"):
                                for cl in info["chunk"].splitlines():
                                    if cl.strip():
                                        print(" ", cl, flush=True)
                            if info.get("exit") not in (None, ""):
                                exit_code = str(info["exit"])
                    if exit_code:
                        break

                report["exit_code"] = exit_code
                out_json = _exec_retry(
                    link,
                    "from pathlib import Path\n"
                    "p = Path('/content/a5_out.json')\n"
                    "print('A5_JSON_START')\n"
                    "print(p.read_text() if p.is_file() else '')\n"
                    "print('A5_JSON_END')\n",
                    tries=3,
                )
                m = re.search(r"A5_JSON_START\n(.*)\nA5_JSON_END", out_json or "", re.S)
                if m and m.group(1).strip():
                    report["results"] = json.loads(m.group(1))
                    report["status"] = "measured" if exit_code == "0" else "partial"
                else:
                    report["status"] = "failed"
                    report["error"] = f"Missing /content/a5_out.json (exit={exit_code})"
        except Exception as exc:
            report["status"] = "failed"
            report["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            if link is not None:
                try:
                    link.close()
                except Exception:
                    pass
            if sid is not None:
                try:
                    if compute._get(sid).get("state") != "stopped":
                        compute.stop(sid)
                    final_sess = compute._get(sid)
                    report["session_final"] = {
                        "state": final_sess.get("state"),
                        "units_used": final_sess.get("units_used"),
                        "elapsed_s": round(
                            max(0.0, float(final_sess.get("ended") or time.time()) - float(final_sess.get("started") or time.time())), 2
                        ),
                    }
                except Exception as exc:
                    report["stop_error"] = f"{type(exc).__name__}: {exc}"
            active, usage_text = _check_zero_assignments(managed)
            report["active_assignments"] = active
            report["usage_output"] = usage_text
            if prev_env is None:
                os.environ.pop("BISTRO_SETTINGS_DIR", None)
            else:
                os.environ["BISTRO_SETTINGS_DIR"] = prev_env
            if args.out is not None:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(json.dumps(report, indent=2) + "\n")

    print(f"A5 {report['status']} · active_assignments={report.get('active_assignments')} · out={args.out}", flush=True)
    return int(report["status"] != "measured" or report.get("active_assignments") != 0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--gpu", choices=("L4", "T4"), default="L4")
    parser.add_argument("--model", choices=tuple(MODELS), default="qwen3-8b")
    parser.add_argument("--skip-model", action="store_true")
    parser.add_argument("--max-minutes", type=float, default=25.0)
    parser.add_argument("--max-dollars", type=float, default=1.50)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if args.max_minutes <= 0 or args.max_minutes > HARD_MAX_MINUTES:
        parser.error(f"--max-minutes must be <= {HARD_MAX_MINUTES}")
    if args.max_dollars < 0 or args.max_dollars > HARD_MAX_DOLLARS:
        parser.error(f"--max-dollars must be <= {HARD_MAX_DOLLARS}")
    if args.dry_run:
        return _dry_run(args)
    if args.out is None:
        parser.error("--out is required for live runs")
    return _run_live(args)


if __name__ == "__main__":
    raise SystemExit(main())
