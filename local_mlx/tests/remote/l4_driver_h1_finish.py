"""Targeted Colab L4 finish driver:
1. Verifies fixed non-contiguous `triton_rms_norm` on Qwen3.5-0.8B (`GatedDeltaNet` sliced `q_norm`).
2. Tests ATen cast-before-weight RMSNorm (`F.rms_norm(..., None, eps) * w`) vs `F.rms_norm(..., w, eps)`
   vs `triton_cuda` vs `hub_activation_silu_mul` in `kernel_chooser` on Qwen3-1.7B.
3. Measures Qwen3-8B `fp8_weight_only` (`verify_hooks=False`) VRAM reduction + `Qwen3-0.6B` draft with `[MEM]` traces.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import tarfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path("/content/bistro-h1-bench")
_resolved_file = Path(__file__).resolve() if "__file__" in globals() else None
LOCAL_ROOT = _resolved_file.parents[2] if (_resolved_file is not None and len(_resolved_file.parents) > 2) else Path("/content")


def _bootstrap_paths(dry_run: bool) -> None:
    if dry_run:
        repo_root = LOCAL_ROOT.parent
        for p in (str(LOCAL_ROOT), str(repo_root)):
            if p not in sys.path:
                sys.path.insert(0, p)
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    if not (ROOT / "bistro").exists():
        with tarfile.open("/content/bistro-h1-bundle.tar.gz", "r:gz") as tf:
            tf.extractall(ROOT, filter="data")
    for p in (str(ROOT / "local_mlx"), str(ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import os
    os.environ["BISTRO_SETTINGS_DIR"] = str(ROOT / "settings")
    Path(os.environ["BISTRO_SETTINGS_DIR"]).mkdir(parents=True, exist_ok=True)


def _mem_gb() -> tuple[float, float]:
    if not torch.cuda.is_available():
        return 0.0, 0.0
    return round(torch.cuda.memory_allocated() / (1 << 30), 3), round(torch.cuda.memory_reserved() / (1 << 30), 3)


def _aten_rms_exact(h: torch.Tensor, w: torch.Tensor, eps: float, weight_offset: float = 0.0, cast_before_weight: bool = True) -> torch.Tensor:
    if weight_offset:
        return F.rms_norm(h, (w.shape[0],), (w.float() + weight_offset).to(h.dtype), eps)
    return F.rms_norm(h, (w.shape[0],), None, eps) * w


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args, _unknown = parser.parse_known_args()
    _bootstrap_paths(args.dry_run)

    from bistro_local import cuda_candidates, paths, remote_env
    from bistro_local.perf import machine as perf_machine
    from bistro_local.perf.measurement import Measurement

    out = args.out or (Path("/tmp/bistro-h1-finish-dry.json") if args.dry_run else Path("/content/h1_finish_l4_report.json"))
    t0 = time.perf_counter()
    report: dict = {"mode": "cpu-dry-run" if args.dry_run else "cuda-l4"}

    if args.dry_run:
        from transformers import Qwen3Config, Qwen3ForCausalLM
        torch.manual_seed(7)
        m = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=256, hidden_size=64, intermediate_size=128,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        )).eval()
        ids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
        arm = cuda_candidates.Candidate(
            "aten_rms_exact", "ATen exact RMSNorm", f"torch:{torch.__version__}",
            cuda_candidates._make_leaf_patcher(lambda: _aten_rms_exact, lambda: (lambda g, u: F.silu(g) * u)),
        )
        rep = cuda_candidates.replay_plain(m, ids, max_new_tokens=8)
        undo = arm.install(m)
        rep2 = cuda_candidates.replay_plain(m, ids, max_new_tokens=8)
        undo()
        report["dry_ok"] = bool(torch.equal(rep.tokens, rep2.tokens))
        out.write_text(json.dumps(report, indent=2))
        print("[H1-FIN] DRY OK", report["dry_ok"], flush=True)
        return report

    reqs = remote_env.inference_requirements({"backend": "torch-cuda", "kernel_policy": "auto", "kv": {"format": "full"}})
    remote_env.install(reqs, report=lambda m: print(f"[H1-FIN install] {m}", flush=True))

    if "/content" not in sys.path:
        sys.path.insert(0, "/content")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from kernels import get_kernel
    from bistro.speculative import _load_draft
    from l4_driver_qwen import SHORT_PROMPT, format_prompt, run_plain_arm

    act_k = get_kernel("kernels-community/activation", version=1)

    # 1. Qwen3-1.7B: ATen exact vs ATen fused vs Triton CUDA vs Activation + K2 kernel_chooser
    print("[H1-FIN] 1/3 Qwen3-1.7B ATen-exact & K2 chooser...", flush=True)
    m17 = b17 = b17_64 = ora17 = ora17_64 = None
    try:
        tok17 = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
        m17 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B", dtype=torch.bfloat16, device_map="cuda").eval()
        m17.requires_grad_(False)
        p17 = format_prompt(tok17, SHORT_PROMPT)
        b17 = run_plain_arm(m17, None, p17, None, 256, warm_repeats=1, verify_hooks=False)
        ora17 = b17.pop("_oracle", None)
        b17_64 = run_plain_arm(m17, None, p17, None, 64, warm_repeats=1, verify_hooks=False)
        ora17_64 = b17_64.pop("_oracle", None)

        aten_exact = cuda_candidates.Candidate(
            "aten_rms_exact", "PyTorch F.rms_norm(w=None)*w + built-in SwiGLU", f"torch:{torch.__version__}",
            cuda_candidates._make_leaf_patcher(lambda: _aten_rms_exact, lambda: (lambda g, u: F.silu(g) * u)),
        )
        aten_fused = cuda_candidates.Candidate(
            "aten_rms_norm", "PyTorch F.rms_norm(w) + built-in SwiGLU", f"torch:{torch.__version__}",
            cuda_candidates._make_leaf_patcher(
                lambda: (lambda h, w, eps, weight_offset=0.0, **_k: F.rms_norm(h, (w.shape[0],), (w.float() + weight_offset).to(h.dtype) if weight_offset else w, eps)),
                lambda: (lambda g, u: F.silu(g) * u),
            ),
        )
        tri17 = [a for a in cuda_candidates.build_cuda_candidates(m17, include_hub=False, include_compile=False, include_triton=True, include_helion=False)][0]
        silu17 = cuda_candidates.Candidate(
            "hub_activation_silu_mul", "F.rms_norm(w=None)*w + activation::silu_and_mul", "kernels-community/activation",
            cuda_candidates._make_leaf_patcher(
                lambda: _aten_rms_exact,
                lambda: (lambda g, u: act_k.silu_and_mul(torch.empty_like(g), torch.cat([g, u], dim=-1))),
            ),
        )
        # Re-enable grad momentarily on one param just for verify_hooks check on aten_exact
        m17.model.embed_tokens.weight.requires_grad_(True)
        r17_rows = {
            "builtin_256": b17,
            "builtin_64": b17_64,
            "aten_rms_exact_64": run_plain_arm(m17, aten_exact, p17, ora17_64, 64, warm_repeats=2, verify_hooks=True),
            "aten_rms_exact_256": run_plain_arm(m17, aten_exact, p17, ora17, 256, warm_repeats=2, verify_hooks=False),
            "aten_rms_fused_64": run_plain_arm(m17, aten_fused, p17, ora17_64, 64, warm_repeats=2, verify_hooks=False),
            "triton_cuda_64": run_plain_arm(m17, tri17, p17, ora17_64, 64, warm_repeats=2, verify_hooks=False),
            "hub_activation_exact_64": run_plain_arm(m17, silu17, p17, ora17_64, 64, warm_repeats=2, verify_hooks=False),
        }
        m17.requires_grad_(False)
        mach = perf_machine.probe("cuda", paths.SETTINGS_DIR / "machine-h1-fin.json")
        key = cuda_candidates.build_cuda_model_key(m17, repo="Qwen/Qwen3-1.7B", dtype="bfloat16", extra_workload=("fin",))
        case64 = cuda_candidates.build_plain_case(p17, max_new_tokens=64)
        ch = cuda_candidates.choose(
            m17, key, [aten_exact, aten_fused, tri17, silu17], [case64],
            cache_dir=paths.SETTINGS_DIR / "kc-h1-fin", repeats=5,
            machine=mach, measurement=Measurement(looks=(5, 7, 9), relative_width=0.15, error=0.05, budget_s=45.0),
        )
        report["qwen3_1_7b"] = {"arms": r17_rows, "chooser": ch}
    finally:
        del m17, b17, b17_64, ora17, ora17_64
        gc.collect()
        torch.cuda.empty_cache()
    out.write_text(json.dumps(report, indent=2))

    # 2. Qwen3.5-0.8B fixed Triton RMSNorm + aten_rms_norm + DSpark check
    print("[H1-FIN] 2/3 Qwen3.5-0.8B fixed triton_cuda...", flush=True)
    m35 = b35 = ora35 = None
    try:
        tok35 = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
        m35 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-0.8B", dtype=torch.bfloat16, device_map="cuda").eval()
        p35 = format_prompt(tok35, SHORT_PROMPT)
        b35 = run_plain_arm(m35, None, p35, None, 64, warm_repeats=1, verify_hooks=False)
        ora35 = b35.pop("_oracle", None)
        tri35 = [a for a in cuda_candidates.build_cuda_candidates(m35, include_hub=False, include_compile=False, include_triton=True, include_helion=False)][0]
        aten35 = cuda_candidates.Candidate(
            "aten_rms_norm", "PyTorch F.rms_norm(1+w) + built-in SwiGLU", f"torch:{torch.__version__}",
            cuda_candidates._make_leaf_patcher(lambda: _aten_rms_exact, lambda: (lambda g, u: F.silu(g) * u)),
        )
        r_tri35 = run_plain_arm(m35, tri35, p35, ora35, 64, warm_repeats=2, verify_hooks=True)
        r_aten35 = run_plain_arm(m35, aten35, p35, ora35, 64, warm_repeats=2, verify_hooks=True)
        report["qwen3_5_0_8b_fixed"] = {"builtin": b35, "triton_cuda": r_tri35, "aten_rms_norm": r_aten35}
        print(f"[H1-FIN]   Qwen3.5 triton_cuda: steady={r_tri35.get('steady_median', {}).get('decode_tok_s')} r={r_tri35.get('oracle_parity', {}).get('tuner_ratio')} hooks={r_tri35.get('hooks_verified', {}).get('ok')}", flush=True)
    finally:
        del m35, b35, ora35
        gc.collect()
        torch.cuda.empty_cache()
    out.write_text(json.dumps(report, indent=2))

    # 3. Qwen3-8B FP8 (verify_hooks=False!) + Qwen3-0.6B draft with exact [MEM] telemetry
    print("[H1-FIN] 3/3 Qwen3-8B FP8 + Qwen3-0.6B draft ([MEM] start=", _mem_gb(), ")...", flush=True)
    m8 = dm = b8 = ora8 = out_d8 = None
    try:
        tok8 = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
        m8 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16, device_map="cuda").eval()
        m8.requires_grad_(False)
        print("[H1-FIN]   [MEM] after Qwen3-8B load:", _mem_gb(), flush=True)
        p8 = format_prompt(tok8, SHORT_PROMPT)
        b8 = run_plain_arm(m8, None, p8, None, 128, warm_repeats=1, verify_hooks=False)
        ora8 = b8.pop("_oracle", None)
        print("[H1-FIN]   [MEM] after b8:", _mem_gb(), "| builtin:", b8.get("steady_median", {}).get("decode_tok_s"), flush=True)

        aten8 = cuda_candidates.Candidate(
            "aten_rms_exact", "PyTorch F.rms_norm(w=None)*w + built-in SwiGLU", f"torch:{torch.__version__}",
            cuda_candidates._make_leaf_patcher(lambda: _aten_rms_exact, lambda: (lambda g, u: F.silu(g) * u)),
        )
        r8_aten = run_plain_arm(m8, aten8, p8, ora8, 128, warm_repeats=1, verify_hooks=False)
        fp8_8 = cuda_candidates.make_fp8_candidate(m8, mode="weight_only")
        r8_fp8 = run_plain_arm(m8, fp8_8, p8, ora8, 128, warm_repeats=1, verify_hooks=False)
        print("[H1-FIN]   [MEM] after fp8_8 undo:", _mem_gb(), "| fp8:", r8_fp8.get("steady_median", {}).get("decode_tok_s"), "alloc:", r8_fp8.get("steady_median", {}).get("peak_alloc_bytes"), flush=True)

        dm, _ = _load_draft("Qwen/Qwen3-0.6B", None, torch.bfloat16, None, device="cuda:0")
        dm.requires_grad_(False)
        dm.generation_config.num_assistant_tokens = 5
        print("[H1-FIN]   [MEM] after Qwen3-0.6B load:", _mem_gb(), flush=True)
        torch.cuda.reset_peak_memory_stats()
        td8 = time.perf_counter()
        with torch.inference_mode():
            out_d8 = m8.generate(
                input_ids=p8.to("cuda:0"), attention_mask=torch.ones_like(p8, device="cuda:0"),
                assistant_model=dm, max_new_tokens=128, do_sample=False,
                eos_token_id=None, pad_token_id=tok8.eos_token_id,
            )
        torch.cuda.synchronize()
        dt8 = time.perf_counter() - td8
        d8_toks = out_d8[0, p8.shape[1]:].tolist()
        o8_toks = ora8.tokens.tolist()
        pref8 = 0
        for a, b in zip(d8_toks, o8_toks):
            if a != b: break
            pref8 += 1
        report["qwen3_8b"] = {
            "builtin": b8,
            "aten_rms_exact": r8_aten,
            "fp8_weight_only": r8_fp8,
            "draft_qwen3_0_6b": {
                "seconds": round(dt8, 3), "tokens": len(d8_toks),
                "tok_s": round(len(d8_toks) / max(1e-9, dt8), 2),
                "peak_alloc_bytes": int(torch.cuda.max_memory_allocated()),
                "exact_vs_plain": d8_toks == o8_toks,
                "exact_prefix_match": pref8,
            },
        }
    finally:
        del m8, dm, b8, ora8, out_d8
        gc.collect()
        torch.cuda.empty_cache()

    report["total_minutes"] = round((time.perf_counter() - t0) / 60.0, 2)
    out.write_text(json.dumps(report, indent=2))
    print("[H1-FIN] FINISHED in", report["total_minutes"], "min ->", out, flush=True)
    return report


if __name__ == "__main__":
    main()
