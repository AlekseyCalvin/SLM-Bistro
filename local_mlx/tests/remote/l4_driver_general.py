"""Colab L4 benchmark for the owner's multi-backend Hub kernels, Ada FP8 GEMM/GEMV sweep, and Qwen3.5/Qwen3-8B."""
from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import subprocess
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
    os.environ["BISTRO_SETTINGS_DIR"] = str(ROOT / "settings")
    Path(os.environ["BISTRO_SETTINGS_DIR"]).mkdir(parents=True, exist_ok=True)


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(dev)


def _bench_interleaved(
    builtin_fn,
    cand_fn,
    expected,
    *,
    dev: torch.device,
    batch: int,
    repeats: int = 9,
    exact: bool = False,
    record_unadmitted_speed: bool = False,
):
    from bistro_local.tuner import BIT_EXACT, STANDARD, admit, compare_outputs

    profile = BIT_EXACT if exact else STANDARD
    t0 = time.perf_counter()
    cand_first = cand_fn()
    _sync(dev)
    first_s = time.perf_counter() - t0
    obs = compare_outputs(expected, cand_first)
    ok, reason = admit(obs, profile)
    if obs.element_count == 0 or (not ok and not record_unadmitted_speed):
        return {"oracle": obs.to_dict(), "admitted": False, "reason": reason, "first_s": round(first_s, 6)}

    def _sample(fn):
        fn()
        _sync(dev)
        s0 = time.perf_counter()
        keep = [fn() for _ in range(batch)]
        _sync(dev)
        dt = time.perf_counter() - s0
        return dt / len(keep)

    b_times, c_times = [], []
    for r in range(repeats):
        if r % 2 == 0:
            b_times.append(_sample(builtin_fn))
            c_times.append(_sample(cand_fn))
        else:
            c_times.append(_sample(cand_fn))
            b_times.append(_sample(builtin_fn))
    gains = [b / c for b, c in zip(b_times, c_times)]
    return {
        "oracle": obs.to_dict(),
        "admitted": bool(ok),
        "reason": reason,
        "first_s": round(first_s, 6),
        "builtin_median_us": round(statistics.median(b_times) * 1e6, 3),
        "candidate_median_us": round(statistics.median(c_times) * 1e6, 3),
        "paired_gain_median": round(statistics.median(gains), 4),
        "paired_gain_min": round(min(gains), 4),
        "paired_gain_max": round(max(gains), 4),
    }


def _load_hub_kernel(repo: str):
    from kernels import get_kernel

    last_exc = None
    for kw in ({"version": 1}, {"revision": "main"}, {}):
        try:
            return get_kernel(repo, **kw)
        except Exception as exc:
            last_exc = exc
    raise last_exc


def bench_general_hub_kernels(dev: torch.device, dtype: torch.dtype, *, dry_run: bool) -> dict:
    repos = [
        "kernels-community/activation",
        "kernels-community/paged-attention",
        "kernels-community/relu",
        "kernels-community/einops",
    ]
    out: dict = {}
    if dry_run:
        for repo in repos:
            out[repo] = {"repo": repo, "status": "skipped_dry_run", "cases": {}}
        return out
    import inspect
    from huggingface_hub import HfApi

    api = HfApi()
    for repo in repos:
        entry: dict = {"repo": repo, "status": "pending", "cases": {}}
        out[repo] = entry
        for rtype in ("model", "kernel"):
            try:
                files = api.list_repo_files(repo, repo_type=rtype)
                entry["repo_type_found"] = rtype
                entry["files_sample"] = [f for f in files if "cuda" in f.lower() or f in ("README.md", "metadata.json")][:24]
                break
            except Exception as lex:
                entry.setdefault("list_errors", {})[rtype] = f"{type(lex).__name__}: {lex}"
        if repo.endswith("/einops"):
            try:
                entry["hub_search_einops"] = [m.id for m in api.list_models(search="einops", limit=10)]
            except Exception as sex:
                entry["hub_search_error"] = f"{type(sex).__name__}: {sex}"
        try:
            t0 = time.perf_counter()
            kern = _load_hub_kernel(repo)
            setup_s = round(time.perf_counter() - t0, 3)
            entry["setup_seconds"] = setup_s
            entry["kernel_origin"] = str(getattr(kern, "__file__", "") or "")
            entry["exports"] = sorted(n for n in dir(kern) if not n.startswith("_"))[:40]
            with torch.inference_mode():
                if repo.endswith("/activation"):
                    entry["sig_silu_and_mul"] = str(inspect.signature(kern.silu_and_mul)) if callable(getattr(kern, "silu_and_mul", None)) else "missing"
                    for rows, width in ((1, 2048), (1, 6144), (40, 6144)):
                        x = torch.randn(rows, width * 2, device=dev, dtype=dtype)
                        a, b = x.chunk(2, -1)
                        exp = (F.silu(a.float()) * b.float()).to(dtype)
                        entry["cases"][f"silu_and_mul_{rows}x{width}"] = _bench_interleaved(
                            lambda: F.silu(a) * b,
                            lambda: kern.silu_and_mul(torch.empty_like(a), x),
                            exp, dev=dev, batch=32 if rows == 1 else 8,
                        )
                elif repo.endswith("/relu"):
                    entry["sig_relu"] = str(inspect.signature(kern.relu)) if callable(getattr(kern, "relu", None)) else "missing"
                    x_bf16 = torch.randn(1, 2048, device=dev, dtype=dtype)
                    try:
                        _ = kern.relu(x_bf16)
                        entry["bf16_supported"] = True
                    except Exception as exc:
                        entry["bf16_supported"] = False
                        entry["bf16_error"] = f"{type(exc).__name__}: {exc}"
                    for rows, width in ((1, 2048), (128, 2048), (32, 6144)):
                        x = torch.randn(rows, width, device=dev, dtype=torch.float32)
                        exp = x.relu()
                        entry["cases"][f"relu_fp32_{rows}x{width}"] = _bench_interleaved(
                            lambda: x.relu(),
                            lambda: kern.relu(x),
                            exp, dev=dev, batch=32 if rows == 1 else 8, exact=True,
                        )
                elif repo.endswith("/paged-attention"):
                    entry["sig_paged_v1"] = str(inspect.signature(kern.paged_attention_v1)) if callable(getattr(kern, "paged_attention_v1", None)) else "missing"
                    page, heads = 16, 8
                    q_heads = 16
                    k_scale = torch.ones((1,), device=dev, dtype=torch.float32)
                    v_scale = torch.ones((1,), device=dev, dtype=torch.float32)
                    for length, width in ((512, 128), (2048, 128)):
                        blocks = length // page
                        q = torch.randn(1, q_heads, width, device=dev, dtype=dtype) / 4
                        keys = torch.randn(blocks, heads, page, width, device=dev, dtype=dtype) / 4
                        vals = torch.randn_like(keys) / 4
                        tables = torch.arange(blocks - 1, -1, -1, device=dev, dtype=torch.int32)[None]
                        lengths = torch.tensor([length], device=dev, dtype=torch.int32)
                        pack = 16 // q.element_size()
                        kc = keys.reshape(blocks, heads, page, width // pack, pack).permute(0, 1, 3, 2, 4).contiguous()
                        vc = vals.transpose(-1, -2).contiguous()

                        def _builtin_pa():
                            k_g = keys[tables[0].long()].transpose(0, 1).reshape(1, heads, length, width)
                            v_g = vals[tables[0].long()].transpose(0, 1).reshape(1, heads, length, width)
                            return F.scaled_dot_product_attention(
                                q[:, :, None],
                                k_g.repeat_interleave(q_heads // heads, dim=1),
                                v_g.repeat_interleave(q_heads // heads, dim=1),
                            ).squeeze(-2)

                        def _exp_pa():
                            k_g = keys[tables[0].long()].transpose(0, 1).reshape(1, heads, length, width).float()
                            v_g = vals[tables[0].long()].transpose(0, 1).reshape(1, heads, length, width).float()
                            k_g = k_g.repeat_interleave(q_heads // heads, dim=1)
                            v_g = v_g.repeat_interleave(q_heads // heads, dim=1)
                            s = (q[:, :, None].float() @ k_g.transpose(-1, -2)) * (width ** -0.5)
                            return (s.softmax(-1) @ v_g).squeeze(-2).to(dtype)

                        out_pa = torch.empty_like(q)
                        entry["cases"][f"paged_v1_{length}_d{width}"] = _bench_interleaved(
                            _builtin_pa,
                            lambda: (kern.paged_attention_v1(out_pa, q, kc, vc, heads, width ** -0.5, tables, lengths, page, length, None, "auto", k_scale, v_scale), out_pa)[-1],
                            _exp_pa(), dev=dev, batch=16,
                        )
                elif repo.endswith("/einops"):
                    fn = getattr(kern, "rearrange", None)
                    x = torch.randn(1, 32, 2048, device=dev, dtype=dtype)
                    if callable(fn):
                        exp = x.unflatten(-1, (16, -1)).transpose(1, 2)
                        entry["cases"]["rearrange_qkv"] = _bench_interleaved(
                            lambda: x.unflatten(-1, (16, -1)).transpose(1, 2),
                            lambda: fn(x, "b t (h d) -> b h t d", h=16),
                            exp, dev=dev, batch=32, exact=True,
                        )
                    else:
                        entry["note"] = "Hub einops loaded module has no `rearrange` callable on CUDA"
            entry["status"] = "measured"
        except Exception as exc:
            entry["status"] = "error"
            entry["error"] = f"{type(exc).__name__}: {exc}"
    return out


def bench_fp8_gemm_sweep(dev: torch.device, dtype: torch.dtype, *, dry_run: bool) -> dict:
    if dry_run or dev.type != "cuda":
        return {"status": "skipped_non_cuda"}
    rows = {}
    fp8_dtype = torch.float8_e4m3fn
    for m, k, n in ((1, 2048, 2048), (1, 2048, 6144), (128, 2048, 2048), (128, 2048, 6144)):
        x = torch.randn(m, k, device=dev, dtype=dtype)
        w = torch.randn(n, k, device=dev, dtype=dtype) * 0.02
        w_s = (w.float().abs().amax() / 448.0).clamp(min=1e-12).to(device=dev, dtype=torch.float32)
        w_fp8 = (w.float() / w_s).clamp(-448.0, 448.0).to(fp8_dtype)
        w_fp8_col = w_fp8.contiguous().t()

        def bf16_fn():
            return F.linear(x, w)

        def wo_fn():
            return F.linear(x, w_fp8.to(dtype) * w_s.to(dtype))

        wo_comp = torch.compile(wo_fn, mode="default", dynamic=False, fullgraph=False)
        try:
            wo_comp()
        except Exception:
            wo_comp = None

        def smm_fn():
            s_a = (x.float().abs().amax() / 448.0).clamp(min=1e-12).to(torch.float32)
            x8 = (x.float() / s_a).clamp(-448.0, 448.0).to(fp8_dtype)
            if m < 16:
                pad = torch.zeros((16, k), device=dev, dtype=fp8_dtype)
                pad[:m].copy_(x8)
                return torch._scaled_mm(pad, w_fp8_col, scale_a=s_a, scale_b=w_s, out_dtype=dtype)[:m]
            return torch._scaled_mm(x8, w_fp8_col, scale_a=s_a, scale_b=w_s, out_dtype=dtype)

        s_a_pre = (x.float().abs().amax() / 448.0).clamp(min=1e-12).to(device=dev, dtype=torch.float32)
        x8_pre = (x.float() / s_a_pre).clamp(-448.0, 448.0).to(fp8_dtype)
        x8_pre16 = x8_pre
        if m < 16:
            x8_pre16 = torch.zeros((16, k), device=dev, dtype=fp8_dtype)
            x8_pre16[:m].copy_(x8_pre)

        def smm_raw_fn():
            out_r = torch._scaled_mm(x8_pre16, w_fp8_col, scale_a=s_a_pre, scale_b=w_s, out_dtype=dtype)
            return out_r[:m] if m < 16 else out_r

        exp = F.linear(x.float(), w.float()).to(dtype)
        res = {
            "weight_only_fp8": _bench_interleaved(bf16_fn, wo_fn, exp, dev=dev, batch=16 if m == 1 else 4, record_unadmitted_speed=True),
            "scaled_mm_fp8": _bench_interleaved(bf16_fn, smm_fn, exp, dev=dev, batch=16 if m == 1 else 4, record_unadmitted_speed=True),
            "scaled_mm_raw": _bench_interleaved(bf16_fn, smm_raw_fn, exp, dev=dev, batch=16 if m == 1 else 4, record_unadmitted_speed=True),
        }
        if wo_comp is not None:
            res["weight_only_fp8_compile"] = _bench_interleaved(bf16_fn, wo_comp, exp, dev=dev, batch=16 if m == 1 else 4, record_unadmitted_speed=True)
        rows[f"{m}x{k}x{n}"] = res
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args, _unknown = parser.parse_known_args()
    _bootstrap_paths(args.dry_run)
    from bistro_local import cuda_candidates, paths, remote_env
    from bistro_local.tuner import STANDARD, admit, compare_outputs

    out = args.out or (Path("/tmp/bistro-h1-general-dry.json") if args.dry_run else Path("/content/h1_general_l4_report.json"))
    dev = torch.device("cpu" if args.dry_run else "cuda:0")
    dtype = torch.float32 if args.dry_run else torch.bfloat16
    t0 = time.perf_counter()

    if not args.dry_run:
        reqs = remote_env.inference_requirements({"backend": "torch-cuda", "kernel_policy": "auto", "kv": {"format": "full"}})
        remote_env.install(reqs, report=lambda m: print(f"[H1-G install] {m}", flush=True))

    print("[H1-G] Benchmarking general Hub kernels...", flush=True)
    general_res = bench_general_hub_kernels(dev, dtype, dry_run=args.dry_run)
    print("[H1-G] Benchmarking Ada FP8 GEMM/GEMV sweep...", flush=True)
    fp8_res = bench_fp8_gemm_sweep(dev, dtype, dry_run=args.dry_run)
    report: dict = {
        "mode": "cpu-dry-run" if args.dry_run else "cuda-l4",
        "general_hub_kernels": general_res,
        "fp8_gemm_sweep": fp8_res,
        "models": [],
    }
    out.write_text(json.dumps(report, indent=2))

    if not args.dry_run:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from bistro.speculative import BlockDrafter, _load_draft
        if "/content" not in sys.path:
            sys.path.insert(0, "/content")
        from l4_driver_qwen import SHORT_PROMPT, format_prompt, run_plain_arm, run_spec_block_arm

        # 1. End-to-end activation::silu_and_mul + F.rms_norm ablation on Qwen3-1.7B
        print("[H1-G] 1/3 Qwen3-1.7B activation::silu_and_mul + F.rms_norm...", flush=True)
        try:
            act_k = _load_hub_kernel("kernels-community/activation")
            _, tri_swiglu = cuda_candidates._lazy_triton_kernels()
            tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
            m = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B", dtype=torch.bfloat16, device_map="cuda").eval()
            p_short = format_prompt(tok, SHORT_PROMPT)
            b_row = run_plain_arm(m, None, p_short, None, 256, warm_repeats=1, verify_hooks=False)
            ora = b_row.pop("_oracle", None)
            b64 = run_plain_arm(m, None, p_short, None, 64, warm_repeats=1, verify_hooks=False)
            ora64 = b64.pop("_oracle", None)
            rms_only_arm = cuda_candidates.Candidate(
                "aten_rms_norm",
                "PyTorch F.rms_norm + built-in SwiGLU",
                f"torch:{torch.__version__}",
                cuda_candidates._make_leaf_patcher(
                    lambda: (lambda h, w, eps, weight_offset=0.0, **_k: F.rms_norm(h, (w.shape[0],), (w.float() + weight_offset).to(h.dtype) if weight_offset else w, eps)),
                    lambda: (lambda g, u: F.silu(g) * u),
                ),
            )
            rms_tri_arm = cuda_candidates.Candidate(
                "aten_rms_triton_swiglu",
                "PyTorch F.rms_norm + Triton SwiGLU",
                f"torch:{torch.__version__}",
                cuda_candidates._make_leaf_patcher(
                    lambda: (lambda h, w, eps, weight_offset=0.0, **_k: F.rms_norm(h, (w.shape[0],), (w.float() + weight_offset).to(h.dtype) if weight_offset else w, eps)),
                    lambda: tri_swiglu,
                ),
            )
            silu_arm = cuda_candidates.Candidate(
                "hub_activation_silu_mul",
                "PyTorch F.rms_norm + Hub kernels-community/activation silu_and_mul",
                "kernels-community/activation",
                cuda_candidates._make_leaf_patcher(
                    lambda: (lambda h, w, eps, weight_offset=0.0, **_k: F.rms_norm(h, (w.shape[0],), (w.float() + weight_offset).to(h.dtype) if weight_offset else w, eps)),
                    lambda: (lambda g, u: act_k.silu_and_mul(torch.empty_like(g), torch.cat([g, u], dim=-1))),
                ),
            )
            report["qwen3_1_7b_hub_activation"] = {
                "builtin": b_row,
                "aten_rms_norm": run_plain_arm(m, rms_only_arm, p_short, ora, 256, warm_repeats=1, verify_hooks=True),
                "aten_rms_norm_64": run_plain_arm(m, rms_only_arm, p_short, ora64, 64, warm_repeats=1, verify_hooks=False),
                "aten_rms_triton_swiglu": run_plain_arm(m, rms_tri_arm, p_short, ora, 256, warm_repeats=1, verify_hooks=True),
                "activation_silu_mul": run_plain_arm(m, silu_arm, p_short, ora, 256, warm_repeats=1, verify_hooks=True),
                "activation_silu_mul_64": run_plain_arm(m, silu_arm, p_short, ora64, 64, warm_repeats=1, verify_hooks=False),
            }
            del m, ora, ora64, b_row, b64
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as exc:
            report["qwen3_1_7b_hub_activation_error"] = f"{type(exc).__name__}: {exc}"
        out.write_text(json.dumps(report, indent=2))

        # 2. Qwen3-8B (15.25 GiB bf16 -> FP8 halves VRAM) + Qwen3-0.6B draft
        print("[H1-G] 2/4 Qwen3-8B + FP8 + Qwen3-0.6B draft...", flush=True)
        m8 = dm = ora8 = b8 = out_d8 = None
        try:
            tok8 = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
            m8 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16, device_map="cuda").eval()
            p8 = format_prompt(tok8, SHORT_PROMPT)
            b8 = run_plain_arm(m8, None, p8, None, 128, warm_repeats=1, verify_hooks=False)
            ora8 = b8.pop("_oracle", None)
            print(f"[H1-G]   Qwen3-8B builtin={b8.get('steady_median', {}).get('decode_tok_s')} tok/s", flush=True)
            arms8 = cuda_candidates.build_cuda_candidates(m8, include_hub=True, include_compile=False, include_triton=True, include_helion=False)
            rms8 = cuda_candidates.Candidate(
                "aten_rms_norm",
                "PyTorch F.rms_norm + built-in SwiGLU",
                f"torch:{torch.__version__}",
                cuda_candidates._make_leaf_patcher(
                    lambda: (lambda h, w, eps, weight_offset=0.0, **_k: F.rms_norm(h, (w.shape[0],), (w.float() + weight_offset).to(h.dtype) if weight_offset else w, eps)),
                    lambda: (lambda g, u: F.silu(g) * u),
                ),
            )
            silu_8 = cuda_candidates.Candidate(
                "hub_activation_silu_mul",
                "PyTorch F.rms_norm + Hub kernels-community/activation silu_and_mul",
                "kernels-community/activation",
                cuda_candidates._make_leaf_patcher(
                    lambda: (lambda h, w, eps, weight_offset=0.0, **_k: F.rms_norm(h, (w.shape[0],), (w.float() + weight_offset).to(h.dtype) if weight_offset else w, eps)),
                    lambda: (lambda g, u: act_k.silu_and_mul(torch.empty_like(g), torch.cat([g, u], dim=-1))),
                ),
            )
            fp8_8 = cuda_candidates.make_fp8_candidate(m8, mode="weight_only")
            rows8 = [b8]
            for a in [*arms8, rms8, silu_8, fp8_8]:
                print(f"[H1-G]   Qwen3-8B arm={a.id}", flush=True)
                row_a = run_plain_arm(m8, a, p8, ora8, 128, warm_repeats=1, verify_hooks=True)
                print(f"[H1-G]     -> status={row_a.get('status')} steady={row_a.get('steady_median', {}).get('decode_tok_s')} err={row_a.get('error')}", flush=True)
                rows8.append(row_a)
            dm, _ = _load_draft("Qwen/Qwen3-0.6B", None, torch.bfloat16, None, device="cuda:0")
            dm.generation_config.num_assistant_tokens = 5
            torch.cuda.reset_peak_memory_stats()
            td8 = time.perf_counter()
            out_d8 = m8.generate(input_ids=p8.to("cuda:0"), attention_mask=torch.ones_like(p8, device="cuda:0"),
                                 assistant_model=dm, max_new_tokens=128, do_sample=False,
                                 eos_token_id=None, pad_token_id=tok8.eos_token_id)
            torch.cuda.synchronize()
            dt8 = time.perf_counter() - td8
            report["models"].append({
                "repo": "Qwen/Qwen3-8B",
                "arms": rows8,
                "draft_model_qwen3_0_6b": {
                    "seconds": round(dt8, 3), "tokens": 128, "tok_s": round(128 / max(1e-9, dt8), 2),
                    "peak_alloc_bytes": int(torch.cuda.max_memory_allocated()),
                    "exact_vs_plain_prefix": out_d8[0, p8.shape[1]:p8.shape[1] + 20].tolist() == ora8.tokens.tolist()[:20],
                },
            })
        except Exception as exc:
            report["models"].append({"repo": "Qwen/Qwen3-8B", "error": f"{type(exc).__name__}: {exc}"})
        finally:
            del dm, m8, ora8, b8, out_d8
            gc.collect()
            torch.cuda.empty_cache()
        out.write_text(json.dumps(report, indent=2))

        # 3. Qwen3.5-0.8B (1+w RMSNorm + DSpark) clean in-process baseline + F.rms_norm
        print("[H1-G] 3/4 Qwen3.5-0.8B + F.rms_norm + DSpark...", flush=True)
        m35 = d35 = ora35 = b35 = None
        try:
            tok35 = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
            m35 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-0.8B", dtype=torch.bfloat16, device_map="cuda").eval()
            p35 = format_prompt(tok35, SHORT_PROMPT)
            b35 = run_plain_arm(m35, None, p35, None, 256, warm_repeats=1, verify_hooks=False)
            ora35 = b35.pop("_oracle", None)
            print(f"[H1-G]   Qwen3.5-0.8B builtin={b35.get('steady_median', {}).get('decode_tok_s')} tok/s", flush=True)
            rms35 = cuda_candidates.Candidate(
                "aten_rms_norm",
                "PyTorch F.rms_norm + built-in SwiGLU",
                f"torch:{torch.__version__}",
                cuda_candidates._make_leaf_patcher(
                    lambda: (lambda h, w, eps, weight_offset=0.0, **_k: F.rms_norm(h, (w.shape[0],), (w.float() + weight_offset).to(h.dtype) if weight_offset else w, eps)),
                    lambda: (lambda g, u: F.silu(g) * u),
                ),
            )
            r35_rms = run_plain_arm(m35, rms35, p35, ora35, 256, warm_repeats=1, verify_hooks=True)
            d35 = BlockDrafter("satgeze/Qwen3.5-0.8B-DSpark::v03", m35, None)
            plain_ms35 = 1000.0 / max(1e-6, b35["steady_median"].get("decode_tok_s") or 1.0)
            s35 = [
                run_spec_block_arm(m35, tok35, d35, None, p35, ora35.tokens, 256, 0.0, plain_ms35),
                run_spec_block_arm(m35, tok35, d35, rms35, p35, ora35.tokens, 256, 0.0, plain_ms35),
            ]
            report["models"].append({"repo": "Qwen/Qwen3.5-0.8B", "arms": [b35, r35_rms], "dspark": s35})
        except Exception as exc:
            report["models"].append({"repo": "Qwen/Qwen3.5-0.8B", "error": f"{type(exc).__name__}: {exc}"})
        finally:
            del d35, m35, ora35, b35
            gc.collect()
            torch.cuda.empty_cache()
        out.write_text(json.dumps(report, indent=2))

        # 4. Isolated subprocesses with CUDA_LAUNCH_BLOCKING=1 for Qwen3.5-0.8B hub_flash_attn2 / hub_kernels / triton_cuda
        print("[H1-G] 4/4 Isolated Qwen3.5-0.8B arm checks (CUDA_LAUNCH_BLOCKING=1)...", flush=True)
        iso_results = {}
        for arm_id in ("hub_flash_attn2", "hub_kernels", "triton_cuda"):
            repro_code = f"""
import os, sys, json, traceback, torch
sys.path.insert(0, '/content/bistro-h1-bench/local_mlx')
sys.path.insert(0, '/content/bistro-h1-bench')
sys.path.insert(0, '/content')
from transformers import AutoModelForCausalLM, AutoTokenizer
from bistro_local import cuda_candidates
from l4_driver_qwen import SHORT_PROMPT, format_prompt, run_plain_arm
try:
    tok = AutoTokenizer.from_pretrained('Qwen/Qwen3.5-0.8B')
    m = AutoModelForCausalLM.from_pretrained('Qwen/Qwen3.5-0.8B', dtype=torch.bfloat16, device_map='cuda').eval()
    p = format_prompt(tok, SHORT_PROMPT)
    b = run_plain_arm(m, None, p, None, 64, warm_repeats=1, verify_hooks=False)
    ora = b.pop('_oracle', None)
    arm = [a for a in cuda_candidates.build_cuda_candidates(m, include_hub=True, include_compile=False, include_triton=True, include_helion=False) if a.id == {arm_id!r}][0]
    res = run_plain_arm(m, arm, p, ora, 64, warm_repeats=1, verify_hooks=True)
    print('JSON_RESULT:' + json.dumps({{'builtin': b, 'arm': res}}))
except Exception:
    traceback.print_exc()
    sys.exit(2)
"""
            sub = subprocess.run(
                [sys.executable, "-c", repro_code],
                env={**os.environ, "CUDA_LAUNCH_BLOCKING": "1"},
                capture_output=True, text=True, timeout=300,
            )
            parsed = None
            for line in sub.stdout.splitlines():
                if line.startswith("JSON_RESULT:"):
                    parsed = json.loads(line[len("JSON_RESULT:"):])
            iso_results[arm_id] = {
                "returncode": sub.returncode,
                "parsed": parsed,
                "stdout_tail": sub.stdout[-1200:],
                "stderr_tail": sub.stderr[-2000:],
            }
            print(f"[H1-G]   isolated {arm_id}: rc={sub.returncode} ok={parsed is not None}", flush=True)
        report["qwen3_5_isolated"] = iso_results

    report["total_minutes"] = round((time.perf_counter() - t0) / 60.0, 2)
    out.write_text(json.dumps(report, indent=2))
    print("[H1-G] FINISHED in", report["total_minutes"], "min ->", out, flush=True)
    return report


if __name__ == "__main__":
    main()
