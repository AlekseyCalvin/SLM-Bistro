"""Focused Colab L4 H1 + K2 Qwen3-1.7B driver (with CPU --dry-run preflight).

Tests:
1. Built-in, eager, FlashAttention-2, Hub kernels, Triton, Helion, fixed CUDA Graph arms
   (`compile_reduce_overhead`, `compile_static`, `compile_static_cudagraph`), and Ada FP8
   (`weight_only`, `weight_only + compile`, `_scaled_mm`).
2. Speculative decoding on all arms: DFlash2 block drafter + Prompt Lookup (code & chat prompts),
   comparing exact greedy parity with plain decoding, acceptance rate, and per-round breakdown.
3. K2 machine probe, torch.profiler traces, and kernel_chooser cache check.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import torch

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


SHORT_PROMPT = "Explain why the sky is blue in three sentences."
CODE_PROMPT = (
    "Rename the variable `x` to `count` everywhere in this function and return the whole function, nothing else.\n\n"
    "```python\ndef tally(items):\n    x = 0\n    for item in items:\n        if item:\n            x += 1\n    return x\n```\n"
)


def nvidia_smi_stats() -> str:
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
    except Exception as exc:
        return f"err: {exc}"


def format_prompt(tok, text: str) -> torch.Tensor:
    if tok is None:
        base = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long)
        return base if text == SHORT_PROMPT else torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 2, 3, 4, 5]], dtype=torch.long)
    if getattr(tok, "chat_template", None):
        msgs = [{"role": "user", "content": text}]
        try:
            rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return tok(rendered, return_tensors="pt").input_ids
    return tok(text, return_tensors="pt").input_ids


def _oracle_dict(oracle_replay, med) -> dict:
    from bistro_local.tuner import STANDARD, admit, compare_outputs

    obs = compare_outputs(oracle_replay.outputs, med.outputs)
    ok, reason = admit(obs, STANDARD)
    o_list = oracle_replay.tokens.tolist()
    m_list = med.tokens.tolist()
    tok_ok = bool(o_list == m_list)
    exact_prefix = 0
    for a, b in zip(o_list, m_list):
        if a != b:
            break
        exact_prefix += 1
    obs_pre = compare_outputs(oracle_replay.outputs[:1], med.outputs[:1])
    ok_pre, _ = admit(obs_pre, STANDARD)
    return {
        "admitted": bool(ok and tok_ok),
        "tuner_alpha8_ok": ok,
        "tuner_reason": reason,
        "tuner_ratio": round(obs.ratio, 4) if obs.ratio is not None else None,
        "prefill_alpha8_ok": ok_pre,
        "prefill_tuner_ratio": round(obs_pre.ratio, 4) if obs_pre.ratio is not None else None,
        "greedy_tokens_equal": tok_ok,
        "exact_prefix_match": exact_prefix,
        "positional_token_matches": int(sum(1 for a, b in zip(o_list, m_list) if a == b)),
        "sample_tokens_head": m_list[:20],
        "oracle_tokens_head": o_list[:20],
    }


def run_plain_arm(model, arm, prompt_ids, oracle_replay, max_new_tokens, warm_repeats=2, verify_hooks=True):
    from bistro_local import cuda_candidates

    row = {
        "id": arm.id if arm else "builtin",
        "label": arm.label if arm else "Built-in",
        "version": arm.version if arm else "",
        "hook_safe_declared": arm.hook_safe if arm else True,
        "setup_seconds": dict(arm.setup_seconds) if arm else {},
    }
    undo = None
    t0 = time.perf_counter()
    try:
        if arm is not None:
            undo = arm.install(model)
        row["patch_seconds"] = round(time.perf_counter() - t0, 6)
        first = cuda_candidates.replay_plain(model, prompt_ids, max_new_tokens=max_new_tokens, stop_on_eos=False)
        row["first_replay"] = {"seconds": round(first.seconds, 6), **first.metrics}
        samples = [
            cuda_candidates.replay_plain(model, prompt_ids, max_new_tokens=max_new_tokens, stop_on_eos=False)
            for _ in range(warm_repeats)
        ]
        med = sorted(samples, key=lambda r: r.seconds)[len(samples) // 2]
        if oracle_replay is not None:
            row["oracle_parity"] = _oracle_dict(oracle_replay, med)
        else:
            row["sample_tokens_head"] = med.tokens.tolist()[:20]
            row["_oracle"] = med
        row["steady_median"] = {"seconds": round(med.seconds, 6), **med.metrics}
        if arm is not None and verify_hooks:
            undo()
            undo = None
            h_ok, h_info = cuda_candidates.verify_hooks_under_arm(model, arm, prompt_ids)
            row["hooks_verified"] = {"ok": h_ok, **h_info}
        row["status"] = "ok"
    except Exception as exc:
        row["status"] = "error"
        row["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if undo is not None:
            try:
                undo()
            except Exception:
                pass
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return row


def run_prompt_lookup_arm(model, arm, prompt_ids, oracle_replay, max_new_tokens, plain_step_ms):
    from bistro_local import cuda_candidates
    from bistro_local.kernel_chooser import activate

    row = {
        "id": arm.id if arm else "builtin",
        "label": arm.label if arm else "Built-in",
        "hook_safe_declared": arm.hook_safe if arm else True,
    }
    undo = None
    try:
        if arm is not None:
            undo = activate(model, {"winner": arm.id, "version": arm.version}, [arm])
        first, first_stats = cuda_candidates.replay_prompt_lookup(
            model, prompt_ids, max_new_tokens=max_new_tokens, num_output_tokens=10, max_matching_ngram_size=2
        )
        med, med_stats = cuda_candidates.replay_prompt_lookup(
            model, prompt_ids, max_new_tokens=max_new_tokens, num_output_tokens=10, max_matching_ngram_size=2
        )
        o_list = oracle_replay.tokens.tolist() if oracle_replay is not None else []
        g_list = med.tokens.tolist()
        exact_pref = 0
        for a, b in zip(o_list, g_list):
            if a != b:
                break
            exact_pref += 1
        row["first"] = {**first.metrics, **first_stats, "verify_vs_plain_step_ratio": round(first_stats["verify_ms_per_round"] / plain_step_ms, 3) if plain_step_ms else None}
        row["steady"] = {**med.metrics, **med_stats, "verify_vs_plain_step_ratio": round(med_stats["verify_ms_per_round"] / plain_step_ms, 3) if plain_step_ms else None}
        row["greedy_exact_vs_plain"] = bool(o_list and g_list == o_list)
        row["exact_prefix_vs_plain"] = exact_pref
        row["status"] = "ok"
    except Exception as exc:
        row["status"] = "error"
        row["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if undo is not None:
            try:
                undo()
            except Exception:
                pass
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return row


def run_spec_block_arm(model, tok, drafter, arm_obj, prompt_ids, oracle_tokens, max_new_tokens, draft_load_s, plain_step_ms):
    from bistro.speculative import SpecStats, block_generate
    from bistro_local.kernel_chooser import activate

    dev = next(model.parameters()).device
    row = {
        "id": arm_obj.id if arm_obj else "builtin",
        "label": arm_obj.label if arm_obj else "Built-in",
        "hook_safe_declared": arm_obj.hook_safe if arm_obj else True,
        "draft_load_seconds": draft_load_s,
    }
    undo = None
    try:
        if arm_obj is not None:
            undo = activate(model, {"winner": arm_obj.id, "version": arm_obj.version}, [arm_obj])

        class _MemStream:
            def __init__(self):
                self.chunks = []

            def put(self, val):
                self.chunks.append(val.reshape(-1).detach().to("cpu"))

            def end(self):
                pass

        pad_id = tok.pad_token_id if (tok is not None and tok.pad_token_id is not None) else (tok.eos_token_id if tok is not None else 0)
        base_kw = {
            "input_ids": prompt_ids.to(dev),
            "attention_mask": torch.ones_like(prompt_ids, device=dev),
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "eos_token_id": None,
            "pad_token_id": pad_id,
        }
        runs = []
        for _ in range(2):
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
            stats = SpecStats()
            stream = _MemStream()
            kw = {**base_kw, "streamer": stream}
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t_s0 = time.perf_counter()
            block_generate(model, drafter, kw, stats)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            dt_s = time.perf_counter() - t_s0
            gen_ids = torch.cat(stream.chunks[1:], dim=0) if len(stream.chunks) > 1 else torch.empty((0,), dtype=torch.long)
            n_tok = int(gen_ids.numel())
            steps = max(1, stats.steps)
            verify_ms_round = (stats.t_verify / steps) * 1000.0
            draft_ms_round = (stats.t_draft / steps) * 1000.0
            runs.append({
                "seconds": round(dt_s, 6),
                "generated_tokens": n_tok,
                "tok_s": round(n_tok / max(1e-9, dt_s), 2),
                "acceptance_line": stats.line(),
                "passes": stats.passes,
                "steps": stats.steps,
                "drafted_tokens": stats.drafted,
                "accepted_tokens": stats.accepted,
                "mean_tok_per_check": round((stats.accepted + stats.steps) / steps, 3),
                "draft_time_s": round(stats.t_draft, 4),
                "verify_time_s": round(stats.t_verify, 4),
                "rollback_time_s": round(stats.t_fix, 4),
                "draft_ms_per_round": round(draft_ms_round, 3),
                "verify_ms_per_round": round(verify_ms_round, 3),
                "verify_vs_plain_step_ratio": round(verify_ms_round / plain_step_ms, 3) if plain_step_ms else None,
                "peak_alloc_bytes": int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0,
                "_tokens": gen_ids,
            })
        first_r, med_r = runs[0], runs[1]
        gt = med_r.pop("_tokens")
        first_r.pop("_tokens", None)
        o_list = oracle_tokens.tolist() if oracle_tokens is not None else []
        g_list = gt.tolist()
        exact_pref = 0
        for a, b in zip(o_list, g_list):
            if a != b:
                break
            exact_pref += 1
        row["first"] = first_r
        row["steady"] = med_r
        row["greedy_exact_vs_plain"] = bool(oracle_tokens is not None and g_list[:len(o_list)] == o_list[:len(g_list)])
        row["exact_prefix_vs_plain"] = exact_pref
        row["positional_match_vs_plain"] = int(sum(1 for a, b in zip(o_list, g_list) if a == b))
        row["status"] = "ok"
    except Exception as exc:
        row["status"] = "error"
        row["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if undo is not None:
            try:
                undo()
            except Exception:
                pass
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return row


def _build_dry_run_qwen3():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(7)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
        tie_word_embeddings=True,
    )
    return Qwen3ForCausalLM(cfg).eval()


def run_suite(*, dry_run: bool, max_new_tokens: int = 256, code_tokens: int = 128, include_helion: bool = True, out_path: Path):
    from transformers import AutoModelForCausalLM, AutoTokenizer, KernelConfig
    from transformers.utils.import_utils import is_kernels_available
    from bistro.speculative import BlockDrafter
    from bistro_local import cuda_candidates, paths, remote_env
    from bistro_local.kernel_chooser import Candidate, choose
    from bistro_local.perf import machine as perf_machine, workload as perf_workload

    t0_session = time.perf_counter()
    report = {
        "mode": "cpu-dry-run" if dry_run else "cuda-l4",
        "cuda_device": "cpu" if dry_run else torch.cuda.get_device_name(0),
        "nvidia_smi_initial": "" if dry_run else nvidia_smi_stats(),
        "install": {},
        "machine": None,
        "qwen3_1_7b": {},
    }

    if not dry_run:
        t_inst0 = time.perf_counter()
        reqs = remote_env.inference_requirements({"backend": "torch-cuda", "kernel_policy": "auto", "kv": {"format": "full"}})
        remote_env.install(reqs, report=lambda m: print(f"[H1-Q install] {m}", flush=True))
        report["install"]["seconds"] = round(time.perf_counter() - t_inst0, 3)

    backend = "cpu" if dry_run else "cuda"
    machine_facts = perf_machine.probe(backend, Path(paths.SETTINGS_DIR), refresh=not dry_run)
    report["machine"] = machine_facts

    if dry_run:
        repo_id = "fixture/tiny-qwen3"
        tok = None
        model = _build_dry_run_qwen3()
        load_s = 0.01
    else:
        repo_id = "Qwen/Qwen3-1.7B"
        t_ld = time.perf_counter()
        tok = AutoTokenizer.from_pretrained(repo_id)
        model = AutoModelForCausalLM.from_pretrained(repo_id, dtype=torch.bfloat16, device_map="cuda").eval()
        torch.cuda.synchronize()
        load_s = round(time.perf_counter() - t_ld, 3)

    p_short = format_prompt(tok, SHORT_PROMPT)
    p_code = format_prompt(tok, CODE_PROMPT)
    entry = {
        "repo": repo_id,
        "load_seconds": load_s,
        "env": cuda_candidates.cuda_environment(model),
        "short_prompt_tokens": int(p_short.shape[1]),
        "code_prompt_tokens": int(p_code.shape[1]),
        "arms": [],
        "code_prompt_plain": {},
        "prompt_lookup_code": [],
        "prompt_lookup_chat_check": None,
        "dflash2_arms": [],
        "k2_profiles": {},
        "chooser": None,
    }

    builtin_short = run_plain_arm(model, None, p_short, None, max_new_tokens, warm_repeats=1 if dry_run else 2, verify_hooks=False)
    oracle_short = builtin_short.pop("_oracle", None)
    entry["arms"].append(builtin_short)
    plain_step_ms = 1000.0 / max(1e-6, builtin_short["steady_median"].get("decode_tok_s") or 1.0)
    print(f"[H1-Q] builtin short={builtin_short['steady_median'].get('decode_tok_s')} tok/s ({plain_step_ms:.2f} ms/tok)", flush=True)

    builtin_code = run_plain_arm(model, None, p_code, None, code_tokens, warm_repeats=1, verify_hooks=False)
    oracle_code = builtin_code.pop("_oracle", None)
    entry["code_prompt_plain"] = builtin_code
    code_step_ms = 1000.0 / max(1e-6, builtin_code["steady_median"].get("decode_tok_s") or 1.0)
    print(f"[H1-Q] builtin code={builtin_code['steady_median'].get('decode_tok_s')} tok/s", flush=True)

    arms = cuda_candidates.build_cuda_candidates(
        model,
        cache_len=max(1024, int(p_short.shape[1]) + max_new_tokens + 64),
        include_hub=not dry_run,
        include_compile=not dry_run,
        include_triton=not dry_run,
        include_helion=(not dry_run and include_helion),
        helion_effort="quick",
    )
    eager_arm = Candidate("attn_eager", "Eager Attention", "torch-eager",
                          cuda_candidates._make_attn_installer("eager"), hook_safe=True)
    fp8_arms = []
    if not dry_run:
        fp8_arms = [
            cuda_candidates.make_fp8_candidate(model, mode="weight_only"),
            cuda_candidates.make_fp8_candidate(model, mode="weight_only", compile_mode="default", use_static_cache=True),
            cuda_candidates.make_fp8_candidate(model, mode="scaled_mm"),
        ]
    else:
        fp8_arms = [cuda_candidates.make_fp8_candidate(model, mode="weight_only")]

    # Non-compile plain arms
    for arm in [eager_arm, *[a for a in arms if not a.id.startswith("compile_") and a.id != "helion_triton"]]:
        print(f"[H1-Q] plain arm: {arm.id} ...", flush=True)
        row = run_plain_arm(model, arm, p_short, oracle_short, max_new_tokens, warm_repeats=1, verify_hooks=True)
        entry["arms"].append(row)
        print(f"[H1-Q]   -> {row['status']} dec={row.get('steady_median', {}).get('decode_tok_s')} tok/s eq={row.get('oracle_parity', {}).get('greedy_tokens_equal')} hooks={row.get('hooks_verified', {}).get('ok')} err={row.get('error', '')}", flush=True)

    if not dry_run and is_kernels_available():
        try:
            from kernels import LayerRepository
            from transformers.integrations import hub_kernels

            def _make_repo(repo: str, layer_name: str, fallback_version: int):
                try:
                    return LayerRepository(repo, layer_name=layer_name, version=fallback_version)
                except Exception:
                    return LayerRepository(repo, layer_name=layer_name, revision="main")

            bmap = hub_kernels.get_kernel_mapping_transformers() if hasattr(hub_kernels, "get_kernel_mapping_transformers") else {}
            custom_map = {
                "RMSNorm": {"cuda": _make_repo("kernels-community/liger-kernels", "LigerRMSNorm", 4)},
                "SiLU": {"cuda": _make_repo("kernels-community/activation", "Silu", 1)},
            }
            if "rotary_pos_emb" in bmap:
                custom_map["rotary_pos_emb"] = bmap["rotary_pos_emb"]

            def _install_custom_kc(m):
                snap = cuda_candidates._snapshot_modules(m)
                pu = vars(m).get("_use_kernels", cuda_candidates._MISSING)
                pc = vars(m).get("kernel_config", cuda_candidates._MISSING)
                m.kernel_config = KernelConfig(kernel_mapping=custom_map, inherit_mapping=False)
                hub_kernels.kernelize(m)
                return lambda: cuda_candidates._restore_snapshot(m, snap, pu, pc)

            kc_arm = Candidate("hub_custom_kc", "Hub Custom KernelConfig (LigerRMSNorm+Silu main)",
                               f"kernels:{entry['env']['versions']['kernels']}|main", _install_custom_kc, hook_safe=False)
            kc_row = run_plain_arm(model, kc_arm, p_short, oracle_short, max_new_tokens, warm_repeats=1, verify_hooks=True)
            entry["arms"].append(kc_row)
            print(f"[H1-Q] plain hub_custom_kc -> {kc_row['status']} dec={kc_row.get('steady_median', {}).get('decode_tok_s')} err={kc_row.get('error', '')}", flush=True)
        except Exception as exc:
            entry["arms"].append({"id": "hub_custom_kc", "status": "error", "error": f"{type(exc).__name__}: {exc}"})

    # Helion (only compiles once here for prefill + decode; verify_hooks after)
    helion_arm = next((a for a in arms if a.id == "helion_triton"), None)
    if helion_arm is not None:
        print("[H1-Q] plain arm: helion_triton ...", flush=True)
        hrow = run_plain_arm(model, helion_arm, p_short, oracle_short, max_new_tokens, warm_repeats=1, verify_hooks=True)
        entry["arms"].append(hrow)
        print(f"[H1-Q]   -> {hrow['status']} dec={hrow.get('steady_median', {}).get('decode_tok_s')} first={hrow.get('first_replay', {}).get('seconds')} err={hrow.get('error', '')}", flush=True)

    # Compile & CUDA Graph arms
    for arm in [a for a in arms if a.id.startswith("compile_")]:
        print(f"[H1-Q] plain compile arm: {arm.id} ...", flush=True)
        crow = run_plain_arm(model, arm, p_short, oracle_short, max_new_tokens, warm_repeats=1, verify_hooks=False)
        entry["arms"].append(crow)
        print(f"[H1-Q]   -> {crow['status']} dec={crow.get('steady_median', {}).get('decode_tok_s')} eq={crow.get('oracle_parity', {}).get('greedy_tokens_equal')} first={crow.get('first_replay', {}).get('seconds')} err={crow.get('error', '')}", flush=True)

    # Ada FP8 arms
    for farm in fp8_arms:
        print(f"[H1-Q] plain fp8 arm: {farm.id} ...", flush=True)
        frow = run_plain_arm(model, farm, p_short, oracle_short, max_new_tokens, warm_repeats=1, verify_hooks=False)
        entry["arms"].append(frow)
        print(f"[H1-Q]   -> {frow['status']} dec={frow.get('steady_median', {}).get('decode_tok_s')} alloc={frow.get('steady_median', {}).get('peak_alloc_bytes')} eq={frow.get('oracle_parity', {}).get('greedy_tokens_equal')} r={frow.get('oracle_parity', {}).get('tuner_ratio')} err={frow.get('error', '')}", flush=True)

    report["qwen3_1_7b"] = entry
    out_path.write_text(json.dumps(report, indent=2))

    # Prompt lookup on CODE_PROMPT + SHORT_PROMPT
    pld_list = [None, eager_arm] + [a for a in arms if a.id != "compile_reduce_overhead"]
    for a in pld_list:
        aid = a.id if a else "builtin"
        print(f"[H1-Q] prompt_lookup (code): {aid} ...", flush=True)
        prow = run_prompt_lookup_arm(model, a, p_code, oracle_code, code_tokens, code_step_ms)
        entry["prompt_lookup_code"].append(prow)
        print(f"[H1-Q]   -> {prow['status']} {prow.get('steady', {}).get('decode_tok_s')} tok/s acc={prow.get('steady', {}).get('acceptance_rate')} mtok={prow.get('steady', {}).get('mean_tok_per_check')} eq={prow.get('greedy_exact_vs_plain')} err={prow.get('error', '')}", flush=True)
    entry["prompt_lookup_chat_check"] = run_prompt_lookup_arm(model, None, p_short, oracle_short, min(64, max_new_tokens), plain_step_ms)
    out_path.write_text(json.dumps(report, indent=2))

    # DFlash2 block drafter on real L4
    if not dry_run:
        draft_repo = "rasyosef/Qwen3-1.7B-DFlash2"
        print(f"[H1-Q] loading DFlash2 {draft_repo} ...", flush=True)
        try:
            td0 = time.perf_counter()
            drafter = BlockDrafter(draft_repo, model, None)
            torch.cuda.synchronize()
            d_load_s = round(time.perf_counter() - td0, 3)
            spec_candidates = [None] + [a for a in arms if a.id != "compile_reduce_overhead"]
            for a in spec_candidates:
                aid = a.id if a else "builtin"
                print(f"[H1-Q]   DFlash2 arm: {aid} ...", flush=True)
                srow = run_spec_block_arm(
                    model, tok, drafter, a, p_short,
                    oracle_short.tokens if oracle_short else None, max_new_tokens, d_load_s, plain_step_ms
                )
                entry["dflash2_arms"].append(srow)
                print(f"[H1-Q]     -> {srow['status']} {srow.get('steady', {}).get('tok_s')} tok/s | {srow.get('steady', {}).get('acceptance_line')} eq={srow.get('greedy_exact_vs_plain')} err={srow.get('error', '')}", flush=True)
            del drafter
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as exc:
            entry["speculative_error"] = f"{type(exc).__name__}: {exc}"
    out_path.write_text(json.dumps(report, indent=2))

    # K2 torch.profiler capture
    k2_ids = ("builtin",) if dry_run else ("builtin", "triton_cuda", "compile_default", "compile_static", "compile_static_cudagraph")
    by_id = {a.id: a for a in arms}
    for kid in k2_ids:
        ka = None if kid == "builtin" else by_id.get(kid)
        if kid != "builtin" and ka is None:
            continue
        u = None
        try:
            if ka is not None:
                u = ka.install(model)
                if ka.id.startswith("compile_"):
                    cuda_candidates.replay_plain(model, p_short[:, :min(16, p_short.shape[1])], max_new_tokens=4)
            entry["k2_profiles"][kid] = cuda_candidates.profile_cuda_replay_k2(
                model, p_short, max_new_tokens=16 if dry_run else 32, machine_facts=machine_facts,
                dtype="float32" if dry_run else "bfloat16"
            )
        except Exception as exc:
            entry["k2_profiles"][kid] = {"error": f"{type(exc).__name__}: {exc}"}
        finally:
            if u is not None:
                try:
                    u()
                except Exception:
                    pass
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Kernel chooser + warm cache test
    if not dry_run:
        key = cuda_candidates.build_cuda_model_key(model, repo=repo_id, dtype="bfloat16")
        try:
            f_f, w_f, geom = perf_workload.torch_checkpoint(model, {}, "cuda", "bfloat16")
            wk = [
                perf_workload.checkpoint(f_f, w_f, geom, phase="prefill", tokens=int(p_short.shape[1]), context=0, output_rows=1),
                perf_workload.checkpoint(f_f, w_f, geom, phase="decode", tokens=63, context=int(p_short.shape[1]), target_passes=63),
            ]
        except Exception:
            wk = None
        case = cuda_candidates.build_plain_case(p_short, max_new_tokens=64, workload=wk)
        tc0 = time.perf_counter()
        c1 = choose(model, key, arms, [case], cache_dir=Path(paths.SETTINGS_DIR) / "kernel-chooser", repeats=2, machine=machine_facts)
        c1_s = round(time.perf_counter() - tc0, 3)
        c2 = choose(model, key, arms, [case], cache_dir=Path(paths.SETTINGS_DIR) / "kernel-chooser", repeats=2, machine=machine_facts)
        entry["chooser"] = {
            "winner": c1["winner"], "label": c1["label"],
            "cached_first": c1["cached"], "cached_second": c2["cached"],
            "seconds": c1_s, "rows": c1["rows"],
        }
        print(f"[H1-Q] chooser winner={c1['winner']} cached2={c2['cached']} ({c1_s}s)", flush=True)

    try:
        torch._dynamo.reset()
    except Exception:
        pass
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if not dry_run and is_kernels_available():
        try:
            tuk0 = time.perf_counter()
            m_uk = AutoModelForCausalLM.from_pretrained(repo_id, dtype=torch.bfloat16, device_map="cuda", use_kernels=True).eval()
            torch.cuda.synchronize()
            uk_row = run_plain_arm(m_uk, None, p_short, oracle_short, max_new_tokens, warm_repeats=1, verify_hooks=False)
            uk_row.update(id="from_pretrained_use_kernels", label="from_pretrained(use_kernels=True)", load_seconds=round(time.perf_counter() - tuk0, 3))
            uk_row.pop("_oracle", None)
            entry["arms"].append(uk_row)
            del m_uk
        except Exception as exc:
            entry["arms"].append({"id": "from_pretrained_use_kernels", "status": "error", "error": f"{type(exc).__name__}: {exc}"})

    report["total_minutes"] = round((time.perf_counter() - t0_session) / 60.0, 2)
    out_path.write_text(json.dumps(report, indent=2))
    print("[H1-Q] FINISHED in", report["total_minutes"], "min ->", out_path, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-helion", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args, _unknown = parser.parse_known_args()
    _bootstrap_paths(args.dry_run)
    out = args.out or (Path("/tmp/bistro-h1-qwen-dry.json") if args.dry_run else Path("/content/h1_qwen_l4_report.json"))
    run_suite(
        dry_run=args.dry_run,
        max_new_tokens=16 if args.dry_run else 256,
        code_tokens=12 if args.dry_run else 128,
        include_helion=not args.no_helion,
        out_path=out,
    )


if __name__ == "__main__":
    main()
