"""Standalone Colab L4 benchmark driver executed remotely on the L4 VM."""
from __future__ import annotations

import gc
import importlib.metadata
import importlib.util
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import torch

ROOT = Path("/content/bistro-h1-bench")
ROOT.mkdir(parents=True, exist_ok=True)
if not (ROOT / "bistro").exists():
    with tarfile.open("/content/bistro-h1-bundle.tar.gz", "r:gz") as tf:
        tf.extractall(ROOT, filter="data")

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ["BISTRO_SETTINGS_DIR"] = str(ROOT / "settings")
Path(os.environ["BISTRO_SETTINGS_DIR"]).mkdir(parents=True, exist_ok=True)

from transformers import AutoModelForCausalLM, AutoTokenizer, KernelConfig  # noqa: E402
from transformers.utils.import_utils import (  # noqa: E402
    KERNELS_MAX_VERSION,
    KERNELS_MIN_VERSION,
    is_kernels_available,
)

from bistro.speculative import BlockDrafter, SpecStats, _load_draft, block_generate  # noqa: E402
from bistro_local import cuda_candidates, paths, remote_env  # noqa: E402
from bistro_local.kernel_chooser import Candidate, activate, choose  # noqa: E402
from bistro_local.perf import machine as perf_machine, workload as perf_workload  # noqa: E402
from bistro_local.tuner import STANDARD, admit, compare_outputs  # noqa: E402

T0_SESSION = time.perf_counter()
SHORT_PROMPT = "Explain why the sky is blue in three sentences."
CODE_PROMPT = (
    "Rename the variable `x` to `count` everywhere in this function and return the whole function, nothing else.\n\n"
    "```python\ndef tally(items):\n    x = 0\n    for item in items:\n        if item:\n            x += 1\n    return x\n```\n"
)


def nvidia_smi_stats():
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
    except Exception as exc:
        return f"err: {exc}"


def format_prompt(tok, text):
    if getattr(tok, "chat_template", None):
        msgs = [{"role": "user", "content": text}]
        try:
            rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return tok(rendered, return_tensors="pt").input_ids
    return tok(text, return_tensors="pt").input_ids


def run_plain_arm(model, arm, prompt_ids, oracle_replay, max_new_tokens, warm_repeats=2, verify_hooks=True):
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
            obs_prefill = compare_outputs(oracle_replay.outputs[:1], med.outputs[:1])
            ok_prefill, reason_prefill = admit(obs_prefill, STANDARD)
            row["oracle_parity"] = {
                "admitted": bool(ok and tok_ok),
                "tuner_alpha8_ok": ok,
                "tuner_reason": reason,
                "tuner_ratio": round(obs.ratio, 4) if obs.ratio is not None else None,
                "prefill_alpha8_ok": ok_prefill,
                "prefill_tuner_ratio": round(obs_prefill.ratio, 4) if obs_prefill.ratio is not None else None,
                "greedy_tokens_equal": tok_ok,
                "exact_prefix_match": exact_prefix,
                "positional_token_matches": int(sum(1 for a, b in zip(o_list, m_list) if a == b)),
                "sample_tokens_head": m_list[:24],
                "oracle_tokens_head": o_list[:24],
            }
        else:
            row["sample_tokens_head"] = med.tokens.tolist()[:24]
            row["_oracle"] = med
        row["steady_median"] = {"seconds": round(med.seconds, 6), **med.metrics}
        if arm is not None and verify_hooks:
            undo()
            undo = None
            h_ok, h_info = cuda_candidates.verify_hooks_under_arm(model, arm, prompt_ids[:, :min(16, prompt_ids.shape[1])])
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
        torch.cuda.empty_cache()
    return row


def run_spec_dflash_arm(model, tok, drafter, arm_obj, prompt_ids, oracle_tokens, max_new_tokens, draft_load_s):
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

        base_kw = {
            "input_ids": prompt_ids.to(dev),
            "attention_mask": torch.ones_like(prompt_ids, device=dev),
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "eos_token_id": None,
            "pad_token_id": tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
        }
        runs = []
        for _ in range(3):
            torch.cuda.reset_peak_memory_stats(dev)
            stats = SpecStats()
            stream = _MemStream()
            kw = {**base_kw, "streamer": stream}
            torch.cuda.synchronize(dev)
            t_s0 = time.perf_counter()
            block_generate(model, drafter, kw, stats)
            torch.cuda.synchronize(dev)
            dt_s = time.perf_counter() - t_s0
            gen_ids = torch.cat(stream.chunks[1:], dim=0) if len(stream.chunks) > 1 else torch.empty((0,), dtype=torch.long)
            n_tok = int(gen_ids.numel())
            runs.append({
                "seconds": round(dt_s, 6),
                "generated_tokens": n_tok,
                "tok_s": round(n_tok / max(1e-9, dt_s), 2),
                "acceptance_line": stats.line(),
                "passes": stats.passes,
                "steps": stats.steps,
                "drafted_tokens": stats.drafted,
                "accepted_tokens": stats.accepted,
                "mean_tok_per_check": round((stats.accepted + stats.steps) / max(1, stats.steps), 3),
                "draft_time_s": round(stats.t_draft, 4),
                "verify_time_s": round(stats.t_verify, 4),
                "rollback_time_s": round(stats.t_fix, 4),
                "peak_alloc_bytes": int(torch.cuda.max_memory_allocated(dev)),
                "_tokens": gen_ids,
            })
        first_r = runs[0]
        med_r = sorted(runs[1:], key=lambda r: r["seconds"])[0]
        gt = med_r.pop("_tokens")
        for r in runs:
            r.pop("_tokens", None)
        pref_eq = int(sum(1 for a, b in zip(oracle_tokens.tolist(), gt.tolist()) if a == b)) if oracle_tokens is not None else 0
        exact_eq = bool(oracle_tokens is not None and gt.numel() == oracle_tokens.numel() and torch.equal(gt, oracle_tokens))
        row["first"] = first_r
        row["steady"] = med_r
        row["greedy_match_plain_prefix"] = pref_eq
        row["greedy_exact_vs_plain"] = exact_eq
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
        torch.cuda.empty_cache()
    return row


def _run_compile_static_subprocess(repo_id: str, prompt_tokens: list[int], max_new_tokens: int, mode: str) -> dict:
    """Run StaticCache + torch.compile in an isolated child process so cudagraph_trees OOM/segfaults cannot kill the session."""
    code = f"""
import json, time, torch
from transformers import AutoModelForCausalLM
from bistro_local import cuda_candidates
m = AutoModelForCausalLM.from_pretrained({json.dumps(repo_id)}, dtype=torch.bfloat16, device_map="cuda").eval()
m.generation_config.cache_implementation = "static"
m.generation_config.max_cache_len = {len(prompt_tokens) + max_new_tokens + 16}
m.forward = torch.compile(m.forward, mode={json.dumps(mode)}, dynamic=False, fullgraph=False)
ids = torch.tensor([{json.dumps(prompt_tokens)}], dtype=torch.long)
first = cuda_candidates.replay_plain(m, ids, max_new_tokens={max_new_tokens}, stop_on_eos=False)
second = cuda_candidates.replay_plain(m, ids, max_new_tokens={max_new_tokens}, stop_on_eos=False)
print("STATIC_JSON:" + json.dumps({{"first": first.metrics, "first_s": round(first.seconds, 4), "steady": second.metrics, "steady_s": round(second.seconds, 4), "tokens": second.tokens.tolist()[:16]}}))
"""
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True, text=True, timeout=240, env=env,
        )
        for line in proc.stdout.splitlines():
            if line.startswith("STATIC_JSON:"):
                data = json.loads(line[len("STATIC_JSON:"):])
                return {"id": f"compile_static_{mode}", "label": f"StaticCache + torch.compile ({mode})", "status": "ok",
                        "first_replay": {"seconds": data["first_s"], **data["first"]},
                        "steady_median": {"seconds": data["steady_s"], **data["steady"]},
                        "sample_prefix": data["tokens"]}
        tail = (proc.stderr or proc.stdout)[-800:]
        return {"id": f"compile_static_{mode}", "status": "error", "returncode": proc.returncode, "error": tail}
    except subprocess.TimeoutExpired:
        return {"id": f"compile_static_{mode}", "status": "error", "error": "TimeoutExpired (>240s)"}


def bench_model(repo_id, *, max_new_tokens=512, draft_repo="", allow_compile=True, allow_triton_helion=True,
                run_use_kernels=True, run_chooser=True, warm_repeats=1, test_static_subprocess=False,
                machine_facts=None, run_k2_profile=False):
    print(f"[H1] === Benchmarking {repo_id} (draft={draft_repo or 'none'}, tokens={max_new_tokens}) ===", flush=True)
    entry = {
        "repo": repo_id,
        "draft_repo": draft_repo,
        "arms": [],
        "speculative_arms": [],
        "chooser": None,
        "nvidia_smi_before": nvidia_smi_stats(),
    }
    t_load0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(repo_id)
    model = AutoModelForCausalLM.from_pretrained(repo_id, dtype=torch.bfloat16, device_map="cuda").eval()
    torch.cuda.synchronize()
    entry["load_seconds"] = round(time.perf_counter() - t_load0, 3)
    entry["env"] = cuda_candidates.cuda_environment(model)
    p_short = format_prompt(tok, SHORT_PROMPT)
    p_code = format_prompt(tok, CODE_PROMPT)
    entry["short_prompt_tokens"] = int(p_short.shape[1])
    entry["code_prompt_tokens"] = int(p_code.shape[1])

    builtin_row = run_plain_arm(model, None, p_short, None, max_new_tokens, warm_repeats=warm_repeats, verify_hooks=False)
    oracle_replay = builtin_row.pop("_oracle", None)
    entry["arms"].append(builtin_row)
    code_row = run_plain_arm(model, None, p_code, None, min(128, max_new_tokens), warm_repeats=1, verify_hooks=False)
    code_row.pop("_oracle", None)
    entry["code_prompt_builtin"] = code_row

    arms = cuda_candidates.build_cuda_candidates(
        model,
        cache_len=max(1024, int(p_short.shape[1]) + max_new_tokens + 16),
        include_hub=True,
        include_compile=allow_compile,
        include_triton=allow_triton_helion,
        include_helion=allow_triton_helion,
        helion_effort="quick",
    )
    eager_arm = Candidate("attn_eager", "Eager Attention", "torch-eager",
                          cuda_candidates._make_attn_installer("eager"), hook_safe=True)
    proved_arms = []
    for arm in arms:
        if arm.id in ("triton_cuda", "helion_triton", "hub_flash_attn2"):
            h_ok, _ = cuda_candidates.verify_hooks_under_arm(model, arm, p_short[:, :min(16, p_short.shape[1])])
            if h_ok:
                arm = Candidate(arm.id, arm.label, arm.version, arm.install, arm.setup_seconds, hook_safe=True)
        proved_arms.append(arm)

    for arm in [eager_arm, *[a for a in proved_arms if not a.id.startswith("compile_")]]:
        print(f"[H1]   plain arm: {arm.id} (hook_safe={arm.hook_safe}) ...", flush=True)
        row = run_plain_arm(model, arm, p_short, oracle_replay, max_new_tokens, warm_repeats=warm_repeats, verify_hooks=True)
        entry["arms"].append(row)
        print(f"[H1]     -> {row['status']} decode={row.get('steady_median', {}).get('decode_tok_s')} tok/s err={row.get('error', '')}", flush=True)

    if is_kernels_available():
        try:
            from kernels import LayerRepository, FuncRepository
            from transformers.integrations import hub_kernels

            custom_map = {
                "RMSNorm": {"cuda": LayerRepository("kernels-community/liger-kernels", layer_name="LigerRMSNorm")},
                "SiLU": {"cuda": LayerRepository("kernels-community/activation", layer_name="Silu")},
            }
            builtin_map = hub_kernels.get_kernel_mapping_transformers() if hasattr(hub_kernels, "get_kernel_mapping_transformers") else {}
            if "rotary_pos_emb" in builtin_map:
                custom_map["rotary_pos_emb"] = builtin_map["rotary_pos_emb"]

            def _install_custom_kc(m):
                snap = cuda_candidates._snapshot_modules(m)
                pu = vars(m).get("_use_kernels", cuda_candidates._MISSING)
                pc = vars(m).get("kernel_config", cuda_candidates._MISSING)
                m.kernel_config = KernelConfig(kernel_mapping=custom_map, inherit_mapping=False)
                hub_kernels.kernelize(m)
                return lambda: cuda_candidates._restore_snapshot(m, snap, pu, pc)

            kc_arm = Candidate(
                "hub_custom_kc", "Hub Custom KernelConfig (LigerRMSNorm+Activation)",
                f"kernels:{entry['env']['versions']['kernels']}|custom", _install_custom_kc, hook_safe=False,
            )
            print("[H1]   plain arm: hub_custom_kc ...", flush=True)
            kc_row = run_plain_arm(model, kc_arm, p_short, oracle_replay, max_new_tokens, warm_repeats=warm_repeats, verify_hooks=True)
            entry["arms"].append(kc_row)
            print(f"[H1]     -> {kc_row['status']} decode={kc_row.get('steady_median', {}).get('decode_tok_s')} tok/s err={kc_row.get('error', '')}", flush=True)
        except Exception as exc:
            entry["arms"].append({"id": "hub_custom_kc", "status": "error", "error": f"{type(exc).__name__}: {exc}"})

    for arm in [a for a in proved_arms if a.id.startswith("compile_")]:
        print(f"[H1]   plain compile arm: {arm.id} ...", flush=True)
        row = run_plain_arm(model, arm, p_short, oracle_replay, max_new_tokens, warm_repeats=warm_repeats, verify_hooks=False)
        entry["arms"].append(row)
        print(f"[H1]     -> {row['status']} decode={row.get('steady_median', {}).get('decode_tok_s')} tok/s first={row.get('first_replay', {}).get('seconds')} err={row.get('error', '')}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()

    if draft_repo:
        print(f"[H1]   speculative draft load: {draft_repo} ...", flush=True)
        try:
            t_d0 = time.perf_counter()
            drafter = BlockDrafter(draft_repo, model, None)
            torch.cuda.synchronize()
            draft_load_s = round(time.perf_counter() - t_d0, 3)
            spec_candidates = [None] + [a for a in proved_arms if a.id not in ("compile_reduce_overhead", "compile_static")]
            for a_obj in spec_candidates:
                print(f"[H1]     spec arm: {a_obj.id if a_obj else 'builtin'} ...", flush=True)
                srow = run_spec_dflash_arm(
                    model, tok, drafter, a_obj, p_short,
                    oracle_replay.tokens if oracle_replay else None, max_new_tokens, draft_load_s
                )
                entry["speculative_arms"].append(srow)
                print(f"[H1]       -> {srow.get('status')} {srow.get('steady', {}).get('tok_s')} tok/s | {srow.get('steady', {}).get('acceptance_line')} err={srow.get('error', '')}", flush=True)
            del drafter
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as exc:
            entry["speculative_error"] = f"{type(exc).__name__}: {exc}"

    if run_k2_profile:
        print("[H1]   running K2 torch.profiler capture ...", flush=True)
        k2_rows = {}
        k2_targets = [None] + [a for a in proved_arms if a.id in ("triton_cuda", "helion_triton", "compile_default", "compile_static")]
        for ka in k2_targets:
            kid = ka.id if ka else "builtin"
            u = None
            try:
                if ka is not None:
                    u = ka.install(model)
                    # Warm 1 tiny pass if compiled so profiler traces steady execution
                    if ka.id.startswith("compile_"):
                        cuda_candidates.replay_plain(model, p_short[:, :min(16, p_short.shape[1])], max_new_tokens=4)
                k2_rows[kid] = cuda_candidates.profile_cuda_replay_k2(
                    model, p_short, max_new_tokens=32, machine_facts=machine_facts, dtype="bfloat16"
                )
                dec = k2_rows[kid]["performance"].get("decode", {})
                print(f"[H1]     k2 {kid}: dec_wall={round((dec.get('wall_s_per_token') or 0)*1e3, 3)}ms launches={dec.get('counts', {}).get('launches')}", flush=True)
            except Exception as exc:
                k2_rows[kid] = {"error": f"{type(exc).__name__}: {exc}"}
            finally:
                if u is not None:
                    try:
                        u()
                    except Exception:
                        pass
                torch.cuda.empty_cache()
        entry["k2_profiles"] = k2_rows

    if run_chooser:
        print("[H1]   running kernel_chooser + cache check ...", flush=True)
        chooser_arms = [a for a in proved_arms if a.id != "compile_reduce_overhead"]
        key = cuda_candidates.build_cuda_model_key(model, repo=repo_id, dtype="bfloat16")
        try:
            f_facts, w_facts, geom = perf_workload.torch_checkpoint(model, {}, "cuda", "bfloat16")
            wk_case = [
                perf_workload.checkpoint(f_facts, w_facts, geom, phase="prefill", tokens=int(p_short.shape[1]), context=0, output_rows=1),
                perf_workload.checkpoint(f_facts, w_facts, geom, phase="decode", tokens=63, context=int(p_short.shape[1]), target_passes=63),
            ]
        except Exception:
            wk_case = None
        c_case = cuda_candidates.build_plain_case(p_short, max_new_tokens=64, workload=wk_case)
        t_c0 = time.perf_counter()
        c1 = choose(model, key, chooser_arms, [c_case], cache_dir=Path(paths.SETTINGS_DIR) / "kernel-chooser", repeats=2, machine=machine_facts)
        c1_s = round(time.perf_counter() - t_c0, 3)
        c2 = choose(model, key, chooser_arms, [c_case], cache_dir=Path(paths.SETTINGS_DIR) / "kernel-chooser", repeats=2, machine=machine_facts)
        entry["chooser"] = {
            "winner": c1["winner"],
            "label": c1["label"],
            "cached_first": c1["cached"],
            "cached_second": c2["cached"],
            "seconds": c1_s,
            "rows": c1["rows"],
        }
        print(f"[H1]     -> chooser winner={c1['winner']} cached2={c2['cached']} ({c1_s}s)", flush=True)

    try:
        torch._dynamo.reset()
    except Exception:
        pass
        try:
            torch._dynamo.reset()
        except Exception:
            pass

    if run_use_kernels and is_kernels_available():
        try:
            del model
            gc.collect()
            torch.cuda.empty_cache()
            t_uk0 = time.perf_counter()
            m_uk = AutoModelForCausalLM.from_pretrained(repo_id, dtype=torch.bfloat16, device_map="cuda", use_kernels=True).eval()
            torch.cuda.synchronize()
            uk_load_s = round(time.perf_counter() - t_uk0, 3)
            uk_row = run_plain_arm(m_uk, None, p_short, oracle_replay, max_new_tokens, warm_repeats=2, verify_hooks=False)
            uk_row["id"] = "from_pretrained_use_kernels"
            uk_row["label"] = "from_pretrained(use_kernels=True)"
            uk_row["load_seconds"] = uk_load_s
            uk_row.pop("_oracle", None)
            entry["arms"].append(uk_row)
            del m_uk
        except Exception as exc:
            entry["arms"].append({"id": "from_pretrained_use_kernels", "status": "error", "error": f"{type(exc).__name__}: {exc}"})
    else:
        del model

    entry["nvidia_smi_after"] = nvidia_smi_stats()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return entry


def test_remote_worker_live(repo_id="HuggingFaceTB/SmolLM2-135M-Instruct"):
    from io import StringIO
    from bistro_local import dual
    from bistro_local.engine import remote_worker, rpc

    print(f"[H1] === Remote Worker live CUDA load/cache/policy test on {repo_id} ===", flush=True)
    tok = AutoTokenizer.from_pretrained(repo_id)
    model = AutoModelForCausalLM.from_pretrained(repo_id, dtype=torch.bfloat16, device_map="cuda").eval()
    bundle = type("LiveBundle", (), {
        "repo_id": repo_id, "model": model, "tokenizer": tok, "runtime": "torch · cuda",
        "dtype_str": "bfloat16", "offload": None, "_engine_context": 2048, "_engine_kv": {}, "config": model.config,
    })()

    class _DualStub:
        current = bundle
    dual.DUAL = _DualStub()

    orig_load = rpc._load_model
    rpc._load_model = lambda spec: {"loaded": True, "backend": spec.backend, "revision": "live-l4",
                                    "context": 2048, "effective": {"backend": spec.backend}}
    try:
        out_def = StringIO()
        remote_worker._request({"name": "load", "payload": {"repo": repo_id, "backend": "torch-cuda", "kernel_policy": "builtin"}},
                               out_def, type("C", (), {"is_set": lambda s: False})())
        end_def = next(json.loads(l)["value"] for l in out_def.getvalue().splitlines() if json.loads(l)["event"] == "end")

        out1 = StringIO()
        remote_worker._request(
            {"name": "load", "payload": {"repo": repo_id, "backend": "torch-cuda", "kernel_policy": "auto", "_cuda_chooser": True, "_cuda_chooser_repeats": 2, "_cuda_chooser_tokens": 32}},
            out1, type("C", (), {"is_set": lambda s: False})(),
        )
        end1 = next(json.loads(l)["value"] for l in out1.getvalue().splitlines() if json.loads(l)["event"] == "end")

        out2 = StringIO()
        remote_worker._request(
            {"name": "load", "payload": {"repo": repo_id, "backend": "torch-cuda", "kernel_policy": "auto", "_cuda_chooser": True, "_cuda_chooser_repeats": 2, "_cuda_chooser_tokens": 32}},
            out2, type("C", (), {"is_set": lambda s: False})(),
        )
        end2 = next(json.loads(l)["value"] for l in out2.getvalue().splitlines() if json.loads(l)["event"] == "end")
        return {
            "builtin_policy": end_def.get("chooser"),
            "load1_winner": end1.get("chooser", {}).get("winner"),
            "load1_cached": end1.get("chooser", {}).get("cached"),
            "load2_winner": end2.get("chooser", {}).get("winner"),
            "load2_cached": end2.get("chooser", {}).get("cached"),
            "execution_cuda_kernel": end1.get("execution", {}).get("cuda_kernel"),
        }
    finally:
        remote_worker._release_chooser()
        rpc._load_model = orig_load
        try:
            torch._dynamo.reset()
        except Exception:
            pass
        del model
        gc.collect()
        torch.cuda.empty_cache()


def main():
    report = {
        "cuda_device": torch.cuda.get_device_name(0),
        "nvidia_smi_initial": nvidia_smi_stats(),
        "install": {},
        "machine": None,
        "models": [],
        "remote_worker_live": None,
    }
    print("[H1] Boot GPU:", report["cuda_device"], "|", report["nvidia_smi_initial"], flush=True)

    install_logs = []
    t_inst0 = time.perf_counter()
    reqs = remote_env.inference_requirements({"backend": "torch-cuda", "kernel_policy": "auto", "kv": {"format": "full"}})
    remote_env.install(reqs, report=lambda m: (install_logs.append(m), print(f"[H1 install] {m}", flush=True)))
    report["install"] = {
        "seconds": round(time.perf_counter() - t_inst0, 3),
        "requirements": reqs,
        "logs": install_logs,
        "is_kernels_available": bool(is_kernels_available()),
        "transformers_kernels_bounds": [str(KERNELS_MIN_VERSION), str(KERNELS_MAX_VERSION)],
        "kernels_version": importlib.metadata.version("kernels") if importlib.util.find_spec("kernels") else "",
        "helion_version": importlib.metadata.version("helion") if importlib.util.find_spec("helion") else "",
        "triton_version": importlib.metadata.version("triton") if importlib.util.find_spec("triton") else "",
    }
    print("[H1] Install done:", json.dumps(report["install"]), flush=True)

    machine_facts = perf_machine.probe("cuda", Path(paths.SETTINGS_DIR), refresh=True)
    report["machine"] = machine_facts
    print("[H1] K2 CUDA machine:", json.dumps(machine_facts["rates"]), flush=True)

    report["models"].append(
        bench_model("HuggingFaceTB/SmolLM2-135M-Instruct", max_new_tokens=512, allow_compile=False,
                    run_chooser=False, warm_repeats=1, machine_facts=machine_facts, run_k2_profile=False)
    )
    Path("/content/h1_l4_report.json").write_text(json.dumps(report, indent=2))
    report["remote_worker_live"] = test_remote_worker_live("HuggingFaceTB/SmolLM2-135M-Instruct")
    Path("/content/h1_l4_report.json").write_text(json.dumps(report, indent=2))

    report["models"].append(
        bench_model("Qwen/Qwen3-1.7B", max_new_tokens=512, draft_repo="rasyosef/Qwen3-1.7B-DFlash2",
                    warm_repeats=1, machine_facts=machine_facts, run_k2_profile=True)
    )
    Path("/content/h1_l4_report.json").write_text(json.dumps(report, indent=2))

    elapsed_min = (time.perf_counter() - T0_SESSION) / 60.0
    print(f"[H1] Elapsed before Qwen3.5-0.8B: {elapsed_min:.1f} min", flush=True)
    if elapsed_min < 17.0:
        try:
            report["models"].append(
                bench_model("Qwen/Qwen3.5-0.8B", max_new_tokens=256, draft_repo="satgeze/Qwen3.5-0.8B-DSpark::v03",
                            allow_compile=(elapsed_min < 13.0), allow_triton_helion=True, run_use_kernels=True,
                            run_chooser=False, warm_repeats=1, machine_facts=machine_facts, run_k2_profile=True)
            )
        except Exception as exc:
            report["models"].append({"repo": "Qwen/Qwen3.5-0.8B", "error": f"{type(exc).__name__}: {exc}"})
        Path("/content/h1_l4_report.json").write_text(json.dumps(report, indent=2))

    elapsed_min = (time.perf_counter() - T0_SESSION) / 60.0
    print(f"[H1] Elapsed before 8B: {elapsed_min:.1f} min", flush=True)
    if elapsed_min < 22.0:
        try:
            q8_entry = bench_model("Qwen/Qwen3-8B", max_new_tokens=512, draft_repo="",
                                   allow_compile=False, allow_triton_helion=True, run_use_kernels=False,
                                   run_chooser=False, warm_repeats=1, machine_facts=machine_facts, run_k2_profile=True)
            try:
                tok8 = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
                m8 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16, device_map="cuda").eval()
                dm, _ = _load_draft("Qwen/Qwen3-0.6B", None, torch.bfloat16, None, device="cuda:0")
                dm.generation_config.num_assistant_tokens = 5
                p_short = format_prompt(tok8, SHORT_PROMPT).to("cuda:0")
                torch.cuda.reset_peak_memory_stats()
                t_d8 = time.perf_counter()
                out_d8 = m8.generate(input_ids=p_short, assistant_model=dm, max_new_tokens=128, do_sample=False,
                                     eos_token_id=None, pad_token_id=tok8.eos_token_id)
                torch.cuda.synchronize()
                dt_d8 = time.perf_counter() - t_d8
                q8_entry["draft_model_qwen3_0_6b"] = {
                    "seconds": round(dt_d8, 3),
                    "tokens": 128,
                    "tok_s": round(128 / max(1e-9, dt_d8), 2),
                    "peak_alloc_bytes": int(torch.cuda.max_memory_allocated()),
                    "sample_prefix": out_d8[0, p_short.shape[1]:p_short.shape[1] + 16].tolist(),
                }
                del dm, m8
                gc.collect()
                torch.cuda.empty_cache()
            except Exception as exc:
                q8_entry["draft_model_qwen3_0_6b_error"] = f"{type(exc).__name__}: {exc}"
            report["models"].append(q8_entry)
        except Exception as exc:
            report["models"].append({"repo": "Qwen/Qwen3-8B", "error": f"{type(exc).__name__}: {exc}"})

    report["total_minutes"] = round((time.perf_counter() - T0_SESSION) / 60.0, 2)
    Path("/content/h1_l4_report.json").write_text(json.dumps(report, indent=2))
    print("[H1] FINISHED in", report["total_minutes"], "min -> /content/h1_l4_report.json", flush=True)


if __name__ == "__main__":
    main()
