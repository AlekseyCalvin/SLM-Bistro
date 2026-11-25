"""Capped Colab L4 CUDA kernel & speculative benchmark harness for Round H1.

Usage:
  1. Local zero-cost dry run (CPU tiny Qwen3):
     BISTRO_SETTINGS_DIR=/tmp/bistro-h1-settings local_mlx/.venv/bin/python local_mlx/tests/remote/bench_l4_kernels.py --dry-run
  2. Real Colab L4 run (requires Claude approval & BypassSandbox for Colab CLI):
     local_mlx/.venv/bin/python local_mlx/tests/remote/bench_l4_kernels.py --out local_mlx/tests/remote/l4_results.json
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT.parent
for p in (str(ROOT), str(REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

from bistro_local import cuda_candidates  # noqa: E402
from bistro_local.kernel_chooser import Candidate, activate, choose  # noqa: E402
from bistro_local.tuner import STANDARD, admit, compare_outputs  # noqa: E402

BISTRO_SHORT_PROMPT = "Explain why the sky is blue in three sentences."
BISTRO_CODE_PROMPT = (
    "Rename the variable `x` to `count` everywhere in this function and return the whole function, nothing else.\n\n"
    "```python\ndef tally(items):\n    x = 0\n    for item in items:\n        if item:\n            x += 1\n    return x\n```\n"
)


def _format_prompt(tok: Any, prompt: str, *, thinking: bool = False) -> torch.Tensor:
    if tok is None:
        return torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long)
    if getattr(tok, "chat_template", None):
        msgs = [{"role": "user", "content": prompt}]
        try:
            text = tok.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=thinking,
            )
        except TypeError:
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return tok(text, return_tensors="pt").input_ids
    return tok(prompt, return_tensors="pt").input_ids


def _benchmark_single_arm(
    model: torch.nn.Module,
    arm: Candidate | None,
    prompt_ids: torch.Tensor,
    oracle_replay: Any,
    *,
    max_new_tokens: int,
    eos_token_id: int | None,
    stop_on_eos: bool,
    warm_repeats: int = 2,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": arm.id if arm else "builtin",
        "label": arm.label if arm else "Built-in",
        "version": arm.version if arm else "",
        "hook_safe": arm.hook_safe if arm else True,
        "setup_seconds": dict(arm.setup_seconds) if arm else {},
    }
    undo = None
    t_patch0 = time.perf_counter()
    try:
        if arm is not None:
            undo = arm.install(model)
        row["patch_seconds"] = round(time.perf_counter() - t_patch0, 6)

        first = cuda_candidates.replay_plain(
            model,
            prompt_ids,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
            stop_on_eos=stop_on_eos,
        )
        row["first_replay"] = {"seconds": round(first.seconds, 6), **first.metrics}

        samples = []
        for _ in range(warm_repeats):
            rep = cuda_candidates.replay_plain(
                model,
                prompt_ids,
                max_new_tokens=max_new_tokens,
                eos_token_id=eos_token_id,
                stop_on_eos=stop_on_eos,
            )
            samples.append(rep)

        med = sorted(samples, key=lambda r: r.seconds)[len(samples) // 2]
        if oracle_replay is not None:
            out_obs = compare_outputs(oracle_replay.outputs, med.outputs)
            out_ok, out_reason = admit(out_obs, STANDARD)
            tok_ok = bool(
                oracle_replay.tokens.numel() == med.tokens.numel()
                and torch.equal(oracle_replay.tokens, med.tokens)
            )
            row["oracle_parity"] = {
                "admitted": bool(out_ok and tok_ok),
                "tuner_alpha8_ok": out_ok,
                "tuner_reason": out_reason,
                "tuner_ratio": round(out_obs.ratio, 4) if out_obs.ratio is not None else None,
                "greedy_tokens_equal": tok_ok,
                "greedy_match_prefix": int(
                    sum(1 for a, b in zip(oracle_replay.tokens.tolist(), med.tokens.tolist()) if a == b)
                ),
            }
        else:
            row["oracle_replay"] = first
        row["steady_median"] = {"seconds": round(med.seconds, 6), **med.metrics}

        if arm is not None:
            undo()
            undo = None
            hook_ok, hook_info = cuda_candidates.verify_hooks_under_arm(model, arm, prompt_ids[:, : min(8, prompt_ids.shape[1])])
            row["hooks_verified"] = {"ok": hook_ok, **hook_info}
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
    return row


def run_dry_run_suite() -> dict[str, Any]:
    from transformers import Qwen3Config, Qwen3ForCausalLM

    cfg = Qwen3Config(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=256,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    prompt_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long)
    env = cuda_candidates.cuda_environment(model)
    arms = [
        Candidate(
            id="attn_eager_check",
            label="Eager Attention",
            version="dry-run",
            install=cuda_candidates._make_attn_installer("eager"),
            hook_safe=True,
        ),
    ]
    builtin_row = _benchmark_single_arm(
        model, None, prompt_ids, None, max_new_tokens=16, eos_token_id=None, stop_on_eos=False, warm_repeats=2
    )
    oracle_replay = builtin_row.pop("oracle_replay")
    arm_rows = [
        _benchmark_single_arm(
            model, arm, prompt_ids, oracle_replay, max_new_tokens=16, eos_token_id=None, stop_on_eos=False, warm_repeats=2
        )
        for arm in arms
    ]
    with tempfile.TemporaryDirectory() as td:
        key = cuda_candidates.build_cuda_model_key(model, repo="dry-run/tiny-qwen3", dtype="float32")
        choice = choose(model, key, arms, [cuda_candidates.build_plain_case(prompt_ids, max_new_tokens=8)],
                        cache_dir=Path(td), repeats=2)
        undo = activate(model, choice, arms)
        undo()
    return {
        "mode": "dry_run_cpu",
        "env": env,
        "models": [{"repo": "dry-run/tiny-qwen3", "arms": [builtin_row, *arm_rows], "chooser": choice}],
    }


def _cuda_speculative_run(model, tok, draft_repo, prompt_ids, oracle_tokens, *, max_new_tokens=512, eos_id=None):
    pass  # Executed remotely inside `_remote_benchmark_snippet`.


def eval_prompt_suite():
    return [BISTRO_SHORT_PROMPT, BISTRO_CODE_PROMPT]


def _remote_benchmark_snippet(args: argparse.Namespace) -> str:
    payload = {
        "bundle_dir": "/content/bistro-h1-bench",
        "default_model": args.default_model,
        "main_model": args.main_model,
        "draft_model": args.draft_model,
        "hybrid_model": args.hybrid_model,
        "max_new_tokens": args.max_new_tokens,
        "chooser_tokens": args.chooser_tokens,
    }
    return f"""
import gc, json, os, sys, time, importlib.metadata
from pathlib import Path
import torch

ROOT = {json.dumps(payload['bundle_dir'])}
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.environ.setdefault("BISTRO_SETTINGS_DIR", ROOT + "/settings")
Path(os.environ["BISTRO_SETTINGS_DIR"]).mkdir(parents=True, exist_ok=True)

from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils.import_utils import KERNELS_MIN_VERSION, KERNELS_MAX_VERSION, is_kernels_available
from bistro_local import cuda_candidates, remote_env
from bistro_local.kernel_chooser import Candidate, activate, choose
from bistro_local.tuner import STANDARD, admit, compare_outputs

REPORT = {{"cuda_device": torch.cuda.get_device_name(0), "versions": {{}}, "install": {{}}, "models": []}}

# 1. Lazy CUDA-only install of `kernels` & `helion` with timing
install_logs = []
t_inst0 = time.perf_counter()
reqs = remote_env.inference_requirements({{"backend": "torch-cuda", "kv": {{"format": "full"}}}})
remote_env.install(reqs, report=lambda msg: install_logs.append(msg))
REPORT["install"] = {{
    "seconds": round(time.perf_counter() - t_inst0, 3),
    "requirements": reqs,
    "logs": install_logs,
    "is_kernels_available": bool(is_kernels_available()),
    "transformers_kernels_bounds": [str(KERNELS_MIN_VERSION), str(KERNELS_MAX_VERSION)],
}}

SHORT_PROMPT = {json.dumps(BISTRO_SHORT_PROMPT)}
CODE_PROMPT = {json.dumps(BISTRO_CODE_PROMPT)}

def format_prompt(tok, text):
    if getattr(tok, "chat_template", None):
        msgs = [{{"role": "user", "content": text}}]
        try:
            rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return tok(rendered, return_tensors="pt").input_ids
    return tok(text, return_tensors="pt").input_ids

def run_plain_arm(model, arm, prompt_ids, oracle_replay, max_new_tokens, warm_repeats=2):
    row = {{
        "id": arm.id if arm else "builtin",
        "label": arm.label if arm else "Built-in",
        "version": arm.version if arm else "",
        "setup_seconds": dict(arm.setup_seconds) if arm else {{}},
    }}
    undo = None
    t0 = time.perf_counter()
    try:
        if arm is not None:
            undo = arm.install(model)
        row["patch_seconds"] = round(time.perf_counter() - t0, 6)
        first = cuda_candidates.replay_plain(model, prompt_ids, max_new_tokens=max_new_tokens, stop_on_eos=False)
        row["first_replay"] = {{"seconds": round(first.seconds, 6), **first.metrics}}
        samples = []
        for _ in range(warm_repeats):
            samples.append(cuda_candidates.replay_plain(model, prompt_ids, max_new_tokens=max_new_tokens, stop_on_eos=False))
        med = sorted(samples, key=lambda r: r.seconds)[len(samples) // 2]
        if oracle_replay is not None:
            obs = compare_outputs(oracle_replay.outputs, med.outputs)
            ok, reason = admit(obs, STANDARD)
            tok_ok = bool(oracle_replay.tokens.numel() == med.tokens.numel() and torch.equal(oracle_replay.tokens, med.tokens))
            row["oracle_parity"] = {{
                "admitted": bool(ok and tok_ok),
                "tuner_alpha8_ok": ok,
                "tuner_reason": reason,
                "tuner_ratio": round(obs.ratio, 4) if obs.ratio is not None else None,
                "greedy_tokens_equal": tok_ok,
                "match_prefix": int(sum(1 for a, b in zip(oracle_replay.tokens.tolist(), med.tokens.tolist()) if a == b)),
            }}
        else:
            row["_oracle"] = med
        row["steady_median"] = {{"seconds": round(med.seconds, 6), **med.metrics}}
        if arm is not None:
            undo()
            undo = None
            h_ok, h_info = cuda_candidates.verify_hooks_under_arm(model, arm, prompt_ids[:, :min(16, prompt_ids.shape[1])])
            row["hooks_verified"] = {{"ok": h_ok, **h_info}}
        row["status"] = "ok"
    except Exception as exc:
        row["status"] = "error"
        row["error"] = f"{{type(exc).__name__}}: {{exc}}"
    finally:
        if undo is not None:
            try:
                undo()
            except Exception:
                pass
    return row

def eval_model(repo_id, draft_repo=""):
    entry = {{"repo": repo_id, "draft_repo": draft_repo, "arms": [], "speculative_arms": [], "chooser": None}}
    t_load0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(repo_id)
    model = AutoModelForCausalLM.from_pretrained(repo_id, dtype=torch.bfloat16, device_map="cuda").eval()
    torch.cuda.synchronize()
    entry["load_seconds"] = round(time.perf_counter() - t_load0, 3)
    entry["env"] = cuda_candidates.cuda_environment(model)
    p_short = format_prompt(tok, SHORT_PROMPT)
    p_code = format_prompt(tok, CODE_PROMPT)
    entry["prompt_tokens"] = int(p_short.shape[1])
    entry["code_prompt_tokens"] = int(p_code.shape[1])

    builtin_row = run_plain_arm(model, None, p_short, None, {args.max_new_tokens}, warm_repeats=2)
    oracle_replay = builtin_row.pop("_oracle", None)
    entry["arms"].append(builtin_row)
    builtin_code = run_plain_arm(model, None, p_code, None, min(128, {args.max_new_tokens}), warm_repeats=1)
    builtin_code.pop("_oracle", None)
    entry["code_prompt_builtin"] = builtin_code

    arms = cuda_candidates.build_cuda_candidates(
        model,
        cache_len=max(1024, int(p_short.shape[1]) + {args.max_new_tokens} + 16),
        helion_effort="quick",
    )
    eager_arm = Candidate("attn_eager", "Eager Attention", "torch-eager", cuda_candidates._make_attn_installer("eager"), hook_safe=True)
    for arm in [eager_arm, *arms]:
        entry["arms"].append(run_plain_arm(model, arm, p_short, oracle_replay, {args.max_new_tokens}, warm_repeats=2))

    # Speculative decoding (DFlash2) across every arm using fixed `bistro.speculative` directly
    if draft_repo:
        try:
            from bistro.speculative import BlockDrafter, SpecStats, block_generate

            t_d0 = time.perf_counter()
            dev = next(model.parameters()).device
            drafter = BlockDrafter(draft_repo, model, None)
            torch.cuda.synchronize()
            draft_load_s = round(time.perf_counter() - t_d0, 3)

            def _run_spec(arm_obj):
                s_row = {{
                    "id": arm_obj.id if arm_obj else "builtin",
                    "label": arm_obj.label if arm_obj else "Built-in",
                    "draft_load_seconds": draft_load_s,
                }}
                undo = None
                try:
                    if arm_obj is not None:
                        undo = activate(model, {{"winner": arm_obj.id, "version": arm_obj.version}}, [arm_obj])
                    base_kw = {{
                        "input_ids": p_short.to(dev),
                        "attention_mask": torch.ones_like(p_short, device=dev),
                        "max_new_tokens": {args.max_new_tokens},
                        "do_sample": False,
                        "pad_token_id": tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
                    }}
                    class _MemStream:
                        def __init__(self):
                            self.chunks = []
                        def put(self, val):
                            self.chunks.append(val.reshape(-1).detach().to("cpu"))
                        def end(self):
                            pass

                    runs = []
                    for _ in range(3):
                        torch.cuda.reset_peak_memory_stats(dev)
                        stats = SpecStats()
                        stream = _MemStream()
                        kw = {{**base_kw, "streamer": stream}}
                        torch.cuda.synchronize(dev)
                        t_s0 = time.perf_counter()
                        block_generate(model, drafter, kw, stats)
                        torch.cuda.synchronize(dev)
                        dt_s = time.perf_counter() - t_s0
                        gen_ids = torch.cat(stream.chunks[1:], dim=0) if len(stream.chunks) > 1 else torch.empty((0,), dtype=torch.long)
                        runs.append({{
                            "seconds": round(dt_s, 6),
                            "generated_tokens": int(gen_ids.numel()),
                            "tok_s": round(int(gen_ids.numel()) / max(1e-9, dt_s), 2),
                            "acceptance_line": stats.line(),
                            "passes": stats.passes,
                            "steps": stats.steps,
                            "accepted_tokens": stats.accepted,
                            "peak_alloc_bytes": int(torch.cuda.max_memory_allocated(dev)),
                            "_tokens": gen_ids,
                        }})
                    first_s, warm_s = runs[0], sorted(runs[1:], key=lambda x: x["seconds"])[0]
                    gt = warm_s.pop("_tokens")
                    first_s.pop("_tokens", None)
                    for r in runs:
                        r.pop("_tokens", None)
                    prefix_eq = int(sum(1 for a, b in zip(oracle_replay.tokens.tolist(), gt.tolist()) if a == b)) if oracle_replay else 0
                    s_row["first"] = first_s
                    s_row["steady"] = warm_s
                    s_row["greedy_match_plain_prefix"] = prefix_eq
                    s_row["greedy_exact_vs_plain"] = bool(
                        oracle_replay is not None and gt.numel() == oracle_replay.tokens.numel() and torch.equal(gt, oracle_replay.tokens)
                    )
                    s_row["status"] = "ok"
                except Exception as exc:
                    s_row["status"] = "error"
                    s_row["error"] = f"{{type(exc).__name__}}: {{exc}}"
                finally:
                    if undo is not None:
                        try:
                            undo()
                        except Exception:
                            pass
                return s_row

            for a_obj in [None, *arms]:
                entry["speculative_arms"].append(_run_spec(a_obj))
        except Exception as exc:
            entry["speculative_error"] = f"{{type(exc).__name__}}: {{exc}}"

    # Run kernel_chooser + cache check on concise 64-token case
    key = cuda_candidates.build_cuda_model_key(model, repo=repo_id, dtype="bfloat16")
    c_case = cuda_candidates.build_plain_case(p_short, max_new_tokens={args.chooser_tokens})
    t_c0 = time.perf_counter()
    choice1 = choose(model, key, arms, [c_case], cache_dir=Path(ROOT) / "chooser-cache", repeats=3)
    t_c1 = time.perf_counter() - t_c0
    choice2 = choose(model, key, arms, [c_case], cache_dir=Path(ROOT) / "chooser-cache", repeats=3)
    entry["chooser"] = {{
        "winner": choice1["winner"],
        "label": choice1["label"],
        "cached_first": choice1["cached"],
        "cached_second": choice2["cached"],
        "choose_seconds": round(t_c1, 3),
        "rows": choice1["rows"],
    }}

    # Also test `AutoModelForCausalLM.from_pretrained(..., use_kernels=True)` directly if kernels available
    if is_kernels_available():
        try:
            t_uk0 = time.perf_counter()
            del model
            gc.collect()
            torch.cuda.empty_cache()
            m_uk = AutoModelForCausalLM.from_pretrained(repo_id, dtype=torch.bfloat16, device_map="cuda", use_kernels=True).eval()
            torch.cuda.synchronize()
            uk_load_s = time.perf_counter() - t_uk0
            uk_row = run_plain_arm(m_uk, None, p_short, oracle_replay, {args.max_new_tokens}, warm_repeats=2)
            uk_row["id"] = "from_pretrained_use_kernels"
            uk_row["label"] = "from_pretrained(use_kernels=True)"
            uk_row["load_seconds"] = round(uk_load_s, 3)
            uk_row.pop("_oracle", None)
            entry["arms"].append(uk_row)
            del m_uk
        except Exception as exc:
            entry["use_kernels_error"] = f"{{type(exc).__name__}}: {{exc}}"
    else:
        del model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return entry

models_to_run = [({json.dumps(args.default_model)}, ""), ({json.dumps(args.main_model)}, {json.dumps(args.draft_model)})]
if {json.dumps(args.hybrid_model)}:
    models_to_run.append(({json.dumps(args.hybrid_model)}, ""))

for repo_id, d_repo in models_to_run:
    try:
        REPORT["models"].append(eval_model(repo_id, d_repo))
    except Exception as exc:
        REPORT["models"].append({{"repo": repo_id, "error": f"{{type(exc).__name__}}: {{exc}}"}})

print("H1_L4_REPORT_BEGIN")
print(json.dumps(REPORT))
print("H1_L4_REPORT_END")
"""


def run_colab_l4_suite(args: argparse.Namespace) -> dict[str, Any]:
    from bistro_local import compute_remote
    from bistro_local.engine import remote_runtime

    compute_remote.caps({
        "max_usd": 2.0,
        "max_minutes": 30,
        "colab_max_units": 5.0,
        "colab_usd_per_unit": 0.1,
    })
    connect = compute_remote.connect("colab")
    offer = next((o["id"] for o in connect["offers"] if o["id"] == "colab:L4"), None)
    if not offer:
        raise RuntimeError(f"colab:L4 offer unavailable: {connect['offers']}")
    quote = compute_remote.quote({"target": offer, "minutes": 30})
    started = compute_remote.start({
        "target": offer,
        "minutes": 30,
        "reserved_usd": quote["reserved_usd"],
        "dry_run": False,
    })
    session = started["sessions"][0]
    sid = session["id"]
    deadline = time.time() + 28 * 60
    while session["state"] == "starting" and time.time() < deadline:
        time.sleep(2.0)
        session = next(s for s in compute_remote.snapshot(publish=False)["sessions"] if s["id"] == sid)
    if session["state"] != "ready":
        compute_remote.stop(sid)
        raise RuntimeError(f"Colab L4 failed to reach ready state: {session}")

    transport = remote_runtime.Transport(session)
    try:
        transport.boot(stop=None)
        bundle_tgz = Path(tempfile.gettempdir()) / f"bistro-h1-{sid}.tar.gz"
        remote_runtime._bundle(bundle_tgz)
        transport.upload(bundle_tgz, "/content/bistro-h1-bench.tar.gz")
        transport.execute(
            "import tarfile, pathlib; "
            "dest = pathlib.Path('/content/bistro-h1-bench'); dest.mkdir(parents=True, exist_ok=True); "
            "tarfile.open('/content/bistro-h1-bench.tar.gz', 'r:gz').extractall(dest, filter='data')",
            timeout=60,
        )
        out = transport.execute(_remote_benchmark_snippet(args), timeout=25 * 60)
        begin = out.index("H1_L4_REPORT_BEGIN") + len("H1_L4_REPORT_BEGIN")
        end = out.index("H1_L4_REPORT_END")
        return json.loads(out[begin:end].strip())
    finally:
        transport.disconnect()


def main() -> None:
    p = argparse.ArgumentParser(description="Colab L4 CUDA kernel & speculative benchmark harness.")
    p.add_argument("--dry-run", action="store_true", help="Run host-side CPU tiny verification with zero Colab spend.")
    p.add_argument("--default-model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    p.add_argument("--main-model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--draft-model", default="rasyosef/Qwen3-1.7B-DFlash2")
    p.add_argument("--hybrid-model", default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--chooser-tokens", type=int, default=64)
    p.add_argument("--out", default="")
    args = p.parse_args()

    result = run_dry_run_suite() if args.dry_run else run_colab_l4_suite(args)
    rendered = json.dumps(result, indent=2)
    if args.out:
        Path(args.out).write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
