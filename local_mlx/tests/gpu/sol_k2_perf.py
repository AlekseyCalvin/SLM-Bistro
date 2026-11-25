#!/usr/bin/env python3
"""Probe machine facts or replay Metal attention and gated RMSNorm under K2."""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import sys
import time
import traceback
from contextlib import nullcontext
from pathlib import Path
from statistics import median

APP = Path(__file__).resolve().parents[2]
ARMS = ("builtin", "torch-gated-rms", "helion-gated-rms", "hub-gated-rms")
EDGES = ("prefill_begin", "prefill_end", "decode_begin", "decode_end")


def _configure(root):
    sys.path[:0] = [str(APP), str(root / "overlay"), str(APP.parent)]
    for key, relative in {
        "HF_HOME": "hf", "HF_HUB_CACHE": "hf/hub", "HF_XET_CACHE": "hf/xet",
        "BISTRO_SETTINGS_DIR": "k2/settings", "BISTRO_FAST_DIR": "k2/fast",
        "BISTRO_LOCAL_ROOT": "k2/local", "BISTRO_WORK_DIR": "k2/work",
        "TORCHINDUCTOR_CACHE_DIR": "k2/inductor", "HELION_CACHE_DIR": "k2/helion",
        "XDG_CACHE_HOME": "k2/cache", "TMPDIR": "k2/tmp",
    }.items():
        path = root / relative
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HELION_BACKEND="metal",
                      BISTRO_PERF_MPS_EVENTS="0", PYTORCH_ENABLE_MPS_FALLBACK="0", BISTRO_UMFA="0")


def _machine(root, backend):
    from bistro_local.perf import machine

    storage = root / "k2" / "settings"
    facts = machine.probe(backend, storage, refresh=True)
    cached = machine.load(backend, storage)
    matched = cached["cached"] and all(facts[k] == cached[k] for k in ("rates", "topology", "versions"))
    required = {"memory_Bps", "page_cache_Bps"} if backend == "cpu" else set(machine.RATE_KEYS)
    missing = sorted(key for key in required if not facts["rates"].get(key))
    matmul = facts["rates"]["matmul_Fps"]
    missing.extend(key for key, value in matmul.items() if not value)
    unresolved = sorted(key for key, row in (facts["rates"] | matmul).items()
                        if row and row.get("status") in ("unresolved", "budget_expired"))
    graph = facts["topology"]
    if backend in ("mps", "mlx"):
        executor = graph["executors"][backend]
        memory = graph["paths"]["executor-memory"]["store"]
        if "unified" in executor:
            assert executor["registry_id"] > 0 and executor["recommended_working_set_bytes"] > 0
            assert (memory == "host-ram") == executor["unified"]
        else:
            assert memory is None
            missing.append("topology")
    if backend == "mps":
        state = facts["candidates"]["umfa"]
        assert state["state"] and not state["loaded"], "The machine probe must only inspect the UMFA build"
    return {"status": "measured" if matched and not missing and not unresolved else "partial",
            "facts": facts, "missing": missing, "unresolved": unresolved, "cache_replay_matches": matched}


def _validate_window(window):
    attributed = sum(value["measured_s_per_token"] or 0. for value in window["terms"].values())
    accounted = attributed + window["unattributed_s_per_token"]
    if not math.isclose(accounted, window["wall_s_per_token"], rel_tol=1e-8, abs_tol=1e-9):
        raise AssertionError("Exclusive work plus unattributed time must equal wall time")
    if window["wall_floor_s_per_token"] is not None:
        gap = window["wall_s_per_token"] - window["wall_floor_s_per_token"]
        assert math.isclose(gap, window["wall_gap_s_per_token"], abs_tol=1e-12)


def _chooser(root):
    from sol_k1_metal import _engine_integration

    report = _engine_integration(root, "chooser")
    decision = report["decision"]
    base = next((arm for arm in decision["rows"] if arm["id"] == "builtin"), None)
    issues = []
    if not base or not decision.get("machine", {}).get("cached"):
        issues.append("Expected the MPS machine probe cache")
    missing = {"torch-gated-rms", "helion-gated-rms", "hub-gated-rms"} - {arm["id"] for arm in decision["rows"]}
    if missing:
        issues.append("Missing arms: " + ", ".join(sorted(missing)))
    for arm in decision["rows"]:
        for label, row in arm["cases"].items():
            if arm["id"] != "builtin" and (arm.get("outcome") == "failed" or not arm.get("outcome")):
                issues.append(f"{arm['id']} {label}: {arm.get('reason') or 'No measurement outcome'}")
            if arm.get("outcome") == "kept":
                ci = row["gain_interval"]
                assert ci["decision"] == "above", "A winning arm needs a paired gain above parity"
            for sample in row["samples"]:
                perf = sample["performance"]
                assert set(perf) == {"prefill", "decode"}
                assert perf["decode"]["tokens"] == 15 and perf["prefill"]["counts"]["target_passes"] == 1
                rates = decision["machine"]["rates"]
                mem = rates.get("memory_Bps")
                traffic = perf["decode"]["terms"]["bytes"]["bound_s_per_token"]
                if mem and mem.get("status", "resolved") == "resolved":
                    assert traffic is not None and traffic > 0
                else:
                    assert traffic is None
                for window in perf.values():
                    fence = rates.get("fence_s")
                    sync = window["terms"]["syncs"]["bound_s_per_token"]
                    if fence and fence.get("status", "resolved") == "resolved":
                        assert math.isclose(sync * window["tokens"], fence["value"], rel_tol=1e-8)
                    else:
                        assert sync is None
                    _validate_window(window)
    assert report["held_out_tokens_match"] and report["norm_hook_calls"] == 16
    if issues:
        report.update(status="partial", issues=issues)
    return report


def _attention(device="mps"):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    from bistro_local import attention
    from bistro_local.perf.measurement import Measurement
    from bistro_local.tuner import STANDARD, admit, compare_outputs

    torch.manual_seed(16)
    cfg = LlamaConfig(vocab_size=256, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=768,
                      pad_token_id=0, eos_token_id=None, bos_token_id=1)
    cfg._attn_implementation = "eager"
    attention.register()
    model = LlamaForCausalLM(cfg).to(device=device, dtype=torch.float16).eval()
    # Fresh v1 evidence for the cold sample. Use a dedicated key in the
    # scratch settings and keep the cache for the immediate reread.
    key = "fixture/k2-attention-native"
    from bistro_local import statefiles
    path = attention._cache_file()
    statefiles.update(path, lambda rows: {k: v for k, v in (rows or {}).items() if not k.startswith(key + "|")})
    old_tuner = os.environ.pop("BISTRO_TUNER", None)
    try:
        chosen = attention.tune(model, key=key)
        receipt = model._bistro_attention_perf
        cached = attention.tune(model, key=key)
    finally:
        if old_tuner is not None:
            os.environ["BISTRO_TUNER"] = old_tuner
    assert receipt and "Short prefill" in receipt["windows"], chosen
    assert cached["why"] == "cached measurement" and cached["chose"] == chosen["chose"]
    assert receipt == model._bistro_attention_perf
    for window in receipt["windows"].values():
        _validate_window(window["before"])
        _validate_window(window["after"])
    n = chosen["long_tokens"]
    dev = next(model.parameters()).device
    ids, _, _ = attention._probe(model, None, dev)
    reference, candidate = chosen["was"], attention.NAME
    arms = [reference, candidate]
    prompt = ids[:1].repeat(1, n // ids.shape[1] + 1)[:, :n]

    def replay(_):
        with torch.inference_mode():
            logits = attention._logits(model(prompt, **attention._long_kwargs(model)))
            tokens = model.generate(ids[:1, :32], max_new_tokens=8, min_new_tokens=8, do_sample=False)
            return logits, tokens

    outputs = attention._family(model, arms, replay)
    logits, tokens = outputs[reference]
    alternate, predicted = outputs[candidate]
    observation = compare_outputs(logits, alternate, governing_dtype=logits.dtype)
    admitted, reason = admit(observation, STANDARD)
    exact = torch.equal(tokens, predicted)
    oracle = {"observation": observation.to_dict(), "admitted": admitted and exact,
              "exact_greedy": exact, "numeric_verdict": reason,
              "reference_tokens": tokens[0, 32:].tolist(), "candidate_tokens": predicted[0, 32:].tolist()}
    result = {"choice": chosen, "cache": cached, "performance": receipt,
              "warm_long_arms": arms, "oracle": oracle}
    if not oracle["admitted"]:
        return dict(result, status="contract_violated")
    sample = lambda _: attention._timed_long(model, dev, ids, n)
    policy = Measurement()
    pairs, gains = [], []
    deadline = time.perf_counter() + policy.budget_s
    for repeat in range(policy.looks[-1]):
        if time.perf_counter() >= deadline:
            break
        order = arms[::-1] if repeat % 2 else arms
        attention._family(model, order, sample)
        pair = attention._family(model, order, sample)
        pairs.append(pair)
        gains.append(pair[reference][0] / pair[candidate][0])
        if repeat + 1 in policy.looks and policy.interval(gains)["decision"] != "open":
            break
    return dict(result, status="measured", warm_long_interleaved=pairs,
                warm_long_paired_gain=median(gains) if gains else None,
                warm_long_gain_interval=policy.interval(gains))


def _dispatch_runtime():
    expected = APP / ".venv"
    if Path(sys.prefix).resolve() != expected.resolve():
        raise RuntimeError(f"Capture started with {sys.executable} at {sys.prefix}. Expected {expected}.")
    import bistro
    bistro.prepare_torchvision()
    import torch
    import transformers

    packages = {lib.__name__: {"version": lib.__version__, "path": lib.__file__} for lib in (torch, transformers)}
    for package, row in packages.items():
        if not Path(row["path"]).resolve().is_relative_to(expected.resolve()):
            raise RuntimeError(f"Capture imported {package} outside the Bistro environment: {row['path']}")
    return packages


def _dispatch_preflight():
    packages = _dispatch_runtime()
    import torch
    from sol_k1_metal import _hybrid_fixture
    from bistro_local.kernels import helion_metal, metal_candidates
    import kernels

    bundle, _, _, _ = _hybrid_fixture("cpu")
    cases = {}
    for name, inputs in metal_candidates._replay_inputs(bundle.tokenizer, bundle._engine_context, device="cpu"):
        with torch.inference_mode():
            output = bundle.model(inputs, use_cache=True, logits_to_keep=1)
        if tuple(output.logits.shape) != (1, 1, 256) or not bool(output.logits.isfinite().all()):
            raise AssertionError(f"CPU preflight forward failed for {name}")
        cases[name] = list(output.logits.shape)
    return {"status": "measured", "packages": packages, "cases": cases, "device": "cpu",
            "optional_modules": {"helion": str(Path(helion_metal.helion.__file__)), "kernels": str(Path(kernels.__file__))}}


def _dispatch(arm_id):
    """A separate Instruments capture for one arm. This run has profiler tax."""
    packages = _dispatch_runtime()
    import torch
    from sol_k1_metal import _hybrid_fixture
    from bistro_local.kernel_chooser import _compare, _trial, Case
    from bistro_local.kernels import metal_candidates
    from bistro_local.perf import trace

    bundle, cache, _, _ = _hybrid_fixture()
    model, settings = bundle.model, cache.describe()
    inputs = dict(metal_candidates._replay_inputs(bundle.tokenizer, bundle._engine_context))
    labels = {name: [f"bistro_k2_{name.replace('-', '_')}_{edge}" for edge in EDGES] for name in inputs}
    shader = torch.mps.compile_shader("\n".join(
        f"kernel void {label}(device uint* out [[buffer(0)]]) {{ out[0] = {index}u; }}"
        for names in labels.values() for index, label in enumerate(names)
    ))
    stamp = torch.empty(1, device="mps", dtype=torch.int32)
    kernels = {name: [getattr(shader, label) for label in names] for name, names in labels.items()}
    arm = None
    if arm_id != "builtin":
        arms = metal_candidates._candidates(metal_candidates._gated_layers(model))
        arm = next((a for a in arms if a.id == arm_id), None)
        if arm is None:
            raise RuntimeError(f"The cached candidate {arm_id} is unavailable")
    cases = {}
    for name, ids in inputs.items():
        def replay(candidate, *, events=False, marker=None):
            return metal_candidates._run(candidate, bundle, settings, ids, None, events=events, trace_marker=marker)

        expected = replay(model)
        edges = {}

        def marker(index):
            label = labels[name][index]
            edges[label] = time.time_ns()
            kernels[name][index](stamp, threads=1)

        with _trial(model, arm, {}):
            replay(model)
            warm = replay(model)
            with torch.mps.profiler.profile(mode="interval,event", wait_until_completed=False):
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as host:
                    sample = replay(model, events=True, marker=marker)
            ops = {event.key: event.count for event in host.key_averages() if event.key.startswith("aten::")}
        oracle = _compare(expected, sample, Case(name, replay), arm)
        cases[name] = {"oracle": oracle, "trace": [trace(row) for row in sample.trace],
                       "unprofiled_s": warm.seconds, "profiled_s": sample.seconds, "host_operator_counts": ops,
                       "marker_kernels": labels[name], "marker_host_epoch_ns": edges}
    return {"status": "measured", "arm": arm_id, "pid": os.getpid(), "packages": packages, "cases": cases,
            "source": ("Named Metal phase markers bound the diagnostic captures. Exclude the markers when counting "
                       "dispatches. Torch MPS event spans and host ATen counts are diagnostics.")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--suite", choices=("cpu", "mps", "mlx", "trace", "dispatch", "dispatch-preflight"),
                        required=True)
    parser.add_argument("--arm", choices=ARMS, default="builtin")
    parser.add_argument("--kernels-site", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    _configure(args.root.resolve())
    if args.kernels_site:
        sys.path.insert(0, str(args.kernels_site.resolve()))
        from importlib.metadata import version
        from transformers.utils import is_kernels_available
        assert version("kernels") == "0.17.2" and is_kernels_available()
    rows = {}
    if args.suite == "trace":
        tasks = (("qwen3.5", lambda: _chooser(args.root)), ("attention", _attention))
    elif args.suite == "dispatch":
        tasks = ((args.arm, lambda: _dispatch(args.arm)),)
    elif args.suite == "dispatch-preflight":
        tasks = (("runtime", _dispatch_preflight),)
    else:
        tasks = ((args.suite, lambda: _machine(args.root, args.suite)),)
    guard = nullcontext() if args.suite in ("cpu", "dispatch-preflight") else Path("/tmp/bistro-gpu.lock").open("a")
    with guard as lock:
        if lock is not None:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        for name, run in tasks:
            try:
                rows[name] = run()
            except Exception as exc:
                rows[name] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}",
                              "traceback": traceback.format_exc()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    runtime = {"executable": sys.executable, "prefix": sys.prefix, "version": sys.version.split()[0], "pid": os.getpid()}
    args.out.write_text(json.dumps({"suite": args.suite, "results": rows, "python": runtime},
                                   indent=2, allow_nan=False) + "\n")
    print(f"K2 {args.suite} · " + " · ".join(f"{name} {row['status']}" for name, row in rows.items()))
    print(args.out)
    return int(any(row["status"] == "failed" for row in rows.values()))


if __name__ == "__main__":
    raise SystemExit(main())
