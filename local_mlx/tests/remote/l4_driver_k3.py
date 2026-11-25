"""Replay the first greedy compile departure on a capped Colab L4.

The host takes the lease of one already-provisioned Bistro session. Each
compile arm runs in a fresh child with isolated Inductor and Triton caches.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from l4_driver_h2 import SHORT_PROMPT, _bootstrap_paths, bf16_tie_analysis, format_prompt


REPO = "Qwen/Qwen3-1.7B"
MODES = {"compile_static": True, "compile_default": False}
NEW_TOKENS = 128


def _eager_logits(model, ids, prefix):
    """Follow the replay's dynamic-cache path with the candidate's exact history."""
    import torch
    from bistro_local.cuda_candidates import _build_cache_for_replay

    ids = ids.to(next(model.parameters()).device)
    cache, static = _build_cache_for_replay(model, ids.shape[-1] + len(prefix) + 1)
    if static:
        raise ValueError("Eager replay requires the original dynamic cache")
    with torch.inference_mode():
        out = model(input_ids=ids, past_key_values=cache, use_cache=True,
                    cache_position=torch.arange(ids.shape[-1], device=ids.device))
        for token in prefix:
            out = model(input_ids=ids.new_tensor([[token]]), past_key_values=cache, use_cache=True)
        step = out.logits[0, -1].cpu()
        full_ids = torch.cat((ids, ids.new_tensor([prefix])), dim=-1)
        full = model(input_ids=full_ids, use_cache=False).logits[0, -1].cpu()
    return step, full


def _verdict(logits, plain_id, compiled_id):
    import torch

    if logits.dtype != torch.bfloat16 or not torch.isfinite(logits).all() or int(logits.argmax()) != plain_id:
        return "eager_replay_disagrees"
    top = logits[plain_id]
    runner_up = logits.topk(2).values[-1]
    ulp_down = top.float() - torch.nextafter(top, top.new_tensor(float("-inf"))).float()
    gap = top.float() - logits[compiled_id].float()
    return "tie_at_bf16_resolution" if logits[compiled_id] >= runner_up and gap <= ulp_down else "not_a_tie"


def departure(model, ids, tokenizer, eager, compiled):
    if len(eager) != len(compiled):
        raise ValueError("Both arms must generate the same fixed token count")
    first = next((i for i, (a, b) in enumerate(zip(eager, compiled)) if a != b), None)
    if first is None:
        return {"exact": True, "exact_prefix": len(eager)}
    prefix = compiled[:first]
    step, full = _eager_logits(model, ids, prefix)
    plain, candidate = eager[first], compiled[first]
    return {
        "exact": False, "exact_prefix": first, "departure_index_zero_based": first, "accepted_ids": prefix,
        "verdict": _verdict(step, plain, candidate),
        "eager_cached": bf16_tie_analysis(step, tokenizer, plain, candidate),
        "eager_full_prefill": bf16_tie_analysis(full, tokenizer, plain, candidate),
    }


def _arm(mode, revision):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from bistro_local import cuda_candidates as cuda

    if "L4" not in torch.cuda.get_device_name() or torch.cuda.get_device_capability() != (8, 9):
        raise ValueError("This replay requires an NVIDIA L4")
    tok = AutoTokenizer.from_pretrained(REPO, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(REPO, revision=revision, dtype=torch.bfloat16,
                                                device_map="cuda").eval()
    ids = format_prompt(tok, SHORT_PROMPT)
    replay = lambda: cuda.replay_plain(model, ids, max_new_tokens=NEW_TOKENS, stop_on_eos=False)
    eager = replay()
    install = cuda._make_compile_installer({}, mode="default", use_static_cache=MODES[mode], cache_len=1024)
    undo = install(model)
    try:
        first, *warm = [replay() for _ in range(4)]
    finally:
        undo()
    reference = eager.tokens.tolist()
    compared = {}
    reports = []
    for row in [first, *warm]:
        tokens = row.tokens.tolist()
        key = tuple(tokens)
        if key not in compared:
            compared[key] = departure(model, ids, tok, reference, tokens)
        reports.append(compared[key])
    return {
        "revision": cuda.resolved_revision(model), "versions": cuda.cuda_environment(model)["versions"],
        "prompt_tokens": ids.shape[-1], "generated_tokens": NEW_TOKENS,
        "cold_request_s": first.seconds, "eager_decode_tok_s": eager.metrics["decode_tok_s"],
        "steady_decode_tok_s": sorted(row.metrics["decode_tok_s"] for row in warm)[1],
        "greedy": dict(cold=reports[0], steady=reports[1:]),
    }


def _vm(args):
    from huggingface_hub import model_info
    from bistro_local import remote_env

    remote_env.install(remote_env.inference_requirements({"backend": "torch-cuda"}))
    revision = args.revision or model_info(REPO).sha
    if not revision:
        raise RuntimeError("Could not resolve the checkpoint revision")
    report = {"repo": REPO, "revision": revision, "arms": {}}
    for mode in MODES:
        with TemporaryDirectory(prefix=f"k3-{mode}-", dir=args.out.parent) as scratch:
            env = {**os.environ, "TORCHINDUCTOR_CACHE_DIR": str(Path(scratch) / "inductor"),
                   "TRITON_CACHE_DIR": str(Path(scratch) / "triton")}
            try:
                child = subprocess.run([sys.executable, "-B", __file__, "--arm", mode, "--revision", revision],
                                       env=env, text=True, capture_output=True, timeout=600)
                if child.returncode:
                    raise RuntimeError(f"Exit {child.returncode}: {child.stderr[-4000:]}")
                report["arms"][mode] = json.loads(child.stdout.rsplit("K3_ARM ", 1)[1])
            except (IndexError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
                report["arms"][mode] = {"error": str(exc)}
            args.out.write_text(json.dumps(report, indent=2, allow_nan=False))
            row = report["arms"][mode]
            print(mode, row.get("error") or row["greedy"]["steady"][0].get("verdict", "exact"), flush=True)
    return int(any("error" in row for row in report["arms"].values()))


def artifact_facts(path):
    with path.open("rb") as artifact:
        return {"archive_bytes": path.stat().st_size, "sha256": hashlib.file_digest(artifact, "sha256").hexdigest()}


def download_artifact(transport, name, dest, expected):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".k3-download-", dir=dest.parent) as work:
        stage = Path(work) / name
        transport._download_cache(name, stage)
        actual = artifact_facts(stage)
        if actual != {field: expected[field] for field in actual}:
            raise ValueError(f"Transfer verification failed for {name}")
        stage.chmod(0o600)
        stage.replace(dest)


def _host(args):
    import base64
    import threading
    from bistro_local import compute_remote
    from bistro_local.engine.remote_runtime import Transport

    session = compute_remote._get(args.session_id)
    if (session["state"] != "ready" or session["provider"] != "colab"
            or "L4" not in str(session["hardware"].get("gpu"))
            or session["deadline"] - session["started"] > 1800.01
            or not 0 < session["unit_cap"] * session["unit_price"] <= 2):
        raise ValueError("Choose one ready Colab L4 with caps of 30 minutes and USD 2")

    if args.compile_receipt:
        return _compile_receipt(args)
    session = compute_remote.acquire_for_inference(args.session_id)
    transport = None
    stop = threading.Event()
    try:
        transport = Transport(session)
        with compute_remote.colab_activity(transport.session):
            transport.boot(stop)
            driver = Path(__file__)
            files = [driver, driver.with_name("l4_driver_h2.py")]
            options = ["--vm", "--out", "k3.json", "--revision", args.revision]
            experiment = None
            if args.gdn:
                import l4_driver_k3_gdn as experiment

                key = experiment.prepare_host(transport, args.revision)
                options.extend(["--gdn", "--artifact-key", key])
            elif args.compile_setup:
                import l4_driver_k3_setup as experiment

                key, uploads = experiment.prepare_host(transport, args, stop)
                options.extend(["--compile-setup", args.compile_setup, "--artifact-key", key])
                if args.compile_setup in ("guards", "chat", "background"):
                    files.append(driver.with_name(f"l4_driver_k3_{args.compile_setup}.py"))
            if experiment is not None:
                files.append(Path(experiment.__file__))
            scripts = {p.name: base64.b64encode(p.read_bytes()).decode() for p in files}
            transport.poll(f"""
import base64, os, subprocess, sys
from pathlib import Path
p = Path({str(transport.root)!r})
for name, source in {scripts!r}.items():
    (p / name).write_bytes(base64.b64decode(source))
if not (p / 'k3-started').exists():
    env = dict(os.environ, PYTHONPATH=str(p), BISTRO_NO_MLX='1',
               BISTRO_SETTINGS_DIR=str(p / 'settings'), BISTRO_LOCAL_ROOT=str(p / 'data'),
               BISTRO_FAST_DIR=str(p / 'fast'), BISTRO_CUDA_COMPILE_ROOT=str(p.parent / 'bistro-cuda-compile'),
               K3_DEADLINE=str({transport.deadline!r}))
    with (p / 'k3.log').open('w') as log:
        subprocess.Popen(['sh', '-c', '"$@"; code=$?; echo "$code" > k3-exit', 'k3',
                          sys.executable, '-B', {driver.name!r}, *{options!r}], cwd=p, env=env,
                         stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    (p / 'k3-started').touch()
""")
            shown = ""
            while True:
                raw = transport.poll(f"""
import json
from pathlib import Path
p = Path({str(transport.root)!r})
exit_file, log, report = (p / name for name in ('k3-exit', 'k3.log', 'k3.json'))
done = exit_file.read_text().strip() if exit_file.is_file() else ''
tail = ''
if log.is_file():
    with log.open('rb') as stream:
        stream.seek(max(0, log.stat().st_size - 1600))
        tail = stream.read().decode(errors='replace')
print('K3_POLL ' + json.dumps(dict(done=done, log=tail, report=report.is_file())))
""")
                row = json.loads(next(line[8:] for line in raw.splitlines() if line.startswith("K3_POLL ")))
                if row["log"] != shown:
                    shown = row["log"]
                    print(shown.rstrip(), flush=True)
                if row["done"]:
                    if row["report"]:
                        transport._download_cache("k3.json", args.out)
                        report = json.loads(args.out.read_text())
                        if args.gdn:
                            experiment.finish_host(transport, report, key)
                        elif args.compile_setup:
                            experiment.finish_host(transport, report, key, uploads, args)
                            report["session_id"] = args.session_id
                        args.out.write_text(json.dumps(report, indent=2, allow_nan=False))
                    elif row["done"] == "0":
                        raise RuntimeError("The L4 driver exited without a receipt")
                    return int(row["done"])
                time.sleep(4)
    finally:
        if transport is None:
            compute_remote.stop(args.session_id)
        else:
            transport.disconnect()


def _check_compile_receipt(receipt, phase="cold"):
    import math

    execution = receipt["execution"]
    measured = execution["compile_measurement"]
    assert receipt["loaded"] and execution["compile"] == "inductor", execution
    assert measured["status"] == "measured" and measured["first_request_kind"] == phase, measured
    assert measured["new_tokens"] == NEW_TOKENS and measured["prompt_tokens"] > 0, measured
    for key in ("first_request_s", "eager_decode_tok_s", "steady_decode_tok_s"):
        assert math.isfinite(measured[key]) and measured[key] > 0, measured
    if alignment := measured.get("alignment"):
        assert alignment["profile"] == "alignment" and type(alignment["aligned"]) is bool, alignment
        if alignment["aligned"]:
            assert all(math.isfinite(alignment[k]) for k in ("kl_mean", "kl_row", "top1_agree")), alignment
    elif measured["greedy_exact"]:
        assert measured["first_departure"] is None, measured
    else:
        departure = measured["first_departure"]
        assert 0 <= departure["index"] < NEW_TOKENS and departure["eager_token"] != departure["compiled_token"], measured
        assert all(math.isfinite(departure[k]) for k in ("eager_score", "compiled_score")), measured
    assert measured["cache_result_allocated_bytes"] > 0, measured
    if phase == "warm":
        assert measured["cache_allocated_bytes"] > 0 and measured["cache_carried"], measured
    else:
        assert measured["cache_allocated_bytes"] == 0 and not measured["cache_carried"], measured
    return measured


def _compile_receipt(args):
    from threading import Event
    from bistro_local.engine.remote_runtime import load
    from bistro_local.engine.rpc import LoadSpec

    spec = LoadSpec(REPO, backend=f"remote:{args.session_id}", revision=args.revision, precision="bf16", context=1024,
                    compile=True, attention="sdpa", kv={"format": "full", "reuse": False, "disk": False})
    bundle = load(spec, Event())
    receipt = bundle.receipt
    try:
        row = _check_compile_receipt(receipt, args.cache_phase)
        print(f"Compile load · {args.cache_phase} {row['first_request_s']:.1f} s · eager {row['eager_decode_tok_s']:.1f} tok/s "
              f"· steady {row['steady_decode_tok_s']:.1f} tok/s", flush=True)
    finally:
        try:
            bundle.transport.disconnect()
        finally:
            receipt["cache_export"] = bundle.transport.compile_cache_exports.get(REPO)
            args.out.write_text(json.dumps(receipt, indent=2, allow_nan=False))
    saved = receipt["cache_export"]
    assert saved and saved["key"] == row["cache_key"] and saved["archive_allocated_bytes"] > 0, saved
    print(f"Compile cache · {saved['allocated_bytes']:,} allocated worker bytes · "
          f"{saved['archive_allocated_bytes']:,} allocated archive bytes", flush=True)
    return 0


def _dry_run():
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    logits = torch.tensor([21.25, 21.125, 10], dtype=torch.bfloat16)
    assert _verdict(logits, 0, 1) == "tie_at_bf16_resolution"
    assert _verdict(logits, 0, 2) == "not_a_tie"
    assert _verdict(logits, 1, 0) == "eager_replay_disagrees"
    boundary = torch.tensor([16, 15.875, 10], dtype=torch.bfloat16)
    assert _verdict(boundary, 0, 1) == "not_a_tie"  # two representable steps below 16
    torch.manual_seed(7)
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16,
    )).eval().bfloat16()
    ids = torch.tensor([[1, 3, 5]])
    prefix = [7, 11, 13]
    step, _ = _eager_logits(model, ids, prefix)
    plain = int(step.argmax())
    row = departure(model, ids, None, prefix + [plain], prefix + [(plain + 1) % 64])
    assert row["accepted_ids"] == prefix and row["departure_index_zero_based"] == 3
    assert row["verdict"] != "eager_replay_disagrees"
    assert departure(model, ids, None, prefix, prefix) == {"exact": True, "exact_prefix": 3}
    fixture = dict(status="measured", first_request_kind="cold", new_tokens=128, prompt_tokens=23,
                   first_request_s=5.1, eager_decode_tok_s=1.2, steady_decode_tok_s=2.3,
                   greedy_exact=False, first_departure=dict(index=58, eager_token=11, compiled_token=13,
                                                            eager_score=28.875, compiled_score=28.625),
                   cache_result_allocated_bytes=8192, cache_allocated_bytes=0, cache_carried=False)
    receipt = dict(loaded=True, execution=dict(compile="inductor", compile_measurement=fixture))
    assert _check_compile_receipt(receipt) is fixture
    fixture.update(first_request_kind="warm", cache_allocated_bytes=8192, cache_carried=True)
    assert _check_compile_receipt(receipt, "warm") is fixture
    return {"status": "dry_ok", "modes": list(MODES), "forced_prefix_tokens": len(prefix)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--session-id")
    mode.add_argument("--vm", action="store_true", help=argparse.SUPPRESS)
    mode.add_argument("--arm", choices=MODES, help=argparse.SUPPRESS)
    mode.add_argument("--gdn-worker", choices=("builtin", "fast"), help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--revision", default="")
    experiment = parser.add_mutually_exclusive_group()
    experiment.add_argument("--compile-receipt", action="store_true", help="Validate the app's CUDA Compile load receipt")
    parser.add_argument("--cache-phase", choices=("cold", "warm"), default="cold")
    experiment.add_argument("--gdn", action="store_true", help="Build and compare the CUDA Gated DeltaNet package pair")
    experiment.add_argument("--compile-setup", choices=("seed", "compare", "guards", "chat", "background"), help="Compile setup study")
    parser.add_argument("--artifacts", type=Path, help="Host directory for keyed compiler artifacts")
    parser.add_argument("--artifact-key", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.dry_run or args.session_id:
        _bootstrap_paths(True)
    if args.dry_run:
        if args.gdn:
            from l4_driver_k3_gdn import dry_run

            report = dry_run()
        elif args.compile_setup == "background":
            from l4_driver_k3_background import dry_run

            report = dry_run()
        elif args.compile_setup == "chat":
            from l4_driver_k3_chat import dry_run

            report = dry_run()
        elif args.compile_setup == "guards":
            from l4_driver_k3_guards import dry_run

            report = dry_run()
        elif args.compile_setup:
            from l4_driver_k3_setup import dry_run

            report = dry_run()
        else:
            report = _dry_run()
        if args.out:
            args.out.write_text(json.dumps(report, indent=2))
        print(json.dumps(report))
        return 0
    if args.arm:
        print("K3_ARM " + json.dumps(_arm(args.arm, args.revision), allow_nan=False), flush=True)
        return 0
    if args.gdn_worker or args.vm and args.gdn:
        import l4_driver_k3_gdn as gdn

        return gdn.worker(args) if args.gdn_worker else gdn.vm(args)
    if args.vm and args.compile_setup == "background":
        from l4_driver_k3_background import vm

        return vm(args)
    if args.vm and args.compile_setup == "chat":
        from l4_driver_k3_chat import vm

        return vm(args)
    if args.vm and args.compile_setup == "guards":
        from l4_driver_k3_guards import vm

        return vm(args)
    if args.vm and args.compile_setup:
        from l4_driver_k3_setup import vm

        return vm(args)
    if args.session_id and args.compile_setup and args.artifacts is None:
        parser.error("--compile-setup requires --artifacts")
    if args.out is None:
        parser.error("--out is required")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    return _vm(args) if args.vm else _host(args)


if __name__ == "__main__":
    raise SystemExit(main())
