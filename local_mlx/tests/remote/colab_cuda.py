"""Test the Menu's CUDA worker on a ready, budgeted Colab L4 session.

Start the session from Setup → Backend → Remote machines. Pass its
exact Bistro session ID below. This script takes the inference lease and releases
that session in finally. It does not start a second allocation.
"""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time


def consume(items):
    while True:
        try:
            print(json.dumps(next(items), default=str), flush=True)
        except StopIteration as end:
            return end.value


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--session-id", required=True)
    cli.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    cli.add_argument("--gguf-file", default="")
    cli.add_argument("--format", default="torch-affine-k8-v4")
    cli.add_argument("--drop-after-first-chunk", action="store_true")
    cli.add_argument("--warm-reload", action="store_true")
    args = cli.parse_args()
    ledger = Path(os.environ.get("BISTRO_SETTINGS_DIR", Path.home() / ".bistro_local")) / "compute.json"
    with TemporaryDirectory(prefix="bistro-colab-check-") as scratch:
        os.environ.update(BISTRO_SETTINGS_DIR=scratch, BISTRO_LOCAL_ROOT=scratch + "/data",
                          BISTRO_FAST_DIR=scratch + "/fast", BISTRO_WORK_DIR=scratch + "/work",
                          BISTRO_LLAMACPP_PORT="7888")
        try:
            check(args, ledger)
        except Exception as exc:
            if getattr(exc, "action", ""):
                print("ACTION " + exc.action, flush=True)
            raise


def check(args, ledger):
    from bistro_local import compute_remote
    from bistro_local.engine import generate, host, rpc

    # Use only the real compute ledger. The local engine receipt and model cache
    # belong to the test workspace.
    compute_remote.FILE = ledger
    session = compute_remote._get(args.session_id)
    if session["state"] != "ready" or session["provider"] != "colab" or "L4" not in str(session["hardware"].get("gpu")):
        raise ValueError("Choose the exact ready Colab L4 session in the Compute ledger")
    launched = time.perf_counter()
    try:
        backend = "remote:" + args.session_id
        spec = dict(repo=args.model, backend=backend, context=4096, gguf_file=args.gguf_file,
                    kv=dict(format=args.format, resident_mb=16, disk=True))
        forecast = host.plan(args.model, spec)
        print(json.dumps(dict(fit=forecast["fit"], policy=forecast["kv"]["policy"])), flush=True)
        receipt = consume(rpc.load(spec))
        remote = receipt["remote"]
        assert remote["backend"] in ("torch-cuda", "llama.cpp"), remote
        print(json.dumps(dict(load_seconds=time.perf_counter() - launched, receipt=receipt)), flush=True)
        messages = [{"role": "user", "content": "In one sentence, what does a checksum verify?"}]
        assert generate.count_tokens(messages) > 0
        from bistro_local.engine.settings import GenSettings
        response = None
        started = time.perf_counter()
        arrivals = []
        chunks = []
        dropped_at = None
        for event, value in generate.stream(messages, GenSettings(temperature=0, max_new_tokens=24)):
            if event == "text":
                chunks.append(value)
                arrivals.append(round(time.perf_counter() - started, 3))
                if args.drop_after_first_chunk and dropped_at is None:
                    link = generate._bundle().transport.link
                    link._process.kill()
                    link._process.wait(timeout=5)
                    dropped_at = len(arrivals)
            if event == "done":
                response = value
                print(json.dumps(dict(generation=asdict(value), decode_tok_s=value.tps)), flush=True)
        assert response is not None and response.completion_tokens > 0
        assert "".join(chunks) == response.text
        assert arrivals and (not args.drop_after_first_chunk or len(arrivals) > dropped_at)
        print(json.dumps(dict(chunk_arrivals_seconds=arrivals, disconnected_after_chunk=dropped_at)), flush=True)
        if args.warm_reload:
            original = generate._bundle().transport
            started = time.perf_counter()
            warm = consume(rpc.load({**spec, "context": 2048}))
            assert warm["context"] == 2048 and generate._bundle().transport is original
            print(json.dumps(dict(warm_load_seconds=time.perf_counter() - started)), flush=True)
    finally:
        rpc.remote_disconnect(args.session_id)
        end = next(s for s in compute_remote.snapshot(publish=False)["sessions"] if s["id"] == args.session_id)
        assert end["state"] == "stopped", end["state"]
        print(json.dumps(dict(released=end["id"], elapsed_seconds=end["elapsed_s"],
                              cost_usd=end["cost_usd"], units=end.get("units_used"))), flush=True)


if __name__ == "__main__":
    main()
