"""Measure the app's compiled first request and the incremental Mega-Cache benefit."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time
from unittest.mock import patch

from l4_driver_k3 import REPO, _check_compile_receipt, artifact_facts, download_artifact


DISK_ARCHIVE = "k3-compiler.tgz"
MEGA_BLOB = "k3-mega.bin"
ARMS = {"seed": ("cold",), "compare": ("disk", "disk-plus-mega")}
# Later spans own overlapping time. AOT encompasses its Inductor calls;
# backend/attempt spans cover any remaining compiler work.
STAGES = {
    "entire_frame_compile": "compiler_other",
    "_compile.compile_inner": "compiler_other",
    "backend_compile": "backend_other",
    "OutputGraph.call_user_compiler": "backend_other",
    "bytecode_tracing": "dynamo_tracing",
    "create_aot_dispatcher_function": "aot_autograd",
    "aot_autograd": "aot_autograd",
    "inductor_compile": "inductor",
    "compile_fx_inner": "inductor",
    "build_guards": "guard_construction",
}
PRIORITY = ("compiler_other", "dynamo_attempt_other", "backend_other", "dynamo_tracing",
            "aot_autograd", "inductor", "guard_construction")


def _stage(name):
    return "dynamo_attempt_other" if name.startswith("compile_attempt_") else STAGES.get(name)


def _account(spans, start, end):
    """Partition observed wall time once, including the uninstrumented remainder."""
    changes = {}
    for name, left, right in spans:
        stage = _stage(name)
        left, right = max(start, left), min(end, right)
        if stage and left < right:
            changes.setdefault(left, []).append((stage, 1))
            changes.setdefault(right, []).append((stage, -1))
    active = Counter()
    totals = dict.fromkeys((*PRIORITY, "outside_compiler_spans"), 0)
    cursor = start
    for when in sorted({*changes, end}):
        owner = next((name for name in reversed(PRIORITY) if active[name]), "outside_compiler_spans")
        totals[owner] += when - cursor
        for stage, delta in changes.get(when, ()):
            active[stage] += delta
        cursor = when
    return {name: ns / 1e9 for name, ns in totals.items()}


def _info(info):
    if info is None:
        return None
    return {name: len(keys) for name, keys in info.artifacts.items()}


def _artifact(path):
    return {**artifact_facts(path), "allocated_bytes": path.stat().st_blocks * 512}


def _exports(report):
    rows = report["exports"]
    if DISK_ARCHIVE not in rows or rows.keys() - {DISK_ARCHIVE, MEGA_BLOB}:
        raise ValueError("Invalid compile seed artifact list")
    return rows.items()


def prepare_host(transport, args, stop):
    from bistro_local.engine import compile_cache
    from bistro_local.engine.remote_runtime import _terminal

    key = _terminal(transport.request("compile_key", {"repo": REPO, "revision": args.revision}, stop))
    if not compile_cache.is_key(key):
        raise RuntimeError("The L4 did not report a valid app compile key")
    uploads = {}
    if args.compile_setup in ("compare", "guards", "chat"):
        root = args.artifacts / key
        report = json.loads((root / "seed.json").read_text())
        if report["key"] != key or report["revision"] != args.revision:
            raise ValueError("Compile seed identity differs from the current worker")
        for name, expected in _exports(report):
            if args.compile_setup in ("guards", "chat") and name != DISK_ARCHIVE:
                continue
            path = root / name
            if artifact_facts(path) != {field: expected[field] for field in ("archive_bytes", "sha256")}:
                raise ValueError(f"Compile seed failed verification: {name}")
            started = time.perf_counter()
            transport.upload(path, name)
            uploads[name] = time.perf_counter() - started
    return key, uploads


def finish_host(transport, report, key, uploads, args):
    if report["key"] != key:
        raise ValueError("Compile receipt key differs from the provisioned worker")
    if args.compile_setup == "seed" and report["status"] == "measured":
        root = args.artifacts / key
        downloads = {}
        for name, expected in _exports(report):
            started = time.perf_counter()
            download_artifact(transport, name, root / name, expected)
            downloads[name] = time.perf_counter() - started
        report["download_verify_seconds"] = downloads
        (root / "seed.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    elif args.compile_setup in ("compare", "guards", "chat"):
        report["upload_seconds"] = uploads
        result = report.get("comparison", {})
        if result.get("status") == "compared":
            result["including_mega_upload_savings_s"] = result["including_local_hydration_savings_s"] - uploads[MEGA_BLOB]


def _frame(row):
    fields = ("compile_id", "frame_key", "co_name", "co_filename", "co_firstlineno", "start_time_us", "end_time_us",
              "entire_frame_compile_time_s", "backend_compile_time_s", "guard_count", "shape_env_guard_count",
              "guard_latency_us", "recompile_reason", "graph_input_count", "graph_node_shapes",
              "aotautograd_local_cache_hit_count", "aotautograd_local_cache_miss_count",
              "inductor_fx_local_cache_hit_count", "inductor_fx_local_cache_miss_count", "fail_type", "is_runtime",
              "duration_us", "dynamo_cumulative_compile_time_us", "aot_autograd_cumulative_compile_time_us",
              "inductor_cumulative_compile_time_us", "triton_compile_time_us")
    return {field: value[:1800] if isinstance(value, str) else value
            for field in fields if (value := getattr(row, field, None)) is not None}


def capture_compiler(run):
    """Observe Dynamo on the thread that actually calls the compiled model."""
    from torch._dynamo import utils

    logger = utils.get_chromium_event_logger()
    end_event = logger.log_event_end
    spans, events = [], []
    owner = threading.get_ident()

    def event(name, end_ns, metadata, start_ns, *args, **kwargs):
        result = end_event(name, end_ns, metadata, start_ns, *args, **kwargs)
        if threading.get_ident() == owner and _stage(name):
            spans.append((name, start_ns, end_ns))
            events.append((name, start_ns, end_ns, metadata.get("compile_id")))
        return result

    # Hold identities across the request even if the metrics deque evicts rows.
    previous = {id(row): row for row in utils.get_compilation_metrics()}
    counters = {group: dict(values) for group, values in utils.counters.items()}
    with patch.object(logger, "log_event_end", event):
        started = time.time_ns()
        result = run()
        ended = time.time_ns()
    frames = [_frame(row) for row in utils.get_compilation_metrics() if id(row) not in previous]
    delta = {}
    for group, values in utils.counters.items():
        changed = {key: n - counters.get(group, {}).get(key, 0) for key, n in values.items()
                   if n != counters.get(group, {}).get(key, 0)}
        if changed:
            delta[group] = changed
    return result, dict(replay_envelope_seconds=(ended - started) / 1e9,
                        wall_seconds=_account(spans, started, ended), frames=frames, counter_delta=delta,
                        recompiles=dict(Counter(row["recompile_reason"] for row in frames if row.get("recompile_reason"))),
                        events=[dict(name=name, offset_s=(left-started)/1e9, seconds=(right-left)/1e9, compile_id=cid)
                                for name, left, right, cid in events])


def _capture_replays(cuda, run):
    replay = cuda.replay_plain
    rows = []

    def observed(model, ids, **kwargs):
        result, stats = capture_compiler(lambda: replay(model, ids, **kwargs))
        rows.append(dict(seconds=result.seconds, prompt_ids=ids[0].tolist(), token_ids=result.tokens.tolist(),
                         metrics=result.metrics, **stats))
        return result

    with patch.object(cuda, "replay_plain", observed):
        return run(), rows


def _worker(args):
    import torch
    from bistro_local import cuda_candidates as cuda, paths
    from bistro_local.engine import compile_cache as cache, remote_worker as worker
    from bistro_local.engine.rpc import LoadSpec

    if ("L4" not in torch.cuda.get_device_name() or torch.cuda.get_device_capability() != (8, 9)
            or cache.worker_key(REPO, args.revision, "inductor") != args.key):
        raise ValueError("The observation worker differs from the pinned L4 runtime key")
    phase = args.arm
    root = cache.worker_root(paths.SETTINGS_DIR) / args.key
    work = args.work.resolve()
    export_dir = work.parent
    incoming = work / f"compile-in-{args.key}.tgz"
    if phase != "cold":
        shutil.copyfile(export_dir / DISK_ARCHIVE, incoming)

    config = worker._configure_compile_cache
    hydration = {}
    suite = {}

    def configure(spec, transfer_key):
        started = time.perf_counter()
        info = config(spec, transfer_key)
        hydration["disk_seconds"] = time.perf_counter() - started
        hydration["disk_allocated_bytes"] = cache.allocated_bytes(root)
        if phase == "disk-plus-mega":
            started = time.perf_counter()
            blob = (export_dir / MEGA_BLOB).read_bytes()
            hydration["mega_read_seconds"] = time.perf_counter() - started
            started = time.perf_counter()
            try:
                imported = _info(torch.compiler.load_cache_artifacts(blob))
            except (AttributeError, ValueError, RuntimeError, OSError) as exc:
                hydration["mega_error"] = f"{type(exc).__name__}: {exc}"
                imported = None
            hydration.update(mega_load_seconds=time.perf_counter() - started, mega_imported=imported,
                             after_mega_allocated_bytes=cache.allocated_bytes(root))
        return info

    original_measure = worker._measure_cuda_compile

    def measure(*args, **kwargs):
        result, replays = _capture_replays(cuda, lambda: original_measure(*args, **kwargs))
        suite["replays"] = replays
        return result

    spec = asdict(LoadSpec(REPO, backend="torch-cuda", revision=args.revision, precision="bf16", context=1024,
                          compile=True, attention="sdpa", kv={"format": "full", "reuse": False, "disk": False}))
    if phase != "cold":
        spec["_compile_cache_import"] = args.key
    print(f"Compile setup · {phase} · starting app load and 128-token replay", flush=True)
    # Feed the same request as the desktop transport through the production
    # handler. The hooks observe the measurement and hydrate this test process.
    with io.StringIO() as events, patch.object(worker, "_configure_compile_cache", configure), \
            patch.object(worker, "_measure_cuda_compile", measure):
        worker._request({"name": "load", "payload": spec}, events, threading.Event())
        receipt = json.loads(events.getvalue().splitlines()[-1])["value"]
    measured = _check_compile_receipt(receipt, "cold" if phase == "cold" else "warm")
    if measured["cache_key"] != args.key or (phase != "cold" and not measured["cache_carried"]):
        raise RuntimeError("The app did not consume the expected keyed compiler archive")
    first = suite["replays"][1]
    if first["seconds"] != measured["first_request_s"] or (phase == "cold" and not first["events"]):
        raise RuntimeError("The compile instrumentation did not cover the app's first request")
    suite.update(phase=phase, load=receipt, cache_hydration=hydration,
                 runtime=cuda.cuda_environment()["versions"],
                 precompile_enabled=bool(getattr(torch._dynamo.config, "caching_precompile", False)))
    if phase == "cold":
        suite["exports"] = {DISK_ARCHIVE: cache.pack(root, export_dir / DISK_ARCHIVE, args.key)}
        started = time.perf_counter()
        save = getattr(torch.compiler, "save_cache_artifacts", None)
        suite["mega_save"] = {"api_available": save is not None}
        try:
            saved = save() if save is not None else None
        except (ValueError, RuntimeError, OSError) as exc:
            suite["mega_save"]["error"] = f"{type(exc).__name__}: {exc}"
            saved = None
        suite["mega_save"]["seconds"] = time.perf_counter() - started
        if saved:
            blob, info = saved
            suite["mega_save"]["counts"] = _info(info)
            if any(suite["mega_save"]["counts"].values()):
                (export_dir / MEGA_BLOB).write_bytes(blob)
                suite["exports"][MEGA_BLOB] = _artifact(export_dir / MEGA_BLOB)
    args.out.write_text(json.dumps(suite, indent=2, allow_nan=False))
    print(f"Compile setup · {phase} · first request {measured['first_request_s']:.2f}s", flush=True)
    return 0


def _compare(arms):
    disk, mega = (arms.get(name) for name in ARMS["compare"])
    if mega is None:
        return {"status": "no_mega_artifacts"}
    a, b = (row["replays"][1] for row in (disk, mega))
    if a["prompt_ids"] != b["prompt_ids"] or disk["runtime"] != mega["runtime"]:
        raise ValueError("The carried arms ran different workloads or compiler stacks")
    hydration = mega["cache_hydration"]
    if not hydration["mega_imported"]:
        return {"status": "mega_import_failed", "error": hydration.get("mega_error")}
    cost = hydration["mega_read_seconds"] + hydration["mega_load_seconds"]
    disk_cost = disk["cache_hydration"]["disk_seconds"]
    mega_cost = hydration["disk_seconds"] + cost
    return {"status": "compared", "first_request_savings_s": a["seconds"] - b["seconds"],
            "including_local_hydration_savings_s": a["seconds"] + disk_cost - b["seconds"] - mega_cost,
            "same_compiled_tokens": a["token_ids"] == b["token_ids"],
            "same_eager_tokens": disk["replays"][0]["token_ids"] == mega["replays"][0]["token_ids"]}


def vm(args):
    from bistro_local.engine import compile_cache as cache

    report = {"key": args.artifact_key, "revision": args.revision, "phase": args.compile_setup, "arms": {}}
    export_dir = args.out.resolve().parent
    cache_root = Path(os.environ["BISTRO_CUDA_COMPILE_ROOT"]) / args.artifact_key
    try:
        if not cache.is_key(args.artifact_key) or cache_root.exists():
            raise ValueError("Compile setup requires an empty app compiler cache root on this VM")
        for phase in ARMS[args.compile_setup]:
            if phase == "disk-plus-mega" and not (export_dir / MEGA_BLOB).is_file():
                continue
            work = export_dir / f"setup-{phase}"
            work.mkdir()
            dest = work / "arm.json"
            env = dict(os.environ, BISTRO_SETTINGS_DIR=str(work / "settings"), CUDA_CACHE_PATH=str(work / "cuda-jit"),
                       TORCH_EXTENSIONS_DIR=str(work / "torch-extensions"))
            subprocess.run([sys.executable, "-B", __file__, "--arm", phase, "--revision", args.revision,
                            "--key", args.artifact_key, "--work", str(work), "--out", str(dest)],
                           env=env, check=True, timeout=720)
            report["arms"][phase] = row = json.loads(dest.read_text())
            # Both consumers get the same absolute compiler paths as the
            # producer. Remove the previous arm's directories from that path.
            cache_root.rename(work / "used-compiler-cache")
        if args.compile_setup == "seed":
            report["exports"] = row["exports"]
        else:
            report["comparison"] = _compare(report["arms"])
        report["status"] = "measured"
    except Exception as exc:
        report.update(status="error", error=f"{type(exc).__name__}: {exc}")
        print(report["error"], flush=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False))
    return int(report["status"] != "measured")


def dry_run():
    from types import SimpleNamespace
    import torch

    spans = [("entire_frame_compile", 0, 80), ("bytecode_tracing", 0, 20),
             ("backend_compile", 20, 70), ("create_aot_dispatcher_function", 25, 65),
             ("inductor_compile", 30, 60), ("build_guards", 70, 80)]
    facts = _account(spans, 0, 100)
    assert {name: round(s * 1e9) for name, s in facts.items()} == {
        "compiler_other": 0, "dynamo_attempt_other": 0, "backend_other": 10, "dynamo_tracing": 20,
        "aot_autograd": 10, "inductor": 30, "guard_construction": 10, "outside_compiler_spans": 20}

    model = torch.compile(lambda x: x.sin() + x.cos(), backend="eager", dynamic=True)
    def replay(model, ids, **_):
        out = model(ids)
        return SimpleNamespace(seconds=1., tokens=out[0], metrics={})

    cuda = SimpleNamespace(replay_plain=replay)
    _, rows = _capture_replays(cuda, lambda: cuda.replay_plain(model, torch.ones(1, 4)))
    assert rows[0]["wall_seconds"]["dynamo_tracing"] > 0 and rows[0]["frames"]
    assert abs(sum(rows[0]["wall_seconds"].values()) - rows[0]["replay_envelope_seconds"]) < 1e-9
    replays = [{"token_ids": [1]}, {"seconds": 20., "prompt_ids": [2], "token_ids": [3]}]
    disk = {"replays": replays, "runtime": {}, "cache_hydration": {"disk_seconds": 3.}}
    mega = {**disk, "replays": [replays[0], {**replays[1], "seconds": 16.}],
            "cache_hydration": {"disk_seconds": 2., "mega_imported": {"inductor": 1},
                                "mega_read_seconds": 1., "mega_load_seconds": 2.}}
    compared = _compare({"disk": disk, "disk-plus-mega": mega})
    assert compared["first_request_savings_s"] == 4. and compared["including_local_hydration_savings_s"] == 2.
    assert compared["same_compiled_tokens"] and compared["same_eager_tokens"]
    with TemporaryDirectory(prefix="k3-setup-cpu-") as tmp:
        root = Path(tmp)
        artifact = root / "seed"
        artifact.write_bytes(b"trusted")
        meta = _artifact(artifact)
        transport = SimpleNamespace(_download_cache=lambda name, dest: shutil.copyfile(artifact, dest))
        download_artifact(transport, "seed", root / "carried", meta)
        artifact.write_bytes(b"corrupt")
        try:
            download_artifact(transport, "seed", root / "carried", meta)
        except ValueError:
            assert (root / "carried").read_bytes() == b"trusted"
        else:
            raise AssertionError("Corrupt compiler cache replaced the verified artifact")
    return {"status": "dry_ok", "stages": facts, "dynamo_frames": len(rows[0]["frames"])}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("cold", *ARMS["compare"]), required=True)
    for argument in ("revision", "key"):
        parser.add_argument(f"--{argument}", required=True)
    for argument in ("work", "out"):
        parser.add_argument(f"--{argument}", required=True, type=Path)
    raise SystemExit(_worker(parser.parse_args()))
