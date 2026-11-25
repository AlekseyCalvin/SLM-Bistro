"""Measure background Compile on the app's chat path: eager first token, switch time, compiled chats."""
from __future__ import annotations

from dataclasses import asdict
import io
import json
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
import threading
import time
from unittest.mock import patch

from l4_driver_k3 import REPO, artifact_facts
from l4_driver_k3_setup import DISK_ARCHIVE
from l4_driver_h2 import SHORT_PROMPT

LONG_PROMPT = ("Summarize the causes, course and consequences of the 1848 revolutions in Europe, country by country, "
               "and explain which reforms outlasted the reaction that followed.")
WARMING_PROMPTS = (SHORT_PROMPT, "List five prime numbers above one hundred.", LONG_PROMPT)


def _chat(prompt, n):
    from bistro_local.engine import remote_worker
    from bistro_local.engine.settings import GenSettings

    settings = GenSettings(temperature=0, ignore_eos=True, max_new_tokens=n, reasoning="off")
    request = {"name": "generate", "payload": {"messages": [{"role": "user", "content": prompt}],
                                               "settings": asdict(settings)}}
    with io.StringIO() as stream:
        started = time.perf_counter()
        remote_worker._request(request, stream, threading.Event())
        wall = time.perf_counter() - started
        events = [json.loads(line) for line in stream.getvalue().splitlines()]
    stats, = (row["value"] for row in events if row["event"] == "stats")
    done = next(row["value"] for row in events if row["event"] == "done")
    runtime = stats.get("runtime") or {}
    return dict(prompt=prompt[:40], wall_s=wall, ttft_s=stats["ttft"], tok_s=stats["tps"],
                tokens=stats["completion_tokens"], route=runtime.get("compile_route"),
                status=(runtime.get("compile_measurement") or {}).get("status"), text=done.get("text", ""))


def _worker(args):
    import torch
    from bistro_local import dual, paths
    from bistro_local.engine import compile_cache, remote_worker
    from bistro_local.engine.rpc import LoadSpec

    if "L4" not in torch.cuda.get_device_name() or torch.__version__.split("+")[0] != "2.14.1":
        raise ValueError("Expected the pinned Torch 2.14.1 L4 runtime")
    if args.switch:
        sys.setswitchinterval(args.switch)
    if args.variant == "unvetted":
        compile_cache.MEASURED = frozenset()
    spec = asdict(LoadSpec(REPO, backend="torch-cuda", revision=args.revision, precision="bf16", context=2048,
                           compile=args.variant != "eager", attention="sdpa",
                           kv={"format": "full", "reuse": False, "disk": False}))
    if args.archive:
        shutil.copyfile(args.archive, args.work / f"compile-in-{args.key}.tgz")
        spec["_compile_cache_import"] = args.key
    root = compile_cache.worker_root(paths.SETTINGS_DIR) / args.key
    started = time.perf_counter()
    with io.StringIO() as stream:
        remote_worker._request({"name": "load", "payload": spec}, stream, threading.Event())
        load = json.loads(stream.getvalue().splitlines()[-1])["value"]
    load_s = time.perf_counter() - started
    if not load["loaded"]:
        raise ValueError("The app failed to load the model")
    job = getattr(dual.DUAL.current, "_chat_compile", None)
    if args.variant != "eager" and job is None:
        raise ValueError(f"Compile did not arm a background job: {load['execution'].get('compile_measurement')}")
    first = _chat(SHORT_PROMPT, 128)
    warming = []
    began = time.perf_counter()
    limit = min(480., float(os.environ["K3_DEADLINE"]) - time.time() - 150)
    while job is not None and job.snapshot()["status"] in ("queued", "warming") and time.perf_counter() - began < limit:
        warming.append(_chat(WARMING_PROMPTS[len(warming) % len(WARMING_PROMPTS)], 64))
    after = [_chat(prompt, 128) for prompt in (SHORT_PROMPT, LONG_PROMPT, SHORT_PROMPT)]
    receipt = {"variant": args.variant, "phase": args.phase, "switch_s": args.switch, "load_s": load_s,
               "load_measurement": load["execution"].get("compile_measurement"),
               "first": first, "warming": warming, "after": after,
               "job": job.snapshot() if job is not None else None,
               "cache_allocated_bytes": compile_cache.allocated_bytes(root) if root.exists() else 0}
    if job is not None:
        job.close()
    if args.phase == "cold" and args.variant != "eager":
        receipt["export"] = compile_cache.pack(root, args.work / DISK_ARCHIVE, args.key)
    if args.archive:
        receipt["import"] = artifact_facts(args.archive)
    args.out.write_text(json.dumps(receipt, indent=2, allow_nan=False))


def _summary(row, eager):
    after = row["after"]
    compiled = [c for c in after if c["route"] == "compiled"]
    return {"load_s": round(row["load_s"], 1),
            "first_ttft_s": round(row["first"]["ttft_s"], 3), "first_tok_s": round(row["first"]["tok_s"], 1),
            "warming_chats": len(row["warming"]),
            "warming_tok_s": round(median(c["tok_s"] for c in row["warming"]), 1) if row["warming"] else None,
            "switch_s": (row["job"] or {}).get("switch_s"), "priming_s": (row["job"] or {}).get("priming_s"),
            "final_status": (row["job"] or {}).get("status"), "alignment": (row["job"] or {}).get("alignment"),
            "after_routes": [c["route"] for c in after],
            "after_ttft_s": [round(c["ttft_s"], 3) for c in after], "after_tok_s": [round(c["tok_s"], 1) for c in after],
            "compiled_tok_s": round(median(c["tok_s"] for c in compiled), 1) if compiled else None,
            "eager_tok_s": round(median(c["tok_s"] for c in eager["after"]), 1),
            "short_text_matches_eager": after[0]["text"] == eager["after"][0]["text"],
            "cache_allocated_bytes": row["cache_allocated_bytes"]}


def vm(args):
    from bistro_local.engine import compile_cache

    work = args.out.resolve().parent
    key = compile_cache.chat_key(REPO, args.revision, "bf16", "sdpa")
    root = Path(os.environ["BISTRO_CUDA_COMPILE_ROOT"]) / key
    deadline = float(os.environ["K3_DEADLINE"])
    report = {"revision": args.revision, "key": args.artifact_key, "chat_key": key, "arms": {}}

    def arm(variant, phase, archive=None, switch=0.0005):
        name = f"{variant}-{phase}" + (f"-{switch:g}" if variant != "eager" else "")
        stage = work / f"bg-{name}"
        stage.mkdir()
        dest, log_path = stage / "arm.json", stage / "arm.log"
        env = dict(os.environ, BISTRO_SETTINGS_DIR=str(stage / "settings"), CUDA_CACHE_PATH=str(stage / "cuda-jit"),
                   TORCH_EXTENSIONS_DIR=str(stage / "extensions"))
        argv = [sys.executable, "-B", __file__, "--variant", variant, "--phase", phase, "--key", key,
                "--switch", str(switch),
                "--revision", args.revision, "--work", str(stage), "--out", str(dest)]
        if archive:
            argv.extend(["--archive", str(archive)])
        timeout = min(700, deadline - time.time() - 90)
        if timeout < 120:
            raise TimeoutError(f"Insufficient time for {name}")
        print(f"Background compile · starting {name}", flush=True)
        try:
            with log_path.open("w") as log:
                subprocess.run(argv, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=timeout)
            row = json.loads(dest.read_text())
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            with log_path.open("rb") as log:
                log.seek(max(0, log_path.stat().st_size - 4300))
                report["arms"][name] = {"status": "error", "error": str(exc), "log_tail": log.read().decode(errors="replace")}
            raise
        finally:
            if root.exists():
                root.rename(stage / "used-compiler-cache")
        report["arms"][name] = row
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False))
        print(f"Background compile · {name} · first TTFT {row['first']['ttft_s']:.2f}s", flush=True)
        return row, stage / DISK_ARCHIVE

    try:
        eager, _ = arm("eager", "cold")
        cold, archive = arm("vetted", "cold")
        errors = {}
        # Sweep the thread switch interval: Python's default, then two shorter ones.
        for switch in (0.005, 0.0005, 0.00005):
            try:
                arm("vetted", "warm", archive, switch)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                errors[f"warm-{switch:g}"] = f"{type(exc).__name__}: {exc}"
        report["comparison"] = {name: _summary(row, eager) for name, row in report["arms"].items()
                                if "after" in row and name != "eager-cold"}
        report["eager"] = {"first_ttft_s": eager["first"]["ttft_s"],
                           "tok_s": median(c["tok_s"] for c in eager["after"])}
        report.update(status="measured", errors=errors)
    except Exception as exc:
        report.update(status="error", error=f"{type(exc).__name__}: {exc}")
        print(report["error"], flush=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False))
    return int(report["status"] != "measured")


def dry_run():
    def chat(route, tok_s, text="a"):
        return dict(prompt="p", wall_s=1., ttft_s=.1, tok_s=tok_s, tokens=128, route=route, status="x", text=text)

    eager = {"after": [chat(None, 25.), chat(None, 25.), chat(None, 25.)]}
    row = {"load_s": 30., "first": chat("eager", 25.), "warming": [chat("eager", 20.), chat("eager", 22.)],
           "after": [chat("compiled", 58.), chat("compiled", 57.), chat("compiled", 58.)],
           "job": {"status": "compiled", "switch_s": 140., "priming_s": 130., "alignment": None},
           "cache_allocated_bytes": 1}
    summary = _summary(row, eager)
    assert summary["compiled_tok_s"] == 58. and summary["warming_tok_s"] == 21. and summary["short_text_matches_eager"]
    return {"status": "dry_ok", "summary": summary}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("eager", "vetted", "unvetted"), required=True)
    parser.add_argument("--phase", choices=("cold", "warm"), required=True)
    for name in ("key", "revision"):
        parser.add_argument(f"--{name}", required=True)
    for name in ("work", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--switch", type=float, default=0.0005)
    _worker(parser.parse_args())
