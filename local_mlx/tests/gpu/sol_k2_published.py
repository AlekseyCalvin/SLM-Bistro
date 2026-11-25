#!/usr/bin/env python3
"""Run pinned published Metal variants on their released Torch ABI."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

APP = Path(__file__).resolve().parents[2]


def _setup(root):
    sys.path[:0] = [str(APP), str(APP.parent)]
    for key, directory in {
        "HF_HOME": "hf", "HF_HUB_CACHE": "hf/hub", "BISTRO_SETTINGS_DIR": "k2/published/settings",
        "BISTRO_LOCAL_ROOT": "k2/published/local", "BISTRO_WORK_DIR": "k2/published/work",
        "BISTRO_FAST_DIR": "k2/published/fast", "TMPDIR": "k2/published/tmp", "XDG_CACHE_HOME": "k2/published/cache",
    }.items():
        path = root / directory
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                      PYTORCH_ENABLE_MPS_FALLBACK="0", BISTRO_UMFA="0")


def _write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


class ReferenceOnly:
    """Supply setup used by the K1 reference closures with no compiled artifact."""

    @staticmethod
    def tiles_for(*_):
        return None

    @staticmethod
    def supports(*_):
        return True


def _bench(case, baseline, bandwidth):
    from bistro_local.perf import bound
    from bistro_local.perf.measurement import Measurement
    from bistro_local.tuner import BIT_EXACT, STANDARD, admit, compare_outputs
    import torch

    policy = Measurement()
    calls = {"builtin": case.builtin}
    torch.mps.synchronize()
    expected = case.oracle()
    torch.mps.synchronize()
    profile = BIT_EXACT if case.exact else STANDARD
    output = {"minimum_bytes": case.bytes, "arms": {}, "policy": {
        "looks": policy.looks, "relative_width": policy.relative_width,
        "source": "Synchronized calls after untimed lead, interleaved by pair",
    }}
    floor = bound({"phase": "decode", "tokens": 1, "bytes": dict(weights=case.bytes, experts=0, kv=0, state=0)},
                  {"rates": {"memory_Bps": {"value": bandwidth}}})
    output["bandwidth_floor_s_per_call"] = floor["terms_s"]["bytes"]
    if not baseline:
        calls["published"] = case.published
    for name, fn in list(calls.items()):
        measured = {"samples_s": []}
        output["arms"][name] = measured
        start = time.perf_counter()
        try:
            candidate = fn()
            torch.mps.synchronize()
            measured["first_s"] = time.perf_counter() - start
            observation = compare_outputs(expected, candidate)
            ok, reason = admit(observation, profile)
            measured["oracle"] = observation.to_dict()
            if name == "published" and case.diagnostic:
                measured["diagnostic_fp64"] = case.diagnostic(candidate, expected)
            if not ok or not observation.element_count:
                measured.update(outcome="contract_violated", reason=reason if not ok else "Empty observation")
                del calls[name]
        except NotImplementedError as exc:
            measured.update(outcome="excluded", reason=str(exc))
            del calls[name]
        except Exception as exc:
            measured.update(outcome="failed", reason=f"{type(exc).__name__}: {exc}")
            del calls[name]
    if "builtin" not in calls:
        for name in calls:
            output["arms"][name].update(outcome="pending", reason="Built-in fixture did not pass its oracle")
        return output

    def sample(fn):
        fn()
        torch.mps.synchronize()
        start = time.perf_counter()
        keep = [fn() for _ in range(batch)]
        torch.mps.synchronize()
        return (time.perf_counter() - start) / len(keep)

    batch = 4 if case.bytes >= 8 << 20 else 16
    values = {name: output["arms"][name]["samples_s"] for name in calls}
    order = tuple(calls)
    deadline = time.perf_counter() + policy.budget_s
    deadline_reached = False
    for repeat in range(policy.looks[-1]):
        if time.perf_counter() >= deadline:
            deadline_reached = True
            break
        try:
            for name in order if repeat % 2 == 0 else reversed(order):
                values[name].append(sample(calls[name]))
        except Exception as exc:
            output["arms"][name].update(outcome="failed", reason=f"{type(exc).__name__}: {exc}")
            break
        if repeat + 1 in policy.looks:
            if "published" in values:
                paired = [x / y for x, y in zip(values["builtin"], values["published"])]
                done = policy.interval(paired)["decision"] != "open"
            else:
                done = policy.interval(values["builtin"])["resolved"]
            if done:
                break
    for name, times in values.items():
        row = output["arms"][name]
        row["latency_interval_s"] = policy.interval(times)
        if name == "published":
            ci = row["paired_gain"] = policy.interval([x / y for x, y in zip(values["builtin"], times)])
            if "outcome" not in row:
                status = policy.outcome([ci["decision"]], deadline=deadline_reached)
                detail = {"eligible": "Measured operator gain", "excluded": "Published operator was slower",
                          "pending": "Paired interval includes equal speed", "unresolved": "Last look remained open",
                          "budget_expired": "Deadline arrived before a decision"}
                row.update(outcome=status, reason=detail[status])
        elif "outcome" not in row:
            row["outcome"] = ("reference" if row["latency_interval_s"]["resolved"] else
                              "budget_expired" if deadline_reached else "unresolved")
    return output


def _worker(row, baseline, report):
    import bistro
    bistro.prepare_torchvision()
    import torch
    from sol_k1_metal import _mps_bandwidth
    from sol_k2_published_cases import event_oracle, probes

    result = dict(row, torch_runtime=torch.__version__, status="running", cases={})
    if not torch.backends.mps.is_available():
        return dict(result, status="failed", error="The worker requires a native MPS device")
    if not baseline and torch.__version__.split("+")[0] != row["torch"]:
        return dict(result, status="failed", error=f"The variant requires released Torch {row['torch']}")
    torch.manual_seed(174)
    kernel = ReferenceOnly()
    if not baseline:
        import kernels

        snapshot = Path(row["snapshot"])
        expected = snapshot / "build" / row["variant"] / "metadata.json"
        result["build_found"] = expected.is_file() and snapshot.name == row["revision"]
        if not result["build_found"]:
            return dict(result, status="failed", error="The pinned artifact is absent from the trial cache")
        metadata = json.loads(expected.read_text())
        result.update(published_id=metadata["id"], kernels_runtime=kernels.__version__)
        report(result)
        start = time.perf_counter()
        kernel = kernels.get_local_kernel(snapshot, backend="metal")
        result["load_s"] = time.perf_counter() - start
        result["loader_origin"] = str(kernel.__file__)
        report(result)
        if not Path(kernel.__file__).is_relative_to(expected.parent):
            return dict(result, status="failed", error="The loader selected a different variant")
    if row["repo"] == "ArthurZ/mps-events":
        if baseline:
            return dict(result, status="reference_not_applicable", reason="CPU signal ordering is a capability check")
        event = event_oracle(kernel)
        return dict(result, event=event, status="measured" if event["actual"] == event["expected"] and event["signal"] >= 1
                    else "contract_violated")

    bandwidth = _mps_bandwidth()
    result["copy_Bps"] = bandwidth
    with torch.inference_mode():
        for case in probes(row["repo"], kernel, "mps"):
            result["cases"][case.name] = _bench(case, baseline, bandwidth)
            report(result)
    if result["cases"]:
        result["status"] = "measured"
    else:
        result.update(status="failed", error="No operator cases ran")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--release", choices=("2.12.0", "2.15.0"))
    parser.add_argument("--builtin-only", action="store_true")
    parser.add_argument("--only", action="append", help="Restrict to a repository or branch-qualified repository")
    parser.add_argument("--index", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.release) == args.builtin_only:
        parser.error("Choose one released Torch or --builtin-only")
    root, out = args.root.resolve(), args.out.resolve()
    _setup(root)
    rows = json.loads((root / "k2/published/published-inventory.json").read_text())
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.index is not None:
        row = rows[args.index]
        try:
            result = _worker(row, args.builtin_only, lambda detail: _write(out, detail))
        except Exception as exc:
            result = json.loads(out.read_text()) if out.exists() else dict(row, cases={})
            result.update(status="failed", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
        _write(out, result)
        return int(result["status"] == "failed")

    report = {"release": args.release, "builtin_only": args.builtin_only, "samples": {}}
    with Path("/tmp/bistro-gpu.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        for index, row in enumerate(rows):
            label = f"{row['repo']}@{row['ref']}"
            if (args.release and row["torch"] != args.release) or (args.only and
                    row["repo"] not in args.only and label not in args.only):
                continue
            if args.builtin_only and label in report["samples"]:
                continue
            child = out.with_name(f"{out.stem}-row{index:02d}.json")
            child.unlink(missing_ok=True)
            command = [sys.executable, "-E", "-s", "-B", str(Path(__file__).resolve()), "--root", str(root),
                       "--out", str(child), "--index", str(index)]
            command += ["--builtin-only"] if args.builtin_only else ["--release", args.release]
            try:
                process = subprocess.run(command, capture_output=True, text=True, timeout=240)
                result = (json.loads(child.read_text()) if child.exists() else dict(row, status="failed",
                          error=f"Native worker exited {process.returncode}", stderr=process.stderr[-4000:]))
                if result["status"] == "running":
                    result.update(status="failed", error=f"Native worker exited {process.returncode}",
                                  stderr=process.stderr[-4000:])
            except subprocess.TimeoutExpired:
                result = json.loads(child.read_text()) if child.exists() else dict(row, cases={})
                result.update(status="budget_expired", error="Native worker reached its case budget")
            report["samples"][label] = result
            _write(out, report)
            print(label, result["status"], len(result.get("cases", {})), "cases", flush=True)
    print(f"Published Metal · {len(report['samples'])} builds · {out}")
    return int(not report["samples"] or any(r["status"] == "failed" for r in report["samples"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
