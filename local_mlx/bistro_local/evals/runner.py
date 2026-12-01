"""The eval job process: `python -m bistro_local.evals run <job_dir>` executes `<job_dir>/spec.json`.

It reports like the training runner (same `emit`, same stdout discipline): `phase`, `sample` (a capped number per
task), `metric` (`task, metric, value, n, stderr`), then `done` or `error`. Writes `results.json` (updated after every
task) and `items.jsonl` (one record per scored row). SIGTERM finishes the current row, keeps what was scored, and stops.
"""
from __future__ import annotations

import json
import os
import signal
import time
from pathlib import Path

from ..train import runner as TR

emit = TR.emit
_STOP = {"flag": False}


def _metric_events(res: dict) -> None:
    key = res["key"]
    for m, v in res["metrics"].items():
        emit("metric", task=key, metric=m, value=v["value"], n=v["n"], stderr=v["stderr"])
    c = res["probes"].get("calibration")
    if c:
        for m in ("ece", "margin", "confidence"):
            emit("metric", task=key, metric="calibration." + m, value=c[m], n=c["n"], stderr=c.get(m + "_stderr"))
    d = res["probes"].get("depth")
    if d and "first" in d:
        for m in ("first", "settled"):
            emit("metric", task=key, metric="depth." + m, value=d[m], n=d["n_resolved"], stderr=d.get(m + "_stderr"))
        emit("metric", task=key, metric="depth.resolved", value=d["resolved"], n=d["n"], stderr=None)


def run(s: dict, job: Path) -> None:
    from .. import paths
    paths.apply_env()
    try:
        from .. import account
        account.apply()
    except Exception:
        pass
    from . import core
    from ..engine import state

    live = state.read()
    t0 = time.time()
    fw, dev = s.get("framework"), s.get("device")
    label = s.get("target_label") or f"{fw}:{dev}"
    emit("phase", phase="load", text=f"Loading {s['model']} on {label}")
    probes = list(s.get("probes") or [])
    native = False
    if fw == "mlx":
        from .. import native as NT
        from .engines import resolve_model
        try:
            native = NT.wants(NT.config(resolve_model(s["model"]), os.environ.get("HF_TOKEN") or None))
        except (OSError, ValueError):
            native = False
    if native:
        from . import tasks as T
        gen_only = [e["task"] for e in s["tasks"]
                    if (T.all_tasks().get(e["task"], {}).get("output_type") or "generate_until") != "generate_until"]
        if gen_only:
            raise ValueError(
                f"{s['model']} runs on the mlx-vlm runtime, which serves generation but not token log-likelihoods; "
                f"{', '.join(gen_only)} needs a likelihood or multiple-choice score. Choose a generate task or a PyTorch target.")
        from .engines import NativeEngine
        eng = NativeEngine(s["model"], s.get("adapter") or "", int(s.get("seed", 1234)), s.get("quant") or "none",
                           s.get("kv"), os.environ.get("HF_TOKEN") or None, log=lambda t: emit("log", text=t))
        emit("log", text=f"mlx-vlm runtime · weights {s.get('quant') or 'as stored'}"
             + (f" ({eng.info['quant_plan']['bpw']} bpw)" if eng.info.get("quant_plan") else "")
             + (f" · KV {eng.kv}" if eng.kv else ""))
        if "depth" in probes:
            probes.remove("depth")
    elif fw == "mlx":
        from .engines import MLXEngine
        eng = MLXEngine(s["model"], s.get("adapter") or "", int(s.get("seed", 1234)), job)
        if "depth" in probes:
            emit("log", text="The depth probe needs PyTorch; skipped on MLX.")
            probes.remove("depth")
    else:
        from .engines import TorchEngine
        eng = TorchEngine(s["model"], s.get("adapter") or "", dev or "cpu", int(s.get("seed", 1234)), live=live)
        if "depth" in probes and not eng.has_depth:
            emit("log", text="This model's final norm or unembedding was not found; the depth probe is skipped.")
    opts = {"seed": int(s.get("seed", 1234)), "max_new_tokens": int(s.get("max_new_tokens") or 0),
            "temperature": None if s.get("temperature") in (None, "") else float(s["temperature"]), "probes": probes,
            "samples": int(s.get("samples", 3)), "chat": s.get("chat", "auto"), "sampling": dict(s.get("sampling") or {}),
            "artifacts": str(job / "artifacts")}
    emit("log", text=f"Model ready in {time.time() - t0:.0f} s")
    out = {"id": job.name, "name": s.get("name"), "model": s["model"], "adapter": s.get("adapter") or "",
           "quant": s.get("quant") or "none", "kv": s.get("kv"), "runtime": "mlx-vlm" if native else fw,
           "target": label, "framework": fw, "device": dev, "seed": opts["seed"], "probes": probes, "tasks": {},
           "started": time.time(), "stopped": False, "finished": None, "wall_seconds": None}
    active_choice = live["execution"].get("kernel_choice") or {}
    out["active_kernel_choice"] = {key: active_choice[key] for key in ("winner", "label", "version")
                                   if key in active_choice}
    out["kernel_choice"] = getattr(eng, "kernel_choice", {"winner": "builtin", "label": "Built-in", "version": ""})
    if getattr(eng, "cache", None) and isinstance(eng.cache, dict):
        out["effective_kv"] = eng.cache
    items = (job / "items.jsonl").open("w", encoding="utf-8")
    token = os.environ.get("HF_TOKEN") or None
    try:
        for e in s["tasks"]:
            if _STOP["flag"]:
                break
            emit("phase", phase="data", text=f"Reading rows of {e['task']}")
            res = core.run_task(eng, e, opts, emit, lambda: _STOP["flag"], token)
            for it in res.pop("items"):
                items.write(json.dumps(it, ensure_ascii=False, default=str) + "\n")
            items.flush()
            _metric_events(res)
            out["tasks"][res["key"]] = res
            out["stopped"] = out["stopped"] or res["stopped"]
            out["wall_seconds"] = round(time.time() - t0, 1)
            (job / "results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str))
    finally:
        items.close()
        eng.close()
    out["finished"] = time.time()
    out["wall_seconds"] = round(time.time() - t0, 1)
    out["stopped"] = out["stopped"] or _STOP["flag"]
    (job / "results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str))
    paths_note = f"{sum(r['n'] for r in out['tasks'].values())} rows in {out['wall_seconds']:.0f} s"
    emit("stopped" if out["stopped"] else "done", text=("Stopped · " if out["stopped"] else "") + paths_note,
         results=str(job / "results.json"))


def main(job_dir: str) -> int:
    job = Path(job_dir).resolve()
    TR._OUT["dir"] = job
    TR._own_stdout()
    s = json.loads((job / "spec.json").read_text())

    def stop(*_):
        if _STOP["flag"]:
            os._exit(1)
        _STOP["flag"] = True
        emit("phase", phase="stopping", text="Stopping after this row")
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    emit("phase", phase="start", text=f"eval · {s.get('framework')} · {s.get('device')}")
    try:
        run(s, job)
        return 0
    except Exception as e:
        import traceback
        tb = traceback.format_exc().strip().splitlines()
        emit("error", text=f"{type(e).__name__}: {e}", tail=tb[-14:])
        return 1
