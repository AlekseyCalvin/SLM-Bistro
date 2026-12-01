"""Live OR-B acceptance: a free OpenRouter model drives five real training steps and one eval through ops.py.

Run from the repository root with local_mlx/.venv/bin/python. The OpenRouter key is read from or.txt into this
process only; it is never printed, stored in the receipt, or sent to the page. The scratch app/settings tree is
removed unless --keep is passed. Metal work holds tests/gpu/p1_matrix.lock().
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import threading
import time

REPO = Path(__file__).resolve().parents[2]
LOCAL = REPO / "local_mlx"
APPROVED_TMP = Path("/private/var/folders/tf/_j_mcw0d25q0chsg8hnwpp380000gp/T/opencode")


def _gpu_lock():
    path = LOCAL / "tests" / "gpu" / "p1_matrix.py"
    spec = importlib.util.spec_from_file_location("bistro_p1_matrix", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.lock()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="openrouter:openrouter/free")
    ap.add_argument("--key-file", default=str(REPO / "or.txt"))
    ap.add_argument("--receipt", default=str(REPO / "scratchpad" / "runs" / "or-b-proxy-live.json"))
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args(argv)
    key = Path(args.key_file).read_text().strip()
    if not key:
        raise ValueError("The OpenRouter key file is empty")
    os.environ["OPENROUTER_API_KEY"] = key
    APPROVED_TMP.mkdir(parents=True, exist_ok=True)
    temp = tempfile.TemporaryDirectory(prefix="or-b-proxy-", dir=APPROVED_TMP)
    root = Path(temp.name)
    os.environ.update({
        "BISTRO_SETTINGS_DIR": str(root / "settings"),
        "BISTRO_LOCAL_ROOT": str(root / "data"),
        "HF_HUB_CACHE": str(Path.home() / ".cache" / "huggingface" / "hub"),
        "HF_DATASETS_CACHE": str(root / "datasets"),
        "BISTRO_WORK_DIR": str(root / "work"),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "BISTRO_P1_GPU_LOCK_HELD": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": os.pathsep.join([str(LOCAL), str(REPO)]),
    })
    sys.path[:0] = [str(LOCAL), str(REPO)]
    lease = _gpu_lock()
    started = time.monotonic()
    receipt = {"ok": False, "model": args.model, "started": time.time(), "jobs": [], "approvals": []}
    try:
        from bistro_local import ops, paths, projects
        from bistro_local.evals import tasks as eval_tasks
        from bistro_local.proxy_agent import core, runtime
        from bistro_local.train import jobs as train_jobs

        snapshot = Path.home() / ".cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-135M/snapshots/93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
        if not (snapshot / "model.safetensors").is_file():
            raise ValueError("The cached SmolLM2-135M snapshot is unavailable; no download is allowed in this test")
        dataset = paths.folder("datasets") / "proxy-smoke.jsonl"
        dataset.parent.mkdir(parents=True, exist_ok=True)
        rows = [{"prompt": f"Question: What is {i} plus one?\nAnswer:", "completion": f" The answer is {i + 1}."}
                for i in range(12)]
        dataset.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        eval_rows = root / "eval.jsonl"
        eval_rows.write_text("".join(json.dumps({"question": f"What is {i} plus one?", "answer": str(i + 1)}) + "\n"
                                    for i in range(4)), encoding="utf-8")
        eval_tasks.save_task({
            "task": "or_b_proxy_smoke", "output_type": "generate_until",
            "doc_to_text": "Question: {{question}}\nAnswer:", "doc_to_target": "{{answer}}",
            "metric_list": [{"metric": "exact_match"}],
            "bistro": {"scorer": "exact", "local_file": str(eval_rows), "limit": 2, "filter": "first_line"},
        })
        course = projects.create("OR-B live proxy", str(root / "courses"), autosave=True)
        ops.set_config({"level": "operate", "max_seconds": 600,
                        "folders": [{"path": str(snapshot), "write": False}]})
        connection = {"id": "agent-or-b-live", "model": args.model,
                      "task": (
                          "Use /work (cached SmolLM2-135M) and /datasets/proxy-smoke.jsonl. "
                          "First inspect level, methods, fields, targets and eval_tasks. Then stage and execute exactly "
                          "one SFT run: method=sft, adapter=lora, target=torch:mps, max_steps=5, batch_size=1, "
                          "grad_accum=1, max_length=64, lora_r=4, lora_alpha=8, optimizer=sgd, scheduler=constant, "
                          "learning_rate=0.0001, warmup=0, precision=float32, responses_only=false, "
                          "output_dir=/artifacts/or-b-proxy-adapter, merge_when_done=false, save_every=5, "
                          "log_every=1, seed=42. Wait for it with proxy_wait, read its final loss from job events, "
                          "and record it with proxy_record. Then stage and execute one SALON eval of that adapter: "
                          "model=/work, adapter=/artifacts/or-b-proxy-adapter/checkpoint-5, target=torch:mps, "
                          "tasks=[{'task':'or_b_proxy_smoke','limit':2}], max_new_tokens=8, temperature=0, samples=1. "
                          "Wait, read the exact_match metric with eval_results, record it, and call proxy_report with "
                          "the five-step loss, eval score, job ids and any failure. Do not start any other run."
                      ), "deadline": time.monotonic() + 600, "output": "", "cancel": threading.Event()}
        done = threading.Event()
        approvals = []

        def approve_staged():
            while not done.wait(0.1):
                session = core.SESSIONS.items.get(connection["id"])
                if session is None:
                    continue
                for action in session.actions:
                    if action.state == "pending":
                        core.SESSIONS.approve(session, action.id)
                        approvals.append(action.id)

        approver = threading.Thread(target=approve_staged, name="or-b-test-approval", daemon=True)
        approver.start()
        runtime.run_connection(connection)
        done.set()
        approver.join(2)
        session = core.SESSIONS.get(connection["id"])
        receipt.update(session=session.public(), approvals=approvals, course_id=course["id"],
                       course_actions=[e["action"] for e in course["events"]])
        train_metrics, eval_metrics = [], {}
        for job_id in session.jobs:
            got = train_jobs.get(job_id, 0, limit=1000)
            receipt["jobs"].append({"id": job_id, "kind": got["status"].get("kind"),
                                    "state": got["status"].get("state"), "error": got["status"].get("error")})
            if got["status"].get("kind") == "train":
                for event in got.get("events") or []:
                    if event.get("kind") == "metric" and any("loss" in str(key) for key in event):
                        train_metrics.append(event)
            if got["status"].get("kind") == "eval":
                result = ops.eval_results(job_id)
                eval_metrics = {task: row.get("metrics", {}) for task, row in (result.get("results") or {}).get("tasks", {}).items()}
        losses = []
        for event in train_metrics:
            value = next((event[key] for key in ("loss", "train_loss", "value")
                          if isinstance(event.get(key), (int, float))), None)
            if value is not None and math.isfinite(float(value)):
                losses.append(float(value))
        steps = max([int(e.get("step", 0)) for e in train_metrics] or [0])
        scores = [float(m["value"]) for row in eval_metrics.values() for m in row.values()
                  if isinstance(m, dict) and isinstance(m.get("value"), (int, float))]
        receipt.update(steps=steps, final_loss=losses[-1] if losses else None, eval_metrics=eval_metrics,
                       metric_events=train_metrics, eval_scores=scores, elapsed_seconds=round(time.monotonic() - started, 2))
        receipt["ok"] = (session.state == "done" and steps >= 5 and bool(losses) and bool(scores)
                         and len(approvals) >= 2 and "Report" in receipt["course_actions"])
        return 0 if receipt["ok"] else 1
    except Exception as exc:
        receipt.update(error=f"{type(exc).__name__}: {exc}", elapsed_seconds=round(time.monotonic() - started, 2))
        return 1
    finally:
        lease.rmdir()
        target = Path(args.receipt)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(receipt, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        print(json.dumps({"ok": receipt["ok"], "receipt": str(target), "model": args.model,
                          "steps": receipt.get("steps"), "final_loss": receipt.get("final_loss"),
                          "eval_scores": receipt.get("eval_scores"), "elapsed_seconds": receipt.get("elapsed_seconds"),
                          "error": receipt.get("error")}, ensure_ascii=False))
        if not args.keep:
            temp.cleanup()


if __name__ == "__main__":
    sys.exit(main())
