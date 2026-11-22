"""Host publishers for consumers of the compact frame and run drawer."""
from __future__ import annotations

import threading

from . import state


_RUN_LOCK = threading.Lock()
_RUN_THREAD = None


def start_telemetry(monitor):
    """Publish on the existing sampler's cadence, sharing its readout with frame.telemetry."""
    from ..frame_rpc import telemetry

    sample = monitor.sample

    def publish_sample():
        value = sample()
        state.publish("telemetry", telemetry())
        return value

    monitor.sample = publish_sample
    monitor.start()


def start_runs():
    """Extend the existing jobs topic with the cursor for raw process output."""
    global _RUN_THREAD
    with _RUN_LOCK:
        if _RUN_THREAD is None or not _RUN_THREAD.is_alive():
            _RUN_THREAD = threading.Thread(target=_runs, daemon=True, name="bistro-run-topics")
            _RUN_THREAD.start()


def _stamp(file):
    try:
        st = file.stat()
        return [st.st_size, st.st_mtime_ns]
    except OSError:
        return [0, 0]


def _runs():
    from ..train import jobs

    jobs.ensure_watcher()
    since, listing_key, previous = -1, None, None
    listing, job_rows, wait = [], [], 0
    while True:
        update = state.read(["jobs"], since=since, wait=wait)
        since = update["v"]
        job_rows = update["topics"].get("jobs", job_rows)
        key = [(r["id"], r.get("state"), r.get("name"), r.get("kind")) for r in job_rows]
        try:
            if key != listing_key:
                listing = [r for r in jobs.listing(60) if r.get("kind", "train") != "eval"][:30]
                listing_key = key
            rows = [{k: r.get(k) for k in ("id", "name", "state", "kind")} |
                    {"events": _stamp(jobs.ROOT / r["id"] / "events.jsonl"),
                     "stdout": _stamp(jobs.ROOT / r["id"] / "stdout.log")} for r in listing]
            if rows != previous:
                state.publish("run_status", rows)
                previous = rows
        except (OSError, ValueError) as exc:
            print(f"[BISTRO runs] {type(exc).__name__}: {exc}", flush=True)
        wait = 1.5 if any(r.get("state") in (*jobs.LIVE, "setup") for r in listing) else 25
