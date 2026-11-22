"""Named state topics the host publishes and the page subscribes to through one long poll (`/api/state`).

Standard library only. `publish` stores a topic's value and wakes every blocked reader; `read` returns the topics newer
than the caller's version, waiting up to `wait` seconds (at most 25) when there are none."""
from __future__ import annotations

import threading
import time

MAX_WAIT = 25.0
_cv = threading.Condition()
_v = 0
_topics: dict[str, tuple[int, object]] = {}   # name -> (version it last changed at, value)


def publish(topic: str, value) -> int:
    """Store `value` under `topic`, bump the global version and wake the readers. Returns the new version."""
    global _v
    with _cv:
        _v += 1
        _topics[topic] = (_v, value)
        _cv.notify_all()
        version = _v
    if topic == "jobs":
        from ..workspace import runtime_state
        runtime = runtime_state()
        with _cv:
            previous = _topics.get("runtime", (0,None))[1]
        if runtime != previous:
            publish("runtime",runtime)
    return version


def _newer(names, since: int) -> dict:
    return {n: _topics[n][1] for n in (names or list(_topics)) if n in _topics and _topics[n][0] > since}


def read(topics=None, since: int = -1, wait: float = 0.0) -> dict:
    """{"v": version, "topics": {name: value}} for the named topics (all when empty) changed after `since`.

    A `since` beyond the current version means the host restarted: everything counts as new."""
    names = [t for t in (topics or []) if t]
    deadline = time.monotonic() + max(0.0, min(float(wait or 0), MAX_WAIT))
    with _cv:
        while True:
            fresh = _newer(names, -1 if since > _v else since)
            left = deadline - time.monotonic()
            if fresh or left <= 0:
                return {"v": _v, "topics": fresh}
            _cv.wait(left)


def api_state(q, body):
    """GET /api/state?topics=a,b&since=12&wait=25, or the same keys in a JSON body."""
    def pick(key, default):
        return (q.get(key) or [body.get(key, default)])[0] if isinstance(q, dict) else body.get(key, default)
    topics = pick("topics", "")
    if isinstance(topics, str):
        topics = topics.split(",")
    try:
        if isinstance(topics, (list, tuple)) and "run_status" in topics:
            from .topics import start_runs
            start_runs()
        return read(topics, int(pick("since", -1)), float(pick("wait", 0)))
    except (TypeError, ValueError):
        return {"error": "since must be an integer and wait a number of seconds"}


ROUTES = {"/api/state": api_state}
