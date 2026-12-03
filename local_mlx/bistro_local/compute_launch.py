"""One call that starts a remote GPU for a chosen model, reported in the ordinary load timeline.

The Colab pop-up (`web/js/colab_start.js`) posts a machine offer and a model to `/api/colab/launch`. This module
starts the machine through `compute_remote`, then reports the wait as the first stage of the normal load panel
("Start machine": requested, assigned, connecting, GPU attached). When the GPU is up it publishes topic
`colab_launch` with the session id; the page selects that machine in the setup deck and runs the deck's own Load,
so the model loads on the remote machine through exactly the path a local load takes. The machine stage is carried
into that load's timeline (`progress.carry`), which runs in the execution process.
"""
from __future__ import annotations

import threading
import time

from . import compute_remote as C
from . import progress

_LOCK = threading.Lock()
_LAUNCHES: dict[str, dict] = {}   # session id -> that launch's state; several machines may start at once
_CURRENT = ""                     # the newest launch, which owns the load timeline


def _publish(sid: str, **values) -> dict:
    with _LOCK:
        row = _LAUNCHES.setdefault(sid, {"id": sid})
        row.update(values, updated=time.time())
        value = dict(row, launches={k: dict(v) for k, v in _LAUNCHES.items()})
    progress.publish("colab_launch", value)
    return value


def state(q=None, body=None) -> dict:
    """The newest launch, or the one named by `id`; `launches` holds every launch of this app run."""
    sid = str((body or {}).get("id") or (q or {}).get("id") or "")
    with _LOCK:
        row = _LAUNCHES.get(sid or _CURRENT) or {}
        return dict(row, launches={k: dict(v) for k, v in _LAUNCHES.items()})


def _detail(s: dict, name: str) -> str:
    if s.get("error"):
        return s["error"]
    if s.get("resource") and s.get("assignment_id"):
        return f"{name} assigned; connecting to its runtime"
    if s.get("assignment_id"):
        return f"{name} assigned; waiting for the runtime to come up"
    return f"Requesting {name} from {'Colab' if s.get('provider') == 'colab' else s.get('provider', '').title()}"


def _attached(s: dict, name: str) -> str:
    hw = s.get("hardware") or {}
    gpu, mem = hw.get("gpu") or name, hw.get("memory_gb")
    return f"{gpu}{f' · {mem:g} GB' if isinstance(mem, (int, float)) else ''} attached"


def _watch(sid: str, model: str, name: str) -> None:
    last = ""
    owns = lambda: _CURRENT == sid   # an older launch keeps its own state but leaves the load timeline to the newest
    while True:
        try:
            s = C._get(sid)
        except Exception as exc:
            if owns():
                progress.failure(RuntimeError(f"Lost track of the machine: {exc}"))
            _publish(sid, state="failed", error=str(exc))
            return
        if s["state"] == "ready":
            if owns():
                progress.stage("machine", detail=_attached(s, name), status="done")
                progress.carry(model)
            _publish(sid, state="ready", hardware=s.get("hardware") or {})
            return
        if s["state"] in ("stopping", "stopped", "release_failed"):
            message = s.get("cause") or s.get("error") or f"The machine was released before it was ready ({s['state']})."
            if owns():
                action = s.get("error_action")
                if action and message.endswith(action):
                    message = message[: -len(action)].strip()
                progress.failure(C.ColabError(message, action) if action else RuntimeError(message))
            _publish(sid, state="failed", error=message)
            return
        detail = _detail(s, name)
        if detail != last:
            if owns():
                progress.stage("machine", detail=detail, status="running")
            _publish(sid, detail=detail)
            last = detail
        time.sleep(2)


def launch(q, body) -> dict:
    """Start the chosen machine for `model` and return at once; progress follows in the load panel."""
    body = body or {}
    target = str(body.get("target") or "").strip()
    model = str(body.get("model") or "").strip()
    if not model:
        raise ValueError("Choose a model to run on the machine.")
    ask = {"target": target}
    for key in ("minutes", "idle_minutes"):
        if body.get(key) not in (None, ""):
            ask[key] = body[key]
    quote = C.quote(ask, fresh=True)
    offer = quote["offer"]
    params = {"target": target, "minutes": quote["minutes"], "reserved_usd": quote["reserved_usd"], "dry_run": False}
    if quote.get("idle_minutes") is not None:
        params["idle_minutes"] = quote["idle_minutes"]
    before = {s["id"] for s in C.snapshot(publish=False)["sessions"]}
    snap = C.start(params)
    sid = next((s["id"] for s in reversed(snap["sessions"]) if s["id"] not in before), "")
    if not sid:
        raise RuntimeError("The machine request was not recorded; nothing was started.")
    name = offer.get("name") or target
    global _CURRENT
    progress.start("Load model", model=model, runtime=f"{offer.get('provider', 'remote').title()} · {name}", phase="Start machine")
    progress.stage("machine", detail=f"Requesting {name}", status="running")
    with _LOCK:
        _CURRENT = sid
    value = _publish(sid, model=model, target=target, name=name, state="starting", started=time.time(),
                     detail=f"Requesting {name}", error="")
    threading.Thread(target=_watch, args=(sid, model, name), name="colab-launch-" + sid, daemon=True).start()
    return value


ROUTES = {"/api/colab/launch": launch, "/api/colab/launch-state": state}
PAGE_ONLY = {"/api/colab/launch": launch}
