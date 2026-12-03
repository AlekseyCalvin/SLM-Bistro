"""Page-only controls for the live OpenRouter proxy surface."""
from __future__ import annotations

from .core import SESSIONS


def _api(q, body):
    body = body or {}
    op = str(body.get("op") or "status")
    sid = str(body.get("id") or "")
    if op == "status":
        return {"session": SESSIONS.items.get(sid).public() if sid in SESSIONS.items else
                next(reversed(SESSIONS.items.values())).public() if SESSIONS.items else None}
    session = SESSIONS.get(sid)
    if op == "pause":
        return {"session": SESSIONS.pause(session)}
    if op == "resume":
        return {"session": SESSIONS.resume(session)}
    if op == "approve":
        return {"action": SESSIONS.approve(session, str(body.get("action_id") or ""))}
    if op == "reject":
        return {"action": SESSIONS.reject(session, str(body.get("action_id") or ""))}
    if op == "stop":
        from .. import agent_link
        SESSIONS.stopped(session)
        result = agent_link.stop(sid, False)
        SESSIONS.wait_idle(session)
        stopped = SESSIONS.stop_jobs(session) if bool(body.get("stop_jobs")) else []
        return {"session": session.public(), "stopped_jobs": stopped, "connection": result.get("session")}
    raise ValueError("Unknown proxy agent action")


ROUTES = {"/api/proxy-agent": _api}


def install_routes(server_mod) -> None:
    server_mod.ROUTES.update(ROUTES)
    server_mod.PAGE_ONLY["/api/proxy-agent"] = _api
