"""Worker-side RPC handlers for the BISTRO agentic harness (`harness.chat.send`, `harness.chat.stop`).

Registered via ``bistro_local.rpc.WORKER_MODULES``.
"""
from __future__ import annotations

import threading
from typing import Any

from .. import progress
from ..rpc import Ctx, RpcError, rpc
from .loop import AgentLoop
from .sessions import default_session_store

_ACTIVE_LOCK = threading.Lock()
_ACTIVE_CANCELS: dict[str, threading.Event] = {}
_SESSION_ALLOWS: dict[str, set[str]] = {}


def _bind_cancel(session_key: str, ev: threading.Event) -> None:
    with _ACTIVE_LOCK:
        _ACTIVE_CANCELS[session_key] = ev


def _unbind_cancel(session_key: str, ev: threading.Event) -> None:
    with _ACTIVE_LOCK:
        if _ACTIVE_CANCELS.get(session_key) is ev:
            _ACTIVE_CANCELS.pop(session_key, None)


@rpc("harness.chat.send", where="worker", exclusive=True)
def chat_send(
    session_id: str | None = None,
    message: str = "",
    attachments: list[dict[str, Any]] | None = None,
    settings: dict[str, Any] | None = None,
    ctx: Ctx | None = None,
):
    """Run one conversational/agentic turn on the loaded model, streaming Contract 4.2 events."""
    cancel = ctx.cancelled if ctx is not None else threading.Event()
    key = session_id or "__pending__"
    _bind_cancel(key, cancel)

    def _ask(req: dict[str, Any]) -> tuple[bool, bool]:
        if ctx is None:
            return False, False
        return ctx.ask(
            req.get("title", "Allow tool?"),
            req.get("summary", ""),
            req.get("detail", ""),
            tool=req.get("tool", ""),
            args=req.get("args", {}),
        )

    def _activity(kind: str, text: str, **fields) -> None:
        try:
            progress.activity(kind, text, **fields)
        except Exception:
            pass

    loop = AgentLoop(
        session_store=default_session_store(),
        session_allows_map=_SESSION_ALLOWS,
    )
    actual_sid = session_id
    try:
        gen = loop.run_turn(
            session_id=session_id,
            message=message,
            attachments=attachments,
            settings=settings,
            cancel=cancel,
            ask_fn=_ask,
            activity_fn=_activity,
        )
        while True:
            try:
                ev = next(gen)
            except StopIteration as stop:
                return stop.value
            if ev.get("type") == "session" and ev.get("id") and ev["id"] != key:
                actual_sid = ev["id"]
                _bind_cancel(actual_sid, cancel)
            yield ev
    except RpcError:
        raise
    except Exception as exc:
        raise RpcError(f"{type(exc).__name__}: {exc}", "Check the loaded model and settings, then retry.") from exc
    finally:
        _unbind_cancel(key, cancel)
        if actual_sid and actual_sid != key:
            _unbind_cancel(actual_sid, cancel)


@rpc("harness.chat.stop", where="worker")
def chat_stop(session_id: str = "") -> dict[str, Any]:
    """Cancel an in-flight generation turn (for one session or all active turns)."""
    stopped: list[str] = []
    with _ACTIVE_LOCK:
        if session_id:
            ev = _ACTIVE_CANCELS.get(session_id)
            if ev is not None:
                ev.set()
                stopped.append(session_id)
        else:
            for sid, ev in list(_ACTIVE_CANCELS.items()):
                ev.set()
                stopped.append(sid)
    return {"stopped": stopped, "ok": True}
