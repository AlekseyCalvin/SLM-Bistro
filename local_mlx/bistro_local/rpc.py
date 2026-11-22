"""One channel from the page to the code that owns the work (2026-11-19 rebuild).

A function registers with ``@rpc("area.verb")``. The page posts ``/api/rpc`` ``{"name": ..., "args": {...}}`` and
reads NDJSON lines:

    {"event": "data", "data": <each value the function yields>}
    {"event": "ask",  "ask": {"id", "title", "summary", "detail", ...}}     # a permission request; answer it with
                                                                            # /api/rpc/answer {"id", "allow", "always"}
    {"event": "end",  "value": <the function's return value>}
    {"event": "error", "message": "...", "action": "..."}                    # action: what the person can do next

Where it runs:
- ``where="worker"`` (default): the execution process (``ui_host.backend_worker``), which holds the loaded model,
  MLX, torch and transformers. Modules that register worker functions are listed in ``WORKER_MODULES`` and are
  imported only there.
- ``where="host"``: the light host process (``lean.server``). Host functions must not import torch, mlx,
  transformers or scipy. Their modules are listed in ``HOST_MODULES``.

A name the host does not know is forwarded to the worker, which starts if needed. ``exclusive=True`` serializes the
call with model loads and chat turns (one model in memory, one forward at a time).

A function may take a ``ctx`` keyword: ``ctx.cancelled`` (threading.Event, set when the page stops reading or calls
``/api/rpc/cancel``), ``ctx.ask(title, summary, detail="", **extra) -> (allow, always)`` and ``ctx.topic(name,
value)`` to publish a state topic (``/api/state``). Errors raised as ``RpcError(message, action)`` reach the page as
they are; any other exception becomes its type and message plus a generic action.

The route is page-only: outside agents reach the app through ``ops.py``, which has its own permission levels.
"""
from __future__ import annotations

import importlib
import inspect
import threading
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

# Owners add their modules here. Worker modules may import anything; host modules must stay light.
WORKER_MODULES: list[str] = [
    "bistro_local.engine.rpc",     # model facts, options, load / unload / quantize / upload, generation settings
    "bistro_local.harness.rpc",    # conversations: send, stop, approvals, tools, memory
]
HOST_MODULES: list[str] = [
    "bistro_local.engine.host",            # facts, options, backends, status, generation fields (headers and files only)
    "bistro_local.harness.sessions_rpc",   # TALK history: list, read, rename, pin, fork, export (file IO only)
    "bistro_local.prefs",                  # remembered control values and layout, per module
    "bistro_local.frame_rpc",              # the one-line telemetry (one sampler with the monitor)
    "bistro_local.harness.skills_rpc",     # MANAGER -> Skills: list, toggle, scripts, read, create, run_script
]


class RpcError(Exception):
    """An error meant for the person: `message` says what happened, `action` what to do next."""

    def __init__(self, message: str, action: str = ""):
        super().__init__(message)
        self.action = action


@dataclass
class Spec:
    name: str
    fn: Callable
    where: str = "worker"
    exclusive: bool = False
    doc: str = ""


REGISTRY: dict[str, Spec] = {}


def rpc(name: str, where: str = "worker", exclusive: bool = False):
    def deco(fn):
        REGISTRY[name] = Spec(name, fn, where, exclusive, (inspect.getdoc(fn) or "").split("\n")[0])
        return fn
    return deco


_LOADED: set[str] = set()


def load_modules(where: str) -> list[str]:
    """Import the registering modules for this process; returns the ones that failed (logged, not fatal)."""
    failed = []
    for m in (WORKER_MODULES if where == "worker" else HOST_MODULES):
        if m in _LOADED:
            continue
        try:
            importlib.import_module(m)
            _LOADED.add(m)
        except ModuleNotFoundError as e:
            if e.name and m.startswith(e.name):   # the module is not written yet
                continue
            failed.append(f"{m}: {type(e).__name__}: {e}")
        except Exception as e:   # noqa: BLE001 — one broken module must not take the channel down
            failed.append(f"{m}: {type(e).__name__}: {e}")
    return failed


@dataclass
class Ctx:
    """What a running call can use. `asker` is set by the process that runs it."""
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    cancelled: threading.Event = field(default_factory=threading.Event)
    asker: Callable[[dict], tuple[bool, bool]] | None = None
    publisher: Callable[[str, Any], None] | None = None

    def ask(self, title: str, summary: str, detail: str = "", **extra) -> tuple[bool, bool]:
        if self.asker is None:
            return False, False
        return self.asker({"title": title, "summary": summary, "detail": detail[:6000], **extra})

    def topic(self, name: str, value: Any) -> None:
        if self.publisher is not None:
            self.publisher(name, value)


def _wants_ctx(fn) -> bool:
    try:
        return "ctx" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def call(name: str, args: dict | None, ctx: Ctx):
    """Run a registered function; a generator of ("data", value) and finally ("end", value).
    Raises RpcError for unknown names."""
    spec = REGISTRY.get(name)
    if spec is None:
        raise RpcError(f"Nothing answers `{name}` in this process", "Restart the app if it was just updated.")
    kw = dict(args or {})
    if _wants_ctx(spec.fn):
        kw["ctx"] = ctx
    out = spec.fn(**kw)
    if inspect.isgenerator(out):
        result = None
        try:
            while True:
                if ctx.cancelled.is_set():
                    out.close()
                    break
                yield "data", next(out)
        except StopIteration as stop:
            result = stop.value
        yield "end", result
    else:
        yield "end", out


def error_payload(exc: BaseException) -> dict:
    if isinstance(exc, RpcError):
        return {"event": "error", "message": str(exc), "action": exc.action}
    if isinstance(exc, (ValueError, FileNotFoundError, PermissionError, KeyError)):
        return {"event": "error", "message": str(exc) or type(exc).__name__,
                "action": "Check the choice or path, then retry."}
    return {"event": "error", "message": f"{type(exc).__name__}: {exc}",
            "action": "See the Terminal's Activity view for the full trace."}


def names(where: str | None = None) -> list[dict]:
    return [{"name": s.name, "where": s.where, "exclusive": s.exclusive, "doc": s.doc}
            for s in REGISTRY.values() if where in (None, s.where)]


@rpc("rpc.names", where="host")
def _names() -> list[dict]:
    """Functions registered in the host (worker names appear once the worker runs)."""
    return names()
