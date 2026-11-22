"""Handler dispatch for the lean host.

Three paths, chosen per handler once at start-up:
- advisor rules: evaluated here from the exported rule source (`native_advisor`), no framework imports;
- light handlers: existing callbacks (`ui_host.lightweight_direct`), using Bistro's registry;
- everything else: the execution worker, through `ui_host.CLIENT`, using the same registry codecs, state and
  generator execution. Change / input / tick events are deferred while no worker runs and replayed before the next
  explicit action, exactly as the old host did, so adjusting a dial never starts the heavy process.
"""
from __future__ import annotations

import copy
import inspect
import json
import sys
import threading
import types

from . import gr_stub

gr_stub.install()


def _framework_stand_ins():
    # bistro.config benchmarks Torch at import; the advisor reads two constants from it.
    if "bistro.config" not in sys.modules:
        cfg = types.ModuleType("bistro.config")
        cfg.DEVICE, cfg.BF16_DECODE_SLOWER = "cpu", False
        sys.modules["bistro.config"] = cfg
    # Advisor rules ask the runtime facade only whether a model is loaded.
    if "bistro_local.dual" not in sys.modules:
        from .. import paths, statefiles

        class _Live:
            @property
            def current(self):
                state = statefiles.read(paths.SETTINGS_DIR / "runtime-state.json")
                return types.SimpleNamespace(repo_id=state["repo"]) if state.get("repo") else None

        dual = types.ModuleType("bistro_local.dual")
        dual.DUAL = _Live()
        sys.modules["bistro_local.dual"] = dual


_framework_stand_ins()

from .. import paths, statefiles, ui_host  # noqa: E402

STATE_TYPES = {"state"}


class Runner:
    def __init__(self, payload: dict):
        self.payload = payload
        banks = payload.get("course_field_banks") or {}
        for f in payload["functions"]:   # recipe field lists are stored once; every handler shares its list
            ref = (f.get("course") or {}).pop("fields_ref", None)
            if ref is not None:
                f["course"]["fields"] = banks[ref]
        self.functions = {f["id"]: f for f in payload["functions"]}
        self.components = {c["id"]: c for c in payload["config"]["components"]}
        ui_host.UI_TABLES = payload.get("ui_tables", {})
        ui_host.QP_TABLE = payload.get("qp_table", {})
        ui_host.QP_GROUPS = payload.get("qp_groups", [])
        self.direct = {}
        for fid, meta in self.functions.items():
            if not meta.get("backend") or meta.get("native_advisor"):
                continue
            try:
                fn = ui_host.lightweight_direct(meta)
            except Exception as exc:  # a light path that cannot build here runs in the worker instead
                print(f"[lean] light handler {meta.get('name')} → worker ({type(exc).__name__}: {exc})", file=sys.stderr)
                fn = None
            if fn is not None:
                self.direct[fid] = fn
        self._advisor = None
        self._advisor_lock = threading.Lock()
        from .. import chat_history
        self._history_layout = chat_history.layout_key(self.components)
        self.values = chat_history.SessionValues(self._history_layout)

    # ---------------------------------------------------------------------------------------------- advisor
    def advisor(self):
        with self._advisor_lock:
            if self._advisor is None:
                from .. import native_advisor
                import bistro.ui.advisor as module
                native_advisor._load_advisor = lambda: module
                payload = {"functions": self.payload["functions"],
                           "components": self.payload["config"]["components"],
                           "native_advisors": self.payload.get("native_advisors", {}),
                           "course_field_banks": {}}
                self._advisor = native_advisor.Evaluator(payload)
            return self._advisor

    def kind(self, fid: int) -> str:
        meta = self.functions.get(fid) or {}
        if not meta.get("backend"):
            return "none"
        if meta.get("native_advisor"):
            return "advisor"
        return "light" if fid in self.direct else "worker"

    # ---------------------------------------------------------------------------------------------- running
    def _normalize(self, meta, values):
        """Convert desktop file records to the plain paths light callbacks accept."""
        out = list(values)
        for i, cid in enumerate(meta["inputs"]):
            if i >= len(out):
                break
            c = self.components.get(cid)
            if c and c["type"] in ("file", "image", "audio", "video"):
                def path(v):
                    return v.get("path") if isinstance(v, dict) else v
                out[i] = [path(v) for v in out[i]] if isinstance(out[i], list) else path(out[i])
        return out

    def run(self, fid: int, values: list, session: str, event_data=None):
        """Yield ('data', list), ('note', dict) or ('skip', None). Raises on handler errors."""
        meta = self.functions[fid]
        kind = self.kind(fid)
        self._remember(session, meta["inputs"], values)
        try:
            if kind == "none":
                return
            if kind == "advisor":
                data = self.advisor().evaluate(fid, list(values))
                yield "data", self._remember_out(session, meta, data)
                return
            if kind == "light":
                yield from self._light(meta, values, session)
                return
            yield from self._worker(meta, values, session, event_data)
        finally:
            self._persist_chat(session)

    def _light(self, meta, values, session):
        token = gr_stub._LocalContext.request.set(gr_stub._Request(session))
        notes = []
        ntoken = gr_stub.NOTES.set(notes)
        try:
            fn = self.direct[meta["id"]]
            args = self._normalize(meta, values)
            try:
                params = inspect.signature(fn).parameters.values()
                if not any(p.kind == p.VAR_POSITIONAL for p in params):
                    args = args[:len([p for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)])]
            except (TypeError, ValueError):
                pass
            result = fn(*args)
            outputs = meta["outputs"]
            if inspect.isgenerator(result):
                for item in result:
                    yield "data", self._remember_out(session, meta, self._shape(item, len(outputs)))
            else:
                yield "data", self._remember_out(session, meta, self._shape(result, len(outputs)))
            for n in notes:
                yield "note", n
        finally:
            gr_stub.NOTES.reset(ntoken)
            gr_stub._LocalContext.request.reset(token)

    @staticmethod
    def _shape(result, count):
        if count == 0:
            return []
        if count == 1:
            result = [result]
        elif result is None:
            result = [{"__type__": "update"}] * count
        else:
            result = list(result)
        from .registry import Component, update
        return [update(**v.constructor_args) if isinstance(v, Component) else v for v in result]

    def _worker(self, meta, values, session, event_data):
        C = ui_host.CLIENT
        name = meta["name"]
        if name in ("on_load_model", "on_chat_generate", "run_cpu_training"):
            from ..workspace import active
            if not active().get("id"):
                raise ValueError("Select a model from the Menu first. Add model… opens Hugging Face search and local folders.")
        if (meta.get("course") or {}).get("op") in ("embed", "semantic"):
            from .. import projects
            c = projects.get()
            if c and c.get("dirty"):
                raise ValueError("Save the Course before using its embedding index")
        kinds = {event for _, event in meta.get("targets") or []}
        restore = meta.get("module", "").endswith("course_bar") and name in ("pick", "tpl_pick", "import_")
        alive = C.process is not None and C.process.poll() is None
        if not alive and kinds & {"load", "tick", "change", "input", "blur"} and not restore:
            if kinds & {"change", "input"}:
                C.deferred[(session, meta["id"])] = list(values)
            yield "skip", None
            return
        if C.busy and kinds & {"tick", "change", "input", "blur"}:
            if kinds & {"change", "input"}:
                C.deferred[(session, meta["id"])] = list(values)
            yield "skip", None
            return
        for (sid, aid), arguments in list(C.deferred.items()):
            if sid == session:
                f = self.functions[aid]
                list(C.stream(session, aid, arguments, [f["name"], len(f["inputs"]), len(f["outputs"])], keep=True))
                C.deferred.pop((sid, aid), None)
        expected = [name, len(meta["inputs"]), len(meta["outputs"])]
        stream = C.stream(session, meta["id"], list(values), expected, event_data=event_data, asks=True)
        for data in stream:
            if isinstance(data, ui_host.Notice):
                yield "note", dict(data)
                continue
            if isinstance(data, ui_host.Ask):
                yield "ask", dict(data)
                continue
            data = [{"__type__": "update"} if self.components.get(o, {}).get("type") in STATE_TYPES else x
                    for o, x in zip(meta["outputs"], data)]
            yield "data", self._remember_out(session, meta, data)

    # ---------------------------------------------------------------------------------------------- values
    def _remember(self, session, ids, values):
        store = self.values.setdefault(session, {})
        for cid, v in zip(ids, values):
            if self.components.get(cid, {}).get("type") not in STATE_TYPES and not _secret(self.components.get(cid)):
                store[str(cid)] = v

    def _remember_out(self, session, meta, data):
        store = self.values.setdefault(session, {})
        for cid, v in zip(meta["outputs"], data):
            if self.components.get(cid, {}).get("type") in STATE_TYPES or _secret(self.components.get(cid)):
                continue
            if isinstance(v, dict) and v.get("__type__") == "update":
                if "value" in v:
                    store[str(cid)] = v["value"]
            else:
                store[str(cid)] = v
        return data

    def _persist_chat(self, session):
        from .. import chat_history
        chat_history.remember(session, self._history_layout, self.values.get(session, {}),
                              self.components, ui_host.CLIENT.sessions.get(session, {}))


def _secret(c) -> bool:
    return bool(c and c.get("props", {}).get("type") == "password")
