"""Proxy sessions, exact-action approval and Course records.

Stdlib only. Host operations stay in ``ops.py``; this module coordinates them and never imports a model runtime.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from .. import paths, projects
from .. import store as statefiles

LIVE = {"running", "paused", "awaiting_approval"}
MUTATING_OPS = {
    "set_draft", "train", "fork", "evaluate", "stop", "save_recipe", "save_dataset", "forget",
    "delete_recipe", "set_values", "action", "request", "athanor_start", "athanor_stop",
}
BLOCKED_CALLS = {"eval", "exec", "compile", "__import__", "getattr", "globals", "locals", "vars", "open"}
SAFE_IMPORTS = {"bistro", "json", "math", "re", "time", "statistics"}


def _json(value: Any, limit: int = 50_000) -> str:
    text = json.dumps(value, ensure_ascii=False, default=str, allow_nan=False)
    return text if len(text) <= limit else text[:limit] + "…"


_HOST_PATH = re.compile(r"(?<![\w:])/(?:Users|private|var|tmp|Volumes|home)/[^\s\"'`<>]+")


def _safe_path(value: str) -> str:
    """A usable mounted/library reference, never an absolute host path."""
    from .. import ops, paths
    mapped = ops._virtual(value)
    if mapped != value or any(value == virtual or value.startswith(virtual + "/")
                              for virtual, _root, _mode in ops._mounts(ops.config())):
        return mapped
    path = Path(value)
    for kind, prefix in (("models", ""), ("saes", "saes/"), ("nlas", "nlas/")):
        try:
            rel = path.resolve().relative_to(paths.folder(kind).resolve()).as_posix()
        except (OSError, ValueError):
            continue
        return prefix + rel
    return f"<host path omitted:{path.name or 'path'}>"


def safe(value: Any) -> Any:
    """Virtualize mounted paths and redact every other host path before it crosses the proxy boundary."""
    if isinstance(value, dict):
        return {safe(str(k)): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(v) for v in value]
    if not isinstance(value, str):
        return value
    if value.startswith("/") and not value.startswith("/api/") and (
            not any(ch.isspace() for ch in value) or value.startswith(("/Users/", "/private/", "/var/", "/tmp/", "/Volumes/", "/home/"))):
        return _safe_path(value)
    return _HOST_PATH.sub(lambda m: _safe_path(m.group(0).rstrip(".,;:!?)]}")), value)


def validate_code(code: str) -> str:
    """Require staged mutations in model-authored operator code.

    Monty remains the security boundary. This check enforces the experiment workflow: observations may be direct,
    while anything that changes Bistro must be staged and explicitly approved through the proxy functions.
    """
    if not isinstance(code, str) or not code.strip():
        raise ValueError("Pass nonempty Python code")
    if len(code) > 200_000:
        raise ValueError("Operator code exceeds 200,000 characters")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise ValueError(f"Invalid Python: {exc.msg} (line {exc.lineno})") from None
    bistro_names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name not in SAFE_IMPORTS for alias in node.names):
                raise PermissionError("The proxy sandbox imports bistro and pure data modules only")
            bistro_names.update(alias.asname or alias.name for alias in node.names if alias.name == "bistro")
        elif isinstance(node, ast.ImportFrom):
            if node.module not in SAFE_IMPORTS - {"bistro"}:
                raise PermissionError("The proxy sandbox imports bistro and pure data modules only")
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if node.attr in MUTATING_OPS:
                raise PermissionError(f"Stage bistro.{node.attr} with proxy_stage, then approve and call proxy_execute")
            if isinstance(node.value, ast.Name) and node.value.id in bistro_names:
                if node.attr.startswith("_") or node.attr in BLOCKED_CALLS:
                    raise PermissionError(f"bistro.{node.attr} is not available to a proxy agent")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in BLOCKED_CALLS:
            raise PermissionError(f"{node.func.id} is not available to a proxy agent")
    return code


def _action_hash(action: dict) -> str:
    raw = json.dumps(action, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _page_action(action_id, inputs: dict) -> dict:
    """Bind approval to the callback, its resolved non-secret inputs and its callback chain."""
    from .. import agent_link
    schema = agent_link._schema()
    found = [d for d in schema["deps"] if str(d["id"]) == str(action_id) or d.get("n") == action_id]
    if len(found) != 1:
        raise ValueError("Choose an exact, unique action id from catalog()")
    dep = found[0]
    if agent_link.action_level(dep, schema) == "person":
        raise PermissionError("This action belongs to the person on the page")
    supplied = {int(k): v for k, v in (inputs or {}).items()}
    if set(supplied) - set(dep["in"]):
        raise ValueError("Inputs must belong to this action")
    saved = agent_link.host().STATE["runner"].values.get("desk", {})
    resolved = {}
    components = {}
    for cid in dep["in"]:
        component = schema["comps"].get(str(cid))
        if not isinstance(component, dict):
            raise ValueError(f"Unknown page input: {cid}")
        value = supplied.get(cid, saved.get(cid, saved.get(str(cid), component.get("p", {}).get("value"))))
        if agent_link._secret_component(component):
            value = ""
        elif cid not in supplied and value is None and component.get("t") in ("textbox", "code"):
            # An omitted optional text control keeps its live null default. Explicit null input is still invalid.
            pass
        else:
            agent_link._validate_value(component, value)
        resolved[str(cid)] = copy_value(value)
        components[str(cid)] = {k: component.get(k) for k in ("t", "p")}
    chain = []
    def walk(current):
        for nxt in schema["deps"]:
            if nxt.get("after") == current["id"] and not nxt.get("fail"):
                chain.append(nxt["id"])
                components[str(nxt["id"])] = {"callback": nxt}
                walk(nxt)
    walk(dep)
    if chain:
        raise PermissionError("Chained page callbacks require a separately approved immutable plan")
    input_labels = {str(cid): schema["comps"].get(str(cid), {}).get("p", {}).get("label") or str(cid)
                    for cid in dep["in"]}
    dep_ids = {int(i) for i in [*dep["in"], *dep["out"], *(t for t, _ in dep.get("tg", []))]}
    target_ids = {int(t) for t, _ in dep.get("tg", [])}
    def module_ids(value):
        ids = set()
        if isinstance(value, int):
            ids.add(value)
        elif isinstance(value, list):
            for item in value:
                ids.update(module_ids(item))
        elif isinstance(value, dict):
            for key in ("items", "outputs", "stage", "bar", "primary", "sections", "pages"):
                if key in value:
                    ids.update(module_ids(value[key]))
        return ids
    # Callback targets are module-specific; shared credential/model controls are not.
    module = next((m.get("key", "") for m in schema.get("modules", []) if target_ids & module_ids(m)), "")
    if not module:
        module = next((m.get("key", "") for m in schema.get("modules", []) if dep_ids & module_ids(m)), "")
    fingerprint = hashlib.sha256(json.dumps({"action": dep, "components": components, "chain": chain},
                                            sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()[:16]
    return {"type": "action", "action_id": dep["id"], "callback": dep.get("n") or "", "module": module,
            "inputs": resolved, "input_labels": input_labels, "supplied": sorted(supplied),
            "chain": chain, "schema_sha": fingerprint}


def copy_value(value):
    import copy
    return copy.deepcopy(value)


def normalize_action(value: dict) -> dict:
    if not isinstance(value, dict):
        raise ValueError("An action must be an object")
    kind = value.get("type")
    if kind == "op":
        name, args = value.get("name"), value.get("args") or {}
        from .. import ops
        if not isinstance(name, str) or name not in ops._FUNCS:
            raise ValueError("Choose an existing operator function from bistro_api")
        if name.startswith("proxy_") or name in {"run", "close", "config", "set_config"}:
            raise ValueError("Proxy control functions cannot be staged as experiments")
        if not isinstance(args, dict):
            raise ValueError("Operator action args must be an object")
        return {"type": "op", "name": name, "args": args}
    if kind == "action":
        if value.get("action_id") in (None, ""):
            raise ValueError("Choose a discovered page action id")
        inputs = value.get("inputs") or {}
        if not isinstance(inputs, dict):
            raise ValueError("Page action inputs must be an object")
        return _page_action(value["action_id"], inputs)
    if kind == "request":
        path, body = value.get("path"), value.get("body") or {}
        if not isinstance(path, str) or not path.startswith("/api/") or "?" in path:
            raise ValueError("Choose an exact /api/ route")
        if not isinstance(body, dict):
            raise ValueError("A route body must be an object")
        return {"type": "request", "path": path, "body": body}
    if kind == "tool":
        name, args = value.get("name"), value.get("args") or {}
        tool = _extension_tool(name)
        if tool is None:
            raise ValueError("Choose a selected skill or MCP tool")
        if not isinstance(args, dict):
            raise ValueError("Tool action args must be an object")
        schema_sha = hashlib.sha256(json.dumps(tool.schema, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
        return {"type": "tool", "name": name, "source": tool.source, "schema_sha": schema_sha, "args": args}
    raise ValueError("Action type is op, action, request or tool")


def _extension_tool(name: str, source: str = "", schema_sha: str = ""):
    from ..extensions import REGISTRY
    for tool in REGISTRY.snapshot():
        if tool.schema["function"]["name"] != name or not (tool.source == "skills" or tool.source.startswith("mcp:")):
            continue
        if source and tool.source != source:
            continue
        digest = hashlib.sha256(json.dumps(tool.schema, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
        if schema_sha and digest != schema_sha:
            continue
        return tool
    return None


@dataclass
class Action:
    id: str
    title: str
    objective: str
    measures: list[str]
    spec: dict
    sha: str
    state: str = "pending"
    created: float = field(default_factory=time.time)
    updated: float = field(default_factory=time.time)
    result: Any = None
    error: str = ""

    def public(self) -> dict:
        return {"id": self.id, "title": safe(projects.clean(self.title)),
                "objective": safe(projects.clean(self.objective)), "measures": safe(projects.clean(self.measures)),
                "action": safe(projects.clean(self.spec)), "sha": self.sha, "state": self.state,
                "created": self.created, "updated": self.updated, "result": safe(projects.clean(self.result)),
                "error": safe(projects.clean(self.error))}

    def summary(self) -> dict:
        return {"id": self.id, "title": safe(projects.clean(self.title)),
                "objective": safe(projects.clean(self.objective)), "measures": safe(projects.clean(self.measures)),
                "action": safe(projects.clean(self.spec)), "sha": self.sha, "state": self.state,
                "created": self.created, "updated": self.updated, "error": safe(projects.clean(self.error))}


@dataclass
class Measurement:
    name: str
    value: Any
    unit: str
    context: dict
    created: float = field(default_factory=time.time)

    def public(self) -> dict:
        return {"name": safe(projects.clean(self.name)), "value": safe(projects.clean(self.value)),
                "unit": safe(projects.clean(self.unit)), "context": safe(projects.clean(self.context)),
                "created": self.created}


@dataclass
class ProxySession:
    id: str
    model: str
    task: str
    deadline: float
    course_id: str = ""
    course_title: str = ""
    state: str = "running"
    activity: str = "Connecting"
    output: str = ""
    error: str = ""
    reported: bool = False
    required_steps: list[str] = field(default_factory=list)
    requirements: dict[str, dict] = field(default_factory=dict)
    completed_steps: list[str] = field(default_factory=list)
    actions: list[Action] = field(default_factory=list)
    measurements: list[Measurement] = field(default_factory=list)
    jobs: list[str] = field(default_factory=list)
    job_kinds: dict[str, str] = field(default_factory=dict)
    created: float = field(default_factory=time.time)
    updated: float = field(default_factory=time.time)
    condition: threading.Condition = field(default_factory=threading.Condition, repr=False)
    cancel: threading.Event = field(default_factory=threading.Event, repr=False)
    executing: threading.Event = field(default_factory=threading.Event, repr=False)

    def touch(self) -> None:
        self.updated = time.time()

    @staticmethod
    def _matches(actual, expected) -> bool:
        if isinstance(expected, dict):
            return isinstance(actual, dict) and all(key in actual and ProxySession._matches(actual[key], value)
                                                  for key, value in expected.items())
        return actual == expected

    def step_complete(self, step: str, for_report: bool = False) -> bool:
        requirement = self.requirements.get(step) or {}
        if requirement.get("report"):
            return for_report or self.reported
        if not requirement:
            return step in self.completed_steps
        for wanted in requirement.get("ops") or []:
            if not any(a.state == "done" and a.spec.get("type") == "op"
                       and a.spec.get("name") == wanted.get("name")
                       and self._matches(a.spec.get("args") or {}, wanted.get("args") or {})
                       for a in self.actions):
                return False
        for wanted in requirement.get("actions") or []:
            if not any(a.state == "done" and a.spec.get("type") == "action"
                       and a.spec.get("module") == wanted.get("module")
                       and a.spec.get("callback") == wanted.get("callback")
                       for a in self.actions):
                return False
        measured = {m.name for m in self.measurements}
        return all(name in measured for name in requirement.get("measurements") or [])

    def public(self) -> dict:
        clean = lambda value: safe(projects.clean(value))
        return {"id": self.id, "model": clean(self.model), "task": clean(self.task), "course_id": self.course_id,
                "course_title": clean(self.course_title), "state": self.state, "activity": clean(self.activity),
                "output": clean(self.output[-16_000:]), "error": clean(self.error),
                "required_steps": clean(self.required_steps), "completed_steps": clean(self.completed_steps),
                "step_status": {step: self.step_complete(step) for step in self.required_steps},
                "actions": [a.summary() for a in self.actions[-40:]],
                "measurements": [m.public() for m in self.measurements[-60:]], "jobs": clean(self.jobs[-40:]),
                "job_kinds": clean(dict(self.job_kinds)), "created": self.created, "updated": self.updated}


class Sessions:
    def __init__(self):
        self.lock = threading.RLock()
        self.items: dict[str, ProxySession] = {}
        self.last: dict | None = None

    def register(self, connection: dict) -> ProxySession:
        course = projects.get()
        if course is None:
            raise ValueError("Select a Course before starting an OpenRouter proxy agent")
        if not course.get("recording"):
            raise ValueError("Resume recording in the selected Course before starting a proxy agent")
        model = str(connection.get("model") or "").strip()
        if model and not model.startswith("openrouter:"):
            model = "openrouter:" + model
        if not model or model == "openrouter:":
            raise ValueError("Choose an OpenRouter model")
        required = [str(x).strip()[:120] for x in connection.get("required_steps") or [] if str(x).strip()][:50]
        raw_requirements = connection.get("requirements") or {}
        if not isinstance(raw_requirements, dict):
            raise ValueError("requirements must be an object keyed by required step")
        requirements = {str(k): v for k, v in raw_requirements.items() if str(k) in required and isinstance(v, dict)}
        session = ProxySession(id=str(connection["id"]), model=model, task=str(connection.get("task") or ""),
                               deadline=float(connection.get("deadline") or time.monotonic() + 120),
                               course_id=course["id"], course_title=course.get("title", ""),
                               required_steps=list(dict.fromkeys(required)), requirements=requirements,
                               cancel=connection.get("cancel") or threading.Event())
        with self.lock:
            existing = self.items.get(session.id)
            if existing is not None:
                existing.model, existing.task, existing.deadline = session.model, session.task, session.deadline
                existing.course_id, existing.course_title = session.course_id, session.course_title
                existing.required_steps, existing.requirements = session.required_steps, session.requirements
                self.publish(existing)
                return existing
            self.items[session.id] = session
        self.publish(session)
        return session

    def get(self, sid: str) -> ProxySession:
        with self.lock:
            session = self.items.get(str(sid))
        if session is None:
            raise ValueError("No OpenRouter proxy session with that id")
        return session

    def current(self, client: str) -> ProxySession:
        return self.get(client)

    def publish(self, session: ProxySession) -> None:
        value = {"session": session.public()}
        with self.lock:
            if value == self.last:
                return
            self.last = value
        from ..lean import state
        state.publish("proxy_agent", value)

    def set_state(self, session: ProxySession, state: str, activity: str = "") -> None:
        with session.condition:
            session.state = state
            if activity:
                session.activity = activity[:240]
            session.touch()
            session.condition.notify_all()
        self.publish(session)

    def append_output(self, session: ProxySession, text: str) -> None:
        if not text:
            return
        with session.condition:
            session.output = (session.output + safe(text))[-32_000:]
            session.touch()
        self.publish(session)

    def activity(self, session: ProxySession, text: str) -> None:
        text = safe(str(text or ""))[:240]
        with session.condition:
            if session.activity == text:
                return
            session.activity = text
            session.touch()
        self.publish(session)

    def live_jobs(self, session: ProxySession) -> list[str]:
        from ..merge import jobs as merge_jobs
        from ..train import jobs as train_jobs
        live = []
        for job_id in session.jobs:
            try:
                if session.job_kinds.get(job_id) == "athanor":
                    running = bool(merge_jobs.events(job_id).get("running"))
                else:
                    running = train_jobs.get(job_id, 0, limit=0)["status"].get("state") in train_jobs.LIVE
            except ValueError:
                continue
            if running:
                live.append(job_id)
        return live

    def wait_idle(self, session: ProxySession, seconds: float = 6.0) -> bool:
        deadline = time.monotonic() + max(0.0, seconds)
        while session.executing.is_set() and time.monotonic() < deadline:
            time.sleep(0.05)
        return not session.executing.is_set()

    def stop_jobs(self, session: ProxySession) -> list[dict]:
        from ..merge import jobs as merge_jobs
        from ..train import jobs as train_jobs
        stopped = []
        for job_id in list(session.jobs):
            kind = session.job_kinds.get(job_id, "train")
            try:
                result = merge_jobs.stop(job_id) if kind == "athanor" else train_jobs.stop(job_id)
                stopped.append({"id": job_id, "kind": kind, "result": safe(result)})
            except Exception as exc:
                stopped.append({"id": job_id, "kind": kind, "error": safe(f"{type(exc).__name__}: {exc}")})
        return stopped

    def wait_running(self, session: ProxySession) -> bool:
        with session.condition:
            while session.state == "paused" and not session.cancel.is_set() \
                    and time.monotonic() < session.deadline:
                session.condition.wait(min(1.0, max(0.0, session.deadline - time.monotonic())))
            return not session.cancel.is_set() and session.state != "stopped" and time.monotonic() < session.deadline

    def pause(self, session: ProxySession) -> dict:
        if session.state not in LIVE:
            raise ValueError("The proxy session is not live")
        self.set_state(session, "paused", "Paused by the person")
        return session.public()

    def resume(self, session: ProxySession) -> dict:
        if session.state != "paused":
            raise ValueError("The proxy session is not paused")
        pending = any(a.state == "pending" for a in session.actions)
        self.set_state(session, "awaiting_approval" if pending else "running",
                       "Waiting for approval" if pending else "Resumed by the person")
        return session.public()

    def approve(self, session: ProxySession, action_id: str) -> dict:
        action = self.action(session, action_id)
        if action.state != "pending":
            raise ValueError("Only a pending action can be approved")
        with session.condition:
            action.state = "approved"
            action.updated = time.time()
            if session.state != "paused":
                session.state = "awaiting_approval"
            session.activity = f"Approved · {action.title}"
            session.touch()
            session.condition.notify_all()
        self.publish(session)
        return action.public()

    def reject(self, session: ProxySession, action_id: str) -> dict:
        action = self.action(session, action_id)
        if action.state != "pending":
            raise ValueError("Only a pending action can be rejected")
        with session.condition:
            action.state = "rejected"
            action.updated = time.time()
            session.activity = f"Rejected · {action.title}"
            session.touch()
            session.condition.notify_all()
        self.publish(session)
        return action.public()

    def stopped(self, session: ProxySession) -> None:
        session.cancel.set()
        with session.condition:
            if session.state not in {"done", "error", "stopped"}:
                session.state = "stopped"
            session.activity = "Stopped by the person"
            session.touch()
            session.condition.notify_all()
        self.publish(session)

    def action(self, session: ProxySession, action_id: str) -> Action:
        action = next((a for a in session.actions if a.id == str(action_id)), None)
        if action is None:
            raise ValueError("Unknown staged action")
        return action

    def stage(self, session: ProxySession, title: str, action: dict, objective: str = "",
              measures: list[str] | None = None) -> dict:
        if session.reported:
            raise PermissionError("This proxy session has already reported and is closed to new actions")
        title = safe(projects.clean(str(title or "").strip()))
        if not title or len(title) > 160:
            raise ValueError("Give the staged action a title of at most 160 characters")
        objective = safe(projects.clean(str(objective or "").strip()))[:4000]
        measures = [safe(projects.clean(str(x).strip()))[:100] for x in (measures or [])
                    if safe(projects.clean(str(x).strip()))][:16]
        spec = normalize_action(action)
        staged = Action(id="act_" + uuid.uuid4().hex[:12], title=title, objective=objective, measures=measures,
                        spec=spec, sha=_action_hash(spec))
        with session.condition:
            session.actions.append(staged)
            session.state = "paused" if session.state == "paused" else "awaiting_approval"
            session.activity = f"Awaiting approval · {title}"
            session.touch()
            session.condition.notify_all()
        self._course(session, "Stage", {"action": staged.public(), "objective": objective, "measures": measures})
        self.publish(session)
        return staged.public()

    def execute(self, session: ProxySession, action_id: str) -> dict:
        from .. import ops
        if session.reported:
            raise PermissionError("This proxy session has already reported and is closed")
        action = self.action(session, action_id)
        with session.condition:
            while action.state == "pending" and not session.cancel.is_set() \
                    and time.monotonic() < session.deadline:
                if session.state == "paused":
                    return {"ok": False, "status": "paused", "action_id": action.id,
                            "error": "The person paused this proxy session"}
                session.state = "awaiting_approval"
                session.activity = f"Awaiting approval · {action.title}"
                session.condition.wait(min(1.0, max(0.0, session.deadline - time.monotonic())))
                self.publish(session)
            if session.cancel.is_set() or session.state == "stopped":
                raise PermissionError("The person stopped this proxy session")
            if time.monotonic() >= session.deadline:
                raise PermissionError("The proxy connection reached its time limit")
            if action.state == "rejected":
                return {"ok": False, "status": "rejected", "action_id": action.id,
                        "error": "The person rejected this staged action; revise and stage a new one"}
            if action.state == "paused":
                return {"ok": False, "status": "paused", "action_id": action.id,
                        "error": "The person paused this proxy session"}
            if action.state != "approved":
                raise PermissionError("The person has not approved this exact staged action")
            if session.state == "paused":
                return {"ok": False, "status": "paused", "action_id": action.id,
                        "error": "The person paused this proxy session"}
            action.state = "running"
            action.updated = time.time()
            session.state = "running"
            session.activity = f"Running · {action.title}"
            session.touch()
        session.executing.set()
        self.publish(session)
        started = time.monotonic()
        try:
            ops.check_cancelled()
            if action.spec["type"] == "op":
                name = action.spec["name"]
                fn, level, _stub = ops._FUNCS[name]
                ops._need(level, ops.config()["level"])
                result = fn(**action.spec["args"])
                own_path = "/api/athanor/start" if name == "athanor_start" else f"/api/proxy/{name}"
                ops.own_result(own_path, result)
            elif action.spec["type"] == "action":
                from .. import agent_link
                current = _page_action(action.spec["action_id"], {})
                if (current["schema_sha"] != action.spec["schema_sha"] or current["chain"] != action.spec["chain"]
                        or any(current["inputs"].get(cid) != value for cid, value in action.spec["inputs"].items()
                               if int(cid) not in action.spec.get("supplied", []))):
                    raise PermissionError("The page action or its resolved inputs changed; stage a new exact action")
                schema = agent_link._schema()
                saved = agent_link.host().STATE["runner"].values.get("desk", {})
                supplied = {}
                for cid, value in action.spec["inputs"].items():
                    component = schema["comps"].get(str(cid))
                    if not isinstance(component, dict):
                        raise ValueError(f"Unknown page input: {cid}")
                    if agent_link._secret_component(component):
                        continue
                    page_value = saved.get(int(cid), saved.get(str(cid), component.get("p", {}).get("value")))
                    if page_value != value:
                        supplied[cid] = value
                result = ops.action(action.spec["action_id"], supplied)
                ops.own_result("/api/proxy/action", result)
            elif action.spec["type"] == "request":
                result = ops.request(action.spec["path"], action.spec["body"])
                ops.own_result(action.spec["path"], result)
            else:
                from ..extensions import REGISTRY
                if _extension_tool(action.spec["name"], action.spec.get("source", ""),
                                   action.spec.get("schema_sha", "")) is None:
                    raise PermissionError("That exact selected skill or MCP tool is no longer available")
                result = REGISTRY.call(action.spec["name"], action.spec["args"])
                ops.own_result("/api/proxy/tool", result)
            if isinstance(result, dict):
                job = result.get("id")
                if not job and isinstance(result.get("job"), dict):
                    job = result["job"].get("id")
                elif not job and isinstance(result.get("job"), str):
                    job = result["job"]
                if job and str(job) not in session.jobs:
                    job = str(job)
                    session.jobs.append(job)
                    spec = action.spec
                    kind = "athanor" if ((spec["type"] == "op" and spec.get("name") == "athanor_start") or
                                         (spec["type"] == "request" and spec.get("path") == "/api/athanor/start")) else "train"
                    session.job_kinds[job] = kind
            if session.cancel.is_set():
                raise PermissionError("The person stopped this proxy session")
            result = safe(result)
            action.result = result
            action.state = "done"
            action.error = ""
            duration = round(time.monotonic() - started, 3)
            self._course(session, "Run", {"action_id": action.id, "title": action.title, "result": result,
                                           "seconds": duration})
            return {"ok": True, "status": "done", "action_id": action.id, "seconds": duration, "result": result}
        except Exception as exc:
            action.state = "error"
            action.error = safe(f"{type(exc).__name__}: {exc}")[-4000:]
            action.updated = time.time()
            self._course(session, "Run failed", {"action_id": action.id, "title": action.title,
                                                 "error": action.error})
            return {"ok": False, "status": "error", "action_id": action.id, "error": action.error}
        finally:
            session.executing.clear()
            session.touch()
            self.publish(session)

    def wait(self, session: ProxySession, job_id: str, seconds: float = 60) -> dict:
        from ..merge import jobs as merge_jobs
        from ..train import jobs as train_jobs
        if isinstance(job_id, dict):
            job_id = job_id.get("id") or job_id.get("job") or ""
        job_id = str(job_id)
        kind = session.job_kinds.get(job_id, "")
        end = time.monotonic() + max(0.0, min(float(seconds), 600.0))
        while True:
            if not self.wait_running(session):
                return {"status": session.state, "job": job_id}
            if kind == "athanor":
                got = merge_jobs.events(job_id)
                status, live = got, bool(got.get("running"))
                last = next((e for e in reversed(got.get("events") or []) if e.get("kind") not in ("done", "error", "stopped")), {})
                detail = last.get("text") or last.get("kind") or got.get("state", "")
                self.activity(session, f"ATHANOR {got.get('spec', {}).get('kind', 'job')} · {got.get('state')} · {detail}")
            else:
                try:
                    got = train_jobs.get(job_id, 0, limit=0)
                    status = got["status"]
                    live = status.get("state") in train_jobs.LIVE
                    step = status.get("step")
                    total = status.get("max_steps")
                    progress = f" · step {step}/{total}" if step is not None and total else ""
                    self.activity(session, f"{str(status.get('kind') or 'Job').title()} · {status.get('state', '')}"
                                  f"{(' · ' + str(status.get('phase'))) if status.get('phase') else ''}{progress}")
                except ValueError:
                    got = merge_jobs.events(job_id)
                    session.job_kinds[job_id] = kind = "athanor"
                    status, live = got, bool(got.get("running"))
                    last = next((e for e in reversed(got.get("events") or []) if e.get("kind") not in ("done", "error", "stopped")), {})
                    self.activity(session, f"ATHANOR {got.get('spec', {}).get('kind', 'job')} · {got.get('state')} · "
                                          f"{last.get('text') or last.get('kind') or ''}")
            if not live or time.monotonic() >= end:
                return safe(status)
            time.sleep(0.5)

    def record(self, session: ProxySession, name: str, value: Any, unit: str = "", context: dict | None = None) -> dict:
        name = safe(projects.clean(str(name or "").strip()))
        if not name or len(name) > 160:
            raise ValueError("Name the measurement in at most 160 characters")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("Measurements must be finite")
        try:
            _json(value)
        except (TypeError, ValueError):
            raise ValueError("Measurements must be JSON-shaped data") from None
        context = context or {}
        if not isinstance(context, dict):
            raise ValueError("Measurement context must be an object")
        reading = Measurement(name=name, value=value, unit=safe(projects.clean(str(unit or "")))[:40],
                              context=safe(projects.clean(context)))
        with session.condition:
            session.measurements.append(reading)
            session.activity = f"Measured · {name}"
            session.touch()
        self._course(session, "Measurement", reading.public())
        self.publish(session)
        return reading.public()

    def report(self, session: ProxySession, text: str, completed_steps=None) -> dict:
        text = safe(projects.clean(str(text or "").strip()))
        if not text or len(text) > 24_000:
            raise ValueError("Write a report of at most 24,000 characters")
        if completed_steps is not None and not isinstance(completed_steps, (list, tuple)):
            raise ValueError("completed_steps must be a list of step names")
        completed = [str(x).strip()[:120] for x in (completed_steps or []) if str(x).strip()]
        missing = [step for step in session.required_steps if step not in completed]
        unproven = [step for step in session.required_steps if step in completed
                    and session.requirements.get(step)
                    and not session.step_complete(step, for_report=True)]
        if missing or unproven:
            detail = []
            if missing:
                detail.append("missing: " + ", ".join(missing))
            if unproven:
                detail.append("no real action/measurement evidence: " + ", ".join(unproven))
            raise ValueError("The report is incomplete; " + "; ".join(detail))
        if any(a.state not in {"done", "error", "rejected"} for a in session.actions) or self.live_jobs(session):
            raise ValueError("Wait for every staged action and job to reach a terminal state before reporting")
        session.completed_steps = list(dict.fromkeys(completed))
        self._course(session, "Report", {"text": text, "completed_steps": session.completed_steps})
        self.append_output(session, text)
        session.reported = True
        return {"ok": True, "course_id": session.course_id}

    def tool_result(self, session: ProxySession, name: str, result: Any) -> None:
        self._course(session, "Tool", {"tool": name, "result": safe(result)})

    def _course(self, session: ProxySession, action: str, state: dict) -> None:
        course = projects.get(session.course_id)
        if course is None:
            raise ValueError("The selected Course is unavailable; reconnect its folder")
        if not course.get("recording"):
            raise PermissionError("The selected Course is paused; resume recording before the proxy continues")
        artifacts = []
        if action in {"Run", "Tool", "Measurement"}:
            def add_ref(item):
                if not isinstance(item, str) or not item:
                    return
                ref = safe(item)
                if ref.startswith(("<host path omitted", "/api/")):
                    return
                if not (ref.startswith(("/work", "/datasets", "/artifacts", "/jobs", "athanor/", "saes/", "nlas/"))
                        or ("/" in ref and not any(ch.isspace() for ch in ref))):
                    return
                if ref and ref not in {a["path"] for a in artifacts}:
                    artifacts.append({"path": ref, "kind": "reference"})
            def collect(value):
                if isinstance(value, dict):
                    if value.get("type") in {"file", "image", "audio", "video"}:
                        add_ref(value.get("value"))
                    for key, item in value.items():
                        if key in {"path", "file", "destination", "artifact", "checkpoint"}:
                            add_ref(item)
                        else:
                            collect(item)
                elif isinstance(value, list):
                    for item in value:
                        collect(item)
            collect(state)
            if action == "Measurement":
                add_ref(state.get("value"))
        event = {"id": statefiles.new_id(), "course_id": session.course_id, "module": "proxy",
                 "action": action, "kind": "experiment" if action != "Tool" else "probe",
                 "state": safe(state), "artifacts": artifacts, "time": time.time(), "workspace": {}}
        projects.accept([event])


SESSIONS = Sessions()
