"""The operator channel: how outside agents (coding agents, scripts, other apps) drive Bistro.

An agent sends Python. It runs in a Monty sandbox (no network, no host imports, no shell). The only way out of the
sandbox is the `bistro` module, whose functions the host answers. Each function needs a privilege level, and the
person sets the level here (Terminal → Agents), never the agent:

    off      nothing answers
    observe  read methods, targets, datasets, jobs, recipes, artifacts; check specs
    operate  + local training runs, stop, recipes and datasets written to the app's folders, the ATELIER draft
    spend    + paid remote machines (RunPod, Colab) within the person's caps on hours and dollars
    admin    + Hub uploads, forgetting jobs, deleting the app's datasets and recipes

Folders: the app's datasets (read-only, writable from operate), adapters and jobs (read-only) are mounted at
/datasets, /artifacts and /jobs; folders the person adds are mounted at /work, /work2, … read-only or read-write.

The levels bind what reaches Bistro through this channel (the MCP server, `python -m bistro_local.ops`, or
`POST /api/ops/run` with the token). An agent that also has an unrestricted shell on this Mac is outside any app's
control; give such an agent only the MCP tool, or confine it with its own sandbox.

Every run is recorded in `<settings>/ops_log.jsonl` (code, calls, outcome), which the terminal's Agents view shows.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import secrets
import threading
import time
from pathlib import Path

from . import paths

LEVELS = ["off", "observe", "operate", "spend", "admin"]
CONFIG = paths.SETTINGS_DIR / "ops.json"
LOG = paths.SETTINGS_DIR / "ops_log.jsonl"
DEFAULT = {"level": "off", "token": "", "folders": [], "max_hours": 1.0, "max_usd": 2.0, "max_seconds": 120}
_LOCK = threading.RLock()
_POOL = {"monty": None}
_LOCAL = threading.local()
_CALLS: dict[str, dict] = {}


def check_cancelled():
    rec = getattr(_LOCAL, "call", None)
    if rec and (rec["cancel"].is_set() or time.monotonic() >= rec["deadline"]):
        raise PermissionError("The person stopped this agent call, or its time limit expired")
    if rec:
        from .proxy_agent.core import SESSIONS
        session = SESSIONS.items.get(rec["client"])
        if session is not None and session.state == "paused":
            raise PermissionError("The person paused this proxy session")


def activity(text):
    check_cancelled()
    rec = getattr(_LOCAL, "call", None)
    if rec:
        from . import agent_link
        agent_link.note(rec["client"], text)


def own_result(path, result):
    rec = getattr(_LOCAL, "call", None)
    if rec:
        from . import agent_link
        agent_link.owned_job(rec["client"], path, result)


def cancel_calls(client=None):
    """Cancel only workers currently checked out to these operator calls."""
    with _LOCK:
        for rec in list(_CALLS.values()):
            if client is not None and rec["client"] != client: continue
            rec["cancel"].set()
            pid = rec.get("worker_pid")
            if pid:
                try:
                    import psutil
                    process = psutil.Process(pid)
                    if process.create_time() == rec.get("worker_birth"):
                        process.terminate()
                except (OSError, psutil.Error): pass


def close():
    cancel_calls()
    with _LOCK:
        pool, _POOL["monty"] = _POOL["monty"], None
    if pool is not None: pool.__exit__(None, None, None)


# ── the person's settings ──────────────────────────────────────────────────────────────────────────────────────────
def config() -> dict:
    try:
        c = json.loads(CONFIG.read_text())
    except (OSError, ValueError):
        c = {}
    c = {**DEFAULT, **{k: v for k, v in c.items() if k in DEFAULT}}
    if c["level"] not in LEVELS:
        c["level"] = "off"
    if not c["token"]:   # first call: concurrent requests would each write the file through one shared temp name
        with _LOCK:
            try:
                c["token"] = json.loads(CONFIG.read_text()).get("token") or ""
            except (OSError, ValueError):
                pass
            if not c["token"]:
                c["token"] = "bst_" + secrets.token_urlsafe(24)
                _write(c)
    return c


def _write(c: dict) -> None:
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    tmp = CONFIG.with_suffix(".tmp")
    tmp.write_text(json.dumps(c, indent=1))
    tmp.chmod(0o600)
    tmp.replace(CONFIG)


def set_config(patch: dict) -> dict:
    """Called by the page only (Terminal → Agents)."""
    with _LOCK:
        c = config()
        previous_level, previous_folders = c["level"], c["folders"]
        if "level" in patch and patch["level"] in LEVELS:
            c["level"] = patch["level"]
        if "folders" in patch:
            out = []
            for f in patch["folders"] or []:
                p = Path(str(f.get("path") if isinstance(f, dict) else f)).expanduser()
                if p.is_dir():
                    out.append({"path": str(p.resolve()), "write": bool(f.get("write")) if isinstance(f, dict) else False})
            c["folders"] = out
        for k, lo, hi in (("max_hours", 0.1, 24.0), ("max_usd", 0.0, 100.0), ("max_seconds", 5, 600)):
            if k in patch:
                value = float(patch[k])
                if not math.isfinite(value): raise ValueError(f"{k} must be a finite number")
                c[k] = max(lo, min(value, hi))
        if patch.get("new_token"):
            c["token"] = "bst_" + secrets.token_urlsafe(24)
        _write(c)
        if LEVELS.index(c["level"]) < LEVELS.index(previous_level) or c["folders"] != previous_folders:
            # Monty's file mounts were captured at checkout; revoke those workers too.
            cancel_calls()
        if c["level"] == "off" or patch.get("new_token"):
            cancel_calls()
            from . import agent_link
            for session in agent_link.status()["sessions"]:
                if session["state"] in agent_link.LIVE: agent_link.stop(session["id"])
        return c


def public(c: dict | None = None) -> dict:
    """What the page shows (the token only on request; it is a secret)."""
    c = c or config()
    return {k: v for k, v in c.items() if k != "token"} | {"levels": LEVELS, "describe": DOC,
                                                         "mcp": mcp_entry(), "log": recent(30)}


def token_ok(header: str) -> bool:
    got = (header or "").removeprefix("Bearer ").strip()
    if not got: return False
    from . import agent_link
    return secrets.compare_digest(got, config()["token"]) or agent_link.session_for_token(got) is not None


# ── the functions agents call ──────────────────────────────────────────────────────────────────────────────────────
_FUNCS: dict[str, tuple] = {}


def op(level: str, stub: str):
    def wrap(fn):
        _FUNCS[fn.__name__] = (fn, level, stub)
        return fn
    return wrap


def _need(level: str, have: str) -> None:
    if LEVELS.index(have) < LEVELS.index(level):
        raise PermissionError(f"this needs the '{level}' level; the person set '{have}' (Terminal → Agents)")


def _api():
    from .train import api
    return api


@op("observe", "def methods(family: str | None = None) -> list[dict]: ...")
def methods(family=None):
    """Training methods: id, name, family, backends (frameworks), the data kinds each takes."""
    from .train import methods as Mt
    return [{"id": m["id"], "name": m["label"], "family": m["family"], "summary": m["summary"], "data": m["data"],
             "backends": sorted(m["backends"]), "needs": m["needs"], "generates": m["generates"], "source": m["source"]}
            for m in Mt.METHODS if not family or m["family"] == family]


@op("observe", "def fields(method: str, framework: str = 'torch') -> list[dict]: ...")
def fields(method, framework="torch"):
    """The settings that apply to a method on a framework: id, label, kind, default, choices, help."""
    from .train import methods as Mt
    spec = {"method": method}
    names = Mt.named_choices()
    out = []
    for f in Mt.FIELDS:
        if not Mt.applies(f, spec, framework):
            continue
        ch = f.get("choices")
        if isinstance(ch, dict):
            ch = ch.get(framework)
        if isinstance(ch, str):
            ch = names.get(ch, ch)
        out.append({k: v for k, v in {"id": f["key"], "label": f.get("label"), "type": f.get("type"),
                                      "default": f.get("default"), "stage": f.get("stage"), "info": f.get("info"),
                                      "group": f.get("group"), "choices": ch, "when": f.get("when"),
                                      "min": f.get("min"), "max": f.get("max")}.items() if v not in (None, "")})
    return out


@op("observe", "def targets() -> dict: ...")
def targets():
    """Devices on this machine and remote machines (RunPod, Colab) the person is signed in to, with prices."""
    return _api()._targets()


@op("observe", "def inspect(data: str, subset: str = '', split: str = 'train', method: str | None = None) -> dict: ...")
def inspect(data, subset="", split="train", method=None):
    """A Hub dataset id or a file in the mounted folders: its kind, columns, sample rows and how a method reads it."""
    return _api().inspect({}, {"data": _host_path(data), "subset": str(subset), "split": str(split), "method": method})


@op("observe", "def check(spec: dict) -> dict: ...")
def check(spec):
    """Fill defaults and resolve the backend; returns {spec, errors, warnings, applied}. Nothing runs."""
    return _api().check({}, {"spec": _spec_paths(spec)})


@op("observe", "def jobs(limit: int = 20) -> list[dict]: ...")
def jobs(limit=20):
    from .train import jobs as J
    return J.listing(int(limit))


@op("observe", "def job(id: str, since: int = 0) -> dict: ...")
def job(id, since=0):   # noqa: A002
    """A run's status and its events after byte offset `since` (pass back `offset` to continue)."""
    from .train import jobs as J
    return J.get(id, int(since), limit=400)


@op("observe", "def wait(id: str, seconds: float = 60) -> dict: ...")
def wait(id, seconds=60):   # noqa: A002
    """Block until the run ends or `seconds` pass (within the run's time limit); returns its status."""
    from .train import jobs as J
    end = time.time() + max(0.0, min(float(seconds), float(config()["max_seconds"]) - 2))
    while True:
        check_cancelled()
        st = J.get(id, 0, limit=0)["status"]
        if st.get("state") not in J.LIVE or time.time() >= end:
            return st
        time.sleep(1.0)


@op("observe", "def recipes() -> list[dict]: ...")
def recipes():
    return _api()._recipes()


@op("observe", "def datasets() -> list[dict]: ...")
def datasets():
    """Files in the app's datasets folder (mounted at /datasets)."""
    root = paths.folder("datasets")
    return [{"path": "/datasets/" + p.relative_to(root).as_posix(), "bytes": p.stat().st_size}
            for p in sorted(root.rglob("*")) if p.is_file() and not p.name.startswith("._")][:500]


@op("observe", "def artifacts() -> list[dict]: ...")
def artifacts():
    """Trained adapters (mounted at /artifacts)."""
    root = Path(paths.ADAPTERS)
    out = []
    for p in sorted(root.glob("*")) if root.is_dir() else []:
        if p.is_dir() and not p.name.startswith("."):
            out.append({"name": p.name, "path": "/artifacts/" + p.name, "modified": p.stat().st_mtime,
                        "files": sorted(x.name for x in p.iterdir())[:20]})
    return out


@op("observe", "def draft() -> dict: ...")
def draft():
    """The ATELIER's current settings on the page (paths inside the mounts shown as /datasets/…, /work/…)."""
    d = _api().draft({}, {})
    d["spec"] = {k: (_virtual(v) if k in _PATH_KEYS else v) for k, v in (d.get("spec") or {}).items()}
    return d


@op("observe", "def level() -> str: ...")
def level():
    return config()["level"]


@op("operate", "def set_draft(spec: dict) -> dict: ...")
def set_draft(spec):
    """Replace the ATELIER's settings on the page (the person sees them change)."""
    return _api().draft({}, {"set": _spec_paths(spec), "by": "agent"})


def _guard(s: dict, c: dict) -> None:
    """The levels and caps a run's settings need: remote machines 'spend' within the person's caps, a Hub push 'admin'."""
    tgt = str(s.get("target") or "auto")
    if tgt.startswith(("runpod:", "colab:")):
        _need("spend", c["level"])
        hours = float(s.get("remote_minutes") or 60) / 60
        if hours > c["max_hours"]:
            raise PermissionError(f"the person allows at most {c['max_hours']:g} h per remote run")
        from .train import remote
        price = next((t.get("price_hr") for t in remote.targets() if t["id"] == tgt), None)
        if price is None and tgt.startswith("runpod:"):
            raise PermissionError(f"no current price for {tgt} (prices load in the background; try again shortly)")
        if price and price * hours > c["max_usd"]:
            raise PermissionError(f"{tgt} for {hours:g} h is about ${price * hours:.2f}; the cap is ${c['max_usd']:g}")
    if any(s.get(k) for k in ("push", "push_to_hub", "upload", "hf_push", "remote_code", "reward_file")):
        _need("admin", c["level"])


@op("operate", "def train(spec: dict) -> dict: ...")
def train(spec):
    """Check and start a run. Local targets need 'operate'; remote ones 'spend'; a Hub upload 'admin'."""
    s = _spec_paths(spec)
    _guard(s, config())
    got = _api().start({}, {"spec": s})
    if got.get("errors"):
        raise ValueError("; ".join(got["errors"]))
    own_result("/api/train/start", got)
    return got


@op("observe", "def checkpoints(id: str) -> list[dict]: ...")
def checkpoints(id):   # noqa: A002
    """A run's saved checkpoints: step, path (as /artifacts/… when inside a mount), whether the optimizer state was
    saved (`optimizer`) and whether the files are on this machine (`here`)."""
    from .train import jobs as J
    return [{**c, "path": _virtual(c["path"])} for c in J.checkpoints(str(id))]


@op("operate", "def fork(id: str, step: int, spec: dict | None = None) -> dict: ...")
def fork(id, step, spec=None):   # noqa: A002
    """Start a new timeline from one of a run's checkpoints. The parent's settings carry over (`spec` changes some),
    under a name of its own; the parent's folder is never written. Remote targets follow `train`'s rules."""
    got = _api().fork({}, {"id": str(id), "step": int(step), "spec": _spec_paths(spec or {})})
    s = got["spec"]
    _guard(s, config())
    out = _api().start({}, {"spec": s})
    if out.get("errors"):
        raise ValueError("; ".join(out["errors"]))
    return out


@op("observe", "def eval_tasks() -> list[dict]: ...")
def eval_tasks():
    """Benchmark tasks that evaluate() can run: built in, the person's own and fetched ones."""
    from .evals import tasks as T
    return T.catalog()


@op("operate", "def evaluate(spec: dict) -> dict: ...")
def evaluate(spec):
    """Queue an evaluation job: {model, adapter?, target?, tasks: [{task, limit?, num_fewshot?}], probes?, …}. `model`
    and `adapter` are Hub ids or mounted paths (a run's checkpoint under /artifacts works). Results: eval_results(id)."""
    from .evals import api as E
    s = dict(spec or {})
    for k in ("model", "adapter"):
        if isinstance(s.get(k), str) and s[k].strip():
            s[k] = _host_path(s[k], k)
    got = E.start({}, {"spec": s})
    if got.get("errors"):
        raise ValueError("; ".join(got["errors"]))
    own_result("/api/eval/start", got)
    return got


@op("observe", "def eval_results(id: str, task: str = '', offset: int = 0, limit: int = 50) -> dict: ...")
def eval_results(id, task="", offset=0, limit=50):   # noqa: A002
    """An evaluation job's status, results (metrics per task, probes) and a page of its scored items."""
    from .evals import api as E
    return E.results({}, {"id": str(id), "task": str(task), "offset": int(offset), "limit": int(limit)})


@op("observe", "def scan_verse(text: str) -> dict: ...")
def scan_verse(text):
    """Scansion of each line of English verse (Calliope-ts): meter, foot count, certainty in [0, 1], stress pattern."""
    from .evals import api as E
    return E.scan({}, {"text": str(text)[:20000]})


@op("observe", "def packs() -> list[dict]: ...")
def packs():
    """Optional components: id, title, kind, whether installed, version, size on disk and what needs them. Adding or
    removing a pack is done on the page (MANAGER → Components) only."""
    from . import packs as P
    keep = ("id", "title", "kind", "about", "provides", "license", "installed", "version", "bytes", "removable", "needed_by")
    return [{k: r.get(k) for k in keep} for r in P.status()]


@op("operate", "def stop(id: str) -> dict: ...")
def stop(id):   # noqa: A002
    from .train import jobs as J
    return J.stop(id)


@op("operate", "def save_recipe(name: str, spec: dict) -> list[dict]: ...")
def save_recipe(name, spec):
    return _api().recipes({}, {"save": {"name": name, "spec": spec}})["recipes"]


@op("operate", "def save_dataset(name: str, rows: list[dict] | None = None, text: str | None = None) -> dict: ...")
def save_dataset(name, rows=None, text=None):
    """Write rows (or text in any common shape: JSONL, CSV, Markdown table, transcripts) to /datasets/agents/."""
    from .train import data as D
    if text is not None:
        rows = D.from_text(text)["rows"]
    if not rows:
        raise ValueError("no rows")
    folder = paths.folder("datasets") / "agents"
    p = D.save_rows(list(rows), name, folder)
    paths.clean_appledouble(folder)
    return {"path": "/datasets/agents/" + p.name, "rows": len(rows)}


@op("admin", "def forget(id: str) -> dict: ...")
def forget(id):   # noqa: A002
    from .train import jobs as J
    return J.forget(id)


@op("admin", "def delete_recipe(name: str) -> list[dict]: ...")
def delete_recipe(name):
    return _api().recipes({}, {"delete": name})["recipes"]


@op("observe", "def catalog(module: str = '') -> dict: ...")
def catalog(module=""):
    """Every module's page controls, callback actions and JSON routes, including training, SALON and merging."""
    from . import agent_link
    return agent_link.catalog(module)


@op("observe", "def values(ids: list[int] | None = None) -> dict: ...")
def values(ids=None):
    """Current values in the same desk session as the page. Credentials and internal state are excluded."""
    from . import agent_link
    return agent_link.values(ids)


@op("operate", "def set_values(patch: dict, navigate: str | None = None) -> dict: ...")
def set_values(patch, navigate=None):
    """Set page control ids and optionally open a module; changes are visible through the control state topic."""
    from . import agent_link
    return agent_link.set_values(patch, navigate)


@op("observe", "def action(action_id: int | str, inputs: dict | None = None) -> dict: ...")
def action(action_id, inputs=None):
    """Run a discovered callback with current page values or supplied input ids. The action checks its own level."""
    from . import agent_link
    return agent_link.action(action_id, inputs)


@op("observe", "def request(path: str, body: dict | None = None) -> dict: ...")
def request(path, body=None):
    """Invoke a discovered page JSON API. The route, operation and any remote/upload spec check their levels."""
    from . import agent_link
    return agent_link.request(path, body)


@op("observe", "def presence() -> dict: ...")
def presence():
    """The connected external agent and the loaded model's parameter count (unknown is null)."""
    from . import agent_link
    return agent_link.status()["presence"]


@op("observe", "def find_action(module: str, name: str) -> dict: ...")
def find_action(module, name):
    """One exact discovered page callback and its complete labeled input schema, without a full catalog dump."""
    from . import agent_link
    schema = agent_link._schema()
    cat = agent_link.catalog(module)
    hits = [a for a in cat["actions"] if a.get("name") == name]
    if not hits:
        partial = [a for a in cat["actions"] if name.lower() in str(a.get("name") or "").lower()]
        if len(partial) == 1:
            hits = partial
    if len(hits) != 1:
        candidates = sorted({str(a.get("name")) for a in cat["actions"]})
        raise ValueError(f"Choose one exact callback name in {module}; found {len(hits)}. Candidates: {', '.join(candidates[:80])}")
    dep = next(d for d in schema["deps"] if d.get("id") == hits[0]["id"])
    action = {"id": dep["id"], "name": dep.get("n"), "inputs": dep["in"], "outputs": dep["out"],
              "targets": dep.get("tg", []), "level": agent_link.action_level(dep, schema)}
    ids = [*dep["in"], *dep["out"], *(t for t, _ in dep.get("tg", []))]
    controls = []
    for cid in dict.fromkeys(ids):
        try:
            component = agent_link._safe_component(int(cid), schema)
        except PermissionError:
            continue
        props = component.get("p") or {}
        choices = props.get("choices")
        row = {"id": int(cid), "type": component.get("t"), "label": props.get("label"),
               "value": props.get("value"), "interactive": props.get("interactive", True),
               "minimum": props.get("minimum"), "maximum": props.get("maximum")}
        if choices is not None:
            if len(choices) > 40:
                row["choice_count"] = len(choices)
            else:
                row["choices"] = choices
        controls.append(row)
    return {"action": action, "controls": controls}


@op("observe", "def proxy_status() -> dict: ...")
def proxy_status():
    """The current OpenRouter proxy session, staged actions, measurements and Course id."""
    from .proxy_agent.core import SESSIONS
    call = getattr(_LOCAL, "call", None)
    if call is None: raise ValueError("No OpenRouter proxy session is active for this call")
    return SESSIONS.current(call["client"]).public()


@op("operate", "def proxy_stage_action(module: str, callback: str, title: str, values: dict, objective: str = '', measures: list[str] | None = None) -> dict: ...")
def proxy_stage_action(module, callback, title, values, objective="", measures=None):
    """Resolve live control labels to one exact page action, then stage it for approval."""
    from .proxy_agent.core import SESSIONS
    call = getattr(_LOCAL, "call", None)
    if call is None: raise ValueError("No OpenRouter proxy session is active for this call")
    if not isinstance(values, dict):
        raise ValueError("values must be an object of live control labels and values")
    found = find_action(module, callback)
    input_ids = {int(i) for i in found["action"]["inputs"]}
    inputs = {}
    for label, value in values.items():
        hits = [c for c in found["controls"] if c.get("id") in input_ids and c.get("label") == label]
        if len(hits) != 1:
            raise ValueError(f"Choose one exact live input label for {module}.{callback}: {label}")
        inputs[str(hits[0]["id"])] = value
    return SESSIONS.stage(SESSIONS.current(call["client"]), title,
                          {"type": "action", "action_id": found["action"]["id"], "inputs": inputs},
                          objective, measures)


@op("operate", "def proxy_stage(title: str, action: dict, objective: str = '', measures: list[str] | None = None) -> dict: ...")
def proxy_stage(title, action, objective="", measures=None):
    """Record an exact experiment action in the selected Course and wait for the person's approval before execution."""
    from .proxy_agent.core import SESSIONS
    call = getattr(_LOCAL, "call", None)
    if call is None: raise ValueError("No OpenRouter proxy session is active for this call")
    return SESSIONS.stage(SESSIONS.current(call["client"]), title, action, objective, measures)


@op("operate", "def proxy_execute(action_id: str) -> dict: ...")
def proxy_execute(action_id):
    """Execute one approved staged action through its existing operator/page path; never bypasses the person's level."""
    from .proxy_agent.core import SESSIONS
    call = getattr(_LOCAL, "call", None)
    if call is None: raise ValueError("No OpenRouter proxy session is active for this call")
    return SESSIONS.execute(SESSIONS.current(call["client"]), action_id)


@op("observe", "def proxy_wait(id: str, seconds: float = 60) -> dict: ...")
def proxy_wait(id, seconds=60):
    """Wait for a training/eval job while remaining pauseable; returns its real status, never an invented result."""
    from .proxy_agent.core import SESSIONS
    call = getattr(_LOCAL, "call", None)
    if call is None: raise ValueError("No OpenRouter proxy session is active for this call")
    return SESSIONS.wait(SESSIONS.current(call["client"]), id, seconds)


@op("operate", "def proxy_stop_after(id: str, step: int = 2, seconds: float = 120) -> dict: ...")
def proxy_stop_after(id, step=2, seconds=120):
    """Watch a real training run to a metric step, then stage and execute its exact Stop action for approval."""
    from .proxy_agent.core import SESSIONS
    from .train import jobs as J
    call = getattr(_LOCAL, "call", None)
    if call is None: raise ValueError("No OpenRouter proxy session is active for this call")
    session = SESSIONS.current(call["client"])
    threshold = int(step)
    if threshold < 1:
        raise ValueError("step must be at least 1")
    end = time.monotonic() + max(0.0, min(float(seconds), 600.0))
    while True:
        check_cancelled()
        got = J.get(str(id), 0, limit=400)
        status = got["status"]
        observed = max([int(e.get("step", 0)) for e in got.get("events") or []
                        if e.get("kind") == "metric"] or [0])
        if observed >= threshold or status.get("state") not in J.LIVE or time.monotonic() >= end:
            break
        time.sleep(0.25)
    if status.get("state") not in J.LIVE:
        return {"ok": True, "status": status.get("state"), "stopped": False, "observed_step": observed}
    staged = SESSIONS.stage(session, f"Stop {id} after step {threshold}",
                            {"type": "op", "name": "stop", "args": {"id": str(id)}},
                            f"Training oversight: stop the live run after metric step {threshold}",
                            ["stopped_state", "stopped_steps"])
    return SESSIONS.execute(session, staged["id"])


@op("operate", "def proxy_record(name: str, value, unit: str = '', context: dict | None = None) -> dict: ...")
def proxy_record(name, value, unit="", context=None):
    """Append one real objective measurement, with units and context, to the proxy Course."""
    from .proxy_agent.core import SESSIONS
    call = getattr(_LOCAL, "call", None)
    if call is None: raise ValueError("No OpenRouter proxy session is active for this call")
    return SESSIONS.record(SESSIONS.current(call["client"]), name, value, unit, context)


@op("operate", "def proxy_report(text: str, completed_steps: list[str] | None = None) -> dict: ...")
def proxy_report(text, completed_steps=None):
    """Append the final report only after every required completed step is named and all work is terminal."""
    from .proxy_agent.core import SESSIONS
    call = getattr(_LOCAL, "call", None)
    if call is None: raise ValueError("No OpenRouter proxy session is active for this call")
    return SESSIONS.report(SESSIONS.current(call["client"]), text, completed_steps)


@op('observe', 'def athanor_catalog() -> dict: ...')
def athanor_catalog():
    return request('/api/athanor/catalog')


@op('observe', 'def athanor_map(base: str, program: str = "") -> dict: ...')
def athanor_map(base, program=''):
    return request('/api/athanor/map', {'base':base, 'program':program})


@op('observe', 'def athanor_check(base: str, program: str) -> dict: ...')
def athanor_check(base, program):
    return request('/api/athanor/check', {'base':base, 'program':program})


@op('operate', 'def athanor_start(spec: dict) -> dict: ...')
def athanor_start(spec):
    """Start an edit, merge or agent job; agent loops additionally require Spend."""
    return request('/api/athanor/start', spec)


@op('observe', 'def athanor_plan(merge: dict) -> dict: ...')
def athanor_plan(merge):
    return request('/api/athanor/plan', {'merge':merge})


@op('observe', 'def athanor_job(id: str, since: int = 0) -> dict: ...')
def athanor_job(id, since=0):
    return request('/api/athanor/job', {'id':id, 'since':since})


@op('observe', 'def athanor_history() -> dict: ...')
def athanor_history():
    return request('/api/athanor/history')


@op('operate', 'def athanor_stop(id: str) -> dict: ...')
def athanor_stop(id):
    return request('/api/athanor/stop', {'id':id})


def _stubs() -> str:
    return "\n".join(stub for _, _, stub in _FUNCS.values()) + "\nLEVEL: str\n"


DOC = ("Bistro's operator API. Send Python; `import bistro` and call its functions. Results come back as the last "
       "expression and print() output. Paths: /datasets, /artifacts, /jobs and /work… are the mounted folders; pass "
       "them as they are (the host maps them). Each function needs a level: "
       + "; ".join(f"{n}() {lv}" for n, (_, lv, _) in _FUNCS.items()) + ".")


# ── paths between the sandbox and the host ─────────────────────────────────────────────────────────────────────────
def _mounts(c: dict) -> list[tuple[str, Path, str]]:
    lvl = LEVELS.index(c["level"])
    out = [("/datasets", paths.folder("datasets"), "read-write" if lvl >= LEVELS.index("operate") else "read-only"),
           ("/artifacts", Path(paths.ADAPTERS), "read-only")]
    from .train import jobs as J
    out.append(("/jobs", J.ROOT, "read-only"))
    for i, f in enumerate(c["folders"]):
        out.append(("/work" if i == 0 else f"/work{i + 1}", Path(f["path"]), "read-write" if f.get("write") else "read-only"))
    keep, seen = [], []
    for v, p, mode in out:   # Monty refuses overlapping mounts: keep the first of any nested pair
        try:
            p.mkdir(parents=True, exist_ok=True)
            rp = p.resolve()
        except OSError:
            continue
        if any(rp == s or s in rp.parents or rp in s.parents for s in seen):
            continue
        seen.append(rp)
        keep.append((v, rp, mode))
    return keep


def _host_path(s, key: str = "data", *, write=False):
    """/datasets/x.jsonl → the host path, kept inside its mount; a Hub id unchanged. Nothing else on this Mac."""
    if not isinstance(s, str) or not s.strip():
        return s
    s = s.strip()
    if s.startswith("/"):
        for v, p, mode in _mounts(config()):
            if s == v or s.startswith(v + "/"):
                got = (p / s[len(v):].lstrip("/")).resolve()
                if got != p and p not in got.parents:
                    raise PermissionError(f"{s} leaves {v}")
                if write and mode != "read-write":
                    raise PermissionError(f"{v} is read-only; choose a writable folder for {key}")
                return str(got)
        raise PermissionError(f"{s} is outside the mounted folders")
    if s.startswith(("~", ".")) or ".." in s or "\\" in s or Path(s).expanduser().exists():
        raise PermissionError(f"{key}: give a Hub id (org/name) or a mounted path (/datasets/…, /work/…)")
    return s


# A custom reward file is Python the trainer runs on this Mac, outside the sandbox: only at admin, from a mount.
_PATH_KEYS = ("data", "model", "eval_data", "resume", "output_dir", "reward_file", "chat_template", "judge", "adapter",
              "path", "folder", "directory", "source", "destination", "base", "base_model", "tokenizer_source", "donor", "donors", "models", "checkpoint", "file")


def map_paths(value, force=False, write=False):
    """Map nested page API paths through the same mounts as training; Hub ids stay ids."""
    if isinstance(value, dict):
        return {k: map_paths(v, force or k in _PATH_KEYS, write or k in ("output_dir", "destination")) for k, v in value.items()}
    if isinstance(value, list): return [map_paths(v, force, write) for v in value]
    if force and isinstance(value, str) and value.strip():
        return _host_path(value, write=write)
    return value


def _virtual(v):
    """A host path inside a mount → its sandbox path (what agents see); others unchanged."""
    if not isinstance(v, str) or not v.startswith("/"):
        return v
    for vp, p, _ in _mounts(config()):
        try:
            rel = Path(v).resolve().relative_to(p)
        except (OSError, ValueError):
            continue
        return vp + ("/" + rel.as_posix() if rel.as_posix() != "." else "")
    return v


def _spec_paths(spec: dict) -> dict:
    s = dict(spec or {})
    page = (_api()._DRAFT.get("spec") or {})   # values the person chose on the page pass unchanged
    for k in _PATH_KEYS:
        v = s.get(k)
        if isinstance(v, str) and v == page.get(k):
            continue
        if isinstance(v, str) and v.strip() and (k != "chat_template" or v.startswith(("/", "~", ".")) or "/" in v):
            if k == "reward_file":
                _need("admin", config()["level"])
            s[k] = _host_path(v, k)
    if s.get("output_dir") and s["output_dir"] != page.get("output_dir") and not str(s["output_dir"]).startswith(str(Path(paths.ADAPTERS).resolve())):
        w = [p for v, p, mode in _mounts(config()) if v.startswith("/work") and mode == "read-write"]
        if not any(Path(s["output_dir"]) == p or p in Path(s["output_dir"]).parents for p in w):
            raise PermissionError("output_dir: the adapters folder or a writable /work folder only")
    return s


# ── running a snippet ──────────────────────────────────────────────────────────────────────────────────────────────
def _monty():
    with _LOCK:
        if _POOL["monty"] is None:
            from pydantic_monty import Monty
            _POOL["monty"] = Monty(max_processes=4).__enter__()
        return _POOL["monty"]


def run(code: str, client: str = "agent") -> dict:
    """Run a snippet; returns {ok, result, output, calls, level, seconds} or {ok: False, error, …}."""
    if not isinstance(code, str) or len(code) > 200_000:
        return {"ok": False, "error": "Pass Python text of at most 200,000 characters", "calls": []}
    c = config()
    t0 = time.time()
    calls: list[str] = []
    out: list[str] = []
    rec = {"t": t0, "client": str(client)[:60], "level": c["level"], "code": code[:4000],
           "sha": hashlib.sha256(code.encode()).hexdigest()[:12]}
    if c["level"] == "off":
        rec.update(ok=False, error="agents are off (Terminal → Agents)")
        _log(rec)
        return rec | {"calls": []}
    call_id = secrets.token_hex(12)
    call = {"client": client, "cancel": threading.Event(), "deadline": time.monotonic() + float(c["max_seconds"])}
    with _LOCK: _CALLS[call_id] = call
    _LOCAL.call = call
    from . import agent_link
    agent_link.call_presence(call_id, client)
    from pydantic_monty import ExternalModule, MountDir

    def bind(name, fn, need):
        def call(*a, **kw):
            check_cancelled()
            calls.append(name)
            activity(name + "()")
            _need(need, config()["level"])   # read live: the person can lower the level mid-run
            return _plain(fn(*a, **kw))
        return call
    attrs = {n: bind(n, fn, lv) for n, (fn, lv, _) in _FUNCS.items()} | {"LEVEL": c["level"]}
    mod = ExternalModule(attrs, stubs=_stubs())
    mounts = [MountDir(host_path=str(p), virtual_path=v, mode=mode) for v, p, mode in _mounts(c)]
    limits = {"max_feed_duration_secs": float(c["max_seconds"]), "max_memory": 512 << 20}
    try:
        with _monty().checkout(limits=limits, external_modules={"bistro": mod}) as s:
            # The pool owns this exact worker until the finally block removes its call record.
            import psutil
            with _LOCK:
                call["worker_pid"] = s.worker_pid
                call["worker_birth"] = psutil.Process(s.worker_pid).create_time() if s.worker_pid else None
            result = s.feed_run(code, mount=mounts or None, cwd="/datasets",
                                print_callback=lambda _st, text: out.append(text))
        rec.update(ok=True, result=_plain(result))
    except Exception as e:
        msg = str(e)
        rec.update(ok=False, error=msg[-4000:])
    finally:
        with _LOCK:
            _CALLS.pop(call_id, None)
        _LOCAL.call = None
        agent_link.call_presence(call_id, client, active=False)
    rec.update(output="".join(out)[-20000:], calls=calls, seconds=round(time.time() - t0, 2))
    _log(rec)
    return rec


def _plain(x):
    """Results cross the sandbox boundary as JSON-shaped data."""
    try:
        return json.loads(json.dumps(x, default=str))
    except (TypeError, ValueError):
        return str(x)


def _log(rec: dict) -> None:
    try:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with LOG.open("a") as f:
            f.write(json.dumps({k: v for k, v in rec.items() if k != "result"} |
                               {"result": str(rec.get("result"))[:400]}, default=str) + "\n")
    except OSError:
        pass


def recent(n: int = 30) -> list[dict]:
    try:
        lines = LOG.read_bytes()[-400_000:].splitlines()[-n:]
    except OSError:
        return []
    out = []
    for ln in reversed(lines):
        try:
            out.append(json.loads(ln))
        except ValueError:
            pass
    return out


def describe() -> dict:
    c = config()
    return {"level": c["level"], "doc": DOC, "stubs": _stubs(), "mounts": [[v, m] for v, _, m in _mounts(c)],
            "functions": {n: lv for n, (_, lv, _) in _FUNCS.items()},
            "discovery": "catalog(module='') exposes the live page; request(path, body) reaches its JSON APIs. "
                         "Permission changes and credentials belong to the person. New actions default to admin."}


# ── clients: CLI and MCP (both talk to the running app over HTTP with the token) ─────────────────────────────────────
def mcp_entry() -> dict:
    import sys
    from .train.jobs import SRC
    return {"command": sys.executable, "args": ["-B", "-m", "bistro_local.ops", "mcp"],
            "env": {"PYTHONPATH": os.pathsep.join((str(SRC), str(SRC.parent))),
                    "BISTRO_PORT": str(os.environ.get("BISTRO_PORT") or os.environ.get("PORT") or 7862),
                    "BISTRO_SETTINGS_DIR": str(paths.SETTINGS_DIR)}}


def _post(path: str, body: dict) -> dict:
    import os
    import urllib.request
    port = int(os.environ.get("BISTRO_PORT") or os.environ.get("PORT") or 7862)
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + (os.environ.get("BISTRO_OPS_TOKEN") or config()["token"])})
    try:
        with urllib.request.urlopen(req, timeout=float(config()["max_seconds"]) + 30) as r:
            return json.loads(r.read())
    except __import__('urllib.error', fromlist=['HTTPError']).HTTPError as e:
        try: return json.loads(e.read())
        except ValueError: return {"ok": False, "error": f"Operator request denied (HTTP {e.code})"}
    except OSError as e:
        return {"ok": False, "error": f"SLM Bistro is not reachable on port {port} ({e}). Start the app first."}


def _mcp():
    from mcp.server.mcpserver import MCPServer
    srv = MCPServer("slm-bistro", instructions=DOC)

    @srv.tool(description="Run Python against Bistro's operator API (`import bistro`). The person's privilege level "
                          "limits which functions answer. Returns the last expression, print() output and the calls made.")
    def bistro_run(code: str) -> str:
        return json.dumps(_post("/api/ops/run", {"code": code, "client": os.environ.get("BISTRO_AGENT_ID") or "mcp"}), ensure_ascii=False)

    @srv.tool(description="The operator API's functions (Python stubs), the current privilege level and the mounted folders.")
    def bistro_api() -> str:
        return json.dumps(_post("/api/ops/describe", {}), ensure_ascii=False)
    srv.run("stdio")


def main(argv=None):
    import argparse
    import sys
    ap = argparse.ArgumentParser(prog="python -m bistro_local.ops", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run code (-c) or a file against the app")
    r.add_argument("-c", "--code")
    r.add_argument("file", nargs="?")
    sub.add_parser("describe", help="functions, level and folders")
    sub.add_parser("mcp", help="serve the API as an MCP tool over stdio")
    cat = sub.add_parser("catalog", help="page controls, actions and JSON routes")
    cat.add_argument("module", nargs="?", default="")
    vals = sub.add_parser("values", help="read page control ids")
    vals.add_argument("ids", nargs="*", type=int)
    st = sub.add_parser("set", help="set page values from a JSON object")
    st.add_argument("patch")
    st.add_argument("--module")
    act = sub.add_parser("action", help="invoke an exact page callback id or unique name")
    act.add_argument("id")
    act.add_argument("--inputs", default="{}")
    rq = sub.add_parser("request", help="invoke a discovered page JSON API")
    rq.add_argument("path")
    rq.add_argument("body", nargs="?", default="{}")
    a = ap.parse_args(argv)
    if a.cmd == "mcp":
        return _mcp()
    if a.cmd == "describe":
        got = _post("/api/ops/describe", {})
        print(json.dumps(got, indent=1))
        if got.get("ok") is False or got.get("error"): sys.exit(1)
        return
    if a.cmd == "catalog": code = f"import bistro; bistro.catalog({a.module!r})"
    elif a.cmd == "values": code = f"import bistro; bistro.values({a.ids or None!r})"
    elif a.cmd == "set": code = f"import bistro; bistro.set_values({json.loads(a.patch)!r}, {a.module!r})"
    elif a.cmd == "action": code = f"import bistro; bistro.action({a.id!r}, {json.loads(a.inputs)!r})"
    elif a.cmd == "request": code = f"import bistro; bistro.request({a.path!r}, {json.loads(a.body)!r})"
    else: code = a.code if a.code is not None else (Path(a.file).read_text() if a.file else sys.stdin.read())
    got = _post("/api/ops/run", {"code": code, "client": os.environ.get("BISTRO_AGENT_ID") or "cli"})
    if got.get("output"):
        sys.stdout.write(got["output"])
    if got.get("ok"):
        if got.get("result") is not None:
            print(json.dumps(got["result"], indent=1, ensure_ascii=False))
    else:
        print("error:", got.get("error"), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
