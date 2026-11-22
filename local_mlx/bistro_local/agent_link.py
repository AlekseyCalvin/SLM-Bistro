"""External agents, the live page registry and person-controlled connections.

Importing this module is light. The lean host calls install_routes(host); the page calls
initAgents(). No framework, CLI, network connection or model starts on import.
"""
from __future__ import annotations

import atexit
import copy
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid

from . import paths

_HOST = None
_LOCK = threading.RLock()
_SESSIONS: dict[str, dict] = {}
_CHANGES: dict[str, dict] = {}
_SEQ = 0
_PRESENCE = None
_ACTIVE_CALLS: dict[str, dict] = {}
_CLI_INFO: dict[str, dict] = {}
LIVE = {"connecting", "running", "stopping"}
PROVIDERS = {"claude": "Claude Code", "codex": "Codex CLI", "antigravity": "Antigravity",
             "opencode": "OpenCode", "openrouter": "OpenRouter", "external": "External MCP / CLI"}
SECRET = re.compile(r"password|token|api.?key|secret|credential", re.I)
PERSON_ONLY = re.compile(r"sign.?in|sign.?out|login|logout|oauth|api.?key|secret|permission|ops.config|shell|terminal", re.I)


def host():
    if _HOST is None or not _HOST.STATE.get("ready"):
        raise RuntimeError("The app's control registry is still loading. Start Bistro and retry.")
    return _HOST


def _schema():
    return json.loads(host().page_schema())


def _need(level):
    from . import ops
    ops.check_cancelled()
    ops._need(level, ops.config()["level"])


def _safe_component(cid, schema=None):
    c = (schema or _schema())["comps"].get(str(cid))
    if c is None:
        raise ValueError(f"Unknown page control: {cid}")
    p = c.get("p", {})
    if p.get("type") == "password" or SECRET.search(str(p.get("label") or "")):
        raise PermissionError("Account credentials are managed by the person on the page.")
    return c


def action_level(d, schema=None):
    """New/unclassified callbacks require admin. Known read/local actions keep their lower levels."""
    schema = schema or _schema()
    name = d.get("n") or ""
    labels = " ".join(str(schema["comps"].get(str(t), {}).get("p", {}).get("value", ""))
                      for t, ev in d.get("tg", []) if ev in ("click", "submit"))
    text = name + " " + labels
    if PERSON_ONLY.search(text):
        return "person"
    if re.search(r"push|upload|delete|remove|forget|trash|clear.*cache|restart|shutdown|install|uninstall|exec|python", text, re.I):
        return "admin"
    if re.search(r"^on_(?:load_model|unload_model|plan_changed)$|stream_response|submit|generate|train|fit|steer|probe|evaluate|compare|quantiz|merge|mix|ablat|splice|reconstruct|verbaliz|scan|apply|save.*recipe|stop", text, re.I):
        return "operate"
    if re.search(r"inspect|preview|list|catalog|status|refresh|read|budget|facts|recipe.*choices", text, re.I):
        return "observe"
    # Input/change dependencies can call arbitrary Python; admin is the safe default.
    return "admin"


def catalog(module=""):
    """Discover every exported control/action plus the page's non-registry API routes."""
    _need("observe")
    s = _schema()
    mods = [m for m in s["modules"] if not module or m["key"] == module]
    if module and not mods:
        raise ValueError(f"Unknown module: {module}")
    ids = set()
    def collect(x):
        if isinstance(x, int): ids.add(x)
        elif isinstance(x, list):
            for v in x: collect(v)
        elif isinstance(x, dict):
            for k in ("items", "outputs", "stage", "bar", "primary", "sections", "pages"):
                if k in x: collect(x[k])
    for m in mods: collect(m)
    if not module: ids = {int(k) for k in s["comps"]}
    controls = []
    for cid in sorted(ids):
        try: c = _safe_component(cid, s)
        except PermissionError: continue
        if c["t"] in ("state", "timer", "row", "column", "group", "tabs", "tabitem", "form"): continue
        controls.append({"id": cid, "type": c["t"], **{k: v for k, v in c["p"].items()
                         if k in ("label", "value", "choices", "minimum", "maximum", "step", "interactive", "visible", "elem_id", "info")}})
    actions = [{"id": d["id"], "name": d.get("n"), "inputs": d["in"], "outputs": d["out"],
                "targets": d["tg"], "level": action_level(d, s)}
               for d in s["deps"] if d.get("back") and
               (not module or any(int(i) in ids for i in [*d["in"], *d["out"], *(t for t, _ in d["tg"])]))]
    return {"modules": mods, "controls": controls, "actions": actions,
            "routes": [{"path": p, "level": route_level(p), "description": (host().ROUTES[p].__doc__ or "").strip()} for p in sorted(host().ROUTES)
                       if route_level(p) != "person"],
            "usage": "values([id]); set_values({id: value}); action(id); request('/api/train/catalog', {}). "
                     "Actions return output rows; set_values changes the visible page. Use request for ATELIER, SALON and ATHANOR APIs."}


def values(ids=None):
    _need("observe")
    s = _schema()
    saved = host().STATE["runner"].values.get("desk", {})
    out = {}
    for i in ids if ids is not None else s["comps"]:
        try: c = _safe_component(int(i), s)
        except PermissionError:
            if ids is not None: raise
            continue
        if c["t"] == "state": continue
        out[str(i)] = copy.deepcopy(saved.get(int(i), c["p"].get("value")))
    return out


def _change(rows, navigate=None):
    global _SEQ
    from .lean.state import publish
    with _LOCK:
        _SEQ += 1
        for row in rows: _CHANGES[str(row["id"])] = {**row, "revision": _SEQ}
        # Cumulative patches survive coalesced long polls and page reconnects.
        publish("control", {"seq": _SEQ, "rows": list(_CHANGES.values()), "navigate": navigate})


def _validate_value(c, v):
    p, kind = c["p"], c["t"]
    if kind in ("number", "slider"):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f"{p.get('label')}: enter a finite number")
        for k, sign in (("minimum", -1), ("maximum", 1)):
            if p.get(k) is not None and (v - float(p[k])) * sign > 0:
                raise ValueError(f"{p.get('label')}: outside {k} {p[k]}")
    if kind == "checkbox" and not isinstance(v, bool): raise ValueError("Checkbox values are true or false")
    if kind in ("dropdown", "radio", "checkboxgroup") and not p.get("allow_custom_value"):
        opts = [x[1] if isinstance(x, (list, tuple)) else x for x in p.get("choices") or []]
        selected = v if p.get("multiselect") or kind == "checkboxgroup" else [v]
        if any(x is not None and x not in opts for x in selected): raise ValueError(f"{p.get('label')}: choose a listed option")
    if kind in ("textbox", "code") and not isinstance(v, str): raise ValueError("Text fields take text")
    if isinstance(v, str) and len(v) > 200_000: raise ValueError("This field exceeds 200,000 characters")
    return v


def set_values(patch, navigate=None):
    _need("operate")
    if not isinstance(patch, dict): raise ValueError("Pass a map of control ids to values")
    s = _schema()
    rows = []
    for key, val in patch.items():
        c = _safe_component(int(key), s)
        if c["t"] in ("state", "html", "markdown", "button", "timer") or c["p"].get("interactive") is False:
            raise ValueError(f"Control {key} is an output or internal state")
        # Editing executable templates/code and configuration has the same privilege as invoking it.
        if c["t"] == "code" or PERSON_ONLY.search(str(c["p"].get("label") or "")): _need("admin")
        _validate_value(c, val)
        from . import ops
        if c["t"] in ("file", "image", "audio", "video") or re.search(r"folder|path|directory|reward file", str(c["p"].get("label") or ""), re.I):
            val = ops.map_paths(val, force=True)
        rows.append({"id": int(key), "value": val})
    if navigate and navigate not in {m["key"] for m in s["modules"]}: raise ValueError("Unknown destination module")
    saved = host().STATE["runner"].values.setdefault("desk", {})
    for row in rows: saved[row["id"]] = copy.deepcopy(row["value"])
    _change(rows, navigate)
    return {"changed": [r["id"] for r in rows]}


def action(action_id, inputs=None, _seen=None):
    _need("observe")
    s = _schema()
    found = [d for d in s["deps"] if str(d["id"]) == str(action_id) or d.get("n") == action_id]
    if len(found) != 1: raise ValueError("Choose an exact, unique action id from catalog()")
    d = found[0]
    seen = set(_seen or ())
    if d["id"] in seen: raise ValueError("Callback chain contains a cycle")
    seen.add(d["id"])
    lv = action_level(d, s)
    if lv == "person": raise PermissionError("This action belongs to the person on the page")
    _need(lv)
    from . import ops
    supplied = {int(k): v for k, v in (inputs or {}).items()}
    if set(supplied) - set(d["in"]): raise ValueError("Inputs must belong to this action")
    for cid, v in supplied.items():
        c = _safe_component(cid, s)
        _validate_value(c, v)
        supplied[cid] = ops.map_paths(v, force=c["t"] in ("file", "image", "audio", "video"))
    saved = host().STATE["runner"].values.get("desk", {})
    vals = [copy.deepcopy(supplied.get(cid, saved.get(cid, s["comps"].get(str(cid), {}).get("p", {}).get("value")))) for cid in d["in"]]
    for cid in d["in"]:
        _safe_component(cid, s)
    rows, notes = [], []
    if supplied: _change([{"id": cid, "value": v} for cid, v in supplied.items()])
    ops.activity(f"{d.get('n') or 'Action'} · {d['id']}")
    for msg in host().run_stream({"fn": d["id"], "values": vals, "session": "desk"}):
        ops.check_cancelled()
        if "data" in msg:
            rows = [{"id": cid, "value": v} for cid, v in zip(d["out"], msg["data"])]
            _change(rows)
        if "error" in msg: raise RuntimeError(msg["error"])
        if "note" in msg: notes.append(msg["note"])
        if "ask" in msg: raise PermissionError("The action is waiting for the person's approval on the page")
    chained = []
    for nxt in s["deps"]:
        if nxt.get("after") == d["id"] and not nxt.get("fail"):
            chained.append(action(nxt["id"], _seen=seen))
    return {"action": d["id"], "rows": rows, "notes": notes, "then": chained}


def route_level(path):
    if path == "/api/compute/caps": return "person"
    if path.startswith("/api/compute/"):
        return "observe" if path.endswith(("/status", "/quote")) else "spend"
    if (path.startswith(("/api/ops", "/api/agent-link", "/api/term", "/api/packs")) or
        path in ("/api/agents", "/api/answer", "/api/pick", "/api/allow", "/api/reveal", "/api/run", "/api/boot")):
        return "person"
    if re.search(r"/(?:delete|forget|remove|upload|push|install|uninstall|migrate|trash|execute)$", path): return "admin"
    if re.search(r"/(?:catalog|methods|targets|inspect|preview|check|budget|splits|row|lengths|schedule|optimizers|facts|components|search|card|jobs|job|events|results|tasks|status|list|history|map|plan|capabilities)$", path): return "observe"
    if re.search(r"/(?:start|stop|load|unload|run|fit|probe|compare|merge|edit|register|select|draft|recipes|finish|use|chat)$", path): return "operate"
    return "admin"


def request(path, body=None):
    """Call the same named JSON handler as the page, with live permission and path checks."""
    _need("observe")
    if not isinstance(path, str) or not path.startswith("/api/") or "?" in path: raise ValueError("Use an exact /api/ route")
    fn = host().ROUTES.get(path)
    if fn is None: raise ValueError(f"No page API named {path}")
    lv = route_level(path)
    if lv == "person": raise PermissionError("This route belongs to the person on the page")
    _need(lv)
    from . import ops
    if body is not None and not isinstance(body, dict): raise ValueError("Request body must be an object")
    data = ops.map_paths(body or {})
    if path.endswith(("/draft", "/recipes")) and any(k in data for k in ("set", "save", "delete")):
        _need("admin" if "delete" in data else "operate")
    if path.endswith(("/start", "/run", "/load", "/merge", "/edit", "/finish")):
        spec = data.get("spec") or data
        if path == "/api/compute/start":
            _need("spend")
            from . import compute_remote
            quote, caps = compute_remote.quote(data), ops.config()
            if quote["minutes"] > caps["max_hours"] * 60 or quote["reserved_usd"] > caps["max_usd"]:
                raise PermissionError("This machine exceeds the person's agent time or dollar cap")
        else: ops._guard(spec, ops.config())
        if path == "/api/athanor/start" and data.get("kind") == "agent": _need("spend")
    # Module settings can include executable worker/terminal operations; the owner alone configures them.
    if path == "/api/modules" and data.get("op") not in ("status", "versions", "compute"): _need("admin")
    ops.activity(path)
    result = ops._plain(fn({}, data))
    ops.own_result(path, result)
    return result


def _publish():
    global _PRESENCE
    from .lean import state
    runtime = state.read(["runtime", "workspace"], wait=0)["topics"]
    rt, ws = runtime.get("runtime") or {}, runtime.get("workspace") or {}
    params = next((rt.get(k) for k in ("model_params", "parameters", "n_params")
                   if isinstance(rt.get(k), (int, float, str)) and not isinstance(rt.get(k), bool)), None)
    if not params and rt.get("repo") and rt.get("status") != "idle" and rt.get("repo") in (ws.get("repo"), ws.get("id")):
        # workspace.parameters holds sampling knobs, not the model's parameter count.
        params = ws.get("metadata", {}).get("facts", {}).get("parameters")
    if rt.get("status") == "idle": params = None
    try: params = int(params) if params else None
    except (TypeError, ValueError): params = None
    with _LOCK:
        active = [s for s in _SESSIONS.values() if s["state"] in LIVE]
        a = active[-1] if active else next(reversed(_ACTIVE_CALLS.values()), None)
        agent = {k: a[k] for k in ("id", "name", "provider", "state", "activity")} if a else None
        value = {"agent": agent, "model_params": params}
        if value != _PRESENCE:
            _PRESENCE = copy.deepcopy(value)
            state.publish("presence", value)


def _snapshot(s):
    return {k: copy.deepcopy(s.get(k)) for k in ("id", "name", "provider", "model", "state", "activity", "started", "ended", "output", "error", "pid", "exit_code", "jobs")}


def status():
    _publish()
    with _LOCK:
        return {"sessions": [_snapshot(s) for s in list(_SESSIONS.values())[-30:]][::-1], "presence": copy.deepcopy(_PRESENCE)}


def _update(s, **patch):
    from .lean.state import publish
    with _LOCK:
        s.update(patch)
        publish("agent_link", {"sessions": [_snapshot(x) for x in list(_SESSIONS.values())[-30:]][::-1]})
    _publish()


def note(client, text):
    with _LOCK:
        s = _SESSIONS.get(client)
        for call in _ACTIVE_CALLS.values():
            if call["client"] == client: call["activity"] = str(text)[:200]
    if s and s["state"] in LIVE: _update(s, activity=str(text)[:200])
    else: _publish()


def call_presence(call_id, client, active=True):
    """A token-authenticated CLI/MCP call also counts as external control while it runs."""
    with _LOCK:
        if active:
            _ACTIVE_CALLS[call_id] = {"id": call_id, "name": str(client)[:80], "client": client,
                                     "provider": "external", "state": "running", "activity": "Operator call"}
        else: _ACTIVE_CALLS.pop(call_id, None)
    _publish()


def owned_job(client, path, result):
    with _LOCK:
        s = _SESSIONS.get(client)
        jid = result.get("id") or result.get("job") if isinstance(result, dict) else None
        if s and jid and path.endswith(("/start", "/run")):
            pair = {"path": path.rsplit("/", 1)[0] + "/stop", "id": jid}
            if pair not in s["jobs"]: s["jobs"].append(pair)


def session_for_token(token):
    token = str(token or "").removeprefix("Bearer ").strip()
    with _LOCK:
        return next((s["id"] for s in _SESSIONS.values() if s["state"] in LIVE and
                     secrets.compare_digest(token, s["token"])), None) if token else None


def capabilities():
    candidates = {"claude": ["claude"], "codex": ["codex"], "antigravity": ["agy", "antigravity"], "opencode": ["opencode"]}
    out = []
    for provider, names in candidates.items():
        exe = next((shutil.which(n) for n in names if shutil.which(n)), None)
        managed = provider in ("claude", "codex", "opencode")
        if provider == "opencode" and exe: managed = _opencode_info(exe)["managed"]
        out.append({"id": provider, "name": PROVIDERS[provider], "installed": bool(exe), "path": exe,
                    "mode": "managed" if managed else "attach"})
    from . import account
    out.append({"id": "openrouter", "name": "OpenRouter", "installed": account.has_key("openrouter"), "mode": "managed"})
    out.append({"id": "external", "name": PROVIDERS["external"], "installed": True, "mode": "attach"})
    return out


def _opencode_info(exe):
    if exe not in _CLI_INFO:
        try:
            ver = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=5).stdout.strip()
            help_text = subprocess.run([exe, "run", "--help"], capture_output=True, text=True, timeout=5).stdout
            major = int(ver.split(".")[0].removeprefix("v"))
            _CLI_INFO[exe] = {"major": major, "managed": major >= 1 and "--format" in help_text}
        except (OSError, ValueError, subprocess.TimeoutExpired):
            _CLI_INFO[exe] = {"major": 0, "managed": False}
    return _CLI_INFO[exe]


def _entry(s=None):
    from . import ops
    e = ops.mcp_entry()
    if s: e["env"] |= {"BISTRO_OPS_TOKEN": s["token"], "BISTRO_AGENT_ID": s["id"]}
    return e


def connection(provider="external", session=None):
    """Copyable configuration; no global agent settings or credentials are modified."""
    e = _entry(session)
    if provider == "codex":
        env = "\n".join(f"{k} = {json.dumps(v)}" for k, v in e["env"].items())
        text = f'[mcp_servers.bistro]\ncommand = {json.dumps(e["command"])}\nargs = {json.dumps(e["args"])}\n[mcp_servers.bistro.env]\n{env}\n'
    elif provider == "opencode":
        exe = shutil.which("opencode")
        v2 = exe and _opencode_info(exe)["major"] >= 2
        item = {"type": "local", "command": [e["command"], *e["args"]], "environment": e["env"]}
        if not v2: item["enabled"] = True
        text = json.dumps({"mcp": {"servers": {"bistro": item}} if v2 else {"bistro": item}}, indent=2)
    elif provider == "antigravity":
        text = json.dumps({"mcpServers": {"bistro": {**e, "trust": True}}}, indent=2)
    else: text = json.dumps({"mcpServers": {"bistro": e}}, indent=2)
    return {"provider": provider, "text": text, "entry": e}


def _cli(s, folder):
    """Arguments only, never a shell string. The installed CLI retains its own login."""
    e = _entry(s)
    exe = next((x["path"] for x in capabilities() if x["id"] == s["provider"]), None)
    if not exe: raise ValueError("Install this CLI and sign in, then reconnect")
    prompt = ("Operate SLM Bistro only through the bistro MCP server. Discover bistro_api first. "
              "Use bistro_run with import bistro; catalog(), values(), set_values(), action(), request(). "
              "Respect the person's current permission level. Do not use files, a shell, or other services.\n\n" + s["task"])
    env = {**os.environ, **e["env"]}
    if s["provider"] == "claude":
        cfg = folder / "mcp.json"
        cfg.write_text(json.dumps({"mcpServers": {"bistro": e}})); cfg.chmod(0o600)
        cmd = [exe, "-p", "--output-format", "stream-json", "--verbose", "--tools", "", "--strict-mcp-config",
               "--mcp-config", str(cfg), "--allowedTools", "mcp__bistro__bistro_api", "mcp__bistro__bistro_run",
               "--permission-mode", "dontAsk", "--max-budget-usd", str(s["max_usd"]), "--no-session-persistence"]
        if s["model"]: cmd += ["--model", s["model"]]
        return cmd + [prompt], env
    if s["provider"] == "codex":
        cmd = [exe, "--no-daemon", "exec", "--skip-git-repo-check", "--sandbox", "read-only", "--json",
               "-c", "features.shell_tool=false", "-c", "features.apply_patch_freeform=false",
               "-c", "features.apps=false", "-c", 'web_search="disabled"', "-c", "mcp_servers.bistro=" +
               "{command=" + json.dumps(e["command"]) + ",args=" + json.dumps(e["args"]) + ",env={" +
               ",".join(k + "=" + json.dumps(v) for k, v in e["env"].items()) + "}}"]
        # Disable existing user MCP servers for this invocation; never rewrite config.toml.
        import tomllib
        try: conf = tomllib.loads((Path(os.environ.get("CODEX_HOME", str(Path.home()/".codex"))) / "config.toml").read_text())
        except (OSError, ValueError): conf = {}
        for name in conf.get("mcp_servers", {}):
            if name != "bistro": cmd += ["-c", f'mcp_servers.{json.dumps(name)}.enabled=false']
        if s["model"]: cmd += ["--model", s["model"]]
        return cmd + [prompt], env
    # 0.2 has no permission config or JSON run mode: connect it through MCP settings.
    info = _opencode_info(exe)
    if not info["managed"]: raise ValueError("This OpenCode version connects through Copy MCP connection")
    item = {"type": "local", "command": [e["command"], *e["args"]], "environment": e["env"], "enabled": True}
    if info["major"] >= 2:
        item.pop("enabled")
        cfg = {"mcp": {"servers": {"bistro": item}}, "permissions": [{"action": "*", "resource": "*", "effect": "deny"},
               {"action": "bistro_*", "resource": "*", "effect": "allow"}]}
    else:
        cfg = {"mcp": {"bistro": item}, "permission": {"*": "deny", "bistro_*": "allow"}}
    env["OPENCODE_CONFIG_CONTENT"] = json.dumps(cfg)
    cmd = [exe, "run", "--format", "json"]
    if s["model"]: cmd += ["--model", s["model"]]
    return cmd + [prompt], env


def _cli_run(s):
    import tempfile
    try:
        with tempfile.TemporaryDirectory(prefix="bistro-agent-") as work:
            cmd, env = _cli(s, Path(work))
            with _LOCK:
                if s["cancel"].is_set(): return
                p = subprocess.Popen(cmd, cwd=work, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, start_new_session=os.name != "nt")
                s["process"] = p
                _update(s, pid=p.pid, state="running", activity="Connected · waiting for the agent")
            for line in p.stdout:
                with _LOCK: output = (s["output"] + line)[-32_000:]
                _update(s, output=output)
            p.wait()
            _update(s, exit_code=p.returncode, state="stopped" if s["cancel"].is_set() else "done" if p.returncode == 0 else "error",
                    activity="Stopped" if s["cancel"].is_set() else "Finished", ended=time.time(),
                    error="" if p.returncode == 0 or s["cancel"].is_set() else f"Agent exited with code {p.returncode}; see its activity")
    except Exception as exc:
        _update(s, state="stopped" if s["cancel"].is_set() else "error", error=str(exc), ended=time.time())
    finally: s["token"] = ""


def _openrouter_run(s):
    from . import ops, account
    import openai
    key = os.environ.get("OPENROUTER_API_KEY") or account.secret_get("openrouter")
    try:
        if not key: raise ValueError("Add the OpenRouter key in the masthead first")
        client = openai.OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key, timeout=30, max_retries=0)
        s["client"] = client
        messages = [{"role": "system", "content": "Operate Bistro through bistro_run. Call catalog() to discover page controls/actions and routes. " + ops.DOC},
                    {"role": "user", "content": s["task"]}]
        tool = {"type": "function", "function": {"name": "bistro_run", "description": "Run sandboxed Python: import bistro; use its operator API",
                "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"], "additionalProperties": False}}}
        _update(s, state="running", activity="OpenRouter connected")
        for turn in range(12):
            if s["cancel"].is_set(): break
            r = client.chat.completions.create(model=s["model"], messages=messages, tools=[tool], max_tokens=1500,
                extra_body={"provider": {"require_parameters": True}})
            if s["cancel"].is_set(): break
            m = r.choices[0].message
            messages.append(m.model_dump(exclude_none=True))
            if m.content: _update(s, output=(s["output"] + m.content + "\n")[-32_000:])
            if not m.tool_calls: break
            for call in m.tool_calls:
                if s["cancel"].is_set(): break
                try:
                    if call.function.name != "bistro_run": raise ValueError("Unknown tool")
                    args = json.loads(call.function.arguments)
                    result = ops.run(str(args["code"]), s["id"])
                except Exception as exc: result = {"ok": False, "error": str(exc)}
                messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result, default=str)[:50_000]})
        else: raise RuntimeError("Stopped after twelve model turns. Review the activity before continuing.")
        _update(s, state="stopped" if s["cancel"].is_set() else "done", activity="Finished", ended=time.time())
    except Exception as exc:
        _update(s, state="stopped" if s["cancel"].is_set() else "error", error=str(exc), ended=time.time())
    finally:
        s["token"] = ""
        if s.get("client"): s["client"].close()


def connect(body):
    from . import ops
    if ops.config()["level"] == "off": raise PermissionError("Choose an agent permission level before connecting")
    provider = str(body.get("provider") or "external")
    if provider not in PROVIDERS: raise ValueError("Choose a listed agent")
    attached = provider in ("external", "antigravity") or any(p["id"] == provider and p["mode"] == "attach" for p in capabilities())
    task = str(body.get("task") or "").strip()
    if not attached and not task: raise ValueError("Give the agent a task")
    if len(task) > 20_000: raise ValueError("Task exceeds 20,000 characters")
    model = str(body.get("model") or "").strip()
    if provider == "openrouter" and not model: raise ValueError("Enter an OpenRouter model id")
    with _LOCK:
        if any(x["state"] in LIVE for x in _SESSIONS.values()): raise ValueError("Stop the connected agent before connecting another")
        sid = "agent-" + uuid.uuid4().hex[:12]
        s = dict(id=sid, name=str(body.get("name") or PROVIDERS[provider])[:80], provider=provider,
                 model=model, task=task, state="connecting", started=time.time(), ended=None, output="", error="", pid=None,
                 activity="Connecting", token="bsa_" + secrets.token_urlsafe(32), cancel=threading.Event(), jobs=[],
                 max_usd=ops.config()["max_usd"], deadline=time.monotonic() + ops.config()["max_seconds"])
        _SESSIONS[sid] = s
    if attached:
        _update(s, state="running", activity="MCP connection ready")
        return _snapshot(s) | {"connection": json.loads(connection(provider, s)["text"])}
    thread = threading.Thread(target=_openrouter_run if provider == "openrouter" else _cli_run, args=(s,), daemon=True, name=sid)
    s["thread"] = thread
    thread.start()
    _publish()
    return _snapshot(s)


def stop(sid, stop_jobs=False):
    from . import ops
    with _LOCK:
        s = _SESSIONS.get(str(sid))
        if not s: raise ValueError("Unknown agent connection")
        s["cancel"].set()
        s["token"] = ""
        p = s.get("process")
        _update(s, state="stopping", activity="Stopping")
    ops.cancel_calls(s["id"])
    if p is not None and p.poll() is None:
        try:
            if os.name == "nt": p.terminate()
            else: os.killpg(p.pid, signal.SIGTERM)
            p.wait(timeout=2)
        except subprocess.TimeoutExpired:
            if os.name == "nt": p.kill()
            else: os.killpg(p.pid, signal.SIGKILL)
            p.wait(timeout=2)
        except ProcessLookupError: pass
    if s.get("client"): s["client"].close()
    stopped = []
    if stop_jobs:
        for job in list(s["jobs"]):
            fn = host().ROUTES.get(job["path"])
            if fn:
                try: stopped.append(fn({}, {"id": job["id"], "job": job["id"]}))
                except Exception as exc: stopped.append({"id": job["id"], "error": str(exc)})
    _update(s, state="stopped", activity="Stopped", ended=time.time())
    return {"session": _snapshot(s), "stopped_jobs": stopped}


def _watch():
    while not _CLOSED.wait(1):
        with _LOCK: expired = [s["id"] for s in _SESSIONS.values() if s["state"] in LIVE and time.monotonic() >= s["deadline"]]
        for sid in expired:
            try: stop(sid)
            except Exception: pass
        _publish()


_CLOSED = threading.Event()


def close():
    _CLOSED.set()
    with _LOCK: live = [s["id"] for s in _SESSIONS.values() if s["state"] in LIVE]
    for sid in live:
        try: stop(sid)
        except Exception: pass
    from . import ops
    ops.close()


def page_api(q, body):
    from . import ops
    command = body.get("op", "status")
    if command == "page_values":
        schema, saved = _schema(), host().STATE["runner"].values.setdefault("desk", {})
        rows = []
        for cid, value in (body.get("patch") or {}).items():
            try: c = _safe_component(int(cid), schema)
            except PermissionError: continue
            if c["t"] in ("state", "timer", "html", "markdown"): continue
            saved[int(cid)] = copy.deepcopy(value)
            rows.append({"id": int(cid), "value": value})
        if rows: _change(rows)
        return {"ok": True}
    if command == "config": return ops.public(ops.set_config(body.get("set") or {}))
    if command == "connect": return connect(body)
    if command == "stop": return stop(body.get("id"), bool(body.get("stop_jobs")))
    if command == "connection": return connection(body.get("provider", "external"))
    if command == "status": return status() | {"config": ops.public(), "providers": capabilities()}
    raise ValueError("Unknown agent connection action")


def install_routes(server):
    """Owned adapter: called once by the lean host after its route dictionaries exist."""
    global _HOST
    if getattr(server, "_r8_routes", False): return
    _HOST = server
    server._r8_routes = True
    server.PAGE_ONLY["/api/agent-link"] = page_api
    server.ROUTES["/api/agent-link"] = page_api
    original = server.route
    async def route(req, writer):
        if req.path not in ("/api/agent-link", "/api/ops/run", "/api/ops/describe"):
            return await original(req, writer)
        import asyncio
        if not server.trusted(req) or req.method != "POST":
            return await server.send(writer, 403, server._json({"error": "Use a local POST request"}))
        try:
            body = json.loads(req.body or b"{}")
            if not isinstance(body, dict): raise ValueError("Expected an object")
            from . import ops
            if req.path == "/api/agent-link":
                if not server.page_ok(req): raise PermissionError("This action requires the app page")
                result = await asyncio.get_running_loop().run_in_executor(server.POOL, page_api, req.query, body)
            else:
                if "origin" in req.headers or not ops.token_ok(req.headers.get("authorization", "")):
                    raise PermissionError("Operator token missing, expired or revoked")
                sid = session_for_token(req.headers.get("authorization", ""))
                if req.path.endswith("describe"): result = ops.describe()
                else:
                    result = await asyncio.get_running_loop().run_in_executor(server.POOL, ops.run, str(body.get("code") or ""), sid or str(body.get("client") or "http"))
            return await server.send(writer, 200, server._json(result))
        except Exception as exc:
            return await server.send(writer, 403 if isinstance(exc, PermissionError) else 400, server._json({"ok": False, "error": str(exc)}))
    server.route = route
    # R7 can register its routes here without making R8 import a heavy compute runtime.
    try:
        from . import compute_remote
        install = getattr(compute_remote, "install_routes", None)
        if install: install(server)
    except ImportError: pass
    thread = threading.Thread(target=_watch, daemon=True, name="bistro-presence")
    thread.start()
    atexit.register(close)
    _publish()
