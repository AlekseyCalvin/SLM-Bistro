"""Standard-library HTTP host for the desktop frontend (`bistro_local/web`).

Routes
  GET  /                      the app page
  GET  /web/…, /fonts/…, /assets/…   static files
  GET  /api/health            ready flag (the desktop shell waits for it)
  GET  /api/schema            frontend schema (modules, sections, components, handlers)
  GET  /api/boot              session values, agents, account, telemetry
  POST /api/run               run one handler; the response streams NDJSON lines
  POST /api/answer            answer a tool-permission request from a running chat
  GET  /api/file?path=…       a local file (roots, attachments and handler outputs only)
  POST /api/pick              the macOS open panel (browser mode; the shell has its own)
  POST /api/allow             paths chosen in the shell's open panel, so the page may preview them
  POST /api/attach            classify dropped / picked paths, extract document text
  …/api/agents, /api/recipe, /api/remember   see the handlers below
"""
from __future__ import annotations

import asyncio
import copy
import json
import mimetypes
import os
import sys
import threading
import time
import traceback
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("BISTRO_LAZY_TORCHVISION", "1")
sys.modules.setdefault("torchvision", None)

from . import gr_stub  # noqa: E402

gr_stub.install()

from .. import paths, statefiles  # noqa: E402

HERE = Path(__file__).resolve().parent
WEB = HERE.parent / "web"
REPO = next((p for p in HERE.parents if (p / "bistro" / "__init__.py").is_file()), HERE.parents[2])
POOL = ThreadPoolExecutor(max_workers=12, thread_name_prefix="lean")
LONG_POOL = ThreadPoolExecutor(max_workers=32, thread_name_prefix="lean-poll")   # long polls park here, never in POOL
LONG_ROUTES = {"/api/state", "/api/train/draft"}
STATE = {"schema": None, "runner": None, "error": "", "ready": False, "started": time.time()}
LIGHT_STATES: dict[str, dict] = {}
LIGHT_STATE_LOCK = threading.Lock()
ALLOWED_FILES: set[str] = set()
MAX_BODY = 64 * 1024 * 1024


def log(msg: str):
    print(f"[BISTRO {time.strftime('%H:%M:%S')} | LEAN] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------ preparation
def prepare():
    try:
        from . import schema as S
        from .runner import Runner
        from .. import account, ui_host
        account.apply()
        t = time.time()
        STATE["schema"], host, STATE["legacy_css"] = S.files()
        STATE["runner"] = Runner(host)
        # A saved selection must exist on the topic before the first page
        # subscribes. Otherwise effects fall back to scanning mutable control
        # props, and each legacy poll re-requests the same model's facts.
        from .. import workspace
        from .state import publish
        publish('workspace', workspace.active())
        STATE["ready"] = True
        log(f"schema ready in {time.time() - t:.1f}s · {len(STATE['runner'].direct)} light handlers")
    except Exception as exc:
        STATE["error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()


def _allowed_roots() -> list[Path]:
    import tempfile
    roots = [paths.ROOT, paths.FAST, Path(tempfile.gettempdir()), REPO / "assets", paths.SETTINGS_DIR]
    for env in ("GRADIO_TEMP_DIR", "BISTRO_WORK_DIR", "HF_HUB_CACHE"):
        if os.environ.get(env):
            roots.append(Path(os.environ[env]))
    try:
        roots += [Path(p) for p in (paths.settings().get("folders") or {}).values() if p]
    except Exception:
        pass
    return [r.resolve() for r in roots if r]


def file_allowed(p: Path) -> bool:
    try:
        rp = p.resolve()
    except OSError:
        return False
    if str(rp) in ALLOWED_FILES:
        return True
    return any(rp == r or r in rp.parents for r in _allowed_roots())


def allow_outputs(obj):
    """Files a handler returned (Gradio FileData) may be served back to the page."""
    if isinstance(obj, dict):
        p = obj.get("path")
        if isinstance(p, str) and obj.get("meta", {}).get("_type") == "gradio.FileData" or (isinstance(p, str) and "orig_name" in obj):
            ALLOWED_FILES.add(str(Path(p).resolve()))
        for v in obj.values():
            allow_outputs(v)
    elif isinstance(obj, list):
        for v in obj:
            allow_outputs(v)


# ------------------------------------------------------------------------------------------------ API handlers
def api_boot(q, body):
    from .. import workspace, account
    from . import agents
    session = (q.get("session") or ["desk"])[0]
    runner = STATE["runner"]
    s = paths.settings()
    acct = {}
    try:
        st = account.refresh_status()
        acct = {"hf": bool(st.get("user")), "user": st.get("user") or "", "role": st.get("role") or "",
                "or": account.has_key("openrouter"),
                "keys": sum(account.has_key(k) for k in ("openai", "anthropic"))}
    except Exception as exc:
        acct = {"error": str(exc)}
    return {"values": runner.values.get(session, {}) if runner else {}, "agents": agents.list_agents(),
            "agent": agents.active_id(), "account": acct, "workspace": workspace.active(),
            "view": s.get("lean_view", {}), "chip": _chip()}


def page_schema():
    """Restore selection-dependent properties without rebuilding the cached layout."""
    from .. import workspace
    data = json.loads(STATE["schema"])
    active = workspace.active()
    options = active.get("runtime_options", {})
    labels = {"Weights Dtype":"dtype_choice", "On-Load Quantization":"quant_choice",
              "Execution Backend":"load_mode", "Attention Kernel":"attn_impl",
              "RoPE Context Scaling":"rope_mode", "RoPE Factor":"rope_factor"}
    for component in data["comps"].values():
        if component["p"].get("elem_id") == "nx-load-action":
            component["p"]["interactive"] = bool(active.get("id"))
        key = labels.get(component["p"].get("label"))
        if key in options and not (key == "quant_choice" and str(options[key]).startswith("plan:")):
            component["p"]["value"] = options[key]
    roles = {"dt":"dtype_choice", "qt":"quant_choice", "l_mode":"load_mode", "a_impl":"attn_impl",
             "r_mode":"rope_mode", "r_fac":"rope_factor"}
    for fn in STATE["runner"].payload["functions"]:
        if fn.get("name") == "on_load_model":
            for cid, name in zip(fn["inputs"], fn.get("names", [])):
                key = roles.get(name)
                if key in options and str(cid) in data["comps"]:
                    data["comps"][str(cid)]["p"]["value"] = options[key]
    return _json(data)


def _chip():
    try:
        from .. import macmon
        return {"chip": macmon.CHIP, "p": macmon.N_P, "e": macmon.N_E, "ram": macmon.TOTAL_RAM}
    except Exception:
        return {}


def api_view(q, body):
    view = dict(paths.settings().get("lean_view", {}))
    view.update(body or {})
    paths.save_settings(lean_view=view)
    return {"ok": True}


def api_pick(q, body):
    from .. import imports as IM
    p = IM.pick((body or {}).get("mode", "any"), (body or {}).get("message", ""), (body or {}).get("start", ""))
    if p:
        ALLOWED_FILES.add(str(Path(p).resolve()))
    return {"path": p}


def api_remember(q, body):
    """A path chosen for a model field: inspect it once and add it to the local library (as the 📁 did)."""
    from .. import imports as IM
    p = (body or {}).get("path", "")
    e = IM.remember(p, source="picked")
    return {"ok": e is not None, "line": IM.inspect(p).line() if e is None else ""}


def api_attach(q, body):
    from . import attach
    items = []
    for p in (body or {}).get("paths", []):
        ALLOWED_FILES.add(str(Path(p).resolve()))
        items.append(attach.describe(p))
    return {"items": items}


def api_agents(q, body):
    from . import agents
    op = (body or {}).get("op", "list")
    if op == "save":
        return {"agent": agents.save_agent(body["agent"]), "agents": agents.list_agents()}
    if op == "delete":
        agents.delete_agent(body["id"])
    if op == "activate":
        agents.activate(body.get("id") or "")
    return {"agents": agents.list_agents(), "agent": agents.active_id()}


def _recipe_meta(runner, module):
    return next((f for f in runner.payload["functions"] if (f.get("course") or {}).get("op") == "recipe"
                 and (f.get("course") or {}).get("module") == module), None)


def _recipe_list(LEGACY, module):
    builtins = [{"name": "Defaults", "builtin": True}]
    builtins.extend({"name": k, "builtin": True} for k in LEGACY.BUILTIN.get(module, {}))
    saved = [{"name": k, "builtin": False} for k in LEGACY.list_templates(module)]
    return builtins + saved


def api_recipe(q, body):
    """List, preview, save, or delete a module's recipes, and report every changed control row."""
    from .. import courses as LEGACY
    runner = STATE["runner"]
    body = body or {}
    module = body.get("module")
    if not module:
        return {"rows": [], "recipes": [], "choices": []}
    meta = _recipe_meta(runner, module)
    if body.get("save") is not None:
        r = body["save"] or {}
        name = str(r.get("name") or "").strip()
        if meta is None:
            raise ValueError("This module does not support saved recipes.")
        fields = meta["course"]["fields"]
        raw = r.get("values") or {}
        vals = {}
        for f, cid in zip(fields, meta["outputs"][1:]):
            if str(cid) in raw:
                vals[f["key"]] = raw[str(cid)]
            elif cid in raw:
                vals[f["key"]] = raw[cid]
            elif f["key"] in raw:
                vals[f["key"]] = raw[f["key"]]
        LEGACY.save_template(module, name, vals)
        recipes = _recipe_list(LEGACY, module)
        return {"ok": True, "name": name, "recipes": recipes, "choices": [x["name"] for x in recipes]}
    if body.get("delete"):
        deleted = bool(LEGACY.delete_template(module, str(body["delete"])))
        recipes = _recipe_list(LEGACY, module)
        return {"ok": deleted, "recipes": recipes, "choices": [x["name"] for x in recipes]}
    name = body.get("name")
    recipes = _recipe_list(LEGACY, module)
    out = {"recipes": recipes, "choices": [x["name"] for x in recipes]}
    if meta is None or not name:
        return out | {"rows": []}
    fields = meta["course"]["fields"]
    values = LEGACY.get_template(module, name, {f["key"]: f["default"] for f in fields}) or {}
    comps = runner.components
    rows = []
    for f, cid in zip(fields, meta["outputs"][1:]):
        if f["key"] in values:
            label = comps.get(cid, {}).get("props", {}).get("label") or f["key"]
            rows.append({"id": cid, "key": f["key"], "label": label, "value": values[f["key"]]})
    return out | {"rows": rows}


def api_answer(q, body):
    from .. import ui_host
    return {"ok": ui_host.CLIENT.answer(body.get("ask"), body.get("allow"), body.get("always"))}


def api_release(q, body):
    """Release the execution worker (conversation state stays in this host)."""
    from .. import ui_host
    ui_host.CLIENT.close()
    statefiles.write(paths.SETTINGS_DIR / "runtime-state.json", {})
    return {"ok": True}


def api_allow(q, body):
    """Paths the person chose in the desktop shell's open panel: the page may preview them."""
    for p in (body or {}).get("paths", [])[:256]:
        if isinstance(p, str) and p:
            ALLOWED_FILES.add(str(Path(p).resolve()))
    return {"ok": True}


def api_reveal(q, body):
    import subprocess
    p = (body or {}).get("path", "")
    if p and Path(p).exists():
        subprocess.Popen(["open", "-R", p])
    return {"ok": True}


ROUTES = {"/api/boot": api_boot, "/api/view": api_view, "/api/pick": api_pick, "/api/remember": api_remember,
          "/api/attach": api_attach, "/api/agents": api_agents, "/api/recipe": api_recipe,
          "/api/answer": api_answer, "/api/release": api_release, "/api/reveal": api_reveal,
          "/api/allow": api_allow}
try:   # the training core: methods, data intake, jobs, recipes (stdlib only; frameworks load in the job processes)
    from ..train import api as _train_api
    ROUTES.update(_train_api.ROUTES)
except Exception as _exc:   # never let it keep the host from starting
    print(f"[BISTRO lean] training routes unavailable: {_exc}", flush=True)


def api_ops_config(q, body):
    """Terminal → Agents: the person's privilege level, folders and caps (the page only, never an agent)."""
    from .. import ops
    c = ops.set_config(body["set"]) if isinstance(body.get("set"), dict) else ops.config()
    return ops.public(c) | ({"token": c["token"]} if body.get("reveal") else {})


# Routes only this app's own page may call (it holds the page cookie): shells, and the agents' privilege settings.
PAGE_ONLY = {"/api/ops/config": api_ops_config}
try:
    from . import term as _term
    PAGE_ONLY.update(_term.ROUTES)
except Exception as _exc:
    print(f"[BISTRO lean] terminal unavailable: {_exc}", flush=True)
ROUTES.update(PAGE_ONLY)
try:   # state topics (long poll) and packs
    from . import state as _state
    ROUTES.update(_state.ROUTES)
    from .. import packs as _packs
    ROUTES.update(_packs.ROUTES)
    # changing what is installed is the page's alone (agents and other local programs cannot call it)
    PAGE_ONLY.update({k: v for k, v in _packs.ROUTES.items() if k.endswith(("/install", "/remove"))})
except Exception as _exc:
    print(f"[BISTRO lean] state or packs unavailable: {_exc}", flush=True)
try:   # ATHANOR: merging (MergeKit) and weight-space programming; heavy work runs in child processes
    from ..merge import api as _athanor_api
    ROUTES.update(_athanor_api.ROUTES)
    PAGE_ONLY.update({k: v for k, v in _athanor_api.ROUTES.items() if k.endswith(("/start", "/stop", "/upload", "/delete"))})
    LONG_ROUTES.update({"/api/athanor/catalog", "/api/athanor/map", "/api/athanor/prune_estimate",
                        "/api/athanor/heal_data", "/api/athanor/upload", "/api/athanor/delete"})
except Exception as _exc:
    print(f"[BISTRO lean] ATHANOR routes unavailable: {_exc}", flush=True)
try:   # evaluation: tasks, scorers, eval jobs, results
    from ..evals import api as _evals_api
    ROUTES.update(_evals_api.ROUTES)
except Exception as _exc:
    print(f"[BISTRO lean] evaluation routes unavailable: {_exc}", flush=True)
try:   # real-file library and metadata-only registration/search
    from .. import library_api as _library_api
    ROUTES.update(_library_api.ROUTES)
    PAGE_ONLY.update(_library_api.PAGE_ONLY)
except Exception as _exc:
    print(f"[BISTRO lean] library unavailable: {_exc}", flush=True)
try:   # one-call remote GPU start for a chosen model (the Colab pop-up)
    from .. import compute_launch as _compute_launch
    ROUTES.update(_compute_launch.ROUTES)
    PAGE_ONLY.update(_compute_launch.PAGE_ONLY)
except Exception as _exc:
    print(f"[BISTRO lean] remote launch unavailable: {_exc}", flush=True)
try:   # model cards (README and config of a Hub id or a folder)
    from . import card as _card
    ROUTES.update(_card.ROUTES)
except Exception as _exc:
    print(f"[BISTRO lean] model cards unavailable: {_exc}", flush=True)
try:   # dry run of an evaluation task (validation and its first rendered row)
    from . import evalpage as _evalpage
    ROUTES.update(_evalpage.ROUTES)
except Exception as _exc:
    print(f"[BISTRO lean] evaluation preview unavailable: {_exc}", flush=True)


def _page_key() -> str:
    """A per-install secret the page receives as an HttpOnly cookie (kept across restarts, so a reload still works)."""
    import secrets
    f = paths.SETTINGS_DIR / "page.key"
    try:
        k = f.read_text().strip()
        if len(k) >= 20:
            return k
    except OSError:
        pass
    k = secrets.token_urlsafe(24)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(k)
    f.chmod(0o600)
    return k


PAGE_KEY = _page_key()
PAGE_COOKIE = f"bistro_page={PAGE_KEY}; HttpOnly; SameSite=Strict; Path=/"


def page_ok(req) -> bool:
    """The request carries the cookie only this app's page received (on top of `trusted`, checked first)."""
    import secrets
    for part in req.headers.get("cookie", "").split(";"):
        k, _, v = part.strip().partition("=")
        if k == "bistro_page" and secrets.compare_digest(v, PAGE_KEY):
            return True
    return False


async def ops_route(req, writer, p):
    """The operator API (`/api/ops/run`, `/api/ops/describe`): the token in the person's settings, no browser."""
    from .. import ops
    if "origin" in req.headers or not ops.token_ok(req.headers.get("authorization", "")):
        return await send(writer, 403, _json({"ok": False, "error": "operator token missing or wrong (Terminal → Agents)"}))
    try:
        body = json.loads(req.body or b"{}")
    except ValueError:
        return await send(writer, 400, b"bad json", "text/plain")
    loop = asyncio.get_running_loop()
    if p == "/api/ops/describe":
        return await send(writer, 200, _json(ops.describe()))
    result = await loop.run_in_executor(POOL, ops.run, str(body.get("code") or ""), str(body.get("client") or "http"))
    return await send(writer, 200, _json(result))


def _light_inputs(runner, fid, values, session):
    """Gradio State belongs to the host, not to the browser's null wire value."""
    if runner.kind(fid) != 'light':
        return values
    with LIGHT_STATE_LOCK:
        saved = LIGHT_STATES.setdefault(session, {})
        out = list(values)
        for i, cid in enumerate(runner.functions[fid]['inputs']):
            c = runner.components.get(cid) or {}
            if c.get('type') == 'state':
                while len(out) <= i:
                    out.append(None)
                out[i] = copy.deepcopy(saved.get(cid, c.get('props', {}).get('value')))
        return out


def _light_outputs(runner, fid, data, session):
    if runner.kind(fid) != 'light':
        return data
    out = list(data)
    with LIGHT_STATE_LOCK:
        saved = LIGHT_STATES.setdefault(session, {})
        for i, cid in enumerate(runner.functions[fid]['outputs']):
            if i >= len(out) or runner.components.get(cid, {}).get('type') != 'state':
                continue
            value = out[i]
            if isinstance(value, dict) and value.get('__type__') == 'update':
                if 'value' in value:
                    saved[cid] = copy.deepcopy(value['value'])
            else:
                saved[cid] = copy.deepcopy(value)
            out[i] = {'__type__': 'update'}
    return out


_RPC_CANCEL: dict = {}


def rpc_stream(body, cancel=None):
    """/api/rpc: a host function runs here; anything else goes to the execution process (bistro_local.rpc)."""
    from .. import rpc as R
    R.load_modules("host")
    name, args, rid = str(body.get("name") or ""), body.get("args") or {}, str(body.get("rid") or "")
    if cancel is None:
        cancel = threading.Event()
        if rid:
            _RPC_CANCEL[rid] = cancel
    try:
        spec = R.REGISTRY.get(name)
        if spec is not None and spec.where == "host":
            from .state import publish
            ctx = R.Ctx(cancelled=cancel, publisher=publish)
            try:
                for kind, value in R.call(name, args, ctx):
                    yield {"event": "data", "data": value} if kind == "data" else {"event": "end", "value": value}
            except BaseException as exc:   # noqa: BLE001
                yield R.error_payload(exc)
            return
        from ..ui_host import CLIENT
        try:
            for item in CLIENT.rpc(name, args, cancel):
                if name == "engine.remote_disconnect" and item.get("event") == "end":
                    # Release happens in the execution worker. Publish the ledger
                    # with the host's offers and caps before confirming it to the page.
                    from ..compute_remote import refresh_colab_after_release, snapshot
                    refresh_colab_after_release(args.get('session_id'))
                    item = {**item, "value": snapshot()}
                yield item
        except BaseException as exc:   # noqa: BLE001
            yield R.error_payload(exc)
    finally:
        if _RPC_CANCEL.get(rid) is cancel:
            _RPC_CANCEL.pop(rid, None)


def api_rpc_cancel(q, body):
    c = _RPC_CANCEL.get(str((body or {}).get("rid") or ""))
    if c is not None:
        c.set()
    return {"ok": c is not None}


def api_rpc_answer(q, body):
    from ..ui_host import CLIENT
    b = body or {}
    return {"ok": CLIENT.answer(b.get("id"), bool(b.get("allow")), bool(b.get("always")))}


_RPC_ROUTES = {"/api/rpc/cancel": api_rpc_cancel, "/api/rpc/answer": api_rpc_answer}
PAGE_ONLY.update(_RPC_ROUTES)
ROUTES.update(_RPC_ROUTES)


def run_stream(body):
    """Generator of NDJSON-ready dicts for one handler call."""
    runner = STATE["runner"]
    fid = int(body["fn"])
    session = body.get("session") or "desk"
    try:
        values = _light_inputs(runner, fid, body.get("values") or [], session)
        for kind, payload in runner.run(fid, values, session, body.get("ed")):
            if kind == "data":
                payload = _light_outputs(runner, fid, payload, session)
                allow_outputs(payload)
                yield {"data": payload}
            elif kind == "note":
                yield {"note": payload}
            elif kind == "skip":
                yield {"skip": True}
            elif kind == "ask":
                yield {"ask": payload}
        yield {"end": True}
    except Exception as exc:
        msg = str(exc) or type(exc).__name__
        if not isinstance(exc, (ValueError, RuntimeError)):
            traceback.print_exc()
        yield {"error": msg}


# ------------------------------------------------------------------------------------------------ HTTP
class Request:
    def __init__(self, method, target, headers, body):
        self.method, self.headers, self.body = method, headers, body
        u = urllib.parse.urlsplit(target)
        self.path = urllib.parse.unquote(u.path)
        self.query = urllib.parse.parse_qs(u.query)


async def read_request(reader):
    line = await reader.readline()
    if not line:
        return None
    try:
        method, target, _ = line.decode("latin-1").split(" ", 2)
    except ValueError:
        return None
    headers = {}
    while True:
        h = await reader.readline()
        if h in (b"\r\n", b"\n", b""):
            break
        k, _, v = h.decode("latin-1").partition(":")
        headers[k.strip().lower()] = v.strip()
    n = int(headers.get("content-length") or 0)
    if n > MAX_BODY:
        return None
    body = await reader.readexactly(n) if n else b""
    return Request(method, target, headers, body)


def _head(status, ctype, length=None, extra=None, chunked=False):
    reason = {200: "OK", 204: "No Content", 304: "Not Modified", 400: "Bad Request", 403: "Forbidden",
              404: "Not Found", 500: "Internal Server Error", 503: "Service Unavailable"}.get(status, "OK")
    h = [f"HTTP/1.1 {status} {reason}", f"Content-Type: {ctype}", "Cache-Control: no-store",
         "X-Content-Type-Options: nosniff"]
    if chunked:
        h.append("Transfer-Encoding: chunked")
    elif length is not None:
        h.append(f"Content-Length: {length}")
    for k, v in (extra or {}).items():
        h.append(f"{k}: {v}")
    return ("\r\n".join(h) + "\r\n\r\n").encode("latin-1")


async def send(writer, status, data: bytes, ctype="application/json", extra=None):
    writer.write(_head(status, ctype, len(data), extra) + data)
    await writer.drain()


def _json(obj) -> bytes:
    return json.dumps(obj, ensure_ascii=False, default=str, separators=(",", ":")).encode()


async def serve_file(writer, p: Path, req, more=None):
    if not p.is_file():
        return await send(writer, 404, b"not found", "text/plain")
    ctype = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
    if p.suffix == ".js":
        ctype = "text/javascript; charset=utf-8"
    elif p.suffix in (".css", ".html", ".svg", ".json", ".md", ".txt"):
        ctype += "; charset=utf-8"
    elif p.suffix == ".woff2":
        ctype = "font/woff2"
    size = p.stat().st_size
    rng = req.headers.get("range")
    if rng and rng.startswith("bytes="):   # media seeking
        a, _, b = rng[6:].partition("-")
        start = int(a or 0)
        end = min(int(b) if b else size - 1, size - 1)
        with p.open("rb") as f:
            f.seek(start)
            data = f.read(end - start + 1)
        writer.write(_head(206, ctype, len(data), {"Content-Range": f"bytes {start}-{end}/{size}",
                                                   "Accept-Ranges": "bytes"}).replace(b"206 OK", b"206 Partial Content") + data)
        return await writer.drain()
    extra = {"Accept-Ranges": "bytes", **(more or {})}
    if "/fonts/" in str(p) or "/katex" in str(p).lower() or "KaTeX_" in p.name:
        extra["Cache-Control"] = "max-age=86400"
    elif "/web/" in str(p):   # the page's own code: revalidated, so an update is never served stale
        extra["Cache-Control"] = "no-cache"
        extra["Last-Modified"] = time.strftime("%a, %d %b %Y %H:%M:%S GMT", time.gmtime(p.stat().st_mtime))
        if req.headers.get("if-modified-since") == extra["Last-Modified"]:
            writer.write(_head(304, ctype, 0, {"Cache-Control": "no-cache", **(more or {})}).replace(b"Cache-Control: no-store\r\n", b"").replace(b"304 OK", b"304 Not Modified"))
            return await writer.drain()
    writer.write(_head(200, ctype, size, extra).replace(b"Cache-Control: no-store\r\n", b"") if "Cache-Control" in extra
                 else _head(200, ctype, size, extra))
    with p.open("rb") as f:
        while chunk := f.read(1 << 20):
            writer.write(chunk)
            await writer.drain()


async def stream(writer, gen_factory, *, reader=None, cancel=None):
    loop = asyncio.get_running_loop()
    q: asyncio.Queue = asyncio.Queue()
    done = object()

    def pump():
        try:
            for item in gen_factory():
                loop.call_soon_threadsafe(q.put_nowait, item)
        finally:
            loop.call_soon_threadsafe(q.put_nowait, done)

    writer.write(_head(200, "application/x-ndjson; charset=utf-8", chunked=True))
    POOL.submit(pump)
    try:
        while True:
            if reader is not None and cancel is not None:
                try:
                    item = await asyncio.wait_for(q.get(), timeout=.2)
                except asyncio.TimeoutError:
                    if reader.at_eof() or writer.is_closing():
                        cancel.set()
                        return
                    continue
            else:
                item = await q.get()
            if item is done:
                break
            line = _json(item) + b"\n"
            writer.write(f"{len(line):x}\r\n".encode() + line + b"\r\n")
            await writer.drain()
        writer.write(b"0\r\n\r\n")
        await writer.drain()
    except (ConnectionError, asyncio.CancelledError):
        if cancel is not None:
            cancel.set()


async def handle(reader, writer):
    try:
        while True:
            req = await read_request(reader)
            if req is None:
                break
            req.reader = reader
            await route(req, writer)
            if req.headers.get("connection", "").lower() == "close":
                break
    except (ConnectionError, asyncio.IncompleteReadError):
        pass
    except Exception:
        traceback.print_exc()
    finally:
        try:
            writer.close()
        except Exception:
            pass


LOOPBACK = {"127.0.0.1", "localhost", "::1"}
PORT = int(os.environ.get("PORT", 7862))


def trusted(req) -> bool:
    """The API answers this app's own page, the desktop shell and local tools, never another site's page: the Host
    must be a loopback name (no DNS rebinding), and a browser's Origin and Sec-Fetch-Site must be this host."""
    names = LOOPBACK | ({os.environ["GRADIO_SERVER_NAME"]} if os.environ.get("GRADIO_SERVER_NAME") else set())
    host = req.headers.get("host", "")
    if host and urllib.parse.urlsplit("//" + host).hostname not in names:
        return False
    origin = req.headers.get("origin")
    if origin is not None:
        o = urllib.parse.urlsplit(origin)
        if o.hostname not in names or (o.port or 80) != PORT:
            return False
    return req.headers.get("sec-fetch-site", "same-origin") in ("same-origin", "none")


async def route(req, writer):
    p = req.path
    if p.startswith("/api/") and p != "/api/health" and not trusted(req):
        return await send(writer, 403, b"forbidden", "text/plain")
    if p in ("/api/ops/run", "/api/ops/describe"):
        return await ops_route(req, writer, p)
    if p in getattr(globals().get("_library_api"),"PAGE_ONLY",{}) and req.method != "POST":
        return await send(writer,400,_json({"error":"Use POST for this action"}))
    if (p in PAGE_ONLY or p == "/api/rpc") and not page_ok(req):
        return await send(writer, 403, b"this route answers the app's own page only", "text/plain")
    if p == "/gradio_api/app_id":   # an older desktop shell waits for this before it shows the page
        return await send(writer, 200, _json({"app_id": "bistro-lean"}))
    if p in ("/", "/index.html"):
        return await serve_file(writer, WEB / "index.html", req, {"Set-Cookie": PAGE_COOKIE})
    if p.startswith("/web/"):
        target = (WEB / p[5:]).resolve()
        return await serve_file(writer, target, req) if WEB in target.parents else await send(writer, 403, b"")
    if p.startswith("/fonts/"):
        target = (REPO / "assets" / "fonts" / p[7:]).resolve()
        return await serve_file(writer, target, req)
    if p.startswith("/assets/"):
        target = (REPO / "assets" / p[8:]).resolve()
        return await serve_file(writer, target, req) if (REPO / "assets") in target.parents else await send(writer, 403, b"")
    if p == "/api/health":
        return await send(writer, 200, _json({"ready": STATE["ready"], "error": STATE["error"], "pid": os.getpid()}))
    if p == "/api/file":
        f = Path((req.query.get("path") or [""])[0])
        if not file_allowed(f):
            return await send(writer, 403, b"forbidden", "text/plain")
        return await serve_file(writer, f, req)
    if not STATE["ready"]:
        return await send(writer, 503, _json({"error": STATE["error"] or "starting"}))
    if p == "/api/legacy.css":
        return await send(writer, 200, STATE.get("legacy_css", b""), "text/css; charset=utf-8")
    if p.startswith("/vendor/"):
        target = _vendor(p[8:])
        return await serve_file(writer, target, req) if target else await send(writer, 404, b"", "text/plain")
    if p == "/api/schema":
        return await send(writer, 200, page_schema())
    body = {}
    if req.body:
        try:
            body = json.loads(req.body)
        except ValueError:
            return await send(writer, 400, b"bad json", "text/plain")
    if p == "/api/run":
        return await stream(writer, lambda: run_stream(body))
    if p == "/api/rpc":   # page-only (PAGE_ONLY check above); outside agents use ops.py
        cancel = threading.Event()
        rid = str(body.get("rid") or "")
        if rid:
            _RPC_CANCEL[rid] = cancel
        picker = body.get("name") in {"engine.hub_search", "engine.download"}
        return await stream(writer, lambda: rpc_stream(body, cancel), reader=getattr(req, 'reader', None) if picker else None, cancel=cancel)
    if p == "/api/rpc/cancel":
        return await send(writer, 200, _json(api_rpc_cancel(req.query, body)))
    fn = ROUTES.get(p)
    if fn is None:
        return await send(writer, 404, b"not found", "text/plain")
    loop = asyncio.get_running_loop()
    try:
        result = await loop.run_in_executor(LONG_POOL if p in LONG_ROUTES else POOL, fn, req.query, body)
        return await send(writer, 200, _json(result))
    except Exception as exc:
        if p in {"/api/train/splits", "/api/train/inspect", "/api/train/row", "/api/train/lengths",
                 "/api/train/budget", "/api/train/check", "/api/train/schedule", "/api/train/optimizers",
                 "/api/model/components", "/api/model/facts"}:
            from ..train.data import FactsUnavailable
            if isinstance(exc, FactsUnavailable):
                error = exc.payload()
            elif isinstance(exc, (ValueError, FileNotFoundError, PermissionError)):
                error = FactsUnavailable(str(exc).splitlines()[-1][:600]).payload()
            else:
                log(f"facts {p}: {type(exc).__name__}: {exc}")
                error = FactsUnavailable("These training facts are unavailable.").payload()
            # core.api reads `error`; include the recovery there as well so
            # older clients show a useful sentence without rendering raw JSON.
            error['error'] += ' ' + error['action']
            return await send(writer, 400, _json(error))
        if p in getattr(globals().get('_library_api'),'ROUTES',{}):
            message = str(exc) or type(exc).__name__
            action = 'Choose an exact library path or valid model/search settings, then retry.' if isinstance(exc,(ValueError,KeyError,TypeError)) else 'Check repository access and the network connection, then retry.'
            return await send(writer,400 if isinstance(exc,(ValueError,KeyError,TypeError)) else 500,
                              _json({'error':message,'action':action}))
        traceback.print_exc()
        return await send(writer, 500, _json({"error": f"{type(exc).__name__}: {exc}"}))


def _vendor(name: str):
    """Math assets ship with the lean server, independently of Python UI packages."""
    base = HERE / "vendor"
    if name in ("katex.js", "katex.css"):
        return base / name if (base / name).is_file() else None
    if name.startswith("KaTeX_") and "/" not in name:
        return base / name if (base / name).is_file() else None
    return None


def _watch_parent():
    pid = os.environ.get("BISTRO_PARENT_PID")
    if not pid:
        return

    def loop():
        while os.getppid() == int(pid):
            time.sleep(2)
        shutdown()
        os._exit(0)
    threading.Thread(target=loop, daemon=True).start()


def shutdown():
    try:
        from . import term
        term.close_all()
    except Exception:
        pass
    try:
        from .. import ui_host
        ui_host.CLIENT.close()
    except Exception:
        pass


def main():
    import atexit
    from .. import IS_MAC
    from . import topics
    if IS_MAC:
        from .. import macmon
        topics.start_telemetry(macmon.MON)
    try:
        from ..course_cloud import start_scheduler
        start_scheduler()
    except Exception as exc:
        log(f"course backup scheduler unavailable: {exc}")
    atexit.register(shutdown)
    from .. import agent_link, compute_remote, openrouter_free, ui_host
    from ..ui import module_settings
    # Metal Flash Attention's isolated check belongs to app start, not to a
    # person's first model load: start it in a child of the idle host, which
    # never imports torch itself (D8).
    try:
        from ..kernels import mfa
        mfa.probe_background_process()
    except Exception as exc:
        log(f"Metal Flash Attention probe unavailable: {exc}")
    module_settings.install_routes(sys.modules[__name__])
    compute_remote.install_routes(sys.modules[__name__])
    openrouter_free.install_routes(sys.modules[__name__])
    agent_link.install_routes(sys.modules[__name__])
    # MANAGER's restart re-executes this process as it was started (interpreter flags, -m target), not the old host
    ui_host.RESTART = lambda: [sys.executable, *(getattr(sys, "orig_argv", None) or [sys.executable, *sys.argv])[1:]]
    _watch_parent()
    threading.Thread(target=prepare, daemon=True, name="lean-prepare").start()
    host = os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1")
    port = PORT

    async def run():
        server = await asyncio.start_server(handle, host, port, limit=1 << 20)
        log(f"Small LM Bistro lean host on http://{host}:{port}")
        if os.environ.get("BISTRO_OPEN_BROWSER", "0") == "1":
            import webbrowser
            webbrowser.open(f"http://{host}:{port}/")
        async with server:
            await server.serve_forever()
    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        pass
    finally:
        shutdown()


if __name__ == "__main__":
    main()
