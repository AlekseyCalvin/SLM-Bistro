"""The active saved agent in the BISTRO chat (runs in the execution worker).

Before every chat turn `prepare()` reads the active agent (`lean/agents.py`), registers its tools in the shared
registry under the source "agent" and returns the environment block for the system prompt. The tool set follows Pi's
minimal harness: read, list, search, write, exact-match edit, shell and Python. Each tool's outputs are capped (2000
lines / 50 KB). File access never leaves the agent's folders. Python runs in the Monty sandbox: no network, no host
imports, folders mounted read-only, or overlay (writes discarded) unless the agent may write.

`ask` permissions block the call until the page answers: `EMIT` (set by the worker) sends the request out, the
worker's stdin loop hands the answer to `answer()`. Without a page that can answer, an `ask` call is denied.
"""
from __future__ import annotations

import fnmatch
import os
import re
import subprocess
import threading
import uuid
from pathlib import Path

from .extensions import REGISTRY, Tool, function

MAX_LINES, MAX_BYTES = 2000, 50_000
SOURCE = "agent"
EMIT = None                      # callable(dict) → the page; set by the execution worker
_WAIT: dict[str, list] = {}      # ask id → [event, allow, always]
_ALWAYS: set[tuple[str, str]] = set()
_STATE = {"agent": None, "sig": None}
_SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".mypy_cache", ".pytest_cache", ".DS_Store"}


# ── answers from the page ──────────────────────────────────────────────────────────────────────────────────────────
def answer(item: dict) -> None:
    w = _WAIT.get(str(item.get("answer")))
    if w:
        w[1], w[2] = bool(item.get("allow")), bool(item.get("always"))
        w[0].set()


def deny_all(forget: bool = False) -> None:
    """Stop answers every waiting request with no; a cleared conversation also forgets "always" answers."""
    for w in list(_WAIT.values()):
        w[1] = w[2] = False
        w[0].set()
    if forget:
        _ALWAYS.clear()


def _permit(agent: dict, cap: str, title: str, summary: str, detail: str = "") -> bool:
    mode = (agent.get("permissions") or {}).get(cap, "off")
    if mode == "allow" or (agent["id"], cap) in _ALWAYS:
        return True
    if mode != "ask" or EMIT is None:
        return False
    aid = uuid.uuid4().hex[:12]
    ev = threading.Event()
    _WAIT[aid] = [ev, False, False]
    try:
        EMIT({"id": aid, "agent": agent.get("name", ""), "tool": cap, "title": title, "summary": summary,
              "detail": detail[:6000]})
        ev.wait(900)
        _, allow, always = _WAIT[aid]
    finally:
        _WAIT.pop(aid, None)
    if allow and always:
        _ALWAYS.add((agent["id"], cap))
    return allow


# ── paths and output caps ──────────────────────────────────────────────────────────────────────────────────────────
def _roots(agent: dict) -> list[Path]:
    out = []
    for f in agent.get("folders") or []:
        try:
            p = Path(f).expanduser().resolve()
        except OSError:
            continue
        if p.is_dir():
            out.append(p)
    return out


def _resolve(agent: dict, path: str) -> Path:
    roots = _roots(agent)
    if not roots:
        raise PermissionError("this agent has no folders")
    text = str(path or ".").strip()
    m = re.match(r"^/work(\d*)(?:/(.*))?$", text)   # the folders' short names, as in the Python sandbox
    if m:
        i = int(m.group(1) or 1) - 1
        if not 0 <= i < len(roots):
            raise PermissionError(f"{text}: there is no /work{m.group(1)}")
        p = (roots[i] / (m.group(2) or "")).resolve()
    else:
        raw = Path(text).expanduser()
        p = (raw if raw.is_absolute() else roots[0] / raw).resolve()
    if not any(p == r or r in p.parents for r in roots):
        raise PermissionError(f"{path} is outside the agent's folders")
    return p


def _show(agent: dict, p: Path) -> str:
    """A path as the model should write it: relative inside the first folder, /workN/… inside the others."""
    for i, r in enumerate(_roots(agent)):
        if p == r or r in p.parents:
            rel = p.relative_to(r).as_posix()
            if i == 0:
                return rel or "."
            return f"/work{i + 1}" + ("/" + rel if rel != "." else "")
    return str(p)


def _cap(text: str, note: str = "") -> str:
    lines = text.splitlines()
    cut = False
    if len(lines) > MAX_LINES:
        lines, cut = lines[:MAX_LINES], True
    out = "\n".join(lines)
    if len(out.encode()) > MAX_BYTES:
        out, cut = out.encode()[:MAX_BYTES].decode("utf-8", "ignore"), True
    if cut:
        out += f"\n[output cut at {MAX_LINES} lines / {MAX_BYTES // 1000} KB{' · ' + note if note else ''}]"
    return out


def _text_of(p: Path) -> str:
    if p.suffix.lower() in (".pdf", ".docx", ".doc", ".rtf", ".odt", ".html", ".htm", ".ipynb"):
        from .lean.attach import describe
        d = describe(str(p))
        if d.get("text"):
            return d["text"]
    data = p.read_bytes()
    if b"\0" in data[:4096]:
        raise ValueError(f"{p.name} is binary ({len(data)} bytes)")
    return data.decode("utf-8", "replace")


# ── tools ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def _read_file(agent, a):
    if not _permit(agent, "read", "Read a file", a.get("path", "")):
        return "error: reading is not allowed for this agent"
    p = _resolve(agent, a["path"])
    lines = _text_of(p).splitlines()
    start = max(int(a.get("offset") or 1), 1)
    n = min(int(a.get("limit") or MAX_LINES), MAX_LINES)
    part = lines[start - 1:start - 1 + n]
    body = "\n".join(f"{i:>6}\t{line}" for i, line in enumerate(part, start))
    more = len(lines) - (start - 1 + len(part))
    return _cap(body, f"{len(lines)} lines in all") + (f"\n[{more} more lines · read with offset={start + len(part)}]"
                                                        if more > 0 else "")


def _list_dir(agent, a):
    if not _permit(agent, "read", "List a folder", a.get("path", ".")):
        return "error: reading is not allowed for this agent"
    base = _resolve(agent, a.get("path") or ".")
    depth = min(max(int(a.get("depth") or 1), 1), 4)
    out = []
    def walk(d: Path, level: int):
        try:
            kids = sorted(d.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))
        except OSError as e:
            out.append(f"{'  ' * level}[{e.strerror}]")
            return
        for k in kids:
            if k.name in _SKIP_DIRS or k.name.startswith("._"):
                continue
            if len(out) >= 400:
                return
            if k.is_dir():
                out.append(f"{'  ' * level}{k.name}/")
                if level + 1 < depth:
                    walk(k, level + 1)
            else:
                try:
                    size = k.stat().st_size
                except OSError:
                    size = 0
                out.append(f"{'  ' * level}{k.name}  {size:,} B")
    walk(base, 0)
    return _show(agent, base) + "/\n" + ("\n".join(out) or "(empty)") + ("\n[first 400 entries]" if len(out) >= 400 else "")


def _grep(agent, a):
    if not _permit(agent, "read", "Search files", a.get("pattern", "")):
        return "error: reading is not allowed for this agent"
    base = _resolve(agent, a.get("path") or ".")
    try:
        rx = re.compile(a["pattern"], 0 if a.get("case_sensitive") else re.I)
    except re.error as e:
        return f"error: bad pattern: {e}"
    glob = a.get("glob") or ""
    hits = []
    files = [base] if base.is_file() else (p for p in base.rglob("*") if p.is_file()
                                            and not any(s in _SKIP_DIRS for s in p.parts))
    for f in files:
        if glob and not fnmatch.fnmatch(f.name, glob):
            continue
        try:
            if f.stat().st_size > 4_000_000:
                continue
            data = f.read_bytes()
        except OSError:
            continue
        if b"\0" in data[:2048]:
            continue
        for i, line in enumerate(data.decode("utf-8", "replace").splitlines(), 1):
            if rx.search(line):
                hits.append(f"{_show(agent, f)}:{i}: {line[:300]}")
                if len(hits) >= 200:
                    return "\n".join(hits) + "\n[first 200 matches]"
    return "\n".join(hits) or "no matches"


def _write_file(agent, a):
    p = _resolve(agent, a["path"])
    content = str(a.get("content", ""))
    verb = "Replace" if p.exists() else "Create"
    n = len(content.splitlines())
    if not _permit(agent, "write", f"{verb} {_show(agent, p)}", f"{n} line{'s' * (n != 1)} · {len(content):,} characters",
                   content):
        return "error: the user declined this write" if (agent.get("permissions") or {}).get("write") == "ask" \
            else "error: writing is not allowed for this agent"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return f"wrote {_show(agent, p)} ({len(content):,} characters)"


def _edit_file(agent, a):
    p = _resolve(agent, a["path"])
    text = p.read_text(encoding="utf-8")
    edits = a.get("edits") or []
    new = text
    for i, e in enumerate(edits, 1):   # Pi's rule: every old text must match exactly once
        old = str(e.get("old", ""))
        n = new.count(old) if old else 0
        if n != 1:
            return f"error: edit {i}: the old text matches {n} times; it must match exactly once"
        new = new.replace(old, str(e.get("new", "")), 1)
    diff = "\n\n".join(f"− {e.get('old', '')}\n+ {e.get('new', '')}" for e in edits)
    if not _permit(agent, "write", f"Edit {_show(agent, p)}", f"{len(edits)} change{'s' * (len(edits) != 1)}", diff):
        return "error: the user declined this edit" if (agent.get("permissions") or {}).get("write") == "ask" \
            else "error: writing is not allowed for this agent"
    p.write_text(new, encoding="utf-8")
    return f"edited {_show(agent, p)} ({len(edits)} change{'s' * (len(edits) != 1)})"


def _run_shell(agent, a):
    roots = _roots(agent)
    if not roots:
        return "error: this agent has no folders"
    cmd = str(a.get("command", ""))
    if not _permit(agent, "shell", "Run a command", f"in {roots[0]}", cmd):
        return "error: the user declined this command" if (agent.get("permissions") or {}).get("shell") == "ask" \
            else "error: shell commands are not allowed for this agent"
    timeout = min(max(int(a.get("timeout") or 60), 1), 600)
    env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "USER", "SHELL")}
    try:
        r = subprocess.run(["/bin/zsh", "-lc", cmd], cwd=roots[0], env=env, capture_output=True, text=True,
                           timeout=timeout)
    except subprocess.TimeoutExpired as e:
        return _cap(f"[timed out after {timeout} s]\n{e.stdout or ''}{e.stderr or ''}")
    out = (r.stdout or "") + (("\n[stderr]\n" + r.stderr) if r.stderr else "")
    return _cap(f"[exit {r.returncode}]\n{out}".rstrip())


_POOL = {"monty": None}
_POOL_LOCK = threading.Lock()


def _monty():
    with _POOL_LOCK:
        if _POOL["monty"] is None:
            from pydantic_monty import Monty
            _POOL["monty"] = Monty().__enter__()
        return _POOL["monty"]


def _run_python(agent, a):
    code = str(a.get("code", ""))
    if not _permit(agent, "python", "Run Python in the sandbox", "Monty · no network, folders mounted", code):
        return "error: the user declined this code" if (agent.get("permissions") or {}).get("python") == "ask" \
            else "error: Python is not allowed for this agent"
    from pydantic_monty import MountDir
    roots = _roots(agent)
    writable = (agent.get("permissions") or {}).get("write") == "allow"
    mounts, names = [], set()
    for i, r in enumerate(roots):
        v = "/work" if i == 0 else f"/work{i + 1}"
        names.add(v)
        mounts.append(MountDir(host_path=str(r), virtual_path=v, mode="read-write" if writable else "overlay"))
    out: list[str] = []
    limits = {"max_feed_duration_secs": min(float(a.get("timeout") or 30), 120.0), "max_memory": 512 << 20}
    try:
        with _monty().checkout(limits=limits) as s:
            result = s.feed_run(code, mount=mounts or None, cwd="/work" if mounts else None,
                                print_callback=lambda _stream, text: out.append(text))
    except Exception as e:
        return _cap("".join(out) + f"\n[{type(e).__name__}] {e}")
    tail = "" if result is None else f"\n→ {result!r}"
    where = ", ".join(f"{m}" for m in sorted(names)) or "no folders"
    return _cap(("".join(out) + tail).strip() or "(no output)") + f"\n[mounted {where} · {'read-write' if writable else 'overlay: writes discarded'}]"


def _tools(agent: dict) -> list[Tool]:
    perms = agent.get("permissions") or {}
    on = lambda cap: perms.get(cap, "off") != "off"   # noqa: E731
    specs = []
    if on("read"):
        specs += [
            (function("read_file", "Read a text file (PDF, Word and notebooks as text) from the agent's folders, with line numbers.",
                      {"path": {"type": "string", "description": "Relative to /work (e.g. notes.md), or /work/…, /work2/…"},
                       "offset": {"type": "integer", "description": "First line, 1-based"},
                       "limit": {"type": "integer", "description": "Number of lines (max 2000)"}}, ["path"]), _read_file),
            (function("list_dir", "List a folder in the agent's folders.",
                      {"path": {"type": "string"}, "depth": {"type": "integer", "description": "1-4 levels"}}), _list_dir),
            (function("grep", "Search text files for a regular expression.",
                      {"pattern": {"type": "string"}, "path": {"type": "string"},
                       "glob": {"type": "string", "description": "File name filter, e.g. *.md"},
                       "case_sensitive": {"type": "boolean"}}, ["pattern"]), _grep)]
    if on("write"):
        specs += [
            (function("write_file", "Create or replace a file in the agent's folders.",
                      {"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"]), _write_file),
            (function("edit_file", "Replace exact text in a file; each old text must occur exactly once.",
                      {"path": {"type": "string"},
                       "edits": {"type": "array", "items": {"type": "object", "properties": {"old": {"type": "string"}, "new": {"type": "string"}},
                                                            "required": ["old", "new"], "additionalProperties": False}}},
                      ["path", "edits"]), _edit_file)]
    if on("shell"):
        specs.append((function("run_shell", "Run a shell command (zsh) in the first folder.",
                               {"command": {"type": "string"}, "timeout": {"type": "integer", "description": "Seconds, max 600"}},
                               ["command"]), _run_shell))
    if on("python"):
        specs.append((function("run_python", "Run Python in a sandbox (no network, no installed packages). The folders are "
                               "mounted at /work, /work2, …; print() output and the last expression come back.",
                               {"code": {"type": "string"}, "timeout": {"type": "number"}}, ["code"]), _run_python))

    def bind(fn):
        def call(args, _fn=fn):
            try:
                return _fn(agent, args or {})
            except (OSError, ValueError, PermissionError, KeyError) as e:
                return f"error: {type(e).__name__}: {e}"
        return call
    return [Tool(schema, bind(fn), SOURCE) for schema, fn in specs] if _roots(agent) or on("python") else []


# ── each chat turn ─────────────────────────────────────────────────────────────────────────────────────────────────
def _project_notes(agent: dict) -> str:
    roots = _roots(agent)
    if not roots or not agent.get("context_files", True):
        return ""
    for name in ("AGENTS.md", "CLAUDE.md", ".agents.md"):
        p = roots[0] / name
        if p.is_file():
            try:
                text = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            return f"Project notes from {name} (the folder's own instructions):\n{text[:8000]}"
    return ""


def prepare() -> str:
    """Register the active agent's tools; return its environment block for the system prompt ('' for none)."""
    from .lean import agents as A
    agent = A.active()
    sig = None if agent is None else (agent["id"], agent.get("updated"), tuple(agent.get("folders") or []),
                                      tuple(sorted((agent.get("permissions") or {}).items())))
    if sig != _STATE["sig"]:
        try:
            REGISTRY.replace(SOURCE, _tools(agent) if agent else [])
        except ValueError as e:   # a name another provider already uses (an MCP server's read_file, say)
            from bistro.telemetry import log_space
            log_space("AGENT", f"tools not registered: {e}")
            REGISTRY.replace(SOURCE, [])
        _STATE.update(agent=agent, sig=sig)
    if agent is None:
        return ""
    roots = _roots(agent)
    perms = agent.get("permissions") or {}
    ask = [k for k, v in perms.items() if v == "ask"]
    lines = [f"You are working as the agent “{agent.get('name')}”."]
    if roots:
        names = ", ".join(f"/work{'' if i == 0 else i + 1} = {r}" for i, r in enumerate(roots))
        lines.append(f"Your folders: {names}. Write paths relative to /work (e.g. notes.md) or as /work/…; "
                     "the same names work in run_python.")
    tools = [t.schema["function"]["name"] for t in REGISTRY.snapshot() if t.source == SOURCE]
    if tools:
        lines.append("Your file and code tools: " + ", ".join(tools) + ". Use them instead of guessing file contents.")
    if ask:
        lines.append("Calls that " + " / ".join(ask) + " wait for the user's approval; a declined call returns an error.")
    notes = _project_notes(agent)
    return "\n".join(["<environment>", *lines, "</environment>", notes]).strip()


def builtins() -> list[str] | None:
    agent = _STATE.get("agent")
    return list(agent.get("builtins") or []) if agent else None
