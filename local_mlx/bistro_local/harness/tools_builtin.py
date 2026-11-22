"""Built-in agentic tools with per-tool permissions (off · ask · allow), secret guards, and output caps.

Default tool set is active from first launch — zero setup, zero placeholders
(no weather, calculator, or current_time).

Ported patterns:
- Pi ``tools/{read,write,edit,ls,find,grep,bash,truncate}.ts`` (MIT): compact flat schemas, head/tail caps
- Oh-My-Pi ``tools/{approval,output-meta}.ts`` (MIT): approval tiers, artifact spilling > 50 KB
- oMLX ``websearch.py`` (Apache-2.0): zero-config web search and SSRF-guarded page fetch

Host-safe for catalog listing: heavy optional tools (Monty sandbox, web fetch)
are imported lazily only when executed.
"""
from __future__ import annotations

import difflib
import fnmatch
import json
import os
import re
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .. import paths

DEFAULT_MAX_LINES = 2000
DEFAULT_MAX_BYTES = 50 * 1024
SHELL_MAX_LINES = 200
SHELL_MAX_BYTES = 16 * 1024
GREP_MAX_MATCHES = 50
GREP_MAX_LINE_CHARS = 500
LIST_MAX_ENTRIES = 200

_SKIP_DIRS = frozenset({
    ".git", "node_modules", "__pycache__", ".venv", "venv",
    ".mypy_cache", ".pytest_cache", ".DS_Store", ".tox", "dist", "build",
})

# Security guard: secrets and Keychain are strictly off-limits to tools.
_FORBIDDEN_FILENAMES = frozenset({
    "hf2.txt", "secrets.json", "secrets.env", "credentials.json",
    "token", "stored_tokens", ".netrc",
})
_FORBIDDEN_SHELL_PATTERNS = (
    re.compile(r"\bsecurity\s+(?:find-generic-password|find-internet-password|dump-keychain|export|unlock-keychain)\b", re.I),
    re.compile(r"\bhf2\.txt\b", re.I),
    re.compile(r"\.bistro_local[/\\]secrets", re.I),
    re.compile(r"Library[/\\]Keychains", re.I),
)
_SAFE_ENV_KEYS = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "USER", "SHELL", "TERM")


@dataclass(frozen=True)
class ToolSpec:
    name: str
    category: str               # "read" | "write" | "exec" | "web" | "memory"
    default_permission: str     # "off" | "ask" | "allow"
    enabled_by_default: bool
    schema: dict[str, Any]
    summary: str


@dataclass
class ToolExecResult:
    content: str
    is_error: bool = False
    truncated: bool = False
    artifact_path: str = ""
    diff: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


def _schema(name: str, description: str, properties: dict[str, Any], required: tuple[str, ...] = ()) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(required),
                "additionalProperties": False,
            },
        },
    }


BUILTIN_SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="list_dir",
        category="read",
        default_permission="allow",
        enabled_by_default=True,
        summary="List files and folders (depth 1-3)",
        schema=_schema(
            "list_dir",
            "List files and folders in a directory (depth 1-3). Use before reading unknown folders.",
            {
                "path": {"type": "string", "description": "Directory path (default: workspace root)."},
                "glob": {"type": "string", "description": "Optional filename glob filter, e.g. *.py."},
                "depth": {"type": "integer", "description": "Recursion depth 1-3 (default: 2)."},
            },
        ),
    ),
    ToolSpec(
        name="glob",
        category="read",
        default_permission="allow",
        enabled_by_default=True,
        summary="Find files matching a glob pattern",
        schema=_schema(
            "glob",
            "Find files matching a glob pattern such as **/*.py or src/*.js.",
            {
                "pattern": {"type": "string", "description": "Glob pattern to match."},
                "path": {"type": "string", "description": "Base directory (default: workspace root)."},
            },
            required=("pattern",),
        ),
    ),
    ToolSpec(
        name="grep",
        category="read",
        default_permission="allow",
        enabled_by_default=True,
        summary="Search file contents by regex or text",
        schema=_schema(
            "grep",
            "Search file contents by regex or literal pattern. Returns file:line matches.",
            {
                "pattern": {"type": "string", "description": "Regex or literal text to find."},
                "path": {"type": "string", "description": "File or directory to search (default: workspace root)."},
                "glob": {"type": "string", "description": "Optional file filter, e.g. *.py."},
                "literal": {"type": "boolean", "description": "Treat pattern as literal text instead of regex."},
            },
            required=("pattern",),
        ),
    ),
    ToolSpec(
        name="read_file",
        category="read",
        default_permission="allow",
        enabled_by_default=True,
        summary="Read a line-numbered file slice",
        schema=_schema(
            "read_file",
            "Read a file slice with line numbers. Supports text, code, JSON/CSV, PDF, and DOCX.",
            {
                "path": {"type": "string", "description": "File path relative to workspace or absolute."},
                "offset": {"type": "integer", "description": "1-based starting line (default: 1)."},
                "limit": {"type": "integer", "description": "Max lines to read (default: 200, max: 2000)."},
            },
            required=("path",),
        ),
    ),
    ToolSpec(
        name="edit_file",
        category="write",
        default_permission="ask",
        enabled_by_default=True,
        summary="Replace exact unique text snippets in a file",
        schema=_schema(
            "edit_file",
            "Replace exact unique text snippets in an existing file.",
            {
                "path": {"type": "string", "description": "Target file path."},
                "edits": {
                    "type": "array",
                    "description": "List of exact replacements.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "old_text": {"type": "string", "description": "Exact unique text in the file."},
                            "new_text": {"type": "string", "description": "Replacement text."},
                        },
                        "required": ["old_text", "new_text"],
                        "additionalProperties": False,
                    },
                },
            },
            required=("path", "edits"),
        ),
    ),
    ToolSpec(
        name="write_file",
        category="write",
        default_permission="ask",
        enabled_by_default=True,
        summary="Create or overwrite a file",
        schema=_schema(
            "write_file",
            "Create a new file or overwrite an existing file completely.",
            {
                "path": {"type": "string", "description": "Target file path."},
                "content": {"type": "string", "description": "Complete file contents."},
            },
            required=("path", "content"),
        ),
    ),
    ToolSpec(
        name="run_shell",
        category="exec",
        default_permission="ask",
        enabled_by_default=True,
        summary="Run a shell command in the workspace",
        schema=_schema(
            "run_shell",
            "Run a shell command in the workspace directory.",
            {
                "command": {"type": "string", "description": "Shell command to execute."},
                "timeout": {"type": "integer", "description": "Timeout in seconds (default: 30, max: 300)."},
            },
            required=("command",),
        ),
    ),
    ToolSpec(
        name="web_search",
        category="web",
        default_permission="allow",
        enabled_by_default=True,
        summary="Search the web (no API key required)",
        schema=_schema(
            "web_search",
            "Search the web for current information; returns titles, URLs, and snippets.",
            {
                "query": {"type": "string", "description": "Search query, up to 300 characters."},
                "max_results": {"type": "integer", "description": "Number of results (default: 3, max: 8)."},
            },
            required=("query",),
        ),
    ),
    ToolSpec(
        name="fetch_url",
        category="web",
        default_permission="allow",
        enabled_by_default=True,
        summary="Fetch a public web page as Markdown",
        schema=_schema(
            "fetch_url",
            "Fetch a public http/https URL and return readable Markdown content.",
            {
                "url": {"type": "string", "description": "Absolute http or https URL."},
            },
            required=("url",),
        ),
    ),
    ToolSpec(
        name="run_python",
        category="exec",
        default_permission="ask",
        enabled_by_default=False,
        summary="Run Python in the Monty sandbox",
        schema=_schema(
            "run_python",
            "Run sandboxed Python code (no network, workspace mounted).",
            {
                "code": {"type": "string", "description": "Python code to run."},
                "timeout": {"type": "integer", "description": "Timeout in seconds (default: 30, max: 120)."},
            },
            required=("code",),
        ),
    ),
)

BUILTIN_BY_NAME: dict[str, ToolSpec] = {s.name: s for s in BUILTIN_SPECS}


def default_permissions() -> dict[str, str]:
    """Default per-tool permission map on a fresh install."""
    return {
        s.name: (s.default_permission if s.enabled_by_default else "off")
        for s in BUILTIN_SPECS
    }


def _is_forbidden_path(p: Path) -> str | None:
    """Return a refusal reason if `p` touches Bistro secrets, Keychain, or `hf2.txt`."""
    try:
        rp = p.expanduser().resolve()
    except OSError:
        rp = p.expanduser().absolute()
    name_low = rp.name.lower()
    if name_low in _FORBIDDEN_FILENAMES or name_low.endswith((".keychain", ".keychain-db", ".pem", ".p12")):
        return f"Access denied: {rp.name} is a protected credential or secret file."

    # Never allow reading/writing secrets under ~/.bistro_local (or active SETTINGS_DIR).
    settings_dirs = [Path(paths.SETTINGS_DIR).expanduser().resolve(), (Path.home() / ".bistro_local").resolve()]
    for sdir in settings_dirs:
        if rp == sdir or sdir in rp.parents:
            rel = rp.relative_to(sdir).as_posix().lower() if rp != sdir else ""
            if any(tok in rel for tok in ("secret", "credential", "token", "key", "auth", "cookie", "session-pins")):
                return "Access denied: Bistro secrets and credentials are off-limits to tools."
            if rp == sdir / "settings.json":
                return "Access denied: settings.json may contain private configuration."

    keychain_dirs = [
        (Path.home() / "Library" / "Keychains").resolve(),
        Path("/Library/Keychains"),
        Path("/System/Library/Keychains"),
    ]
    for kdir in keychain_dirs:
        if rp == kdir or kdir in rp.parents:
            return "Access denied: macOS Keychain is off-limits to tools."
    return None


def _is_forbidden_shell(command: str) -> str | None:
    for rx in _FORBIDDEN_SHELL_PATTERNS:
        if rx.search(command):
            return "Command blocked: accessing Keychain or Bistro secret files is not allowed."
    return None


def truncate_head(
    text: str,
    max_lines: int = DEFAULT_MAX_LINES,
    max_bytes: int = DEFAULT_MAX_BYTES,
    note: str = "",
) -> tuple[str, bool]:
    lines = text.splitlines()
    cut = False
    if len(lines) > max_lines:
        lines, cut = lines[:max_lines], True
    out = "\n".join(lines)
    raw = out.encode("utf-8")
    if len(raw) > max_bytes:
        out = raw[:max_bytes].decode("utf-8", errors="ignore")
        cut = True
    if cut:
        extra = f" · {note}" if note else ""
        out += f"\n[output truncated at {max_lines} lines / {max_bytes // 1024} KB{extra}]"
    return out, cut


def truncate_tail(
    text: str,
    max_lines: int = SHELL_MAX_LINES,
    max_bytes: int = SHELL_MAX_BYTES,
    *,
    artifacts_dir: Path | None = None,
    call_id: str = "",
) -> tuple[str, bool, str]:
    raw_bytes = text.encode("utf-8")
    lines = text.splitlines()
    cut = len(lines) > max_lines or len(raw_bytes) > max_bytes
    artifact_path = ""
    if cut and artifacts_dir is not None and len(raw_bytes) > DEFAULT_MAX_BYTES:
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        fname = f"{call_id or 'shell'}.log"
        ap = artifacts_dir / fname
        ap.write_bytes(raw_bytes)
        artifact_path = str(ap)

    if len(lines) > max_lines:
        lines = lines[-max_lines:]
    out = "\n".join(lines)
    encoded = out.encode("utf-8")
    if len(encoded) > max_bytes:
        out = encoded[-max_bytes:].decode("utf-8", errors="ignore")
    if cut:
        prefix = f"[showing tail: last {max_lines} lines / {max_bytes // 1024} KB"
        if artifact_path:
            prefix += f" · full log saved to {artifact_path}"
        prefix += "]\n"
        out = prefix + out
    return out, cut, artifact_path


def folder_manifest(folder: str | Path, max_entries: int = 20) -> str:
    """Compact directory manifest for attached folders (counters file-by-file dataset scanning)."""
    root = Path(folder).expanduser().resolve()
    if not root.is_dir():
        return f"<folder path={str(root)!r}>(not a directory)</folder>"
    file_count = 0
    total_bytes = 0
    exts: Counter[str] = Counter()
    sample: list[str] = []
    for cur, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS and not d.startswith("._"))
        for f in sorted(files):
            if f.startswith("._"):
                continue
            p = Path(cur) / f
            file_count += 1
            ext = p.suffix.lower() or "(no ext)"
            exts[ext] += 1
            try:
                sz = p.stat().st_size
            except OSError:
                sz = 0
            total_bytes += sz
            if len(sample) < max_entries:
                rel = p.relative_to(root).as_posix()
                sample.append(f"  {rel} ({sz:,} B)")
            if file_count >= 5000:
                break
        if file_count >= 5000:
            break

    ext_summary = ", ".join(f"{k}: {v}" for k, v in exts.most_common(6)) or "none"
    size_str = f"{total_bytes / (1 << 20):.2f} MB" if total_bytes >= (1 << 20) else f"{total_bytes / 1024:.1f} KB"
    count_str = f"{file_count}+" if file_count >= 5000 else str(file_count)
    body = [
        f"Attached folder: {root}",
        f"Summary: {count_str} files · {size_str} · types: {ext_summary}",
        f"First {len(sample)} entries:",
        *sample,
    ]
    if file_count > max_entries:
        body.append(
            "Note: Do NOT read files one by one. Use grep, glob, list_dir, or run_shell to search or aggregate."
        )
    return "\n".join(body)


class ToolRuntime:
    """Executes built-in (and optional MCP/skill/memory) tools with permissions and approvals."""

    def __init__(
        self,
        *,
        workspace_roots: list[str | Path] | None = None,
        permissions: dict[str, str] | None = None,
        ask_fn: Callable[[dict[str, Any]], tuple[bool, bool]] | None = None,
        session_allows: set[str] | None = None,
        artifacts_dir: Path | None = None,
        extra_tools: dict[str, tuple[dict[str, Any], Callable[[dict[str, Any]], ToolExecResult | str], str]] | None = None,
    ):
        roots = []
        for r in (workspace_roots or []):
            try:
                rp = Path(r).expanduser().resolve()
                if rp.is_dir():
                    roots.append(rp)
            except OSError:
                continue
        if not roots:
            scratch = Path(paths.SETTINGS_DIR) / "scratch"
            scratch.mkdir(parents=True, exist_ok=True)
            roots = [scratch.resolve()]
        self.roots: list[Path] = roots
        self.permissions: dict[str, str] = default_permissions()
        if permissions:
            for k, v in permissions.items():
                if v in ("off", "ask", "allow"):
                    self.permissions[k] = v
        self.ask_fn = ask_fn
        self.session_allows: set[str] = session_allows if session_allows is not None else set()
        self.artifacts_dir = artifacts_dir
        self.extra_tools = extra_tools or {}
        for _ename, (_eschema, _efn, _edef) in self.extra_tools.items():
            if _ename not in self.permissions and _edef in ("off", "ask", "allow"):
                self.permissions[_ename] = _edef

    def enabled_schemas(self) -> list[dict[str, Any]]:
        schemas: list[dict[str, Any]] = []
        seen: set[str] = set()
        for spec in BUILTIN_SPECS:
            if self.permissions.get(spec.name, "off") != "off":
                schemas.append(spec.schema)
                seen.add(spec.name)
        for name, (schema, _fn, default_perm) in self.extra_tools.items():
            if name in seen:
                continue
            if self.permissions.get(name, default_perm) != "off":
                schemas.append(schema)
                seen.add(name)
        return schemas

    def _in_workspace(self, p: Path) -> bool:
        try:
            rp = p.resolve()
        except OSError:
            rp = p.absolute()
        return any(rp == r or r in rp.parents for r in self.roots)

    def _resolve_path(self, raw: str | None) -> Path:
        text = str(raw or ".").strip()
        if not text:
            return self.roots[0]
        p = Path(text).expanduser()
        if not p.is_absolute():
            p = self.roots[0] / p
        return p.resolve()

    def _display_path(self, p: Path) -> str:
        for r in self.roots:
            if p == r or r in p.parents:
                rel = p.relative_to(r).as_posix()
                return rel or "."
        return str(p)

    def _authorize(
        self,
        tool_name: str,
        title: str,
        summary: str,
        detail: str = "",
        *,
        outside_workspace: bool = False,
        args: dict[str, Any] | None = None,
    ) -> tuple[bool, str]:
        mode = self.permissions.get(tool_name, "off")
        if mode == "off":
            return False, f"error: tool '{tool_name}' is turned off"
        # Reads inside attached workspace are allowed when mode=='allow'; outside workspace escalates to 'ask'.
        effective = "ask" if (outside_workspace and mode == "allow") else mode
        cache_key = f"{tool_name}:outside" if outside_workspace else tool_name
        if effective == "allow" or cache_key in self.session_allows:
            return True, ""
        if self.ask_fn is None:
            return False, f"error: '{tool_name}' requires user approval (no approval channel connected)"
        allow, always = self.ask_fn({
            "tool": tool_name,
            "title": title,
            "summary": summary,
            "detail": detail[:6000],
            "args": args or {},
        })
        if allow and always:
            self.session_allows.add(cache_key)
        if not allow:
            return False, f"error: user denied '{tool_name}' ({summary})"
        return True, ""

    def execute(self, name: str, arguments: dict[str, Any], *, call_id: str = "") -> ToolExecResult:
        args = arguments if isinstance(arguments, dict) else {}
        if name in self.extra_tools and name not in BUILTIN_BY_NAME:
            schema, fn, default_perm = self.extra_tools[name]
            mode = self.permissions.get(name, default_perm)
            if mode == "off":
                return ToolExecResult(f"error: tool '{name}' is turned off", is_error=True)
            if mode == "ask":
                ok, err = self._authorize(name, f"Run {name}", json.dumps(args, ensure_ascii=False)[:180], json.dumps(args, ensure_ascii=False, indent=2), args=args)
                if not ok:
                    return ToolExecResult(err, is_error=True)
            try:
                out = fn(args)
                if isinstance(out, ToolExecResult):
                    return out
                return ToolExecResult(str(out))
            except Exception as exc:
                return ToolExecResult(f"error: {type(exc).__name__}: {exc}", is_error=True)

        handlers = {
            "list_dir": self._list_dir,
            "glob": self._glob,
            "grep": self._grep,
            "read_file": self._read_file,
            "edit_file": self._edit_file,
            "write_file": self._write_file,
            "run_shell": self._run_shell,
            "web_search": self._web_search,
            "fetch_url": self._fetch_url,
            "run_python": self._run_python,
        }
        handler = handlers.get(name)
        if handler is None:
            return ToolExecResult(f"error: unknown tool '{name}'", is_error=True)
        try:
            return handler(args, call_id=call_id)
        except Exception as exc:
            return ToolExecResult(f"error: {type(exc).__name__}: {exc}", is_error=True)

    def _list_dir(self, a: dict[str, Any], **_kw) -> ToolExecResult:
        base = self._resolve_path(a.get("path") or ".")
        forbid = _is_forbidden_path(base)
        if forbid:
            return ToolExecResult(f"error: {forbid}", is_error=True)
        ok, err = self._authorize(
            "list_dir", "List directory", str(base), outside_workspace=not self._in_workspace(base), args=a,
        )
        if not ok:
            return ToolExecResult(err, is_error=True)
        if not base.exists():
            return ToolExecResult(f"error: directory not found: {base}", is_error=True)
        if not base.is_dir():
            return ToolExecResult(f"error: not a directory: {base}", is_error=True)
        depth = max(1, min(int(a.get("depth") or 2), 3))
        glob_pat = str(a.get("glob") or "").strip()
        out: list[str] = []

        def walk(d: Path, level: int):
            try:
                kids = sorted(d.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))
            except OSError as exc:
                out.append(f"{'  ' * level}[{exc.strerror}]")
                return
            for k in kids:
                if k.name in _SKIP_DIRS or k.name.startswith("._"):
                    continue
                if _is_forbidden_path(k):
                    continue
                if len(out) >= LIST_MAX_ENTRIES:
                    return
                if k.is_dir():
                    if not glob_pat or level + 1 < depth:
                        out.append(f"{'  ' * level}{k.name}/")
                    if level + 1 < depth:
                        walk(k, level + 1)
                else:
                    if glob_pat and not fnmatch.fnmatch(k.name, glob_pat):
                        continue
                    try:
                        sz = k.stat().st_size
                    except OSError:
                        sz = 0
                    out.append(f"{'  ' * level}{k.name}  {sz:,} B")

        walk(base, 0)
        body = f"{self._display_path(base)}/\n" + ("\n".join(out) or "(empty)")
        truncated = len(out) >= LIST_MAX_ENTRIES
        if truncated:
            body += f"\n[first {LIST_MAX_ENTRIES} entries]"
        capped, cap_cut = truncate_head(body)
        return ToolExecResult(capped, truncated=truncated or cap_cut)

    def _glob(self, a: dict[str, Any], **_kw) -> ToolExecResult:
        pattern = str(a.get("pattern") or "").strip()
        if not pattern:
            return ToolExecResult("error: glob requires a pattern", is_error=True)
        base = self._resolve_path(a.get("path") or ".")
        forbid = _is_forbidden_path(base)
        if forbid:
            return ToolExecResult(f"error: {forbid}", is_error=True)
        ok, err = self._authorize(
            "glob", "Find files", f"{pattern} in {base}", outside_workspace=not self._in_workspace(base), args=a,
        )
        if not ok:
            return ToolExecResult(err, is_error=True)
        if not base.is_dir():
            return ToolExecResult(f"error: directory not found: {base}", is_error=True)
        matches: list[str] = []
        for p in sorted(base.glob(pattern)):
            if any(part in _SKIP_DIRS for part in p.parts) or p.name.startswith("._"):
                continue
            if _is_forbidden_path(p):
                continue
            matches.append(self._display_path(p) + ("/" if p.is_dir() else ""))
            if len(matches) >= LIST_MAX_ENTRIES:
                break
        body = "\n".join(matches) if matches else "no matches"
        truncated = len(matches) >= LIST_MAX_ENTRIES
        if truncated:
            body += f"\n[first {LIST_MAX_ENTRIES} matches]"
        capped, cap_cut = truncate_head(body)
        return ToolExecResult(capped, truncated=truncated or cap_cut)

    def _grep(self, a: dict[str, Any], **_kw) -> ToolExecResult:
        pattern = str(a.get("pattern") or "")
        if not pattern:
            return ToolExecResult("error: grep requires a pattern", is_error=True)
        base = self._resolve_path(a.get("path") or ".")
        forbid = _is_forbidden_path(base)
        if forbid:
            return ToolExecResult(f"error: {forbid}", is_error=True)
        ok, err = self._authorize(
            "grep", "Search files", f"{pattern!r} in {base}", outside_workspace=not self._in_workspace(base), args=a,
        )
        if not ok:
            return ToolExecResult(err, is_error=True)
        if not base.exists():
            return ToolExecResult(f"error: path not found: {base}", is_error=True)
        try:
            rx = re.compile(re.escape(pattern) if a.get("literal") else pattern, re.I)
        except re.error as exc:
            return ToolExecResult(f"error: invalid regex: {exc}", is_error=True)
        glob_pat = str(a.get("glob") or "").strip()
        hits: list[str] = []
        files = [base] if base.is_file() else (
            p for p in base.rglob("*")
            if p.is_file() and not any(s in _SKIP_DIRS for s in p.parts) and not p.name.startswith("._")
        )
        for f in files:
            if glob_pat and not fnmatch.fnmatch(f.name, glob_pat):
                continue
            if _is_forbidden_path(f):
                continue
            try:
                if f.stat().st_size > 4_000_000:
                    continue
                data = f.read_bytes()
            except OSError:
                continue
            if b"\0" in data[:2048]:
                continue
            for idx, line in enumerate(data.decode("utf-8", errors="replace").splitlines(), 1):
                if rx.search(line):
                    hits.append(f"{self._display_path(f)}:{idx}: {line[:GREP_MAX_LINE_CHARS]}")
                    if len(hits) >= GREP_MAX_MATCHES:
                        body, cut = truncate_head("\n".join(hits) + f"\n[first {GREP_MAX_MATCHES} matches]")
                        return ToolExecResult(body, truncated=True or cut)
        body, cut = truncate_head("\n".join(hits) if hits else "no matches")
        return ToolExecResult(body, truncated=cut)

    def _read_file(self, a: dict[str, Any], **_kw) -> ToolExecResult:
        raw_path = str(a.get("path") or "").strip()
        if not raw_path:
            return ToolExecResult("error: read_file requires a path", is_error=True)
        p = self._resolve_path(raw_path)
        forbid = _is_forbidden_path(p)
        if forbid:
            return ToolExecResult(f"error: {forbid}", is_error=True)
        ok, err = self._authorize(
            "read_file", "Read file", str(p), outside_workspace=not self._in_workspace(p), args=a,
        )
        if not ok:
            return ToolExecResult(err, is_error=True)
        if not p.is_file():
            return ToolExecResult(f"error: file not found: {p}", is_error=True)

        text = ""
        if p.suffix.lower() in (".pdf", ".docx", ".doc", ".rtf", ".odt", ".ipynb"):
            try:
                from ..lean.attach import describe
                d = describe(str(p))
                text = d.get("text") or ""
            except Exception:
                text = ""
        if not text:
            data = p.read_bytes()
            if b"\0" in data[:4096]:
                return ToolExecResult(f"error: {p.name} is binary ({len(data):,} bytes)", is_error=True)
            text = data.decode("utf-8", errors="replace")

        lines = text.splitlines()
        start = max(1, int(a.get("offset") or 1))
        limit = max(1, min(int(a.get("limit") or 200), DEFAULT_MAX_LINES))
        part = lines[start - 1 : start - 1 + limit]
        body = "\n".join(f"{i:>6}\t{line}" for i, line in enumerate(part, start))
        more = len(lines) - (start - 1 + len(part))
        capped, cut = truncate_head(body, note=f"{len(lines)} lines total")
        if more > 0:
            capped += f"\n[{more} more lines · read with offset={start + len(part)}]"
        return ToolExecResult(capped, truncated=cut or more > 0, meta={"path": str(p)})

    def _edit_file(self, a: dict[str, Any], **_kw) -> ToolExecResult:
        raw_path = str(a.get("path") or "").strip()
        if not raw_path:
            return ToolExecResult("error: edit_file requires a path", is_error=True)
        p = self._resolve_path(raw_path)
        forbid = _is_forbidden_path(p)
        if forbid:
            return ToolExecResult(f"error: {forbid}", is_error=True)
        if not p.is_file():
            return ToolExecResult(f"error: file not found: {p}", is_error=True)

        orig = p.read_text(encoding="utf-8")
        edits = a.get("edits") or []
        if not isinstance(edits, list) or not edits:
            return ToolExecResult("error: edit_file requires a non-empty edits list", is_error=True)

        updated = orig
        for idx, ed in enumerate(edits, 1):
            if not isinstance(ed, dict):
                return ToolExecResult(f"error: edit {idx} must be an object", is_error=True)
            old_t = str(ed.get("old_text") if "old_text" in ed else ed.get("old", ""))
            new_t = str(ed.get("new_text") if "new_text" in ed else ed.get("new", ""))
            if not old_t:
                return ToolExecResult(f"error: edit {idx} has empty old_text", is_error=True)
            count = updated.count(old_t)
            if count != 1:
                return ToolExecResult(
                    f"error: edit {idx}: old_text matched {count} times; it must match exactly once",
                    is_error=True,
                )
            updated = updated.replace(old_t, new_t, 1)

        diff_lines = list(difflib.unified_diff(
            orig.splitlines(), updated.splitlines(),
            fromfile=f"a/{self._display_path(p)}", tofile=f"b/{self._display_path(p)}",
            lineterm="", n=2,
        ))
        diff_text = "\n".join(diff_lines[:200])
        if len(diff_lines) > 200:
            diff_text += f"\n[diff truncated at 200 lines]"

        ok, err = self._authorize(
            "edit_file", f"Edit {self._display_path(p)}",
            f"{len(edits)} change{'s' if len(edits) != 1 else ''}",
            diff_text, outside_workspace=not self._in_workspace(p), args=a,
        )
        if not ok:
            return ToolExecResult(err, is_error=True)

        p.write_text(updated, encoding="utf-8")
        return ToolExecResult(
            f"edited {self._display_path(p)} ({len(edits)} change{'s' if len(edits) != 1 else ''})\n{diff_text}",
            diff=diff_text,
            meta={"path": str(p), "modified": True},
        )

    def _write_file(self, a: dict[str, Any], **_kw) -> ToolExecResult:
        raw_path = str(a.get("path") or "").strip()
        if not raw_path:
            return ToolExecResult("error: write_file requires a path", is_error=True)
        p = self._resolve_path(raw_path)
        forbid = _is_forbidden_path(p)
        if forbid:
            return ToolExecResult(f"error: {forbid}", is_error=True)
        content = str(a.get("content", ""))
        verb = "Overwrite" if p.exists() else "Create"
        n_lines = len(content.splitlines())
        ok, err = self._authorize(
            "write_file", f"{verb} {self._display_path(p)}",
            f"{n_lines} lines · {len(content):,} chars",
            content[:4000], outside_workspace=not self._in_workspace(p), args=a,
        )
        if not ok:
            return ToolExecResult(err, is_error=True)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return ToolExecResult(
            f"wrote {self._display_path(p)} ({n_lines} lines, {len(content):,} chars)",
            meta={"path": str(p), "modified": True},
        )

    def _run_shell(self, a: dict[str, Any], *, call_id: str = "") -> ToolExecResult:
        cmd = str(a.get("command") or "").strip()
        if not cmd:
            return ToolExecResult("error: run_shell requires a command", is_error=True)
        forbid = _is_forbidden_shell(cmd)
        if forbid:
            return ToolExecResult(f"error: {forbid}", is_error=True)
        cwd = self.roots[0]
        ok, err = self._authorize(
            "run_shell", "Run shell command", f"in {cwd}", cmd, args=a,
        )
        if not ok:
            return ToolExecResult(err, is_error=True)
        timeout = max(1, min(int(a.get("timeout") or 30), 300))
        env = {k: v for k, v in os.environ.items() if k in _SAFE_ENV_KEYS}
        try:
            proc = subprocess.run(
                ["/bin/zsh", "-lc", cmd],
                cwd=cwd,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raw = f"[timed out after {timeout}s]\n{exc.stdout or ''}{exc.stderr or ''}"
            text, cut, art = truncate_tail(raw, artifacts_dir=self.artifacts_dir, call_id=call_id)
            return ToolExecResult(text, is_error=True, truncated=cut, artifact_path=art)
        raw = (proc.stdout or "") + (("\n[stderr]\n" + proc.stderr) if proc.stderr else "")
        full = f"[exit {proc.returncode}]\n{raw}".rstrip()
        text, cut, art = truncate_tail(full, artifacts_dir=self.artifacts_dir, call_id=call_id)
        return ToolExecResult(text, is_error=(proc.returncode != 0), truncated=cut, artifact_path=art)

    def _web_search(self, a: dict[str, Any], **_kw) -> ToolExecResult:
        query = str(a.get("query") or "").strip()
        ok, err = self._authorize("web_search", "Search the web", query, args=a)
        if not ok:
            return ToolExecResult(err, is_error=True)
        from .web_tools import run_web_search
        max_results = max(1, min(int(a.get("max_results") or 3), 8))
        res = run_web_search(query, max_results=max_results)
        if not res.get("ok"):
            msg = (res.get("error") or {}).get("message") or "web_search failed"
            return ToolExecResult(f"error: {msg}", is_error=True)
        rows = res.get("results") or []
        if not rows:
            return ToolExecResult(f"No search results found for {query!r}.")
        lines = []
        for idx, r in enumerate(rows, 1):
            lines.append(f"{idx}. {r['title']}\n   {r['url']}\n   {r['snippet']}")
        return ToolExecResult("\n".join(lines), meta={"results": rows, "provider": res.get("provider")})

    def _fetch_url(self, a: dict[str, Any], **_kw) -> ToolExecResult:
        url = str(a.get("url") or "").strip()
        ok, err = self._authorize("fetch_url", "Fetch web page", url, args=a)
        if not ok:
            return ToolExecResult(err, is_error=True)
        from .web_tools import run_fetch_url
        res = run_fetch_url(url)
        if not res.get("ok"):
            msg = (res.get("error") or {}).get("message") or "fetch_url failed"
            return ToolExecResult(f"error: {msg}", is_error=True)
        content = res.get("content") or ""
        return ToolExecResult(
            f"URL: {res.get('url', url)}\n\n{content}",
            truncated=bool(res.get("truncated")),
            meta={"url": res.get("url", url)},
        )

    def _run_python(self, a: dict[str, Any], **_kw) -> ToolExecResult:
        code = str(a.get("code") or "")
        if not code.strip():
            return ToolExecResult("error: run_python requires code", is_error=True)
        ok, err = self._authorize("run_python", "Run Python in sandbox", "Monty sandbox (no network)", code, args=a)
        if not ok:
            return ToolExecResult(err, is_error=True)
        try:
            from pydantic_monty import Monty, MountDir
        except ImportError:
            return ToolExecResult("error: pydantic_monty is not installed in this environment", is_error=True)
        writable = self.permissions.get("write_file") == "allow"
        mounts = [
            MountDir(host_path=str(r), virtual_path="/work" if i == 0 else f"/work{i + 1}", mode="read-write" if writable else "overlay")
            for i, r in enumerate(self.roots)
        ]
        out: list[str] = []
        limits = {"max_feed_duration_secs": min(float(a.get("timeout") or 30), 120.0), "max_memory": 512 << 20}
        try:
            with Monty() as m:
                with m.checkout(limits=limits) as sess:
                    val = sess.feed_run(
                        code, mount=mounts or None, cwd="/work" if mounts else None,
                        print_callback=lambda _s, text: out.append(text),
                    )
        except Exception as exc:
            body, cut = truncate_head("".join(out) + f"\n[{type(exc).__name__}] {exc}")
            return ToolExecResult(body, is_error=True, truncated=cut)
        rendered = "".join(out)
        if val is not None:
            rendered = (rendered + "\n" if rendered else "") + repr(val)
        body, cut = truncate_head(rendered or "(no output)")
        return ToolExecResult(body, truncated=cut)


def list_tools_catalog(permissions: dict[str, str] | None = None) -> list[dict[str, Any]]:
    """Host-safe inventory of built-in, MCP, and skill tools with their permission levels."""
    perms = default_permissions()
    if permissions:
        perms.update({k: v for k, v in permissions.items() if v in ("off", "ask", "allow")})
    out: list[dict[str, Any]] = []
    for spec in BUILTIN_SPECS:
        lv = perms.get(spec.name, spec.default_permission)
        out.append({
            "name": spec.name,
            "label": spec.name.replace("_", " "),
            "source": "builtin",
            "category": spec.category,
            "level": lv,
            "permission": lv,
            "default_permission": spec.default_permission,
            "enabled_by_default": spec.enabled_by_default,
            "description": spec.schema["function"]["description"],
            "summary": spec.summary,
        })
    # Include memory tools metadata if H3 memory module is present.
    try:
        from .memory import MEMORY_TOOL_SPECS
        for mspec in MEMORY_TOOL_SPECS:
            lv = perms.get(mspec.name, mspec.default_permission)
            out.append({
                "name": mspec.name,
                "label": mspec.name.replace("_", " "),
                "source": "memory",
                "category": mspec.category,
                "level": lv,
                "permission": lv,
                "default_permission": mspec.default_permission,
                "enabled_by_default": mspec.enabled_by_default,
                "description": mspec.schema["function"]["description"],
                "summary": mspec.summary,
            })
    except ImportError:
        pass
    # Sync enabled skills into extensions.REGISTRY and list active skills & MCP tools (host-safe).
    try:
        from .. import skills as _skills
        _skills.install_tools()
    except Exception:
        pass
    try:
        from ..extensions import REGISTRY
        seen = {item["name"] for item in out}
        for tool in REGISTRY.snapshot():
            fn = tool.schema.get("function") or {}
            name = fn.get("name") or ""
            if not name or name in seen:
                continue
            seen.add(name)
            default_perm = "ask" if (tool.source.startswith("mcp") or name == "skill_script") else "allow"
            lv = perms.get(name, default_perm)
            out.append({
                "name": name,
                "label": name.replace("_", " "),
                "source": tool.source,
                "category": "mcp" if tool.source.startswith("mcp") else "skill",
                "level": lv,
                "permission": lv,
                "default_permission": default_perm,
                "enabled_by_default": tool.source == "skills" and name != "skill_script",
                "description": fn.get("description") or "",
                "summary": (fn.get("description") or name).splitlines()[0],
            })
    except Exception:
        pass
    return out
