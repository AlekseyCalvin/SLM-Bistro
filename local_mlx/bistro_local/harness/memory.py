"""Phase 1 zero-model-swap memory system: layered MEMORY.md / AGENTS.md + SQLite FTS5 over notes and past sessions.

Never unloads or evicts the loaded chat model.

Layers:
1. Global memory: `<SETTINGS_DIR>/memory/MEMORY.md` + topic `.md` files (`<SETTINGS_DIR>/memory/*.md`).
2. Project memory: `<SETTINGS_DIR>/memory/projects/<slug>/MEMORY.md` + topic `.md` files.
3. Workspace notes: `<cwd>/AGENTS.md` (or `CLAUDE.md` / `.agents.md`) read from an attached folder.

Hard injection budget:
- `MEMORY.md` index: max 200 lines, max 4,000 chars for <=16K ctx or 8,000 chars for >=32K ctx.
- Project notes (`AGENTS.md` / `CLAUDE.md`): capped to the same context-scaled budget.
- Overflow lives in linked topic `.md` files fetched on demand via `memory_search`.

Ported patterns:
- Claude Code `MEMORY.md` 200-line index budget & `AGENTS.md` / `CLAUDE.md` layering
- Oh-My-Pi `memory-recall.ts` & `memory-retain.ts` (MIT): global writes require write-tier approval
- T3 Code `069_ThreadMessageSearch.ts` (MIT): SQLite FTS5 trigram search over sessions and notes

Host-safe: stdlib + `paths`/`store`/`sessions` only (no torch, mlx, transformers, or scipy).
"""
from __future__ import annotations

import contextlib
import hashlib
import os
import re
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .. import paths, store
from .sessions import SessionStore, default_session_store
from .tools_builtin import ToolExecResult, ToolSpec, _schema

MAX_INDEX_LINES = 200
SMALL_CTX_CHAR_BUDGET = 4000   # <= 16K context
LARGE_CTX_CHAR_BUDGET = 8000   # >= 32K context
PROJECT_NOTE_NAMES = ("AGENTS.md", "CLAUDE.md", ".agents.md")
_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")
_TOPIC_RE = re.compile(r"[^A-Za-z0-9_-]+")
_MEM_CACHE: dict[tuple[str, str, int], "MemoryStore"] = {}
_MEM_LOCK = threading.Lock()


MEMORY_TOOL_SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="memory_search",
        category="memory",
        default_permission="allow",
        enabled_by_default=True,
        summary="Search memory notes and past conversations",
        schema=_schema(
            "memory_search",
            "Search persistent memory notes and past conversations using full-text search.",
            {
                "query": {"type": "string", "description": "Search words or phrase."},
                "scope": {
                    "type": "string",
                    "description": "Where to search: all, project, global, sessions, or notes (default: all).",
                },
                "limit": {"type": "integer", "description": "Max hits to return (default: 5, max: 15)."},
            },
            required=("query",),
        ),
    ),
    ToolSpec(
        name="memory_write",
        category="memory",
        default_permission="allow",
        enabled_by_default=True,
        summary="Save a durable fact or preference to memory",
        schema=_schema(
            "memory_write",
            "Save a durable fact, decision, or preference to MEMORY.md or a topic note.",
            {
                "content": {"type": "string", "description": "Concise fact or preference to remember."},
                "scope": {"type": "string", "description": "project (default) or global (asks approval)."},
                "topic": {"type": "string", "description": "Optional topic filename slug (e.g. architecture)."},
            },
            required=("content",),
        ),
    ),
)


def project_slug(cwd: str = "", course: str = "") -> str:
    """Stable filesystem slug for project memory directory."""
    raw = (cwd or "").strip()
    if raw:
        p = Path(raw).expanduser().resolve()
        h = hashlib.sha256(str(p).encode("utf-8")).hexdigest()[:7]
        base = _SLUG_RE.sub("_", p.name).strip("._-")[:48] or "workspace"
        return f"{base}--{h}"
    c = (course or "").strip()
    if c and c not in ("_open", "_global"):
        base = _SLUG_RE.sub("_", c).strip("._-")[:64] or "course"
        return f"course--{base}"
    return "_open"


def _char_budget_for_ctx(context_window: int) -> int:
    cw = int(context_window or 32768)
    return SMALL_CTX_CHAR_BUDGET if cw <= 16384 else LARGE_CTX_CHAR_BUDGET


def _truncate_index(text: str, *, max_lines: int = MAX_INDEX_LINES, max_chars: int = SMALL_CTX_CHAR_BUDGET) -> tuple[str, bool]:
    lines = text.splitlines()
    cut = False
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        cut = True
    out = "\n".join(lines)
    if len(out) > max_chars:
        out = out[:max_chars].rstrip()
        cut = True
    return out.strip(), cut


class MemoryStore:
    """Zero-model-swap memory manager: Markdown index/topic files + SQLite FTS5 over notes and sessions."""

    def __init__(
        self,
        settings_dir: Path | str | None = None,
        db_path: Path | str | None = None,
        session_store: SessionStore | None = None,
    ):
        self.settings_dir = Path(settings_dir or paths.SETTINGS_DIR).expanduser().absolute()
        self.memory_dir = self.settings_dir / "memory"
        self.projects_dir = self.memory_dir / "projects"
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self.projects_dir.mkdir(parents=True, exist_ok=True)
        if db_path is not None:
            self.db_path = Path(db_path).expanduser().absolute()
        else:
            env_db = os.environ.get("BISTRO_STATE_DB")
            self.db_path = Path(env_db).expanduser().absolute() if env_db else (self.settings_dir / "state.sqlite3")
        self.sessions = session_store or SessionStore(settings_dir=self.settings_dir, db_path=self.db_path)
        self._lock = threading.RLock()
        self._init_db()

    def _connect(self) -> contextlib.closing[sqlite3.Connection]:
        db = sqlite3.connect(self.db_path, timeout=30.0)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=5000")
        return contextlib.closing(db)

    def _init_db(self) -> None:
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS harness_memory_files (
                    path TEXT PRIMARY KEY,
                    scope TEXT NOT NULL,
                    project_key TEXT NOT NULL DEFAULT '',
                    title TEXT NOT NULL DEFAULT '',
                    mtime_ns INTEGER NOT NULL DEFAULT 0,
                    size INTEGER NOT NULL DEFAULT 0
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS harness_memory_fts USING fts5(
                    path UNINDEXED,
                    scope UNINDEXED,
                    project_key UNINDEXED,
                    title,
                    body,
                    tokenize = 'trigram'
                );
                """
            )
            db.commit()

    def global_index_path(self) -> Path:
        return self.memory_dir / "MEMORY.md"

    def project_dir(self, cwd: str = "", course: str = "") -> Path:
        return self.projects_dir / project_slug(cwd=cwd, course=course)

    def project_index_path(self, cwd: str = "", course: str = "") -> Path:
        return self.project_dir(cwd=cwd, course=course) / "MEMORY.md"

    def workspace_notes_files(self, cwd: str = "") -> list[Path]:
        if not (cwd or "").strip():
            return []
        root = Path(cwd).expanduser().resolve()
        if not root.is_dir():
            return []
        found = []
        for name in PROJECT_NOTE_NAMES:
            p = root / name
            if p.is_file():
                found.append(p)
        return found

    def _collect_note_files(self, cwd: str = "", course: str = "") -> list[tuple[Path, str, str]]:
        """Return list of ``(path, scope, project_key)`` for all indexable Markdown memory files."""
        items: list[tuple[Path, str, str]] = []
        if self.memory_dir.is_dir():
            for p in sorted(self.memory_dir.glob("*.md")):
                if p.is_file() and not p.name.startswith("."):
                    items.append((p.resolve(), "global", ""))
        if self.projects_dir.is_dir():
            for pdir in sorted(self.projects_dir.iterdir()):
                if not pdir.is_dir() or pdir.name.startswith("."):
                    continue
                for p in sorted(pdir.glob("*.md")):
                    if p.is_file() and not p.name.startswith("."):
                        items.append((p.resolve(), "project", pdir.name))
        pkey = project_slug(cwd=cwd, course=course)
        for wp in self.workspace_notes_files(cwd):
            items.append((wp.resolve(), "project", pkey))
        return items

    def sync_notes(self, cwd: str = "", course: str = "") -> int:
        """Lazily synchronize changed `.md` memory & workspace note files into SQLite FTS5."""
        with self._lock:
            files = self._collect_note_files(cwd=cwd, course=course)
            seen_paths = {str(p) for p, _, _ in files}
            updated = 0
            with self._connect() as db:
                existing = {
                    r["path"]: (r["mtime_ns"], r["size"])
                    for r in db.execute("SELECT path, mtime_ns, size FROM harness_memory_files").fetchall()
                }
                for p, scope, pkey in files:
                    try:
                        st = p.stat()
                    except OSError:
                        continue
                    sp = str(p)
                    prev = existing.get(sp)
                    if prev is not None and prev[0] == st.st_mtime_ns and prev[1] == st.st_size:
                        continue
                    try:
                        body = p.read_text(encoding="utf-8", errors="replace")[:200_000]
                    except OSError:
                        continue
                    title = p.name
                    for line in body.splitlines():
                        s = line.strip()
                        if s.startswith("#"):
                            title = s.lstrip("#").strip()[:120] or p.name
                            break
                    db.execute(
                        "INSERT OR REPLACE INTO harness_memory_files(path, scope, project_key, title, mtime_ns, size) VALUES (?, ?, ?, ?, ?, ?)",
                        (sp, scope, pkey, title, st.st_mtime_ns, st.st_size),
                    )
                    db.execute("DELETE FROM harness_memory_fts WHERE path=?", (sp,))
                    db.execute(
                        "INSERT INTO harness_memory_fts(path, scope, project_key, title, body) VALUES (?, ?, ?, ?, ?)",
                        (sp, scope, pkey, title, body),
                    )
                    updated += 1

                # Remove deleted files from FTS (only inside memory_dir so workspace notes from other folders stay cached if valid).
                for old_path in list(existing.keys()):
                    if old_path not in seen_paths and not Path(old_path).is_file():
                        db.execute("DELETE FROM harness_memory_fts WHERE path=?", (old_path,))
                        db.execute("DELETE FROM harness_memory_files WHERE path=?", (old_path,))
                db.commit()
            return updated

    def write(
        self,
        content: str,
        *,
        scope: str = "project",
        topic: str = "",
        cwd: str = "",
        course: str = "",
    ) -> dict[str, Any]:
        """Append a durable bullet to `MEMORY.md` or a linked topic note (secrets redacted)."""
        clean_text = str(store.clean(content or "")).strip()
        if not clean_text:
            raise ValueError("memory_write requires non-empty content.")
        norm_scope = (scope or "project").strip().lower()
        if norm_scope not in ("project", "global"):
            raise ValueError(f"Invalid memory scope {scope!r}; use 'project' or 'global'.")

        base_dir = self.memory_dir if norm_scope == "global" else self.project_dir(cwd=cwd, course=course)
        base_dir.mkdir(parents=True, exist_ok=True)
        index_file = base_dir / "MEMORY.md"

        topic_slug = _TOPIC_RE.sub("-", (topic or "").strip().lower()).strip("-")[:48]
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        bullet = f"- [{stamp}] {clean_text}\n"

        with self._lock:
            if topic_slug and topic_slug != "memory":
                target = base_dir / f"{topic_slug}.md"
                if not target.exists():
                    target.write_text(f"# {topic_slug}\n\n{bullet}", encoding="utf-8")
                else:
                    with target.open("a", encoding="utf-8") as f:
                        f.write(bullet)
                # Ensure MEMORY.md links to the topic file.
                link_line = f"- [{topic_slug}.md]({topic_slug}.md) — {clean_text[:80]}\n"
                if not index_file.exists():
                    index_file.write_text(f"# Memory Index\n\n{link_line}", encoding="utf-8")
                else:
                    idx_text = index_file.read_text(encoding="utf-8", errors="replace")
                    if f"({topic_slug}.md)" not in idx_text:
                        with index_file.open("a", encoding="utf-8") as f:
                            if idx_text and not idx_text.endswith("\n"):
                                f.write("\n")
                            f.write(link_line)
            else:
                target = index_file
                if not target.exists():
                    target.write_text(f"# Memory Index\n\n{bullet}", encoding="utf-8")
                else:
                    existing = target.read_text(encoding="utf-8", errors="replace")
                    with target.open("a", encoding="utf-8") as f:
                        if existing and not existing.endswith("\n"):
                            f.write("\n")
                        f.write(bullet)

        self.sync_notes(cwd=cwd, course=course)
        return {
            "ok": True,
            "scope": norm_scope,
            "topic": topic_slug,
            "path": str(target),
            "written": bullet.strip(),
        }

    def search(
        self,
        query: str,
        *,
        scope: str = "all",
        cwd: str = "",
        course: str = "",
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        """Search memory notes and/or past conversations using SQLite FTS5 + short-query fallback."""
        q = (query or "").strip()
        if not q:
            return []
        norm_scope = (scope or "all").strip().lower()
        lim = max(1, min(int(limit or 8), 30))
        pkey = project_slug(cwd=cwd, course=course)

        hits: list[dict[str, Any]] = []

        if norm_scope in ("all", "notes", "project", "global"):
            self.sync_notes(cwd=cwd, course=course)
            tokens = [t for t in re.split(r"\s+", q) if t]
            seen_paths: set[str] = set()

            with self._connect() as db:
                scope_clause = ""
                scope_params: list[Any] = []
                if norm_scope == "global":
                    scope_clause = " AND scope = 'global'"
                elif norm_scope == "project":
                    scope_clause = " AND scope = 'project' AND project_key = ?"
                    scope_params.append(pkey)

                if any(len(t) >= 3 for t in tokens):
                    fts_expr = " ".join('"' + t.replace('"', '""') + '"' for t in tokens if len(t) >= 3)
                    sql = f"""
                        SELECT path, scope, title,
                               snippet(harness_memory_fts, 4, '', '', '…', 24) AS snip,
                               body
                        FROM harness_memory_fts
                        WHERE harness_memory_fts MATCH ? {scope_clause}
                        ORDER BY bm25(harness_memory_fts)
                        LIMIT ?
                    """
                    try:
                        for r in db.execute(sql, [fts_expr, *scope_params, lim]).fetchall():
                            seen_paths.add(r["path"])
                            hits.append({
                                "source": "note",
                                "scope": r["scope"],
                                "ref": r["path"],
                                "title": r["title"],
                                "snippet": r["snip"] or (r["body"] or "")[:240],
                            })
                    except sqlite3.OperationalError:
                        pass

                if len(hits) < lim:
                    like = f"%{q}%"
                    sql = f"""
                        SELECT path, scope, title, body
                        FROM harness_memory_fts
                        WHERE (body LIKE ? OR title LIKE ?) {scope_clause}
                        LIMIT ?
                    """
                    for r in db.execute(sql, [like, like, *scope_params, lim]).fetchall():
                        if r["path"] in seen_paths:
                            continue
                        seen_paths.add(r["path"])
                        body = r["body"] or ""
                        pos = body.lower().find(q.lower())
                        start = max(0, pos - 80) if pos >= 0 else 0
                        hits.append({
                            "source": "note",
                            "scope": r["scope"],
                            "ref": r["path"],
                            "title": r["title"],
                            "snippet": body[start : start + 240],
                        })
                        if len(hits) >= lim:
                            break

        if norm_scope in ("all", "sessions", "project"):
            sess_hits = self.sessions.search_messages(
                q,
                course=course if norm_scope == "project" else "",
                limit=lim,
            )
            for sh in sess_hits:
                hits.append({
                    "source": "session",
                    "scope": "sessions",
                    "ref": f"session:{sh['session_id']}#{sh['entry_id']}",
                    "session_id": sh["session_id"],
                    "entry_id": sh["entry_id"],
                    "title": sh["title"],
                    "role": sh["role"],
                    "snippet": sh["snippet"],
                    "updated": sh["updated"],
                })

        return hits[:lim]

    def build_prompt_block(
        self,
        *,
        cwd: str = "",
        course: str = "",
        context_window: int = 32768,
    ) -> str:
        """Assemble the hard-budgeted memory & project-notes header for the system prompt."""
        total_budget = _char_budget_for_ctx(context_window)
        remaining = total_budget
        sections: list[str] = []

        # 1. Workspace AGENTS.md / CLAUDE.md project instructions (first existing file).
        for wp in self.workspace_notes_files(cwd):
            if remaining <= 200:
                break
            try:
                raw = wp.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                continue
            if not raw:
                continue
            budget_here = min(remaining, total_budget // 2)
            text, cut = _truncate_index(raw, max_lines=MAX_INDEX_LINES, max_chars=budget_here)
            if text:
                suffix = "\n[truncated — use read_file or memory_search for more]" if cut else ""
                sections.append(f"Project notes ({wp.name}):\n{text}{suffix}")
                remaining -= len(text)
            break

        # 2. Project MEMORY.md index.
        proj_idx = self.project_index_path(cwd=cwd, course=course)
        if proj_idx.is_file() and remaining > 200:
            raw = proj_idx.read_text(encoding="utf-8", errors="replace").strip()
            if raw:
                text, cut = _truncate_index(raw, max_lines=MAX_INDEX_LINES, max_chars=remaining)
                if text:
                    suffix = "\n[index capped at 200 lines — use memory_search for topic notes]" if cut else ""
                    sections.append(f"Project memory (MEMORY.md):\n{text}{suffix}")
                    remaining -= len(text)

        # 3. Global MEMORY.md index.
        glob_idx = self.global_index_path()
        if glob_idx.is_file() and remaining > 200:
            raw = glob_idx.read_text(encoding="utf-8", errors="replace").strip()
            if raw:
                text, cut = _truncate_index(raw, max_lines=MAX_INDEX_LINES, max_chars=remaining)
                if text:
                    suffix = "\n[index capped at 200 lines — use memory_search for topic notes]" if cut else ""
                    sections.append(f"Global memory (MEMORY.md):\n{text}{suffix}")
                    remaining -= len(text)

        return "\n\n".join(sections)

    def overview(self, *, cwd: str = "", course: str = "", context_window: int = 32768) -> dict[str, Any]:
        """Inspect active memory layers and injection budget usage (for CONTEXT panel)."""
        budget = _char_budget_for_ctx(context_window)
        prompt_block = self.build_prompt_block(cwd=cwd, course=course, context_window=context_window)
        files = []
        for p, scope, _pkey in self._collect_note_files(cwd=cwd, course=course):
            try:
                st = p.stat()
                files.append({"path": str(p), "name": p.name, "scope": scope, "bytes": st.st_size})
            except OSError:
                continue
        return {
            "budget_chars": budget,
            "injected_chars": len(prompt_block),
            "max_index_lines": MAX_INDEX_LINES,
            "files": files,
            "preview": prompt_block[:2000],
        }


def default_memory_store() -> MemoryStore:
    settings_dir = Path(os.environ.get("BISTRO_SETTINGS_DIR", paths.SETTINGS_DIR)).expanduser().absolute()
    env_db = os.environ.get("BISTRO_STATE_DB")
    db_path = Path(env_db).expanduser().absolute() if env_db else (settings_dir / "state.sqlite3")
    key = (str(settings_dir), str(db_path), os.getpid())
    with _MEM_LOCK:
        inst = _MEM_CACHE.get(key)
        if inst is None or not db_path.exists():
            inst = MemoryStore(
                settings_dir=settings_dir,
                db_path=db_path,
                session_store=default_session_store(),
            )
            _MEM_CACHE[key] = inst
        return inst


def build_memory_prompt_block(cwd: str = "", course: str = "", context_window: int = 32768) -> str:
    return default_memory_store().build_prompt_block(cwd=cwd, course=course, context_window=context_window)


def build_memory_tools(
    *,
    cwd: str = "",
    course: str = "",
    session_store: SessionStore | None = None,
    ask_fn: Callable[[dict[str, Any]], tuple[bool, bool]] | None = None,
) -> dict[str, tuple[dict[str, Any], Callable[[dict[str, Any]], ToolExecResult], str]]:
    """Build executable `memory_search` and `memory_write` entries for `ToolRuntime.extra_tools`."""
    ms = MemoryStore(
        settings_dir=session_store.settings_dir if session_store else None,
        db_path=session_store.db_path if session_store else None,
        session_store=session_store,
    ) if session_store is not None else default_memory_store()

    def _run_search(a: dict[str, Any]) -> ToolExecResult:
        q = str(a.get("query") or "").strip()
        if not q:
            return ToolExecResult("error: memory_search requires a query", is_error=True)
        scope = str(a.get("scope") or "all")
        limit = max(1, min(int(a.get("limit") or 5), 15))
        hits = ms.search(q, scope=scope, cwd=cwd, course=course, limit=limit)
        if not hits:
            return ToolExecResult(f"No memory or past conversation matches for {q!r}.")
        lines = []
        for idx, h in enumerate(hits, 1):
            lines.append(f"{idx}. [{h['source']}:{h['scope']}] {h['title']} ({h['ref']})\n   {h['snippet']}")
        return ToolExecResult("\n".join(lines), meta={"hits": hits})

    def _run_write(a: dict[str, Any]) -> ToolExecResult:
        content = str(a.get("content") or "").strip()
        if not content:
            return ToolExecResult("error: memory_write requires content", is_error=True)
        scope = str(a.get("scope") or "project").strip().lower()
        topic = str(a.get("topic") or "").strip()
        # Global memory reaches every project's recall, so it always requires write-tier approval (Oh-My-Pi rule).
        if scope == "global":
            if ask_fn is None:
                return ToolExecResult("error: writing to global memory requires user approval", is_error=True)
            allow, _always = ask_fn({
                "tool": "memory_write",
                "title": "Save to global memory",
                "summary": f"MEMORY.md{f' ({topic})' if topic else ''} — applies to all projects",
                "detail": content,
                "args": a,
            })
            if not allow:
                return ToolExecResult("error: user declined writing to global memory", is_error=True)
        res = ms.write(content, scope=scope, topic=topic, cwd=cwd, course=course)
        return ToolExecResult(f"Saved to {res['scope']} memory ({Path(res['path']).name}): {res['written']}", meta=res)

    return {
        "memory_search": (MEMORY_TOOL_SPECS[0].schema, _run_search, "allow"),
        "memory_write": (MEMORY_TOOL_SPECS[1].schema, _run_write, "allow"),
    }
