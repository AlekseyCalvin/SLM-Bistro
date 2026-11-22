"""Host-side RPC handlers for TALK sessions (and light harness metadata).

Registered via ``bistro_local.rpc.HOST_MODULES``.
MUST NOT import torch, mlx, transformers, or scipy.
"""
from __future__ import annotations

from typing import Any

from ..rpc import RpcError, rpc
from .export import export_session
from .sessions import default_session_store


def _wrap(fn):
    try:
        return fn()
    except FileNotFoundError as exc:
        raise RpcError(str(exc), "Refresh the TALK list and pick an existing conversation.") from exc
    except ValueError as exc:
        raise RpcError(str(exc), "Check the selected entry or format and retry.") from exc


@rpc("harness.sessions.list", where="host")
def sessions_list(
    module: str = "bistro",
    query: str = "",
    course: str = "",
    include_deleted: bool = False,
    limit: int = 200,
) -> list[dict[str, Any]]:
    """List saved conversations (pinned first, newest first), with optional full-text search."""
    return default_session_store().list(
        module=module, query=query, course=course, include_deleted=include_deleted, limit=limit,
    )


@rpc("harness.sessions.read", where="host")
def sessions_read(id: str, leaf_id: str | None = None) -> dict[str, Any]:
    """Read a conversation's active branch, title, latest settings and model_load_spec."""
    return _wrap(lambda: default_session_store().read(id, leaf_id=leaf_id))


@rpc("harness.sessions.create", where="host")
def sessions_create(
    module: str = "bistro",
    course: str = "",
    cwd: str = "",
    title: str = "",
    model_spec: dict[str, Any] | None = None,
    settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a new conversation session."""
    return default_session_store().create(
        module=module, course=course, cwd=cwd, title=title,
        model_spec=model_spec, settings=settings,
    )


@rpc("harness.sessions.rename", where="host")
def sessions_rename(id: str, title: str) -> dict[str, Any]:
    """Rename a conversation in place (256-byte line-1 title slot)."""
    return _wrap(lambda: default_session_store().rename(id, title, source="user"))


@rpc("harness.sessions.pin", where="host")
def sessions_pin(id: str, on: bool = True) -> dict[str, Any]:
    """Pin or unpin a conversation."""
    return _wrap(lambda: default_session_store().pin(id, on=bool(on)))


@rpc("harness.sessions.delete", where="host")
def sessions_delete(id: str, permanent: bool = False) -> dict[str, Any]:
    """Move a conversation to trash (or permanently delete it)."""
    return _wrap(lambda: default_session_store().delete(id, permanent=bool(permanent)))


@rpc("harness.sessions.restore", where="host")
def sessions_restore(id: str) -> dict[str, Any]:
    """Restore a trashed conversation."""
    return _wrap(lambda: default_session_store().restore(id))


@rpc("harness.sessions.fork", where="host")
def sessions_fork(id: str, entry_id: str | None = None, title: str | None = None) -> dict[str, Any]:
    """Fork a conversation from any entry into a new independent session."""
    return _wrap(lambda: default_session_store().fork(id, entry_id=entry_id, title=title))


@rpc("harness.sessions.move_course", where="host")
def sessions_move_course(id: str, course: str = "") -> dict[str, Any]:
    """Move a conversation into a Course project (or '' for Open table)."""
    return _wrap(lambda: default_session_store().move_course(id, course=course))


@rpc("harness.sessions.label", where="host")
def sessions_label(id: str, target_id: str, label: str | None = None) -> dict[str, Any]:
    """Attach or clear a bookmark label on a specific entry."""
    return _wrap(lambda: default_session_store().label(id, target_id, label))


@rpc("harness.sessions.export", where="host")
def sessions_export(
    id: str,
    fmt: str = "md",
    include_reasoning: bool = True,
    include_tools: bool = True,
    destination: str | None = None,
) -> dict[str, Any]:
    """Export a conversation to md, jsonl, jsonl-sft, or html in one call."""
    return _wrap(lambda: export_session(
        id, fmt=fmt, include_reasoning=include_reasoning,
        include_tools=include_tools, destination=destination,
    ))


@rpc("harness.tools.list", where="host")
def tools_list(permissions: dict[str, str] | None = None) -> list[dict[str, Any]]:
    """List built-in, memory, MCP, and skill tools with their permission levels."""
    from .tools_builtin import list_tools_catalog
    return list_tools_catalog(permissions=permissions)


@rpc("harness.memory.search", where="host")
def memory_search(
    query: str,
    scope: str = "all",
    cwd: str = "",
    course: str = "",
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Search MEMORY.md notes, AGENTS.md project notes, and past TALK sessions via SQLite FTS5."""
    from .memory import default_memory_store
    return default_memory_store().search(query, scope=scope, cwd=cwd, course=course, limit=limit)


@rpc("harness.memory.write", where="host")
def memory_write(
    content: str,
    scope: str = "project",
    topic: str = "",
    cwd: str = "",
    course: str = "",
) -> dict[str, Any]:
    """Append a durable note to project or global MEMORY.md (or a linked topic note)."""
    from .memory import default_memory_store
    return _wrap(lambda: default_memory_store().write(
        content, scope=scope, topic=topic, cwd=cwd, course=course,
    ))


@rpc("harness.memory.overview", where="host")
def memory_overview(cwd: str = "", course: str = "", context_window: int = 32768) -> dict[str, Any]:
    """Inspect active memory layers and injection budget usage."""
    from .memory import default_memory_store
    return default_memory_store().overview(cwd=cwd, course=course, context_window=context_window)


@rpc("harness.courses.list", where="host")
def courses_list(module: str = "bistro") -> dict[str, Any]:
    """List saved Courses from projects.py along with active Course id and talk counts."""
    from .. import projects
    counts = default_session_store().course_counts(module=module)
    raw = projects.entries()
    items = []
    for entry in raw:
        cid = str(entry.get("id") or "")
        if not cid:
            continue
        items.append({
            "id": cid,
            "title": str(entry.get("title") or "Untitled course"),
            "folder": str(entry.get("folder") or ""),
            "updated": float(entry.get("updated") or 0),
            "count": int(counts.get(cid, 0)),
        })
    items.sort(key=lambda x: x["updated"], reverse=True)
    return {
        "active": str(projects.current_id() or ""),
        "open_count": int(counts.get("", 0)),
        "total_count": int(sum(counts.values())),
        "courses": items,
    }


@rpc("harness.courses.select", where="host")
def courses_select(id: str = "") -> dict[str, Any]:
    """Select an active Course (or '' for Open table / no Course)."""
    from .. import projects
    cid = str(id or "").strip()
    if not cid or cid == "_open":
        projects.open_course("")
        return {"active": "", "course": None}
    c = _wrap(lambda: projects.open_course(cid))
    return {
        "active": str(c.get("id") or ""),
        "course": {
            "id": str(c.get("id") or ""),
            "title": str(c.get("title") or ""),
            "folder": str(c.get("folder") or ""),
            "updated": float(c.get("updated") or 0),
        } if c else None,
    }


@rpc("harness.courses.create", where="host")
def courses_create(title: str, folder: str = "") -> dict[str, Any]:
    """Create a new Course project and return its summary."""
    from .. import projects
    c = _wrap(lambda: projects.create(title, folder=folder))
    return {
        "id": str(c.get("id") or ""),
        "title": str(c.get("title") or ""),
        "folder": str(c.get("folder") or ""),
        "updated": float(c.get("updated") or 0),
        "count": 0,
    }


_PEEK_SKIP_NAMES = frozenset({
    "hf2.txt", ".env", ".env.local", "secrets.json", "settings.json",
    "node_modules", "__pycache__", ".venv", "venv", ".git", ".DS_Store",
})


@rpc("harness.workspace.peek", where="host")
def workspace_peek(folder: str = "", course: str = "") -> dict[str, Any]:
    """Lightweight top-level folder peek (no model load) for Course-aware empty-view starters."""
    from pathlib import Path
    from .. import projects
    target = str(folder or "").strip()
    course_title = ""
    if not target and course and course != "_open":
        c = projects.get(course)
        if c:
            target = str(c.get("folder") or "")
            course_title = str(c.get("title") or "")
    if not target:
        return {"folder": "", "name": "", "course_title": course_title, "entries": [], "hints": {}}
    p = Path(target).expanduser()
    if not p.is_dir():
        return {"folder": str(p), "name": p.name, "course_title": course_title, "entries": [], "hints": {}}
    entries: list[dict[str, str]] = []
    exts: set[str] = set()
    names_lower: set[str] = set()
    try:
        for child in sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
            nm = child.name
            if nm.startswith(".") or nm in _PEEK_SKIP_NAMES or nm.endswith((".key", ".pem")):
                continue
            kind = "dir" if child.is_dir() else "file"
            entries.append({"name": nm, "kind": kind})
            names_lower.add(nm.lower())
            if kind == "file":
                exts.add(child.suffix.lower())
            if len(entries) >= 20:
                break
    except OSError:
        pass
    hints = {
        "has_python": bool(exts & {".py"} or names_lower & {"pyproject.toml", "setup.py", "requirements.txt"}),
        "has_js": bool(exts & {".js", ".ts", ".tsx", ".jsx", ".mjs"} or "package.json" in names_lower),
        "has_rust": bool(exts & {".rs"} or "cargo.toml" in names_lower),
        "has_web": bool(exts & {".html", ".css", ".svg"}),
        "has_readme": any(n.startswith("readme") for n in names_lower),
        "has_tests": any("test" in n for n in names_lower),
        "has_data": bool(exts & {".csv", ".jsonl", ".parquet", ".json"}),
    }
    return {
        "folder": str(p),
        "name": p.name,
        "course_title": course_title,
        "entries": entries,
        "hints": hints,
    }
