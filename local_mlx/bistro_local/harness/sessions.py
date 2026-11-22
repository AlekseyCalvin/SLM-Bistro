"""Append-only tree-structured conversation sessions with SQLite WAL + FTS5 index.

Canonical storage lives in human-readable, crash-safe JSONL files:
    <SETTINGS_DIR>/sessions/<course or _open>/<ulid>.jsonl

Line 0 is an immutable ``session`` header; line 1 is a fixed-width 256-byte
UTF-8 ``title`` slot rewritten in place for O(1) rename; lines 2+ are
tree-linked records (``id``, ``parent_id``, ``ts``, ``type``, ...).

A SQLite WAL projection and FTS5 trigram index inside the app's state database
powers instant TALK listing, pinning, course filtering and full-text search,
rebuilding lazily from the JSONL files whenever files change or the index is
cold. Host-safe: stdlib + bistro_local.paths/store only (no torch/mlx/scipy).

Ported patterns:
- Pi ``session-manager.ts`` (MIT): tree JSONL (id/parent_id/leaf_id), compaction, label
- Oh-My-Pi ``session-title-slot.ts`` & ``session-pins.ts`` (MIT): 256B line-1 title slot, pins mirror
- T3 Code ``069_ThreadMessageSearch.ts`` (MIT): SQLite WAL + FTS5 trigram message search
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import secrets
import shutil
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .. import paths, store

TITLE_SLOT_BYTES = 256
OPEN_COURSE = "_open"
TRASH_DIRNAME = ".trash"
PINS_FILENAME = "session-pins.json"

RECORD_TYPES = frozenset({
    "session",
    "title",
    "model_load_spec",
    "settings_snapshot",
    "user",
    "assistant",
    "reasoning",
    "tool_call",
    "tool_result",
    "attachments",
    "compaction",
    "branch_summary",
    "label",
    "reset_boundary",
})

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.S)
_NON_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")
_STORE_CACHE: dict[tuple[str, str, int], "SessionStore"] = {}
_STORE_LOCK = threading.Lock()


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def new_entry_id() -> str:
    return secrets.token_hex(4)


def course_slug(course: str | None) -> str:
    raw = (course or "").strip()
    if not raw or raw in (OPEN_COURSE, "_global"):
        return OPEN_COURSE
    cleaned = _NON_SLUG_RE.sub("_", raw).strip("._-")
    return cleaned[:80] or OPEN_COURSE


def _title_slot_line(title: str, source: str, updated_at: str, pad: str) -> bytes:
    obj = {
        "type": "title",
        "v": 1,
        "title": title,
        "source": source if source in ("auto", "user") else "auto",
        "updated_at": updated_at,
        "pad": pad,
    }
    return (json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def serialize_title_slot(title: str, source: str = "auto", updated_at: str | None = None) -> bytes:
    """Serialize a fixed-width 256-byte UTF-8 title slot line (including trailing ``\\n``)."""
    updated_at = updated_at or utc_now()
    clean_title = re.sub(r"[\r\n\t]+", " ", (title or "")).strip()
    source = source if source in ("auto", "user") else "auto"

    # Binary-search codepoint prefix that fits within TITLE_SLOT_BYTES (oh-my-pi session-title-slot.ts).
    lo, hi, best = 0, len(clean_title), ""
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = clean_title[:mid]
        if len(_title_slot_line(cand, source, updated_at, "")) <= TITLE_SLOT_BYTES:
            best = cand
            lo = mid + 1
        else:
            hi = mid - 1

    unpadded = _title_slot_line(best, source, updated_at, "")
    pad_len = TITLE_SLOT_BYTES - len(unpadded)
    if pad_len < 0:
        raise ValueError("Title slot metadata exceeds 256 bytes")
    line = _title_slot_line(best, source, updated_at, " " * pad_len)
    if len(line) != TITLE_SLOT_BYTES:
        raise ValueError(f"Expected {TITLE_SLOT_BYTES}-byte title slot, got {len(line)}")
    return line


def _parse_title_slot(raw_line: bytes) -> dict[str, Any] | None:
    if len(raw_line) != TITLE_SLOT_BYTES:
        return None
    try:
        obj = json.loads(raw_line.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    if not isinstance(obj, dict) or obj.get("type") != "title" or obj.get("v") != 1:
        return None
    if not isinstance(obj.get("title"), str) or not isinstance(obj.get("pad"), str):
        return None
    return obj


def _auto_title_from_text(text: str) -> str:
    flat = re.sub(r"\s+", " ", (text or "")).strip()
    if not flat:
        return "Untitled talk"
    if len(flat) <= 60:
        return flat
    cut = flat[:60].rsplit(" ", 1)[0]
    return (cut if len(cut) >= 24 else flat[:60]).rstrip(" ,.;:-") + "…"


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.write(fd, data)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _model_short_name(model_spec: dict[str, Any] | None) -> str:
    if not isinstance(model_spec, dict):
        return ""
    for key in ("short_name", "name", "repo_id", "repo"):
        v = model_spec.get(key)
        if isinstance(v, str) and v.strip():
            s = v.strip()
            if "/" in s and not s.startswith("/"):
                s = s.split("/")[-1]
            elif s.startswith("/"):
                s = Path(s).name
            return s
    return ""


def _format_settings_summary(settings: dict[str, Any] | None) -> str:
    """Build a concise, human-readable summary of a talk's generation & tool settings for hover notes."""
    if not isinstance(settings, dict) or not settings:
        return ""
    gen = settings.get("gen") if isinstance(settings.get("gen"), dict) else settings
    parts: list[str] = []
    temp = gen.get("temperature")
    if isinstance(temp, (int, float)):
        parts.append(f"temp {temp:g}")
    top_p = gen.get("top_p")
    if isinstance(top_p, (int, float)) and top_p < 1.0:
        parts.append(f"top-p {top_p:g}")
    min_p = gen.get("min_p")
    if isinstance(min_p, (int, float)) and min_p > 0:
        parts.append(f"min-p {min_p:g}")
    top_k = gen.get("top_k")
    if isinstance(top_k, int) and top_k > 0:
        parts.append(f"top-k {top_k}")
    max_tok = gen.get("max_new_tokens")
    if isinstance(max_tok, int) and max_tok > 0:
        parts.append(f"max {max_tok:,}")
    reasoning = settings.get("reasoning", gen.get("reasoning"))
    if isinstance(reasoning, str) and reasoning in ("on", "off"):
        parts.append(f"think {reasoning}")
    if settings.get("tools_enabled") is False:
        parts.append("tools off")
    elif isinstance(settings.get("tools"), dict):
        active_tools = sum(1 for v in settings["tools"].values() if v and v != "off")
        if active_tools:
            parts.append(f"{active_tools} tools")
    agent = settings.get("agent")
    if isinstance(agent, str) and agent.strip():
        parts.append(f"agent {agent.strip()}")
    return " · ".join(parts[:6])


def _derive_session_status(records: list[dict[str, Any]]) -> str:
    """Derive a talk's lifecycle state from its last saved message: done | interrupted | error | pending | ''."""
    for rec in reversed(records or []):
        rtype = rec.get("type")
        if rtype == "assistant":
            fin = str(rec.get("finish_reason") or "stop").lower()
            if fin in ("error", "failed"):
                return "error"
            if fin in ("cancelled", "canceled", "interrupted", "loop_guard", "length"):
                return "interrupted"
            if fin == "tool_calls":
                return "pending"
            return "done"
        if rtype == "tool_result":
            return "error" if rec.get("is_error") else "pending"
        if rtype in ("user", "tool_call", "reasoning"):
            return "pending"
    return ""


def _parse_jsonl_file(path: Path) -> tuple[dict[str, Any], dict[str, Any] | None, list[dict[str, Any]], int]:
    """Read a session JSONL file, gracefully tolerating a crash-truncated trailing line.

    Returns ``(header, title_slot, entries, dropped_trailing_bytes)``.
    """
    raw = path.read_bytes()
    if not raw:
        return {}, None, [], 0

    lines = raw.splitlines(keepends=True)
    header: dict[str, Any] = {}
    title_slot: dict[str, Any] | None = None
    entries: list[dict[str, Any]] = []
    dropped_bytes = 0

    for idx, line in enumerate(lines):
        if not line.strip():
            continue
        is_last = idx == len(lines) - 1
        try:
            obj = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            if is_last:
                dropped_bytes = len(line)
                break
            # Mid-file corruption: skip the bad line rather than losing the whole session.
            continue
        if not isinstance(obj, dict):
            continue
        rtype = obj.get("type")
        if idx == 0 and rtype == "session":
            header = obj
            continue
        if idx == 1 and rtype == "title" and obj.get("v") == 1:
            title_slot = obj
            continue
        if rtype == "title" and "id" not in obj:
            title_slot = obj
            continue
        entries.append(obj)

    return header, title_slot, entries, dropped_bytes


def _active_branch(entries: list[dict[str, Any]], leaf_id: str | None = None) -> tuple[list[dict[str, Any]], str]:
    """Walk the root→leaf path in a tree of session entries."""
    by_id: dict[str, dict[str, Any]] = {}
    ordered_ids: list[str] = []
    for rec in entries:
        rid = rec.get("id")
        if isinstance(rid, str) and rid:
            by_id[rid] = rec
            ordered_ids.append(rid)

    if not ordered_ids:
        return [], ""

    target = leaf_id if (leaf_id and leaf_id in by_id) else ordered_ids[-1]
    chain: list[dict[str, Any]] = []
    seen: set[str] = set()
    cur: str | None = target
    while cur and cur in by_id and cur not in seen:
        seen.add(cur)
        rec = by_id[cur]
        chain.append(rec)
        cur = rec.get("parent_id")
    chain.reverse()
    return chain, target


def _extract_state(records: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any], dict[str, str]]:
    """Extract latest settings_snapshot, model_load_spec, and target labels from records."""
    settings: dict[str, Any] = {}
    model_spec: dict[str, Any] = {}
    labels: dict[str, str] = {}
    for rec in records:
        rtype = rec.get("type")
        if rtype == "settings_snapshot":
            snap = rec.get("settings") if isinstance(rec.get("settings"), dict) else {
                k: v for k, v in rec.items() if k not in ("type", "id", "parent_id", "ts")
            }
            settings = dict(snap)
        elif rtype == "model_load_spec":
            spec = rec.get("spec") if isinstance(rec.get("spec"), dict) else {
                k: v for k, v in rec.items() if k not in ("type", "id", "parent_id", "ts")
            }
            model_spec = dict(spec)
        elif rtype == "label":
            tid = rec.get("target_id")
            if isinstance(tid, str) and tid:
                lbl = rec.get("label")
                if lbl is None or lbl == "":
                    labels.pop(tid, None)
                else:
                    labels[tid] = str(lbl)
    return settings, model_spec, labels


def _fts_text_for_record(rec: dict[str, Any]) -> str | None:
    rtype = rec.get("type")
    if rtype in ("user", "assistant", "reasoning"):
        content = rec.get("content")
        return content if isinstance(content, str) and content.strip() else None
    if rtype == "tool_result":
        content = rec.get("content")
        if isinstance(content, str) and content.strip():
            # Index bounded prefix so giant logs don't bloat FTS.
            return content[:4000]
    if rtype == "compaction":
        summary = rec.get("summary")
        return summary if isinstance(summary, str) and summary.strip() else None
    return None


class SessionStore:
    """Dual-layer session store: canonical tree JSONL files + SQLite WAL/FTS5 projection."""

    def __init__(self, settings_dir: Path | str | None = None, db_path: Path | str | None = None):
        self.settings_dir = Path(settings_dir or paths.SETTINGS_DIR).expanduser().absolute()
        self.sessions_dir = self.settings_dir / "sessions"
        self.trash_dir = self.sessions_dir / TRASH_DIRNAME
        self.pins_file = self.settings_dir / PINS_FILENAME
        if db_path is not None:
            self.db_path = Path(db_path).expanduser().absolute()
        else:
            env_db = os.environ.get("BISTRO_STATE_DB")
            self.db_path = Path(env_db).expanduser().absolute() if env_db else (self.settings_dir / "state.sqlite3")
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_db()

    def _connect(self) -> contextlib.closing[sqlite3.Connection]:
        db = sqlite3.connect(self.db_path, timeout=30.0)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=5000")
        db.execute("PRAGMA foreign_keys=ON")
        return contextlib.closing(db)

    def _init_db(self) -> None:
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS harness_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS harness_sessions (
                    id TEXT PRIMARY KEY,
                    module TEXT NOT NULL DEFAULT 'bistro',
                    course TEXT NOT NULL DEFAULT '',
                    cwd TEXT NOT NULL DEFAULT '',
                    title TEXT NOT NULL DEFAULT '',
                    title_source TEXT NOT NULL DEFAULT 'auto',
                    model TEXT NOT NULL DEFAULT '',
                    turns INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    pinned_at REAL,
                    deleted_at REAL,
                    leaf_id TEXT NOT NULL DEFAULT '',
                    parent_session TEXT NOT NULL DEFAULT '',
                    forked_from_entry_id TEXT NOT NULL DEFAULT '',
                    settings_summary TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT '',
                    file_path TEXT NOT NULL,
                    file_mtime_ns INTEGER NOT NULL DEFAULT 0,
                    file_size INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS idx_harness_sessions_list
                    ON harness_sessions(module, deleted_at, pinned_at, updated_at);
                CREATE INDEX IF NOT EXISTS idx_harness_sessions_course
                    ON harness_sessions(course, deleted_at, updated_at);
                CREATE VIRTUAL TABLE IF NOT EXISTS harness_messages_fts USING fts5(
                    session_id UNINDEXED,
                    entry_id UNINDEXED,
                    role UNINDEXED,
                    title,
                    body,
                    tokenize = 'trigram'
                );
                """
            )
            cols = {r["name"] for r in db.execute("PRAGMA table_info(harness_sessions)").fetchall()}
            if "settings_summary" not in cols:
                db.execute("ALTER TABLE harness_sessions ADD COLUMN settings_summary TEXT NOT NULL DEFAULT ''")
            if "status" not in cols:
                db.execute("ALTER TABLE harness_sessions ADD COLUMN status TEXT NOT NULL DEFAULT ''")
            db.commit()

    def _session_path(self, session_id: str, course: str = "", *, trashed: bool = False) -> Path:
        base = self.trash_dir if trashed else self.sessions_dir
        return base / course_slug(course) / f"{session_id}.jsonl"

    def artifacts_dir(self, session_id: str) -> Path:
        """Directory alongside the session JSONL for spilled tool outputs and artifacts."""
        path = self._locate_file(session_id)
        if path is None:
            raise FileNotFoundError(f"Session not found: {session_id}")
        art = path.parent / f"{session_id}.artifacts"
        art.mkdir(parents=True, exist_ok=True)
        return art

    def _locate_file(self, session_id: str, *, include_trash: bool = False) -> Path | None:
        if not session_id or "/" in session_id or "\\" in session_id or ".." in session_id:
            return None
        with self._connect() as db:
            row = db.execute(
                "SELECT file_path, deleted_at FROM harness_sessions WHERE id=?",
                (session_id,),
            ).fetchone()
        if row:
            p = Path(row["file_path"])
            if p.is_file() and (include_trash or row["deleted_at"] is None):
                return p
        # Fallback scan on disk in case DB was cold or rebuilt.
        for sub in sorted(self.sessions_dir.iterdir()):
            if not sub.is_dir():
                continue
            if sub.name == TRASH_DIRNAME:
                if not include_trash:
                    continue
                for tsub in sorted(sub.iterdir()):
                    cand = tsub / f"{session_id}.jsonl"
                    if cand.is_file():
                        return cand
                continue
            cand = sub / f"{session_id}.jsonl"
            if cand.is_file():
                return cand
        return None

    def _load_pins_file(self) -> set[str]:
        try:
            data = json.loads(self.pins_file.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return {str(x) for x in data if isinstance(x, str)}
        except (OSError, ValueError):
            pass
        return set()

    def _save_pins_file(self, pinned_ids: set[str]) -> None:
        payload = json.dumps(sorted(pinned_ids), indent=2).encode("utf-8") + b"\n"
        _atomic_write_bytes(self.pins_file, payload)

    def create(
        self,
        *,
        module: str = "bistro",
        course: str = "",
        cwd: str = "",
        title: str = "",
        title_source: str = "auto",
        model_spec: dict[str, Any] | None = None,
        settings: dict[str, Any] | None = None,
        parent_session: str = "",
        forked_from_entry_id: str = "",
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Create a new session JSONL file with line-0 header and 256-byte line-1 title slot."""
        with self._lock:
            sid = session_id or store.new_id()
            now_iso = utc_now()
            now_ts = time.time()
            header = {
                "type": "session",
                "version": 1,
                "id": sid,
                "module": module or "bistro",
                "course": course or "",
                "cwd": str(cwd or ""),
                "parent_session": parent_session or None,
                "forked_from_entry_id": forked_from_entry_id or None,
                "ts": now_iso,
            }
            header_line = (json.dumps(header, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
            slot_line = serialize_title_slot(title or "", source=title_source, updated_at=now_iso)
            path = self._session_path(sid, course)
            _atomic_write_bytes(path, header_line + slot_line)

            leaf_id = ""
            if model_spec:
                rec = self._append_locked(path, sid, "model_load_spec", {"spec": model_spec}, parent_id=None)
                leaf_id = rec["id"]
            if settings:
                rec = self._append_locked(path, sid, "settings_snapshot", {"settings": settings}, parent_id=leaf_id or None)
                leaf_id = rec["id"]

            st = path.stat()
            model_name = _model_short_name(model_spec)
            settings_sum = _format_settings_summary(settings)
            with self._connect() as db:
                db.execute(
                    """
                    INSERT OR REPLACE INTO harness_sessions (
                        id, module, course, cwd, title, title_source, model, turns,
                        created_at, updated_at, pinned_at, deleted_at, leaf_id,
                        parent_session, forked_from_entry_id, settings_summary,
                        file_path, file_mtime_ns, file_size
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        sid, header["module"], header["course"], header["cwd"],
                        title or "", title_source, model_name, 0,
                        now_ts, now_ts, None, None, leaf_id,
                        parent_session or "", forked_from_entry_id or "", settings_sum,
                        str(path), st.st_mtime_ns, st.st_size,
                    ),
                )
                db.commit()

            return {
                "id": sid,
                "module": header["module"],
                "course": header["course"],
                "cwd": header["cwd"],
                "title": title or "",
                "title_source": title_source,
                "model": model_name,
                "turns": 0,
                "created": now_ts,
                "updated": now_ts,
                "pinned": False,
                "pinned_at": None,
                "leaf_id": leaf_id,
                "parent_session": parent_session or "",
                "forked_from_entry_id": forked_from_entry_id or "",
                "settings_summary": settings_sum,
                "file_path": str(path),
            }

    def _repair_trailing_partial_line(self, path: Path) -> int:
        """If a prior crash left an incomplete trailing line without ``\\n`` or invalid JSON, truncate it."""
        size = path.stat().st_size
        if size == 0:
            return 0
        raw = path.read_bytes()
        if raw.endswith(b"\n"):
            # Verify the last non-empty line is valid JSON.
            last_nl = raw.rfind(b"\n", 0, len(raw) - 1)
            tail = raw[last_nl + 1:]
            if not tail.strip():
                return 0
            try:
                json.loads(tail.decode("utf-8"))
                return 0
            except (UnicodeDecodeError, ValueError):
                cut = last_nl + 1 if last_nl >= 0 else 0
        else:
            last_nl = raw.rfind(b"\n")
            tail = raw[last_nl + 1:]
            try:
                json.loads(tail.decode("utf-8"))
                # Valid JSON just missing trailing newline: add newline.
                with path.open("ab") as f:
                    f.write(b"\n")
                    f.flush()
                    os.fsync(f.fileno())
                return 0
            except (UnicodeDecodeError, ValueError):
                cut = last_nl + 1 if last_nl >= 0 else 0

        dropped = len(raw) - cut
        with path.open("r+b") as f:
            f.truncate(cut)
            f.flush()
            os.fsync(f.fileno())
        return dropped

    def _append_locked(
        self,
        path: Path,
        session_id: str,
        record_type: str,
        payload: dict[str, Any],
        *,
        parent_id: str | None = None,
        entry_id: str | None = None,
        ts: str | None = None,
    ) -> dict[str, Any]:
        if record_type not in RECORD_TYPES:
            raise ValueError(f"Unsupported session record type: {record_type}")
        self._repair_trailing_partial_line(path)

        clean_payload = store.clean(payload or {})
        rec: dict[str, Any] = {
            "type": record_type,
            "id": entry_id or new_entry_id(),
            "parent_id": parent_id,
            "ts": ts or utc_now(),
        }
        for k, v in clean_payload.items():
            if k not in ("type", "id", "parent_id", "ts"):
                rec[k] = v

        encoded = (json.dumps(rec, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
        with path.open("ab") as f:
            f.write(encoded)
            f.flush()
            os.fsync(f.fileno())
        return rec

    def append(
        self,
        session_id: str,
        record_type: str,
        payload: dict[str, Any],
        *,
        parent_id: str | None = ...,  # type: ignore[assignment]
        entry_id: str | None = None,
        ts: str | None = None,
    ) -> dict[str, Any]:
        """Append one tree-linked record to an existing session and update the SQLite + FTS index."""
        with self._lock:
            path = self._locate_file(session_id)
            if path is None:
                raise FileNotFoundError(f"Session not found: {session_id}")

            with self._connect() as db:
                row = db.execute("SELECT * FROM harness_sessions WHERE id=?", (session_id,)).fetchone()
            if row is None:
                self._index_file(path)
                with self._connect() as db:
                    row = db.execute("SELECT * FROM harness_sessions WHERE id=?", (session_id,)).fetchone()

            if parent_id is ...:
                resolved_parent = (row["leaf_id"] if row else "") or None
            else:
                resolved_parent = parent_id

            rec = self._append_locked(
                path, session_id, record_type, payload,
                parent_id=resolved_parent, entry_id=entry_id, ts=ts,
            )

            now_ts = time.time()
            cur_title = row["title"] if row else ""
            cur_title_source = row["title_source"] if row else "auto"
            cur_model = row["model"] if row else ""
            cur_turns = int(row["turns"]) if row else 0
            cur_settings_sum = (row["settings_summary"] if row and "settings_summary" in row.keys() else "") or ""
            cur_status = (row["status"] if row and "status" in row.keys() else "") or ""
            cur_leaf = rec["id"]

            # Labels don't advance the conversation leaf pointer.
            if record_type == "label" and row and row["leaf_id"]:
                cur_leaf = row["leaf_id"]

            derived_status = _derive_session_status([rec])
            if derived_status:
                cur_status = derived_status

            if record_type == "user":
                cur_turns += 1
                if (not cur_title or cur_title == "Untitled talk") and cur_title_source != "user":
                    auto_title = _auto_title_from_text(str(rec.get("content") or ""))
                    self._write_title_in_place(path, auto_title, source="auto")
                    cur_title = auto_title
                    cur_title_source = "auto"
            elif record_type == "model_load_spec":
                spec = rec.get("spec") if isinstance(rec.get("spec"), dict) else rec
                m = _model_short_name(spec)
                if m:
                    cur_model = m
            elif record_type == "settings_snapshot":
                snap = rec.get("settings") if isinstance(rec.get("settings"), dict) else rec
                s = _format_settings_summary(snap)
                if s:
                    cur_settings_sum = s
            elif record_type == "assistant" and not cur_model:
                m = _model_short_name({"repo_id": rec.get("model_repo", "")})
                if m:
                    cur_model = m

            st = path.stat()
            fts_body = _fts_text_for_record(rec)
            with self._connect() as db:
                db.execute(
                    """
                    UPDATE harness_sessions
                    SET title=?, title_source=?, model=?, turns=?, updated_at=?,
                        leaf_id=?, settings_summary=?, status=?, file_mtime_ns=?, file_size=?
                    WHERE id=?
                    """,
                    (
                        cur_title, cur_title_source, cur_model, cur_turns, now_ts,
                        cur_leaf, cur_settings_sum, cur_status, st.st_mtime_ns, st.st_size, session_id,
                    ),
                )
                if fts_body:
                    db.execute(
                        "INSERT INTO harness_messages_fts(session_id, entry_id, role, title, body) VALUES (?, ?, ?, ?, ?)",
                        (session_id, rec["id"], record_type, cur_title, fts_body),
                    )
                db.commit()
            return rec

    def append_snapshots(
        self,
        session_id: str,
        *,
        settings: dict[str, Any] | None = None,
        model_spec: dict[str, Any] | None = None,
        force: bool = False,
    ) -> dict[str, str | None]:
        """Append ``model_load_spec`` and/or ``settings_snapshot`` if changed from the latest on active branch."""
        with self._lock:
            data = self.read(session_id)
            out: dict[str, str | None] = {"model_entry_id": None, "settings_entry_id": None}
            if model_spec is not None:
                clean_spec = store.clean(model_spec)
                if force or clean_spec != data.get("model_spec"):
                    rec = self.append(session_id, "model_load_spec", {"spec": clean_spec})
                    out["model_entry_id"] = rec["id"]
            if settings is not None:
                clean_settings = store.clean(settings)
                if force or clean_settings != data.get("settings"):
                    rec = self.append(session_id, "settings_snapshot", {"settings": clean_settings})
                    out["settings_entry_id"] = rec["id"]
            return out

    def _write_title_in_place(self, path: Path, title: str, source: str = "user") -> None:
        slot = serialize_title_slot(title, source=source)
        with path.open("r+b") as f:
            line0 = f.readline()
            slot_offset = f.tell()
            line1 = f.readline()
            if line0 and _parse_title_slot(line1) is not None:
                f.seek(slot_offset)
                f.write(slot)
                f.flush()
                os.fsync(f.fileno())
                return
        # Fallback if file lacks a 256-byte line-1 slot: append title record.
        rec = {
            "type": "title",
            "v": 1,
            "title": title,
            "source": source,
            "updated_at": utc_now(),
        }
        with path.open("ab") as f:
            f.write((json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())

    def rename(self, session_id: str, title: str, *, source: str = "user") -> dict[str, Any]:
        with self._lock:
            path = self._locate_file(session_id)
            if path is None:
                raise FileNotFoundError(f"Session not found: {session_id}")
            clean_title = re.sub(r"[\r\n\t]+", " ", (title or "")).strip() or "Untitled talk"
            self._write_title_in_place(path, clean_title, source=source)
            st = path.stat()
            now_ts = time.time()
            with self._connect() as db:
                db.execute(
                    """
                    UPDATE harness_sessions
                    SET title=?, title_source=?, updated_at=?, file_mtime_ns=?, file_size=?
                    WHERE id=?
                    """,
                    (clean_title, source, now_ts, st.st_mtime_ns, st.st_size, session_id),
                )
                # Refresh title in FTS rows for this session.
                rows = db.execute(
                    "SELECT entry_id, role, body FROM harness_messages_fts WHERE session_id=?",
                    (session_id,),
                ).fetchall()
                db.execute("DELETE FROM harness_messages_fts WHERE session_id=?", (session_id,))
                if rows:
                    db.executemany(
                        "INSERT INTO harness_messages_fts(session_id, entry_id, role, title, body) VALUES (?, ?, ?, ?, ?)",
                        [(session_id, r["entry_id"], r["role"], clean_title, r["body"]) for r in rows],
                    )
                else:
                    db.execute(
                        "INSERT INTO harness_messages_fts(session_id, entry_id, role, title, body) VALUES (?, ?, ?, ?, ?)",
                        (session_id, "", "title", clean_title, ""),
                    )
                db.commit()
            return {"id": session_id, "title": clean_title, "source": source}

    def pin(self, session_id: str, on: bool = True) -> dict[str, Any]:
        with self._lock:
            path = self._locate_file(session_id)
            if path is None:
                raise FileNotFoundError(f"Session not found: {session_id}")
            pins = self._load_pins_file()
            pinned_at = time.time() if on else None
            if on:
                pins.add(session_id)
            else:
                pins.discard(session_id)
            self._save_pins_file(pins)
            with self._connect() as db:
                db.execute(
                    "UPDATE harness_sessions SET pinned_at=? WHERE id=?",
                    (pinned_at, session_id),
                )
                db.commit()
            return {"id": session_id, "pinned": bool(on), "pinned_at": pinned_at}

    def label(self, session_id: str, target_id: str, label: str | None) -> dict[str, Any]:
        with self._lock:
            self.append(session_id, "label", {"target_id": str(target_id), "label": label})
            return {"id": session_id, "target_id": str(target_id), "label": label}

    def delete(self, session_id: str, *, permanent: bool = False) -> dict[str, Any]:
        """Soft-delete into ``sessions/.trash/`` by default, or remove permanently."""
        with self._lock:
            path = self._locate_file(session_id, include_trash=permanent)
            if path is None:
                raise FileNotFoundError(f"Session not found: {session_id}")
            art = path.parent / f"{session_id}.artifacts"
            pins = self._load_pins_file()
            if session_id in pins:
                pins.discard(session_id)
                self._save_pins_file(pins)

            if permanent:
                path.unlink(missing_ok=True)
                if art.is_dir():
                    shutil.rmtree(art, ignore_errors=True)
                with self._connect() as db:
                    db.execute("DELETE FROM harness_messages_fts WHERE session_id=?", (session_id,))
                    db.execute("DELETE FROM harness_sessions WHERE id=?", (session_id,))
                    db.commit()
                return {"id": session_id, "deleted": True, "permanent": True}

            # Move to trash preserving course subfolder.
            with self._connect() as db:
                row = db.execute("SELECT course FROM harness_sessions WHERE id=?", (session_id,)).fetchone()
            course = row["course"] if row else ""
            dest = self._session_path(session_id, course, trashed=True)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), str(dest))
            if art.is_dir():
                dest_art = dest.parent / f"{session_id}.artifacts"
                if dest_art.exists():
                    shutil.rmtree(dest_art, ignore_errors=True)
                shutil.move(str(art), str(dest_art))

            now_ts = time.time()
            with self._connect() as db:
                db.execute("DELETE FROM harness_messages_fts WHERE session_id=?", (session_id,))
                db.execute(
                    "UPDATE harness_sessions SET deleted_at=?, pinned_at=NULL, file_path=? WHERE id=?",
                    (now_ts, str(dest), session_id),
                )
                db.commit()
            return {"id": session_id, "deleted": True, "permanent": False}

    def restore(self, session_id: str) -> dict[str, Any]:
        """Restore a soft-deleted session from ``sessions/.trash/``."""
        with self._lock:
            path = self._locate_file(session_id, include_trash=True)
            if path is None:
                raise FileNotFoundError(f"Session not found: {session_id}")
            with self._connect() as db:
                row = db.execute("SELECT course FROM harness_sessions WHERE id=?", (session_id,)).fetchone()
            course = row["course"] if row else (path.parent.name if path.parent.name != OPEN_COURSE else "")
            dest = self._session_path(session_id, course, trashed=False)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if path.resolve() != dest.resolve():
                shutil.move(str(path), str(dest))
                art = path.parent / f"{session_id}.artifacts"
                if art.is_dir():
                    dest_art = dest.parent / f"{session_id}.artifacts"
                    shutil.move(str(art), str(dest_art))
            self._index_file(dest, clear_deleted=True)
            return {"id": session_id, "restored": True}

    def read(self, session_id: str, *, leaf_id: str | None = None, include_all: bool = False) -> dict[str, Any]:
        """Read a session's active branch, latest settings/model_spec snapshots, and metadata."""
        with self._lock:
            path = self._locate_file(session_id, include_trash=True)
            if path is None:
                raise FileNotFoundError(f"Session not found: {session_id}")
            header, title_slot, entries, dropped_bytes = _parse_jsonl_file(path)

            with self._connect() as db:
                row = db.execute("SELECT * FROM harness_sessions WHERE id=?", (session_id,)).fetchone()
            if row is None:
                self._index_file(path)
                with self._connect() as db:
                    row = db.execute("SELECT * FROM harness_sessions WHERE id=?", (session_id,)).fetchone()

            requested_leaf = leaf_id or (row["leaf_id"] if row and row["leaf_id"] else None)
            branch, active_leaf = _active_branch(entries, requested_leaf)
            settings, model_spec, labels = _extract_state(branch)

            # Also apply label records appended off the linear chain (since labels don't move leaf_id).
            for rec in entries:
                if rec.get("type") == "label":
                    tid = rec.get("target_id")
                    if isinstance(tid, str) and tid:
                        lbl = rec.get("label")
                        if lbl is None or lbl == "":
                            labels.pop(tid, None)
                        else:
                            labels[tid] = str(lbl)

            children: dict[str, list[str]] = {}
            for rec in entries:
                rid = rec.get("id")
                pid = rec.get("parent_id") or "__root__"
                if isinstance(rid, str) and rid and rec.get("type") != "label":
                    children.setdefault(pid, []).append(rid)

            title = (title_slot or {}).get("title") or (row["title"] if row else "") or "Untitled talk"
            title_source = (title_slot or {}).get("source") or (row["title_source"] if row else "auto")

            result: dict[str, Any] = {
                "id": session_id,
                "header": header,
                "title": title,
                "title_source": title_source,
                "pinned": bool(row and row["pinned_at"]),
                "pinned_at": row["pinned_at"] if row else None,
                "deleted": bool(row and row["deleted_at"]),
                "course": header.get("course", row["course"] if row else ""),
                "module": header.get("module", row["module"] if row else "bistro"),
                "cwd": header.get("cwd", row["cwd"] if row else ""),
                "leaf_id": active_leaf,
                "records": branch,
                "all_records_count": len(entries),
                "labels": labels,
                "children": children,
                "settings": settings,
                "model_spec": model_spec,
                "recovered_trailing_bytes": dropped_bytes,
            }
            if include_all:
                result["all_records"] = entries
            return result

    def fork(
        self,
        session_id: str,
        entry_id: str | None = None,
        *,
        title: str | None = None,
        course: str | None = None,
    ) -> dict[str, Any]:
        """Fork a session from any entry_id into a new independent session preserving root→entry lineage."""
        with self._lock:
            path = self._locate_file(session_id)
            if path is None:
                raise FileNotFoundError(f"Session not found: {session_id}")
            header, title_slot, entries, _ = _parse_jsonl_file(path)

            if entry_id:
                ids = {e.get("id") for e in entries if e.get("id")}
                if entry_id not in ids:
                    raise ValueError(f"Entry {entry_id!r} not found in session {session_id}")
                branch, target_leaf = _active_branch(entries, entry_id)
            else:
                branch, target_leaf = _active_branch(entries, None)

            orig_title = (title_slot or {}).get("title") or "Untitled talk"
            new_title = title or f"{orig_title} (fork)"
            target_course = header.get("course", "") if course is None else course

            created = self.create(
                module=header.get("module", "bistro"),
                course=target_course,
                cwd=header.get("cwd", ""),
                title=new_title,
                title_source="user" if title else "auto",
                parent_session=session_id,
                forked_from_entry_id=target_leaf,
            )
            new_sid = created["id"]
            new_path = Path(created["file_path"])

            # Write the exact root→entry_id lineage into the forked JSONL file.
            chunks = []
            for rec in branch:
                chunks.append(
                    (json.dumps(rec, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
                )
            if chunks:
                with new_path.open("ab") as f:
                    f.writelines(chunks)
                    f.flush()
                    os.fsync(f.fileno())

            self._index_file(new_path)
            with self._connect() as db:
                row = db.execute("SELECT * FROM harness_sessions WHERE id=?", (new_sid,)).fetchone()
            return self._row_to_summary(row) if row else created

    def _index_file(self, path: Path, *, clear_deleted: bool = False) -> dict[str, Any] | None:
        """Index or re-index one JSONL file into SQLite + FTS5."""
        if not path.is_file():
            return None
        st = path.stat()
        header, title_slot, entries, _ = _parse_jsonl_file(path)
        sid = header.get("id") or path.stem
        module = header.get("module") or "bistro"
        course = header.get("course") or ("" if path.parent.name == OPEN_COURSE else path.parent.name)
        cwd = header.get("cwd") or ""
        parent_session = header.get("parent_session") or ""
        forked_from = header.get("forked_from_entry_id") or ""

        branch, leaf_id = _active_branch(entries)
        settings_snap, model_spec, _ = _extract_state(branch)
        settings_sum = _format_settings_summary(settings_snap)
        status = _derive_session_status(branch)
        model = _model_short_name(model_spec)
        if not model:
            for rec in reversed(branch):
                if rec.get("type") == "assistant" and rec.get("model_repo"):
                    model = _model_short_name({"repo_id": rec["model_repo"]})
                    break

        turns = sum(1 for rec in branch if rec.get("type") == "user")
        title = (title_slot or {}).get("title") or ""
        title_source = (title_slot or {}).get("source") or "auto"
        if not title:
            for rec in branch:
                if rec.get("type") == "user" and rec.get("content"):
                    title = _auto_title_from_text(str(rec["content"]))
                    break

        created_at = st.st_mtime
        if header.get("ts"):
            try:
                created_at = datetime.fromisoformat(header["ts"].replace("Z", "+00:00")).timestamp()
            except ValueError:
                pass
        updated_at = st.st_mtime
        if branch and branch[-1].get("ts"):
            try:
                updated_at = max(
                    updated_at,
                    datetime.fromisoformat(branch[-1]["ts"].replace("Z", "+00:00")).timestamp(),
                )
            except ValueError:
                pass

        pins = self._load_pins_file()
        is_trashed = TRASH_DIRNAME in path.relative_to(self.sessions_dir).parts if path.is_relative_to(self.sessions_dir) else False

        with self._connect() as db:
            old = db.execute("SELECT pinned_at, deleted_at FROM harness_sessions WHERE id=?", (sid,)).fetchone()
            pinned_at = old["pinned_at"] if old else None
            if sid in pins and pinned_at is None:
                pinned_at = updated_at
            elif sid not in pins and old is None:
                pinned_at = None
            deleted_at = None if clear_deleted else (
                (old["deleted_at"] if old else None) or (st.st_mtime if is_trashed else None)
            )
            db.execute(
                """
                INSERT OR REPLACE INTO harness_sessions (
                    id, module, course, cwd, title, title_source, model, turns,
                    created_at, updated_at, pinned_at, deleted_at, leaf_id,
                    parent_session, forked_from_entry_id, settings_summary, status,
                    file_path, file_mtime_ns, file_size
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sid, module, course, cwd, title, title_source, model, turns,
                    created_at, updated_at, pinned_at, deleted_at, leaf_id,
                    parent_session, forked_from, settings_sum, status,
                    str(path), st.st_mtime_ns, st.st_size,
                ),
            )
            db.execute("DELETE FROM harness_messages_fts WHERE session_id=?", (sid,))
            if deleted_at is None:
                fts_rows = []
                for rec in branch:
                    body = _fts_text_for_record(rec)
                    if body:
                        fts_rows.append((sid, rec.get("id") or "", rec.get("type") or "", title, body))
                if not fts_rows and title:
                    fts_rows.append((sid, "", "title", title, ""))
                if fts_rows:
                    db.executemany(
                        "INSERT INTO harness_messages_fts(session_id, entry_id, role, title, body) VALUES (?, ?, ?, ?, ?)",
                        fts_rows,
                    )
            db.commit()
        return {"id": sid, "title": title, "turns": turns}

    def sync_index(self) -> int:
        """Lazily synchronize SQLite index with JSONL files on disk (stat-checked, fast)."""
        with self._lock:
            indexed = 0
            disk_files: dict[str, Path] = {}
            if self.sessions_dir.exists():
                for sub in self.sessions_dir.iterdir():
                    if not sub.is_dir() or sub.name == TRASH_DIRNAME:
                        continue
                    for p in sub.glob("*.jsonl"):
                        if not p.name.startswith("."):
                            disk_files[p.stem] = p

            with self._connect() as db:
                existing = {
                    r["id"]: (r["file_mtime_ns"], r["file_size"], r["file_path"], r["deleted_at"])
                    for r in db.execute(
                        "SELECT id, file_mtime_ns, file_size, file_path, deleted_at FROM harness_sessions"
                    ).fetchall()
                }

            for sid, p in disk_files.items():
                try:
                    st = p.stat()
                except OSError:
                    continue
                prev = existing.get(sid)
                if prev is None or prev[0] != st.st_mtime_ns or prev[1] != st.st_size or prev[2] != str(p) or prev[3] is not None:
                    self._index_file(p)
                    indexed += 1

            # Drop active rows whose files were removed externally.
            missing_ids = [
                sid for sid, info in existing.items()
                if info[3] is None and sid not in disk_files and not Path(info[2]).is_file()
            ]
            if missing_ids:
                with self._connect() as db:
                    db.executemany("DELETE FROM harness_messages_fts WHERE session_id=?", [(s,) for s in missing_ids])
                    db.executemany("DELETE FROM harness_sessions WHERE id=?", [(s,) for s in missing_ids])
                    db.commit()
            return indexed

    def import_legacy_chat(self) -> dict[str, Any]:
        """One-time import of old single-slot ``chat_history.py`` conversations into JSONL sessions."""
        with self._lock:
            with self._connect() as db:
                done = db.execute("SELECT value FROM harness_meta WHERE key='legacy_chat_imported'").fetchone()
                if done:
                    return {"imported": 0, "already_done": True}
                has_rows = db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='rows'"
                ).fetchone()
                if not has_rows:
                    db.execute("INSERT OR REPLACE INTO harness_meta VALUES('legacy_chat_imported', ?)", (utc_now(),))
                    db.commit()
                    return {"imported": 0, "already_done": False}
                legacy_convs = db.execute(
                    """
                    SELECT id, namespace, legacy_key, data, updated_at
                    FROM rows
                    WHERE kind='conversation' AND namespace LIKE 'session:%' AND deleted_at IS NULL
                    ORDER BY updated_at DESC
                    """
                ).fetchall()

            from .. import conversation_data

            imported = 0
            seen_fingerprints: set[str] = set()
            for row in legacy_convs:
                try:
                    payload = json.loads(row["data"])
                except (TypeError, ValueError):
                    continue
                raw_msgs = store._messages(payload.get("raw") or {}) or store._messages(payload.get("values") or {})
                if not raw_msgs:
                    with self._connect() as db:
                        child_rows = db.execute(
                            "SELECT data FROM rows WHERE kind='message' AND parent_id=? AND deleted_at IS NULL ORDER BY ordinal",
                            (row["id"],),
                        ).fetchall()
                    raw_msgs = [json.loads(r["data"]) for r in child_rows if r["data"]]
                if not raw_msgs:
                    continue

                norm = conversation_data.normalize(raw_msgs)
                if not norm:
                    continue
                fp = json.dumps(norm, sort_keys=True, ensure_ascii=False)
                if fp in seen_fingerprints:
                    continue
                seen_fingerprints.add(fp)

                first_user = next((m.get("content", "") for m in norm if m.get("role") == "user"), "")
                title = _auto_title_from_text(str(first_user)) if first_user else "Imported conversation"
                sess = self.create(module="bistro", course="", title=title, title_source="auto")
                sid = sess["id"]

                for msg in norm:
                    role = msg.get("role", "user")
                    content = msg.get("content")
                    text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
                    if role == "user":
                        self.append(sid, "user", {"content": text})
                    elif role == "assistant":
                        # Split embedded <think>...</think> blocks into reasoning + assistant.
                        thinks = _THINK_RE.findall(text)
                        clean_text = _THINK_RE.sub("", text).strip()
                        if thinks:
                            self.append(sid, "reasoning", {"content": "\n\n".join(t.strip() for t in thinks if t.strip()), "format": "think_tag"})
                        if clean_text or not msg.get("tool_calls"):
                            self.append(sid, "assistant", {"content": clean_text, "finish_reason": "stop"})
                        for tc in msg.get("tool_calls") or []:
                            fn = tc.get("function") or {}
                            args = fn.get("arguments", {})
                            if isinstance(args, str):
                                try:
                                    args = json.loads(args)
                                except ValueError:
                                    args = {"raw": args}
                            self.append(sid, "tool_call", {
                                "call_id": tc.get("id") or new_entry_id(),
                                "name": fn.get("name") or "",
                                "arguments": args if isinstance(args, dict) else {"value": args},
                                "round": 1,
                            })
                    elif role == "tool":
                        self.append(sid, "tool_result", {
                            "call_id": msg.get("tool_call_id") or "",
                            "name": msg.get("name") or "",
                            "content": text,
                            "is_error": False,
                            "truncated": False,
                            "elapsed_ms": 0,
                        })
                imported += 1

            with self._connect() as db:
                db.execute("INSERT OR REPLACE INTO harness_meta VALUES('legacy_chat_imported', ?)", (utc_now(),))
                db.commit()
            return {"imported": imported, "already_done": False}

    def _row_to_summary(self, r: sqlite3.Row, snippet: str = "") -> dict[str, Any]:
        out = {
            "id": r["id"],
            "title": r["title"] or "Untitled talk",
            "title_source": r["title_source"],
            "updated": r["updated_at"],
            "created": r["created_at"],
            "pinned": r["pinned_at"] is not None,
            "pinned_at": r["pinned_at"],
            "deleted": r["deleted_at"] is not None,
            "model": r["model"] or "",
            "turns": int(r["turns"] or 0),
            "course": r["course"] or "",
            "module": r["module"] or "bistro",
            "cwd": r["cwd"] or "",
            "leaf_id": r["leaf_id"] or "",
            "parent_session": r["parent_session"] or "",
            "forked_from_entry_id": r["forked_from_entry_id"] or "",
            "settings_summary": (r["settings_summary"] if "settings_summary" in r.keys() else "") or "",
            "status": (r["status"] if "status" in r.keys() else "") or "",
        }
        if snippet:
            out["snippet"] = snippet
        return out

    def move_course(self, session_id: str, course: str = "") -> dict[str, Any]:
        """Move an existing talk into a Course (or '' for Open table), preserving its JSONL history and artifacts."""
        with self._lock:
            path = self._locate_file(session_id)
            if path is None:
                raise FileNotFoundError(f"Session not found: {session_id}")
            target_course = "" if not course or course == OPEN_COURSE else str(course).strip()
            raw_lines = path.read_bytes().splitlines(keepends=True)
            if not raw_lines:
                raise ValueError(f"Empty session file: {session_id}")
            header = json.loads(raw_lines[0].decode("utf-8"))
            prev_course = str(header.get("course") or "")
            header["course"] = target_course
            new_header_line = (json.dumps(header, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
            dest = self._session_path(session_id, target_course)
            dest.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write_bytes(dest, new_header_line + b"".join(raw_lines[1:]))

            if path.resolve() != dest.resolve():
                art = path.parent / f"{session_id}.artifacts"
                if art.is_dir():
                    dest_art = dest.parent / f"{session_id}.artifacts"
                    if dest_art.exists():
                        shutil.rmtree(dest_art, ignore_errors=True)
                    shutil.move(str(art), str(dest_art))
                path.unlink(missing_ok=True)

            self._index_file(dest)
            return {"id": session_id, "course": target_course, "previous_course": prev_course}

    def course_counts(self, *, module: str = "bistro") -> dict[str, int]:
        """Count active sessions per course id ('' maps to uncategorized Open table talks)."""
        self.import_legacy_chat()
        self.sync_index()
        counts: dict[str, int] = {}
        with self._connect() as db:
            rows = db.execute(
                """
                SELECT course, COUNT(*) AS n
                FROM harness_sessions
                WHERE module = ? AND deleted_at IS NULL
                GROUP BY course
                """,
                (module,),
            ).fetchall()
        for r in rows:
            key = "" if (r["course"] or "") in ("", OPEN_COURSE) else r["course"]
            counts[key] = counts.get(key, 0) + int(r["n"] or 0)
        return counts

    def list(
        self,
        *,
        module: str = "bistro",
        query: str = "",
        course: str = "",
        include_deleted: bool = False,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        """List sessions (newest first, pinned first), with optional FTS5 + substring search."""
        self.import_legacy_chat()
        self.sync_index()

        clauses: list[str] = []
        args: list[Any] = []
        if module and module != "all":
            clauses.append("s.module = ?")
            args.append(module)
        if not include_deleted:
            clauses.append("s.deleted_at IS NULL")
        if course:
            if course == OPEN_COURSE:
                clauses.append("(s.course = '' OR s.course = ?)")
                args.append(OPEN_COURSE)
            else:
                clauses.append("s.course = ?")
                args.append(course)

        q = (query or "").strip()
        snippets: dict[str, str] = {}

        with self._connect() as db:
            if q:
                matched_ids: list[str] = []
                # Trigram FTS5 requires >= 3 chars per token; combine FTS5 for >=3-char queries with LIKE fallback.
                tokens = [t for t in re.split(r"\s+", q) if t]
                if any(len(t) >= 3 for t in tokens):
                    fts_expr = " ".join('"' + t.replace('"', '""') + '"' for t in tokens if len(t) >= 3)
                    try:
                        fts_rows = db.execute(
                            """
                            SELECT session_id, snippet(harness_messages_fts, 4, '', '', '…', 18) AS snip
                            FROM harness_messages_fts
                            WHERE harness_messages_fts MATCH ?
                            LIMIT 500
                            """,
                            (fts_expr,),
                        ).fetchall()
                        for fr in fts_rows:
                            sid = fr["session_id"]
                            if sid not in snippets:
                                snippets[sid] = fr["snip"] or ""
                                matched_ids.append(sid)
                    except sqlite3.OperationalError:
                        pass

                # Always check title / model / short-query LIKE fallback.
                like = f"%{q}%"
                like_rows = db.execute(
                    """
                    SELECT DISTINCT s.id
                    FROM harness_sessions s
                    LEFT JOIN harness_messages_fts f ON f.session_id = s.id
                    WHERE s.title LIKE ? OR s.model LIKE ? OR f.body LIKE ?
                    LIMIT 500
                    """,
                    (like, like, like),
                ).fetchall()
                for lr in like_rows:
                    if lr["id"] not in snippets:
                        snippets[lr["id"]] = ""
                        matched_ids.append(lr["id"])

                if not matched_ids:
                    return []
                placeholders = ",".join("?" for _ in matched_ids)
                clauses.append(f"s.id IN ({placeholders})")
                args.extend(matched_ids)

            where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
            sql = f"""
                SELECT s.*
                FROM harness_sessions s
                {where}
                ORDER BY (s.pinned_at IS NOT NULL) DESC, s.pinned_at DESC, s.updated_at DESC
                LIMIT ?
            """
            args.append(max(1, min(int(limit), 1000)))
            rows = db.execute(sql, args).fetchall()

        return [self._row_to_summary(r, snippets.get(r["id"], "")) for r in rows]

    def search_messages(
        self,
        query: str,
        *,
        course: str = "",
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Full-text search across past conversation messages (used by TALK and H3 memory)."""
        self.sync_index()
        q = (query or "").strip()
        if not q:
            return []
        limit = max(1, min(int(limit), 50))
        tokens = [t for t in re.split(r"\s+", q) if t]

        with self._connect() as db:
            results: list[dict[str, Any]] = []
            seen: set[tuple[str, str]] = set()
            if any(len(t) >= 3 for t in tokens):
                fts_expr = " ".join('"' + t.replace('"', '""') + '"' for t in tokens if len(t) >= 3)
                sql = """
                    SELECT f.session_id, f.entry_id, f.role, s.title, s.course, s.updated_at,
                           snippet(harness_messages_fts, 4, '', '', '…', 24) AS snip,
                           f.body
                    FROM harness_messages_fts f
                    JOIN harness_sessions s ON s.id = f.session_id
                    WHERE harness_messages_fts MATCH ? AND s.deleted_at IS NULL
                """
                params: list[Any] = [fts_expr]
                if course:
                    sql += " AND s.course = ?"
                    params.append(course)
                sql += " ORDER BY bm25(harness_messages_fts), s.updated_at DESC LIMIT ?"
                params.append(limit)
                try:
                    for r in db.execute(sql, params).fetchall():
                        key = (r["session_id"], r["entry_id"])
                        if key in seen:
                            continue
                        seen.add(key)
                        results.append({
                            "session_id": r["session_id"],
                            "entry_id": r["entry_id"],
                            "role": r["role"],
                            "title": r["title"] or "Untitled talk",
                            "course": r["course"] or "",
                            "updated": r["updated_at"],
                            "snippet": r["snip"] or (r["body"] or "")[:240],
                        })
                except sqlite3.OperationalError:
                    pass

            if len(results) < limit:
                like = f"%{q}%"
                sql = """
                    SELECT f.session_id, f.entry_id, f.role, s.title, s.course, s.updated_at, f.body
                    FROM harness_messages_fts f
                    JOIN harness_sessions s ON s.id = f.session_id
                    WHERE (f.body LIKE ? OR s.title LIKE ?) AND s.deleted_at IS NULL
                """
                params = [like, like]
                if course:
                    sql += " AND s.course = ?"
                    params.append(course)
                sql += " ORDER BY s.updated_at DESC LIMIT ?"
                params.append(limit * 2)
                for r in db.execute(sql, params).fetchall():
                    key = (r["session_id"], r["entry_id"])
                    if key in seen:
                        continue
                    seen.add(key)
                    body = r["body"] or ""
                    pos = body.lower().find(q.lower())
                    start = max(0, pos - 80) if pos >= 0 else 0
                    snip = body[start:start + 240]
                    results.append({
                        "session_id": r["session_id"],
                        "entry_id": r["entry_id"],
                        "role": r["role"],
                        "title": r["title"] or "Untitled talk",
                        "course": r["course"] or "",
                        "updated": r["updated_at"],
                        "snippet": snip,
                    })
                    if len(results) >= limit:
                        break
            return results


def default_session_store() -> SessionStore:
    """Process-local cached SessionStore bound to current BISTRO_SETTINGS_DIR / BISTRO_STATE_DB."""
    settings_dir = Path(os.environ.get("BISTRO_SETTINGS_DIR", paths.SETTINGS_DIR)).expanduser().absolute()
    env_db = os.environ.get("BISTRO_STATE_DB")
    db_path = Path(env_db).expanduser().absolute() if env_db else (settings_dir / "state.sqlite3")
    key = (str(settings_dir), str(db_path), os.getpid())
    with _STORE_LOCK:
        inst = _STORE_CACHE.get(key)
        if inst is None or not db_path.exists():
            inst = SessionStore(settings_dir=settings_dir, db_path=db_path)
            _STORE_CACHE[key] = inst
        return inst
