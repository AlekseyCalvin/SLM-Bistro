"""Saved agents: a persona with its own instructions, model, recipe, working folders, tools and permissions.

Each agent is one JSON file in `<settings>/agents/`. The active agent's id is a setting; the execution worker reads
the active file before every chat turn (`bistro_local.agent_tools`), so changing an agent never restarts anything.

Permissions follow one rule per capability: `off`, `ask` (each call waits for the user's answer in the chat) or
`allow`. File access never leaves the agent's folders.
"""
from __future__ import annotations

import re
import secrets
import time
from pathlib import Path

from .. import paths, statefiles

CAPABILITIES = {
    "read": "Read, list and search files in the agent's folders",
    "write": "Create and edit files in the agent's folders",
    "shell": "Run shell commands with the first folder as working directory",
    "python": "Run Python in the Monty sandbox (folders mounted read-only, or read-write with write access)",
}
DEFAULT = {"id": "", "name": "", "glyph": "q", "color": "#c9a227", "description": "", "system": "", "model": "",
           "recipe": "", "folders": [], "context_files": True,
           "permissions": {"read": "allow", "write": "ask", "shell": "ask", "python": "allow"},
           "builtins": [], "skills": [], "max_rounds": 6, "created": 0, "updated": 0}


def folder() -> Path:
    return paths.SETTINGS_DIR / "agents"


def _path(aid: str) -> Path:
    return folder() / f"{re.sub(r'[^a-z0-9_-]', '', aid.lower())}.json"


def normalize(a: dict) -> dict:
    out = {**DEFAULT, **{k: v for k, v in (a or {}).items() if k in DEFAULT}}
    perms = {**DEFAULT["permissions"], **(a.get("permissions") or {})}
    out["permissions"] = {k: (v if v in ("off", "ask", "allow") else "ask") for k, v in perms.items() if k in CAPABILITIES}
    out["folders"] = [str(Path(f).expanduser()) for f in out["folders"] if str(f).strip()]
    out["name"] = str(out["name"]).strip()[:60] or "Untitled agent"
    out["glyph"] = (str(out["glyph"]).strip() or "q")[:2]   # a Spellbook sigil (web/js/sigils.js)
    out["max_rounds"] = max(1, min(int(out.get("max_rounds") or 6), 24))
    return out


def list_agents() -> list[dict]:
    items = []
    if folder().is_dir():
        for p in sorted(folder().glob("*.json")):
            a = statefiles.read(p)
            if a.get("id"):
                items.append(normalize(a))
    items.sort(key=lambda a: (-a.get("updated", 0), a["name"]))
    return items


def get(aid: str) -> dict | None:
    if not aid:
        return None
    a = statefiles.read(_path(aid))
    return normalize(a) if a.get("id") else None


def save_agent(a: dict) -> dict:
    a = normalize(a)
    if not a["id"]:
        a["id"] = re.sub(r"[^a-z0-9]+", "-", a["name"].lower()).strip("-")[:24] + "-" + secrets.token_hex(3)
        a["created"] = time.time()
    a["updated"] = time.time()
    folder().mkdir(parents=True, exist_ok=True)
    statefiles.write(_path(a["id"]), a)
    return a


def delete_agent(aid: str) -> None:
    p = _path(aid)
    if p.exists():
        p.unlink()
    if active_id() == aid:
        activate("")


def active_id() -> str:
    aid = paths.settings().get("agent_active") or ""
    return aid if get(aid) else ""


def activate(aid: str) -> None:
    paths.save_settings(agent_active=aid if get(aid) else "")


def active() -> dict | None:
    return get(active_id())
