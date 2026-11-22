"""Host-side RPC handlers for MANAGER -> Skills (one page, no Apply button).

Registered via ``bistro_local.rpc.HOST_MODULES``.
MUST NOT import torch, mlx, transformers, or scipy.
"""
from __future__ import annotations

import re
import shlex
from pathlib import Path
from typing import Any

from .. import skills as SK
from ..rpc import Ctx, RpcError, rpc
from .tools_builtin import ToolExecResult, ToolRuntime

# Per-host-session approval cache for skill scripts ("Allow for this session" in the Skills page).
_UI_SCRIPT_ALLOWS: set[str] = set()


def _wrap(fn):
    try:
        return fn()
    except RpcError:
        raise
    except FileExistsError as exc:
        raise RpcError(str(exc), "Choose a different skill name or overwrite the existing skill.") from exc
    except FileNotFoundError as exc:
        raise RpcError(str(exc), "Refresh the skills list and try again.") from exc
    except ValueError as exc:
        raise RpcError(str(exc), "Check the skill name, description, or file path and retry.") from exc


def _slugify_name(raw: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", str(raw or "").strip().lower()).strip("-")
    slug = re.sub(r"-{2,}", "-", slug)
    return slug[:64]


def _strip_frontmatter(markdown: str) -> str:
    m = re.match(r"\A---\s*\n.*?\n---(?:\s*\n|$)", markdown, re.S)
    return markdown[m.end():].lstrip("\n") if m else markdown


def _serialize_skill(s: SK.Skill, enabled_paths: set[str]) -> dict[str, Any]:
    files = []
    try:
        files = [f for f in SK.list_files(s) if f["path"] != "SKILL.md"]
    except Exception:
        files = []
    scripts_count = sum(1 for f in files if f.get("is_script"))
    return {
        "id": s.id,
        "name": s.name,
        "description": s.description,
        "path": s.path,
        "folder": str(Path(s.path).parent),
        "location": SK.location_label(s.path),
        "valid": not bool(s.error),
        "error": s.error or "",
        "enabled": s.path in enabled_paths,
        "resources_count": len(files) - scripts_count,
        "scripts_count": scripts_count,
    }


def _ctx_ask_adapter(ctx: Ctx | None):
    if ctx is None or ctx.asker is None:
        return None

    def _ask(payload: dict[str, Any]) -> tuple[bool, bool]:
        return ctx.ask(
            payload.get("title", "Run skill script"),
            payload.get("summary", ""),
            payload.get("detail", ""),
            tool=payload.get("tool", "skill_script"),
            args=payload.get("args", {}),
        )

    return _ask


@rpc("harness.skills.list", where="host")
def skills_list(query: str = "") -> dict[str, Any]:
    """Discover skills across bundled, personal, installed and attached project folders."""
    def _run():
        enabled_paths = {s.path for s in SK.selected()}
        all_skills = SK.discover()
        q = str(query or "").strip().lower()
        rows = []
        for s in all_skills:
            row = _serialize_skill(s, enabled_paths)
            if q:
                hay = f"{row['name']} {row['description']} {row['location']}".lower()
                if q not in hay:
                    continue
            rows.append(row)
        return {
            "skills": rows,
            "scripts_allowed": SK.scripts_allowed(),
            "library_dir": str(SK.library()),
        }
    return _wrap(_run)


@rpc("harness.skills.toggle", where="host")
def skills_toggle(id: str, enabled: bool) -> dict[str, Any]:
    """Immediately enable or disable a skill (persisted to skills.json and extensions.REGISTRY)."""
    def _run():
        chosen = SK.toggle(id, bool(enabled))
        target = SK.find_skill(id)
        enabled_paths = {s.path for s in chosen}
        return {
            "id": target.id,
            "name": target.name,
            "enabled": target.path in enabled_paths,
            "selected_count": len(chosen),
        }
    return _wrap(_run)


@rpc("harness.skills.set_scripts", where="host")
def skills_set_scripts(allow: bool) -> dict[str, Any]:
    """Immediately enable or disable script execution for skills."""
    return _wrap(lambda: {"scripts_allowed": SK.set_scripts(bool(allow))})


@rpc("harness.skills.read", where="host")
def skills_read(id: str) -> dict[str, Any]:
    """Read a discovered skill's SKILL.md and list its supporting resources and scripts."""
    def _run():
        s = SK.find_skill(id)
        enabled_paths = {x.path for x in SK.selected()}
        raw_md = Path(s.path).read_text(encoding="utf-8")
        files = [f for f in SK.list_files(s) if f["path"] != "SKILL.md"]
        return {
            "skill": _serialize_skill(s, enabled_paths),
            "markdown": raw_md,
            "body": _strip_frontmatter(raw_md),
            "frontmatter": s.metadata or {},
            "files": files,
            "scripts_allowed": SK.scripts_allowed(),
        }
    return _wrap(_run)


@rpc("harness.skills.read_resource", where="host")
def skills_read_resource(id: str, path: str) -> dict[str, Any]:
    """Read a supporting file inside any discovered skill (strictly confined to the skill folder)."""
    def _run():
        content = SK.read_any_resource(id, path)
        return {"id": id, "path": path, "content": content, "bytes": len(content.encode("utf-8"))}
    return _wrap(_run)


@rpc("harness.skills.run_script", where="host")
def skills_run_script(
    id: str,
    path: str,
    arguments: list[str] | str | None = None,
    timeout: float = 60,
    ctx: Ctx | None = None,
) -> dict[str, Any]:
    """Run a script inside a skill only while 'Allow script calls' is on, using the agent tool permission path."""
    def _run():
        if not SK.scripts_allowed():
            raise RpcError(
                "Script calls are turned off.",
                "Turn on 'Allow script calls' at the top of the Skills page first.",
            )
        skill = SK.find_skill(id)
        if isinstance(arguments, str):
            argv = shlex.split(arguments) if arguments.strip() else []
        elif isinstance(arguments, list):
            argv = [str(a) for a in arguments]
        else:
            argv = []

        # Validate the target is a script inside this skill before asking permission.
        target = SK._resource_in(skill, path)
        if target.suffix.lower() not in SK.SCRIPT_SUFFIXES:
            raise RpcError(
                f"Not a runnable script: {path}",
                "Supported scripts: .py, .sh, .bash, .js, .mjs.",
            )

        # Route through ToolRuntime._authorize — the exact same permission path agent tool calls use.
        result_holder: dict[str, Any] = {}

        def _exec_handler(call_args: dict[str, Any]) -> ToolExecResult:
            res = SK.run_script_for_skill(
                skill,
                str(call_args["path"]),
                arguments=list(call_args.get("arguments") or []),
                timeout=timeout,
            )
            result_holder.update(res)
            return ToolExecResult(res.get("output", ""), is_error=bool(res.get("exit_code")))

        rt = ToolRuntime(
            workspace_roots=[Path(skill.path).parent],
            permissions={"skill_script": "ask"},
            ask_fn=_ctx_ask_adapter(ctx),
            session_allows=_UI_SCRIPT_ALLOWS,
            extra_tools={
                "skill_script": (
                    {"type": "function", "function": {"name": "skill_script", "description": "Run a skill script"}},
                    _exec_handler,
                    "ask",
                )
            },
        )
        tr = rt.execute("skill_script", {"skill": skill.name, "path": path, "arguments": argv})
        if not result_holder:
            # Denied or no approval channel connected.
            return {
                "allowed": False,
                "exit_code": None,
                "timeout": False,
                "output": tr.content,
                "truncated": False,
            }
        return {
            "allowed": True,
            **result_holder,
        }
    return _wrap(_run)


@rpc("harness.skills.create", where="host")
def skills_create(
    name: str,
    description: str,
    instructions: str,
    enable: bool = True,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Create a valid SKILL.md folder in the person's skills folder from plain fields (no raw JSON/YAML)."""
    def _run():
        slug = _slugify_name(name)
        desc = str(description or "").strip()
        body = str(instructions or "").strip()
        if not slug:
            raise RpcError("Give this skill a name (letters, digits, hyphens).")
        if not desc:
            raise RpcError("Add a short one-line description so the agent knows when to use this skill.")
        if not body:
            raise RpcError("Add instructions for the skill.")
        created = SK.compose(slug, desc, body, overwrite=bool(overwrite))
        if enable:
            SK.toggle(created.id, True)
        enabled_paths = {x.path for x in SK.selected()}
        return {
            "skill": _serialize_skill(created, enabled_paths),
            "library_dir": str(SK.library()),
        }
    return _wrap(_run)
