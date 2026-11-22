"""Agent Skills discovery, selection and composition, without copying installed skill libraries.

Discovery reads metadata only. Selected SKILL.md bodies join the chat's system instructions; resources are read
on demand. Script execution is an explicit UI action or a separately enabled selected-skill tool.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

from . import paths, statefiles
from .extensions import REGISTRY, Tool, function

MAX_TEXT = 1 << 20
NAME = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
SCRIPT_SUFFIXES = frozenset({".py", ".sh", ".bash", ".js", ".mjs"})
_SKILL_SUBDIRS = (
    ".agents/skills", ".claude/skills", ".codex/skills", ".cursor/skills",
    ".gemini/skills", ".continue/skills", ".github/skills", ".kiro/skills",
    ".roo/skills", ".windsurf/skills", ".opencode/skills", ".config/opencode/skills",
)


def state_path() -> Path:
    return paths.SETTINGS_DIR / "skills.json"


def library() -> Path:
    return Path(paths.settings().get("skills_dir") or paths.SETTINGS_DIR / "skills").expanduser()


def bundled_dir() -> Path:
    return (Path(__file__).resolve().parent / "skills_bundled").resolve()


def _attached_project_folders() -> list[Path]:
    """Collect attached project / Course and saved-agent workspace folders (host-safe)."""
    out: list[Path] = []
    try:
        from . import projects
        for entry in projects.entries():
            folder = entry.get("folder")
            if folder:
                p = Path(folder).expanduser()
                if p.is_dir():
                    out.append(p)
    except Exception:
        pass
    try:
        from .lean import agents as _agents
        for ag in _agents.list_agents():
            for folder in ag.get("folders") or []:
                if folder:
                    p = Path(folder).expanduser()
                    if p.is_dir():
                        out.append(p)
    except Exception:
        pass
    return list(dict.fromkeys(p.resolve() for p in out))


def roots(home: Path | None = None, project: Path | None = None) -> list[Path]:
    home, project = home or Path.home(), project or Path.cwd()
    out = [library(), bundled_dir()]
    # Shared standard plus established harness-specific installations; project and global scopes.
    for base in (home, project):
        out += [base / p for p in _SKILL_SUBDIRS]
    # Attached projects (Courses and saved agent workspaces): scan standard skill folders + <project>/skills.
    for proj in _attached_project_folders():
        out.append(proj / "skills")
        out += [proj / p for p in (".agents/skills", ".claude/skills", ".codex/skills", ".gemini/skills")]
    out += [home / ".claude/plugins/cache", home / ".codex/plugins/cache",
            home / ".local/share/opencode/skills"]
    out += [Path(p).expanduser() for p in statefiles.read(state_path()).get("roots", [])]
    return list(dict.fromkeys(p.resolve() for p in out))


def _shorten_home(p: Path) -> str:
    try:
        return "~/" + str(p.resolve().relative_to(Path.home().resolve()))
    except Exception:
        return str(p)


def location_label(skill_path: str | Path) -> str:
    """Human-readable label describing where a skill lives (Bundled, Personal, Project, or Installed)."""
    p = Path(skill_path).resolve()
    parent = p.parent
    try:
        if p.is_relative_to(bundled_dir()):
            return "Bundled"
    except Exception:
        pass
    try:
        if p.is_relative_to(library().resolve()):
            return "Personal"
    except Exception:
        pass
    for proj in _attached_project_folders():
        try:
            rp = Path(proj).resolve()
            if p.is_relative_to(rp):
                return f"Project · {rp.name}"
        except Exception:
            continue
    return _shorten_home(parent.parent if parent.parent != parent else parent)


@dataclass
class Skill:
    id: str
    name: str
    description: str
    path: str
    metadata: dict
    error: str = ""


def inspect(path: str | Path) -> Skill:
    p = Path(path).expanduser()
    p = (p / "SKILL.md" if p.is_dir() else p).resolve()
    if p.name != "SKILL.md":
        raise ValueError("Select a SKILL.md file or its folder")
    if p.stat().st_size > MAX_TEXT:
        raise ValueError("SKILL.md exceeds 1 MiB; move supporting material to resource files")
    text = p.read_text(encoding="utf-8")
    m = re.match(r"\A---\s*\n(.*?)\n---(?:\s*\n|$)", text, re.S)
    meta = yaml.safe_load(m[1]) if m else {}
    if not isinstance(meta, dict):
        raise ValueError("Skill frontmatter must be a YAML mapping")
    name, desc = str(meta.get("name") or p.parent.name), str(meta.get("description") or "")
    errors = []
    if not m:
        errors.append("missing YAML frontmatter")
    if len(name) > 64 or not NAME.fullmatch(name):
        errors.append("name needs lowercase letters, digits and single hyphens, at most 64 characters")
    if not desc or len(desc) > 1024:
        errors.append("description must contain 1–1024 characters")
    return Skill(hashlib.sha256(str(p).encode()).hexdigest()[:16], name, desc, str(p), meta, "; ".join(errors))


def discover(search_roots: list[Path] | None = None) -> list[Skill]:
    found = {}
    config = statefiles.read(state_path())
    for root in search_roots if search_roots is not None else roots():
        root = Path(root).expanduser()
        try:
            is_f = root.is_file()
        except OSError:
            continue
        if is_f:
            files = [root]
        else:
            files = []
            try:
                for folder, dirs, names in os.walk(root, followlinks=False):
                    dirs[:] = [d for d in dirs if d not in (".git", ".venv", "node_modules", "__pycache__")]
                    if "SKILL.md" in names:
                        files.append(Path(folder) / "SKILL.md")
            except OSError:
                continue
        for p in files:
            try:
                s = inspect(p)
                found[s.id] = s
            except (OSError, ValueError, yaml.YAMLError):
                continue
    # Explicitly selected folders may be outside the search roots.
    for p in config.get("selected", []):
        try:
            s = inspect(p)
            found[s.id] = s
        except (OSError, ValueError, yaml.YAMLError):
            pass
    return sorted(found.values(), key=lambda s: (s.name, s.path))


def scripts_allowed() -> bool:
    return bool(statefiles.read(state_path()).get("scripts", False))


def set_scripts(allow: bool) -> bool:
    val = bool(allow)
    statefiles.update(state_path(), lambda c: {**c, "scripts": val})
    install_tools()
    return val


def toggle(skill_id_or_path: str, enabled: bool) -> list[Skill]:
    """Immediately enable or disable a single skill in skills.json and refresh extensions.REGISTRY."""
    target = find_skill(skill_id_or_path)
    if enabled and target.error:
        raise ValueError(f"Cannot enable invalid skill '{target.name}': {target.error}")
    current = [s.path for s in selected()]
    if enabled:
        if target.path not in current:
            current.append(target.path)
    else:
        current = [p for p in current if p != target.path]
    statefiles.update(state_path(), lambda c: {**c, "selected": current})
    install_tools()
    return selected()


def select(selected: list[str], scripts: bool = False) -> list[Skill]:
    chosen = [inspect(p) for p in selected]
    statefiles.update(state_path(), lambda c: {**c, "selected": [s.path for s in chosen], "scripts": bool(scripts)})
    install_tools()
    return chosen


def selected() -> list[Skill]:
    out = []
    for p in statefiles.read(state_path()).get("selected", []):
        try:
            out.append(inspect(p))
        except (OSError, ValueError, yaml.YAMLError):
            continue
    return out


def find_skill(sid: str, search_roots: list[Path] | None = None) -> Skill:
    """Locate any discovered (or explicit path) skill by id, name, or path for inspection/toggling."""
    for s in selected():
        if sid in (s.id, s.path, s.name):
            return s
    for s in discover(search_roots):
        if sid in (s.id, s.path, s.name):
            return s
    p = Path(sid).expanduser()
    if p.exists():
        return inspect(p)
    raise ValueError(f"Skill not found: {sid}")


def instructions() -> str:
    chunks = []
    for s in selected():
        chunks.append(f"<skill name={s.name!r} id={s.id!r} directory={str(Path(s.path).parent)!r}>\n"
                      + Path(s.path).read_text(encoding="utf-8") + "\n</skill>")
    return "\n\n".join(chunks)


def catalog_prompt() -> str:
    """Compact context block listing enabled skills (names + descriptions) with on-demand read guidance."""
    have = [s for s in selected() if not s.error]
    if not have:
        return ""
    lines = [
        "Available skills (call `read_skill` with the skill name to load full instructions before using one):",
    ]
    for s in have:
        lines.append(f"- {s.name}: {s.description}")
    return "\n".join(lines)


def _skill(sid: str) -> Skill:
    for s in selected():
        if sid in (s.id, s.name, s.path):
            return s
    raise ValueError("Skill is not enabled")


def _resource_in(skill: Skill, relative: str) -> Path:
    root = Path(skill.path).parent.resolve()
    p = (root / relative).resolve()
    if not p.is_relative_to(root) or not p.is_file():
        raise ValueError("Resource must be a file inside the skill folder")
    return p


def _resource(sid: str, relative: str) -> Path:
    return _resource_in(_skill(sid), relative)


def list_files(skill: Skill) -> list[dict]:
    root = Path(skill.path).parent
    out = []
    for folder, dirs, names in os.walk(root, followlinks=False):
        dirs[:] = [d for d in dirs if d not in (".git", ".venv", "node_modules", "__pycache__")]
        for n in names:
            p = Path(folder) / n
            if p.resolve().is_relative_to(root.resolve()):
                rel = str(p.relative_to(root))
                out.append({
                    "path": rel,
                    "bytes": p.stat().st_size,
                    "is_script": p.suffix.lower() in SCRIPT_SUFFIXES,
                })
    return sorted(out, key=lambda x: x["path"])


def resources(sid: str) -> list[dict]:
    return [{"path": x["path"], "bytes": x["bytes"]} for x in list_files(_skill(sid))]


def read_skill(sid: str) -> str:
    """Read an enabled skill's full SKILL.md instructions and list its supporting files on demand."""
    s = _skill(sid)
    text = Path(s.path).read_text(encoding="utf-8")
    files = [f for f in list_files(s) if f["path"] != "SKILL.md"]
    out = [f"<skill name={s.name!r} id={s.id!r} directory={str(Path(s.path).parent)!r}>", text.rstrip(), "</skill>"]
    if files:
        out.append("Supporting files (use `skill_resource` to read"
                   + (", or `skill_script` to run scripts" if scripts_allowed() else "") + "):")
        for f in files:
            kind = " [script]" if f["is_script"] else ""
            out.append(f"- {f['path']} ({f['bytes']} B){kind}")
    return "\n".join(out)


def read_resource(sid: str, relative: str) -> str:
    p = _resource(sid, relative)
    if p.stat().st_size > MAX_TEXT:
        raise ValueError("Resource exceeds 1 MiB; inspect it in a script")
    return p.read_text(encoding="utf-8")


def read_any_resource(sid: str, relative: str, search_roots: list[Path] | None = None) -> str:
    """Read a resource inside any discovered skill (for UI inspection before enabling)."""
    s = find_skill(sid, search_roots=search_roots)
    p = _resource_in(s, relative)
    if p.stat().st_size > MAX_TEXT:
        raise ValueError("Resource exceeds 1 MiB; inspect it in a script")
    return p.read_text(encoding="utf-8")


def run_script_for_skill(skill: Skill, relative: str, arguments: list[str] | None = None, timeout: float = 60) -> dict:
    p = _resource_in(skill, relative)
    runners = {".py": [sys.executable], ".sh": ["/bin/sh"], ".bash": ["/bin/bash"], ".js": ["node"],
               ".mjs": ["node"]}
    runner = runners.get(p.suffix.lower())
    if runner is None or shutil.which(runner[0]) is None:
        raise ValueError(f"No script runner for {p.suffix}")
    args = arguments or []
    if not all(isinstance(a, str) for a in args):
        raise ValueError("Script arguments must be a list of strings")
    proc = subprocess.Popen([*runner, str(p), *args], cwd=Path(skill.path).parent,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
    data, count = bytearray(), [0]
    def drain():
        with proc.stdout:
            while block := proc.stdout.read(8192):
                count[0] += len(block)
                data.extend(block[:max(0, 65536 - len(data))])
    reader = threading.Thread(target=drain, daemon=True, name="bistro-skill-output")
    reader.start()
    timed_out = False
    try:
        proc.wait(timeout=max(1, min(float(timeout), 600)))
    except subprocess.TimeoutExpired:
        timed_out = True
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    reader.join(timeout=2)
    return {"exit_code": proc.returncode, "timeout": timed_out, "output": data.decode("utf-8", "replace"),
            "truncated": count[0] > 65536}


def run_script(sid: str, relative: str, arguments: list[str] | None = None, timeout: float = 60) -> dict:
    return run_script_for_skill(_skill(sid), relative, arguments=arguments, timeout=timeout)


def compose(name: str, description: str, body: str, extras: dict[str, str] | None = None,
            overwrite: bool = False) -> Skill:
    if len(name) > 64 or not NAME.fullmatch(name) or not description or len(description) > 1024:
        raise ValueError("Use a lowercase hyphenated name (1–64 characters) and description (1–1024)")
    root = library().resolve() / name
    target = root / "SKILL.md"
    if target.exists() and not overwrite:
        raise FileExistsError("Skill already exists; choose Save Revision to update it")
    files = {"SKILL.md": "---\n" + yaml.safe_dump({"name": name, "description": description}, sort_keys=False)
             + "---\n\n" + body.rstrip() + "\n", **(extras or {})}
    for rel in files:
        if rel != "SKILL.md" and (Path(rel).is_absolute() or not (root / rel).resolve().is_relative_to(root)):
            raise ValueError("Extra files must stay inside the skill folder")
        if rel == "SKILL.md" and extras and rel in extras:
            raise ValueError("SKILL.md is composed from the name, description and body")
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists():
            # One compact recovery revision for this file, never a copy of the skill library.
            p.with_name(p.name + ".previous").write_bytes(p.read_bytes())
        p.write_text(text, encoding="utf-8")
    return inspect(target)


def install_tools() -> None:
    have = [s for s in selected() if not s.error]
    tools = []
    if have:
        # Accept either human-readable skill name or stable hex id so small models can call tools reliably.
        choices = list(dict.fromkeys([*(s.name for s in have), *(s.id for s in have)]))
        ids = {"type": "string", "enum": choices}
        listing = "\n".join(f"- {s.name} ({s.id}): {s.description}" for s in have)
        read_schema = function(
            "read_skill",
            "Read the full SKILL.md instructions and file list for an enabled skill on demand.\n" + listing,
            {"skill": ids},
            ("skill",),
        )
        tools.append(Tool(read_schema, lambda a: read_skill(a["skill"]), "skills"))
        res_schema = function(
            "skill_resource",
            "Read an on-demand supporting file from an enabled skill.\n" + listing,
            {"skill": ids, "path": {"type": "string"}},
            ("skill", "path"),
        )
        tools.append(Tool(res_schema, lambda a: read_resource(a["skill"], a["path"]), "skills"))
        if scripts_allowed():
            scr_schema = function(
                "skill_script",
                "Run a script bundled with an enabled skill; argv is passed literally.",
                {"skill": ids, "path": {"type": "string"},
                 "arguments": {"type": "array", "items": {"type": "string"}}},
                ("skill", "path"),
            )
            tools.append(Tool(scr_schema, lambda a: run_script(a["skill"], a["path"], a.get("arguments")), "skills"))
    REGISTRY.replace("skills", tools)
