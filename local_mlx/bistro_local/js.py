"""The JavaScript toolbox: one folder of npm packages the app owns, and a runtime to run scripts against it.

The folder is `~/.bistro_local/js` (`$BISTRO_JS_DIR`), outside the Python environment, so adding or removing a package
never touches a Python dependency. `run()` starts the script as its own process with JSON on stdin and JSON on stdout.
Nothing here imports a heavy library."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

from . import paths

DIR = Path(os.environ.get("BISTRO_JS_DIR") or paths.SETTINGS_DIR / "js")
_RT: dict = {}


def _candidates(name: str) -> list[str]:
    home = Path.home()
    out = [shutil.which(name) or ""]
    if name in ("node", "npm"):   # a GUI app does not inherit the shell's PATH: look where node managers put it
        nvm = sorted((home / ".nvm" / "versions" / "node").glob("v*"),
                     key=lambda p: [int(x) for x in p.name[1:].split(".") if x.isdigit()], reverse=True)
        out += [str(p / "bin" / name) for p in nvm]
        out += [str(home / ".volta" / "bin" / name), f"/opt/homebrew/bin/{name}", f"/usr/local/bin/{name}"]
    if name == "bun":
        out += [str(home / ".bun" / "bin" / "bun"), "/opt/homebrew/bin/bun"]
    return [p for p in out if p and os.access(p, os.X_OK)]


def runtime() -> dict:
    """{"kind": "node" | "bun" | "", "path", "installer": [argv…]}: node (20 or newer) first, then bun."""
    if _RT:
        return _RT
    for node in _candidates("node"):
        try:
            v = subprocess.run([node, "--version"], capture_output=True, text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            continue
        if v.startswith("v") and int(v[1:].split(".")[0]) >= 20:
            npm = Path(node).with_name("npm")
            bun = _candidates("bun")
            inst = [str(npm)] if npm.exists() else ([bun[0]] if bun else [])
            _RT.update(kind="node", path=node, version=v[1:], installer=inst)
            return _RT
    bun = _candidates("bun")
    if bun:
        _RT.update(kind="bun", path=bun[0], version="", installer=[bun[0]])
    else:
        _RT.update(kind="", path="", version="", installer=[])
    return _RT


def _env() -> dict:
    rt = runtime()
    env = dict(os.environ)
    if rt["path"]:   # npm's own scripts call `node`
        env["PATH"] = os.pathsep.join([str(Path(rt["path"]).parent), env.get("PATH", "")])
    return env


def installed(pkg: str) -> str | None:
    try:
        return json.loads((DIR / "node_modules" / pkg / "package.json").read_text())["version"]
    except (OSError, ValueError, KeyError):
        return None


def packages() -> dict[str, str]:
    """The packages asked for by name (not their dependencies), with installed versions."""
    try:
        deps = json.loads((DIR / "package.json").read_text()).get("dependencies", {})
    except (OSError, ValueError):
        return {}
    return {k: installed(k) or "" for k in deps}


def add(pkg: str, version: str = "") -> str:
    """Install `pkg` into the toolbox; returns the installed version. Install scripts of packages are not run."""
    rt = runtime()
    if not rt["installer"]:
        raise RuntimeError("No JavaScript runtime found (Node 20 or newer, or Bun).")
    DIR.mkdir(parents=True, exist_ok=True)
    if not (DIR / "package.json").exists():
        (DIR / "package.json").write_text('{"name":"bistro-js-toolbox","private":true,"type":"module"}\n')
    spec = f"{pkg}@{version}" if version else pkg
    tool = rt["installer"][0]
    args = ([tool, "install", "--no-audit", "--no-fund", "--omit=dev", "--ignore-scripts", spec] if tool.endswith("npm")
            else [tool, "add", "--ignore-scripts", spec])
    r = subprocess.run(args, cwd=DIR, env=_env(), capture_output=True, text=True, timeout=600)
    if r.returncode:
        raise RuntimeError((r.stderr or r.stdout).strip()[-400:])
    paths.clean_appledouble(DIR) if hasattr(paths, "clean_appledouble") else None
    return installed(pkg) or ""


def remove(pkg: str) -> None:
    rt = runtime()
    if rt["installer"] and (DIR / "package.json").exists():
        tool = rt["installer"][0]
        subprocess.run([tool, "uninstall" if tool.endswith("npm") else "remove", pkg], cwd=DIR, env=_env(),
                       capture_output=True, text=True, timeout=300)


def size() -> int:
    """Allocated bytes of the toolbox."""
    total = 0
    for root, _, files in os.walk(DIR):
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_blocks * 512
            except OSError:
                pass
    return total


def run(script: str | Path, payload: dict, timeout: float = 120.0) -> dict:
    """Run a module script with the toolbox folder as its first argument; JSON in on stdin, JSON out on stdout."""
    rt = runtime()
    if not rt["path"]:
        raise RuntimeError("No JavaScript runtime found (Node 20 or newer, or Bun).")
    r = subprocess.run([rt["path"], str(script), str(DIR)], input=json.dumps(payload), capture_output=True, text=True,
                       timeout=timeout, env=_env())
    if r.returncode:
        raise RuntimeError((r.stderr.strip().splitlines() or ["the script failed"])[-1][:400])
    return json.loads(r.stdout)
