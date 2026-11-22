"""Transactional updates outside a signed app bundle, using a private venvstacks build environment.

The current app and libraries stay available until the replacement environment has been verified. Only an
atomic selection file changes at activation. No installer ever targets a signed layer or the system interpreter.
"""
from __future__ import annotations

import importlib.metadata as md
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import threading

from . import paths, statefiles

LOCK = threading.Lock()


def local_policy():
    """Configure the existing updater for the unified local dependency set."""
    from . import updater
    updater.PACKAGES[:] = [(name, role.replace('MCP/Gradio shared validation', 'schema validation'))
                          for name, role in updater.PACKAGES if name != 'gradio']
    updater.HOLDS[:] = ['huggingface_hub<2', 'pydantic>=2.14,<3', 'xgrammar<0.3', 'websockets>=14,<17']


def canonical(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def selection_file():
    return paths.SETTINGS_DIR / "runtime-selection.json"


def selected():
    value = statefiles.read(selection_file())
    root = Path(value.get("root", ""))
    if value.get("root") and (root / "app-ui/bin/python").is_file():
        return root
    return None


def is_layered():
    return bool(os.environ.get("BISTRO_LAYER_ROOT"))


def _clean_environment():
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", UV_NO_CACHE="1", PIP_NO_CACHE_DIR="1")
    for key in ("PYTHONHOME", "PYTHONPATH", "DYLD_LIBRARY_PATH", "VIRTUAL_ENV"):
        env.pop(key, None)
    return env


def _run(command, env):
    process = subprocess.Popen([str(x) for x in command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, env=env, start_new_session=True)
    try:
        for line in process.stdout:
            yield line.rstrip()
        if process.wait():
            raise RuntimeError(f"Update command failed ({process.returncode}); the current runtime is unchanged")
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        process.stdout.close()


def _builder(folder):
    from .updater import uv_path
    uv = uv_path()
    if not uv:
        raise ValueError("The bundled uv installer is missing; set BISTRO_UV to its executable")
    env = _clean_environment()
    builder = folder / "builder"
    python = builder / "bin/python"
    if not (builder / "pyvenv.cfg").is_file():
        yield from _run([uv, "venv", "--python", sys.executable, builder], env)
    if not (builder / "pyvenv.cfg").is_file():
        raise ValueError("Update builder did not create a dedicated virtual environment")
    marker = builder / ".bistro-build-tools-v1"
    if not marker.is_file():
        # Check immediately before every install. This is the only install outside the generated stack.
        if not (builder / "pyvenv.cfg").is_file():
            raise ValueError("Update builder is not a virtual environment")
        yield from _run([uv, "pip", "install", "--python", python, "--no-cache", "venvstacks>=0.7,<0.8",
                        "tomlkit>=0.13"], env)
        marker.write_text("venvstacks>=0.7,<0.8\n")
    return python


def _source(folder):
    import bistro
    from .layers import resource_root
    target = folder / "source"
    target.mkdir(parents=True, exist_ok=True)
    for name, src in (("bistro_local", Path(__file__).parent), ("bistro", Path(bistro.__file__).parent)):
        dst = target / name
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "._*", "layer_resources", "r1_evidence"))
    resources = target / "bistro_local/layer_resources"
    shutil.copytree(resource_root(), resources, ignore=shutil.ignore_patterns("_*", "requirements", "*.generated.toml"))
    manifest = resources / "project-requirements.json"
    if not manifest.is_file():
        manifest.write_text(json.dumps(md.requires("slm-bistro") or []))
    assets = Path(bistro.__file__).parent.parent / "assets"
    if assets.is_dir() and not (target / "assets").exists():
        shutil.copytree(assets, target / "assets")
    return target


def _installed_versions(root, application):
    sites = [p for layer in (f"app-{application}", "framework-compute")
             for p in (root / layer).glob("lib/python*/site-packages")]
    # The application layer takes precedence over its shared compute layer.
    values = {}
    for site in sites:
        for dist in md.distributions(path=[str(site)]):
            if dist.metadata["Name"]:
                values.setdefault(canonical(dist.metadata["Name"]), dist.version)
    return values


def _versions(pkgs, current):
    from .updater import _latest, PACKAGES
    allowed = {canonical(name) for name, _ in PACKAGES}
    selected = {canonical(p) for p in pkgs}
    if selected - allowed:
        raise ValueError("Unknown update packages: " + ", ".join(sorted(selected - allowed)))
    # Keep every shared top-level package at its current version unless explicitly selected.
    import tomllib
    from .layers import resource_root
    spec = tomllib.loads((resource_root() / "venvstacks.toml").read_text())
    installed = _installed_versions(current, "ui")
    pins = {}
    for framework in spec["frameworks"]:
        for req in framework["requirements"]:
            name = canonical(re.split(r"[<>=!~\[; ]", req)[0])
            if installed.get(name):
                pins[name] = installed[name]
    for name in selected:
        newest, compatible = _latest(name)
        if not compatible:
            raise ValueError(f"Could not resolve a compatible release of {name}; current runtime is unchanged")
        pins[name] = compatible
    return pins


def _activate(root):
    from .lean.build_runtime import verify as _verify
    from .layer_environment import environment
    root = Path(root).absolute()
    versions = _verify(root)
    python = root / "app-ui/bin/python"
    env, layered = environment(python, _clean_environment())
    if not layered:
        raise ValueError("Replacement UI has no relative layer metadata")
    subprocess.run([str(python), "-S", "-P", "-c",
                    "import importlib.metadata as m; "
                    "assert not any(d.metadata['Name'].lower() in ('gradio','gradio-client') for d in m.distributions()); "
                    "import bistro_local.app, bistro.trainer; "
                    "demo = bistro_local.app.create_demo(); "
                    "assert len(demo.fns) >= 400"], env=env, check=True,
                   stdout=subprocess.DEVNULL, timeout=120)
    old = statefiles.read(selection_file())
    previous = old.get("root") or os.environ.get("BISTRO_LAYER_ROOT")
    statefiles.write(selection_file(), {"root": str(root), "previous": previous,
                                       "bundled": old.get("bundled") or os.environ.get("BISTRO_LAYER_ROOT"),
                                       "native": versions})
    return versions


def rollback():
    """Revalidate and select the previous complete stack; restarting is a separate user action."""
    if not LOCK.acquire(blocking=False):
        raise ValueError("Wait for the running update to finish before rolling back")
    try:
        old = statefiles.read(selection_file())
        previous = old.get("previous") or old.get("bundled")
        if not previous or previous == old.get("root"):
            return "No previous library update is available."
        root = Path(previous)
        if not (root / "app-ui/bin/python").is_file():
            raise ValueError("The previous stack is missing; the current selection was kept")
        from .native import unload
        unload()
        _activate(root)
        return "Previous environment verified and selected. Restart App to use it."
    finally:
        LOCK.release()


def update(pkgs, preview=False, work=""):
    """Stream a resolver preview or a build. A failed/cancelled operation never switches runtime selection."""
    if not LOCK.acquire(blocking=False):
        raise ValueError("A runtime update is already running")
    try:
        current = Path(os.environ["BISTRO_LAYER_ROOT"])
        pending = selected()
        if pending is not None and pending.resolve() != current.resolve():
            raise ValueError("Restart App to use the verified library update before building another one")
        base = Path(work).expanduser() if work else paths.SETTINGS_DIR / "runtime-updates"
        base = base.absolute()
        if base == current or base.is_relative_to(current):
            raise ValueError("Choose an update folder outside the running/signed layers")
        base.mkdir(parents=True, exist_ok=True)
        versions = _versions(pkgs, current)
        yield "Shared/application versions: " + json.dumps(versions, sort_keys=True)
        builder = yield from _builder(base)
        source = _source(base)
        # Keep one inactive build separate from the selected export. Never rewrite imported Python modules.
        name = "slot-b" if "slot-a" in current.parts else "slot-a"
        stage = base / name
        stage.mkdir(exist_ok=True)
        if not (stage / "_build").exists():
            target = stage / "_build"
            if sys.platform == "darwin":
                result = subprocess.run(["/bin/cp", "-cR", str(current), str(target)], capture_output=True)
                if result.returncode:
                    if target.exists():
                        shutil.rmtree(target)
                    shutil.copytree(current, target, symlinks=True)
            else:
                shutil.copytree(current, target, symlinks=True)
        env = _clean_environment()
        env["PYTHONPATH"] = str(source)
        command = [builder, "-m", "bistro_local.lean.build_runtime", "--ui", "--work", stage,
                   "--updates", json.dumps(versions), "--no-activate"]
        if preview:
            command.append("--lock-only")
        yield from _run(command, env)
        if preview:
            yield "Preview only: locks resolved outside the app; no runtime selected or application libraries installed."
        else:
            from .native import unload
            unload()
            values = _activate(stage / "_export_next")
            yield "Replacement verified: " + json.dumps(values) + " · Restart App to switch UI/runtime together."
    finally:
        LOCK.release()


def restart_command():
    root = selected()
    if root is None:
        return None
    from .layer_environment import environment
    python = str(root / "app-ui/bin/python")
    env, _ = environment(python)
    # Every worker follows the selected application environment.
    return python, [python, "-S", "-P", "-m", "bistro_local.app"], env
