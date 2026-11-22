"""Reproducible runtime/framework/application layers, with streamed in-app build/update output."""
from __future__ import annotations

import importlib.metadata
import json
import os
import signal
import shutil
import subprocess
import sys
import time
from pathlib import Path


def root() -> Path:
    from bistro_local import paths
    return Path(os.environ.get("BISTRO_LAYER_WORK") or paths.settings().get("layer_work") or paths.SETTINGS_DIR / "layers")


def resource_root() -> Path:
    installed = Path(__file__).parent / "layer_resources"
    return installed if (installed / "venvstacks.toml").is_file() else Path(__file__).parent.parent / "packaging"


def specification(destination: Path, ui=False, latest=False, updates=None) -> Path:
    import tomlkit
    import bistro
    import bistro_local
    destination = destination.expanduser().resolve()
    template = tomlkit.parse((resource_root() / "venvstacks.toml").read_text())
    stage = destination.parent / "_sources/bistro_local"
    if stage.exists():
        _remove_tree(stage)   # owned source staging only; remove modules deleted since the previous build
    shutil.copytree(Path(bistro_local.__file__).parent, stage, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "._*", ".DS_Store", "layer_resources"))
    layer_source = stage / "layer_resources"
    layer_source.mkdir(exist_ok=True)
    for item in resource_root().iterdir():
        if item.is_file() and item.suffix in (".py", ".toml", ".md") and not item.name.endswith(".generated.toml"):
            shutil.copy2(item, layer_source / item.name)
    try:
        requirements = list(importlib.metadata.requires("slm-bistro") or [])
    except importlib.metadata.PackageNotFoundError:
        requirements = json.loads((resource_root() / "project-requirements.json").read_text())
    (layer_source / "project-requirements.json").write_text(json.dumps(requirements, indent=2))
    support = [str(stage), str(Path(bistro.__file__).parent)]
    app = template["applications"][0]
    app["launch_module"], app["support_modules"] = str(resource_root() / "native_entry.py"), support
    if latest:
        from urllib.request import urlopen
        with urlopen("https://pypi.org/pypi/mlx-vlm/json", timeout=20) as response:
            version = json.load(response)["info"]["version"]
        app["requirements"] = [f"mlx-vlm=={version}" if r.startswith("mlx-vlm") else r for r in app["requirements"]]
    if ui:
        entry = tomlkit.table()
        entry.update(name="ui", frameworks=["compute"], launch_module=str(resource_root() / "ui_entry.py"), support_modules=support,
                     platforms=["macosx_arm64"])
        entry["requirements"] = requirements + ["pydantic<=2.12.3", "huggingface_hub<2"]
        entry["dynlib_exclude"] = list(app["dynlib_exclude"]) + ["cv2/.dylibs/libjpeg*"]
        assets = Path(bistro.__file__).parent.parent / "assets"
        if assets.is_dir():
            entry["support_modules"] = support + [str(assets)]
        template["applications"].append(entry)
    if updates:
        import re
        # Overrides are exact versions chosen by the update preview. Shared packages change once, in compute;
        # UI-only bounds (notably Pydantic) stay in the UI application rather than leaking into native models.
        normalized = {re.sub(r"[-_.]+", "-", k).lower(): v for k, v in updates.items()}
        for section in ("frameworks", "applications"):
            for layer in template.get(section, []):
                requirements = []
                for requirement in layer["requirements"]:
                    name = re.split(r"[<>=!~\[; ]", requirement)[0]
                    key = re.sub(r"[-_.]+", "-", name).lower()
                    version = normalized.get(key)
                    if version and not (layer["name"] == "ui" and key == "mlx-vlm"):
                        marker = ";" + requirement.split(";", 1)[1] if ";" in requirement else ""
                        requirement = f"{name}=={version}{marker}"
                    requirements.append(requirement)
                layer["requirements"] = requirements
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(tomlkit.dumps(template))
    return destination


def _postinstall(folder):
    # venvstacks explicitly supports postinstall with an unrelated interpreter, including after relocation.
    layers = [folder / "cpython-3.12", folder / "framework-compute"] + sorted(folder.glob("app-*"))
    from .layer_builder import postinstall
    for layer in layers:
        postinstall(layer / "postinstall.py")


def _verify(folder):
    from .native import Worker
    python = folder / "app-native/bin/python"
    worker = Worker([str(python), "-m", "bistro_local.native_worker"], source_mode=False)
    try:
        return worker.call("versions")
    finally:
        worker.close()


def _detach_sources(folder):
    # Local exports share unchanged files via hardlinks. Source syncing uses in-place writes, so detach only
    # these small support modules before a build can touch them; a running old UI keeps its exact code.
    import uuid
    for site in (folder / "_build").glob("app-*/lib/python*/site-packages"):
        for name in ("bistro", "bistro_local", "assets"):
            module = site / name
            if not module.is_dir():
                continue
            for file in module.rglob("*"):
                if file.is_file() and not file.is_symlink() and file.stat().st_nlink > 1:
                    temp = file.with_name(".detach-" + uuid.uuid4().hex)
                    shutil.copy2(file, temp)
                    temp.replace(file)


def _promote(staged, destination):
    previous = destination.with_name("_export_previous")
    if previous.exists():
        raise ValueError(f"An earlier interrupted layer update needs recovery: {previous}")
    had_previous = destination.exists()
    if had_previous:
        destination.rename(previous)
    try:
        staged.rename(destination)
        _postinstall(destination)
        versions = _verify(destination)
    except Exception:
        if destination.exists():
            shutil.rmtree(destination)
        if had_previous:
            previous.rename(destination)
        raise
    if had_previous:
        _remove_tree(previous)
    return versions


def _remove_tree(folder):
    import errno
    # Finder can recreate .DS_Store between readdir and rmdir. Retry only that race in owned staging trees.
    for attempt in range(6):
        try:
            shutil.rmtree(folder)
            return
        except FileNotFoundError:
            return
        except OSError as error:
            if error.errno not in (errno.ENOTEMPTY, errno.EEXIST) or attempt == 5:
                raise
            time.sleep(0.05 * (attempt + 1))


def build(ui=False, latest=False, work: str = "", updates=None, lock_only=False, activate=True):
    """Build and export separate layers; no model weights are fetched. Official venvstacks supplies lock hashes."""
    from bistro_local import native
    if not (Path(sys.prefix) / "pyvenv.cfg").is_file():
        if os.environ.get("BISTRO_LAYER_ROOT"):
            from .runtime_updates import update
            yield from update(list(updates or {}) or (["mlx-vlm"] if latest else []), preview=lock_only, work=work)
            return
        raise ValueError("Build/update layers from Bistro's dedicated environment")
    try:
        import venvstacks  # noqa: F401
    except ImportError:
        raise ValueError("Install the packaging extra in the app environment: pip install 'slm-bistro[packaging]'") from None
    native.unload()
    folder = (Path(work) if work else root()).expanduser().resolve()
    ui = ui or (folder / "_export/app-ui").is_dir()   # native-only updates must retain an existing UI application
    _detach_sources(folder)
    spec = specification(folder / "venvstacks.generated.toml", ui, latest, updates)
    command = [sys.executable, "-m", "bistro_local.layer_builder"]
    include = ["--include", "app-native", "--include-dependencies"]
    if ui:
        include += ["--include", "app-ui"]
    staged = folder / "_export_next"
    if staged.exists():
        _remove_tree(staged)   # owned incomplete staging, never the selected export
    commands = [command + ["build", str(spec), *include, "--lock-if-needed"],
                command + ["local-export", str(spec), "--output-dir", str(staged), "--include", "app-native", "--publish-dependencies"] +
                (["--include", "app-ui"] if ui else [])]
    if lock_only:
        commands = [command + ["lock", str(spec), *include, "--if-needed"]]
    if latest:
        commands[0] += ["--reset-lock", "app-native"]
    env = dict(os.environ, UV_NO_CACHE="1", PIP_NO_CACHE_DIR="1", PYTHONDONTWRITEBYTECODE="1")
    for args in commands:
        if "local-export" in args:
            # The exporter hardlinks unchanged libraries on APFS. Removing disposable bytecode avoids retaining
            # three compiled copies while keeping the previous working application available for rollback.
            for tree in (folder / "_build", folder / "_export"):
                if tree.is_dir():
                    for cache in tree.rglob("__pycache__"):
                        if cache.is_dir() and not cache.is_symlink():
                            shutil.rmtree(cache)
        yield "$ " + " ".join(args)
        process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
                                   start_new_session=os.name != "nt")
        try:
            for line in process.stdout:
                yield line.rstrip()
            if process.wait() != 0:
                raise RuntimeError("Layer operation failed; the previous export remains selected")
        finally:
            if process.poll() is None:
                if os.name != "nt":
                    os.killpg(process.pid, signal.SIGTERM)
                else:
                    process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    if os.name != "nt":
                        os.killpg(process.pid, signal.SIGKILL)
                    else:
                        process.kill()
                    process.wait(timeout=5)
            process.stdout.close()
    if lock_only:
        yield "Dependency locks verified; no application libraries were installed."
        return
    python = staged / "app-native/bin/python"
    if not python.is_file() or not (python.parent.parent / "pyvenv.cfg").is_file():
        raise RuntimeError("Native application layer did not export a venv interpreter")
    _verify(staged)
    versions = _promote(staged, folder / "_export")
    python = folder / "_export/app-native/bin/python"
    from bistro_local import paths
    if activate:
        paths.save_settings(native_python=str(python), layer_work=str(folder))
    yield "Native layer verified: " + json.dumps(versions) + " · " + str(python)


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", default="", help="Internal build/export folder; no dependency cache is retained")
    parser.add_argument("--ui", action="store_true", help="Also build the portable UI using the same compute framework")
    parser.add_argument("--latest", action="store_true", help="Resolve the newest native VLM release and refresh its lock")
    parser.add_argument("--updates", default="{}", help="Exact package version overrides as JSON")
    parser.add_argument("--lock-only", action="store_true", help="Resolve/hash dependencies without installing applications")
    parser.add_argument("--no-activate", action="store_true", help="Leave selection to the parent transaction")
    args = parser.parse_args(argv)
    for line in build(args.ui, args.latest, args.work, json.loads(args.updates), args.lock_only, not args.no_activate):
        print(line, flush=True)


if __name__ == "__main__":
    main()
