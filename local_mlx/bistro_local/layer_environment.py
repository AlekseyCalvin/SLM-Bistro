"""Standard-library-only launcher for immutable, relocatable venvstacks layers."""
from __future__ import annotations

import json
import os
from pathlib import Path


def environment(interpreter, base=None):
    env = dict(os.environ if base is None else base)
    layer = Path(interpreter).absolute().parent.parent
    metadata = layer / "share/venv/metadata/venvstacks_layer.json"
    if not metadata.is_file():
        env.pop("PYTHONHOME", None)
        env["PYTHONPATH"] = ""
        return env, False
    config = json.loads(metadata.read_text())
    absolute = lambda path: os.path.abspath(layer / path)
    runtime = Path(absolute(config["base_python"])).parent.parent
    sites = [absolute(config["site_dir"])] + [absolute(p) for p in config.get("pylib_dirs", [])]
    libraries = [str(layer / "share/venv/dynlib")] + [absolute(p) for p in config.get("dynlib_dirs", [])]
    env.update(PYTHONHOME=str(runtime), PYTHONPATH=os.pathsep.join(sites), PYTHONNOUSERSITE="1",
               DYLD_LIBRARY_PATH=os.pathsep.join(libraries), BISTRO_LAYER_ROOT=str(layer.parent),
               PYTHONDONTWRITEBYTECODE="1")
    return env, True


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layer", required=True)
    parser.add_argument("--module", default="bistro_local.cli")
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    layer = Path(args.layer).resolve()
    # Read the same atomic selector as the native shell, without importing Bistro or UI dependencies.
    settings = Path(os.environ.get("BISTRO_SETTINGS_DIR", Path.home() / ".bistro_local"))
    try:
        chosen = Path(json.loads((settings / "runtime-selection.json").read_text())["root"])
        if (chosen / "app-ui/bin/python").is_file():
            layer = chosen / "app-ui"
    except (OSError, ValueError, KeyError, TypeError):
        pass
    python = str(layer / "bin/python")
    env, layered = environment(python)
    rest = args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
    command = [python, *(["-S", "-P"] if layered else []), "-m", args.module, *rest]
    os.execve(python, command, env)


if __name__ == "__main__":
    main()
