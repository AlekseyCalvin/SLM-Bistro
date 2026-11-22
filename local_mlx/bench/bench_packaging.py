"""Verify a portable app's CLI, isolated native runtime, optional shell launch and external library updates.

All settings/data/build tools are temporary. --updates rebuilds libraries (no model weights) and verifies rollback.
--launch opens and closes the native window. No browser preview tab is created or left polling a stopped server.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
import urllib.request


def run(app, launch=False, updates=False):
    app = Path(app).resolve()
    cli = app / "Contents/Resources/bin/slm-bistro"
    if not cli.is_file():
        raise ValueError("Build a portable app with --layers and an app-ui export first")
    result = {"app": str(app), "model_downloads": 0}
    with tempfile.TemporaryDirectory(prefix="bistro-package-check-") as tmp:
        tmp = Path(tmp)
        env = dict(os.environ, BISTRO_LOCAL_ROOT=str(tmp / "data"), BISTRO_SETTINGS_DIR=str(tmp / "settings"),
                   BISTRO_FAST_DIR=str(tmp / "fast"), BISTRO_LOG_DIR=str(tmp / "logs"), PYTHONDONTWRITEBYTECODE="1",
                   BISTRO_LAUNCHER_CONFIG=str(tmp / "launcher.json"))
        for key in ("PYTHONHOME", "PYTHONPATH", "BISTRO_NATIVE_PYTHON", "BISTRO_LAYER_ROOT"):
            env.pop(key, None)
        def call(*args, timeout=180):
            p = subprocess.run([str(cli), *args], env=env, cwd=tmp, capture_output=True, text=True, timeout=timeout)
            if p.returncode:
                raise RuntimeError(p.stderr[-6000:] + p.stdout[-1000:])
            return p.stdout
        call("--help")
        runtime = [json.loads(line) for line in call("call", "settings_native_check").splitlines()]
        result["native_check"] = runtime[-1]["data"][0]
        result["rollback_action"] = json.loads(call("actions", "--filter", "settings_runtime_rollback"))[0]["name"]
        if launch:
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            (tmp / "launcher.json").write_text(json.dumps({"port": port}))
            p = subprocess.Popen([str(app / "Contents/MacOS/SLMBistro")], env=env,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            start = time.monotonic()
            try:
                while time.monotonic() - start < 120:
                    if p.poll() is not None:
                        raise RuntimeError("Desktop process exited: " + str(p.returncode))
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{port}/config", timeout=2) as response:
                            config = json.load(response)
                        result["startup_seconds"] = time.monotonic() - start
                        result["tabs"] = [c["props"]["label"] for c in config["components"] if c["type"] == "tabitem"]
                        break
                    except OSError:
                        time.sleep(1)
                else:
                    raise TimeoutError((tmp / "logs/server.log").read_text()[-6000:])
            finally:
                p.terminate()
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill(); p.wait()
                time.sleep(5)  # parent watcher must release the local server before its temp roots disappear
        if updates:
            call("layers", "--ui", "--work", str(tmp / "updates"), timeout=1800)
            selector = tmp / "settings/runtime-selection.json"
            selected = json.loads(selector.read_text())
            assert str(tmp / "updates") in selected["root"]
            call("call", "settings_native_check")
            call("call", "settings_runtime_rollback")
            previous = json.loads(selector.read_text())
            assert previous["root"] == str(app / "Contents/Resources/layers")
            call("call", "settings_runtime_rollback")
            assert json.loads(selector.read_text())["root"] == selected["root"]
            result["external_update_and_rollback"] = True
        subprocess.run(["codesign", "--verify", "--strict", str(app)], check=True)
        result["strict_signature_after_use"] = True
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", default=str(Path(__file__).resolve().parents[1] / "desktop/build-portable/SLM Bistro.app"))
    parser.add_argument("--launch", action="store_true")
    parser.add_argument("--updates", action="store_true")
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    result = run(args.app, args.launch, args.updates)
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
