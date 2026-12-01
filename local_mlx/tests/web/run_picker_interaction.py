"""Run the model-browser interaction test against an isolated lean server.

The server gets temporary settings, library and work folders (AGENTS.md §3.4), so the test can select and
inspect models without changing the person's own Menu or library. The HF cache is shared read-only use:
the test never confirms a download. Exit code is the test's.

    local_mlx/.venv/bin/python local_mlx/tests/web/run_picker_interaction.py [--port 7884]
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCAL = HERE.parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7884)
    args = ap.parse_args()
    temp = Path(tempfile.mkdtemp(prefix="bistro-picker-", dir="/private/tmp"))
    env = dict(os.environ, PORT=str(args.port), BISTRO_OPEN_BROWSER="0", PYTHONDONTWRITEBYTECODE="1", BISTRO_AGENT="1",
               BISTRO_SETTINGS_DIR=str(temp / "settings"), BISTRO_LOCAL_ROOT=str(temp / "root"),
               BISTRO_WORK_DIR=str(temp / "work"), BISTRO_FAST_DIR=str(temp / "fast"))
    server = subprocess.Popen([str(LOCAL / ".venv/bin/python"), "-B", "-m", "bistro_local.lean.server"], cwd=LOCAL, env=env,
                              stdout=open(temp / "server.log", "w"), stderr=subprocess.STDOUT)
    try:
        url = f"http://localhost:{args.port}/"
        for _ in range(120):
            try:
                urllib.request.urlopen(url, timeout=2)
                break
            except Exception:
                time.sleep(1)
        else:
            print("FAIL server did not start; log:", temp / "server.log")
            return 1
        out = HERE / "picker-shots"
        out.mkdir(exist_ok=True)
        return subprocess.call(["node", str(HERE / "picker_interaction.cjs")], env=dict(os.environ, PICKER_URL=url, PICKER_OUT=str(out)))
    finally:
        server.terminate()
        try:
            server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            server.kill()
        shutil.rmtree(temp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
