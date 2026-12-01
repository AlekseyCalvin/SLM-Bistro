"""Run the Setup interaction matrix against a lean server and cached checkpoints.

    local_mlx/.venv/bin/python local_mlx/tests/web/run_deck_interaction.py [--port 7886]
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

SMOL = "HuggingFaceTB/SmolLM2-135M"
QWEN = "mlx-community/Qwen3-0.6B-4bit"
HERE = Path(__file__).resolve().parent
LOCAL = HERE.parents[1]


def cached_copy(repo: str, folder: Path, hub: Path) -> str:
    repo_path = hub / ("models--" + repo.replace("/", "--"))
    ref = repo_path / "refs/main"
    candidates = [repo_path / "snapshots" / ref.read_text().strip()] if ref.is_file() else []
    candidates.extend(sorted((repo_path / "snapshots").glob("*")))
    for snapshot in candidates:
        if (snapshot / "config.json").is_file() and any(snapshot.glob("*.safetensors")):
            copy = folder / repo.split("/")[-1]
            copy.mkdir(parents=True)
            for file in snapshot.iterdir():
                if file.is_file():
                    (copy / file.name).symlink_to(file.resolve())
            return str(copy)
    return ""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, choices=range(7886, 7890), default=7886)
    parser.add_argument("--qwen-cache", type=Path, help="Use a separate local Hub cache for Qwen")
    args = parser.parse_args()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", args.port))
    with tempfile.TemporaryDirectory(prefix="bistro-deck-", dir="/private/tmp") as folder:
        temp = Path(folder)
        fixtures = temp / "checkpoints"
        hub = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
        smol = cached_copy(SMOL, fixtures, hub)
        if not smol:
            raise RuntimeError(f"Missing cached checkpoint: {SMOL}")
        qwen = cached_copy(QWEN, fixtures, args.qwen_cache or hub)
        if not qwen:
            print(f"No cached {QWEN} weights. Running the MLX cache/draft cases on {SMOL}.", flush=True)
        url = f"http://127.0.0.1:{args.port}"
        env = dict(os.environ, PORT=str(args.port), BISTRO_OPEN_BROWSER="0",
                   BISTRO_SETTINGS_DIR=str(temp / "settings"), BISTRO_LOCAL_ROOT=str(temp / "root"),
                   BISTRO_WORK_DIR=str(temp / "work"), BISTRO_FAST_DIR=str(temp / "fast"),
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", DECK_URL=url,
                   DECK_SETTINGS=str(temp / "settings"), DECK_SMOL=smol, DECK_QWEN=qwen)
        log = temp / "server.log"
        with log.open("w") as output:
            server = subprocess.Popen([sys.executable, "-B", "-m", "bistro_local.lean.server"], cwd=LOCAL,
                                      env=env, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic() + 120
            while server.poll() is None and time.monotonic() < deadline:
                try:
                    with urllib.request.urlopen(url + "/api/health", timeout=2) as response:
                        if json.load(response).get("ready"):
                            break
                except OSError:
                    time.sleep(.25)
            else:
                print(log.read_text()[-6000:], file=sys.stderr)
                return 1
            result = subprocess.call(["node", str(HERE / "deck_interaction.cjs")], env=env)
            if result:
                print(log.read_text()[-9000:], file=sys.stderr)
            return result
        finally:
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
                try:
                    server.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)
                    server.wait()


if __name__ == "__main__":
    sys.exit(main())
