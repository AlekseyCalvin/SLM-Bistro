"""Single-model engine worker for a provisioned Compute session.

Request and event files keep a turn alive across network disconnects.
A cancellation marker reaches the worker.
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import json
import sys
import threading
import time
import traceback


def _write(file, event, value):
    file.write(json.dumps({"event": event, "value": value}, ensure_ascii=False) + "\n")
    file.flush()


def _request(row, out, cancel):
    name, payload = row["name"], row["payload"]
    if name == "load":
        from ..remote_env import inference_requirements, install

        scheme = payload.pop("_checkpoint_scheme", "")
        install(inference_requirements(payload, scheme), report=lambda text: _write(
            out, "activity", {"text": text, "stage": "setup"}))
        if payload["backend"].startswith("llama.cpp"):
            _ensure_llama(payload["backend"] == "llama.cpp-cuda")
        from .rpc import LoadSpec, _load_model

        _write(out, "stage", {"stage": "load"})
        _write(out, "end", _load_model(LoadSpec(**payload)))
    elif name == "tokens":
        from .generate import count_tokens

        _write(out, "end", count_tokens(payload["value"]))
    elif name == "generate":
        from .generate import stream
        from .settings import GenSettings

        for kind, value in stream(payload["messages"], GenSettings(**payload["settings"]),
                                  tools=payload.get("tools"), cancel=cancel):
            _write(out, kind, asdict(value) if kind == "done" else value)
        _write(out, "end", None)
    else:
        raise ValueError("Unknown inference request")


def _ensure_llama(cuda):
    """Install an attested upstream build in the throwaway inference worker's store."""
    from hashlib import sha256
    import tarfile
    from tempfile import TemporaryDirectory
    from urllib.request import urlopen
    import shutil
    from .. import paths

    root = paths.SETTINGS_DIR / "llamacpp" / "b12064"
    if next(root.rglob("llama-server"), None):
        return
    assets = [("llama-b12064-bin-ubuntu-x64.tar.gz",
               "9032dd278610d0f21fca50ba9e5037b6e4892d1854027572cb3a0aeba2104af3")]
    if cuda:
        assets = [
            ("llama-b12064-bin-ubuntu-cuda-12.8-x64.tar.gz",
             "4e4660d37312bdc802a3ffa335b36387c0950f283ec780723b9226ff47c33d04"),
            ("cudart-llama-b12064-bin-ubuntu-cuda-12.8-x64.tar.gz",
             "8c1d266a37de0415f1fc8df0c28690156aaf5b428fedf7a425832d8cbeef6f94"),
        ]
    with TemporaryDirectory(dir=paths.SETTINGS_DIR, prefix=".llama-") as temp:
        staged = Path(temp) / "build"
        staged.mkdir()
        for name, digest in assets:
            file = Path(temp) / name
            source = f"https://github.com/ggml-org/llama.cpp/releases/download/b12064/{name}"
            checksum = sha256()
            with urlopen(source, timeout=60) as inp, file.open("wb") as out:
                while block := inp.read(1 << 20):
                    out.write(block)
                    checksum.update(block)
            if checksum.hexdigest() != digest:
                raise ValueError("The downloaded llama.cpp release did not match its published checksum")
            with tarfile.open(file) as archive:
                archive.extractall(staged, filter="data")
        server = next(staged.rglob("llama-server"))
        for lib in staged.rglob("*.so*"):
            if lib.parent != server.parent and not (server.parent / lib.name).exists():
                shutil.copy2(lib, server.parent / lib.name)
        root.parent.mkdir(parents=True, exist_ok=True)
        staged.replace(root)


def main(root, deadline):
    root = Path(root)
    (root / "ready").touch()
    while time.time() < deadline:
        requests = sorted(root.glob("*/request.json"))
        if not requests:
            time.sleep(.25)
            continue
        for request in requests:
            if time.time() >= deadline:
                break
            directory = request.parent
            active = request.with_name("running.json")
            request.replace(active)
            with active.open(encoding="utf-8") as src, (directory / "events.jsonl").open("a", encoding="utf-8") as out:
                cancel = threading.Event()
                finished = threading.Event()

                def monitor():
                    while not finished.wait(.25):
                        if (directory / "cancel").exists() or time.time() >= deadline:
                            cancel.set()
                            return

                watcher = threading.Thread(target=monitor, daemon=True)
                watcher.start()
                try:
                    if (directory / "cancel").exists():
                        cancel.set()
                    row = json.load(src)
                    if cancel.is_set():
                        _write(out, "end", None)
                    else:
                        _request(row, out, cancel)
                except Exception as exc:
                    traceback.print_exc()
                    _write(out, "error", f"{type(exc).__name__}: {exc}")
                finally:
                    finished.set()
                    watcher.join()
                    (directory / "finished").touch()
    from ..dual import DUAL
    DUAL.unload_all()


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]))
