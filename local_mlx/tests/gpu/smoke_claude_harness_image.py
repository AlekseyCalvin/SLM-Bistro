"""An image attached in the chat reaches a vision model through the agent loop (harness/loop.py), and a text-only
turn in the same talk still works. Isolated settings and library on soonRICO, removed afterwards."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from tempfile import TemporaryDirectory

MODEL = "mlx-community/SmolVLM-256M-Instruct-4bit"


def main():
    top = Path("/Volumes/soonRICO/bistro_local/_test/claude")
    assert os.path.ismount("/Volumes/soonRICO"), "Mount soonRICO first"
    top.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="harness-image-", dir=top) as tmp:
        root = Path(tmp)
        for key, folder in (("BISTRO_SETTINGS_DIR", "settings"), ("BISTRO_LOCAL_ROOT", "root"),
                            ("BISTRO_FAST_DIR", "fast"), ("BISTRO_WORK_DIR", "work"), ("HF_HOME", "hf"),
                            ("HF_HUB_CACHE", "hf/hub"), ("TMPDIR", "tmp")):
            os.environ[key] = str(root / folder)
        (root / "tmp").mkdir()
        tempfile.tempdir = str(root / "tmp")
        os.environ.pop("BISTRO_NO_MLX", None)
        os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
        try:
            run(root)
        finally:
            for entry in root.rglob("._*"):
                entry.unlink(missing_ok=True)
    try:
        top.rmdir()
    except OSError:
        pass


def run(root):
    from PIL import Image
    from bistro_local import paths, rpc
    from bistro_local.harness.loop import AgentLoop

    paths.DEFAULT_HF_HUB = root / "hf/hub"
    assert not rpc.load_modules("worker")
    call = lambda name, **a: list(rpc.call(name, a, rpc.Ctx()))[-1][1]
    image = root / "red-square.png"
    Image.new("RGB", (224, 224), (230, 14, 18)).save(image)
    loop = AgentLoop()
    settings = {"gen": {"temperature": 0.0, "max_new_tokens": 8}, "tools_enabled": False, "agent": False}

    def turn(sid, message, attachments=None):
        text, end = "", None
        for ev in loop.run_turn(session_id=sid, message=message, attachments=attachments, settings=settings):
            if ev.get("type") == "session":
                sid = ev["id"]
            elif ev.get("type") == "text":
                text += ev.get("delta", "")
            elif ev.get("type") in ("error",):
                raise AssertionError(ev)
            end = ev
        print(f"attachments={bool(attachments)} reply={text!r} last={end.get('type') if end else None}", flush=True)
        return sid, text

    try:
        loaded = call("engine.load", spec={"repo": MODEL, "backend": "mlx", "context": 2048})
        assert loaded["loaded"] and loaded["backend"] == "mlx-vlm", loaded
        sid, reply = turn(None, "What is the main color of the image? Answer in one word.",
                          [{"kind": "file", "name": image.name, "path": str(image)}])
        assert "red" in reply.casefold(), reply
        _, again = turn(sid, "Say the word yes.")
        assert again.strip(), again
    finally:
        call("engine.unload")


if __name__ == "__main__":
    main()
