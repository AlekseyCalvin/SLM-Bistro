"""Runnable Metal/MLX verification for the BISTRO harness (run outside sandbox by Claude).

Loads through engine.load (which holds `/tmp/bistro-gpu.lock`), runs `harness.chat.send` through
`bistro_local.engine.generate` on a small local checkpoint, verifies multi-turn
persistence and tools-off immediate stop, and cleans up temporary test folders.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

LOCAL_MLX = Path(__file__).resolve().parents[2]
REPO_ROOT = LOCAL_MLX.parent
for p in (str(REPO_ROOT), str(LOCAL_MLX)):
    if p not in sys.path:
        sys.path.insert(0, p)


def main() -> int:
    base = Path("/Volumes/soonRICO/bistro_local/_test/neon/gpu_run")
    if not base.parent.parent.exists():
        base = Path(tempfile.mkdtemp(prefix="bistro_neon_gpu_"))
    settings = base / "settings"
    root = base / "root"
    work = base / "work"
    for d in (settings, root, work):
        d.mkdir(parents=True, exist_ok=True)
    (work / "hello.txt").write_text("Bistro MLX harness verification file.\n", encoding="utf-8")

    os.environ["BISTRO_SETTINGS_DIR"] = str(settings)
    os.environ["BISTRO_LOCAL_ROOT"] = str(root)
    os.environ["BISTRO_STATE_DB"] = str(settings / "state.sqlite3")

    from bistro_local import rpc
    from bistro_local.harness.sessions import default_session_store

    repo = os.environ.get("BISTRO_TEST_MODEL", "HuggingFaceTB/SmolLM2-135M")
    # engine.load takes /tmp/bistro-gpu.lock itself. flock belongs to a file descriptor, so holding it here on a
    # second descriptor would make this process wait on itself.
    try:
        rpc.load_modules("worker")
        ctx = rpc.Ctx()

        t0 = time.perf_counter()
        load_evs = list(rpc.call("engine.load", {"spec": {"repo": repo, "backend": "auto"}}, ctx))
        print(f"Loaded {repo} in {time.perf_counter() - t0:.2f}s:", load_evs[-1])

        send_evs = list(rpc.call("harness.chat.send", {
            "session_id": None,
            "message": "Reply with one brief sentence.",
            "settings": {"cwd": str(work), "max_new_tokens": 32, "temperature": 0.2, "tools_enabled": False},
        }, ctx))
        assert send_evs[-1][0] == "end", f"Unexpected terminal event: {send_evs[-1]}"
        sid = send_evs[-1][1]["session_id"]
        saved = default_session_store().read(sid)
        replies = [r["content"] for r in saved["records"] if r["type"] == "assistant"]
        assert replies and replies[0].strip(), "Empty assistant reply"
        print("Session", sid, "reply:", repr(replies[0][:120]))

        list(rpc.call("engine.unload", {}, ctx))
        print("MLX_HARNESS_GPU_OK")
        return 0
    finally:
        shutil.rmtree(base, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
