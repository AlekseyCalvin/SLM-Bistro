"""Persistent llama.cpp prompt slots for a verified checkpoint and cache format."""
from __future__ import annotations

import time

from .. import paths, statefiles
from .kv_store import prefix_keys


def restore(server, post, ids):
    if not getattr(server, "slot_root", None) or not ids:
        return 0
    files = [server.slot_root / f"{key}.bin" for _, key in prefix_keys("llama-server-slot", ids[:-1])]
    active = getattr(server, "_active_slot", None)
    for file in reversed(files):
        if file == active:
            return 0
        if not file.is_file():
            continue
        try:
            result = post("/slots/0?action=restore", {"filename": file.name})
            file.touch()
        except (OSError, ValueError):
            continue
        server._active_slot = file
        return int(result.get("n_restored") or 0)
    return 0


def save(server, post, ids, budget):
    if not getattr(server, "slot_root", None) or not ids:
        return
    keys = list(prefix_keys("llama-server-slot", ids))
    if not keys:
        return
    _, key = keys[-1]
    target = server.slot_root / f"{key}.bin"
    if target.exists():
        server._active_slot = target
        target.touch()
        return
    # The server writes the full slot (possibly more than the prompt). Keep the last known file cost as a hint.
    index = server.slot_root / "slot-cost.json"
    cost = statefiles.read(index).get("bytes", min(budget, 16 << 20))
    if cost > budget or paths.check_space(server.slot_root, cost):
        return
    temporary = f"stage-{key}-{time.time_ns():x}.bin"
    staged = server.slot_root / temporary
    try:
        post("/slots/0?action=save", {"filename": temporary})
        nbytes = paths.real_bytes(staged)
        if not nbytes:
            return
        statefiles.write(index, {"bytes": nbytes})
        if nbytes > budget:
            return
        # One prefix-slot budget across all loaded GGUF identities.
        files = [(f.stat().st_mtime_ns, f, paths.real_bytes(f)) for root in server.slot_root.parent.iterdir()
                 if root.is_dir() for f in root.glob("*.bin") if not f.name.startswith(("stage-", "."))]
        used = sum(row[2] for row in files)
        for _, file, size in sorted(files):
            if used + nbytes <= budget:
                break
            file.unlink(missing_ok=True)
            used -= size
        staged.replace(target)
        server._active_slot = target
    finally:
        staged.unlink(missing_ok=True)
