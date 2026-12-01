"""Remembered control values, presets and frame layout, per module (host side, light; 2026-11-19 rebuild).

The owner: settings must survive a restart. Every module's page writes the values a person sets through
``prefs.write`` (debounced on the page) and reads them back with ``prefs.read`` when the module opens. A preset is a
named snapshot of those values (what Recipes were). The frame's own layout (which widgets are pinned where, which are
hidden in the gear panel) is module ``_frame``.

Files: ``<settings>/prefs/<module>.json`` = ``{"values": {...}, "presets": {name: {...}}, "updated": t}``, written
atomically. No torch, mlx or transformers here: these run in the host.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path

from .rpc import RpcError, rpc

_LOCK = threading.Lock()
_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_MAX_BYTES = 2_000_000   # a module's remembered values are small; a runaway page must not fill the disk


def _dir() -> Path:
    base = Path(os.environ.get("BISTRO_SETTINGS_DIR", Path.home() / ".bistro_local"))
    d = base / "prefs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _file(module: str) -> Path:
    if not _NAME.match(module or ""):
        raise RpcError(f"Not a module name: {module!r}")
    return _dir() / f"{module}.json"


def _load(module: str) -> dict:
    p = _file(module)
    try:
        d = json.loads(p.read_text())
        if isinstance(d, dict):
            d.setdefault("values", {})
            d.setdefault("presets", {})
            return d
    except FileNotFoundError:
        pass
    except (OSError, ValueError):
        # a damaged file is kept aside, never silently overwritten
        try:
            p.rename(p.with_suffix(f".damaged-{int(time.time())}.json"))
        except OSError:
            pass
    return {"values": {}, "presets": {}}


def _save(module: str, d: dict) -> None:
    d["updated"] = time.time()
    raw = json.dumps(d, ensure_ascii=False, separators=(",", ":"))
    if len(raw) > _MAX_BYTES:
        raise RpcError("These settings are too large to remember", "Clear a long text field, then try again.")
    p = _file(module)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(raw)
    os.replace(tmp, p)


def values(module: str) -> dict:
    """For Python callers (the worker reads remembered model-panel values, for example)."""
    with _LOCK:
        return dict(_load(module)["values"])


@rpc("prefs.read", where="host")
def read(module: str) -> dict:
    """The module's remembered values and its presets."""
    with _LOCK:
        d = _load(module)
    return {"values": d["values"], "presets": sorted(d["presets"]), "updated": d.get("updated")}


@rpc("prefs.write", where="host")
def write(module: str, values: dict, replace: bool = False) -> dict:
    """Merge `values` into the module's remembered values (`None` forgets a key); `replace` starts from empty."""
    if not isinstance(values, dict):
        raise RpcError("values must be an object of control keys and values")
    with _LOCK:
        d = _load(module)
        cur = {} if replace else d["values"]
        for k, v in values.items():
            if v is None:
                cur.pop(str(k), None)
            else:
                cur[str(k)] = v
        d["values"] = cur
        _save(module, d)
    if module == "model":
        from .workspace import sync_deck_runtime
        sync_deck_runtime()
    return {"ok": True, "count": len(cur)}


@rpc("prefs.preset", where="host")
def preset(module: str, name: str) -> dict:
    """One preset's values."""
    with _LOCK:
        d = _load(module)
    if name not in d["presets"]:
        raise RpcError(f"No preset called {name!r}", "Choose one from the list.")
    return {"name": name, "values": d["presets"][name]}


@rpc("prefs.preset_save", where="host")
def preset_save(module: str, name: str, values: dict | None = None) -> dict:
    """Save a preset; without `values`, the module's current remembered values."""
    name = (name or "").strip()
    if not name or len(name) > 80:
        raise RpcError("A preset needs a name (up to 80 characters)")
    with _LOCK:
        d = _load(module)
        d["presets"][name] = dict(values if isinstance(values, dict) else d["values"])
        _save(module, d)
    return {"ok": True, "presets": sorted(d["presets"])}


@rpc("prefs.preset_delete", where="host")
def preset_delete(module: str, name: str) -> dict:
    with _LOCK:
        d = _load(module)
        d["presets"].pop(name, None)
        _save(module, d)
    return {"ok": True, "presets": sorted(d["presets"])}
