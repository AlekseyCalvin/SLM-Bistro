"""Quantized checkpoints made at load time, keyed by (source checkpoint, scheme).

A load that quantizes on the way in keeps one copy of the weights. When the source was downloaded by that same load,
the source is removed from the Hub cache once the quantized folder is complete and verified; a source that was on
disk before the load stays where it was, and the usual keep/delete offer is shown instead. Later loads of the same
checkpoint with the same scheme open the stored folder and download nothing.

Index: `<quantized>/index.json`, {"<source>|<scheme>": {"path", "revision", "made"}}.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

from . import paths, statefiles


def _index_file() -> Path:
    return paths.folder("quantized") / "index.json"


def _key(source: str, scheme: str, revision="") -> str:
    return f"{str(source).strip()}|{scheme.strip()}" + (f"@{revision}" if revision else "")


def destination(source: str, scheme: str, revision: str = "") -> Path:
    from .engine.precision import suffix

    base = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(source).name)[-120:]
    key = hashlib.sha256((str(source) + "|" + revision + "|" + scheme).encode()).hexdigest()[:16]
    return paths.folder("quantized") / key / f"{base}-{suffix(scheme)}"


def find(source: str, scheme: str, revision="") -> Path | None:
    """The stored, verified artifact for the requested source and revision."""
    from .progress import verified_output

    entries = statefiles.read(_index_file(), {})
    entry = entries.get(_key(source, scheme, revision))
    if not entry:
        return None
    path = Path(entry["path"])
    try:
        return path if verified_output(path) else None
    except (OSError, ValueError, KeyError):
        return None


def record(source: str, scheme: str, out: Path, revision: str = "", plan: dict | None = None, *, requested=None) -> None:
    meta = out / "bistro_complete.json"
    data = statefiles.read(meta)
    data.update(source=str(source), scheme=scheme, revision=revision, **({"plan": plan} if plan else {}))
    statefiles.write(meta, data)
    key = _key(source, scheme, requested or "")
    entry = {"path": str(out), "revision": revision, "made": time.time()}
    statefiles.update(_index_file(), lambda rows: dict(rows, **{key: entry}))


def forget(out: Path) -> None:
    statefiles.update(_index_file(), lambda rows: {
        k: v for k, v in rows.items() if Path(v.get("path", "")) != Path(out)
    })


def revision_of(snapshot: str | Path) -> str:
    """The commit hash of a Hub snapshot folder (`…/snapshots/<hash>`), else ''."""
    p = Path(snapshot)
    return p.name if p.parent.name == "snapshots" else ""


def _cache_of(snapshot: str | Path) -> Path | None:
    """The Hub cache folder holding a snapshot (`<cache>/models--a--b/snapshots/<rev>`)."""
    p = Path(snapshot).resolve() if snapshot else None
    if p is None or p.parent.name != "snapshots":
        return None
    return p.parent.parent.parent


def drop_hub_source(repo_id: str, snapshot: str | Path | None = None) -> list[str]:
    """Remove every cached revision of a Hub repo from one cache: the one holding `snapshot`, else the app's own
    download cache. Copies in other caches stay. Returns log lines."""
    from . import storage
    cache = _cache_of(snapshot) or Path(os.environ.get("HF_HUB_CACHE", paths.HUB))
    cache = cache.resolve()
    items = [i for i in storage.scan() if i.kind == "model" and i.name == repo_id
             and Path(i.cache).resolve() == cache]
    if not items:
        return []
    _, log = storage.delete(items)
    return log


def _snapshot(repo: str, token=None) -> tuple[str, bool]:
    """A complete local source for `repo` (downloaded if needed) and whether this call downloaded it."""
    from .representations import source
    src = source(repo)
    if Path(src).is_dir():
        return src, False
    from huggingface_hub import snapshot_download
    from .mlx_engine import repo_download_bytes, ALLOW
    patterns = ["*.safetensors"] + [p for p in ALLOW if "safetensors" not in p]
    paths.check_budget("root", repo_download_bytes(repo, token, patterns))
    src = snapshot_download(repo, token=token, allow_patterns=patterns)
    paths.clean_appledouble(paths.HUB)
    return src, True


def prepare(repo: str, quant: str, token=None, adapter=None, force=False) -> tuple[str, str | None, bool]:
    """(folder to load, folder to save the quantized copy to or None, downloaded by this call). A stored quantized
    copy of (repo, quant) is returned as the folder to load, with nothing to save and nothing downloaded."""
    q = str(quant or "none")
    if q.startswith("mlx ") and not adapter and not force:
        hit = find(repo, q)
        if hit is not None:
            return str(hit), None, False
    src, fresh = _snapshot(repo, token)
    try:
        cfg = json.loads((Path(src) / "config.json").read_text())
    except (OSError, ValueError):
        cfg = {}
    save_to = (str(destination(repo, q, revision_of(src))) if q.startswith("mlx ") and not adapter
               and not cfg.get("quantization") else None)
    return src, save_to, fresh


def finish(repo: str, quant: str, src: str, saved: str | None, plan: dict | None, fresh: bool,
           runtime: str = "mlx", log=None) -> None:
    """Index a completed quantized copy; drop the source when this load downloaded it, else offer the deletion."""
    from . import progress as P
    if not saved or not P.verified_output(saved):
        return
    out = Path(saved)
    record(repo, quant, out, revision_of(src), plan)
    try:
        from .workspace import add
        add(str(out), "model", metadata={"quantized_from": repo, "runtime": runtime, "scheme": quant})
    except Exception:
        pass
    if fresh and not Path(repo).exists():
        for line in drop_hub_source(repo, src):
            (log or (lambda t: print(f"[BISTRO quant] {t}", flush=True)))(line)
    else:
        P.pending_delete(repo, out)


def saved_copies(source: str, revision="") -> dict:
    """Verified reusable artifacts for one requested model and revision."""
    from .progress import verified_output

    prefix = f"{str(source).strip()}|"
    rows = {}
    for key, row in statefiles.read(_index_file()).items():
        if not key.startswith(prefix):
            continue
        scheme = key[len(prefix):]
        if revision:
            suffix = "@" + revision
            if not scheme.endswith(suffix):
                continue
            scheme = scheme[:-len(suffix)]
        path = Path(row["path"])
        try:
            # Confirm the exact index convention. Dynamic schemes can also contain '@'.
            if key != _key(source, statefiles.read(path / "bistro_complete.json").get("scheme", ""), revision):
                continue
            if not verified_output(path):
                continue
            size = sum(p.stat().st_size for p in path.glob("*.safetensors") if not p.name.startswith("."))
        except (OSError, ValueError, KeyError):
            continue
        rows[scheme] = dict(precision=scheme, path=str(path), revision=row.get("revision"),
                            size_bytes=size, tensor_bytes=None, loads_directly=True)
    return rows


def relocate(old: Path, new: Path) -> None:
    """Repoint verified-artifact index entries after a library move."""
    statefiles.update(_index_file(), lambda data: {
        key: dict(entry, path=str(new)) if entry.get("path") == str(old) else entry
        for key, entry in data.items()
    })
