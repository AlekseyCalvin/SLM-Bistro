"""Storage manager: every download and artifact on the internal and external disks (Hub models / datasets / spaces,
the `datasets` and xet caches, MLX conversions, KV-cache tiers, streamed weight blocks, adapters, exports), with size,
last use and location. Hub repos are sized and deleted through `huggingface_hub`'s own cache API (it knows both the
per-repo blob layout and the shared blob store); everything else is a folder under a known root."""
from __future__ import annotations

import os
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import paths

GB = 1024 ** 3


@dataclass
class Item:
    kind: str            # model · dataset · space · datasets-cache · xet · mlx · kv · stream · adapter · export · work
    name: str
    path: str
    size: int
    last_used: float
    location: str        # "internal" or the volume name
    cache: str = ""      # the Hub cache dir for Hub repos
    revisions: list[str] = field(default_factory=list)
    note: str = ""
    real: int = -1       # allocated bytes when the scan already knows them (Hub repos: their blobs), else -1

    @property
    def key(self) -> str:
        return f"{self.kind}|{self.path}"


def _loc(p: str | Path) -> str:
    v = paths.volume_of(p)
    return "internal" if v == "/" else os.path.basename(v)


def _du(p: Path) -> tuple[int, float]:
    """(bytes, newest mtime/atime) of a folder tree, symlinks not followed (blob stores are counted once)."""
    total, last = 0, 0.0
    try:
        it = os.walk(p)
    except OSError:
        return 0, 0.0
    for root, _dirs, files in it:
        for f in files:
            if f.startswith("._"):
                continue
            fp = os.path.join(root, f)
            try:
                st = os.lstat(fp)
            except OSError:
                continue
            if not os.path.islink(fp):
                total += st.st_size
            last = max(last, st.st_mtime, st.st_atime)
    return total, last


def find_hub_caches() -> list[Path]:
    """The active and default caches, plus Hub caches (a CACHEDIR.TAG or models--* folders) up to two levels down on
    each mounted external volume."""
    out = list(paths.hub_caches())
    for v in paths.external_volumes():
        cands = [Path(v)]
        try:
            for a in Path(v).iterdir():
                if a.is_dir() and not a.name.startswith("."):
                    cands.append(a)
                    try:
                        cands += [b for b in a.iterdir() if b.is_dir() and not b.name.startswith(".")]
                    except OSError:
                        pass
        except OSError:
            continue
        for c in cands:
            try:
                if c in out:
                    continue
                if (c / "CACHEDIR.TAG").exists() or any(x.name.startswith(("models--", "datasets--")) for x in c.iterdir()):
                    out.append(c)
            except OSError:
                continue
    return out


def _hub_items(cache: Path) -> list[Item]:
    from huggingface_hub import scan_cache_dir

    paths.clean_appledouble(cache)
    try:
        info = scan_cache_dir(cache)
    except Exception as e:
        return [Item("model", f"(unreadable cache: {type(e).__name__})", str(cache), 0, 0.0, _loc(cache), str(cache))]
    out = []
    for r in info.repos:
        files = {f.file_name for rev in r.revisions for f in rev.files}
        weights = any(n.endswith((".safetensors", ".bin", ".gguf", ".pt", ".pth", ".npz")) for n in files)
        blobs = {Path(f.blob_path).resolve() for rev in r.revisions for f in rev.files}   # hub ≥1.33 links into a shared store
        out.append(Item(
            kind=r.repo_type, name=r.repo_id, path=str(r.repo_path), size=int(r.size_on_disk),
            last_used=float(r.last_accessed or r.last_modified or 0), location=_loc(cache), cache=str(cache),
            revisions=[rev.commit_hash for rev in r.revisions],
            note=("weights" if weights else "config only") + f" · {r.nb_files} files",
            real=sum(paths.real_bytes(b) for b in blobs),
        ))
    return out


def _folder_items(kind: str, base: Path, depth1: bool = True) -> list[Item]:
    out = []
    if not base.exists():
        return out
    try:
        kids = [k for k in base.iterdir() if not k.name.startswith(".")] if depth1 else [base]
    except OSError:
        return out
    for k in kids:
        size, last = _du(k) if k.is_dir() else (k.stat().st_size, k.stat().st_mtime)
        if size == 0 and k.is_dir():
            continue
        out.append(Item(kind, k.name, str(k), size, last, _loc(k)))
    return out


def scan() -> list[Item]:
    items: list[Item] = []
    for c in find_hub_caches():
        items += _hub_items(c)
    for d in {paths.DATASETS, paths.DEFAULT_HF_DATASETS}:
        items += _folder_items("datasets-cache", d)
    xet = paths.HOME / ".cache" / "huggingface" / "xet"
    if xet.exists():
        items += _folder_items("xet", xet, depth1=False)
    for kind, base in (("mlx", paths.MLX_DIR), ("adapter", paths.ADAPTERS), ("export", paths.EXPORTS),
                       ("work", paths.WORK)):
        items += _folder_items(kind, base)
    for kind in ('lms','vlms','quantized','saes','nlas'):
        items.extend(i for i in _folder_items(kind,paths.folder(kind)) if Path(i.path).name!='hub')
    for kind in ("kv", "stream"):
        for base in {paths.FAST / kind, paths.ROOT / kind}:
            items += _folder_items(kind, base)
    return items


def allowed_roots() -> list[Path]:
    roots = [paths.ROOT, paths.FAST, paths.DATASETS, paths.DEFAULT_HF_DATASETS,*(paths.folder(k) for k in paths.FOLDERS),
             paths.HOME / ".cache" / "huggingface" / "xet"]
    return [r.resolve() for r in roots if r.exists()]


def _inside(p: Path, roots: list[Path]) -> bool:
    rp = p.resolve()
    return any(rp != r and r in rp.parents for r in roots) or any(rp == r for r in roots if r.name == "xet")


def plan_delete(items: list[Item]) -> tuple[int, list[str]]:
    """(bytes the deletion frees, human lines). Hub repos report the strategy's own expected freed size."""
    from huggingface_hub import scan_cache_dir

    total, lines = 0, []
    by_cache: dict[str, list[Item]] = {}
    for it in items:
        if it.kind in ("model", "dataset", "space"):
            by_cache.setdefault(it.cache, []).append(it)
        else:
            total += it.size
            lines.append(f"{it.kind} · {it.name} · {it.size / GB:.2f} GB · {it.path}")
    for cache, its in by_cache.items():
        paths.clean_appledouble(cache)
        strat = scan_cache_dir(cache).delete_revisions(*[h for it in its for h in it.revisions])
        total += int(strat.expected_freed_size)
        lines += [f"{it.kind} · {it.name} · {it.location} · {cache}" for it in its]
    return total, lines


def delete(items: list[Item]) -> tuple[int, list[str]]:
    """Delete the items; returns (bytes freed per the plan, log lines). Folders outside the known roots are refused."""
    from huggingface_hub import scan_cache_dir

    freed, log = 0, []
    by_cache: dict[str, list[Item]] = {}
    roots = allowed_roots()
    for it in items:
        if it.kind in ("model", "dataset", "space"):
            by_cache.setdefault(it.cache, []).append(it)
            continue
        p = Path(it.path)
        if not _inside(p, roots):
            log.append(f"✗ refused (outside the app's folders): {p}")
            continue
        try:
            if p.is_dir() and not p.is_symlink():
                if it.kind == "xet":
                    for k in p.iterdir():
                        shutil.rmtree(k, ignore_errors=True) if k.is_dir() else k.unlink(missing_ok=True)
                else:
                    shutil.rmtree(p)
            else:
                p.unlink()
            freed += it.size
            log.append(f"✓ deleted {it.kind} {it.name} ({it.size / GB:.2f} GB)")
        except Exception as e:
            log.append(f"✗ {it.name}: {type(e).__name__}: {e}")
    for cache, its in by_cache.items():
        paths.clean_appledouble(cache)
        strat = scan_cache_dir(cache).delete_revisions(*[h for it in its for h in it.revisions])
        n = int(strat.expected_freed_size)
        strat.execute()
        freed += n
        log += [f"✓ deleted {it.kind} {it.name} from {cache}" for it in its]
        # drop the now-empty repo folders (refs / .no_exist leftovers) so the listing matches the disk
        for it in its:
            rp = Path(it.path)
            if rp.exists() and not any(rp.glob("snapshots/*/*")):
                shutil.rmtree(rp, ignore_errors=True)
    return freed, log


# ── moving a Hub repo between caches ───────────────────────────────────────────

def move_repo(item: Item, target_cache: str, progress: Callable[[str], None] = print) -> str:
    """Copy every snapshot file (symlinks resolved) into `target_cache` as plain files under
    `<repo>/snapshots/<commit>/` plus `refs/`, verify sizes, then delete the source through the Hub cache API.
    Plain files in snapshots are what huggingface_hub itself writes where symlinks are unsupported (exFAT)."""
    from huggingface_hub import scan_cache_dir

    src = Path(item.path)
    dst = Path(target_cache) / src.name
    if Path(item.cache).resolve() == Path(target_cache).resolve():
        return "already there"
    need = item.size
    free = shutil.disk_usage(target_cache).free
    if need > free * 0.95:
        return f"✗ not enough space on target ({need / GB:.2f} GB needed, {free / GB:.2f} GB free)"
    copied = 0
    for ref in (src / "refs").glob("**/*"):
        if ref.is_file():
            (dst / ref.relative_to(src)).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ref, dst / ref.relative_to(src))
    for f in (src / "snapshots").glob("**/*"):
        if f.is_dir() or f.name.startswith("._"):
            continue
        real = f.resolve()
        out = dst / f.relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists() and out.stat().st_size == real.stat().st_size:
            continue
        shutil.copyfile(real, out)   # copyfile: no xattrs, so exFAT gets no AppleDouble ._ files
        copied += real.stat().st_size
        progress(f"copied {copied / GB:.2f} / {need / GB:.2f} GB · {f.name}")
    bad = [f for f in (src / "snapshots").glob("**/*") if f.is_file() and not f.name.startswith("._")
           and (dst / f.relative_to(src)).stat().st_size != f.resolve().stat().st_size]
    if bad:
        return f"✗ size mismatch after copy ({len(bad)} files); source kept"
    paths.clean_appledouble(dst)
    paths.clean_appledouble(item.cache)
    strat = scan_cache_dir(item.cache).delete_revisions(*item.revisions)
    strat.execute()
    if src.exists() and not any(src.glob("snapshots/*/*")):
        shutil.rmtree(src, ignore_errors=True)
    return f"✓ moved {item.name} → {target_cache} ({need / GB:.2f} GB)"


def fmt_age(ts: float) -> str:
    if not ts:
        return "—"
    d = time.time() - ts
    for unit, s in (("d", 86400), ("h", 3600), ("m", 60)):
        if d >= s:
            return f"{d / s:.0f}{unit} ago"
    return "now"


_LOCK = threading.Lock()
