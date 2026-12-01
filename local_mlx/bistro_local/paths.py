"""Where the local edition keeps its files.

* root  · downloads (Hub cache), datasets, MLX conversions, adapters, exports, work files. Chosen in the STORAGE tab and
          saved in ~/.bistro_local/settings.json; defaults to ~/.bistro_local/data. A saved root whose volume is unplugged
          falls back to the internal folder, with a note.
* fast  · small, latency-sensitive tiers (KV cold tier, streamed block copies): ~/.bistro_local/fast on the internal
          disk unless set otherwise.

Each has an optional budget in real allocated bytes (st_blocks), which on exFAT counts the 128 KB-per-file cluster tax
that apparent sizes hide."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

HOME = Path.home()
SETTINGS_DIR = Path(os.environ.get("BISTRO_SETTINGS_DIR", HOME / ".bistro_local"))
SETTINGS_FILE = SETTINGS_DIR / "settings.json"
# An agent's test run must never write the person's own selection, library or settings (2026-11-27: a picker test
# left a 12 GB checkpoint selected in ~/.bistro_local and a later load downloaded it). Agents set BISTRO_AGENT=1.
if os.environ.get("BISTRO_AGENT") == "1" and SETTINGS_DIR.expanduser().resolve() == (HOME / ".bistro_local").resolve():
    raise RuntimeError("BISTRO_AGENT=1 needs BISTRO_SETTINGS_DIR, BISTRO_LOCAL_ROOT and BISTRO_WORK_DIR set to temporary "
                       "folders; the person's ~/.bistro_local is not a test fixture.")
INTERNAL_ROOT = SETTINGS_DIR / "data"
DEFAULT_HF_HUB = HOME / ".cache" / "huggingface" / "hub"
DEFAULT_HF_DATASETS = HOME / ".cache" / "huggingface" / "datasets"
SUBDIRS = ("models", "runs", "hub", "lms", "vlms", "quantized", "datasets", "saes", "nlas", "mlx", "adapters", "exports", "work")
GB = 1 << 30


def _read() -> dict:
    try:
        return json.loads(SETTINGS_FILE.read_text())
    except Exception:
        return {}


def settings() -> dict:
    return _read()


def save_settings(**kv) -> dict:
    from . import statefiles
    return statefiles.update(SETTINGS_FILE, lambda old: {**old, **kv})


def volume_of(p: str | Path) -> str:
    """Mount point holding `p`: '/Volumes/<name>' for external disks, '/' for the internal one."""
    parts = Path(p).parts
    if len(parts) >= 3 and parts[1] == "Volumes":
        return f"/Volumes/{parts[2]}"
    return "/"


def external_volumes() -> list[str]:
    """Mounted, writable volumes under /Volumes other than the boot volume's alias (macOS); [] elsewhere."""
    out = []
    try:
        for v in sorted(Path("/Volumes").iterdir()):
            try:
                if v.is_symlink() or not v.is_dir() or os.path.realpath(v) == "/":
                    continue
                if os.access(v, os.W_OK):
                    out.append(str(v))
            except OSError:
                continue
    except OSError:
        pass
    return out


def resolve_root() -> tuple[Path, str]:
    """(root, note): $BISTRO_LOCAL_ROOT, else the saved root, else ~/.bistro_local/data."""
    env = os.environ.get("BISTRO_LOCAL_ROOT")
    if env:
        return Path(env), "root from $BISTRO_LOCAL_ROOT"
    saved = _read().get("root")
    if saved:
        vol = volume_of(saved)
        if vol == "/" or os.path.ismount(vol):
            return Path(saved), "saved root"
        return INTERNAL_ROOT, f"⚠ saved root {saved} is on {vol}, which is not mounted: using {INTERNAL_ROOT}"
    return INTERNAL_ROOT, "default root (internal)"


ROOT, ROOT_NOTE = resolve_root()
try:
    for _d in SUBDIRS:
        (ROOT / _d).mkdir(parents=True, exist_ok=True)
except OSError:
    ROOT, ROOT_NOTE = INTERNAL_ROOT, f"⚠ {ROOT} is not writable: using {INTERNAL_ROOT}"
    for _d in SUBDIRS:
        (ROOT / _d).mkdir(parents=True, exist_ok=True)

FOLDERS = {   # kind: what goes there; each defaults to <root>/<kind> and can be set on its own (settings "folders")
    "models": "Models (original Hub filenames)",
    "runs": "Training runs",
    "hub": "Legacy Hugging Face Hub cache",
    "datasets": "Datasets cache",
    "mlx": "MLX conversions",
    "adapters": "Training outputs (adapters, checkpoints)",
    "exports": "Exports and quantized models",
    "work": "Scratch (offload, temporary files)",
    "lms": "Language models",
    "vlms": "Vision and multimodal models",
    "quantized": "Quantized checkpoints",
    "saes": "Sparse autoencoders",
    "nlas": "Natural language autoencoders",
}
FOLDER_NOTES: list[str] = []


def folder(kind: str) -> Path:
    p = (_read().get("folders") or {}).get(kind)
    if p:
        vol = volume_of(p)
        if vol == "/" or os.path.ismount(vol):
            return Path(p).expanduser()
        FOLDER_NOTES.append(f"⚠ {kind} folder {p} is on {vol}, which is not mounted: using {ROOT / kind}")
    return ROOT / kind


HUB, DATASETS, MLX_DIR, ADAPTERS, EXPORTS, WORK = (folder(k) for k in ("hub", "datasets", "mlx", "adapters", "exports", "work"))
for _d in (HUB, DATASETS, MLX_DIR, ADAPTERS, EXPORTS, WORK):
    try:
        _d.mkdir(parents=True, exist_ok=True)
    except OSError as _e:
        FOLDER_NOTES.append(f"⚠ cannot create {_d} ({_e.strerror})")
for _kind in ("lms", "vlms", "quantized", "saes", "nlas"):
    folder(_kind).mkdir(parents=True, exist_ok=True)
FAST = Path(os.environ.get("BISTRO_FAST_DIR") or _read().get("fast") or SETTINGS_DIR / "fast")


def tier_dir(kind: str) -> Path:
    """'kv' or 'stream': under `fast` unless settings say `<kind>_location: root`."""
    p = (ROOT if _read().get(f"{kind}_location", "fast") == "root" else FAST) / kind
    p.mkdir(parents=True, exist_ok=True)
    return p


def apply_env() -> None:
    """Point the Hub cache, datasets cache and Bistro's work dir at the root unless the user set them already.
    Must run before huggingface_hub, datasets or bistro are imported."""
    os.environ.setdefault("HF_HUB_CACHE", str(HUB))
    os.environ.setdefault("HF_DATASETS_CACHE", str(DATASETS))
    os.environ.setdefault("BISTRO_WORK_DIR", str(WORK))


def hub_caches() -> list[Path]:
    """Every Hub cache the app reads weights from: the active one first, then the default ~/.cache one."""
    out = []
    for p in (Path(os.environ.get("HF_HUB_CACHE", HUB)),*(folder(k)/'hub' for k in ('lms','vlms','saes','nlas')), DEFAULT_HF_HUB):
        if p.exists() and p not in out:
            out.append(p)
    return out


def download_cache(repo):
    """Read legacy caches in place; auxiliary downloads share one cache, never a second `lms/hub` copy.

    Primary model loads use library.Lease and local_dir, independent of this compatibility cache.
    """
    for cache in hub_caches():
        if (cache/('models--'+str(repo).replace('/','--'))).is_dir():
            return cache
    return Path(os.environ.get('HF_HUB_CACHE', HUB))


def slug(repo_id: str) -> str:
    return repo_id.replace("/", "--")


def _alloc(st) -> int:
    """Allocated bytes of one stat result; Windows has no st_blocks, so it falls back to the apparent size."""
    b = getattr(st, "st_blocks", None)
    return b * 512 if b is not None else st.st_size


def real_bytes(p: str | Path) -> int:
    """Allocated bytes of a file or tree (st_blocks · 512), symlinks not followed."""
    p = Path(p)
    try:
        if p.is_symlink():
            return 0
        if p.is_file():
            return _alloc(p.stat())
    except OSError:
        return 0
    total = 0
    for root, _dirs, files in os.walk(p):
        for f in files:
            try:
                total += _alloc(os.lstat(os.path.join(root, f)))
            except OSError:
                pass
    return total


def budget(kind: str) -> float:
    """Folder-size caps are gone (owner, 2026-11-19: the 10 GB meant space left on the disk, not a folder's size).
    Kept for callers that still display it: always 0, no cap. The rule is `keep_free()`."""
    return 0.0


def keep_free() -> float:
    """GB that must stay free on any disk the app writes to (downloads, conversions, offload scratch); default 10."""
    v = _read().get("keep_free_gb")
    return 10.0 if v is None else max(0.0, float(v or 0))


def usage(kind: str) -> int:
    return real_bytes(ROOT if kind == "root" else FAST)


def existing_parent(path: Path) -> Path:
    """Find the mounted filesystem for a prospective, possibly new, directory."""
    path = path.absolute()
    while not path.exists() and path != path.parent:
        path = path.parent
    return path


def library_roots() -> list[Path]:
    """Always include the active root, then configured roots and the internal fallback."""
    cfg = _read()
    configured = cfg.get("library_roots") or []
    if not isinstance(configured, list):
        configured = []
    isolated = bool(os.environ.get("BISTRO_LOCAL_ROOT"))
    candidates = [ROOT, *(Path(root).expanduser() for root in configured if isinstance(root, str))]
    if not isolated:
        candidates.append(INTERNAL_ROOT)
    roots = []
    for path in candidates:
        mount = volume_of(path)
        if path.is_absolute() and (mount == "/" or os.path.ismount(mount)):
            resolved = path.resolve()
            if resolved not in roots and not (resolved.exists() and not resolved.is_dir()):
                roots.append(resolved)
    return roots


def _destination_roots():
    roots = library_roots()
    local = next((r for r in roots if volume_of(r) == "/" and r == INTERNAL_ROOT.resolve()), None)
    if local is None:
        local = next((r for r in roots if volume_of(r) == "/"), None)
    external = next((r for r in roots if volume_of(r) != "/"), None)
    return {"internal": local, "external": external}


def storage_destination(kind):
    """Read the destination for new model downloads or new quantized copies."""
    roots = _destination_roots()
    configured = _read().get("model_storage", {})
    value = configured.get(kind, "internal")
    return roots.get(value) or roots["internal"] or roots["external"]


def storage_destinations():
    configured = _read().get("model_storage", {})
    roots = _destination_roots()
    return {kind: dict(selected=configured.get(kind, "internal"), root=str(storage_destination(kind) or ""),
                       choices=[dict(id=k, root=str(p) if p is not None else None) for k, p in roots.items()])
            for kind in ("models", "quantized")}


def set_storage_destination(kind, destination):
    if kind not in ("models", "quantized") or destination not in ("internal", "external"):
        raise ValueError("Choose a model folder and a storage destination.")
    if _destination_roots()[destination] is None:
        raise ValueError("Choose a connected storage destination.")
    from . import statefiles
    statefiles.update(SETTINGS_FILE, lambda old: dict(old, model_storage={
        **old.get("model_storage", {}), kind: destination}))
    return storage_destinations()


def quantized_destination(path):
    """Map a proposed new artifact relative to the legacy quantized folder."""
    path = Path(path)
    root = storage_destination("quantized")
    legacy = folder("quantized")
    if root is None or not path.is_relative_to(legacy):
        return path
    return library_folder("quantized", root) / path.relative_to(legacy)


def library_folder(kind: str, root: Path) -> Path:
    return (folder(kind) if root == ROOT.resolve() else root / kind).resolve()


def check_space(base: Path, extra_bytes: int) -> str:
    """Apply the write reserve to the actual destination filesystem."""
    mount = volume_of(base)
    try:
        free = shutil.disk_usage(existing_parent(base)).free if mount == "/" or os.path.ismount(mount) else 0
    except OSError:
        free = 0
    if extra_bytes > free * 0.98:
        return f"needs {extra_bytes / GB:.2f} GB, {free / GB:.2f} GB free on {mount}"
    keep = keep_free()
    if keep > 0 and free - extra_bytes < keep * GB:
        return (f"would leave {(free - extra_bytes) / GB:.1f} GB free on {mount}, below the {keep:g} GB you "
                f"keep free (MANAGER → Folders → Keep Free)")
    return ""


def check_budget(kind: str, extra_bytes: int) -> str:
    """Preserve the existing settings routes for scratch and legacy callers."""
    return check_space(ROOT if kind == "root" else FAST, extra_bytes)


_FS: dict[str, str] = {}


def fs_type(p: str | Path) -> str:
    """File system of the volume holding `p` ('apfs', 'exfat', …), from `mount`; '' when unknown."""
    vol = volume_of(p)
    if vol not in _FS:
        import subprocess
        try:
            out = subprocess.run(["mount"], capture_output=True, text=True, timeout=5).stdout
        except Exception:
            out = ""
        _FS[vol] = ""
        for line in out.splitlines():
            # /dev/disk4s2 on /Volumes/soonRICO (exfat, local, nodev, nosuid, noowners)
            if f" on {vol} (" in line:
                _FS[vol] = line.split(f" on {vol} (", 1)[1].split(",")[0].strip()
    return _FS[vol]


def clean_appledouble(p: str | Path) -> None:
    """On exFAT / FAT / NTFS volumes macOS keeps each file's extended attributes (e.g. the protected
    com.apple.provenance) in a `._name` twin, one 128 KB cluster each. The twins trip huggingface_hub's cache scanner
    (it reads `refs/._main` as a ref) and loaders that glob a folder (`._model.safetensors`: 'header too large').
    `dot_clean -m` merges them back, which on exFAT rewrites the twin, so they are deleted outright (the provenance
    attribute goes with them). Only folders the app owns are cleaned, including the folder's own twin."""
    p = Path(p)
    if not p.exists() or fs_type(p) in ("apfs", "hfs", ""):
        return
    owned = [o.resolve() for o in (*library_roots(), folder("models"), folder("quantized"), Path(os.environ.get("HF_HUB_CACHE", HUB)),
                                   Path(os.environ.get("HF_DATASETS_CACHE", DATASETS)), FAST) if o.exists()]
    rp = p.resolve()
    if not any(rp == o or o in rp.parents for o in owned):
        return
    try:
        if rp not in owned:
            (p.parent / f"._{p.name}").unlink(missing_ok=True)
        if p.is_dir():
            for root, dirs, files in os.walk(p):
                for f in files:
                    if f.startswith("._"):
                        Path(root, f).unlink(missing_ok=True)
                dirs[:] = [d for d in dirs if not d.startswith("._")]
    except OSError:
        pass


def _repo_dir(p: str | Path) -> Path | None:
    """The `models--…` / `datasets--…` / `spaces--…` folder that holds a downloaded path, if any."""
    for a in [Path(p), *Path(p).parents]:
        if a.name.startswith(("models--", "datasets--", "spaces--")):
            return a
    return None


def install_download_cleaner() -> None:
    """Clean AppleDouble twins after every Hub download. Loaders that glob a folder (NLA, SAE, adapters) would
    otherwise open `._model.safetensors` and fail with 'header too large'. Bistro's modules import the download
    functions inside their functions, so replacing them on `huggingface_hub` covers those calls; module-level
    references in `bistro.*` are swapped too."""
    import sys

    import huggingface_hub as hh

    if getattr(hh.snapshot_download, "_bistro_clean", False):
        return
    orig_snap, orig_file = hh.snapshot_download, hh.hf_hub_download

    def _clean(out):
        try:
            d = _repo_dir(out) or (Path(out) if Path(out).is_dir() else Path(out).parent)
            clean_appledouble(d)
        except Exception:
            pass
        return out

    def _run_download(fn,a,k,snapshot=False):
        from . import progress as P
        if k.get('local_files_only'):
            return _clean(fn(*a,**k))
        own = P.current().get('status') != 'running'
        repo = k.get('repo_id') or (a[0] if a else '')
        if own:P.start('Download',model=str(repo),destination=str(k.get('local_dir') or k.get('cache_dir') or HUB))
        k.setdefault('tqdm_class',P.download_tqdm())
        if not k.get('local_dir') and not k.get('cache_dir') and k.get('repo_type','model') in ('model',None):
            k['cache_dir']=str(download_cache(repo))
        P.update(destination=str(k.get('local_dir') or k.get('cache_dir') or os.environ.get('HF_HUB_CACHE',HUB)))
        if not snapshot:P.update(file=k.get('filename') or (a[1] if len(a)>1 else None))
        try:
            result=_clean(fn(*a,**k))
        except BaseException as exc:
            if own:P.failure(exc)
            raise
        if own:P.stage('ready');P.update(status='done')
        return result

    def snapshot_download(*a, **k):
        return _run_download(orig_snap,a,k,snapshot=True)

    def hf_hub_download(*a, **k):
        return _run_download(orig_file,a,k)

    snapshot_download._bistro_clean = hf_hub_download._bistro_clean = True
    hh.snapshot_download, hh.hf_hub_download = snapshot_download, hf_hub_download
    for name, mod in list(sys.modules.items()):
        if mod is None or not (name.startswith(("bistro", "bistro_local", "transformers", "huggingface_hub"))):
            continue
        if getattr(mod, "snapshot_download", None) is orig_snap:
            mod.snapshot_download = snapshot_download
        if getattr(mod, "hf_hub_download", None) is orig_file:
            mod.hf_hub_download = hf_hub_download


def start_twin_sweeper(every_s: float = 300.0) -> None:
    """Sweep AppleDouble twins from the app's exFAT folders every few minutes: the `datasets` library and work-file
    writers bypass the download wrapper. A sweep of a 10 GB root takes well under a second."""
    import threading
    import time

    folders = [p for p in (ROOT, FAST, Path(os.environ.get("HF_HUB_CACHE", HUB)),
                           Path(os.environ.get("HF_DATASETS_CACHE", DATASETS))) if p.exists()]
    if not any(fs_type(p) not in ("apfs", "hfs", "") for p in folders):
        return

    def loop():
        while True:
            time.sleep(every_s)
            for p in folders:
                clean_appledouble(p)

    threading.Thread(target=loop, daemon=True, name="bistro-twin-sweeper").start()


# ── download confirmation (AGENTS.md §2.6) ───────────────────────────────────────────────────────────────────────
# A Hub model over 2 GB, or one whose weights won't fit in memory as stored, is fetched only after the person says
# yes in the model browser, which shows the bytes, the fit and smaller builds. The yes is kept in a file so the
# execution worker, a separate process, sees it.
DOWNLOAD_CONFIRM_BYTES = 2_000_000_000
CONFIRMATIONS_FILE = SETTINGS_DIR / "download-confirmations.json"


class DownloadNeedsConfirmation(RuntimeError):
    pass


def confirm_download(repo: str) -> None:
    import time

    from . import statefiles
    now = time.time()
    statefiles.update(CONFIRMATIONS_FILE, lambda prev: {**{k: v for k, v in (prev or {}).items()
                                                           if isinstance(v, (int, float)) and v > now - 86400}, repo: now})


def _hub_copy_present(repo: str) -> bool:
    for cache in hub_caches():
        snaps = cache / f"models--{slug(repo)}" / "snapshots"
        if snaps.is_dir() and any(any(d.glob(pat)) for d in snaps.iterdir() for pat in ("*.safetensors", "*.gguf", "*.bin")):
            return True
    try:
        from .library import locate
        return locate(repo) is not None
    except Exception:
        return False


def require_download_confirmed(repo: str, token=None) -> None:
    """Raise DownloadNeedsConfirmation before an unconfirmed large Hub download; return quietly for local folders,
    copies already on this Mac, hosted models, small repositories, and repos the person confirmed in the last day."""
    import time

    repo = str(repo or "").strip()
    if not repo or repo.count("/") != 1 or ":" in repo or Path(os.path.expanduser(repo)).exists() or _hub_copy_present(repo):
        return
    try:
        saved = json.loads(CONFIRMATIONS_FILE.read_text())
    except Exception:
        saved = {}
    if isinstance(saved.get(repo), (int, float)) and saved[repo] > time.time() - 86400:
        return
    try:
        from huggingface_hub import HfApi
        info = HfApi(token=token).model_info(repo, files_metadata=True)
    except Exception:
        return   # the loader reports an unreachable or private repository in its own words
    files = [(s.rfilename, int(s.size or 0)) for s in info.siblings or []]
    weights = sum(n for name, n in files if name.endswith((".safetensors", ".bin", ".pt", ".npz")))
    gguf = [n for name, n in files if name.endswith(".gguf")]
    need = weights or (max(gguf) if gguf else 0)   # a GGUF repo loads one file; the largest is the upper bound
    from .registration import fit
    verdict = fit(need) if need else {"status": "unknown"}
    if need <= DOWNLOAD_CONFIRM_BYTES and verdict.get("status") == "ok":
        return
    gb = f"{need / 1e9:.1f} GB"
    worry = "" if verdict.get("status") == "ok" else ", more than this Mac can hold in memory as stored"
    raise DownloadNeedsConfirmation(
        f"Loading {repo} would first download {'up to ' if not weights and gguf else ''}{gb}{worry}. Nothing was downloaded. "
        f"Open the Menu, select it, and press “Download and load” to go ahead, or pick a smaller quantized build there.")
