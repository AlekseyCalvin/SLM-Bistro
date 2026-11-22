"""Storage placement and read-throughput facts for the launch workspace."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import os
from pathlib import Path
import shutil
import tempfile
import time

from .. import paths, statefiles


_SAMPLE_BYTES = 16 << 20
_TTL_S = 7 * 24 * 3600
_F_NOCACHE = 48  # Darwin fcntl.h


def _identity(path):
    ds = path.stat()
    return f"{ds.st_dev}:{ds.st_ino}"


def _rates():
    try:
        return statefiles.read(paths.SETTINGS_DIR / "library-read-speeds.json")
    except (OSError, ValueError):
        return {}


def _rate(path, existing):
    try:
        row = existing.get(_identity(path), {})
    except OSError:
        return {}
    if time.time() - row.get("measured_at", 0) > _TTL_S:
        return {}
    return row


def measure(root):
    """Measure a small on-disk read on this filesystem, bypassing Darwin's page cache."""
    import fcntl
    import sys

    root.mkdir(parents=True, exist_ok=True)
    if paths.check_space(root, _SAMPLE_BYTES):
        return {}
    fd, name = tempfile.mkstemp(prefix=".bistro-read-test-", dir=root)
    try:
        with os.fdopen(fd, "wb") as f:
            if sys.platform == "darwin":
                fcntl.fcntl(f, _F_NOCACHE, 1)
            for _ in range(_SAMPLE_BYTES >> 20):
                f.write(os.urandom(1 << 20))
            f.flush()
            os.fsync(f.fileno())
            if sys.platform != "darwin" and hasattr(os, "posix_fadvise"):
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        with open(name, "rb", buffering=0) as f:
            if sys.platform == "darwin":
                fcntl.fcntl(f, _F_NOCACHE, 1)
            buffer = bytearray(1 << 20)
            t0, size = time.perf_counter(), 0
            while n := f.readinto(buffer):
                size += n
            elapsed = time.perf_counter() - t0
        basis = "Darwin F_NOCACHE sequential read" if sys.platform == "darwin" else "Sequential read after sync and cache-drop request"
        row = dict(read_bytes_per_s=round(size / max(elapsed, .000001)), measured_at=time.time(), sample_bytes=size,
                   measurement_basis=basis)
        statefiles.update(paths.SETTINGS_DIR / "library-read-speeds.json", lambda old: {**old, _identity(root): row})
        return row
    except OSError:
        return {}
    finally:
        Path(name).unlink(missing_ok=True)


def rows(probe=False):
    result = []
    rates = _rates()
    for root in paths.library_roots():
        try:
            base = paths.existing_parent(root)
            free = shutil.disk_usage(base).free
            rate = _rate(root, rates)
            if probe and not rate and free >= paths.keep_free() * paths.GB + _SAMPLE_BYTES:
                rate = measure(root)
            result.append(dict(root=str(root), volume=paths.volume_of(root), free_bytes=free,
                               keep_free_bytes=int(paths.keep_free() * paths.GB), **rate))
        except OSError:
            continue
    return result


def storage_for(path, nbytes):
    candidate = Path(path).expanduser()
    if not candidate.exists():
        return dict(path=None, root=None, volume=None, stored_bytes=nbytes, expected_read_s=None)
    candidate = candidate.resolve()
    # Legacy Hub snapshots hold symlinks into a blob store. Use a representative weight file's actual disk.
    if candidate.is_dir():
        weight = next(candidate.glob("*.safetensors"), None)
        if weight is not None:
            candidate = weight.resolve()
    roots = rows()
    matching = [r for r in roots if candidate.is_relative_to(r["root"])]
    if not matching:
        dev = candidate.stat().st_dev
        matching = [r for r in roots if paths.existing_parent(Path(r["root"])).stat().st_dev == dev]
    root = max(matching, key=lambda r: len(r["root"]), default={})
    speed = root.get("read_bytes_per_s")
    return dict(root, root=root.get("root"), path=path, stored_bytes=nbytes,
                volume=paths.volume_of(candidate), expected_read_s=nbytes / speed if speed and nbytes else None)


def allocation(manifest, base):
    try:
        cluster = max(4096, os.statvfs(paths.existing_parent(base)).f_frsize)
    except OSError:
        cluster = 4096
    if paths.fs_type(base) == "exfat":
        cluster = max(cluster, 128 << 10)
    # Include directory and local download metadata during staging.
    files = sum((max(1, n) + cluster - 1) // cluster * cluster for n in manifest.values())
    return files + cluster * (len(manifest) + 4)


_PREFERRED_ROOT = ContextVar("bistro_download_root", default=None)


@contextmanager
def prefer_root(root):
    token = _PREFERRED_ROOT.set(root)
    try:
        yield
    finally:
        _PREFERRED_ROOT.reset(token)


def choose_root(manifest, folder, active=(), *, probe=True):
    errors, eligible = [], []
    cached = _rates()
    roots = paths.library_roots()
    preferred = _PREFERRED_ROOT.get()
    if preferred is None and folder == "models":
        preferred = paths.storage_destination("models")
    if preferred is None and folder in ("datasets", "adapters"):
        # These existing work paths continue to prefer the configured external library.
        preferred = paths._destination_roots()["external"]
    for root in roots if preferred is None else [r for r in roots if r == preferred]:
        dest = paths.library_folder(folder, root)
        try:
            root_dev = paths.existing_parent(dest).stat().st_dev
            unsettled = 0
            for entry in active:
                staged = Path(entry["path"])
                if entry.get("status") == "staging" and staged.exists() and staged.stat().st_dev == root_dev:
                    unsettled += max(0, allocation(entry.get("manifest", {}), staged) - paths.real_bytes(staged))
            need = allocation(manifest, dest)
            reason = paths.check_space(dest, need + unsettled)
            if reason or not os.access(paths.existing_parent(dest), os.W_OK):
                errors.append(f"{root.name}: {reason or 'not writable'}")
                continue
            stat = shutil.disk_usage(paths.existing_parent(dest))
            measure_root = root if paths.existing_parent(root).stat().st_dev == root_dev else dest
            rate = _rate(measure_root, cached)
            if probe and not rate:
                rate = measure(measure_root)
            eligible.append((rate.get("read_bytes_per_s", 0), stat.free - need - unsettled, root))
        except OSError as exc:
            errors.append(f"{root.name}: {exc.strerror}")
    if not eligible:
        raise ValueError("No library root can keep its free-space reserve. " + "; ".join(errors))
    return max(eligible, key=lambda item: item[:2])[2]
