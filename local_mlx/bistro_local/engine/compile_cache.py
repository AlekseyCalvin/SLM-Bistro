"""Versioned Inductor and Triton artifacts for disposable CUDA workers."""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import platform
import re
import sys
import tarfile
from tempfile import TemporaryDirectory


PARTS = ("inductor", "triton")
ENV = {"inductor": "TORCHINDUCTOR_CACHE_DIR", "triton": "TRITON_CACHE_DIR"}
MANIFEST = "compile-cache.json"


def checkpoint_commit(value):
    return bool(re.fullmatch(r"[a-f0-9]{40}", value or ""))


def cache_key(repo, revision, mode, *, cc, torch_version, triton, cuda, abi, machine):
    if not checkpoint_commit(revision) or not all((repo, mode, cc, torch_version, triton, cuda, abi, machine)):
        return None
    fields = [1, repo, revision, mode, cc, torch_version, triton, cuda, abi, machine]
    return hashlib.sha256(json.dumps(fields, separators=(",", ":")).encode()).hexdigest()


def worker_key(repo, revision, mode):
    if not checkpoint_commit(revision):
        return None
    import torch
    from ..remote_env import package_version

    if not torch.cuda.is_available():
        return None
    return cache_key(repo, revision, mode, cc=".".join(map(str, torch.cuda.get_device_capability())),
                     torch_version=str(torch.__version__), triton=package_version("triton"), cuda=torch.version.cuda,
                     abi=sys.implementation.cache_tag, machine=platform.machine())


def worker_root(settings):
    configured = os.environ.get("BISTRO_CUDA_COMPILE_ROOT")
    return Path(configured) if configured else settings / "cuda-compile-worker"


def _files(root):
    for part in PARTS:
        for path in (root / part).rglob("*"):
            if not path.is_symlink() and path.is_file():
                yield path


def allocated_bytes(root):
    seen = set()
    total = 0
    for path in _files(root):
        stat = path.stat()
        inode = (stat.st_dev, stat.st_ino)
        if inode not in seen:
            total += stat.st_blocks * 512
            seen.add(inode)
    return total


def _manifest(archive):
    item = archive.next()
    if not item or item.name != MANIFEST or not item.isfile() or item.size > 4096:
        raise ValueError("Compile cache has no manifest")
    row = json.loads(archive.extractfile(item).read())
    if (not isinstance(row, dict) or not is_key(row.get("key"))
            or type(row.get("allocated_bytes")) is not int or row["allocated_bytes"] <= 0):
        raise ValueError("Invalid compile cache manifest")
    return row


def is_key(key):
    return isinstance(key, str) and bool(re.fullmatch(r"[a-f0-9]{64}", key))


def manifest(path):
    with tarfile.open(path, "r:gz") as archive:
        return _manifest(archive)


def pack(root, dest, key):
    total = allocated_bytes(root)
    if not total:
        return None
    row = {"key": key, "allocated_bytes": total}
    with tarfile.open(dest, "w:gz", compresslevel=3, dereference=True) as archive:
        raw = json.dumps(row).encode()
        header = tarfile.TarInfo(MANIFEST)
        header.size = len(raw)
        archive.addfile(header, io.BytesIO(raw))
        for path in sorted(_files(root)):
            archive.add(path, arcname=path.relative_to(root).as_posix(), recursive=False)
    with dest.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {**row, "archive_bytes": dest.stat().st_size, "sha256": digest}


def restore(source, root, key):
    """Validate the identity and file paths before publishing the restored cache."""
    with tarfile.open(source, "r:gz") as archive:
        if _manifest(archive)["key"] != key:
            return False
        root.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".compiled-", dir=root.parent) as folder:
            stage = Path(folder) / "cache"
            for item in archive:
                if item.name == MANIFEST:
                    continue
                path = Path(item.name)
                if (not item.isfile() or path.is_absolute() or ".." in path.parts
                        or len(path.parts) < 2 or path.parts[0] not in PARTS):
                    raise ValueError("Invalid file in compile cache")
                archive.extract(item, stage, filter="data")
            if not allocated_bytes(stage):
                return False
            stage.replace(root)
    return True
