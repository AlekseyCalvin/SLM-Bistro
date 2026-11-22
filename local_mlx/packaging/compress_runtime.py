"""Losslessly compress an owned macOS venv, retaining every runtime capability.

Uses Apple's ditto/decmpfs support on APFS. Files are replaced individually only
after SHA-256 verification, so no full second environment is created. Does not
strip symbols, prune packages, follow symlinks, or modify shared hardlinks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import time


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            result.update(block)
    return result.digest()


def allocated(root):
    seen = set()
    result = 0
    for folder, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = [d for d in dirs if not (Path(folder) / d).is_symlink()]
        for name in files:
            path = Path(folder) / name
            if path.is_symlink():
                continue
            s = path.stat()
            key = s.st_dev, s.st_ino
            if key not in seen:
                result += s.st_blocks * 512
                seen.add(key)
    return result


def compress(root, apply=False):
    root = root.resolve()
    if platform.system() != "Darwin":
        raise ValueError("This compressor requires macOS/APFS; no files changed.")
    if not (root / "pyvenv.cfg").is_file():
        raise ValueError("Specify an owned virtual environment with pyvenv.cfg.")
    before = allocated(root)
    candidates = []
    for folder, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = [d for d in dirs if not (Path(folder) / d).is_symlink()]
        for name in files:
            path = Path(folder) / name
            if name == ".DS_Store" or name.startswith("._"):
                continue
            if path.is_symlink():
                continue
            s = path.stat()
            if s.st_size >= 8192 and s.st_blocks * 512 >= 8192 and not (s.st_flags & 32):
                candidates.append(path)
    # Start with the largest wins. At most one temporary file is retained.
    candidates.sort(key=lambda p: p.stat().st_size, reverse=True)
    receipt = {
        "root": str(root), "mode": "apply" if apply else "dry run",
        "allocated_before": before, "candidates": len(candidates),
        "changed": 0, "verified_bytes": 0, "saved_bytes": 0,
        "removed_features": [], "method": "ditto --hfsCompression, SHA256, atomic replace",
    }
    if not apply:
        return receipt
    chain = hashlib.sha256()
    started = time.monotonic()
    for path in candidates:
        st = path.stat()
        old_hash = digest(path)
        fd, tmp_name = tempfile.mkstemp(prefix=".bistro-compress-", dir=path.parent)
        os.close(fd)
        tmp = Path(tmp_name)
        try:
            # ditto must create a fresh file to choose its compressed representation.
            tmp.unlink()
            subprocess.run(["/usr/bin/ditto", "--hfsCompression", str(path), str(tmp)], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            new = tmp.stat()
            saved = st.st_blocks * 512 - new.st_blocks * 512
            if saved <= 0 or not (new.st_flags & 32):
                continue
            if digest(tmp) != old_hash:
                raise RuntimeError(f"Compression changed file bytes: {path}")
            current = path.stat()
            if (current.st_ino, current.st_size, current.st_mtime_ns) != (st.st_ino, st.st_size, st.st_mtime_ns):
                raise RuntimeError(f"File changed during compression: {path}")
            with tmp.open("rb") as f:
                os.fsync(f.fileno())
            os.replace(tmp, path)
            chain.update(str(path.relative_to(root)).encode() + b"\0" + old_hash)
            receipt["changed"] += 1
            receipt["verified_bytes"] += st.st_size
            receipt["saved_bytes"] += saved
            if receipt["changed"] % 500 == 0:
                print(f"{receipt['changed']} files compressed; {receipt['saved_bytes'] / 1e6:.1f} MB freed", flush=True)
        finally:
            tmp.unlink(missing_ok=True)
    receipt.update(allocated_after=allocated(root), elapsed_s=time.monotonic() - started,
                   verified_content_manifest_sha256=chain.hexdigest())
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("venv", type=Path)
    parser.add_argument("--apply", action="store_true", help="Replace files after verifying their original bytes.")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    receipt = compress(args.venv, args.apply)
    if args.report:
        args.report.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
