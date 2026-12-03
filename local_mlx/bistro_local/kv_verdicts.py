"""Cached, checkpoint- and machine-scoped KV decode comparisons."""
from __future__ import annotations

import json
import math
import os
import platform
import subprocess
import tempfile
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

# The attention tuner's Alignment profile (tuner.ALIGNMENT).
MAX_MEAN_KL = 0.08
MAX_ROW_KL = 0.12
POLICY_VERSION = 1


@lru_cache(maxsize=1)
def machine_key() -> str:
    chip = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        try:
            chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                  text=True, timeout=3).stdout.strip() or chip
        except (OSError, subprocess.TimeoutExpired):
            pass
    try:
        ram = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30)
    except (ValueError, OSError, AttributeError):
        return chip
    return f"{chip} · {ram} GB"


@lru_cache(maxsize=4)
def runtime_version(backend):
    package = {"mlx": "mlx", "mlx-vlm": "mlx-vlm", "torch-mps": "torch"}.get(backend)
    if package is None:
        return ""
    try:
        return version(package)
    except PackageNotFoundError:
        return ""


def _path():
    from . import paths
    return Path(paths.SETTINGS_DIR) / "kv_verdicts.json"


def _read(path):
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return []
    if isinstance(data, dict) and data.get("version") == POLICY_VERSION and isinstance(data.get("rows"), list):
        return data["rows"]
    return []


@lru_cache(maxsize=1)
def _published():
    return _read(Path(__file__).with_name("kv_measurements.json"))


def _identity(row):
    return tuple(row.get(key) for key in
                 ("repo", "revision", "backend", "machine", "runtime", "precision", "boundary_layers", "format"))


def measurements(repo, revision, backend, precision, boundary_layers):
    """Use a different table for each checkpoint, weight setup, and hardware/runtime."""
    lookup = (str(repo).strip().casefold(), revision or "main", backend, machine_key(),
              runtime_version(backend), precision or "keep", boundary_layers)
    # Local rows replace matching published measurements, but retain measurements
    # for the other formats in the same load setup.
    found = {}
    for row in (*_published(), *_read(_path())):
        if not isinstance(row, dict):
            continue
        key = _identity(row)
        if isinstance(key[0], str) and (key[0].casefold(), *key[1:-1]) == lookup and isinstance(key[-1], str):
            found[key[-1]] = row
    return found


def _reading(row):
    def valid(key, low, high):
        n = row.get(key)
        return isinstance(n, (int, float)) and math.isfinite(n) and low <= n <= high

    return (valid("kl_mean", 0, MAX_MEAN_KL) and valid("kl_row", 0, MAX_ROW_KL)
            and valid("exact", 1e-6, math.inf) and valid("compressed", 1e-6, math.inf))


def winning_starts(rows):
    """Yield continuous measured winning ranges with both alignment gates."""
    for fmt, row in rows.items():
        points = row.get("decode")
        if not isinstance(points, dict):
            continue
        pairs = sorted((int(n), p) for n, p in points.items()
                       if isinstance(n, str) and n.isdecimal() and int(n) > 0 and isinstance(p, dict))
        start = end = None
        for n, p in pairs:
            if _reading(p) and p["compressed"] >= 1.02 * p["exact"]:
                start = n if start is None else start
                end = n
            elif start is not None:
                yield fmt, start, end, row
                start = end = None
        if start is not None:
            yield fmt, start, end, row


def record(rows):
    """Atomically replace cached measurements for the supplied load setups."""
    import fcntl

    target = _path()
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        entries = {_identity(row): row for row in _read(target) if isinstance(row, dict)}
        entries.update((_identity(row), row) for row in rows)
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", dir=target.parent, delete=False) as file:
                tmp = Path(file.name)
                json.dump({"version": POLICY_VERSION, "rows": list(entries.values())}, file, indent=2)
            tmp.replace(target)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
    return target
