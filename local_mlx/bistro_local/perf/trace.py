"""One accounting basis for observed intervals and independently estimated work."""
from __future__ import annotations

from collections import Counter, defaultdict
from math import fsum, isfinite

TERMS = ("bytes", "compute", "passes", "launches", "syncs", "io", "host")
PHASES = ("prefill", "decode", "verify")
COUNTS = ("launches", "syncs", "disk_bytes", "page_cache_bytes", "rollbacks", "target_passes",
          "draft_passes", "launched_tokens")
BYTE_PARTS = ("weights", "experts", "kv", "state")
TRAFFIC_RATES = {"executor-memory": "memory_Bps", "volume-read": "disk_Bps",
                 "page-cache-read": "page_cache_Bps", "host-upload": None}


def number(value, field, *, whole=False):
    if value is None:
        return None
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value < 0
            or (whole and value != int(value))):
        raise ValueError(f"{field} needs a finite nonnegative {'count' if whole else 'value'}")
    return int(value) if whole else float(value)


def _identity(row):
    phase = row.get("phase")
    tokens = number(row.get("tokens"), "tokens", whole=True)
    if row.get("schema", 1) != 1 or phase not in PHASES or not tokens:
        raise ValueError("Expected schema 1, a known phase and a positive token count")
    return phase, tokens


def trace(row):
    """Validate a producer's JSON and account for the unassigned wall time."""
    phase, tokens = _identity(row)
    wall = number(row.get("wall_s"), "wall_s")
    values = row.get("terms_s") or {}
    if wall is None or not wall:
        raise ValueError("Trace needs a positive wall time")
    if set(values) - set(TERMS):
        raise ValueError("Unrecognized trace term")
    terms = {key: number(values.get(key), key) for key in TERMS}
    attributed = fsum(value for value in terms.values() if value is not None)
    if attributed - wall > max(1e-9, wall * 1e-9):
        raise ValueError("Exclusive trace terms overlap or exceed wall time")
    counts = row.get("counts") or {}
    return {
        "schema": 1, "phase": phase, "tokens": tokens, "wall_s": wall, "terms_s": terms,
        "unattributed_s": max(0., wall - attributed),
        "counts": {key: number(counts.get(key), key, whole=True) for key in COUNTS},
        "observed_s": {key: number(value, key) for key, value in (row.get("observed_s") or {}).items()},
        "source": str(row.get("source") or "Source unspecified"),
    }


def attribute_intervals(wall_s, intervals, *, observed=()):
    """Return exclusive wall terms from (start, end, term) intervals.

    Timestamps are relative to the window. Overlapping labels remain unassigned.
    Repeated intervals on one lane are unioned. `observed` explicitly marks
    coverage of a category whose interval list may be empty.
    """
    wall = number(wall_s, "wall_s")
    points = defaultdict(Counter)
    totals = dict.fromkeys(TERMS)
    for term in observed:
        if term not in totals:
            raise ValueError("Unrecognized trace term")
        totals[term] = 0.
    for begin, end, term in intervals:
        if term not in totals or not 0 <= begin <= end <= wall:
            raise ValueError("Interval is outside the trace window or has an unknown term")
        totals[term] = 0.
        points[begin][term] += 1
        points[end][term] -= 1
    active = Counter()
    last = 0.
    for when in sorted(points):
        if len(active) == 1:
            term = next(iter(active))
            totals[term] += when - last
        active.update(points[when])
        active = +active
        last = when
    return totals


def _ratio(work, rate):
    return 0. if work == 0 else work / rate if work is not None and rate else None


def _rate(rates, key):
    item = rates.get(key)
    return number(item.get("value"), key) if item and item.get("status", "resolved") == "resolved" else None


def _work_terms(work, machine):
    rates = machine.get("rates") or {}
    paths = (machine.get("topology") or {}).get("paths") or {}
    parts = work.get("bytes") or {}
    traffic = [number(parts.get(key), key) for key in BYTE_PARTS]
    required = sum(traffic) if all(value is not None for value in traffic) else None
    memory = _rate(rates, "memory_Bps")
    disk, page = _rate(rates, "disk_Bps"), _rate(rates, "page_cache_Bps")
    io = number(work.get("io_bytes"), "io_bytes")
    cached = number(work.get("page_cache_bytes"), "page_cache_bytes") if "page_cache_bytes" in work else 0.
    passes = number(work.get("pass_bytes"), "pass_bytes")
    upload = number(work.get("upload_bytes"), "upload_bytes")
    # Required and intermediate traffic both traverse the executor path.
    memory_parts = [value for value in (required, passes) if value is not None]
    volumes = {"executor-memory": sum(memory_parts) if memory_parts else None,
               "volume-read": io, "page-cache-read": cached, "host-upload": upload}
    traffic = {}
    for path, size in volumes.items():
        binding = paths.get(path, {})
        key = binding.get("rate_key", TRAFFIC_RATES[path])
        traffic[path] = {"bytes": size, "store": binding.get("store"), "rate_key": key,
                         "floor_s": _ratio(size, _rate(rates, key))}
    traffic["executor-memory"]["complete"] = len(memory_parts) == 2
    io_time, cached_time = _ratio(io, disk), _ratio(cached, page)
    launch = number(work.get("launches"), "launches", whole=True)
    sync = number(work.get("syncs"), "syncs", whole=True)
    trip_key = "fence_s" if work.get("sync_kind") == "queue_fence" else "round_trip_s"
    launch_s, trip = _rate(rates, "launch_s"), _rate(rates, trip_key)
    matmuls = rates.get("matmul_Fps") or {}
    arithmetic = []
    for entry in work.get("arithmetic") or ():
        key = entry["rate_key"]
        floor = _ratio(number(entry["flops"], "flops"), _rate(matmuls, key))
        arithmetic.append(dict(entry, floor_s=floor))
    priced = [entry["floor_s"] for entry in arithmetic if entry["floor_s"] is not None]
    compute = (fsum(priced) if priced else None) if arithmetic else _ratio(
        number(work.get("flops"), "flops"), _rate(matmuls, work.get("matmul_key")))
    terms = {
        "bytes": _ratio(required, memory),
        "compute": compute,
        "passes": _ratio(passes, memory),
        "launches": None if launch is None or (launch and not launch_s) else launch * (launch_s or 0),
        "syncs": None if sync is None or (sync and not trip) else sync * (trip or 0),
        "io": None if io_time is None or cached_time is None else max(io_time, cached_time),
        "host": number(work.get("host_s"), "host_s"),
    }
    return terms, traffic, arithmetic


def _sum_terms(parts):
    result = {}
    for name in TERMS:
        values = [part[name] for part in parts]
        result[name] = fsum(values) if None not in values else None
    return result


def bound(work, machine=None):
    """Estimate resource floors. Adjacent terms can use the same wall time."""
    phase, tokens = _identity(work)
    stages = list(work.get("stages") or [work])
    if draft := work.get("draft"):
        stages.append(draft)
    priced = [_work_terms(stage, machine or {}) for stage in stages]
    terms = _sum_terms([term for term, _, _ in priced])
    # Unreported stage work must not erase a lower estimate from a known stage.
    known = [fsum(cells) for name in TERMS
             if (cells := [term[name] for term, _, _ in priced if term[name] is not None])]
    for path in TRAFFIC_RATES:
        cells = [traffic[path]["floor_s"] for _, traffic, _ in priced if traffic[path]["floor_s"] is not None]
        if any(cells):
            known.append(fsum(cells))
    # The compute roof, launch envelope and device waits can overlap traffic.
    return {"schema": 1, "phase": phase, "tokens": tokens, "terms_s": terms,
            "wall_floor_s": max(known) if known else None,
            "resources": [{"traffic": traffic, "arithmetic": arithmetic} for _, traffic, arithmetic in priced],
            "source": str(work.get("source") or "No checkpoint estimate")}


def account(sample, floor):
    """Compare identical phase/windows in seconds per token, preserving unknowns."""
    sample = trace(sample)
    phase, tokens = _identity(floor)
    if (phase, tokens) != (sample["phase"], sample["tokens"]):
        raise ValueError("Trace and bound must describe the same phase and emitted token count")
    terms = {}
    for name in TERMS:
        estimated = number(floor["terms_s"].get(name), name)
        measured = sample["terms_s"][name]
        terms[name] = {
            "bound_s_per_token": estimated / tokens if estimated is not None else None,
            "measured_s_per_token": measured / tokens if measured is not None else None,
            "gap_s_per_token": (measured - estimated) / tokens if None not in (estimated, measured) else None,
        }
    floor_wall = number(floor.get("wall_floor_s"), "wall_floor_s")
    return {"phase": phase, "tokens": tokens, "terms": terms, "source": sample["source"],
            "bound_source": str(floor.get("source") or "Source unspecified"),
            "wall_s_per_token": sample["wall_s"] / tokens, "unattributed_s_per_token": sample["unattributed_s"] / tokens,
            "wall_floor_s_per_token": floor_wall / tokens if floor_wall is not None else None,
            "wall_gap_s_per_token": (sample["wall_s"] - floor_wall) / tokens if floor_wall is not None else None,
            "counts": sample["counts"], "observed_s": sample["observed_s"],
            "resources": floor.get("resources", [])}
