"""Fast MLX paths ported from MTPLX: verify-shape quantized products, packed
GQA attention, fused add+RMSNorm, checkpoint MTP drafting and device draft chains.

Attribution (Apache-2.0 NOTICE of MTPLX, which requires an in-product credit):

    Powered by MTPLX
    https://github.com/youssofal/mtplx

The kernels in `verify_qmm.py`, `sdpa_gqa_packed.py` and `fused_norm.py` are
ports of `MTPLX-main/mtplx/verify_kernels.py`, `MTPLX-main/mtplx/kernels/
sdpa_gqa_packed.py` and `MTPLX-main/mtplx/kernels/fused_norm.py` (Apache-2.0,
Copyright 2026 Youssof Altoukhi), re-expressed for Bistro's `mlx_lm` module
tree. `mtp.py` and `device_chain.py` follow `mtplx/qwen3_5_mtp_patch.py` and
`mtplx/qwen4_draft_device_chain.py`. The in-app credit lives in
`bistro_local/sources_local.py` ("Powered by MTPLX").

Every part is an opt-in fork beside the working path: a hook checks
`enabled(part)` on every call and delegates to stock MLX otherwise, so a model
never changes because a kernel was compiled. Promotion to default is decided
by the M3 receipts in `local_mlx/docs/plans/2026-11-25-big-gpu/CHANNEL.md`;
`DEFAULTS` records the outcome.

Host-safe: importing this package imports no MLX. Parts load their own
`mlx.core` inside call sites, so the idle UI host can read `status()`.

Environment: `BISTRO_MLX_FAST` overrides the defaults for one process, as a
comma list (`qmm,gqa,norm,mtp,chain`, `all`, `off`, or `no-qmm` to disable one).
"""
from __future__ import annotations

import os
import threading

PARTS = ("qmm", "gqa", "norm", "mtp", "chain")

#: Per-part default, from the M3 (16 GB) receipts of 2026-11-25. A part is on
#: only where it measured faster than stock on this Mac; the receipt for each
#: number is in the round's CHANNEL.md.
DEFAULTS = {
    "qmm": True,      # per-op 1.12-1.65x (bf16 N>=8192, fp16 K>=1024) and whole-model 1.20-1.35x
                      # on the cached Spark-X2.6 1.7B 4/6-bit verify window, greedy tokens identical
                      # (tests/gpu/mlx_fast_real_ab.json, 2026-11-26); the shape gate keeps the
                      # stock kernel where the receipt measured no win.
    "gqa": False,     # packed GQA lost to fused SDPA on this M3 at every probed shape; real Spark
                      # D256 run measured 0.75-0.92x (tests/gpu/mlx_fast_real_results.json)
    "norm": False,    # bit-identical, but one custom-kernel dispatch costs more than the stock add+norm pair here
    "mtp": True,      # checkpoint MTP drafting is a new capability, not a kernel swap
    "chain": True,    # device draft chain removes one host sync per draft depth
}

_lock = threading.Lock()
_counts: dict[str, dict[str, int]] = {p: {} for p in PARTS}
_last: dict[str, object] = {}
_env_seen: list = [object(), None]   # raw BISTRO_MLX_FAST, parsed set (reparsed only on change)


def _env_parts() -> set[str] | None:
    raw = os.environ.get("BISTRO_MLX_FAST")
    if raw == _env_seen[0]:
        return _env_seen[1]
    _env_seen[0] = raw
    _env_seen[1] = _parse_env(raw)
    return _env_seen[1]


def _parse_env(raw: str | None) -> set[str] | None:
    if raw is None:
        return None
    raw = raw.strip().lower()
    if raw in ("", "0", "off", "none", "false", "no"):
        return set()
    if raw in ("1", "all", "on", "true", "yes"):
        return set(PARTS)
    out: set[str] = set()
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        negative = token.startswith("no-") or token.startswith("-")
        name = token[3:] if token.startswith("no-") else token.lstrip("-")
        if name in ("all", "*"):
            out = set() if negative else set(PARTS)
        elif name in PARTS:
            (out.discard if negative else out.add)(name)
    return out


def enabled(part: str) -> bool:
    """Whether `part` should engage on this call (per-process env wins)."""
    if part not in PARTS:
        raise KeyError(f"unknown mlx_fast part {part!r}")
    override = _env_parts()
    return (DEFAULTS[part] if override is None else part in override)


def set_enabled(part: str, on: bool) -> None:
    """Change the default for this process (tests and the operator API)."""
    if part not in PARTS:
        raise KeyError(f"unknown mlx_fast part {part!r}")
    DEFAULTS[part] = bool(on)


def bump(part: str, outcome: str, amount: int = 1) -> None:
    with _lock:
        row = _counts.setdefault(part, {})
        row[outcome] = int(row.get(outcome, 0)) + int(amount)


def note(part: str, value: object) -> None:
    with _lock:
        _last[part] = value


def status() -> dict:
    """Counters and the last routing note per part (host-safe, no MLX import)."""
    with _lock:
        return {
            "defaults": dict(DEFAULTS),
            "env": sorted(_env_parts()) if _env_parts() is not None else None,
            "counts": {p: dict(c) for p, c in _counts.items()},
            "last": dict(_last),
        }


def reset_stats() -> None:
    with _lock:
        for row in _counts.values():
            row.clear()
        _last.clear()


def install(model=None, config: dict | None = None, path=None) -> dict:
    """Attach the enabled forks to `mlx_lm` and, when asked, to one loaded model.

    Idempotent: the patches mark themselves. Called from `mlx_engine._load`
    after the module tree exists. Returns a small receipt for the load log.
    """
    receipt: dict[str, object] = {"parts": {p: enabled(p) for p in PARTS}}

    def _try(name, fn):
        try:
            out = fn(model, config, path)
            receipt[name] = out
        except Exception as exc:  # a fork never breaks a load
            receipt[name] = f"{type(exc).__name__}: {exc}"
            note(name, receipt[name])

    if enabled("qmm"):
        from . import verify_qmm

        _try("qmm", lambda m, c, p: verify_qmm.install())
    if enabled("gqa"):
        from . import sdpa_gqa_packed

        _try("gqa", lambda m, c, p: sdpa_gqa_packed.install())
    if enabled("mtp") and model is not None and config is not None and path is not None:
        from . import mtp

        _try("mtp", lambda m, c, p: mtp.attach(m, p, c))
    return receipt
