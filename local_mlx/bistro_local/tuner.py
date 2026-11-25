"""Perturbation-gated, evidence-cached, VFT-budgeted kernel tuner for Bistro.

Clean-room implementation of four coupled mechanisms that generalize across MLX,
Torch MPS, Torch CUDA, Torch CPU, and NumPy:

1. Numerical admission (`compare_alignment`, `compare_outputs`):
   Model inference uses the shared KL bounds on next-token distributions over
   the reference token history. Other profiles compare RMS error power against
   the analytical storage cell variance sum(w_T(d_i)^2 / 12) of the governing
   storage type T (fp32/fp16/bf16/fp64):

       r = sqrt(error_power / step_power_T) <= alpha

   Integer/boolean/packed outputs must be bit-exact and non-finite bit patterns
   (NaN/+Inf/-Inf) must match identically.

2. Evidence-separated atomic cache (`KernelCache`) with zero-retime `reselect()`:
   Raw measurement facts live in `evidence/<key>.<digest>.json` written and
   fsynced *before* `tuning/<key>.json` is atomically replaced to point to that
   digest. Tightening alpha (e.g. from standard alpha=8.0 to strict alpha=4.0 or
   bit_exact) reselects the fastest qualifying candidate from recorded evidence
   with zero recompilation and zero device timing.

3. Isolated child-process capability probes (`run_capability_probe`):
   Hardware/extension probes that can trap or abort the process (for example
   UMFA's off-queue MPS commit hitting SIGTRAP / EXC_BREAKPOINT on torch 2.16)
   execute inside a disposable child process. Crashes and timeouts are recorded
   in a protected `probes/` directory outside cache eviction, leaving the parent
   Bistro server intact.

4. VFT-budgeted multi-unit scheduler (`BudgetedTuner`):
   Allocates a wall-clock tuning budget across independent kernel units via
   baseline discovery (measured relative shares) followed by Virtual Finish Time
   scheduling `(effort + price) / (share * opportunity)`, per-unit ranking
   `opportunity / (priced + longest * unpriced)`, overlapped background shader
   preparation, optional `alike` batch-invariance checks, and an ending reserve
   so every unit always finishes with a valid cached configuration.
"""
from __future__ import annotations

import concurrent.futures
import dataclasses
import fcntl
import hashlib
import json
import math
import os
import platform
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

# ---------------------------------------------------------------------------
# 1. Storage-resolution perturbation yardstick
# ---------------------------------------------------------------------------

# (precision_bits_including_implicit_one, min_normal_exponent, max_finite_value)
_FLOAT_FORMATS: dict[str, tuple[int, int]] = {
    "float64": (53, -1022),
    "float32": (24, -126),
    "float16": (11, -14),
    "bfloat16": (8, -126),
}

_DTYPE_ALIASES: dict[str, str] = {
    "fp64": "float64",
    "f64": "float64",
    "double": "float64",
    "torch.float64": "float64",
    "float64": "float64",
    "fp32": "float32",
    "f32": "float32",
    "float": "float32",
    "torch.float32": "float32",
    "float32": "float32",
    "mlx.core.float32": "float32",
    "fp16": "float16",
    "f16": "float16",
    "half": "float16",
    "torch.float16": "float16",
    "float16": "float16",
    "mlx.core.float16": "float16",
    "bf16": "bfloat16",
    "bfloat16": "bfloat16",
    "torch.bfloat16": "bfloat16",
    "mlx.core.bfloat16": "bfloat16",
}


def canonical_dtype(dtype: Any) -> str:
    """Normalize a NumPy, PyTorch, MLX, or string dtype name."""
    if dtype is None:
        return "float32"
    raw = str(dtype).strip().lower()
    if raw.startswith("<class '") and raw.endswith("'>"):
        raw = raw[8:-2]
    if raw in _DTYPE_ALIASES:
        return _DTYPE_ALIASES[raw]
    tail = raw.rsplit(".", 1)[-1]
    return _DTYPE_ALIASES.get(tail, tail)


def _is_float_dtype(name: str) -> bool:
    return canonical_dtype(name) in _FLOAT_FORMATS


def ulp_width(values: np.ndarray, dtype: Any) -> np.ndarray:
    """Exact ULP width w_T(x) of IEEE/bfloat storage format T at each finite value.

    For finite x with |x| < 2^{e_min}, returns the subnormal step 2^{e_min-(p-1)}.
    Otherwise returns 2^{floor(log2(|x|)) - (p-1)}. Computed in float64 so fp16,
    bf16, and fp32 subnormals never underflow.
    """
    fmt = canonical_dtype(dtype)
    if fmt not in _FLOAT_FORMATS:
        raise ValueError(f"Unsupported floating storage type for step power: {dtype!r}")
    precision, min_exp = _FLOAT_FORMATS[fmt]
    arr = np.asarray(values, dtype=np.float64)
    abs_v = np.abs(arr)
    _, exp_frexp = np.frexp(abs_v)
    # frexp gives abs_v = mantissa * 2**exp_frexp with mantissa in [0.5, 1.0) for nonzero,
    # so floor(log2(abs_v)) = exp_frexp - 1. For zero, frexp gives exp_frexp = 0.
    eff_exp = np.where(abs_v == 0.0, min_exp, np.maximum(exp_frexp - 1, min_exp))
    return np.ldexp(np.ones_like(abs_v, dtype=np.float64), eff_exp - (precision - 1))


def step_power(values: np.ndarray, dtype: Any) -> float:
    """Analytical storage-resolution quantization power: sum(w_T(d_i)^2 / 12) over finite elements."""
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return 0.0
    w = ulp_width(finite, dtype)
    return float(np.sum((w * w) / 12.0, dtype=np.float64))


def perturb_input_step(values: np.ndarray, dtype: Any, seed: int = 0) -> np.ndarray:
    """Apply +/-1 ULP perturbation with probability 1/24 each (exact variance s^2/12).

    Useful for cross-calibrating empirical end-to-end sensitivity against the
    analytical step-power yardstick.
    """
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    u = rng.random(arr.shape)
    direction = np.where(u < (1.0 / 24.0), 1.0, np.where(u < (2.0 / 24.0), -1.0, 0.0))
    finite = np.isfinite(arr)
    w = np.where(finite, ulp_width(np.where(finite, arr, 0.0), dtype), 0.0)
    return arr + direction * w


def _extract_array(obj: Any) -> tuple[np.ndarray, str, bytes | None]:
    """Convert a Torch tensor, MLX array, or NumPy array to (np_array, canonical_dtype, raw_bytes).

    For bfloat16 tensors (where NumPy lacks a native dtype), converts values to
    float32 for arithmetic while preserving exact raw uint16 bytes for bit-exact
    checks and returning `'bfloat16'` as the canonical dtype.
    """
    if isinstance(obj, np.ndarray):
        dt = canonical_dtype(obj.dtype)
        return obj, dt, obj.tobytes()

    mod = type(obj).__module__
    if mod.startswith("torch"):
        import torch

        t = obj.detach().to("cpu").contiguous()
        dt = canonical_dtype(t.dtype)
        if t.dtype == torch.bfloat16:
            raw = t.view(torch.uint16).numpy().tobytes()
            return t.float().numpy(), "bfloat16", raw
        arr = t.numpy()
        return arr, dt, arr.tobytes()

    if mod.startswith("mlx"):
        import mlx.core as mx

        dt = canonical_dtype(obj.dtype)
        if obj.dtype == mx.bfloat16:
            raw = np.asarray(obj.view(mx.uint16)).tobytes()
            arr = np.asarray(obj.astype(mx.float32))
            return arr, "bfloat16", raw
        arr = np.asarray(obj)
        return arr, dt, arr.tobytes()

    arr = np.asarray(obj)
    return arr, canonical_dtype(arr.dtype), arr.tobytes()


def _flatten_outputs(obj: Any, prefix: str = "") -> list[tuple[str, Any]]:
    if isinstance(obj, dict):
        out: list[tuple[str, Any]] = []
        for k in sorted(obj.keys(), key=str):
            out.extend(_flatten_outputs(obj[k], f"{prefix}.{k}" if prefix else str(k)))
        return out
    if isinstance(obj, (tuple, list)):
        out = []
        for i, item in enumerate(obj):
            out.extend(_flatten_outputs(item, f"{prefix}[{i}]"))
        return out
    return [(prefix or "out", obj)]


@dataclass(frozen=True)
class NumericalProfile:
    """Admission rule evaluated over stored NumericalObservation facts."""

    name: str = "standard"
    alpha: float | None = 8.0
    bit_exact: bool = False
    max_kl_mean: float | None = None
    max_kl_row: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "alpha": self.alpha,
            "bit_exact": self.bit_exact,
            "max_kl_mean": self.max_kl_mean,
            "max_kl_row": self.max_kl_row,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NumericalProfile":
        return cls(
            name=str(data.get("name", "standard")),
            alpha=None if data.get("alpha", 8.0) is None else float(data.get("alpha", 8.0)),
            bit_exact=bool(data.get("bit_exact", False)),
            max_kl_mean=None if data.get("max_kl_mean") is None else float(data["max_kl_mean"]),
            max_kl_row=None if data.get("max_kl_row") is None else float(data["max_kl_row"]),
        )


STANDARD = NumericalProfile(name="standard", alpha=8.0)
STRICT = NumericalProfile(name="strict", alpha=4.0)
TIGHT = NumericalProfile(name="tight", alpha=2.0)
BIT_EXACT = NumericalProfile(name="bit_exact", alpha=0.0, bit_exact=True)
ALIGNMENT = NumericalProfile(name="alignment", alpha=None, max_kl_mean=0.08, max_kl_row=0.12)

PROFILES: dict[str, NumericalProfile] = {
    "standard": STANDARD,
    "strict": STRICT,
    "tight": TIGHT,
    "bit_exact": BIT_EXACT,
    "alignment": ALIGNMENT,
}


def resolve_profile(profile: NumericalProfile | str | float | None) -> NumericalProfile:
    if profile is None:
        return STANDARD
    if isinstance(profile, NumericalProfile):
        return profile
    if isinstance(profile, (int, float)):
        a = float(profile)
        return BIT_EXACT if a <= 0.0 else NumericalProfile(name=f"alpha_{a:g}", alpha=a)
    key = str(profile).strip().lower()
    if key in PROFILES:
        return PROFILES[key]
    if key.startswith("alpha:"):
        a = float(key.split(":", 1)[1])
        return NumericalProfile(name=key, alpha=a)
    raise ValueError(f"Unknown numerical profile: {profile!r}")


@dataclass
class NumericalObservation:
    """Raw, profile-independent measurement of a candidate against its reference."""

    layout_match: bool
    discrete_exact: bool
    nonfinite_exact: bool
    bit_exact: bool
    governing_dtype: str
    error_power: float
    step_power: float
    ratio: float
    max_abs_diff: float
    mean_abs_diff: float
    rmse: float
    element_count: int
    mismatch_detail: str = ""
    extra: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "layout_match": self.layout_match,
            "discrete_exact": self.discrete_exact,
            "nonfinite_exact": self.nonfinite_exact,
            "bit_exact": self.bit_exact,
            "governing_dtype": self.governing_dtype,
            "error_power": self.error_power if math.isfinite(self.error_power) else None,
            "step_power": self.step_power if math.isfinite(self.step_power) else None,
            "ratio": None if not math.isfinite(self.ratio) else self.ratio,
            "ratio_inf": math.isinf(self.ratio),
            "max_abs_diff": None if not math.isfinite(self.max_abs_diff) else self.max_abs_diff,
            "mean_abs_diff": None if not math.isfinite(self.mean_abs_diff) else self.mean_abs_diff,
            "rmse": None if not math.isfinite(self.rmse) else self.rmse,
            "element_count": self.element_count,
            "mismatch_detail": self.mismatch_detail,
            "extra": {k: float(v) for k, v in self.extra.items() if math.isfinite(float(v))},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NumericalObservation":
        ratio_raw = data.get("ratio")
        ratio = math.inf if data.get("ratio_inf") or ratio_raw is None else float(ratio_raw)
        return cls(
            layout_match=bool(data.get("layout_match", False)),
            discrete_exact=bool(data.get("discrete_exact", False)),
            nonfinite_exact=bool(data.get("nonfinite_exact", False)),
            bit_exact=bool(data.get("bit_exact", False)),
            governing_dtype=str(data.get("governing_dtype", "float32")),
            error_power=math.inf if data.get("error_power") is None else float(data["error_power"]),
            step_power=math.inf if data.get("step_power", 0.0) is None else float(data.get("step_power", 0.0)),
            ratio=ratio,
            max_abs_diff=math.inf if data.get("max_abs_diff") is None else float(data["max_abs_diff"]),
            mean_abs_diff=math.inf if data.get("mean_abs_diff") is None else float(data["mean_abs_diff"]),
            rmse=math.inf if data.get("rmse") is None else float(data["rmse"]),
            element_count=int(data.get("element_count", 0)),
            mismatch_detail=str(data.get("mismatch_detail", "")),
            extra={k: float(v) for k, v in (data.get("extra") or {}).items()},
        )


def compare_outputs(
    reference: Any,
    candidate: Any,
    *,
    governing_dtype: Any = None,
    extra: dict[str, float] | None = None,
    allow_float_dtype_change: bool = False,
) -> NumericalObservation:
    """Compare candidate outputs against reference outputs under the storage-resolution yardstick."""
    ref_items = _flatten_outputs(reference)
    cand_items = _flatten_outputs(candidate)
    if len(ref_items) != len(cand_items) or [k for k, _ in ref_items] != [k for k, _ in cand_items]:
        return NumericalObservation(
            layout_match=False,
            discrete_exact=False,
            nonfinite_exact=False,
            bit_exact=False,
            governing_dtype=canonical_dtype(governing_dtype) if governing_dtype else "float32",
            error_power=math.inf,
            step_power=0.0,
            ratio=math.inf,
            max_abs_diff=math.inf,
            mean_abs_diff=math.inf,
            rmse=math.inf,
            element_count=0,
            mismatch_detail="output structure mismatch",
            extra=dict(extra or {}),
        )

    layout_match = True
    discrete_exact = True
    nonfinite_exact = True
    bit_exact = True
    total_err_power = 0.0
    total_step_power = 0.0
    max_abs = 0.0
    sum_abs = 0.0
    float_elems = 0
    total_elems = 0
    chosen_gov = canonical_dtype(governing_dtype) if governing_dtype is not None else ""
    mismatch_detail = ""

    for name, ref_val in ref_items:
        cand_val = dict(cand_items)[name]
        r_arr, r_dt, r_bytes = _extract_array(ref_val)
        c_arr, c_dt, c_bytes = _extract_array(cand_val)

        different_float = allow_float_dtype_change and _is_float_dtype(r_dt) and _is_float_dtype(c_dt)
        if r_arr.shape != c_arr.shape or (r_dt != c_dt and not different_float):
            layout_match = False
            discrete_exact = False
            nonfinite_exact = False
            bit_exact = False
            mismatch_detail = f"{name}: shape/dtype mismatch ({r_arr.shape} {r_dt} vs {c_arr.shape} {c_dt})"
            break

        total_elems += int(r_arr.size)
        if r_dt != c_dt or r_bytes != c_bytes:
            bit_exact = False

        if not _is_float_dtype(r_dt):
            if not np.array_equal(r_arr, c_arr):
                discrete_exact = False
                if not mismatch_detail:
                    mismatch_detail = f"{name}: discrete element mismatch ({r_dt})"
            continue

        gov = chosen_gov or r_dt
        if not chosen_gov:
            chosen_gov = gov

        # Compute the diagnostic on bounded chunks so a whole vocabulary
        # trajectory does not require multiple full-size float64 copies.
        r_flat, c_flat = r_arr.reshape(-1), c_arr.reshape(-1)
        for start in range(0, r_flat.size, 262_144):
            original = r_flat[start:start + 262_144]
            actual = c_flat[start:start + 262_144]
            finite = np.isfinite(original)
            if not (np.array_equal(np.isnan(original), np.isnan(actual))
                    and np.array_equal(np.isposinf(original), np.isposinf(actual))
                    and np.array_equal(np.isneginf(original), np.isneginf(actual))):
                nonfinite_exact = False
                if not mismatch_detail:
                    mismatch_detail = f"{name}: non-finite bit pattern mismatch"
                break
            if not np.any(finite):
                continue
            rf = original[finite].astype(np.float64)
            cf = actual[finite].astype(np.float64)
            diff = cf - rf
            adiff = np.abs(diff)
            total_err_power += float(np.sum(diff * diff, dtype=np.float64))
            total_step_power += step_power(rf, gov)
            max_abs = max(max_abs, float(np.max(adiff)))
            sum_abs += float(np.sum(adiff, dtype=np.float64))
            float_elems += int(rf.size)

    if not layout_match or not nonfinite_exact:
        ratio = math.inf
        rmse = math.inf
        mean_abs = math.inf
        max_abs = math.inf
    elif total_err_power == 0.0:
        ratio = 0.0
        rmse = 0.0
        mean_abs = 0.0
    else:
        ratio = math.sqrt(total_err_power / total_step_power) if total_step_power > 0.0 else math.inf
        rmse = math.sqrt(total_err_power / max(1, float_elems))
        mean_abs = sum_abs / max(1, float_elems)

    return NumericalObservation(
        layout_match=layout_match,
        discrete_exact=discrete_exact,
        nonfinite_exact=nonfinite_exact,
        bit_exact=bit_exact,
        governing_dtype=chosen_gov or "float32",
        error_power=total_err_power,
        step_power=total_step_power,
        ratio=ratio,
        max_abs_diff=max_abs,
        mean_abs_diff=mean_abs,
        rmse=rmse,
        element_count=total_elems,
        mismatch_detail=mismatch_detail,
        extra=dict(extra or {}),
    )


def compare_alignment(reference, candidate, *, governing_dtype=None) -> NumericalObservation:
    """Measure KL(reference || candidate) over aligned next-token logit rows."""
    obs = compare_outputs(reference, candidate, governing_dtype=governing_dtype, allow_float_dtype_change=True)
    if not obs.layout_match or not obs.nonfinite_exact or not obs.element_count:
        return obs
    count = matched = 0
    total = worst = 0.
    for (_, left), (_, right) in zip(_flatten_outputs(reference), _flatten_outputs(candidate), strict=True):
        p, pdtype, _ = _extract_array(left)
        q, qdtype, _ = _extract_array(right)
        if not p.ndim or not p.size or not _is_float_dtype(pdtype) or not _is_float_dtype(qdtype):
            return obs
        p = p.reshape(-1, p.shape[-1])
        q = q.reshape(p.shape)
        for start in range(0, len(p), 8):
            lp = p[start:start + 8].astype(np.float32)
            lq = q[start:start + 8].astype(np.float32)
            if not np.isfinite(lp).all() or not np.isfinite(lq).all():
                return obs
            matched += int((lp.argmax(-1) == lq.argmax(-1)).sum())
            for values in (lp, lq):
                values -= values.max(-1, keepdims=True)
                values -= np.log(np.exp(values).sum(-1, keepdims=True))
            kl = np.maximum(0., (np.exp(lp) * (lp - lq)).sum(-1))
            if not np.isfinite(kl).all():
                return obs
            count += len(kl)
            total += float(kl.sum())
            worst = max(worst, float(kl.max()))
    if count:
        obs.extra.update(kl_mean=total / count, kl_row=worst, top1_agree=matched / count, rows=count)
    return obs


def alignment_receipt(obs: NumericalObservation) -> dict[str, Any]:
    ok, reason = admit(obs, ALIGNMENT)
    return {"profile": ALIGNMENT.name, "aligned": ok, "reason": reason,
            "kl_mean": obs.extra.get("kl_mean"), "kl_row": obs.extra.get("kl_row"),
            "top1_agree": obs.extra.get("top1_agree"), "ratio": obs.ratio if math.isfinite(obs.ratio) else None}


def admit(obs: NumericalObservation, profile: NumericalProfile = STANDARD) -> tuple[bool, str]:
    """Judge whether a recorded observation passes a numerical profile."""
    if not obs.layout_match:
        return False, obs.mismatch_detail or "layout/dtype mismatch"
    if not obs.discrete_exact:
        return False, obs.mismatch_detail or "integer/boolean mismatch"
    if not obs.nonfinite_exact:
        return False, obs.mismatch_detail or "non-finite mismatch"
    if profile.bit_exact:
        return (True, "bit-exact") if obs.bit_exact else (False, f"not bit-exact (r={obs.ratio:.3g})")
    if profile.alpha is not None and (not math.isfinite(obs.ratio) or obs.ratio > profile.alpha):
        return False, f"r={obs.ratio:.3g} > alpha={profile.alpha:g}"
    for name, ceiling in (("kl_mean", profile.max_kl_mean), ("kl_row", profile.max_kl_row)):
        if ceiling is not None:
            value = obs.extra.get(name)
            if value is None or not math.isfinite(value):
                return False, f"Missing finite {name} evidence"
            if value > ceiling:
                return False, f"{name}={value:.4f} > {ceiling:g}"
    return True, "Token probabilities align" if profile.alpha is None else f"r={obs.ratio:.3g} <= {profile.alpha:g}"


# ---------------------------------------------------------------------------
# 2. Evidence-separated atomic cache + zero-retime reselect()
# ---------------------------------------------------------------------------

SCHEMA_VERSION = 1
KEPT_SUBDIRS = ("probes",)
_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_key(key: str) -> str:
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
    stem = _SAFE_RE.sub("_", key).strip("._-")[:48] or "unit"
    return f"{stem}_{digest}"


def _canonical_json_bytes(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, indent=2).encode("utf-8")


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".bistro-tune-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def default_hardware_id() -> str:
    return f"{platform.system().lower()}-{platform.machine().lower()}-{platform.release()}"


def default_toolchain_id() -> str:
    parts = [f"py{sys.version_info.major}.{sys.version_info.minor}"]
    for pkg in ("torch", "mlx"):
        mod = sys.modules.get(pkg)
        ver = getattr(mod, "__version__", None)
        if ver:
            parts.append(f"{pkg}{ver}")
    return "|".join(parts)


@dataclass
class CandidateEvidence:
    id: str
    params: dict[str, Any] = field(default_factory=dict)
    is_reference: bool = False
    latency_ms: float | None = None
    compile_ms: float = 0.0
    memory_bytes: int = 0
    observation: NumericalObservation | None = None
    alike_ok: bool | None = None
    failed: bool = False
    error: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "params": self.params,
            "is_reference": self.is_reference,
            "latency_ms": self.latency_ms,
            "compile_ms": self.compile_ms,
            "memory_bytes": self.memory_bytes,
            "observation": None if self.observation is None else self.observation.to_dict(),
            "alike_ok": self.alike_ok,
            "failed": self.failed,
            "error": self.error,
            "extra": self.extra,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CandidateEvidence":
        obs = data.get("observation")
        return cls(
            id=str(data["id"]),
            params=dict(data.get("params") or {}),
            is_reference=bool(data.get("is_reference", False)),
            latency_ms=None if data.get("latency_ms") is None else float(data["latency_ms"]),
            compile_ms=float(data.get("compile_ms", 0.0)),
            memory_bytes=int(data.get("memory_bytes", 0)),
            observation=None if obs is None else NumericalObservation.from_dict(obs),
            alike_ok=data.get("alike_ok"),
            failed=bool(data.get("failed", False)),
            error=str(data.get("error", "")),
            extra=dict(data.get("extra") or {}),
        )


@dataclass
class EvidenceRecord:
    key: str
    reference_id: str
    candidates: list[CandidateEvidence]
    promoted_chain: list[str] = field(default_factory=list)
    hardware_id: str = field(default_factory=default_hardware_id)
    toolchain_id: str = field(default_factory=default_toolchain_id)
    tie_prefer: list[str] = field(default_factory=list)
    max_memory_factor: float = 1.0
    max_memory_overhead_bytes: int | None = None
    created_at: float = field(default_factory=time.time)
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "key": self.key,
            "reference_id": self.reference_id,
            "hardware_id": self.hardware_id,
            "toolchain_id": self.toolchain_id,
            "created_at": self.created_at,
            "tie_prefer": list(self.tie_prefer),
            "max_memory_factor": self.max_memory_factor,
            "max_memory_overhead_bytes": self.max_memory_overhead_bytes,
            "promoted_chain": list(self.promoted_chain),
            "candidates": [c.to_dict() for c in self.candidates],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EvidenceRecord":
        return cls(
            key=str(data["key"]),
            reference_id=str(data["reference_id"]),
            candidates=[CandidateEvidence.from_dict(c) for c in data.get("candidates", [])],
            promoted_chain=list(data.get("promoted_chain") or []),
            hardware_id=str(data.get("hardware_id", "")),
            toolchain_id=str(data.get("toolchain_id", "")),
            tie_prefer=list(data.get("tie_prefer") or []),
            max_memory_factor=float(data.get("max_memory_factor", 1.0)),
            max_memory_overhead_bytes=data.get("max_memory_overhead_bytes"),
            created_at=float(data.get("created_at", 0.0)),
            schema_version=int(data.get("schema_version", SCHEMA_VERSION)),
        )


@dataclass
class ChoiceRecord:
    key: str
    winner_id: str
    winner_params: dict[str, Any]
    profile: NumericalProfile
    evidence_file: str
    evidence_digest: str
    reason: str
    updated_at: float = field(default_factory=time.time)
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "key": self.key,
            "winner_id": self.winner_id,
            "winner_params": self.winner_params,
            "profile": self.profile.to_dict(),
            "evidence_file": self.evidence_file,
            "evidence_digest": self.evidence_digest,
            "reason": self.reason,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ChoiceRecord":
        return cls(
            key=str(data["key"]),
            winner_id=str(data["winner_id"]),
            winner_params=dict(data.get("winner_params") or {}),
            profile=NumericalProfile.from_dict(data.get("profile") or {}),
            evidence_file=str(data["evidence_file"]),
            evidence_digest=str(data["evidence_digest"]),
            reason=str(data.get("reason", "")),
            updated_at=float(data.get("updated_at", 0.0)),
            schema_version=int(data.get("schema_version", SCHEMA_VERSION)),
        )


def select_from_evidence(
    evidence: EvidenceRecord,
    profile: NumericalProfile = STANDARD,
    *,
    near_factor: float = 1.05,
    memory_filter: Callable[[CandidateEvidence, list[CandidateEvidence]], bool] | None = None,
) -> tuple[CandidateEvidence, str]:
    """Select the fastest candidate from stored raw evidence under `profile` with zero re-timing.

    Memory safety is a hard gate for *every* precision tier (including the reference):
    any candidate whose memory growth exceeds the configured memory rule (e.g.
    `2 * min_mem + 128 MB` on long attention probes) is dropped before precision
    selection. If no memory-safe candidate satisfies `profile`, the memory-safe
    candidate numerically closest to `profile` is kept and `reason` records why.
    """
    by_id = {c.id: c for c in evidence.candidates}
    ref = by_id.get(evidence.reference_id)

    def _structurally_valid(cand: CandidateEvidence) -> bool:
        if cand.failed or cand.latency_ms is None or cand.alike_ok is False:
            return False
        if cand.is_reference:
            return True
        obs = cand.observation
        return obs is not None and obs.layout_match and obs.discrete_exact and obs.nonfinite_exact

    measured = [c for c in evidence.candidates if _structurally_valid(c)]
    # Distributions outside the alignment bounds mean the candidate computes something else,
    # so no tier, the closest-candidate fallback included, may keep it.
    measured = [c for c in measured if c.is_reference or "kl_mean" not in c.observation.extra
                or admit(c.observation, ALIGNMENT)[0]]
    if not measured:
        if ref is not None:
            return ref, f"fallback to reference ({evidence.reference_id}); no valid measured candidate"
        raise RuntimeError(f"Evidence for {evidence.key!r} has no valid candidate and no reference")

    # 1. Apply the memory gate to the measured pool, including the reference.
    dropped_for_memory: list[CandidateEvidence] = []
    pool = measured
    if memory_filter is not None:
        safe = [c for c in measured if memory_filter(c, measured)]
        if safe:
            dropped_for_memory = [c for c in measured if c not in safe]
            pool = safe
    elif evidence.max_memory_overhead_bytes is not None:
        min_mem = min(c.memory_bytes for c in measured)
        limit = int(min_mem * max(1.0, evidence.max_memory_factor)) + int(evidence.max_memory_overhead_bytes)
        safe = [c for c in measured if c.memory_bytes <= limit]
        if safe:
            dropped_for_memory = [c for c in measured if c not in safe]
            pool = safe

    def _pick_fastest(group: list[CandidateEvidence]) -> CandidateEvidence:
        from .kernel_chooser import pick_latency

        ordered = sorted(group, key=lambda c: c.id)
        winner = pick_latency({c.id: c.latency_ms for c in ordered if c.latency_ms is not None},
                              evidence.tie_prefer, near_factor)
        return next(c for c in ordered if c.id == winner)

    # 2. Precision tier admission within the memory-safe pool.
    admitted: list[CandidateEvidence] = []
    for cand in pool:
        if cand.is_reference:
            admitted.append(cand)
        elif cand.observation is not None and admit(cand.observation, profile)[0]:
            admitted.append(cand)

    if admitted:
        winner = _pick_fastest(admitted)
        obs_note = "reference" if winner.is_reference or winner.observation is None else f"r={winner.observation.ratio:.3g}"
        mem_note = ""
        if dropped_for_memory:
            dropped_ids = ",".join(c.id for c in dropped_for_memory)
            mem_note = f"; memory gate excluded {dropped_ids}"
        return winner, f"fastest memory-safe candidate admitted under {profile.name} ({obs_note}, {winner.latency_ms:.2f} ms{mem_note})"

    # 3. No candidate satisfies both the memory gate and the precision tier:
    #    keep the memory-safe candidate closest to the tier (lowest perturbation ratio, then fastest).
    def _ratio(c: CandidateEvidence) -> float:
        if c.is_reference or c.observation is None:
            return 0.0
        return c.observation.ratio if math.isfinite(c.observation.ratio) else math.inf

    best_ratio = min(_ratio(c) for c in pool)
    closest_band = [c for c in pool if _ratio(c) <= best_ratio * 1.01 + 1e-9]
    winner = _pick_fastest(closest_band)
    dropped_ids = ",".join(c.id for c in dropped_for_memory) if dropped_for_memory else "none"
    tier_desc = "bit_exact" if profile.bit_exact else "KL bounds" if profile.alpha is None else f"alpha={profile.alpha:g}"
    return (
        winner,
        f"no candidate passed both memory gate (excluded {dropped_ids}) and {profile.name} ({tier_desc}); "
        f"kept closest memory-safe {winner.id} (r={_ratio(winner):.3g}, {winner.latency_ms:.2f} ms)",
    )


class KernelCache:
    """Crash-safe two-tier cache: `evidence/` written before `tuning/`; `probes/` protected."""

    def __init__(self, root: Path | None = None):
        if root is None:
            from . import paths

            root = paths.SETTINGS_DIR / "kernel_cache"
        self.root = Path(root)
        self.evidence_dir = self.root / "evidence"
        self.tuning_dir = self.root / "tuning"
        self.probes_dir = self.root / "probes"
        self._lock_path = self.root / ".lock"
        self._thread_lock = threading.RLock()

    @contextmanager
    def _locked(self):
        self.root.mkdir(parents=True, exist_ok=True)
        with self._thread_lock:
            with open(self._lock_path, "a+") as lf:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def _choice_path(self, key: str) -> Path:
        return self.tuning_dir / f"{_safe_key(key)}.json"

    def _evidence_path(self, key: str, digest: str) -> Path:
        return self.evidence_dir / f"{_safe_key(key)}.{digest[:16]}.json"

    def save(
        self,
        evidence: EvidenceRecord,
        profile: NumericalProfile = STANDARD,
        *,
        near_factor: float = 1.05,
        memory_filter: Callable[[CandidateEvidence, list[CandidateEvidence]], bool] | None = None,
    ) -> ChoiceRecord:
        """Write evidence first, then choice pointing to digest, then reap superseded evidence."""
        winner, reason = select_from_evidence(evidence, profile, near_factor=near_factor, memory_filter=memory_filter)
        ev_bytes = _canonical_json_bytes(evidence.to_dict())
        digest = hashlib.sha256(ev_bytes).hexdigest()
        ev_path = self._evidence_path(evidence.key, digest)
        choice = ChoiceRecord(
            key=evidence.key,
            winner_id=winner.id,
            winner_params=dict(winner.params),
            profile=profile,
            evidence_file=ev_path.name,
            evidence_digest=digest,
            reason=reason,
        )
        ch_bytes = _canonical_json_bytes(choice.to_dict())
        ch_path = self._choice_path(evidence.key)
        prefix = f"{_safe_key(evidence.key)}."

        with self._locked():
            _atomic_write_bytes(ev_path, ev_bytes)
            _atomic_write_bytes(ch_path, ch_bytes)
            if self.evidence_dir.is_dir():
                for old in self.evidence_dir.glob(f"{prefix}*.json"):
                    if old.name != ev_path.name:
                        old.unlink(missing_ok=True)
        return choice

    def load_choice(self, key: str) -> ChoiceRecord | None:
        ch_path = self._choice_path(key)
        if not ch_path.is_file():
            return None
        try:
            return ChoiceRecord.from_dict(json.loads(ch_path.read_text(encoding="utf-8")))
        except Exception:
            return None

    def load_evidence(self, key: str) -> tuple[EvidenceRecord, str] | None:
        choice = self.load_choice(key)
        if choice is None:
            return None
        ev_path = self.evidence_dir / choice.evidence_file
        if not ev_path.is_file():
            return None
        try:
            raw = ev_path.read_bytes()
            actual = hashlib.sha256(raw).hexdigest()
            if actual != choice.evidence_digest:
                return None
            return EvidenceRecord.from_dict(json.loads(raw.decode("utf-8"))), actual
        except Exception:
            return None

    def reselect(
        self,
        key: str,
        profile: NumericalProfile | str,
        *,
        near_factor: float = 1.05,
        memory_filter: Callable[[CandidateEvidence, list[CandidateEvidence]], bool] | None = None,
    ) -> ChoiceRecord | None:
        """Re-evaluate cached raw evidence under a new numerical profile with zero re-timing."""
        prof = resolve_profile(profile)
        with self._locked():
            loaded = self.load_evidence(key)
            if loaded is None:
                return None
            evidence, digest = loaded
            choice = self.load_choice(key)
            assert choice is not None
            winner, reason = select_from_evidence(evidence, prof, near_factor=near_factor, memory_filter=memory_filter)
            updated = ChoiceRecord(
                key=key,
                winner_id=winner.id,
                winner_params=dict(winner.params),
                profile=prof,
                evidence_file=choice.evidence_file,
                evidence_digest=digest,
                reason=f"reselected from cached evidence: {reason}",
            )
            _atomic_write_bytes(self._choice_path(key), _canonical_json_bytes(updated.to_dict()))
            return updated

    def reap_orphans(self) -> int:
        """Delete orphan evidence files left by interrupted writes; never touches `probes/`."""
        removed = 0
        with self._locked():
            referenced: set[str] = set()
            if self.tuning_dir.is_dir():
                for ch_file in self.tuning_dir.glob("*.json"):
                    try:
                        data = json.loads(ch_file.read_text(encoding="utf-8"))
                        if isinstance(data, dict) and data.get("evidence_file"):
                            referenced.add(str(data["evidence_file"]))
                    except Exception:
                        pass
            if self.evidence_dir.is_dir():
                for ev_file in self.evidence_dir.glob("*.json"):
                    if ev_file.name not in referenced:
                        ev_file.unlink(missing_ok=True)
                        removed += 1
        return removed

    def clear_tuning(self) -> int:
        """Clear tuning and evidence entries while keeping protected `probes/` verdicts intact."""
        removed = 0
        with self._locked():
            for directory in (self.tuning_dir, self.evidence_dir):
                if directory.is_dir():
                    for f in directory.glob("*.json"):
                        f.unlink(missing_ok=True)
                        removed += 1
        return removed

    # -- protected capability probe verdicts --
    def _probe_path(self, probe_name: str, fingerprint: str) -> Path:
        digest = hashlib.sha256(f"{probe_name}|{fingerprint}".encode("utf-8")).hexdigest()[:16]
        stem = _SAFE_RE.sub("_", probe_name).strip("._-")[:32] or "probe"
        return self.probes_dir / f"{stem}_{digest}.json"

    def load_probe(self, probe_name: str, fingerprint: str) -> dict[str, Any] | None:
        p = self._probe_path(probe_name, fingerprint)
        if not p.is_file():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if data.get("fingerprint") == fingerprint and data.get("probe") == probe_name:
                return data
        except Exception:
            return None
        return None

    def save_probe(self, probe_name: str, fingerprint: str, verdict: dict[str, Any]) -> None:
        payload = {
            **verdict,
            "probe": probe_name,
            "fingerprint": fingerprint,
            "recorded_at": time.time(),
        }
        with self._locked():
            _atomic_write_bytes(self._probe_path(probe_name, fingerprint), _canonical_json_bytes(payload))


# ---------------------------------------------------------------------------
# 3. Isolated child-process capability probes
# ---------------------------------------------------------------------------

_PROBE_MARKER = "__BISTRO_PROBE_JSON__:"


def _signal_name(sig_num: int) -> str:
    try:
        return signal.Signals(sig_num).name
    except Exception:
        return f"SIG{sig_num}"


def run_capability_probe(
    probe_name: str,
    code: str,
    *,
    fingerprint: str = "",
    timeout_s: float = 15.0,
    env_overrides: dict[str, str] | None = None,
    cwd: Path | str | None = None,
    cache: KernelCache | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Run a risky capability probe in an isolated Python child process and cache its verdict.

    `code` may print JSON after `_PROBE_MARKER` (`__BISTRO_PROBE_JSON__:{...}`) to return
    structured details; exit code 0 without a marker is also treated as ok=True.
    Signal kills (SIGTRAP/EXC_BREAKPOINT, SIGABRT, SIGSEGV, SIGBUS) and timeouts are caught
    cleanly without harming the parent process.
    """
    fp = fingerprint or f"{default_hardware_id()}|{default_toolchain_id()}"
    if cache is not None and not force:
        cached = cache.load_probe(probe_name, fp)
        if cached is not None:
            return {**cached, "cached": True}

    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)

    t0 = time.perf_counter()
    verdict: dict[str, Any]
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=env,
            cwd=str(cwd) if cwd is not None else None,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        detail: dict[str, Any] = {}
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith(_PROBE_MARKER):
                try:
                    detail = json.loads(line[len(_PROBE_MARKER):])
                except Exception:
                    detail = {}
                break
        rc = proc.returncode
        if rc == 0:
            ok = bool(detail.get("ok", True))
            verdict = {
                "ok": ok,
                "crashed": False,
                "timed_out": False,
                "returncode": 0,
                "signal": None,
                "elapsed_ms": round(elapsed_ms, 2),
                "detail": detail,
                "reason": str(detail.get("reason", "ok" if ok else "probe returned ok=False")),
                "cached": False,
            }
        else:
            sig_num = -rc if rc < 0 else (rc - 128 if rc > 128 else None)
            sig = _signal_name(sig_num) if sig_num else None
            stderr_tail = (proc.stderr or "").strip().splitlines()[-3:]
            verdict = {
                "ok": False,
                "crashed": sig is not None,
                "timed_out": False,
                "returncode": rc,
                "signal": sig,
                "elapsed_ms": round(elapsed_ms, 2),
                "detail": detail,
                "reason": (
                    f"child probe killed by {sig} (rc={rc})"
                    + (f": {' | '.join(stderr_tail)[:240]}" if stderr_tail else "")
                    if sig
                    else f"child probe exited {rc}: {' | '.join(stderr_tail)[:240]}"
                ),
                "cached": False,
            }
    except subprocess.TimeoutExpired:
        verdict = {
            "ok": False,
            "crashed": False,
            "timed_out": True,
            "returncode": None,
            "signal": None,
            "elapsed_ms": round((time.perf_counter() - t0) * 1e3, 2),
            "detail": {},
            "reason": f"child probe timed out after {timeout_s:g}s",
            "cached": False,
        }

    if cache is not None:
        cache.save_probe(probe_name, fp, verdict)
    return verdict


# ---------------------------------------------------------------------------
# 4. VFT-budgeted multi-unit kernel autotuner
# ---------------------------------------------------------------------------


@dataclass
class CandidateSpec:
    """One registered implementation / parameter point inside a TuningUnit."""

    id: str
    fn: Callable[..., Any]
    params: dict[str, Any] = field(default_factory=dict)
    prepare: Callable[[], Any] | None = None
    estimate_compile_s: float = 0.02
    estimate_price_s: float = 0.01
    is_reference: bool = False
    alike_group: str | None = None


@dataclass
class TuningUnit:
    """A tunable kernel or operator unit with a reference contract and candidate space."""

    unit_id: str
    cache_key: str
    reference: CandidateSpec
    candidates: list[CandidateSpec]
    make_inputs: Callable[[], tuple[tuple[Any, ...], dict[str, Any]]]
    governing_dtype: str = "float16"
    sync: Callable[[], None] | None = None
    allocated_bytes: Callable[[], int] | None = None
    alike_inputs: list[Callable[[], tuple[tuple[Any, ...], dict[str, Any]]]] = field(default_factory=list)
    extra_metrics: Callable[[Any, Any], dict[str, float]] | None = None
    tie_prefer: tuple[str, ...] = ()
    max_memory_overhead_bytes: int | None = None
    warmup_runs: int = 1
    timed_runs: int = 3


def _call_with_inputs(fn: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any], prepared: Any = None) -> Any:
    if prepared is not None:
        return fn(*args, prepared=prepared, **kwargs)
    return fn(*args, **kwargs)


def _measure_candidate(
    spec: CandidateSpec,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    sync: Callable[[], None] | None,
    allocated_bytes: Callable[[], int] | None,
    warmup_runs: int,
    timed_runs: int,
    prepared: Any = None,
) -> tuple[Any, float, int]:
    """Run warmup + timed runs and return (last_output, median_latency_ms, peak_growth_bytes)."""
    out = None
    if sync is not None:
        sync()
    before = allocated_bytes() if allocated_bytes is not None else 0
    for _ in range(max(1, warmup_runs)):
        out = _call_with_inputs(spec.fn, args, kwargs, prepared)
    if sync is not None:
        sync()
    after = allocated_bytes() if allocated_bytes is not None else 0
    growth = max(0, after - before)

    samples_ms: list[float] = []
    for _ in range(max(1, timed_runs)):
        t0 = time.perf_counter()
        out = _call_with_inputs(spec.fn, args, kwargs, prepared)
        if sync is not None:
            sync()
        samples_ms.append((time.perf_counter() - t0) * 1e3)
    samples_ms.sort()
    median_ms = samples_ms[len(samples_ms) // 2]
    return out, median_ms, growth


class _UnitState:
    def __init__(self, unit: TuningUnit):
        self.unit = unit
        self.args: tuple[Any, ...] = ()
        self.kwargs: dict[str, Any] = {}
        self.ref_out: Any = None
        self.ref_ms: float = 0.0
        self.incumbent_ms: float = math.inf
        self.incumbent_id: str = unit.reference.id
        self.effort_s: float = 0.0
        self.share: float = 0.0
        self.observed_compile_s: float = 0.02
        self.remaining: list[CandidateSpec] = [c for c in unit.candidates if c.id != unit.reference.id]
        self.evidence: list[CandidateEvidence] = []
        self.promoted_chain: list[str] = []
        self.prep_futures: dict[str, concurrent.futures.Future] = {}
        self.prep_times: dict[str, float] = {}
        self.alike_baseline: dict[str, list[Any]] = {}

    @property
    def opportunity(self) -> float:
        return max(self.incumbent_ms, 1e-6)

    def next_candidate(self) -> CandidateSpec | None:
        if not self.remaining:
            return None
        longest = max(self.observed_compile_s, max((c.estimate_compile_s for c in self.remaining), default=0.01))
        # Per-unit ranking: opportunity / (priced + longest * unpriced)
        def rank_key(c: CandidateSpec) -> float:
            ready = c.id in self.prep_futures and self.prep_futures[c.id].done()
            unpriced = 0.0 if (c.prepare is None or ready) else 1.0
            denom = max(1e-6, c.estimate_price_s + longest * unpriced)
            return self.opportunity / denom

        return max(self.remaining, key=rank_key)

    def vft(self) -> float:
        cand = self.next_candidate()
        if cand is None:
            return math.inf
        ready = cand.id in self.prep_futures and self.prep_futures[cand.id].done()
        price = cand.estimate_price_s + (0.0 if (cand.prepare is None or ready) else cand.estimate_compile_s)
        return (self.effort_s + price) / (max(self.share, 1e-6) * self.opportunity)


class BudgetedTuner:
    """Budgeted multi-unit autotuner with baseline discovery, VFT search, and atomic caching."""

    def __init__(
        self,
        cache: KernelCache | None = None,
        *,
        profile: NumericalProfile | str = STANDARD,
        compile_workers: int = 2,
    ):
        self.cache = cache if cache is not None else KernelCache()
        self.profile = resolve_profile(profile)
        self.compile_workers = max(1, int(compile_workers))

    def tune_units(
        self,
        units: Iterable[TuningUnit],
        *,
        budget_s: float = 15.0,
        profile: NumericalProfile | str | None = None,
        use_cache: bool = True,
        near_factor: float = 1.05,
    ) -> dict[str, ChoiceRecord]:
        """Tune all units within `budget_s`, returning {unit_id: ChoiceRecord}."""
        prof = resolve_profile(profile) if profile is not None else self.profile
        unit_list = list(units)
        results: dict[str, ChoiceRecord] = {}
        active: list[_UnitState] = []

        # Cache / reselect check before touching device
        for unit in unit_list:
            if use_cache:
                existing = self.cache.load_choice(unit.cache_key)
                if existing is not None:
                    if existing.profile == prof:
                        results[unit.unit_id] = existing
                        continue
                    reselected = self.cache.reselect(unit.cache_key, prof, near_factor=near_factor)
                    if reselected is not None:
                        results[unit.unit_id] = reselected
                        continue
            active.append(_UnitState(unit))

        if not active:
            return results

        start = time.perf_counter()
        ending_reserve = min(0.5, max(0.02, budget_s * 0.05))
        deadline = start + max(0.05, budget_s)

        # Stage 1: Baseline discovery (real measured reference share for every unit)
        for st in active:
            t0 = time.perf_counter()
            st.args, st.kwargs = st.unit.make_inputs()
            ref_spec = dataclasses.replace(st.unit.reference, is_reference=True)
            prep_val = ref_spec.prepare() if ref_spec.prepare is not None else None
            out, ms, mem = _measure_candidate(
                ref_spec,
                st.args,
                st.kwargs,
                sync=st.unit.sync,
                allocated_bytes=st.unit.allocated_bytes,
                warmup_runs=st.unit.warmup_runs,
                timed_runs=st.unit.timed_runs,
                prepared=prep_val,
            )
            st.ref_out = out
            st.ref_ms = ms
            st.incumbent_ms = ms
            st.incumbent_id = ref_spec.id
            st.effort_s += time.perf_counter() - t0
            st.promoted_chain.append(ref_spec.id)
            st.evidence.append(
                CandidateEvidence(
                    id=ref_spec.id,
                    params=dict(ref_spec.params),
                    is_reference=True,
                    latency_ms=ms,
                    memory_bytes=mem,
                    observation=compare_outputs(out, out, governing_dtype=st.unit.governing_dtype),
                    alike_ok=True,
                )
            )

        total_ref = sum(max(st.ref_ms, 1e-6) for st in active)
        for st in active:
            st.share = max(st.ref_ms, 1e-6) / total_ref

        # Stage 2: VFT search with overlapped background compilation/preparation
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.compile_workers, thread_name_prefix="bistro-prep") as pool:
            def _kick_prefetch() -> None:
                # Start preparation for the highest-priority upcoming candidate with a prepare hook
                for st in sorted(active, key=lambda s: s.vft()):
                    cand = st.next_candidate()
                    if cand is not None and cand.prepare is not None and cand.id not in st.prep_futures:
                        def _run_prep(fn=cand.prepare, state=st, cid=cand.id):
                            t_p = time.perf_counter()
                            val = fn()
                            state.prep_times[cid] = time.perf_counter() - t_p
                            return val

                        st.prep_futures[cand.id] = pool.submit(_run_prep)
                        break

            _kick_prefetch()

            while True:
                now = time.perf_counter()
                if now >= deadline - ending_reserve:
                    break
                unfinished = [st for st in active if st.remaining]
                if not unfinished:
                    break
                st = min(unfinished, key=lambda s: s.vft())
                cand = st.next_candidate()
                if cand is None:
                    break
                st.remaining.remove(cand)
                _kick_prefetch()

                t_step = time.perf_counter()
                compile_ms = 0.0
                try:
                    prepared = None
                    if cand.prepare is not None:
                        fut = st.prep_futures.get(cand.id)
                        if fut is not None:
                            prepared = fut.result()
                            compile_s = st.prep_times.get(cand.id, 0.0)
                        else:
                            t_p = time.perf_counter()
                            prepared = cand.prepare()
                            compile_s = time.perf_counter() - t_p
                        compile_ms = compile_s * 1e3
                        st.observed_compile_s = max(st.observed_compile_s, compile_s)

                    out, ms, mem = _measure_candidate(
                        cand,
                        st.args,
                        st.kwargs,
                        sync=st.unit.sync,
                        allocated_bytes=st.unit.allocated_bytes,
                        warmup_runs=st.unit.warmup_runs,
                        timed_runs=st.unit.timed_runs,
                        prepared=prepared,
                    )
                    extra = st.unit.extra_metrics(st.ref_out, out) if st.unit.extra_metrics is not None else {}
                    obs = compare_outputs(
                        st.ref_out,
                        out,
                        governing_dtype=st.unit.governing_dtype,
                        extra=extra,
                    )
                    alike_ok = self._check_alike(st, cand, prepared)
                    ok, _ = admit(obs, prof)
                    ev = CandidateEvidence(
                        id=cand.id,
                        params=dict(cand.params),
                        is_reference=False,
                        latency_ms=ms,
                        compile_ms=compile_ms,
                        memory_bytes=mem,
                        observation=obs,
                        alike_ok=alike_ok,
                    )
                    st.evidence.append(ev)
                    if ok and alike_ok is not False and ms < st.incumbent_ms:
                        st.incumbent_ms = ms
                        st.incumbent_id = cand.id
                        st.promoted_chain.append(cand.id)
                except Exception as exc:
                    st.evidence.append(
                        CandidateEvidence(
                            id=cand.id,
                            params=dict(cand.params),
                            is_reference=False,
                            compile_ms=compile_ms,
                            failed=True,
                            error=f"{type(exc).__name__}: {str(exc)[:180]}",
                        )
                    )
                st.effort_s += time.perf_counter() - t_step

        # Ending settlement: atomically persist evidence + choice for every unit
        for st in active:
            ev_rec = EvidenceRecord(
                key=st.unit.cache_key,
                reference_id=st.unit.reference.id,
                candidates=st.evidence,
                promoted_chain=st.promoted_chain,
                tie_prefer=list(st.unit.tie_prefer),
                max_memory_overhead_bytes=st.unit.max_memory_overhead_bytes,
            )
            results[st.unit.unit_id] = self.cache.save(ev_rec, prof, near_factor=near_factor)

        return results

    @staticmethod
    def _check_alike(st: _UnitState, cand: CandidateSpec, prepared: Any) -> bool | None:
        if not cand.alike_group or not st.unit.alike_inputs:
            return None
        outputs = []
        for make_in in st.unit.alike_inputs:
            a, kw = make_in()
            outputs.append(_call_with_inputs(cand.fn, a, kw, prepared))
        if len(outputs) < 2:
            return True
        # Compare row 0 of every batch size against the first (e.g. M=1 vs M=8 row 0)
        base_arr, base_dt, _ = _extract_array(outputs[0])
        base_row0 = base_arr[0:1] if base_arr.ndim >= 1 else base_arr
        for other in outputs[1:]:
            o_arr, o_dt, _ = _extract_array(other)
            if o_dt != base_dt:
                return False
            other_row0 = o_arr[0:1] if o_arr.ndim >= 1 else o_arr
            obs = compare_outputs(base_row0, other_row0, governing_dtype=base_dt)
            if not obs.bit_exact:
                return False
        return True
