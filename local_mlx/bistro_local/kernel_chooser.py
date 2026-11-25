"""Choose a reversible model kernel from synchronized replays of the built-in path."""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from statistics import median
from threading import RLock
from typing import Any

from .perf.measurement import Measurement
from .perf.trace import TERMS, account, bound, trace
from .tuner import (ALIGNMENT, BIT_EXACT, STANDARD, _atomic_write_bytes, _extract_array,
                    admit, alignment_receipt, compare_alignment, compare_outputs)


@dataclass(frozen=True)
class ModelKey:
    repo: str
    revision: str
    device: str
    versions: Mapping[str, str]
    workload: Any


@dataclass(frozen=True)
class Candidate:
    id: str
    label: str
    version: str
    install: Callable[[Any], Callable[[], None]]
    setup_seconds: Sequence[tuple[str, float]] = ()
    hook_safe: bool = False
    bit_exact: bool = False
    deploy: Callable[[Any], Callable[[], None]] | None = None
    targets: tuple[str, ...] = ()
    expected_reduction: float = 0.
    workloads: Mapping = field(default_factory=dict)
    preflight: Callable[[], Mapping] | None = None


@dataclass(frozen=True)
class Replay:
    outputs: Any
    tokens: Any
    seconds: float
    units: int
    metrics: Mapping[str, Any] = field(default_factory=dict)
    gradients: Any = None
    trace: Mapping | Sequence[Mapping] | None = None
    history: Any = None


@dataclass(frozen=True)
class Case:
    name: str
    run: Callable[[Any], Replay]
    mode: str = "inference"
    workload: Mapping | Sequence[Mapping] | None = None
    teacher_force: Callable[[Any, list[int]], Replay] | None = None


_BUILTIN = "builtin"
_LABEL = "Built-in"
_MIN_GAIN = 1.05
_HOOKS = ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks")


def _hooked(modules) -> bool:
    torch_module = sys.modules.get("torch.nn.modules.module")
    return any(getattr(torch_module, "_global" + name, None) for name in _HOOKS) or any(
        # The dispatch is inside the root's forward, so its __call__ still
        # runs root instrumentation. A patched forward could skip descendants.
        getattr(module, name, None) for module in modules[1:] for name in _HOOKS
    )


def exact_forward(model) -> bool:
    """Activation reads and edits require Built-in arithmetic throughout the model."""
    return bool(getattr(model, "_bistro_interp_hooks", 0))


def _noop():
    pass


def _install(model, candidate):
    if candidate.hook_safe:
        return candidate.install(model)
    if not callable(getattr(model, "modules", None)) or not callable(getattr(model, "forward", None)):
        raise ValueError("This model has no hook-aware forward boundary")

    # Keep the wrapper above both forwards. Hooks can be attached after load.
    # An arm that replaces modules has no stable hook boundary to guard.
    boundary = tuple(model.modules())
    before = vars(model).get("forward")
    plain = model.forward
    patched = None
    restore = None
    failed = False
    lock = RLock()

    def reset_forward():
        if before is None:
            vars(model).pop("forward", None)
        else:
            model.forward = before

    def arm():
        nonlocal patched, restore
        reset_forward()
        undo = candidate.install(model)
        if tuple(map(id, model.modules())) != tuple(map(id, boundary)):
            try:
                undo()
            except Exception as exc:
                raise _RestoreFailure(candidate.id) from exc
            raise ValueError("The candidate replaces a hookable module")
        patched, restore = model.forward, undo

    def disarm():
        nonlocal patched, restore
        if restore is not None:
            restore()
        patched = restore = None
        reset_forward()

    def guarded(*args, **kwargs):
        nonlocal failed
        with lock:
            if _hooked(boundary):
                disarm()
            elif restore is None and not failed:
                try:
                    arm()
                except _RestoreFailure:
                    raise
                except Exception:
                    failed = True
                    reset_forward()
            model.forward = guarded
            return (patched or plain)(*args, **kwargs)

    if not _hooked(boundary):
        arm()
    model.forward = guarded

    def undo():
        with lock:
            disarm()

    return undo


def activate(model, choice, arms: Sequence[Candidate]) -> Callable[[], None]:
    """Apply only the exact candidate version in an admitted receipt."""
    candidate = next((c for c in arms if c.id == choice.get("winner") and c.version == choice.get("version")), None)
    if candidate is None:
        if choice.get("winner") != _BUILTIN:
            choice.update(winner=_BUILTIN, label=_LABEL, version="", activation_error="Candidate version changed")
        return _noop
    try:
        if candidate.preflight is not None and not _probe(candidate)["ok"]:
            raise RuntimeError("The isolated candidate probe failed")
        if candidate.deploy is not None:
            candidate = replace(candidate, install=candidate.deploy)
        return _install(model, candidate)
    except _RestoreFailure:
        raise
    except Exception as exc:
        choice.update(winner=_BUILTIN, label=_LABEL, version="", activation_error=str(exc))
        return _noop


def _cache_path(root, key, arms, cases, repeats, machine, measurement, probes=None):
    if root is None or not key.revision:
        return None
    payload = {
        "schema": 2,
        "model": asdict(key),
        "arms": [(c.id, c.label, c.version, c.hook_safe, c.bit_exact) for c in arms],
        "cases": [(case.name, case.mode, case.teacher_force is not None) for case in cases],
        "repeats": repeats,
    }
    if machine is not None or any(c.targets for c in arms) or any(c.workload for c in cases):
        payload.update(schema=5, targets=[(c.targets, c.expected_reduction) for c in arms],
                       work=[case.workload for case in cases],
                       machine={k: machine.get(k) for k in ("device", "versions", "rates")} if machine else None)
    if measurement is not None or any(c.workloads for c in arms):
        payload.update(schema=7, measurement=asdict(measurement) if measurement else None,
                       candidate_workloads=[c.workloads for c in arms])
    if probes:
        payload["preflights"] = {name: verdict.get("fingerprint") for name, verdict in probes.items()}
    payload.update(schema=8, alignment=ALIGNMENT.to_dict())
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return Path(root) / f"model-chooser-v{payload['schema']}" / (digest + ".json")


def _phases(value):
    if value is None:
        return ()
    return (value,) if isinstance(value, Mapping) else value


def phase_accounts(samples, workloads=(), machine=None):
    estimates = {work["phase"]: work for work in _phases(workloads)}
    result = {}
    for row in _phases(samples):
        sample = trace(row)
        phase = sample["phase"]
        if phase in result:
            raise ValueError(f"Duplicate trace phase: {phase}")
        estimate = estimates.get(phase, {"phase": phase, "tokens": sample["tokens"]})
        # When the plan lacks a count, use the count of completed work from
        # this arm to estimate its resource floor. Keep explicit workload
        # requirements and mixed-stage schedules as authored.
        measured = {}
        if not estimate.get("stages"):
            pairs = [("launches", "launches"), ("io_bytes", "disk_bytes"), ("page_cache_bytes", "page_cache_bytes")]
            if estimate.get("sync_kind"):
                pairs.append(("syncs", "syncs"))
            for key, count in pairs:
                value = sample["counts"][count]
                if estimate.get(key) is None and value is not None:
                    measured[key] = value
        source = estimate.get("source") or "No checkpoint estimate"
        if measured:
            source += " · observed counts for " + ", ".join(measured)
        result[phase] = account(sample, bound({**estimate, **measured, "source": source}, machine))
    return result


def _record(result, case, machine):
    if not math.isfinite(result.seconds) or result.seconds <= 0 or result.units <= 0:
        raise ValueError("Replay needs a positive synchronized duration and work count")
    record = {"seconds": result.seconds, "units": result.units, "units_per_s": result.units / result.seconds,
              "metrics": json.loads(json.dumps(dict(result.metrics), allow_nan=False))}
    if result.trace is not None:
        samples = [trace(row) for row in _phases(result.trace)]
        copy = sum(row["wall_s"] for row in samples)
        if copy - result.seconds > max(1e-6, result.seconds * .001):
            raise ValueError("Trace phases overlap or exceed replay time")
        record.update(trace=samples, performance=phase_accounts(samples, case.workload, machine))
    return record


class _ContractViolation(ValueError):
    def __init__(self, reason, evidence=None):
        super().__init__(reason)
        self.evidence = evidence


def _token_ids(tokens):
    if tokens is None:
        raise ValueError("Inference replay did not capture the reference token stream")
    ids, _, _ = _extract_array(tokens)
    if not ids.size or ids.dtype.kind not in "iu":
        raise ValueError("Inference replay needs a nonempty integer token stream")
    return ids.reshape(-1).tolist()


def _compare(reference, result, case, candidate):
    profile = BIT_EXACT if candidate is None or candidate.bit_exact else STANDARD
    if result.units != reference.units:
        raise _ContractViolation("Work count differs from built-in")
    if case.mode == "inference" and not profile.bit_exact:
        expected = _token_ids(reference.tokens)
        actual = _token_ids(result.history if result.history is not None else result.tokens)
        # Only tokens consumed by a subsequent forward affect its logits.
        # Older fixed-input fixtures can supply a matching natural prefix.
        if len(expected) != len(actual) or expected[:-1] != actual[:-1]:
            raise _ContractViolation("Logits must be replayed on the same token history")
        if case.teacher_force is not None and result.history is None:
            raise ValueError("Candidate replay did not attest to the forced history")
        measured = compare_alignment(reference.outputs, result.outputs)
        reading = alignment_receipt(measured)
        evidence = {"outputs": measured.to_dict(), "alignment": reading}
        if not reading["aligned"]:
            raise _ContractViolation(reading["reason"], evidence)
        if case.teacher_force is not None and not measured.extra["rows"] == len(expected) == reference.units:
            raise _ContractViolation("Alignment needs one distribution per emitted token", evidence)
        return evidence
    if case.mode == "inference" or reference.tokens is not None:
        _token_ids(reference.tokens)
        tokens = compare_outputs(reference.tokens, result.tokens)
        if tokens.element_count == 0:
            raise ValueError("Greedy tokens were not captured")
        if not admit(tokens, BIT_EXACT)[0]:
            raise _ContractViolation("Greedy tokens differ from built-in")
    pairs = {"outputs": (reference.outputs, result.outputs)}
    if case.mode == "training":
        pairs["gradients"] = (reference.gradients, result.gradients)
    observations = {}
    for name, (expected, actual) in pairs.items():
        if expected is None or actual is None:
            raise ValueError(f"No {name} oracle")
        group = (expected.items() if isinstance(expected, dict) and expected and isinstance(actual, dict) and
                 expected.keys() == actual.keys() else [(None, expected)])
        for key, expected_output in group:
            detail = f"{name}.{key}" if key is not None else name
            measured = compare_outputs(expected_output, actual[key] if key is not None else actual)
            ok, reason = admit(measured, profile)
            if measured.element_count == 0:
                raise ValueError(f"No {detail} oracle")
            if not ok:
                raise _ContractViolation(f"{detail}: {reason}")
            observations[detail] = measured.to_dict()
    return observations


@contextmanager
def _trial(model, candidate, row):
    if candidate and candidate.preflight is not None:
        verdict = row.get("probe") or _probe(candidate)
        row["probe"] = verdict
        if not verdict["ok"]:
            raise RuntimeError(verdict["reason"])
    start = time.perf_counter()
    undo = _install(model, candidate) if candidate else _noop
    if candidate and "patch_seconds" not in row:
        row["patch_seconds"] = time.perf_counter() - start
    try:
        yield
    finally:
        try:
            undo()
        except Exception as exc:
            # At this point the reference may be contaminated. Stop the entire
            # run and let its owner discard the model instead of caching a winner.
            raise _RestoreFailure(candidate.id if candidate else _BUILTIN) from exc


class _RestoreFailure(RuntimeError):
    pass


def _probe(candidate):
    try:
        result = dict(candidate.preflight())
        return {**result, "ok": result.get("ok") is True,
                "reason": str(result.get("reason") or "Isolated candidate probe did not pass")}
    except Exception as exc:
        return {"ok": False, "reason": f"Isolated candidate probe failed: {type(exc).__name__}: {exc}"}


def _run(model, cases, row, *, first, reference=None, candidate=None, machine=None, lead=False):
    results = {}
    with _trial(model, candidate, row):
        for case in cases:
            baseline = reference[case.name] if reference is not None else None
            force = (case.teacher_force if case.mode == "inference" and baseline is not None
                     and candidate is not None and not candidate.bit_exact else None)
            ids = _token_ids(baseline.tokens) if force else None
            run = (lambda: force(model, ids)) if force else (lambda: case.run(model))
            if lead:
                run()
            result = run()
            work = candidate.workloads.get(case.name) if candidate else None
            rec = _record(result, replace(case, workload=work) if work is not None else case, machine)
            entry = row["cases"][case.name]
            if first:
                entry["first"] = rec
            else:
                entry["samples"].append(rec)
            if baseline is not None:
                try:
                    rec["oracle"] = _compare(baseline, result, case, candidate)
                except _ContractViolation as exc:
                    if exc.evidence is not None:
                        rec["oracle"] = exc.evidence
                    raise
            results[case.name] = result
    return results


def measure_family(model, settings, current, apply, measure):
    """Reversibly time admitted settings at the same model boundary as model arms."""
    before = current(model)
    rows = {}
    for setting in settings:
        def install(model, setting=setting):
            # The caller's oracle has already exercised each setting.
            apply(model, setting)
            return lambda: apply(model, before)

        arm = Candidate(setting, setting, "", install, hook_safe=True)
        with _trial(model, arm, {}):
            rows[setting] = measure(setting)
    return rows


def pick_latency(scores, prefer=(), factor=1.05):
    if not scores:
        return None
    fastest = min(scores, key=scores.get)
    return next((key for key in prefer if key in scores and scores[key] <= scores[fastest] * factor), fastest)


def _opportunity(entry, targets):
    return sum(max(0., terms["gap_s_per_token"] or 0.) * phase["tokens"]
               for phase in entry.get("performance", {}).values()
               for name, terms in phase["terms"].items() if name in targets)


def _target_delta(before, after, targets):
    """Compare attributable costs for the same phases and emitted work."""
    improvements = []
    for phase, base in before.get("performance", {}).items():
        modified = after.get("performance", {}).get(phase)
        for term in targets:
            a = base["terms"][term]
            positive = a["gap_s_per_token"] is not None and a["gap_s_per_token"] > 0
            if not modified or modified["tokens"] != base["tokens"]:
                if positive:
                    return None
                continue
            b = modified["terms"][term]
            measured_a, measured_b = a["measured_s_per_token"], b["measured_s_per_token"]
            if None in (measured_a, measured_b):
                if positive:
                    return None
                continue
            delta = measured_a - measured_b
            # Count a saving only where the independent bound indicated a gap.
            improvements.append((delta if positive else min(0., delta)) * base["tokens"])
    return sum(improvements) if improvements and _opportunity(before, targets) else None


def _planned_saving(candidate, baseline, machine):
    """Spread over the declared cases. Partial prices cannot rank a whole trial."""
    total = 0.
    if set(candidate.workloads) != set(baseline):
        return None
    for name, row in baseline.items():
        before = row["first"].get("performance", {})
        after = {work["phase"]: bound(work, machine) for work in _phases(candidate.workloads[name])}
        if not before or set(before) != set(after):
            return None
        for phase, target in after.items():
            ref = before[phase]
            secs = ref["wall_floor_s_per_token"]
            if secs is None or target["wall_floor_s"] is None or ref["tokens"] != target["tokens"]:
                return None
            total += secs * ref["tokens"] - target["wall_floor_s"]
    return total


def _paired_gains(before, after):
    return [b["units_per_s"] / a["units_per_s"] for a, b in zip(before["samples"], after["samples"])]


def choose(model, key: ModelKey, arms: Sequence[Candidate], cases: Sequence[Case], *,
           cache_dir=None, repeats=3, machine=None, measurement: Measurement | None = None) -> dict:
    """Measure plain/speculative workloads independently and require a gain in each."""
    arms, cases = tuple(arms), tuple(cases)
    ids = [_BUILTIN, *(c.id for c in arms)]
    if len(ids) != len(set(ids)) or not cases or len({c.name for c in cases}) != len(cases) or repeats < 2:
        raise ValueError("Supply unique candidate IDs, unique cases and at least two repeats")
    if any(c.mode not in ("inference", "training") for c in cases):
        raise ValueError("Case mode must be inference or training")
    if any(set(c.targets) - set(TERMS) or not 0 <= c.expected_reduction <= 1 for c in arms):
        raise ValueError("Candidates require known target terms and a fractional reduction from 0 to 1")
    receipt = {"winner": _BUILTIN, "label": _LABEL, "version": "", "rows": [], "cached": False}
    if machine or any(case.workload for case in cases):
        receipt["workloads"] = {case.name: case.workload for case in cases if case.workload}
    if machine:
        receipt["machine"] = machine
    if measurement:
        receipt["measurement"] = asdict(measurement)
    probes = {candidate.id: _probe(candidate) for candidate in arms if candidate.preflight is not None}
    cache = _cache_path(cache_dir, key, arms, cases, repeats, machine, measurement, probes)
    if cache is not None and all(v["ok"] for v in probes.values()):
        try:
            cached = json.loads(cache.read_text())
            if isinstance(cached, dict) and cached.get("winner") in ids and isinstance(cached.get("rows"), list):
                for row in cached["rows"]:
                    if row["id"] in probes:
                        row["probe"] = probes[row["id"]]
                return {**cached, "cached": True, **({"machine": machine} if machine else {})}
        except (OSError, ValueError):
            pass

    for candidate in (None, *arms):
        row = {
            "id": candidate.id if candidate else _BUILTIN, "label": candidate.label if candidate else _LABEL,
            "setup_seconds": dict(candidate.setup_seconds) if candidate else {},
            "cases": {case.name: {"samples": []} for case in cases},
        }
        if candidate and candidate.workloads:
            row["workloads"] = candidate.workloads
        if candidate and candidate.id in probes:
            verdict = probes[candidate.id]
            row["probe"] = verdict
            if not verdict["ok"]:
                row.update(outcome="failed", reason=verdict["reason"])
        receipt["rows"].append(row)
    base, *rows = receipt["rows"]
    active = list(zip(arms, rows))
    targeted = bool(measurement) or any(c.targets or c.workloads for c in arms)
    deadline = time.perf_counter() + measurement.budget_s if measurement else math.inf
    # Warm K2 pairs alternate which side of the candidate block gets the
    # timed reference. The previous oracle outputs remain valid for the same
    # repeatable case until the next built-in replay replaces them.
    reference = None
    deadline_reached = False
    for round_index in range(-1, measurement.looks[-1] if measurement else repeats):
        if time.perf_counter() >= deadline:
            deadline_reached = True
            break
        first = round_index < 0
        scheduled = {
            candidate.id: [case for case in cases if row["cases"][case.name].get("decision", "open") == "open"]
            for candidate, row in active if "reason" not in row and not row.get("decided")
        }
        live_cases = [case for case in cases if first or not measurement or
                      any(case in group for group in scheduled.values())]
        if not live_cases:
            break
        lead = measurement is not None and not first
        reference_last = targeted and not first and round_index % 2 == 0
        if not reference_last:
            try:
                reference = _run(model, live_cases, base, first=first, machine=machine, lead=lead)
            except (ValueError, RuntimeError, TypeError, OSError) as exc:
                base.update(reason=f"Built-in replay failed: {exc}", outcome="failed")
                return receipt
        if first and targeted:
            for candidate, row in active:
                if not candidate.targets and not candidate.workloads:
                    continue
                window = sum(_opportunity(entry["first"], candidate.targets) for entry in base["cases"].values())
                setup = sum(dict(candidate.setup_seconds).values())
                modeled = _planned_saving(candidate, base["cases"], machine)
                saving = max(0., modeled) if modeled is not None else window * candidate.expected_reduction
                row.update(targets=candidate.targets, estimated_saving_s_per_replay=saving,
                           whole_step_saving_s=modeled,
                           estimated_replays_to_repay_setup=setup / saving if saving else None)
            active.sort(key=lambda pair: pair[1].get("estimated_saving_s_per_replay", 0.)
                        / (1. + sum(pair[1]["setup_seconds"].values())), reverse=True)
            receipt["trial_order"] = [candidate.id for candidate, _ in active]
        ordered = active if round_index % 2 else list(reversed(active))
        for candidate, row in ordered:
            todo = scheduled.get(candidate.id, ())
            if not todo:
                continue
            if time.perf_counter() >= deadline:
                deadline_reached = True
                continue
            try:
                _run(model, todo, row, first=first, reference=reference, candidate=candidate, machine=machine,
                     lead=lead)
            except _RestoreFailure:
                raise
            except _ContractViolation as exc:
                row.update(reason=str(exc), outcome="contract_violated")
            except Exception as exc:
                row.update(reason=f"{type(exc).__name__}: {exc}", outcome="failed")
        if reference_last:
            try:
                reference = _run(model, live_cases, base, first=False, machine=machine, lead=lead)
            except (ValueError, RuntimeError, TypeError, OSError) as exc:
                base.update(reason=f"Built-in replay failed: {exc}", outcome="failed")
                return receipt
        if measurement and round_index + 1 in measurement.looks:
            for row in rows:
                if "reason" in row or row.get("decided"):
                    continue
                decisions = []
                for name, entry in row["cases"].items():
                    if entry.get("decision", "open") == "open":
                        entry["decision"] = measurement.interval(_paired_gains(base["cases"][name], entry))["decision"]
                    decisions.append(entry["decision"])
                row["decided"] = "below" in decisions or "open" not in decisions

    scores = {}
    for candidate, row in active:
        if "reason" in row:
            continue
        gains = []
        intervals = []
        savings = []
        for case in cases:
            entry = row["cases"][case.name]
            before = base["cases"][case.name]
            ours = [r["units_per_s"] for r in entry["samples"]]
            pairs = _paired_gains(before, entry)
            entry["median_units_per_s"] = median(ours) if ours else None
            entry["paired_gain"] = median(pairs) if pairs else None
            if measurement:
                entry["gain_interval"] = measurement.interval(pairs)
                entry["decision"] = entry["gain_interval"]["decision"]
                intervals.append(entry["decision"])
                if entry["gain_interval"]["median"] is not None:
                    entry["paired_gain"] = entry["gain_interval"]["median"]
            gains.append(entry["paired_gain"])
            if candidate.targets and pairs:
                paired = [_target_delta(a, b, candidate.targets)
                          for a, b in zip(before["samples"], entry["samples"])]
                entry["target_saving_s_per_replay"] = median(paired) if None not in paired else None
                savings.append(entry["target_saving_s_per_replay"])
        row["worst_gain"] = min(gains) if None not in gains else None
        if measurement:
            stopped = deadline_reached and any(entry["decision"] == "open" and
                                               len(entry["samples"]) < measurement.looks[-1]
                                               for entry in row["cases"].values())
            status = measurement.outcome(intervals, deadline=stopped)
            reasons = {"excluded": "A paired workload regressed beyond noise",
                       "eligible": "Oracle passed and every paired workload improved beyond noise",
                       "pending": "A paired interval includes equal speed",
                       "unresolved": "The last scheduled look left at least one paired interval open",
                       "budget_expired": "The deadline arrived before every paired interval could be decided"}
            row.update(outcome=status, reason=reasons[status])
            if status == "eligible":
                scores[candidate.id] = 1. / row["worst_gain"]
            continue
        failures = []
        if min(gains) <= _MIN_GAIN:
            failures.append("No repeatable end-to-end gain in every case")
        if candidate.targets:
            known = [value for value in savings if value is not None]
            if not known or sum(known) <= 0 or any(value < 0 for value in known):
                failures.append("No measured reduction of a targeted gap")
        if failures:
            row.update(reason=" · ".join(failures), outcome="pending" if candidate.targets else "excluded")
            continue
        row.update(reason="Admitted", outcome="eligible")
        scores[candidate.id] = 1. / min(gains)
    winner = pick_latency(scores, factor=1.)
    if winner:
        selected = next(c for c in arms if c.id == winner)
        receipt.update(winner=selected.id, label=selected.label, version=selected.version)
        next(row for row in rows if row["id"] == winner)["outcome"] = "kept"
    for entry in base["cases"].values():
        entry["median_units_per_s"] = median(r["units_per_s"] for r in entry["samples"]) if entry["samples"] else None
    if cache is not None and (not measurement or all(row["outcome"] in (
        "kept", "eligible", "excluded", "contract_violated", "pending"
    ) for row in rows)):
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write_bytes(cache, json.dumps(receipt, allow_nan=False).encode())
        except (OSError, ValueError):
            pass
    return receipt
