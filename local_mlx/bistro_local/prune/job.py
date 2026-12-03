"""The prune job's child-side work: score, remove, write, compare. Runs inside the shared GPU lease.

Events: `scores` (per-block scores and the chosen removals, or per-expert usage), `prune-compare` (the
original / pruned / healed comparison with answers, KL and a perplexity slice), plus the usual stage/log/artifact.
`prune_info.json` lands beside the weights with everything a compare or heal pass needs.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from ..merge import probe, wsl
from ..merge.jobs import _out
from . import corpus, expert, registry, scores, surgery, wanda


def _resolve(base: str) -> Path:
    return wsl.resolve(base)


def _calibration(handle, spec: dict) -> list[list[int]]:
    cal = spec.get("calibration") or {}
    return scores.windows(handle.tok, int(cal.get("samples", 4)), int(cal.get("tokens", 128)),
                          int(cal.get("seed", 0)))


def _holdout(handle, spec: dict) -> list[list[int]]:
    """The perplexity slice: held-out text the healing corpus never includes."""
    cal = spec.get("calibration") or {}
    return scores.holdout_windows(handle.tok, int(cal.get("samples", 4)), int(cal.get("tokens", 128)),
                                  int(cal.get("seed", 0)))


def _perplexities(handle, windows_ids: list[list[int]]) -> dict:
    nll = sum(handle.nll(ids) for ids in windows_ids) / max(1, len(windows_ids))
    return {"nll": nll, "perplexity": math_exp(nll)}


def math_exp(x):
    import math
    return math.exp(min(x, 700.0))


def _size(path: Path) -> dict:
    bytes_ = sum(f.stat().st_size for f in path.glob("*.safetensors") if f.is_file())
    return {"bytes": bytes_, "size_text": _fmt(bytes_)}


def _fmt(n: int) -> str:
    for unit, div in (("B", 1), ("KB", 1024), ("MB", 1024 ** 2), ("GB", 1024 ** 3), ("TB", 1024 ** 4)):
        if n < 1024 * div or unit == "TB":
            return f"{n / div:.2f} {unit}"
    return f"{n} B"


def _model_row(folder: Path, framework: str, device: str, prompts: list[str],
               windows_ids: list[list[int]], max_new_tokens: int, label: str) -> dict:
    """One model's answers, KL source logps and perplexity, loaded and freed within the call."""
    handle = scores.load_handle(folder, framework, device)
    try:
        rows = handle.answers(prompts, max_new_tokens=max_new_tokens) if prompts else []
        ppl = _perplexities(handle, windows_ids)
        return {"label": label, "path": str(folder), "rows": rows, **ppl, **_size(folder)}
    finally:
        handle.free()


def _compare_event(spec: dict, emit, *, original: Path, pruned: Path, healed: Path | None = None,
                   prompts: list[str], sets: list[str], ppl_windows: list[list[int]]) -> None:
    framework = spec.get("framework") or "auto"
    device = spec.get("device") or "auto"
    max_new = int(spec.get("max_new_tokens") or 80)
    pairs = [(original, "original"), (pruned, "pruned")]
    if healed is not None:
        pairs.append((healed, "healed"))
    emit("stage", text="original model answers")
    rows = [_model_row(original, framework, device, prompts, ppl_windows, max_new, "original")]
    for folder, label in pairs[1:]:
        emit("stage", text=f"{label} model answers")
        rows.append(_model_row(folder, framework, device, prompts, ppl_windows, max_new, label))
    base = rows[0]["rows"]
    table = []
    for i, (prompt, set_) in enumerate(zip(prompts, sets)):
        row = {"prompt": prompt, "set": set_, "models": {}}
        for m in rows:
            text = m["rows"][i]["text"]
            row["models"][m["label"]] = {"text": text, "kl": probe.kl([base[i]], [m["rows"][i]])[0]}
        table.append(row)
    emit("prune-compare", models=[{k: m[k] for k in ("label", "path", "perplexity", "nll", "bytes", "size_text")}
                                  for m in rows], rows=table,
         calibration={"windows": len(ppl_windows), "holdout": True})


def _parse_blocks(text: str) -> list[int]:
    out = []
    for part in str(text or "").split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, _, b = part.partition("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def run(spec: dict, emit) -> None:
    mode = spec.get("mode") or "run"
    if mode == "compare":
        return _compare(spec, emit)
    base_dir = _resolve(spec["base"])
    framework = spec.get("framework") or "auto"
    device = spec.get("device") or "auto"
    method = spec["method"]
    emit("stage", text=f"loading {base_dir.name} ({framework}) to score")
    handle = scores.load_handle(base_dir, framework, device)
    try:
        windows_ids = _calibration(handle, spec)
        holdout = _holdout(handle, spec)
        emit.log(f"calibration: {len(windows_ids)} windows of {len(windows_ids[0])} tokens from the built-in corpus")
        goal = list(spec.get("goal_prompts") or [])
        keep = list(spec.get("keep_prompts") or [])
        prompts = goal + keep
        sets = ["goal"] * len(goal) + ["keep"] * len(keep)
        if method == "depth":
            removed = _depth(spec, handle, base_dir, emit, windows_ids)
            surgery_report = None if mode == "score" else removed
        elif method == "wanda":
            if framework == "mlx":
                raise ValueError("Wanda scores with torch: switch Framework to torch (or auto on a torch model)")
            changed, report = wanda.prune(handle, float((spec.get("wanda") or {}).get("sparsity", 0.5)),
                                          (spec.get("wanda") or {}).get("pattern", "unstructured"), windows_ids)
            emit("scores", method="wanda", tensors=report,
                 sparsity=float(sum(t["sparsity"] * 1 for t in report) / max(1, len(report))))
            out = _out(spec["name"])
            emit("stage", text="writing the pruned checkpoint")
            emit.log(f"{len(changed)} tensors pruned, {sum(t.numel() for t in changed.values()):,} entries")
            if mode == "score":
                return
            man = surgery.write_masked(base_dir, out, changed, log=emit.log)
            emit("stage", text=f"zeroed {man['zeroed_entries']:,} entries across {man['changed_tensors']} tensors")
            _finish(spec, emit, base_dir, out, goal, keep, prompts, sets, holdout, framework, device,
                    extra={"method": "wanda", "pattern": (spec.get("wanda") or {}).get("pattern", "unstructured"),
                           "sparsity": float((spec.get("wanda") or {}).get("sparsity", 0.5)),
                           "tensors": report, **man})
            return
        elif method == "expert":
            if framework == "mlx":
                raise ValueError("Expert pruning scores with torch: switch Framework to torch")
            usage = expert.measure(handle, windows_ids)
            keep = int((spec.get("expert") or {}).get("keep") or usage["experts"])
            drop = expert.drop_experts(usage, keep)
            emit("scores", method="expert", usage=usage["usage"], share=usage["share"], drop=drop,
                 experts=usage["experts"], keep=keep)
            if mode == "score":
                return
            out = _out(spec["name"])
            emit("stage", text="removing the least-used experts")
            man = surgery.remove_experts(base_dir, out, drop, log=emit.log)
            emit("stage", text=f"removed experts {drop}, kept {man['experts_after']} of {man['experts_before']}")
            _finish(spec, emit, base_dir, out, goal, keep, prompts, sets, holdout, framework, device,
                    extra={"method": "expert", "usage": usage["usage"], "share": usage["share"], "drop": drop, **man})
            return
        if mode == "score":
            return
        out = _out(spec["name"])
        emit("stage", text="removing the chosen blocks")
        man = surgery.remove_layers(base_dir, out, surgery_report, log=emit.log)
        emit("stage", text=f"removed blocks {surgery_report}: {man['removed_params']:,} of "
                           f"{man['removed_params'] + man['kept_params']:,} parameters")
        _finish(spec, emit, base_dir, out, goal, keep, prompts, sets, holdout, framework, device,
                extra={"method": "depth", **man})
    finally:
        handle.free()


def _depth(spec: dict, handle, base_dir: Path, emit, windows_ids: list[list[int]]) -> list[int]:
    d = spec.get("depth") or {}
    criterion = d.get("criterion") or "block_influence"
    explicit = _parse_blocks(d.get("blocks") or "")
    n = int(d.get("n") or 6)
    L = len(handle.states(windows_ids[0])) - 1
    emit.log(f"{L} blocks, criterion {criterion}")
    if explicit:
        if max(explicit) >= L:
            raise ValueError(f"Blocks run 0–{L - 1}; the chosen set is out of range")
        removed = explicit
        emit("scores", method="depth", criterion=criterion, layers=L, removed=explicit, scores=[])
        return removed
    if criterion == "block_influence":
        bi = scores.block_influence(handle, windows_ids)
        removed = scores.remove_for_criterion(bi, L, criterion, n)
        emit("scores", method="depth", criterion=criterion, layers=L, scores=[round(x, 5) for x in bi],
             removed=removed, block_params=None)
    elif criterion == "angular":
        if n >= L:
            raise ValueError(f"A run of {n} blocks needs at least {n + 1} blocks; this model has {L}")
        runs = scores.angular_runs(handle, windows_ids, n)
        removed = scores.remove_for_criterion(runs, L, criterion, n)
        emit("scores", method="depth", criterion=criterion, layers=L, runs=runs, removed=removed)
    else:
        if n >= L:
            raise ValueError(f"Cannot remove {n} of {L} blocks")
        removed = scores.remove_for_criterion([], L, criterion, n)
        emit("scores", method="depth", criterion=criterion, layers=L, removed=removed)
    return removed


def _finish(spec: dict, emit, base_dir: Path, out: Path, goal, keep, prompts, sets, holdout,
            framework: str, device: str, *, extra: dict) -> None:
    emit("stage", text="comparing the pruned model with the original")
    _compare_event(spec, emit, original=base_dir, pruned=out, prompts=prompts, sets=sets, ppl_windows=holdout)
    created = time.strftime("%Y-%m-%dT%H:%M:%S")
    info = {"base": spec["base"], "framework": framework, "prompts": prompts, "goal": goal, "keep": keep,
            "created": created, "healing": "depth" if extra.get("method") == "depth" else None, **extra}
    registry.write_info(out, info)
    emit("artifact", path=str(out), metadata={"prune": {k: info[k] for k in ("method", "framework", "base", "created")}},
         **{k: info[k] for k in ("method", "removed_params", "kept_params") if k in info})


def _compare(spec: dict, emit) -> None:
    models = list(spec["models"])
    original = _resolve(spec["base"])
    pruned, healed = _resolve(models[0]), _resolve(models[1])
    goal = list(spec.get("goal_prompts") or [])
    keep = list(spec.get("keep_prompts") or [])
    prompts = goal + keep
    sets = ["goal"] * len(goal) + ["keep"] * len(keep)
    framework = spec.get("framework") or "auto"
    device = spec.get("device") or "auto"
    handle = scores.load_handle(original, framework, device)
    try:
        holdout = _holdout(handle, spec)
    finally:
        handle.free()
    _compare_event(spec, emit, original=original, pruned=pruned, healed=healed, prompts=prompts, sets=sets,
                   ppl_windows=holdout)
    emit("stage", text="comparison finished")
