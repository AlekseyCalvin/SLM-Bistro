"""Automatic, adaptive speculative decoding for every local runtime.

`auto` is the default the local edition applies at load: the best lossless
proposer this model and machine can run, in this order — the checkpoint's own
MTP heads, a matched draft model or trained block drafter, self-speculation,
then n-gram prompt lookup. Prompt lookup is the floor: it adds no weights and
is lossless for any cache that can roll a rejected draft back, so generation
starts on it at once while a better drafter is fetched or vetted.

The choice adapts. Each reply records acceptance and decode speed; a method
that loses to plain decoding (or never accepts) steps one rung down, and the
verdict is cached per machine/runtime/repository/revision (AGENTS.md §16.14),
so a later load starts where this one ended. A person can still pin a method
or turn speculation off in the speed deck.

No framework is imported at module level: the idle host reads the verdict
store for the deck, and only the execution process resolves and measures.
"""
from __future__ import annotations

import json
import platform
import threading
import time
from pathlib import Path
from typing import Any

from .. import paths, statefiles

RUNGS = ("mtp", "drafter", "self", "lookup", "off")
AUTO = "auto"

LABELS = {
    "mtp": "checkpoint MTP",
    "drafter": "draft model",
    "self": "self-speculation",
    "lookup": "prompt lookup",
    "off": "off",
}
MODE_RUNG = {
    "mtp": "mtp",
    "draft model": "drafter",
    "block drafter": "drafter",
    "self · early exit": "self",
    "self · layer skip": "self",
    "prompt lookup": "lookup",
    "off": "off",
}
RUNG_MODE = {"mtp": "mtp", "drafter": "draft model", "self": "self · early exit",
             "lookup": "prompt lookup", "off": "off"}

# Draft models whose text law matches a local target's exactly (same family,
# same vocabulary). `mlx_lm.speculative_generate_step` reuses the target's ids,
# so a different vocabulary would draft plausible tokens in the wrong language.
DRAFT_PAIRS = (
    (("smollm2",), "HuggingFaceTB/SmolLM2-135M-Instruct", 49152),
    (("smollm2",), "HuggingFaceTB/SmolLM2-360M-Instruct", 49152),
    (("qwen2",), "Qwen/Qwen2.5-0.5B-Instruct", 151936),
    (("qwen3",), "Qwen/Qwen3-0.6B", 151936),
)
# Trained block drafters name the target they were trained for in their config;
# the torch path loads them through `bistro.speculative`.
BLOCK_HINTS = ("dflash", "dspark", "dflare", "dfLash")
FETCH_LIMIT = 800 << 20            # a background candidate larger than this waits for a person
_ALLOW = ["*.json", "*.safetensors", "*.bin", "*.py", "*.model", "*.tiktoken", "*.txt", "*.jsonl",
          "tokenizer*", "*.jinja"]
_LOCK = threading.RLock()
_FETCH_LOCK = threading.Lock()
_FETCHING: set[str] = set()
_FETCHED: dict[str, str] = {}      # repo -> "" (ok) | reason (failed)
_SIZES: dict[str, int | None] = {}


# ── verdict store ─────────────────────────────────────────────────────────────────────────────────────────────

def machine() -> str:
    return f"{platform.system()}-{platform.machine()}"


def _file() -> Path:
    return paths.SETTINGS_DIR / "spec-verdicts.json"


def _key(repo: str, revision: str, runtime: str) -> str:
    return "|".join((machine(), str(runtime), str(repo), str(revision or "")))


def get(repo: str, revision: str = "", runtime: str = "mlx") -> dict:
    with _LOCK:
        row = (statefiles.read(_file()).get("models") or {}).get(_key(repo, revision, runtime))
    return dict(row or {})


def _put(repo: str, revision: str, runtime: str, fn) -> dict:
    key = _key(repo, revision, runtime)

    def update(doc):
        models = dict(doc.get("models") or {})
        models[key] = fn(dict(models.get(key) or {}))
        return dict(doc, version=1, models=models)

    with _LOCK:
        statefiles.update(_file(), update)
    return get(repo, revision, runtime)


def _entry(repo, revision, runtime, **values) -> dict:
    values.setdefault("at", time.time())
    return _put(repo, revision, runtime, lambda row: dict(row, **values))


def record_choice(repo, revision, runtime, *, rung, mode, reason="", best="", candidates=(), pending="",
                  explicit=False) -> dict:
    """Remember what an `auto` load resolved to (never a person's pinned mode)."""
    if explicit:
        return get(repo, revision, runtime)

    def row(r):
        out = dict(r, rung=rung, mode=mode, reason=reason, at=time.time())
        if best:
            out["best"] = best
        if candidates:
            out["candidates"] = list(candidates)
        out["pending"] = pending or ""
        return out
    return _put(repo, revision, runtime, row)


def status(repo: str, backend: str = "", revision: str = "") -> dict:
    """The deck's readout: what auto chose, what it measured, and why it stepped down."""
    runtime = _runtime_name(backend)
    row = get(repo, revision, runtime) if repo else {}
    return {
        "machine": machine(), "runtime": runtime, "repo": repo,
        "rung": row.get("rung") or "", "mode": row.get("mode") or "",
        "label": LABELS.get(row.get("rung") or "", ""),
        "best": row.get("best") or "", "reason": row.get("reason") or "",
        "guard": bool(row.get("guard")), "pending": row.get("pending") or "",
        "acceptance": row.get("acceptance"), "tok_s": row.get("tok_s"),
        "plain_tok_s": row.get("plain_tok_s"), "samples": row.get("samples", 0),
        "tokens": row.get("tokens", 0), "drafted": row.get("drafted", 0),
        "accepted": row.get("accepted", 0), "losses": row.get("losses", 0),
        "lost": list(row.get("lost") or []), "at": row.get("at"),
        "history": list(row.get("history") or [])[-6:],
    }


def kv_quantized(kv: dict, tokens: int = 0, context: int = 0) -> bool:
    """Whether this turn's cache is actually lossy.

    A format declares its bits and the token where conversion starts. `start` beyond the model's
    context (the adaptive plan on this Mac picks 474,991) means normal turns never reach it, so a
    verify pass sees the same full-precision cache as plain decoding; `start` 0 or inside the turn
    means it does not."""
    bits = int((kv or {}).get("bits") or 0)
    if not bits:
        return False
    start = int((kv or {}).get("start") or 0)
    if start <= 0:
        return True
    limit = int(tokens or 0) or int(context or 0)
    return bool(limit) and start < limit


def _runtime_name(backend: str) -> str:
    b = str(backend or "").lower()
    if b.startswith("mlx"):
        return "mlx"
    if b.startswith("llama") or b == "gguf":
        return "llama.cpp"
    if b.startswith("torch") or b in ("mps", "cpu", "cuda"):
        return "torch"
    return b or "mlx"


# ── availability ─────────────────────────────────────────────────────────────────────────────────────────────

def _path(repo: str) -> Path | None:
    p = Path(str(repo)).expanduser()
    return p if p.is_dir() else None


def snapshot(repo: str) -> Path | None:
    """A complete local copy of `repo` (folder or Hub cache), or None. Never downloads."""
    p = _path(repo)
    if p is not None:
        return p if (p / "config.json").is_file() else None
    try:
        from huggingface_hub import try_to_load_from_cache
        hit = try_to_load_from_cache(str(repo), "config.json")
    except Exception:
        return None
    if not isinstance(hit, str):
        return None
    root = Path(hit).parent
    if (root / "model.safetensors.index.json").is_file():
        try:
            shards = set(json.loads((root / "model.safetensors.index.json").read_text())["weight_map"].values())
            return root if all((root / s).is_file() for s in shards) else None
        except Exception:
            return None
    complete = any(root.glob("model*.safetensors")) or any(root.glob("pytorch_model*.bin")) or any(root.glob("*.gguf"))
    return root if complete else None


def _size(repo: str, timeout: float = 10.0) -> int | None:
    """Weight bytes from the Hub's file metadata; no tensor is downloaded."""
    if repo in _SIZES:
        return _SIZES[repo]
    total = None
    try:
        from huggingface_hub import model_info
        info = model_info(repo, files_metadata=True, timeout=timeout)
        rows = [f.size for f in info.siblings if f.rfilename.endswith((".safetensors", ".bin"))]
        total = int(sum(s for s in rows if s)) if rows else None
    except Exception:
        total = None
    _SIZES[repo] = total
    return total


def _fetchable(repo: str) -> bool:
    if snapshot(repo) is not None:
        return True
    size = _size(repo)
    return bool(size and size <= FETCH_LIMIT)


def start_fetch(repo: str) -> bool:
    """Fetch a small candidate drafter in the background; generation keeps running on lookup."""
    with _FETCH_LOCK:
        if repo in _FETCHING:
            return True
        if repo in _FETCHED:
            return not _FETCHED[repo]
        _FETCHING.add(repo)

    def run():
        reason = ""
        try:
            from huggingface_hub import snapshot_download
            snapshot_download(repo, allow_patterns=_ALLOW, max_workers=4, etag_timeout=15)
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
        with _FETCH_LOCK:
            _FETCHING.discard(repo)
            _FETCHED[repo] = reason

    threading.Thread(target=run, name=f"bistro-spec-fetch-{repo.rsplit('/', 1)[-1]}", daemon=True).start()
    return True


def fetch_state(repo: str) -> str:
    """'ready' · 'fetching' · 'failed' · 'absent'."""
    if snapshot(repo) is not None:
        return "ready"
    if repo in _FETCHING:
        return "fetching"
    if repo in _FETCHED:
        return "failed" if _FETCHED[repo] else "ready"
    return "absent"


def _config(snap: Path) -> dict:
    try:
        return json.loads((snap / "config.json").read_text())
    except (OSError, ValueError):
        return {}


def _text_config(cfg: dict) -> dict:
    inner = cfg.get("text_config") if isinstance(cfg, dict) else None
    return inner if isinstance(inner, dict) else (cfg or {})


def _block_drafter(repo: str) -> str:
    """A cached trained drafter whose config names this target as its verifier."""
    want = repo.rsplit("/", 1)[-1].lower()
    from bistro.speculative import DRAFT_PRESETS
    for row in DRAFT_PRESETS:
        base = row.split("::")[0]
        if not any(h in base.lower() for h in BLOCK_HINTS):
            continue
        snap = snapshot(base)
        if snap is None:
            continue
        cfg = _config(snap)
        spec = cfg.get("speculators_config") or cfg
        verifier = str(((spec.get("verifier") or {}).get("name_or_path") if isinstance(spec, dict) else "") or "")
        if verifier and (verifier.rsplit("/", 1)[-1].lower() in want or want in verifier.rsplit("/", 1)[-1].lower()):
            return row
    return ""


def draft_candidate(repo: str, facts: dict, runtime: str, *, fetch: bool) -> dict:
    """The matched drafter for this target, cached or small enough to fetch."""

    def found(candidate: str, kind: str) -> dict:
        cached = snapshot(candidate) is not None
        if not cached and fetch and _fetchable(candidate):
            start_fetch(candidate)
            state = "fetching"
        else:
            state = "ready" if cached else "absent"
        return {"repo": candidate, "kind": kind, "cached": cached, "state": state}

    if runtime == "torch":
        block = _block_drafter(repo)
        if block:
            return found(block, "block drafter")
    family = str(facts.get("family") or "").lower()
    vocab = int(facts.get("vocab") or 0)
    if runtime == "mlx" and not family:
        family = str(_text_config(facts.get("_config") or {}).get("model_type") or "").lower()
    local = []
    for prefixes, candidate, vocab_hint in DRAFT_PAIRS:
        if not family.startswith(tuple(prefixes)):
            continue
        if vocab and vocab_hint and int(vocab) != int(vocab_hint):
            continue
        local.append(candidate)
    for candidate in local:
        if snapshot(candidate) is not None:
            return found(candidate, "draft model")
    for candidate in local:
        if fetch and _fetchable(candidate):
            return found(candidate, "draft model")
    return {}


def _mtp_gate(kind: str, bundle=None, config=None) -> tuple[bool, str]:
    if kind == "mlx":
        from ..mlx_fast import mtp as MFM
        return MFM.can_speculate(bundle.model)
    if kind == "torch":
        cfg = config or getattr(bundle, "config", None)
        text = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
        ok = bool(getattr(text, "num_mtp_layers", 0) and hasattr(cfg, "get_mtp_config")
                  and hasattr(bundle.model, "get_decoder")
                  and hasattr(bundle.model.generation_config, "use_mtp"))
        return ok, "" if ok else "The loaded architecture does not expose its MTP weights through Transformers."
    return False, ""


def _self_gate(kind: str, bundle) -> tuple[bool, str]:
    if kind == "mlx":
        from ..dory_selfspec import supports_dory_loop0
        return supports_dory_loop0(bundle)
    if kind == "torch":
        return True, ""
    return False, ""


def available(kind: str, bundle, spec: dict, facts: dict | None = None, kv: dict | None = None) -> tuple[list[dict], dict]:
    """Rungs this loaded model can actually run, best first, and why the others were refused."""
    facts = facts or {}
    out: list[dict] = []
    refused: dict[str, str] = {}
    ok_mtp, why_mtp = (False, "")
    try:
        ok_mtp, why_mtp = _mtp_gate(kind, bundle)
    except Exception as exc:   # a capability check must never fail a load
        why_mtp = f"{type(exc).__name__}: {exc}"
    if ok_mtp:
        out.append({"rung": "mtp", "mode": "mtp", "why": ""})
    else:
        refused["mtp"] = why_mtp or "This checkpoint declares no MTP head the runtime can use."
    repo = str(spec.get("repo") or "")
    if repo:
        if kind == "mlx":
            snap = snapshot(repo)
            plain_lm = snap is not None and not _config(snap).get("speculators_config")
            ready = getattr(bundle, "draft", None) is not None or plain_lm
            if snap is not None and not plain_lm:
                refused["drafter"] = "That checkpoint is a trained block drafter, which the MLX route cannot run."
        elif kind == "torch":
            ready = bool(getattr(bundle, "_engine_draft", None) is not None or snapshot(repo) is not None)
        else:
            ready = False
        if ready:
            mode = "block drafter" if kind == "torch" and str(spec.get("repo_kind") or "") == "block drafter" else "draft model"
            out.append({"rung": "drafter", "mode": mode, "repo": repo, "why": ""})
        elif not refused.get("drafter"):
            refused["drafter"] = "The draft checkpoint is not on this machine yet."
    ok_self, why_self = (False, "")
    try:
        ok_self, why_self = _self_gate(kind, bundle)
    except Exception as exc:
        why_self = f"{type(exc).__name__}: {exc}"
    if ok_self:
        mode = "self · early exit"
        if kind == "mlx" and getattr(bundle, "offload", None) is not None:
            ok_self, why_self = False, "Self-speculation needs the draft path's layers in memory (offload is active)."
        if ok_self:
            out.append({"rung": "self", "mode": mode, "why": ""})
        else:
            refused["self"] = why_self
    elif why_self:
        refused["self"] = why_self
    if kind in ("mlx", "torch"):
        ok_lookup = True
        why_lookup = ""
        kv = dict(kv or getattr(bundle, "_engine_kv", {}) or {})
        context = int(getattr(bundle, "_engine_context", 0) or 0)
        if kind == "mlx":
            try:
                from ..mlx_engine import MS
                # only a cache that is quantized from token 0 disables lookup at load; a conversion point
                # inside a long context is handled per turn, where the real turn length is known
                ok_lookup = not (MS.kv_bits or (int(kv.get("bits") or 0) and int(kv.get("start") or 0) <= 0))
                why_lookup = "A quantized KV cache runs plain decoding: the verify pass would not quantize it the same way."
            except Exception as exc:
                ok_lookup, why_lookup = False, f"{type(exc).__name__}: {exc}"
        elif int(kv.get("bits") or 0) and int(kv.get("start") or 0) <= 0:
            ok_lookup = False
            why_lookup = "A quantized KV cache runs plain decoding: the verify pass would not quantize it the same way."
        if ok_lookup:
            out.append({"rung": "lookup", "mode": "prompt lookup", "why": ""})
        else:
            out.append({"rung": "off", "mode": "off", "why": why_lookup})
            refused["lookup"] = why_lookup
    else:
        out.append({"rung": "off", "mode": "off", "why": ""})
    return out, refused


# ── resolution (before a model is loaded) ────────────────────────────────────────────────────────────────────

def resolve(runtime: str, repo: str, revision: str, facts: dict, *, tokens: int = 4,
            requested_repo: str = "", fetch: bool = True, build: dict | None = None) -> dict:
    """Start rung for an `auto` load. Model weights are not loaded yet, so MTP and self are declared by the
    checkpoint's own config; `finalize` verifies them on the loaded model and steps down when refused."""
    facts = facts or {}
    runtime = _runtime_name(runtime)
    fetch = bool(fetch and paths.settings().get("spec_fetch", True))
    candidates: list[dict] = []
    if runtime == "llama.cpp":
        flags = build or {}
        if facts.get("mtp") and flags.get("mtp"):
            candidates.append({"rung": "mtp", "mode": "mtp"})
        if flags.get("ngram"):
            candidates.append({"rung": "lookup", "mode": "prompt lookup"})
        candidates.append({"rung": "off", "mode": "off"})
    else:
        if facts.get("mtp"):
            candidates.append({"rung": "mtp", "mode": "mtp"})
        draft = draft_candidate(repo, facts, runtime, fetch=fetch)
        if draft:
            candidates.append({"rung": "drafter", "mode": "draft model", "repo": draft["repo"],
                               "repo_kind": draft["kind"], "state": draft["state"]})
        if runtime == "mlx":
            if facts.get("recurrent_loop_spec"):
                candidates.append({"rung": "self", "mode": "self · early exit"})
            candidates.append({"rung": "lookup", "mode": "prompt lookup"})
        else:
            # Torch: n-gram lookup measured 2.51x on MPS while self-speculation measured 0.37x
            # (local_mlx/tests/gpu/d9_spec.py, SmolLM2-360M, 2026-11-26). Prompt lookup is the
            # cheap proposer there, so it comes before self on this runtime.
            candidates.append({"rung": "lookup", "mode": "prompt lookup"})
            candidates.append({"rung": "self", "mode": "self · early exit"})
    if not candidates:
        candidates = [{"rung": "off", "mode": "off"}]
    entry = get(repo, revision, runtime)
    rungs = [c["rung"] for c in candidates]
    best = rungs[0]
    # Only a measured verdict (or a recorded loss) overrides the capability order; the provisional
    # choice written by this resolver is not evidence.
    vetted = bool(entry.get("samples") or entry.get("lost"))
    start = entry.get("rung") if (vetted and entry.get("rung") in rungs) else best
    chosen = next(c for c in candidates if c["rung"] == start)
    guard = bool(entry.get("guard")) and start == "lookup"
    pending = ""
    if start == "drafter" and not chosen.get("state", "ready") == "ready":
        waiting, repo_kind = chosen.get("repo") or "", chosen.get("repo_kind") or ""
        state = chosen.get("state") or (fetch_state(waiting) if waiting else "absent")
        if state == "ready":
            state = fetch_state(waiting) if waiting else "ready"
        if state == "fetching":
            start = "lookup" if "lookup" in rungs else "off"
            chosen = next(c for c in candidates if c["rung"] == start)
            pending = waiting
        elif state == "absent":
            start = "lookup" if "lookup" in rungs else "off"
            chosen = next(c for c in candidates if c["rung"] == start)
    if chosen is None:
        chosen = next((c for c in candidates if c["rung"] == start), candidates[-1])
    mode = chosen["mode"]
    reason = _reason(best, start, entry, chosen)
    record_choice(repo, revision, runtime, rung=start, mode=mode, reason=reason, best=best,
                  candidates=rungs, pending=pending)
    return dict(mode=mode, repo=str(chosen.get("repo") or "") if start == "drafter" else "",
                tokens=int(tokens), auto=True, rung=start, best=best, candidates=rungs,
                reason=reason, guard=guard, pending=pending or "",
                repo_kind=str(chosen.get("repo_kind") or "") if start == "drafter" else "")


def _reason(best: str, start: str, entry: dict, chosen: dict) -> str:
    if start == "off":
        return "Automatic: no lossless proposer is available on this route; decoding runs plain."
    if entry.get("reason") and entry.get("rung") == start:
        return str(entry["reason"])
    if start == best:
        return f"Automatic: {LABELS.get(start, start)} is the best lossless proposer this model offers."
    return (f"Automatic: {LABELS.get(start, start)} starts while {LABELS.get(best, best)} is prepared"
            f" ({entry.get('reason') or 'it has not been vetted on this machine yet'}).")


def finalize(kind: str, bundle, spec: dict, why: dict, facts: dict | None = None, kv: dict | None = None) -> dict:
    """Confirm or repair the resolved rung on the loaded model. Auto never leaves speculation off when lookup works."""
    if kind == "llama":
        # the server's spec flags were fixed at launch by `configure`; nothing changes on the loaded target
        if str(spec.get("mode") or "off") not in ("off", "draft model", "mtp", "prompt lookup"):
            spec.update(mode="off", rung="off")
        return spec
    auto = bool(spec.get("auto"))
    rows, refused = available(kind, bundle, spec, facts, kv)
    by = {r["rung"]: r for r in rows}
    current = MODE_RUNG.get(str(spec.get("mode") or ""), "off")
    if not auto:
        if current == "off":
            spec.update(mode="off", rung="off", auto=False)
            return spec
        row = by.get(current)
        if row is None or row["mode"] != spec.get("mode"):
            reason = (refused.get(current) or f"{spec.get('mode')} cannot run on this model.")
            why["speculative"] = reason
            spec.update(mode="off", rung="off", reason=reason, auto=False)
        return spec
    order = [r for r in (spec.get("candidates") or [r["rung"] for r in rows]) if r in by]
    start = current if current in order else (order[0] if order else "off")
    row = by.get(start) or by.get("off") or rows[-1]
    if row["rung"] in ("off",) and start != "off" and "lookup" in by:
        row = by["lookup"]
    reason = str(spec.get("reason") or "")
    if start != current:
        moved = f"{LABELS.get(start, start)} is the best lossless proposer this checkpoint and machine can run."
        refusal = refused.get(current) or refused.get("mtp") or ""
        if current != "off" and refusal:
            moved = f"{LABELS.get(start, start)} took over: {LABELS.get(current, current)} could not run ({refusal})."
        reason = f"Automatic: {moved}"
    spec.update(mode=row["mode"], rung=row["rung"], auto=True, reason=reason or row.get("why") or "",
                repo=(spec.get("repo") or "") if row["rung"] == "drafter" else "",
                candidates=order or [r["rung"] for r in rows])
    if row.get("why") and row["rung"] != "off":
        spec["reason"] = row["why"]
    if row["rung"] == "off" and by.get("lookup", {}).get("why"):
        spec["reason"] = by["lookup"]["why"]
    if row["rung"] == "off":
        why["speculative"] = spec.get("reason") or "No lossless proposer is available for this cache."
    if getattr(bundle, "repo_id", ""):
        record_choice(bundle.repo_id, str((getattr(bundle, "_engine_spec", {}) or {}).get("revision") or ""),
                      _runtime_name(kind), rung=row["rung"], mode=row["mode"], reason=spec["reason"],
                      best=spec.get("best") or "", candidates=spec.get("candidates") or [])
    return spec


def demote(kind: str, bundle, spec: dict, why: dict, *, reason: str, facts: dict | None = None,
           kv: dict | None = None) -> dict:
    """Step to the next available lower rung (used when a drafter cannot load)."""
    rows, _ = available(kind, bundle, spec, facts, kv)
    by = {r["rung"]: r for r in rows}
    order = [r for r in (spec.get("candidates") or [r["rung"] for r in rows]) if r in by]
    current = MODE_RUNG.get(str(spec.get("mode") or ""), "off")
    lower = order[order.index(current) + 1:] if current in order else order
    row = by[lower[0]] if lower else rows[-1]
    spec.update(mode=row["mode"], rung=row["rung"], auto=True, reason=reason)
    return spec


# ── applying, observing, adapting ────────────────────────────────────────────────────────────────────────────

def apply_torch(spec: dict) -> None:
    """Give Bistro's chat the resolved proposal route. Compile is left as the load set it."""
    from bistro.accel import ACCEL
    from bistro import speculative

    mode = str(spec.get("mode") or "off")
    if mode == "block drafter":
        ACCEL.spec_mode = speculative.BLOCK_MODE
    elif mode in ("draft model", "self · early exit", "self · layer skip"):
        ACCEL.spec_mode = mode
    else:
        ACCEL.spec_mode = "off"
    ACCEL.spec_repo = str(spec.get("repo") or "") if ACCEL.spec_mode in (speculative.BLOCK_MODE, "draft model") else ""
    ACCEL.spec_tokens = int(spec.get("tokens") or 0) if ACCEL.spec_mode != "off" else 0
    ACCEL.spec_skip = float(spec.get("skip") or .5)
    ACCEL.spec_conf = float(spec.get("conf") or 0.0)


def ensure_torch_draft(bundle) -> bool:
    """A fetched candidate that is now on disk takes over the next Torch turn from lookup."""
    spec = getattr(bundle, "_engine_speculation", {}) or {}
    repo = str(spec.get("pending") or "")
    if not repo or str(spec.get("mode") or "") != "prompt lookup":
        return False
    if snapshot(repo) is None:
        return False
    from .speculation import prepare_torch

    probe = dict(spec, mode="draft model", repo=repo, auto=True)
    why = {}
    prepare_torch(bundle, probe, why)
    if probe.get("mode") in ("off", "prompt lookup"):
        spec.update(pending="", reason=f"Automatic: prompt lookup kept — {why.get('speculative') or 'the draft model did not load'}.")
        return False
    spec.update(mode=probe["mode"], rung="drafter", repo=repo, pending="",
                reason=f"Automatic: the fetched draft model {repo} took over from prompt lookup.")
    apply_torch(spec)
    return True


def prepare_chat_torch(bundle, kw: dict) -> dict:
    """Server-side lookup is Bistro's own switch; the chat applies it here as well."""
    ensure_torch_draft(bundle)
    spec = getattr(bundle, "_engine_speculation", {}) or {}
    if str(spec.get("mode") or "") != "prompt lookup":
        return {}
    if spec.get("guard"):
        # This model's lookup measured slower than its plain rate on this machine; the gate keeps it off
        # until a person pins it again or the verdict is re-measured.
        return {"mode": "prompt lookup", "guard": True}
    if int(kw.get("prompt_lookup_num_tokens") or 0) > 0:
        return {"mode": "prompt lookup", "tokens": int(kw["prompt_lookup_num_tokens"])}
    tokens = max(1, int(spec.get("tokens") or 4))
    kw["prompt_lookup_num_tokens"] = tokens
    kw["max_matching_ngram_size"] = 3
    return {"mode": "prompt lookup", "tokens": tokens}


def torch_stream(stream, kw: dict, bundle):
    """Bistro's own Torch chat stream, with the automatic route applied and the reply measured.

    Target passes are counted on the model itself, so the readout says how many tokens each verify
    pass produced, whichever proposal route ran."""
    spec = getattr(bundle, "_engine_speculation", {}) or {}
    prepare_chat_torch(bundle, kw)
    model = getattr(bundle, "model", None)
    passes = 0
    hook = None

    def count(*_a, **_k):
        nonlocal passes
        passes += 1
    if model is not None and hasattr(model, "register_forward_pre_hook"):
        try:
            hook = model.register_forward_pre_hook(count)
        except Exception:
            hook = None
    started = time.perf_counter()
    last = None
    try:
        for item in stream(**kw):
            last = item
            yield item
    finally:
        if hook is not None:
            try:
                hook.remove()
            except Exception:
                pass
    elapsed = max(1e-6, time.perf_counter() - started)
    content = ""
    try:
        raw = last[1] if last and len(last) > 1 else []
        content = str((raw[-1] or {}).get("content") or "") if raw else ""
    except Exception:
        content = ""
    tokens = 0
    try:
        tok = getattr(bundle, "tokenizer", None)
        tokens = len(tok.encode(content, add_special_tokens=False)) if (tok is not None and content) else 0
    except Exception:
        tokens = 0
    if tokens < 2:
        return
    revision = str((getattr(bundle, "_engine_spec", {}) or {}).get("revision") or "")
    if str(spec.get("mode") or "off") == "off":
        observe_plain("torch", bundle.repo_id, revision, tok_s=tokens / elapsed, tokens=tokens)
        return
    gain = (tokens / max(1, passes)) if passes else None
    observe("torch", bundle.repo_id, revision, spec, tok_s=tokens / elapsed, tokens=tokens, gain=gain)


def ensure_mlx_draft(bundle) -> bool:
    """Load a fetched candidate draft model on the MLX thread at the start of a turn, then switch to it.

    Returns True when the bundle now holds a draft model. Files are fetched in the background; weights are
    evaluated here because MLX work belongs on its own thread."""
    spec = getattr(bundle, "_engine_speculation", {}) or {}
    if getattr(bundle, "draft", None) is not None:
        return True
    repo = str(spec.get("pending") or spec.get("repo") or "")
    if not repo or snapshot(repo) is None:
        return False
    try:
        from ..mlx_engine import MLX, MS
        draft = MLX._load_draft(repo, None)
    except Exception as exc:
        spec.update(mode="prompt lookup", rung="lookup", repo="", pending="", guard=False,
                    reason=f"Automatic: prompt lookup took over because the draft model did not load "
                           f"({type(exc).__name__}: {exc}).")
        try:
            from ..mlx_engine import MS as _MS
            _MS.draft_repo = ""
        except Exception:
            pass
        return False
    bundle.draft = draft
    MS.draft_repo = repo
    spec.update(mode="draft model", rung="drafter", repo=repo, pending="",
                reason=f"Automatic: draft model {repo} became ready and took over from prompt lookup.")
    return True


def observe(kind: str, repo: str, revision: str, spec: dict, *, tok_s: float, tokens: int,
            drafted: int = 0, accepted: int = 0, plain_tok_s: float | None = None,
            gain: float | None = None) -> dict:
    """Record one reply and step an automatic rung down when it lost. A pinned mode is never touched."""
    runtime = _runtime_name(kind)
    mode = str(spec.get("mode") or "off")
    rung = MODE_RUNG.get(mode, "off")
    auto = bool(spec.get("auto"))
    if tokens < 2 or not tok_s or tok_s <= 0:
        return {}
    acceptance = (accepted / drafted) if drafted else None

    def row(r):
        samples = int(r.get("samples", 0)) + 1
        hist = list(r.get("history") or [])
        hist.append({"at": round(time.time(), 3), "rung": rung, "tok_s": round(float(tok_s), 3),
                     "acceptance": None if acceptance is None else round(acceptance, 4), "tokens": int(tokens)})
        out = dict(r, samples=samples, tokens=int(r.get("tokens", 0)) + int(tokens),
                   drafted=int(r.get("drafted", 0)) + int(drafted),
                   accepted=int(r.get("accepted", 0)) + int(accepted),
                   tok_s=round(float(tok_s), 3), history=hist[-8:], at=time.time())
        if acceptance is not None:
            out["acceptance"] = round(acceptance, 4)
        if gain is not None:
            out["gain"] = round(float(gain), 4)
        if plain_tok_s and plain_tok_s > 0:
            out["plain_tok_s"] = round(float(plain_tok_s), 3)
        if rung == "off":
            out["mode"], out["rung"] = "off", "off"
        return out

    entry = _put(repo, revision, runtime, row)
    if not auto:
        return {"changed": False, "entry": entry}
    baseline = float(plain_tok_s or entry.get("plain_tok_s") or 0) or None
    ratio = (float(tok_s) / baseline) if baseline else None
    losses = int(entry.get("losses", 0))
    wins = int(entry.get("wins", 0))
    if ratio is not None and tokens >= 24:
        losses = losses + 1 if ratio < .97 else 0
        wins = wins + 1 if ratio > 1.02 else 0
    starved = drafted >= 32 and acceptance is not None and acceptance < .10
    if gain is not None and tokens >= 24 and gain < 1.05:
        losses += 1        # no token rode the verify pass: the proposer is pure overhead
    guard = bool(entry.get("guard"))
    if rung == "lookup" and drafted >= 64 and acceptance is not None and acceptance < .02:
        guard = True
    if rung != "off" and (losses >= 2 or starved or (rung == "lookup" and ratio is not None and tokens >= 48 and ratio < .97)):
        changed = _step(repo, revision, runtime, spec, entry, reason=(
            f"{LABELS.get(rung, rung)} lost on this machine"
            + (f" ({ratio:.2f}× the plain rate)" if ratio else "")
            + (f", acceptance {acceptance:.1%}" if starved and acceptance is not None else "")) )
        return {"changed": True, "entry": changed, "rung": changed.get("rung"), "mode": changed.get("mode")}
    _put(repo, revision, runtime, lambda r: dict(r, losses=losses, wins=wins, guard=guard))
    return {"changed": False, "entry": get(repo, revision, runtime)}


def _step(repo, revision, runtime, spec: dict, entry: dict, *, reason: str) -> dict:
    """Persist the next rung down and apply it to the live bundle spec."""
    order = [r for r in (spec.get("candidates") or []) if r in RUNGS]
    current = MODE_RUNG.get(str(spec.get("mode") or ""), "off")
    if current == "lookup":
        # n-gram is the floor: a lookup that loses is gated, never replaced by a costlier proposer
        nxt = "lookup" if runtime in ("mlx", "torch") else "off"
    else:
        lower = order[order.index(current) + 1:] if current in order else []
        nxt = lower[0] if lower else ("lookup" if runtime in ("mlx", "torch") and "lookup" in order else "off")
    guard = nxt == "lookup" and current == "lookup"
    lost = list(entry.get("lost") or [])
    if current not in lost:
        lost.append(current)

    def row(r):
        out = dict(r, rung=nxt, mode=RUNG_MODE.get(nxt, "off"), lost=lost, reason=reason, losses=0, wins=0,
                   guard=guard, at=time.time())
        out.setdefault("best", r.get("best") or current)
        return out
    changed = _put(repo, revision, runtime, row)
    previous = str(spec.get("mode") or "off")
    action = (f"{LABELS.get(changed['rung'], changed['rung'])} is now gated while acceptance stays low"
              if changed["rung"] == current else
              f"stepped down from {previous} to {changed['mode']}")
    spec.update(mode=changed["mode"], rung=changed["rung"], guard=guard,
                reason=f"Automatic: {action} — {reason}.")
    try:
        from bistro.telemetry import log_space
        log_space("SPEC", spec["reason"])
    except Exception:
        pass
    return dict(changed, previous=previous)


def observe_plain(kind: str, repo: str, revision: str, *, tok_s: float, tokens: int) -> dict:
    """A pinned-off run is this machine's plain baseline for later auto comparisons."""
    if tokens < 8 or not tok_s or tok_s <= 0:
        return {}
    runtime = _runtime_name(kind)

    def row(r):
        return dict(r, plain_tok_s=round(float(tok_s), 3), plain_tokens=int(r.get("plain_tokens", 0)) + int(tokens),
                    at=time.time())
    return _put(repo, revision, runtime, row)


def plain_rate(kind: str, repo: str, revision: str = "") -> float | None:
    value = get(repo, revision, _runtime_name(kind)).get("plain_tok_s")
    return float(value) if value else None
