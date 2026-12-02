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
import subprocess
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
import threading
import time
from pathlib import Path
from typing import Any

from .. import paths, statefiles

RUNGS = ("dflash", "mtp", "drafter", "self", "suffix", "lookup", "off")
AUTO = "auto"

LABELS = {
    "dflash": "DFlash",
    "mtp": "checkpoint MTP",
    "drafter": "draft model",
    "self": "self-speculation",
    "suffix": "suffix decoding",
    "lookup": "prompt lookup",
    "off": "off",
}
MODE_RUNG = {
    "dflash": "dflash",
    "mtp": "mtp",
    "draft model": "drafter",
    "block drafter": "drafter",
    "self · early exit": "self",
    "self · layer skip": "self",
    "suffix": "suffix",
    "suffix decoding": "suffix",
    "prompt lookup": "lookup",
    "off": "off",
}
RUNG_MODE = {"dflash": "dflash", "mtp": "mtp", "drafter": "draft model", "self": "self · early exit",
             "suffix": "suffix", "lookup": "prompt lookup", "off": "off"}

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


def _key(repo: str, revision: str, runtime: str, scope: str = "") -> str:
    return "|".join((scope or machine(), str(runtime), str(repo), str(revision or "")))


def get(repo: str, revision: str = "", runtime: str = "mlx", *, scope: str = "") -> dict:
    with _LOCK:
        row = (statefiles.read(_file()).get("models") or {}).get(_key(repo, revision, runtime, scope))
    return dict(row or {})


def _put(repo: str, revision: str, runtime: str, fn, *, scope: str = "") -> dict:
    key = _key(repo, revision, runtime, scope)

    def update(doc):
        models = dict(doc.get("models") or {})
        models[key] = fn(dict(models.get(key) or {}))
        return dict(doc, version=1, models=models)

    with _LOCK:
        statefiles.update(_file(), update)
    return get(repo, revision, runtime, scope=scope)


def _entry(repo, revision, runtime, **values) -> dict:
    values.setdefault("at", time.time())
    return _put(repo, revision, runtime, lambda row: dict(row, **values))


def remote_scope(gpu_name: str = "") -> str:
    """Stable machine scope for a remote CUDA GPU class (shared across cold sessions on the same GPU)."""
    raw = " ".join(str(gpu_name or "").split()).strip()
    if not raw:
        return "cuda:remote"
    low = raw.lower()
    for token, canonical in (
        ("h100", "NVIDIA H100"),
        ("a100", "NVIDIA A100"),
        ("rtx pro 6000", "NVIDIA RTX PRO 6000"),
        ("l4", "NVIDIA L4"),
        ("t4", "Tesla T4"),
    ):
        if token in low:
            return f"cuda:{canonical}"
    return f"cuda:{raw}"


def record_choice(repo, revision, runtime, *, rung, mode, reason="", best="", candidates=(), pending="",
                  explicit=False, scope: str = "") -> dict:
    """Remember what an `auto` load resolved to (never a person's pinned mode)."""
    if explicit:
        return get(repo, revision, runtime, scope=scope)

    def row(r):
        out = dict(r, rung=rung, mode=mode, reason=reason, at=time.time())
        if best:
            out["best"] = best
        if candidates:
            out["candidates"] = list(candidates)
        out["pending"] = pending or ""
        return out
    return _put(repo, revision, runtime, row, scope=scope)


def status(repo: str, backend: str = "", revision: str = "", *, scope: str = "") -> dict:
    """The deck's readout: what auto chose, what it measured, and why it stepped down."""
    runtime = _runtime_name(backend)
    row = get(repo, revision, runtime, scope=scope) if repo else {}
    return {
        "machine": scope or machine(), "runtime": runtime, "repo": repo,
        "rung": row.get("rung") or "", "mode": row.get("mode") or "",
        "label": LABELS.get(row.get("rung") or "", ""),
        "best": row.get("best") or "", "reason": row.get("reason") or "",
        "guard": bool(row.get("guard")), "pending": row.get("pending") or "",
        "acceptance": row.get("acceptance"), "tok_s": row.get("tok_s"),
        "plain_tok_s": row.get("plain_tok_s"), "samples": row.get("samples", 0),
        "tokens": row.get("tokens", 0), "drafted": row.get("drafted", 0),
        "accepted": row.get("accepted", 0), "losses": row.get("losses", 0),
        "lost": list(row.get("lost") or []), "at": row.get("at"),
        "workloads": dict(row.get("workloads") or {}),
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
    if b.startswith("vllm"):
        return "vllm-cuda"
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
    from huggingface_hub import try_to_load_from_cache

    for cache_dir in paths.hub_caches():
        try:
            hit = try_to_load_from_cache(str(repo), "config.json", cache_dir=cache_dir)
            if not isinstance(hit, str):
                continue
            root = Path(hit).parent
            index = root / "model.safetensors.index.json"
            if index.is_file():
                shards = set(json.loads(index.read_text())["weight_map"].values())
                if shards and all((root / shard).is_file() for shard in shards):
                    return root
            elif any(root.glob("model*.safetensors")) or any(root.glob("pytorch_model*.bin")) or any(root.glob("*.gguf")):
                return root
        except (OSError, KeyError, TypeError, ValueError):
            continue
    return None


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
            from ..progress import without_load_updates

            with without_load_updates():
                snapshot_download(repo, cache_dir=paths.download_cache(repo), allow_patterns=_ALLOW,
                                  max_workers=4, etag_timeout=15)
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


def dflash_pair(repo):
    from ..mlx_fast.dflash import find_pair

    return find_pair(repo)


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

    if runtime == "mlx":
        pair = dflash_pair(repo)
        if pair is not None:
            candidate = pair.draft_ref
            state = fetch_state(candidate)
            if state == "absent" and fetch and start_fetch(candidate):
                state = "fetching"
            return {"repo": candidate, "kind": "dflash", "cached": state == "ready", "state": state}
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
    dflash_repo = str(spec.get("dflash_repo") or "")
    if kind == "mlx" and dflash_repo:
        state = str(spec.get("dflash_state") or fetch_state(dflash_repo))
        if state in ("ready", "fetching", "loaded"):
            out.append({"rung": "dflash", "mode": "dflash", "repo": dflash_repo, "why": ""})
        else:
            refused["dflash"] = spec.get("dflash_error") or "The DFlash draft has not downloaded."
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
    if repo and repo != dflash_repo:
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
    dflash = {}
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
        if draft.get("kind") == "dflash":
            dflash = {"dflash_repo": draft["repo"], "dflash_state": draft["state"]}
            if draft["state"] in ("ready", "fetching"):
                candidates.insert(0, {"rung": "dflash", "mode": "dflash", "repo": draft["repo"],
                                      "repo_kind": "dflash", "state": draft["state"]})
        elif draft:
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
    start = entry.get("rung") if (best != "dflash" and vetted and entry.get("rung") in rungs) else best
    chosen = next(c for c in candidates if c["rung"] == start)
    guard = bool(entry.get("guard")) and start == "lookup"
    pending = dflash.get("dflash_repo", "") if dflash.get("dflash_state") == "fetching" else ""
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
    return dict(mode=mode, repo=str(chosen.get("repo") or "") if start in ("dflash", "drafter") else "",
                tokens=int(tokens), auto=True, rung=start, best=best, candidates=rungs,
                reason=reason, guard=guard, pending=pending or "",
                repo_kind=str(chosen.get("repo_kind") or ""), **dflash)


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
    if "dflash" in order and "mtp" in by and "mtp" not in order:
        order.insert(order.index("dflash") + 1, "mtp")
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
                repo=row.get("repo", ""),
                candidates=order or [r["rung"] for r in rows])
    if row.get("why") and row["rung"] != "off":
        spec["reason"] = row["why"]
    if row["rung"] == "off" and by.get("lookup", {}).get("why"):
        spec["reason"] = by["lookup"]["why"]
    if row["rung"] == "off":
        why["speculative"] = spec.get("reason") or "No lossless proposer is available for this cache."
    repo_id = getattr(bundle, "repo_id", "")
    if spec.get("dflash_repo"):
        repo_id = getattr(bundle, "_library_id", "") or repo_id
    if repo_id:
        record_choice(repo_id, str((getattr(bundle, "_engine_spec", {}) or {}).get("revision") or ""),
                      _runtime_name(kind), rung=row["rung"], mode=row["mode"], reason=spec["reason"],
                      best=spec.get("best") or "", candidates=spec.get("candidates") or [], pending=spec.get("pending") or "")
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


def ensure_dflash(bundle, spec: dict) -> bool:
    """Bind the registered draft on the MLX thread after its Hub snapshot is complete."""
    repo = spec.get("dflash_repo")
    if not repo:
        return False
    if spec.get("dflash_error"):
        return False
    if getattr(bundle, "_engine_dflash", None) is None:
        state = fetch_state(repo)
        spec["dflash_state"] = state
        spec["pending"] = repo if state == "fetching" else ""
        if state != "ready":
            if state == "failed":
                spec["dflash_error"] = _FETCHED.get(repo) or "The DFlash draft download failed."
            return False
        try:
            from ..mlx_fast.dflash import load

            target = getattr(bundle, "_library_id", "") or bundle.repo_id
            bundle._engine_dflash = load(bundle.model, target, repo, snapshot(repo))
        except Exception as exc:
            spec.update(dflash_state="failed", dflash_error=f"{type(exc).__name__}: {exc}")
            return False
    spec.update(dflash_state="loaded", pending="", reason=f"Automatic: DFlash draft {repo} is loaded.")
    return True


@lru_cache(maxsize=1)
def _dflash_machine():
    try:
        chip, memory = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string", "hw.memsize"], text=True, timeout=2,
        ).splitlines()
    except (OSError, subprocess.SubprocessError, ValueError):
        chip, memory = platform.processor() or machine(), "unknown-memory"
    try:
        runtime = "-".join(f"{name}={version(name)}" for name in ("mlx", "mlx-lm", "dflash-mlx"))
    except PackageNotFoundError:
        runtime = "MLX runtime version unavailable"
    return f"{chip}|{memory}|{runtime}"


def dflash_revision(bundle, requested: str = "") -> str:
    from ..quant_store import revision_of

    path = getattr(bundle, "path", "")
    revision = revision_of(path)
    if revision or not path:
        return revision or requested
    from ..library import _entries

    return next((row["revision"] for row in _entries() if row.get("path") == path and row.get("revision")), requested)


def dflash_scope(bundle, generation: dict, prompt_tokens: int) -> str:
    kv = getattr(bundle, "_engine_kv", {}) or {}
    task = "structured" if generation.get("constraint") is not None else "chat"
    budget = "brief" if generation.get("max_new", 1024) < 256 else "extended"
    sampling = "greedy" if generation.get("greedy") else "sampled"
    precision = getattr(bundle, "quant_mode", "") or getattr(bundle, "dtype_str", "")
    context = "long" if prompt_tokens >= 4096 else "short"
    cache = str(kv.get("format", ""))
    if not kv.get("bits") and kv.get("k_bits", 16) == kv.get("v_bits", 16) == 16:
        cache = "full"
    start = 0 if cache == "full" else kv.get("start", 0)
    return "|".join((_dflash_machine(), task, budget, sampling, context, str(precision),
                     cache, str(start), str(kv.get("window", 0))))


def dflash_for_turn(bundle, spec: dict, scope: str, revision: str) -> dict:
    if spec.get("mode") != "dflash":
        return spec
    target = getattr(bundle, "_library_id", "") or bundle.repo_id
    row = get(target, revision, "mlx", scope=scope)
    if not row.get("dflash_lost"):
        previous = spec.get("dflash_state")
        ready = ensure_dflash(bundle, spec)
        if previous != spec.get("dflash_state"):
            from . import state

            live = state.read()
            if live.get("loaded") and live.get("repo") == target:
                live["execution"]["speculative"] = dict(spec)
                live["effective"]["speculative"] = dict(spec)
                state.write(live)
        if ready:
            return spec
    # A pending download or a loss only steps this turn down. A different task
    # or cache format still starts from the registered pair.
    reason = row.get("dflash_reason") if row.get("dflash_lost") else spec.get("dflash_error")
    if not reason:
        reason = f"DFlash draft {spec['dflash_repo']} is {spec.get('dflash_state', 'pending')}."
    lower = dict(spec)
    demote("mlx", bundle, lower, {}, reason=reason)
    lower["dflash_fallback"] = reason
    return lower


def observe_dflash(repo, revision, scope, *, tok_s, tokens, drafted=0, accepted=0, plain=False):
    """Record like-for-like decode measurements and retain the winning rung for this scope."""
    if tokens < 24 or tok_s <= 0 or (not plain and not drafted):
        return {}

    def record(row):
        key = "plain_tok_s" if plain else "dflash_tok_s"
        # Use the latest rate of each arm, and require repeated losses from chat.
        out = dict(row, **{key: round(tok_s, 3)}, at=time.time())
        if not plain:
            out.update(drafted=drafted, accepted=accepted, acceptance=accepted / drafted)
        if out.get("plain_tok_s") and out.get("dflash_tok_s"):
            ratio = out["dflash_tok_s"] / out["plain_tok_s"]
            losses = int(out.get("losses", 0))
            if not plain:
                losses = losses + 1 if ratio < .97 else 0
            out.update(gain=round(ratio, 4), losses=losses, dflash_lost=losses >= 2,
                       dflash_reason=f"DFlash ran at {ratio:.2f}× the plain decode rate for this workload.")
        return out

    return _put(repo, revision, "mlx", record, scope=scope)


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


# ── remote vLLM adaptive speculation ──────────────────────────────────────────────────────────────────────────

def _remote_workload(prompt_tokens: int, acceptance: float | None, drafted: int) -> str:
    if drafted >= 8 and acceptance is not None and acceptance >= 0.40:
        return "repetitive"
    return "long" if int(prompt_tokens or 0) >= 512 else "short"


def _remote_lookup_won(entry: dict) -> bool:
    """True when some workload measured lookup faster than plain decoding by more than 2%."""
    plain_all = float(entry.get("plain_tok_s") or 0)
    for wb in (entry.get("workloads") or {}).values():
        base = float(wb.get("plain_tok_s") or plain_all or 0)
        if base and wb.get("tok_s") and float(wb["tok_s"]) / base > 1.02:
            return True
    return False


_PRE_AMPERE = ("T4", "V100", "P100", "P4", "K80")


def _flash_attn_gpu(gpu_name: str) -> bool:
    """vLLM's FLASH_ATTN backend (which the DFlash drafter needs) runs on Ampere (sm80) and newer."""
    name = str(gpu_name or "").upper()
    return bool(name) and not any(old in name for old in _PRE_AMPERE)


def resolve_remote(repo: str, revision: str, gpu_name: str, *, tokens: int = 4, mtp: bool = False,
                   dflash: str = "") -> dict:
    """Resolve the learned Automatic speculation policy for a remote vLLM GPU before engine start.

    Applies persisted verdicts from `spec-verdicts.json` on cold sessions with zero warmup or tuning
    before the first token. A trained DFlash draft paired with the target (`dflash`) leads the ladder on
    GPUs that run vLLM's FLASH_ATTN: z-lab report up to 6.17x lossless for Qwen3-8B, about 2.5x EAGLE-3
    (https://huggingface.co/z-lab/Qwen3-8B-DFlash-b16). The learner steps it down where it measures slower.
    """
    scope = remote_scope(gpu_name)
    entry = get(repo, revision or "", "vllm-cuda", scope=scope)
    if not entry and revision:
        # Also honor a repo-level verdict when a cold load has not resolved the commit SHA yet.
        entry = get(repo, "", "vllm-cuda", scope=scope)
    vetted = bool(entry.get("samples") or entry.get("lost") or entry.get("guard"))
    # Suffix decoding (Arctic Inference) drafts only where its suffix tree predicts a continuation. On a Colab L4
    # (Qwen3-8B-AWQ, varied prompts, full CUDA graphs, 2026-12-02) it ran 48.1 / 163.0 / 43.7 tok/s on prose, a
    # repeated edit and a 1.8K-token prompt, against 49.2 / 113.2 / 45.0 for n-gram lookup and 48.1 / 47.8 / 45.9 off.
    candidates = (["mtp"] if mtp else []) + ["suffix", "lookup", "off"]
    if dflash and _flash_attn_gpu(gpu_name):
        candidates.insert(0, "dflash")
    best = candidates[0]
    lost = list(entry.get("lost") or [])
    rung = entry.get("rung") if (vetted and entry.get("rung") in candidates) else best
    if rung in lost:
        rung = next((c for c in candidates if c not in lost), "off")
    guard = bool(entry.get("guard")) and rung == "lookup"
    min_n = 4 if guard else int(entry.get("min_n") or 3)
    mode = {"dflash": "dflash", "mtp": "mtp", "suffix": "suffix", "lookup": "prompt lookup"}.get(rung, "off")
    if vetted and entry.get("reason") and entry.get("rung") == rung:
        reason = str(entry["reason"])
    elif rung == "dflash":
        reason = f"Automatic ({gpu_name or 'CUDA'}): DFlash block draft {dflash}."
    elif rung == "suffix":
        reason = f"Automatic ({gpu_name or 'CUDA'}): suffix decoding (drafts only where earlier text predicts the next tokens)."
    elif guard:
        reason = f"Automatic ({gpu_name or 'CUDA'}): prompt lookup on 4-gram matches, guarded by an earlier measured loss."
    elif rung == "mtp":
        reason = f"Automatic ({gpu_name or 'CUDA'}): checkpoint MTP head selected."
    else:
        reason = f"Automatic ({gpu_name or 'CUDA'}): prompt lookup (vLLM n-gram, 3-gram matches or longer)."
    return {
        "mode": "auto",
        "resolved_mode": mode,
        "rung": rung,
        "best": best,
        "candidates": candidates,
        "tokens": 15 if rung == "dflash" else 16 if rung == "suffix" else max(1, min(8, int(tokens or 4))),
        **({"repo": dflash} if rung == "dflash" else {}),
        "min_n": min_n,
        "max_n": 5,
        "adaptive": False,
        "guard": guard,
        "learned": vetted,
        "reason": reason,
        "scope": scope,
    }


def observe_remote(repo: str, revision: str, gpu_name: str, spec: dict, *, tok_s: float, tokens: int,
                   prompt_tokens: int = 0, drafted: int = 0, accepted: int = 0, drafts: int = 0,
                   plain: bool = False) -> dict:
    """Record one remote vLLM reply per workload and update the persistent verdict for that GPU class."""
    if tokens < 4 or not tok_s or tok_s <= 0:
        return {}
    scope = remote_scope(gpu_name)
    runtime = "vllm-cuda"
    mode = str((spec or {}).get("mode") or "off").strip().lower()
    rung = str((spec or {}).get("rung") or MODE_RUNG.get(mode, "lookup" if mode in ("adaptive lookup", "ngram") else "off"))
    auto = bool((spec or {}).get("auto"))
    acceptance = (accepted / drafted) if drafted > 0 else None
    bucket = _remote_workload(prompt_tokens, acceptance, drafted)

    if plain or mode == "off" or rung == "off":
        def record_plain(r):
            workloads = dict(r.get("workloads") or {})
            wb = dict(workloads.get(bucket) or {})
            wb["plain_tok_s"] = round(float(tok_s), 3)
            wb["plain_samples"] = int(wb.get("plain_samples", 0)) + 1
            workloads[bucket] = wb
            return dict(
                r,
                plain_tok_s=round(float(tok_s), 3),
                plain_tokens=int(r.get("plain_tokens", 0)) + int(tokens),
                workloads=workloads,
                at=time.time(),
            )
        entry = _put(repo, revision or "", runtime, record_plain, scope=scope)
        if revision:
            _put(repo, "", runtime, record_plain, scope=scope)
        return {"changed": False, "entry": entry, "bucket": bucket}

    def record_spec(r):
        samples = int(r.get("samples", 0)) + 1
        hist = list(r.get("history") or [])
        hist.append({
            "at": round(time.time(), 3),
            "rung": rung,
            "workload": bucket,
            "prompt_tokens": int(prompt_tokens),
            "tok_s": round(float(tok_s), 3),
            "acceptance": None if acceptance is None else round(acceptance, 4),
            "drafted": int(drafted),
            "accepted": int(accepted),
            "tokens": int(tokens),
        })
        workloads = dict(r.get("workloads") or {})
        wb = dict(workloads.get(bucket) or {})
        wb["samples"] = int(wb.get("samples", 0)) + 1
        wb["tok_s"] = round(float(tok_s), 3)
        wb["drafted"] = int(wb.get("drafted", 0)) + int(drafted)
        wb["accepted"] = int(wb.get("accepted", 0)) + int(accepted)
        if wb["drafted"] > 0:
            wb["acceptance"] = round(wb["accepted"] / wb["drafted"], 4)
        workloads[bucket] = wb
        total_drafted = int(r.get("drafted", 0)) + int(drafted)
        total_accepted = int(r.get("accepted", 0)) + int(accepted)
        out = dict(
            r,
            rung=rung,
            mode=RUNG_MODE.get(rung, mode),
            samples=samples,
            tokens=int(r.get("tokens", 0)) + int(tokens),
            drafted=total_drafted,
            accepted=total_accepted,
            drafts=int(r.get("drafts", 0)) + int(drafts),
            tok_s=round(float(tok_s), 3),
            workloads=workloads,
            history=hist[-10:],
            at=time.time(),
        )
        if acceptance is not None:
            out["acceptance"] = round(acceptance, 4)
        elif total_drafted > 0:
            out["acceptance"] = round(total_accepted / total_drafted, 4)
        out.setdefault("best", (spec or {}).get("best") or rung)
        out.setdefault("candidates", list((spec or {}).get("candidates") or [rung, "off"]))
        return out

    entry = _put(repo, revision or "", runtime, record_spec, scope=scope)
    if revision:
        _put(repo, "", runtime, record_spec, scope=scope)
    if not auto:
        return {"changed": False, "entry": entry, "bucket": bucket}

    wb = (entry.get("workloads") or {}).get(bucket) or {}
    baseline = float(wb.get("plain_tok_s") or entry.get("plain_tok_s") or 0) or None
    ratio = (float(tok_s) / baseline) if baseline else None
    losses = int(entry.get("losses", 0))
    wins = int(entry.get("wins", 0))
    if ratio is not None and tokens >= 24:
        losses = losses + 1 if ratio < 0.97 else 0
        wins = wins + 1 if ratio > 1.02 else 0
    starved = drafted >= 16 and acceptance is not None and acceptance < 0.10
    guard = bool(entry.get("guard"))
    changed = False
    reason = str(entry.get("reason") or "")
    lost = list(entry.get("lost") or [])
    new_rung = rung

    if rung == "lookup":
        if bucket == "repetitive" and acceptance is not None and acceptance >= 0.40:
            # A high-acceptance workload shows lookup paying; keep it.
            reason = (f"Automatic ({gpu_name or 'CUDA'}): prompt lookup accepted {acceptance:.0%} "
                      f"at {tok_s:.1f} tok/s on repetitive text"
                      + (f" ({ratio:.2f}× plain)" if ratio else "") + ".")
        elif guard and losses >= 2 and not _remote_lookup_won(entry):
            # Already on 4-gram matches and still measurably slower than plain, with no workload where
            # lookup won: speculation is off for this model on this GPU class until conditions change.
            if "lookup" not in lost:
                lost.append("lookup")
            new_rung = "off"
            changed = True
            reason = (f"Automatic ({gpu_name or 'CUDA'}): stepped down from prompt lookup to plain decoding"
                      + (f" ({ratio:.2f}× plain on {bucket} prompts" if ratio else " (")
                      + ", and no prompt where lookup won).")
        elif starved or (ratio is not None and tokens >= 24 and ratio < 0.97):
            if not guard:
                changed = True
            guard = True
            reason = (f"Automatic ({gpu_name or 'CUDA'}): prompt lookup limited to 4-gram matches"
                      + (f" ({ratio:.2f}× plain on {bucket} prompt)" if ratio else f" ({acceptance:.0%} accepted on {bucket} prompt)")
                      + "; repetitive text still matches.")
        elif not reason:
            reason = (f"Automatic ({gpu_name or 'CUDA'}): prompt lookup running at {tok_s:.1f} tok/s"
                      + (f" ({acceptance:.0%} accepted)" if acceptance is not None else " (0 spurious drafts)") + ".")
    elif losses >= 2 or starved:
        if rung not in lost:
            lost.append(rung)
        order = [c for c in ((spec or {}).get("candidates") or entry.get("candidates") or []) if c in RUNGS]
        lower = [c for c in order[order.index(rung) + 1:] if c not in lost] if rung in order else []
        new_rung = lower[0] if lower else "lookup"
        changed = True
        reason = (f"Automatic ({gpu_name or 'CUDA'}): stepped down from {LABELS.get(rung, rung)} to "
                  f"{LABELS.get(new_rung, new_rung)}"
                  + (f" ({ratio:.2f}× plain)" if ratio else "")
                  + (f", acceptance {acceptance:.0%}" if acceptance is not None else "") + ".")

    def finalize_row(r):
        return dict(
            r,
            rung=new_rung,
            mode=RUNG_MODE.get(new_rung, mode),
            losses=0 if changed else losses,
            wins=wins,
            guard=guard,
            min_n=4 if guard else int(r.get("min_n") or 3),
            lost=lost,
            reason=reason,
            at=time.time(),
        )

    updated = _put(repo, revision or "", runtime, finalize_row, scope=scope)
    if revision:
        _put(repo, "", runtime, finalize_row, scope=scope)
    return {
        "changed": changed,
        "entry": updated,
        "rung": new_rung,
        "mode": updated.get("mode"),
        "guard": guard,
        "reason": reason,
        "bucket": bucket,
    }
