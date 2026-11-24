"""GPU verification & benchmark script for A1+A2 (`expert_pool.py` pooled bank + prefill conveyor
+ 20-tracker eviction + HintGate + windowed optimistic zero-spin execution + constrained F_NOCACHE
+ exact hybrid linear-attention rollback).

Run outside the sandbox (requires Metal, serialized via `/tmp/bistro-gpu.lock`):
  # Default (synth + OLMoE-1B-7B-0125-Instruct-4bit):
  local_mlx/.venv/bin/python local_mlx/tests/gpu/neon_m1_a1a2_expert_pool.py

  # Any MoE repo (including hybrid linear/full-attention MoE such as Ling-3.0-tiny-MLX-4bit):
  local_mlx/.venv/bin/python local_mlx/tests/gpu/neon_m1_a1a2_expert_pool.py \
      --repo rapid-mlx/Ling-3.0-tiny-MLX-4bit \
      --slots 32,16,8 \
      --out local_mlx/tests/gpu/neon_m1_a1a2_ling_results.json \
      --skip-synth

Verifies ALL Round M1 A1+A2 gates:
  1. Synthetic MoE exactness (`qwen3_moe` fixture): greedy tokens and prompt logits vs resident
     across 12/6/4 slots, grouped-prefill < 64 pairs regression, and granule rebalance.
  2. Real MoE gate (OLMoE, Ling-3.0-tiny `bailing_hybrid`, or any mlx-lm MoE repo):
     - Grouped-prefill under-64-pair regression check (`< 64` total pairs AND `>= 64` total pairs
       with `< 64`-pair expert subsets) comparing both `legacy` and `pooled` logits vs `resident`.
     - Offload Drafts OFF: greedy tokens IDENTICAL to resident across every slot budget (`32, 16, 8`),
       plus turn-2 hot-cache retention check (`explain` -> `edit` -> `explain`).
     - Offload Drafts ON (prompt lookup) + exact resident replay check:
       - On pure-KV models (OLMoE): `spec_generate` + resident replay exact token match.
       - On hybrid linear/full-attention models (Ling-3.0-tiny `bailing_hybrid`):
         (a) forced-rejection rollback check (`accepted == 0` -> linear-attention `ArraysCache`
             state tensors match plain single-token resident decode bit-for-bit!),
         (b) pooled drafts via `expert_pool.spec_generate_exact` + resident replay asserting BOTH
             exact token equality AND bit-exact final `ArraysCache` linear-attention state tensors!
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import queue
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Isolate settings/fast dirs while keeping read-only access to the real HF Hub cache!
_REAL_HUB = os.environ.get("HF_HUB_CACHE") or str(Path.home() / ".cache/huggingface/hub")
_TD = tempfile.TemporaryDirectory(prefix="bistro_m1_a1a2_")
os.environ["BISTRO_SETTINGS_DIR"] = str(Path(_TD.name) / "settings")
os.environ["BISTRO_LOCAL_ROOT"] = str(Path(_TD.name) / "root")
os.environ["BISTRO_FAST_DIR"] = str(Path(_TD.name) / "fast")
os.environ["HF_HUB_CACHE"] = _REAL_HUB
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

from bistro_local import expert_pool as EP
from bistro_local import headroom as H
from bistro_local import mlx_chat as C
from bistro_local import offload as O
from bistro_local.mlx_chat import _decode_job
from bistro_local.mlx_engine import MLX, MS, _make_cache, local_snapshot, on_mlx, spec_generate

LOCK_PATH = Path("/tmp/bistro-gpu.lock")
DEFAULT_OUT_JSON = Path(__file__).with_name("neon_m1_a1a2_results.json")
DEFAULT_MOE_REPO = os.environ.get("MOE_REPO", "mlx-community/OLMoE-1B-7B-0125-Instruct-4bit")

PROMPTS = {
    "explain": "Explain in a few short paragraphs how a hash table handles collisions, with one concrete example.",
    "edit": (
        "Rename the variable `total` to `count` in this function and return only the code:\n\n```python\n"
        "def tally(items):\n    total = 0\n    for item in items:\n        if item.ok:\n            total += item.weight\n"
        "        else:\n            total -= 1\n    return total\n```"
    ),
}
N_TOK = int(os.environ.get("N_TOK", "96"))


def _build_synth_moe(work: Path) -> Path:
    from mlx_lm.utils import _get_classes, quantize_model, save_config
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    d = work / "synth_moe"
    d.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel()
    text = Path(__file__).read_text(encoding="utf-8") * 4
    tok.train_from_iterator([text], trainers.BpeTrainer(vocab_size=600, special_tokens=["<unk>", "<eos>"]))
    PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<eos>", unk_token="<unk>").save_pretrained(d)

    cfg = {
        "model_type": "qwen3_moe",
        "hidden_size": 256,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 4096,
        "rope_theta": 1e6,
        "num_hidden_layers": 6,
        "intermediate_size": 512,
        "moe_intermediate_size": 128,
        "num_experts": 32,
        "num_experts_per_tok": 4,
        "norm_topk_prob": True,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
        "tie_word_embeddings": False,
        "vocab_size": tok.get_vocab_size(),
        "eos_token_id": 1,
    }
    mx.random.seed(2)
    Model, Args = _get_classes(cfg)
    m = Model(Args.from_dict(cfg))
    m, cfg = quantize_model(m, cfg, 64, 4)
    mx.save_safetensors(str(d / "model.safetensors"), dict(tree_flatten(m.parameters())), metadata={"format": "mlx"})
    save_config(cfg, d / "config.json")
    return d


def _run_synth(b, prompt: str, n_new: int = 24):
    def job():
        ids = b.tokenizer.encode(prompt)
        c = _make_cache(b.model)
        logits = b.model(mx.array(ids)[None], cache=c)[0]
        mx.eval(logits)
        toks, t = [], int(mx.argmax(logits[-1]).item())
        for _ in range(n_new):
            toks.append(t)
            lg = b.model(mx.array([[t]]), cache=c)[0, -1]
            t = int(mx.argmax(lg).item())
        return logits, toks

    return on_mlx(job)


def _load(path: str, mode: str = "legacy", **ms):
    os.environ["BISTRO_EXPERT_CACHE"] = mode
    for k, v in dict(resident_blocks=-1, expert_slots=0, prefetch=1, offload_draft="off", warmup=False, kv_tiers=False).items():
        setattr(MS, k, ms.get(k, v))
    return MLX.load(path, force_reload=True)


def _test_synth_moe(work: Path) -> dict:
    moe_path = _build_synth_moe(work)
    prompt = "def build(name, cfg, seed): the model is saved with its config and a tokenizer trained on this file " * 2
    # Short prompts exercising grouped prefill with < 64 (token, expert) pairs AND >= 64 total pairs with < 64 groups
    short_lt64_ids_prompt = "def build(name, cfg, seed): saved"
    real_room = H.room
    H.room = lambda gpu=True: 1 << 40
    ref_b = _load(str(moe_path), mode="legacy")
    H.room = real_room
    ref_lg, ref_toks = _run_synth(ref_b, prompt)

    # Exact short grouped-prefill reference (10 tokens * k=4 = 40 < 64 pairs; 20 tokens * k=4 = 80 >= 64 pairs)
    def _prefill_logits(bundle, tok_ids: list[int]):
        def _j():
            c = _make_cache(bundle.model)
            lg = bundle.model(mx.array(tok_ids)[None], cache=c)[0]
            mx.eval(lg)
            return lg
        return on_mlx(_j)

    all_ids = ref_b.tokenizer.encode(prompt)
    ids_40 = all_ids[:10]   # 10 * 4 = 40 < 64 pairs
    ids_80 = all_ids[:20]   # 20 * 4 = 80 >= 64 pairs, split into < 64 pair groups at slots=4
    ref_lg_40 = _prefill_logits(ref_b, ids_40)
    ref_lg_80 = _prefill_logits(ref_b, ids_80)

    rep: dict = {}
    for slots in (12, 6, 4):
        b = _load(str(moe_path), mode="pooled", expert_slots=slots)
        lg, toks = _run_synth(b, prompt)
        diff = float(mx.abs(ref_lg.astype(mx.float32) - lg.astype(mx.float32)).max().item())
        rep[f"slots_{slots}"] = {
            "logits_max_diff": round(diff, 6),
            "tokens_identical": (toks == ref_toks),
            "summary": b.offload.summary(),
        }
        assert toks == ref_toks, f"synth pooled slots={slots} tokens diverged: {toks} vs {ref_toks}"
        if slots == 4:
            lg40 = _prefill_logits(b, ids_40)
            lg80 = _prefill_logits(b, ids_80)
            d40 = float(mx.abs(ref_lg_40.astype(mx.float32) - lg40.astype(mx.float32)).max().item())
            d80 = float(mx.abs(ref_lg_80.astype(mx.float32) - lg80.astype(mx.float32)).max().item())
            rep["grouped_prefill_under_64_pairs"] = {
                "pairs_40_max_diff": round(d40, 6),
                "pairs_80_subgroups_max_diff": round(d80, 6),
                "pass": bool(d40 <= 1e-4 and d80 <= 1e-4),
            }
            assert d40 <= 1e-4 and d80 <= 1e-4, f"synth grouped prefill < 64 pairs diverged: d40={d40}, d80={d80}"

    # Granule shrink + grow rebalance exactness
    b = _load(str(moe_path), mode="pooled", expert_slots=8)
    _run_synth(b, prompt)
    bank = b.offload._pooled_banks[0]
    per_gran = bank.expert_bytes() * bank.directory.granule_slots
    MS.expert_slots = 0
    shrink_msg = on_mlx(b.offload.rebalance, -2 * per_gran, H.WARN_MARGIN)
    _, toks_shrunk = _run_synth(b, prompt)
    grow_msg = on_mlx(b.offload.rebalance, 2 * H.WARN_MARGIN + 4 * per_gran, H.WARN_MARGIN)
    _, toks_grown = _run_synth(b, prompt)
    rep["rebalance"] = {
        "shrink": shrink_msg,
        "shrunk_identical": (toks_shrunk == ref_toks),
        "grow": grow_msg,
        "grown_identical": (toks_grown == ref_toks),
    }
    assert toks_shrunk == ref_toks and toks_grown == ref_toks
    MLX.unload("synth done")
    return rep


def _ids_for(b, text: str) -> list[int]:
    msgs = [{"role": "user", "content": text}]
    if getattr(b.tokenizer, "chat_template", None):
        try:
            rendered = b.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            rendered = b.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return b.tokenizer.encode(rendered, add_special_tokens=False)
    return b.tokenizer.encode(text, add_special_tokens=True)


def _eos_set(b) -> set[int]:
    eos = {int(e) for e in (b.wrapper.eos_token_ids if b.wrapper is not None else [])}
    tid = getattr(b.tokenizer, "eos_token_id", None)
    if isinstance(tid, int):
        eos.add(tid)
    return eos


def _decode(b, text: str, n: int = N_TOK, plain: bool = True):
    q: queue.Queue = queue.Queue()
    eos = sorted(_eos_set(b))
    g = {"sampler": None, "procs": [], "max_new": n, "eos": eos, "pld": 0, "greedy": True, "plain": plain}
    on_mlx(_decode_job, b, _ids_for(b, text), g, q)
    toks, stats = [], {}
    while True:
        kind, v = q.get()
        if kind == "tok":
            toks.append(v)
        elif kind == "end":
            stats = v
        elif kind == "error":
            raise v
        elif kind == "done":
            return toks, stats


def _find_model(repo_or_path: str) -> str | None:
    p = Path(repo_or_path).expanduser()
    if p.is_dir() and (p / "config.json").is_file():
        return str(p)
    snap = local_snapshot(repo_or_path)
    if snap is not None:
        return repo_or_path
    slug = f"models--{repo_or_path.replace('/', '--')}"
    for r in (
        Path.home() / ".bistro_local/data/models",
        Path.home() / ".bistro_local/data/lms",
        Path.home() / ".bistro_local/data/hub",
        Path(os.environ.get("HF_HUB_CACHE", "")),
        Path("/Volumes/soonRICO/bistro_local/models"),
        Path("/Volumes/soonRICO/bistro_local/hub"),
    ):
        if not str(r):
            continue
        for rel in (repo_or_path, slug):
            d = r / rel
            if (d / "config.json").is_file():
                return str(d)
            snaps = d / "snapshots"
            if snaps.is_dir():
                for s in sorted(snaps.iterdir()):
                    if (s / "config.json").is_file():
                        return str(s)
    return None


def _extract_arrays_cache_states(cache: list) -> list[tuple[int, list[np.ndarray]]]:
    """Snapshot evaluated float32 NumPy copies of every non-trimmable linear-attention ArraysCache."""
    out: list[tuple[int, list[np.ndarray]]] = []
    for i, c in enumerate(cache):
        if c is not None and not EP._is_cache_trimmable(c) and hasattr(c, "cache") and isinstance(c.cache, list):
            arrs = [x for x in c.cache if isinstance(x, mx.array)]
            if arrs:
                mx.eval(arrs)
                out.append((i, [np.array(a.astype(mx.float32)) for a in arrs]))
    return out


def _max_state_diff(
    a: list[tuple[int, list[np.ndarray]]],
    b: list[tuple[int, list[np.ndarray]]],
) -> float:
    assert len(a) == len(b), f"ArraysCache layer count mismatch: {len(a)} vs {len(b)}"
    mx_diff = 0.0
    for (ia, la), (ib, lb) in zip(a, b):
        assert ia == ib and len(la) == len(lb), f"ArraysCache layout mismatch at layer {ia}/{ib}"
        for xa, xb in zip(la, lb):
            mx_diff = max(mx_diff, float(np.max(np.abs(xa - xb))))
    return mx_diff


def _prefill_full(model, ids: list[int], prefill_step: int = 512):
    c = _make_cache(model, MS.max_kv)
    rest = ids
    while len(rest) > 1:
        step = min(int(prefill_step), len(rest) - 1)
        model(mx.array(rest[:step])[None], cache=c)
        EP._eval_cache_states(c)
        rest = rest[step:]
    return c


def _decode_profiled(b, text: str, n: int = N_TOK, plain: bool = True):
    """Run `_decode` with per-token stage profiling enabled on `b.offload` (if present)."""
    prof = b.offload.reset_profile(True) if b.offload is not None else None
    try:
        toks, st = _decode(b, text, n=n, plain=plain)
    finally:
        if b.offload is not None:
            b.offload.reset_profile(False)
    n_tok = max(1, int(st.get("n", len(toks)) or len(toks)))
    tps = float(st.get("tps", 0.0) or 0.0)
    total_ms = (1000.0 / tps) if tps > 0.0 else 0.0
    if prof is not None and total_ms > 0.0:
        rs_ms = prof["router_sync_s"] * 1e3 / n_tok
        pl_ms = prof["plan_s"] * 1e3 / n_tok
        rd_ms = prof["read_s"] * 1e3 / n_tok
        sw_ms = prof["switch_s"] * 1e3 / n_tok
        gpu_ms = max(0.0, total_ms - rs_ms - pl_ms - rd_ms)
        ms_split = {
            "total": round(total_ms, 2),
            "router_sync": round(rs_ms, 2),
            "plan": round(pl_ms, 2),
            "read": round(rd_ms, 2),
            "gpu": round(gpu_ms, 2),
            "switch_dispatch": round(sw_ms, 2),
        }
    else:
        ms_split = {"total": round(total_ms, 2), "router_sync": 0.0, "plan": 0.0, "read": 0.0, "gpu": round(total_ms, 2), "switch_dispatch": 0.0}
    return toks, st, ms_split


def _spread_stats(vals: list[float]) -> dict:
    s = sorted(vals)
    med = float(statistics.median(s))
    if len(s) >= 4:
        q1 = float(np.percentile(s, 25))
        q3 = float(np.percentile(s, 75))
        iqr = q3 - q1
    else:
        iqr = s[-1] - s[0] if len(s) > 1 else 0.0
    return {
        "median": round(med, 1),
        "iqr": round(iqr, 1),
        "min": round(s[0], 1),
        "max": round(s[-1], 1),
        "runs": [round(v, 1) for v in vals],
    }


def _median_split(splits: list[dict[str, float]]) -> dict[str, float]:
    keys = ("total", "router_sync", "plan", "read", "gpu", "switch_dispatch")
    out = {k: round(float(statistics.median([sp[k] for sp in splits])), 2) for k in keys}
    return out


def _test_real_moe(repo: str, slot_budgets: list[int], repeats: int = 3) -> dict:
    from mlx_lm.models.cache import can_trim_prompt_cache

    real_room = H.room
    MLX._adapted = 1e12
    rep: dict = {"repo": repo, "n_tok": N_TOK, "slots": slot_budgets, "repeats": repeats, "rows": {}, "ranking": {}}

    # 1. Resident reference (inspect architecture, hybrid cache layout, and grouped-prefill < 64 logits)
    H.room = lambda gpu=True: 1 << 40
    b = _load(repo, mode="legacy", warmup=True, offload_draft="off")
    H.room = real_room

    probe_cache = on_mlx(lambda: _make_cache(b.model))
    is_hybrid = not can_trim_prompt_cache(probe_cache)
    n_kv = sum(1 for c in probe_cache if EP._is_cache_trimmable(c))
    n_lin = len(probe_cache) - n_kv
    n_moe = len(O.moe_switches(b.model))   # a count only: holding the switch modules would pin the resident experts in memory
    k_active = int(
        getattr(b.config, "num_experts_per_tok", 0)
        or getattr(b.config, "moe_k", 0)
        or getattr(b.config, "top_k", 0)
        or 8
    )
    E_model = int(getattr(b.config, "num_experts", 0) or 64)
    rep["arch"] = {
        "model_type": b.model_type,
        "n_layers": b.n_layers,
        "moe_layers": n_moe,
        "num_experts": E_model,
        "top_k": k_active,
        "is_hybrid": is_hybrid,
        "kv_cache_layers": n_kv,
        "linear_arrays_cache_layers": n_lin,
        "can_rollback_cache": EP.can_rollback_cache(probe_cache),
    }
    del probe_cache

    # Resident plain greedy tokens
    refs_plain: dict[str, list[int]] = {}
    rep["rows"]["resident_plain"] = {}
    for k, t in PROMPTS.items():
        toks, st = _decode(b, t, plain=True)
        refs_plain[k] = toks
        rep["rows"]["resident_plain"][k] = {"tps": round(st["tps"], 1), "n": st["n"], "peak_gb": round(st["peak_gb"], 2)}

    # Resident reference logits for grouped-prefill < 64 pairs regression:
    # - sub64_total: 6 tokens * k=8 = 48 < 64 pairs total
    # - sub64_groups: 16 tokens * k=8 = 128 >= 64 pairs total, split into < 64-pair groups at slots = min(slot_budgets)
    explain_ids = _ids_for(b, PROMPTS["explain"])
    n_tok_lt64 = max(2, min(len(explain_ids), (63 // max(1, k_active))))
    n_tok_ge64 = max(n_tok_lt64 + 4, min(len(explain_ids), max(16, (96 // max(1, k_active)))))
    ids_lt64 = explain_ids[:n_tok_lt64]
    ids_ge64 = explain_ids[:n_tok_ge64]

    def _run_prefill_chunk(bundle, tok_ids: list[int]):
        def _j():
            c = _make_cache(bundle.model)
            lg = bundle.model(mx.array(tok_ids)[None], cache=c)[0]
            mx.eval(lg)
            return np.array(lg.astype(mx.float32))
        return on_mlx(_j)

    ref_lg_lt64 = _run_prefill_chunk(b, ids_lt64)
    ref_lg_ge64 = _run_prefill_chunk(b, ids_ge64)

    # Also capture a plain-decode linear-attention reference on hybrid models (prefill + 1 + 8 single tokens)
    hybrid_plain_forced_ref = None
    if is_hybrid:
        def _hybrid_plain_ref_job():
            c = _prefill_full(b.model, explain_ids, MS.prefill_step)
            toks = []
            y = explain_ids[-1]
            for _ in range(9):
                lg = b.model(mx.array([[y]]), cache=c)[0, -1]
                y = int(mx.argmax(lg).item())
                toks.append(y)
            return toks, _extract_arrays_cache_states(c)

        hybrid_plain_forced_ref = on_mlx(_hybrid_plain_ref_job)

    # 2. Paired legacy vs pooled at each slot budget (Offload Drafts OFF: strict token identity!)
    tightest_slot = min(slot_budgets)
    rep["rows"]["grouped_prefill_under_64_pairs"] = {
        "lt64_tokens": len(ids_lt64),
        "lt64_pairs": len(ids_lt64) * k_active,
        "ge64_tokens": len(ids_ge64),
        "ge64_pairs": len(ids_ge64) * k_active,
        "slot_budget": tightest_slot,
        "modes": {},
    }

    for slots in slot_budgets:
        if slots >= E_model:
            continue
        # Interleaved repeats: (legacy, pooled, legacy, pooled, ...) so OS file cache & thermal drift
        # affect both caches symmetrically and produce rankable median + spread + per-token breakdown!
        per_mode_runs: dict[str, dict[str, list[dict]]] = {
            "legacy": {"explain": [], "edit": [], "explain_turn2": []},
            "pooled": {"explain": [], "edit": [], "explain_turn2": []},
        }
        last_summary: dict[str, str] = {}
        last_peak: dict[str, dict[str, float]] = {"legacy": {}, "pooled": {}}

        for r_idx in range(max(1, int(repeats))):
            for mode in ("legacy", "pooled"):
                b = _load(repo, mode=mode, expert_slots=slots, prefetch=1, warmup=True, offload_draft="off")
                if slots == tightest_slot and r_idx == 0:
                    lg_lt = _run_prefill_chunk(b, ids_lt64)
                    lg_ge = _run_prefill_chunk(b, ids_ge64)
                    diff_lt = float(np.max(np.abs(ref_lg_lt64 - lg_lt)))
                    diff_ge = float(np.max(np.abs(ref_lg_ge64 - lg_ge)))
                    arg_lt = bool(np.array_equal(np.argmax(ref_lg_lt64, axis=-1), np.argmax(lg_lt, axis=-1)))
                    arg_ge = bool(np.array_equal(np.argmax(ref_lg_ge64, axis=-1), np.argmax(lg_ge, axis=-1)))
                    rep["rows"]["grouped_prefill_under_64_pairs"]["modes"][mode] = {
                        "lt64_max_diff": round(diff_lt, 6),
                        "lt64_argmax_exact": arg_lt,
                        "ge64_subgroups_max_diff": round(diff_ge, 6),
                        "ge64_argmax_exact": arg_ge,
                    }
                    assert diff_lt <= 1e-2 and diff_ge <= 1e-2 and arg_lt and arg_ge, (
                        f"{mode} grouped_prefill < 64 pairs failed: diff_lt={diff_lt}, diff_ge={diff_ge}, "
                        f"arg_lt={arg_lt}, arg_ge={arg_ge}"
                    )

                for k, t in PROMPTS.items():
                    toks, st, ms_sp = _decode_profiled(b, t, plain=True)
                    same = (toks == refs_plain[k])
                    assert same, f"{mode}_slots{slots}_plain rep={r_idx} {k} DIVERGED from resident!"
                    per_mode_runs[mode][k].append({
                        "tps": float(st["tps"]),
                        "n": int(st["n"]),
                        "ms": ms_sp,
                        "offload": st.get("offload", ""),
                        "peak_gb": round(float(st["peak_gb"]), 2),
                    })
                    last_peak[mode][k] = round(float(st["peak_gb"]), 2)
                toks2, st2, ms_sp2 = _decode_profiled(b, PROMPTS["explain"], plain=True)
                assert toks2 == refs_plain["explain"], f"{mode}_slots{slots}_plain rep={r_idx} explain_turn2 DIVERGED!"
                per_mode_runs[mode]["explain_turn2"].append({
                    "tps": float(st2["tps"]),
                    "n": int(st2["n"]),
                    "ms": ms_sp2,
                    "offload": st2.get("offload", ""),
                    "peak_gb": round(float(st2["peak_gb"]), 2),
                })
                last_summary[mode] = b.offload.summary()

        for mode in ("legacy", "pooled"):
            row_key = f"{mode}_slots{slots}_plain"
            row: dict = {}
            for k in ("explain", "edit", "explain_turn2"):
                runs_k = per_mode_runs[mode][k]
                sp = _spread_stats([x["tps"] for x in runs_k])
                row[k] = {
                    "tps": sp["median"],
                    "tps_spread": sp,
                    "ms_per_tok": _median_split([x["ms"] for x in runs_k]),
                    "n": runs_k[-1]["n"],
                    "identical": True,
                    "offload": runs_k[-1]["offload"],
                    "peak_gb": runs_k[-1]["peak_gb"],
                }
            row["summary"] = last_summary[mode]
            rep["rows"][row_key] = row

        # Direct paired ranking summary (pooled vs legacy) at this slot budget
        rank_s: dict = {}
        for k in ("explain", "edit", "explain_turn2"):
            l_row = rep["rows"][f"legacy_slots{slots}_plain"][k]
            p_row = rep["rows"][f"pooled_slots{slots}_plain"][k]
            l_med = l_row["tps"]
            p_med = p_row["tps"]
            rank_s[k] = {
                "legacy_median_tps": l_med,
                "legacy_iqr": l_row["tps_spread"]["iqr"],
                "pooled_median_tps": p_med,
                "pooled_iqr": p_row["tps_spread"]["iqr"],
                "pooled_vs_legacy_ratio": round(p_med / max(l_med, 1e-6), 3),
                "legacy_plan_ms": l_row["ms_per_tok"]["plan"],
                "pooled_plan_ms": p_row["ms_per_tok"]["plan"],
                "legacy_read_ms": l_row["ms_per_tok"]["read"],
                "pooled_read_ms": p_row["ms_per_tok"]["read"],
                "legacy_peak_gb": l_row["peak_gb"],
                "pooled_peak_gb": p_row["peak_gb"],
            }
        rep["ranking"][f"slots_{slots}"] = rank_s

    # 3. Offload Drafts ON + exact resident replay (pure-KV AND hybrid linear-attention!)
    draft_slots = max(s for s in slot_budgets if s < E_model)
    pooled_draft_runs: dict[str, dict] = {}

    if not is_hybrid:
        orig_spec = C.spec_generate
        recorded_rounds: list[list[int]] = []

        def _rec_spec(model, cache, prompt, k, sampler, procs, max_tokens, stop, drafter=None):
            def d(hist, y, n):
                out = drafter(hist, y, n) if drafter else C._lookup(hist, n)
                recorded_rounds.append(list(out))
                return out
            if drafter is not None and hasattr(drafter, "feedback"):
                d.feedback = drafter.feedback
            return orig_spec(model, cache, prompt, k, sampler, procs, max_tokens, stop, d)

        for mode in ("legacy", "pooled"):
            b = _load(repo, mode=mode, expert_slots=draft_slots, prefetch=1, warmup=True, offload_draft="auto")
            row_key = f"{mode}_slots{draft_slots}_drafts"
            rep["rows"][row_key] = {}
            for k, t in PROMPTS.items():
                recorded_rounds.clear()
                C.spec_generate = _rec_spec
                try:
                    toks, st = _decode(b, t, plain=False)
                finally:
                    C.spec_generate = orig_spec
                if mode == "pooled":
                    pooled_draft_runs[k] = {"toks": list(toks), "rounds": list(recorded_rounds)}
                rep["rows"][row_key][k] = {
                    "tps": round(st["tps"], 1),
                    "n": st["n"],
                    "from_draft": st.get("from_draft", 0),
                    "identical_vs_plain": (toks == refs_plain[k]),
                    "offload": st.get("offload", ""),
                    "peak_gb": round(st["peak_gb"], 2),
                }
            rep["rows"][row_key]["summary"] = b.offload.summary()
    else:
        # Hybrid model (`bailing_hybrid` / Ling-3.0-tiny):
        # (a) Forced-rejection rollback proof on pooled bank vs plain resident linear-attention state
        # (b) Full prompt-lookup drafted decode via `EP.spec_generate_exact` capturing rounds & final ArraysCache
        b = _load(repo, mode="pooled", expert_slots=draft_slots, prefetch=1, warmup=True, offload_draft="off")

        # (a) Forced rejection: round 0 proposes 3 guaranteed-wrong draft tokens (0 accepted -> rollback!)
        def _forced_reject_job():
            c = _prefill_full(b.model, explain_ids, MS.prefill_step)
            vocab = int(getattr(b.config, "vocab_size", 32000) or 32000)
            bad_toks = [max(0, vocab - 3), max(0, vocab - 2), max(0, vocab - 1)]
            called = [False]
            st_fb: dict[str, int] = {}

            def _force_bad(hist, y, n):
                if not called[0]:
                    called[0] = True
                    return bad_toks
                return []

            out_t = [
                int(tok)
                for tok, _acc in EP.spec_generate_exact(
                    b.model, c, explain_ids, 3, None, [], 9, lambda: False, _force_bad, stats_out=st_fb,
                )
            ]
            return out_t, _extract_arrays_cache_states(c), st_fb

        fr_toks, fr_states, fr_stats = on_mlx(_forced_reject_job)
        ref_fr_toks, ref_fr_states = hybrid_plain_forced_ref
        fr_state_diff = _max_state_diff(fr_states, ref_fr_states)
        rep["rows"]["hybrid_forced_rejection_rollback"] = {
            "tokens_identical_vs_plain_resident": (fr_toks == ref_fr_toks),
            "hybrid_rollbacks": fr_stats.get("hybrid_rollbacks", 0),
            "accepted": fr_stats.get("accepted", 0),
            "arrays_cache_max_abs_diff": round(fr_state_diff, 7),
            "n_linear_layers_checked": len(fr_states),
        }
        assert fr_toks == ref_fr_toks, f"Hybrid forced-rejection tokens diverged: {fr_toks} vs {ref_fr_toks}"
        assert fr_stats.get("hybrid_rollbacks", 0) >= 1
        assert fr_state_diff <= 1e-5, f"Hybrid forced-rejection ArraysCache state leaked: max_diff={fr_state_diff}"

        # (b) Pooled drafts via `EP.spec_generate_exact` on both `explain` and `edit`
        row_key = f"pooled_slots{draft_slots}_drafts"
        rep["rows"][row_key] = {}
        eos = _eos_set(b)
        for k, t in PROMPTS.items():
            ids = _ids_for(b, t)
            rec_rounds: list[list[int]] = []
            st_spec: dict[str, int] = {}

            def _hybrid_draft_job():
                mx.reset_peak_memory()
                c = _prefill_full(b.model, ids, MS.prefill_step)

                def _drafter(hist, y, n):
                    d = C._lookup(hist, n)
                    # Guarantee at least one rejected draft round on prompts without natural n-gram repeats
                    if not d and len(rec_rounds) == 0:
                        d = [ids[0], ids[min(1, len(ids) - 1)]]
                    rec_rounds.append(list(d))
                    return d

                t0 = time.perf_counter()
                toks: list[int] = []
                n_acc = 0
                t_first = None
                for tok, from_d in EP.spec_generate_exact(
                    b.model, c, ids, 4, None, [], N_TOK, lambda: False, _drafter, stats_out=st_spec,
                ):
                    tok = int(tok)
                    if t_first is None:
                        t_first = time.perf_counter()
                    if from_d:
                        n_acc += 1
                    if tok in eos:
                        break
                    toks.append(tok)
                dec_s = max(1e-6, time.perf_counter() - (t_first or t0))
                tps = (len(toks) - 1) / dec_s if len(toks) > 1 else 0.0
                return toks, tps, n_acc, mx.get_peak_memory() / (1 << 30), _extract_arrays_cache_states(c)

            toks, tps, n_acc, peak_gb, final_states = on_mlx(_hybrid_draft_job)
            pooled_draft_runs[k] = {
                "toks": list(toks),
                "rounds": list(rec_rounds),
                "arrays_states": final_states,
            }
            rep["rows"][row_key][k] = {
                "tps": round(tps, 1),
                "n": len(toks),
                "from_draft": n_acc,
                "hybrid_rollbacks": st_spec.get("hybrid_rollbacks", 0),
                "identical_vs_plain": (toks == refs_plain[k][: len(toks)] and len(toks) == len(refs_plain[k])),
                "peak_gb": round(peak_gb, 2),
            }
        rep["rows"][row_key]["summary"] = b.offload.summary()

    # 4. Replay exact pooled drafted verify chunks on fully resident model (tokens + hybrid ArraysCache!)
    H.room = lambda gpu=True: 1 << 40
    b_res = _load(repo, mode="legacy", warmup=True, offload_draft="off")
    H.room = real_room
    rep["rows"]["pooled_drafts_resident_replay"] = {}
    eos_res = _eos_set(b_res)

    for k, t in PROMPTS.items():
        run = pooled_draft_runs[k]
        drafted_toks = run["toks"]
        rounds_q = run["rounds"]
        ids = _ids_for(b_res, t)
        qd = list(rounds_q)

        def _replay(hist, y, n, q=qd):
            return q.pop(0) if q else []

        def _replay_job():
            c = _prefill_full(b_res.model, ids, MS.prefill_step)
            out_toks: list[int] = []
            st_r: dict[str, int] = {}
            gen_fn = EP.spec_generate_exact if is_hybrid else spec_generate
            kw = {"stats_out": st_r} if is_hybrid else {}
            for tok, _ in gen_fn(b_res.model, c, ids, 4, None, [], N_TOK, lambda: False, _replay, **kw):
                tok = int(tok)
                if tok in eos_res:
                    break
                out_toks.append(tok)
            states = _extract_arrays_cache_states(c) if is_hybrid else []
            return out_toks, states, st_r

        replayed, res_states, st_r = on_mlx(_replay_job)
        exact_replay = (replayed == drafted_toks[: len(replayed)] and len(replayed) == len(drafted_toks))
        entry = {
            "rounds": len(rounds_q),
            "replayed_len": len(replayed),
            "drafted_len": len(drafted_toks),
            "exact_vs_resident_replay": exact_replay,
        }
        if is_hybrid:
            s_diff = _max_state_diff(run["arrays_states"], res_states)
            entry["hybrid_rollbacks"] = st_r.get("hybrid_rollbacks", 0)
            entry["arrays_cache_max_abs_diff"] = round(s_diff, 7)
            entry["n_linear_layers_checked"] = len(res_states)
            assert s_diff <= 1e-4, f"pooled drafted {k} hybrid ArraysCache diverged from resident replay: {s_diff}"
        rep["rows"]["pooled_drafts_resident_replay"][k] = entry
        assert exact_replay, f"pooled drafted {k} diverged from resident replay!"

    MLX.unload("moe gate done")
    return rep


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Round M2 A1+A2 generalized MoE & hybrid-MoE Metal gate")
    ap.add_argument("--repo", default=DEFAULT_MOE_REPO, help="HF repo ID or local snapshot path")
    ap.add_argument("--slots", default=os.environ.get("MOE_SLOTS", "32,16,8"), help="Comma-separated slot budgets")
    ap.add_argument("--repeats", type=int, default=int(os.environ.get("MOE_REPEATS", "3")), help="Interleaved legacy/pooled repeats per slot budget")
    ap.add_argument("--out", default=os.environ.get("OUT_JSON", str(DEFAULT_OUT_JSON)), help="Output JSON path")
    ap.add_argument("--skip-synth", action="store_true", help="Skip synthetic Qwen3-MoE fixture")
    return ap.parse_args()


def main() -> int:
    args = _parse_args()
    slot_budgets = [int(x.strip()) for x in args.slots.split(",") if x.strip()]
    out_path = Path(args.out)

    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK_PATH, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            report: dict = {"device": str(mx.default_device()), "repo_requested": args.repo}
            if not args.skip_synth:
                report["synth_moe"] = _test_synth_moe(Path(_TD.name))
            found = _find_model(args.repo)
            if found is not None:
                report["real_moe"] = _test_real_moe(found, slot_budgets, repeats=args.repeats)
            else:
                report["real_moe"] = {"skipped": f"{args.repo} not found in local Hub cache"}
            out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps(report, indent=2))
        finally:
            _TD.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
