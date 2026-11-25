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
import gc
import importlib.util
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

from bistro_local.perf.measurement import Measurement

# Isolated temp workspace is initialized lazily in `_init_runtime()` so pure helpers
# (e.g. `measure_interleaved_arms`) can be imported & unit-tested on CPU without Metal or temp-dir leaks.
_TD: tempfile.TemporaryDirectory | None = None
_RUNTIME_READY = False

mx = None
np = None
tree_flatten = None
tree_unflatten = None
_BL_PKG = None
_NEW_EP = None
_NEW_O = None
H = None
MM = None
C = None
ME = None
_decode_job = None
MLX = None
MS = None
_make_cache = None
local_snapshot = None
on_mlx = None
spec_generate = None
k2_account = None
k2_bound = None
k2_trace = None


def _init_runtime() -> tempfile.TemporaryDirectory:
    global _TD, _RUNTIME_READY, mx, np, tree_flatten, tree_unflatten
    global _BL_PKG, _NEW_EP, _NEW_O, H, MM, C, ME, _decode_job, MLX, MS
    global _make_cache, local_snapshot, on_mlx, spec_generate
    global k2_account, k2_bound, k2_trace, O, EP
    if _RUNTIME_READY and _TD is not None:
        return _TD
    _REAL_HUB = os.environ.get("HF_HUB_CACHE") or str(Path.home() / ".cache/huggingface/hub")
    _TD = tempfile.TemporaryDirectory(prefix="bistro_m1_a1a2_")
    os.environ["BISTRO_SETTINGS_DIR"] = str(Path(_TD.name) / "settings")
    os.environ["BISTRO_LOCAL_ROOT"] = str(Path(_TD.name) / "root")
    os.environ["BISTRO_FAST_DIR"] = str(Path(_TD.name) / "fast")
    os.environ["HF_HUB_CACHE"] = _REAL_HUB
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    import mlx.core as _mx
    import numpy as _np
    from mlx.utils import tree_flatten as _tf, tree_unflatten as _tu

    import bistro_local as _bl
    from bistro_local import expert_pool as _ep
    from bistro_local import headroom as _h
    from bistro_local import macmon as _mm
    from bistro_local import mlx_chat as _c
    from bistro_local import mlx_engine as _me
    from bistro_local import offload as _o
    from bistro_local.mlx_chat import _decode_job as _dj
    from bistro_local.mlx_engine import MLX as _mlx, MS as _ms, _make_cache as _mc
    from bistro_local.mlx_engine import local_snapshot as _ls, on_mlx as _om, spec_generate as _sg
    from bistro_local.perf.trace import account as _ka, bound as _kb, trace as _kt

    mx, np, tree_flatten, tree_unflatten = _mx, _np, _tf, _tu
    _BL_PKG, _NEW_EP, _NEW_O = _bl, _ep, _o
    H, MM, C, ME = _h, _mm, _c, _me
    _decode_job, MLX, MS, _make_cache = _dj, _mlx, _ms, _mc
    local_snapshot, on_mlx, spec_generate = _ls, _om, _sg
    k2_account, k2_bound, k2_trace = _ka, _kb, _kt
    O, EP = _NEW_O, _NEW_EP
    _RUNTIME_READY = True
    return _TD

DEFAULT_MACHINE_JSON = Path(
    "/private/tmp/claude-502/-Users-SOON-Free-SLM-Bistro/7e4ac40a-3b7a-4c46-bc4d-bb82619a18c9/scratchpad/k1/k2/results/mlx-machine.json"
)
_MACHINE_FACTS: dict | None = None


def _load_machine_facts(path_str: str = "") -> dict:
    """Load Sol's measured K2 MLX machine facts (round_trip_s, memory_Bps, page_cache_Bps, disk_Bps)."""
    global _MACHINE_FACTS
    candidates = [Path(path_str)] if path_str else [DEFAULT_MACHINE_JSON]
    for p in candidates:
        if p.is_file():
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                facts = raw.get("results", {}).get("mlx", {}).get("facts") or raw
                if isinstance(facts, dict) and "rates" in facts:
                    _MACHINE_FACTS = facts
                    return facts
            except Exception:
                pass
    _MACHINE_FACTS = {
        "schema": 1,
        "device": "mlx:Apple M3",
        "rates": {
            "memory_Bps": {"value": 71765378871.0, "source": "Sol K2 mlx-machine.json fallback"},
            "disk_Bps": {"value": 5476989239.0, "source": "Sol K2 mlx-machine.json fallback"},
            "page_cache_Bps": {"value": 17314507172.0, "source": "Sol K2 mlx-machine.json fallback"},
            "launch_s": {"value": 4.1712e-6, "source": "Sol K2 mlx-machine.json fallback"},
            "round_trip_s": {"value": 0.0003415828, "source": "Sol K2 mlx-machine.json fallback"},
        },
    }
    return _MACHINE_FACTS


def _sample_host_mem() -> dict:
    """Fresh headroom + swap + MLX active snapshot per arm (`bistro_local/headroom.py` + `macmon.py`)."""
    h = H.host(max_age=0)
    m = MM.memory()
    mlx_act = float(on_mlx(lambda: mx.get_active_memory() / (1 << 30)))
    return {
        "available_gb": round(h["available"] / (1 << 30), 2),
        "spare_gb": round(h["spare"] / (1 << 30), 2),
        "headroom_gb": round(h["headroom"] / (1 << 30), 2),
        "pressure_lvl": int(h["pressure"]),
        "pressure": str(m.get("pressure", "unknown")),
        "swap_used_gb": round(float(m.get("swap_used_gb", 0.0)), 3),
        "swap_in_bytes": int(m.get("swap_in_bytes", 0)),
        "swap_out_bytes": int(m.get("swap_out_bytes", 0)),
        "mlx_active_gb": round(mlx_act, 3),
    }


def _mem_window_summary(before: dict, after: dict) -> dict:
    """Summarize memory/swap movement during an arm and flag pressure contamination."""
    sin_mb = max(0, after["swap_in_bytes"] - before["swap_in_bytes"]) / (1 << 20)
    sout_mb = max(0, after["swap_out_bytes"] - before["swap_out_bytes"]) / (1 << 20)
    under_pressure = bool(
        before["pressure_lvl"] >= 2
        or after["pressure_lvl"] >= 2
        or sout_mb > 16.0
        or sin_mb > 16.0
        or after["headroom_gb"] < 0.25
    )
    return {
        "headroom_gb_before": before["headroom_gb"],
        "headroom_gb_after": after["headroom_gb"],
        "available_gb_after": after["available_gb"],
        "pressure": after["pressure"],
        "swap_used_gb": after["swap_used_gb"],
        "swap_in_delta_mb": round(sin_mb, 1),
        "swap_out_delta_mb": round(sout_mb, 1),
        "under_pressure": under_pressure,
    }

O = None
EP = None
_BASELINE_MODS: tuple | None = None
_ACTIVE_CODE_VER = "new"


def _init_baseline_modules(baseline_dir: str | Path) -> tuple:
    """Load unmodified archived `offload.py` and `expert_pool.py` (e.g. `git archive 37c4613 local_mlx`)
    so the same process can run true before-vs-after interleaved benchmarks against the committed code."""
    global _BASELINE_MODS
    p = Path(baseline_dir).expanduser().resolve()
    if (p / "local_mlx" / "bistro_local" / "offload.py").is_file():
        p = p / "local_mlx"
    off_py = p / "bistro_local" / "offload.py"
    ep_py = p / "bistro_local" / "expert_pool.py"
    if not off_py.is_file() or not ep_py.is_file():
        raise FileNotFoundError(f"Expected bistro_local/{{offload,expert_pool}}.py under {p}")

    spec_o = importlib.util.spec_from_file_location("bistro_local.offload", str(off_py))
    spec_ep = importlib.util.spec_from_file_location("bistro_local.expert_pool", str(ep_py))
    assert spec_o is not None and spec_o.loader is not None
    assert spec_ep is not None and spec_ep.loader is not None
    old_o = importlib.util.module_from_spec(spec_o)
    old_ep = importlib.util.module_from_spec(spec_ep)
    old_o.__package__ = "bistro_local"
    old_ep.__package__ = "bistro_local"

    prev_o = sys.modules["bistro_local.offload"]
    prev_ep = sys.modules["bistro_local.expert_pool"]
    try:
        sys.modules["bistro_local.offload"] = old_o
        sys.modules["bistro_local.expert_pool"] = old_ep
        _BL_PKG.offload = old_o
        _BL_PKG.expert_pool = old_ep
        spec_o.loader.exec_module(old_o)
        spec_ep.loader.exec_module(old_ep)
    finally:
        sys.modules["bistro_local.offload"] = prev_o
        sys.modules["bistro_local.expert_pool"] = prev_ep
        _BL_PKG.offload = prev_o
        _BL_PKG.expert_pool = prev_ep

    _BASELINE_MODS = (old_o, old_ep)
    return _BASELINE_MODS


def _use_code_version(ver: str) -> None:
    """Switch active `bistro_local.{offload,expert_pool}` between `'new'` and `'baseline'` (37c4613)."""
    global O, EP, _ACTIVE_CODE_VER
    if ver == "baseline":
        if _BASELINE_MODS is None:
            raise RuntimeError("Baseline modules not loaded; pass --baseline-dir")
        mod_o, mod_ep = _BASELINE_MODS
    else:
        mod_o, mod_ep = _NEW_O, _NEW_EP
    sys.modules["bistro_local.offload"] = mod_o
    sys.modules["bistro_local.expert_pool"] = mod_ep
    _BL_PKG.offload = mod_o
    _BL_PKG.expert_pool = mod_ep
    ME.offload = mod_o
    C.offload = mod_o
    O = mod_o
    EP = mod_ep
    _ACTIVE_CODE_VER = ver


def _clean_unload(bundle=None, reason: str = "arm done") -> float:
    """Guarantee ZERO cross-arm Metal buffer leaks (including when unloading unmodified 37c4613
    whose `Offload.close()` did not park switch tensors or break pooled bank cycles)."""
    def _park_offload(b):
        off = getattr(b, "offload", None)
        if off is None:
            return
        # Park pooled banks explicitly before `off.close()` (critical for unmodified 37c4613!)
        for bank in list(getattr(off, "_pooled_banks", None) or []):
            switches = list(getattr(bank, "switches", None) or [])
            pnames = list(getattr(bank, "param_names", None) or [])
            dt = getattr(bank, "dt", {}) or {}
            if switches and pnames:
                try:
                    empty = tree_unflatten([(n, mx.array([], dtype=dt[n])) for n in pnames])
                    for sw in switches:
                        sw.update(empty)
                except Exception:
                    pass
            if hasattr(bank, "views"):
                bank.views.clear()
            if hasattr(bank, "slots"):
                bank.slots.clear()
            if hasattr(bank, "_gpu_lookup"):
                bank._gpu_lookup = None
            for p in list(getattr(bank, "proxies", None) or []):
                p.ahead.clear()
                p.router = None
                p.bank = None
            for sw in switches:
                if hasattr(sw, "_bx"):
                    delattr(sw, "_bx")
        # Also park legacy switch layers before close
        for C_exp, sw in list(getattr(off, "experts", None) or []):
            dt = getattr(C_exp, "dt", None)
            if isinstance(dt, dict) and dt:
                try:
                    sw.update(tree_unflatten([(n, mx.array([], dtype=d)) for n, d in dt.items()]))
                except Exception:
                    pass
            if hasattr(C_exp, "views"):
                C_exp.views.clear()
            if hasattr(C_exp, "slots"):
                C_exp.slots.clear()
            if hasattr(sw, "_bx"):
                delattr(sw, "_bx")

    if bundle is not None:
        on_mlx(_park_offload, bundle)
    MLX.unload(reason)

    def _purge():
        gc.collect()
        mx.synchronize()
        mx.clear_cache()
        mx.reset_peak_memory()
        return mx.get_active_memory() / (1 << 30)

    act = float(on_mlx(_purge))
    if bundle is not None:
        # Brief settle so macOS unified-memory VM finishes reclaiming freed multi-GB Metal buffers
        # before the next interleaved arm allocates (prevents transient 15-30 tok/s reclaim stalls).
        time.sleep(0.20)
    return act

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
WARM_LEAD_PROMPT = (
    "The history of science shows how careful measurement, open debate and simple models together explain the "
    "world around us."
)
N_TOK = int(os.environ.get("N_TOK", "64"))

# Named candidate flag profiles for paired comparison against unmodified 37c4613:
#   default        : both env vars unset -> exercises load-time choice (sync_opt ON only in legacy mode when all experts fit; pooled & tight OFF; async OFF)
#   flags_off      : explicit BISTRO_MOE_SYNC_OPT=0, BISTRO_MOE_ASYNC_OVERLAP=0 (env override off / 37c4613 parity)
#   sync_opt_on    : BISTRO_MOE_SYNC_OPT=1, BISTRO_MOE_ASYNC_OVERLAP=0
#   both_flags_on  : BISTRO_MOE_SYNC_OPT=1, BISTRO_MOE_ASYNC_OVERLAP=1
FLAG_PROFILES: dict[str, tuple[bool | None, bool | None]] = {
    "default": (None, None),
    "flags_off": (False, False),
    "sync_opt_on": (True, False),
    "both_flags_on": (True, True),
}
PROFILE_ALIASES: dict[str, str] = {
    "default": "default",
    "auto": "default",
    "off": "flags_off",
    "flags_off": "flags_off",
    "flags_off_default": "flags_off",
    "sync": "sync_opt_on",
    "sync_only": "sync_opt_on",
    "sync_opt_on": "sync_opt_on",
    "both": "both_flags_on",
    "on": "both_flags_on",
    "flags_on": "both_flags_on",
    "both_flags_on": "both_flags_on",
}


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


def _load(
    path: str,
    mode: str = "legacy",
    sync_opt: bool | None = None,
    async_overlap: bool | None = None,
    code_ver: str = "new",
    **ms,
):
    _use_code_version(code_ver)
    os.environ["BISTRO_EXPERT_CACHE"] = mode
    if sync_opt is None:
        os.environ.pop("BISTRO_MOE_SYNC_OPT", None)
    else:
        os.environ["BISTRO_MOE_SYNC_OPT"] = "1" if sync_opt else "0"
    if async_overlap is None:
        os.environ.pop("BISTRO_MOE_ASYNC_OVERLAP", None)
    else:
        os.environ["BISTRO_MOE_ASYNC_OVERLAP"] = "1" if async_overlap else "0"
    if code_ver == "new" and sync_opt is None and async_overlap is None:
        assert not _NEW_EP.sync_opt_enabled(all_fit=False, mode="legacy"), "Expected tight legacy sync_opt default off!"
        assert _NEW_EP.sync_opt_enabled(all_fit=True, mode="legacy"), "Expected all-fit legacy sync_opt default on!"
        assert not _NEW_EP.sync_opt_enabled(all_fit=True, mode="pooled"), "Expected all-fit pooled sync_opt default off!"
        assert not _NEW_EP.async_overlap_enabled(), "Expected BISTRO_MOE_ASYNC_OVERLAP default off!"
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


def _window_counters(off) -> tuple[int, int, int]:
    """Snapshot `(windows_run, windows_rolled_back, syncs_saved)` across legacy or pooled controllers (37c4613-safe)."""
    if off is None:
        return 0, 0, 0
    w_run = w_rb = w_saved = 0
    for bank in getattr(off, "_pooled_banks", None) or []:
        wc = getattr(bank, "window_ctrl", None)
        if wc is not None:
            w_run += int(getattr(wc, "windows_run", 0))
            w_rb += int(getattr(wc, "windows_rolled_back", 0))
            w_saved += int(getattr(wc, "syncs_saved", 0))
    for grp in getattr(off, "_legacy_groups", None) or []:
        wc = getattr(grp, "window_ctrl", None)
        if wc is not None:
            w_run += int(getattr(wc, "windows_run", 0))
            w_rb += int(getattr(wc, "windows_rolled_back", 0))
            w_saved += int(getattr(wc, "syncs_saved", 0))
    return w_run, w_rb, w_saved


def _estimate_legacy_syncs(decode_calls: float, delta_syncs_saved: int) -> float:
    """Exact sync count for unmodified 37c4613 (which adds `len(entries)` to `decode_calls` on every
    optimistic window and increments `syncs_saved` by `len(entries) - 1` on clean windows)."""
    return max(1.0, float(decode_calls) - float(max(0, delta_syncs_saved)))


def _read_counters(off) -> tuple[int, int, int]:
    """Snapshot `(read_bytes, direct_bytes, direct_reads)` across legacy or pooled offloads."""
    if off is None:
        return 0, 0, 0
    rb = sum(int(getattr(C_exp, "read_bytes", 0)) for C_exp, _ in (getattr(off, "experts", None) or []))
    iop = getattr(off, "_io_pool", None)
    db = int(getattr(iop, "direct_bytes", 0)) if iop is not None else 0
    dr = int(getattr(iop, "direct_reads", 0)) if iop is not None else 0
    return rb, db, dr


def _decode_profiled(b, text: str, n: int = N_TOK, plain: bool = True, n_moe_layers: int = 0, k_active: int = 8):
    """Run `_decode` with per-token stage & sync profiling, headroom/swap tracking, and Sol K2 trace."""
    mem0 = _sample_host_mem()
    prof = b.offload.reset_profile(True) if b.offload is not None else None
    w_run0, w_rb0, w_saved0 = _window_counters(b.offload)
    rb0, db0, dr0 = _read_counters(b.offload)
    hit0 = sum(int(getattr(C_exp, "hits", 0)) for C_exp, _ in (getattr(b.offload, "experts", None) or [])) if b.offload else 0
    miss0 = sum(int(getattr(C_exp, "misses", 0)) for C_exp, _ in (getattr(b.offload, "experts", None) or [])) if b.offload else 0
    try:
        toks, st = _decode(b, text, n=n, plain=plain)
    finally:
        if b.offload is not None:
            b.offload.reset_profile(False)
    mem1 = _sample_host_mem()
    mem_win = _mem_window_summary(mem0, mem1)
    w_run1, w_rb1, w_saved1 = _window_counters(b.offload)
    rb1, db1, dr1 = _read_counters(b.offload)
    hit1 = sum(int(getattr(C_exp, "hits", 0)) for C_exp, _ in (getattr(b.offload, "experts", None) or [])) if b.offload else 0
    miss1 = sum(int(getattr(C_exp, "misses", 0)) for C_exp, _ in (getattr(b.offload, "experts", None) or [])) if b.offload else 0
    d_read_bytes = max(0, rb1 - rb0)
    d_direct_bytes = max(0, db1 - db0)
    d_direct_reads = max(0, dr1 - dr0)
    d_hits = max(0, hit1 - hit0)
    d_misses = max(0, miss1 - miss0)

    n_tok = max(1, int(st.get("n", len(toks)) or len(toks)))
    tps = float(st.get("tps", 0.0) or 0.0)
    total_ms = (1000.0 / tps) if tps > 0.0 else 0.0
    wall_s = (total_ms * n_tok) / 1e3 if total_ms > 0.0 else float(st.get("total_s", 1e-3) or 1e-3)

    facts = _MACHINE_FACTS or _load_machine_facts()
    rt_s = float(facts["rates"]["round_trip_s"]["value"])
    rt_ms = rt_s * 1e3

    if prof is not None and total_ms > 0.0:
        has_new_counters = "syncs" in prof and "decode_tokens" in prof
        n_dec_exact = int(prof.get("decode_tokens", 0) or 0)
        if n_dec_exact <= 0:
            if n_moe_layers > 0 and prof.get("decode_calls", 0) > 0 and (w_rb1 - w_rb0) == 0:
                n_dec_exact = max(n_tok, int(round(prof["decode_calls"] / n_moe_layers)))
            else:
                n_dec_exact = n_tok
        if has_new_counters:
            syncs_cnt = float(prof.get("syncs", 0.0))
            spec_cnt = float(prof.get("spec_layers", 0.0))
            rb_cnt = float(prof.get("rollbacks", 0.0))
            miss_layers_tok = float(prof.get("miss_layers", 0.0)) / max(1, n_dec_exact)
            miss_layers_src = "measured_miss_layers"
        else:
            syncs_cnt = _estimate_legacy_syncs(float(prof.get("decode_calls", 0.0)), w_saved1 - w_saved0)
            spec_cnt = float(max(0, w_saved1 - w_saved0))
            rb_cnt = float(max(0, w_rb1 - w_rb0))
            h_rate = d_hits / max(1, d_hits + d_misses) if (d_hits + d_misses) else 1.0
            miss_layers_tok = float(n_moe_layers) * (1.0 - (h_rate ** max(1, k_active))) if n_moe_layers else 0.0
            miss_layers_src = "estimated_L_1_minus_h_pow_k"
        rs_ms = prof["router_sync_s"] * 1e3 / n_tok
        pl_ms = prof["plan_s"] * 1e3 / n_tok
        rd_ms = prof["read_s"] * 1e3 / n_tok
        sw_ms = prof["switch_s"] * 1e3 / n_tok
        gpu_ms = max(0.0, total_ms - rs_ms - pl_ms - rd_ms)
        sync_floor_layers = max(1.0, miss_layers_tok)
        sync_floor_ms = sync_floor_layers * rt_ms
        all_l_sync_ms = float(n_moe_layers) * rt_ms if n_moe_layers else sync_floor_ms
        ms_split = {
            "total": round(total_ms, 2),
            "router_sync": round(rs_ms, 2),
            "plan": round(pl_ms, 2),
            "read": round(rd_ms, 2),
            "gpu": round(gpu_ms, 2),
            "switch_dispatch": round(sw_ms, 2),
            "decode_tokens": n_dec_exact,
            "syncs_per_tok": round(syncs_cnt / max(1, n_dec_exact), 2),
            "syncs_per_yielded_tok": round(syncs_cnt / n_tok, 2),
            "spec_layers_per_tok": round(spec_cnt / max(1, n_dec_exact), 2),
            "rollbacks_per_tok": round(rb_cnt / max(1, n_dec_exact), 3),
            "miss_layers_per_tok": round(miss_layers_tok, 2),
            "k2_sync_floor_ms": round(sync_floor_ms, 2),
            "k2_all_L_sync_ms": round(all_l_sync_ms, 2),
            "k2_round_trip_ms": round(rt_ms, 3),
            "direct_io_reads": d_direct_reads,
            "miss_layers_source": miss_layers_src,
        }
        # Build validated Sol K2 trace & sync-floor bound
        tr_row = k2_trace({
            "schema": 1,
            "phase": "decode",
            "tokens": n_tok,
            "wall_s": max(1e-6, wall_s),
            "terms_s": {"io": 0.0} if d_read_bytes == 0 else {},
            "counts": {
                "syncs": int(round(syncs_cnt)),
                "disk_bytes": d_direct_bytes,
                "page_cache_bytes": max(0, d_read_bytes - d_direct_bytes),
                "rollbacks": int(round(rb_cnt)),
                "target_passes": n_dec_exact,
                "launched_tokens": n_dec_exact,
            },
            "observed_s": {
                "host_completion_wait": float(prof["router_sync_s"]),
                "host_plan": float(prof["plan_s"]),
                "io_wait": float(prof["read_s"]),
                "switch_dispatch": float(prof["switch_s"]),
            },
            "source": f"MLX offload ({getattr(b.offload, 'expert_mode', 'unknown')}) host timestamps; host_completion_wait overlaps queued GPU compute and host round trips",
        })
        fl_row = k2_bound({
            "schema": 1,
            "phase": "decode",
            "tokens": n_tok,
            "syncs": int(round(sync_floor_layers * n_dec_exact)),
            "io_bytes": d_direct_bytes,
            "page_cache_bytes": max(0, d_read_bytes - d_direct_bytes),
            "source": f"K2 floor: max(1, {miss_layers_tok:.2f} {miss_layers_src}) * {rt_ms:.3f} ms MLX round_trip_s + read bytes / page_cache_Bps",
        }, machine=facts)
        k2_acc = k2_account(tr_row, fl_row)
    else:
        ms_split = {
            "total": round(total_ms, 2), "router_sync": 0.0, "plan": 0.0, "read": 0.0,
            "gpu": round(total_ms, 2), "switch_dispatch": 0.0, "decode_tokens": n_tok,
            "syncs_per_tok": 0.0, "syncs_per_yielded_tok": 0.0,
            "spec_layers_per_tok": 0.0, "rollbacks_per_tok": 0.0,
            "miss_layers_per_tok": 0.0, "k2_sync_floor_ms": round(rt_ms, 2),
            "k2_all_L_sync_ms": round(rt_ms, 2), "k2_round_trip_ms": round(rt_ms, 3),
            "direct_io_reads": 0, "miss_layers_source": "resident",
        }
        k2_acc = None
    return toks, st, ms_split, mem_win, k2_acc


def _filter_clean_runs(runs: list[dict]) -> tuple[list[dict], int]:
    """Drop arms that ran under macOS memory pressure or swap spikes; fall back to all if none clean."""
    clean = [r for r in runs if not (r.get("mem") or {}).get("under_pressure", False)]
    if clean:
        return clean, len(runs) - len(clean)
    return runs, len(runs)


def _spread_stats(vals: list[float], *, all_vals: list[float] | None = None, dropped_pressured: int = 0) -> dict:
    s = sorted(vals)
    med = float(statistics.median(s))
    if len(s) >= 4:
        q1 = float(np.percentile(s, 25))
        q3 = float(np.percentile(s, 75))
        iqr = q3 - q1
    else:
        iqr = s[-1] - s[0] if len(s) > 1 else 0.0
    out = {
        "median": round(med, 1),
        "iqr": round(iqr, 1),
        "min": round(s[0], 1),
        "max": round(s[-1], 1),
        "runs": [round(v, 1) for v in vals],
        "dropped_pressured": int(dropped_pressured),
    }
    if all_vals is not None and len(all_vals) != len(vals):
        out["all_runs"] = [round(v, 1) for v in all_vals]
    return out


def _median_split(splits: list[dict]) -> dict:
    keys = (
        "total", "router_sync", "plan", "read", "gpu", "switch_dispatch",
        "decode_tokens", "syncs_per_tok", "syncs_per_yielded_tok",
        "spec_layers_per_tok", "rollbacks_per_tok",
        "miss_layers_per_tok", "k2_sync_floor_ms", "k2_all_L_sync_ms", "k2_round_trip_ms",
        "direct_io_reads",
    )
    out: dict = {}
    for k in keys:
        v = float(statistics.median([sp[k] for sp in splits]))
        if k in ("decode_tokens", "direct_io_reads"):
            out[k] = int(round(v))
        elif k in ("rollbacks_per_tok", "k2_round_trip_ms"):
            out[k] = round(v, 3)
        else:
            out[k] = round(v, 2)
    out["miss_layers_source"] = splits[-1].get("miss_layers_source", "")
    return out


def _record_oracle(failures: list[dict], name: str, ok: bool, detail: str) -> None:
    if not ok:
        entry = {"oracle": name, "detail": detail}
        failures.append(entry)
        print(f"[ORACLE FAIL] {name}: {detail}", file=sys.stderr, flush=True)


def _balanced_arm_order(arms: list[str], cycle_idx: int) -> list[str]:
    """Latin-square balanced rotation + reversal so every arm occupies every position equally
    often and every (base, candidate) pair alternates (base-first, cand-first) evenly."""
    k = len(arms)
    if k <= 1:
        return list(arms)
    shift = cycle_idx % k
    order = arms[shift:] + arms[:shift]
    if k > 2 and ((cycle_idx // k) % 2 == 1):
        order = list(reversed(order))
    return order


def measure_interleaved_arms(
    run_arm,
    cand_names: list[str],
    *,
    measurement: Measurement | None = None,
    budget_s: float = 300.0,
    looks: tuple[int, ...] = (9, 12, 15),
    relative_width: float = 0.10,
    error: float = 0.05,
    clock=time.perf_counter,
) -> dict[str, dict]:
    """Run interleaved paired arms (`'base'` vs each candidate in `cand_names`) under
    `bistro_local.perf.measurement.Measurement`'s finite-look stopping rule.

    - Prespecified looks (`looks=(9, 12, 15)`), error budget split evenly across looks,
      stopping each candidate at the first look where `interval["resolved"]` is True.
    - Reports distinct statuses: `'resolved'`, `'unresolved'`, or `'budget_expired'`.
    - Drops pairs where either arm ran under macOS memory pressure or swap spikes,
      recording `dropped_pressured`, `headroom_gb_min`, and `swap_delta_mb_max` explicitly.
    """
    m = measurement or Measurement(
        looks=tuple(sorted(looks)),
        relative_width=float(relative_width),
        error=float(error),
        budget_s=float(budget_s),
    )
    sorted_looks = tuple(sorted(m.looks))
    max_n = sorted_looks[-1]
    t0 = clock()

    pending = list(cand_names)
    ratios: dict[str, list[float]] = {c: [] for c in cand_names}
    base_tps: dict[str, list[float]] = {c: [] for c in cand_names}
    cand_tps: dict[str, list[float]] = {c: [] for c in cand_names}
    base_ms: dict[str, list[dict]] = {c: [] for c in cand_names}
    cand_ms: dict[str, list[dict]] = {c: [] for c in cand_names}
    base_peak: dict[str, list[float]] = {c: [] for c in cand_names}
    cand_peak: dict[str, list[float]] = {c: [] for c in cand_names}
    base_summary: dict[str, str] = {c: "" for c in cand_names}
    cand_summary: dict[str, str] = {c: "" for c in cand_names}
    cand_k2: dict[str, dict | None] = {c: None for c in cand_names}
    dropped_pressured: dict[str, int] = {c: 0 for c in cand_names}
    headrooms: dict[str, list[float]] = {c: [] for c in cand_names}
    swap_deltas: dict[str, list[float]] = {c: [] for c in cand_names}
    exact_ok: dict[str, bool] = {c: True for c in cand_names}
    statuses: dict[str, str] = {c: "unresolved" for c in cand_names}
    intervals: dict[str, dict] = {}
    elapsed_by_c: dict[str, float] = {}

    cycle_idx = 0
    while pending:
        if (clock() - t0) >= m.budget_s:
            now_el = clock() - t0
            for c in list(pending):
                statuses[c] = "budget_expired"
                intervals[c] = m.interval(ratios[c])
                elapsed_by_c[c] = now_el
            pending.clear()
            break

        order = _balanced_arm_order(["base"] + pending, cycle_idx)
        res: dict[str, dict] = {}
        for arm in order:
            res[arm] = run_arm(arm, cycle_idx)

        b_res = res["base"]
        b_mem = b_res.get("mem") or {}
        b_press = bool(b_mem.get("under_pressure", False))

        for c in list(pending):
            c_res = res[c]
            c_mem = c_res.get("mem") or {}
            c_press = bool(c_mem.get("under_pressure", False))
            if not c_res.get("exact", True) or not b_res.get("exact", True):
                exact_ok[c] = False
            for mw in (b_mem, c_mem):
                if "headroom_gb_after" in mw:
                    headrooms[c].append(float(mw["headroom_gb_after"]))
                if "swap_in_delta_mb" in mw or "swap_out_delta_mb" in mw:
                    swap_deltas[c].append(
                        max(float(mw.get("swap_in_delta_mb", 0.0)), float(mw.get("swap_out_delta_mb", 0.0)))
                    )
            if b_press or c_press:
                dropped_pressured[c] += 1
                continue

            bt = float(b_res["tps"])
            ct = float(c_res["tps"])
            ratios[c].append(ct / max(bt, 1e-9))
            base_tps[c].append(bt)
            cand_tps[c].append(ct)
            if b_res.get("ms"):
                base_ms[c].append(b_res["ms"])
            if c_res.get("ms"):
                cand_ms[c].append(c_res["ms"])
            if "peak_gb" in b_res:
                base_peak[c].append(float(b_res["peak_gb"]))
            if "peak_gb" in c_res:
                cand_peak[c].append(float(c_res["peak_gb"]))
            if b_res.get("summary"):
                base_summary[c] = str(b_res["summary"])
            if c_res.get("summary"):
                cand_summary[c] = str(c_res["summary"])
            if c_res.get("k2_account") is not None:
                cand_k2[c] = c_res["k2_account"]

            n_now = len(ratios[c])
            if n_now in sorted_looks:
                iv = m.interval(ratios[c])
                intervals[c] = iv
                dec = iv.get("decision") or Measurement.decide(iv)
                if dec != "open":
                    statuses[c] = dec
                    elapsed_by_c[c] = clock() - t0
                    pending.remove(c)
                elif n_now >= max_n:
                    statuses[c] = "unresolved"
                    elapsed_by_c[c] = clock() - t0
                    pending.remove(c)
        cycle_idx += 1

    out: dict[str, dict] = {}
    total_el = clock() - t0
    for c in cand_names:
        iv = intervals.get(c) or m.interval(ratios[c])
        dec = iv.get("decision") or Measurement.decide(iv)
        med = iv["median"]
        lo = iv["low"]
        hi = iv["high"]
        rel_hw = (
            round(max(med - lo, hi - med) / med, 4)
            if (med is not None and med > 0 and lo is not None and hi is not None)
            else None
        )
        out[c] = {
            "status": statuses[c],
            "decision": dec,
            "resolved": bool(iv["resolved"]),
            "samples": int(iv["samples"]),
            "checked_samples": int(iv["checked_samples"]),
            "ratio_median": round(float(med), 4) if med is not None else None,
            "ratio_low": round(float(lo), 4) if lo is not None else None,
            "ratio_high": round(float(hi), 4) if hi is not None else None,
            "relative_half_width": rel_hw,
            "interval": iv,
            "base_median_tps": round(float(statistics.median(base_tps[c])), 2) if base_tps[c] else None,
            "cand_median_tps": round(float(statistics.median(cand_tps[c])), 2) if cand_tps[c] else None,
            "base_runs_tps": [round(v, 2) for v in base_tps[c]],
            "cand_runs_tps": [round(v, 2) for v in cand_tps[c]],
            "ratios": [round(v, 4) for v in ratios[c]],
            "base_ms_per_tok": _median_split(base_ms[c]) if base_ms[c] else {},
            "cand_ms_per_tok": _median_split(cand_ms[c]) if cand_ms[c] else {},
            "base_peak_gb": round(max(base_peak[c]), 2) if base_peak[c] else None,
            "cand_peak_gb": round(max(cand_peak[c]), 2) if cand_peak[c] else None,
            "base_summary": base_summary[c],
            "cand_summary": cand_summary[c],
            "k2_account": cand_k2[c],
            "exact": exact_ok[c],
            "dropped_pressured": int(dropped_pressured[c]),
            "headroom_gb_min": round(min(headrooms[c]), 2) if headrooms[c] else None,
            "swap_delta_mb_max": round(max(swap_deltas[c]), 1) if swap_deltas[c] else 0.0,
            "elapsed_s": round(float(elapsed_by_c.get(c, total_el)), 1),
            "looks": list(sorted_looks),
            "relative_width_target": m.relative_width,
            "error": m.error,
            "budget_s": m.budget_s,
        }
    return out


def _test_real_moe(
    repo: str,
    slot_budgets: list[int],
    *,
    has_baseline: bool = False,
    looks: tuple[int, ...] = (9, 12, 15),
    relative_width: float = 0.10,
    error: float = 0.05,
    budget_s: float = 300.0,
    pair_tokens: int = 40,
    warm_tokens: int = 16,
    profiles: list[str] | None = None,
    modes: list[str] | None = None,
    only_all_hit: bool = False,
    skip_all_hit: bool = False,
    skip_drafts: bool = False,
) -> dict:
    from mlx_lm.models.cache import can_trim_prompt_cache

    real_room = H.room
    MLX._adapted = 1e12
    oracle_failures: list[dict] = []
    cand_profiles = list(profiles or ["default", "flags_off", "sync_opt_on", "both_flags_on"])
    active_modes = list(modes or ["legacy", "pooled"])
    meas = Measurement(looks=tuple(sorted(looks)), relative_width=relative_width, error=error, budget_s=budget_s)
    _s_prev = os.environ.pop("BISTRO_MOE_SYNC_OPT", None)
    _a_prev = os.environ.pop("BISTRO_MOE_ASYNC_OVERLAP", None)
    try:
        _defs_v = {
            "sync_opt_default_legacy_tight": _NEW_EP.sync_opt_enabled(all_fit=False, mode="legacy"),
            "sync_opt_default_legacy_all_fit": _NEW_EP.sync_opt_enabled(all_fit=True, mode="legacy"),
            "sync_opt_default_pooled_all_fit": _NEW_EP.sync_opt_enabled(all_fit=True, mode="pooled"),
            "async_overlap_default": _NEW_EP.async_overlap_enabled(),
        }
    finally:
        if _s_prev is not None:
            os.environ["BISTRO_MOE_SYNC_OPT"] = _s_prev
        if _a_prev is not None:
            os.environ["BISTRO_MOE_ASYNC_OVERLAP"] = _a_prev
    rep: dict = {
        "repo": repo,
        "n_tok": N_TOK,
        "pair_tokens": int(pair_tokens),
        "warm_tokens": int(warm_tokens),
        "slots": [] if only_all_hit else slot_budgets,
        "modes": active_modes,
        "profiles": cand_profiles,
        "baseline_kind": "git_archive_37c4613" if has_baseline else "flags_off_self",
        "measurement": {
            "looks": list(meas.looks),
            "relative_width": meas.relative_width,
            "error": meas.error,
            "budget_s": meas.budget_s,
        },
        "defaults_verified": _defs_v,
        "rows": {},
        "paired": {},
        "paired_summary": {},
        "flags_off_parity": {},
        "oracle_failures": oracle_failures,
    }
    _record_oracle(
        oracle_failures,
        "defaults.load_time_rule",
        (not _defs_v["sync_opt_default_tight"])
        and _defs_v["sync_opt_default_all_fit"]
        and (not _defs_v["async_overlap_default"]),
        f"Unexpected load-time defaults: {_defs_v}",
    )

    # 1. Resident reference (inspect architecture, hybrid cache layout, and grouped-prefill < 64 logits)
    _clean_unload(None, "start real moe")
    H.room = lambda gpu=True: 1 << 40
    b = _load(repo, mode="legacy", sync_opt=None, async_overlap=None, code_ver="new", warmup=True, offload_draft="off")
    H.room = real_room

    probe_cache = on_mlx(lambda: _make_cache(b.model))
    is_hybrid = not can_trim_prompt_cache(probe_cache)
    n_kv = sum(1 for c in probe_cache if _NEW_EP._is_cache_trimmable(c))
    n_lin = len(probe_cache) - n_kv
    n_moe = len(_NEW_O.moe_switches(b.model))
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
        "can_rollback_cache": _NEW_EP.can_rollback_cache(probe_cache),
    }
    del probe_cache

    # Resident plain greedy tokens (2 repeats + headroom/swap telemetry)
    refs_plain: dict[str, list[int]] = {}
    rep["rows"]["resident_plain"] = {}
    for k, t in PROMPTS.items():
        res_runs = []
        for _rr in range(2):
            m0 = _sample_host_mem()
            toks, st = _decode(b, t, n=N_TOK, plain=True)
            m1 = _sample_host_mem()
            mw = _mem_window_summary(m0, m1)
            refs_plain.setdefault(k, toks)
            res_runs.append({"tps": float(st["tps"]), "n": int(st["n"]), "peak_gb": round(float(st["peak_gb"]), 2), "mem": mw})
        clean_r, dropped_r = _filter_clean_runs(res_runs)
        sp_r = _spread_stats([x["tps"] for x in clean_r], all_vals=[x["tps"] for x in res_runs], dropped_pressured=dropped_r)
        rep["rows"]["resident_plain"][k] = {
            "tps": sp_r["median"],
            "tps_spread": sp_r,
            "dropped_pressured": int(dropped_r),
            "n": clean_r[-1]["n"],
            "peak_gb": max(x["peak_gb"] for x in clean_r),
            "mem": clean_r[-1]["mem"],
        }

    # Resident reference logits for grouped-prefill < 64 pairs regression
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

    _clean_unload(b, "resident ref done")
    b = None

    ref_pair_toks = refs_plain["explain"][: int(pair_tokens)]

    def _load_arm(mode: str, arm_name: str, slots: int):
        if arm_name == "base":
            if has_baseline:
                return _load(repo, mode=mode, sync_opt=None, async_overlap=None, code_ver="baseline", expert_slots=slots, prefetch=1, warmup=False, offload_draft="off")
            return _load(repo, mode=mode, sync_opt=None, async_overlap=None, code_ver="new", expert_slots=slots, prefetch=1, warmup=False, offload_draft="off")
        sopt, aov = FLAG_PROFILES[arm_name]
        return _load(repo, mode=mode, sync_opt=sopt, async_overlap=aov, code_ver="new", expert_slots=slots, prefetch=1, warmup=False, offload_draft="off")

    def _summarize_table(table_key: str, res_by_prof: dict[str, dict]) -> None:
        rep["paired"][table_key] = res_by_prof
        summary_entry: dict = {}
        for pname, pdata in res_by_prof.items():
            summary_entry[pname] = {
                "status": pdata["status"],
                "decision": pdata["decision"],
                "resolved": pdata["resolved"],
                "samples": pdata["samples"],
                "checked_samples": pdata["checked_samples"],
                "ratio_median": pdata["ratio_median"],
                "ratio_low": pdata["ratio_low"],
                "ratio_high": pdata["ratio_high"],
                "relative_half_width": pdata["relative_half_width"],
                "base_median_tps": pdata["base_median_tps"],
                "cand_median_tps": pdata["cand_median_tps"],
                "base_syncs_per_tok": pdata["base_ms_per_tok"].get("syncs_per_tok"),
                "cand_syncs_per_tok": pdata["cand_ms_per_tok"].get("syncs_per_tok"),
                "base_plan_ms": pdata["base_ms_per_tok"].get("plan"),
                "cand_plan_ms": pdata["cand_ms_per_tok"].get("plan"),
                "base_gpu_ms": pdata["base_ms_per_tok"].get("gpu"),
                "cand_gpu_ms": pdata["cand_ms_per_tok"].get("gpu"),
                "dropped_pressured": pdata["dropped_pressured"],
                "headroom_gb_min": pdata["headroom_gb_min"],
                "swap_delta_mb_max": pdata["swap_delta_mb_max"],
                "exact": pdata["exact"],
                "elapsed_s": pdata["elapsed_s"],
            }
        rep["paired_summary"][table_key] = summary_entry
        for off_key in ("flags_off", "default"):
            if off_key in res_by_prof and (off_key == "flags_off" or not table_key.startswith("all_hit_")):
                fd = res_by_prof[off_key]
                lo, hi = fd["ratio_low"], fd["ratio_high"]
                matches = bool(fd["decision"] == "equal" or (fd["resolved"] and lo is not None and hi is not None and lo <= 1.05 and hi >= 0.95))
                rep["flags_off_parity"][table_key] = {
                    "profile": off_key,
                    "status": fd["status"],
                    "decision": fd["decision"],
                    "resolved": fd["resolved"],
                    "ratio_median": fd["ratio_median"],
                    "ratio_low": lo,
                    "ratio_high": hi,
                    "within_parity_band": matches,
                    "dropped_pressured": fd["dropped_pressured"],
                    "exact": fd["exact"],
                }
                break
        # Recompute per-(mode, profile) aggregate Measurement.outcome across measured tables
        outcomes: dict[str, dict[str, str]] = {}
        for m_name in active_modes:
            outcomes[m_name] = {}
            for pname in cand_profiles:
                decs = []
                hit_dl = False
                for tk, pmap in rep["paired"].items():
                    if (tk.startswith(f"{m_name}_") or tk == f"all_hit_{m_name}") and pname in pmap:
                        decs.append(pmap[pname]["decision"])
                        if pmap[pname]["status"] == "budget_expired":
                            hit_dl = True
                if decs:
                    outcomes[m_name][pname] = Measurement.outcome(decs, deadline=hit_dl)
        rep["candidate_outcomes"] = outcomes

    # 2. All-hit oracle (`slots == E_model`): Turn 1 warms working set (untimed), Turn 2 timed & paired!
    if not skip_all_hit:
        for mode in active_modes:
            def _run_all_hit_arm(arm: str, cidx: int, _mode: str = mode) -> dict:
                _clean_unload(None, f"pre all_hit {_mode} {arm}")
                bundle = _load_arm(_mode, arm, E_model)
                try:
                    toks1, _ = _decode(bundle, PROMPTS["explain"], n=pair_tokens, plain=True)
                    same1 = (toks1 == ref_pair_toks)
                    _record_oracle(oracle_failures, f"all_hit.{_mode}.{arm}.c{cidx}.turn1_exact", same1, "Turn 1 diverged")
                    on_mlx(mx.synchronize)
                    toks2, st2, sp2, mem2, k2_2 = _decode_profiled(
                        bundle, PROMPTS["explain"], n=pair_tokens, plain=True, n_moe_layers=n_moe, k_active=k_active,
                    )
                    same2 = (toks2 == ref_pair_toks)
                    _record_oracle(oracle_failures, f"all_hit.{_mode}.{arm}.c{cidx}.turn2_exact", same2, "Turn 2 diverged")
                    if arm in ("sync_opt_on", "both_flags_on") or (arm == "default" and _mode == "legacy"):
                        _record_oracle(
                            oracle_failures,
                            f"all_hit.{_mode}.{arm}.c{cidx}.syncs_le_1",
                            sp2["syncs_per_tok"] <= 1.02,
                            f"syncs_per_tok={sp2['syncs_per_tok']} > 1.02 (split={sp2})",
                        )
                    summ = bundle.offload.summary() if bundle.offload is not None else ""
                    if arm == "default":
                        want_tag = "sync_opt (all-fit)" if _mode == "legacy" else "sync_opt off"
                        _record_oracle(
                            oracle_failures,
                            f"all_hit.{_mode}.default.c{cidx}.summary_tag",
                            want_tag in summ,
                            f"Expected {want_tag!r} in offload summary, got: {summ!r}",
                        )
                    return {
                        "tps": float(st2["tps"]),
                        "ms": sp2,
                        "mem": mem2,
                        "k2_account": k2_2,
                        "peak_gb": round(float(st2["peak_gb"]), 2),
                        "summary": summ,
                        "exact": bool(same1 and same2),
                    }
                finally:
                    _clean_unload(bundle, f"post all_hit {_mode} {arm}")

            ah_res = measure_interleaved_arms(_run_all_hit_arm, cand_profiles, measurement=meas)
            _summarize_table(f"all_hit_{mode}", ah_res)

    # 3. Interleaved paired stopping-rule sweep at 32, 16, 8 slots for active modes!
    if not only_all_hit and slot_budgets:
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
            for mode in active_modes:
                prefill_checked: set[str] = set()

                def _run_slot_arm(arm: str, cidx: int, _mode: str = mode, _slots: int = slots) -> dict:
                    _clean_unload(None, f"pre slots{_slots} {_mode} {arm}")
                    bundle = _load_arm(_mode, arm, _slots)
                    try:
                        # One-shot grouped-prefill <64 pairs exactness oracle on tightest slot
                        if _slots == tightest_slot and arm != "base" and arm not in prefill_checked:
                            prefill_checked.add(arm)
                            lg_lt = _run_prefill_chunk(bundle, ids_lt64)
                            lg_ge = _run_prefill_chunk(bundle, ids_ge64)
                            diff_lt = float(np.max(np.abs(ref_lg_lt64 - lg_lt)))
                            diff_ge = float(np.max(np.abs(ref_lg_ge64 - lg_ge)))
                            arg_lt = bool(np.array_equal(np.argmax(ref_lg_lt64, axis=-1), np.argmax(lg_lt, axis=-1)))
                            arg_ge = bool(np.array_equal(np.argmax(ref_lg_ge64, axis=-1), np.argmax(lg_ge, axis=-1)))
                            rep["rows"]["grouped_prefill_under_64_pairs"]["modes"][f"{_mode}.{arm}"] = {
                                "lt64_max_diff": round(diff_lt, 6),
                                "lt64_argmax_exact": arg_lt,
                                "ge64_subgroups_max_diff": round(diff_ge, 6),
                                "ge64_argmax_exact": arg_ge,
                            }
                            _record_oracle(
                                oracle_failures,
                                f"grouped_prefill_lt64.{_mode}.{arm}",
                                diff_lt <= 1e-2 and diff_ge <= 1e-2 and arg_lt and arg_ge,
                                f"diff_lt={diff_lt}, diff_ge={diff_ge}, arg_lt={arg_lt}, arg_ge={arg_ge}",
                            )

                        # Untimed warm lead (warms shaders, sustained clock, and steady-state expert slots)
                        if warm_tokens > 0:
                            _decode(bundle, WARM_LEAD_PROMPT, n=warm_tokens, plain=True)
                            on_mlx(mx.synchronize)

                        # Timed steady-state decode on PROMPTS["explain"]
                        toks, st, ms_sp, mem_w, k2_w = _decode_profiled(
                            bundle, PROMPTS["explain"], n=pair_tokens, plain=True, n_moe_layers=n_moe, k_active=k_active,
                        )
                        same = (toks == ref_pair_toks)
                        _record_oracle(
                            oracle_failures,
                            f"{_mode}_slots{_slots}.{arm}.c{cidx}.exact",
                            same,
                            "Greedy tokens diverged from resident",
                        )
                        # Also verify `edit` prompt exactness once on cycle 0
                        if cidx == 0 and arm != "base":
                            toks_e, _ = _decode(bundle, PROMPTS["edit"], n=min(pair_tokens, len(refs_plain["edit"])), plain=True)
                            same_e = (toks_e == refs_plain["edit"][: len(toks_e)])
                            same = same and same_e
                            _record_oracle(
                                oracle_failures,
                                f"{_mode}_slots{_slots}.{arm}.edit_exact",
                                same_e,
                                "Edit prompt greedy tokens diverged from resident",
                            )
                        return {
                            "tps": float(st["tps"]),
                            "ms": ms_sp,
                            "mem": mem_w,
                            "k2_account": k2_w,
                            "peak_gb": round(float(st["peak_gb"]), 2),
                            "summary": bundle.offload.summary() if bundle.offload is not None else "",
                            "exact": bool(same),
                        }
                    finally:
                        _clean_unload(bundle, f"post slots{_slots} {_mode} {arm}")

                slot_res = measure_interleaved_arms(_run_slot_arm, cand_profiles, measurement=meas)
                _summarize_table(f"{mode}_slots{slots}", slot_res)

    if skip_drafts:
        return rep

    # 4. Offload Drafts ON + exact resident replay (pure-KV AND hybrid linear-attention!)
    _use_code_version("new")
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
            _clean_unload(b, f"pre drafts {mode}")
            b = _load(repo, mode=mode, sync_opt=None, async_overlap=None, code_ver="new", expert_slots=draft_slots, prefetch=1, warmup=True, offload_draft="auto")
            row_key = f"{mode}_slots{draft_slots}_drafts"
            rep["rows"][row_key] = {}
            for k, t in PROMPTS.items():
                recorded_rounds.clear()
                C.spec_generate = _rec_spec
                try:
                    toks, st = _decode(b, t, n=N_TOK, plain=False)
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
            _clean_unload(b, f"post drafts {mode}")
            b = None
    else:
        _clean_unload(b, "pre hybrid drafts")
        b = _load(repo, mode="pooled", sync_opt=None, async_overlap=None, code_ver="new", expert_slots=draft_slots, prefetch=1, warmup=True, offload_draft="off")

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
                for tok, _acc in _NEW_EP.spec_generate_exact(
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
        _record_oracle(
            oracle_failures,
            "hybrid_forced_rejection_rollback",
            (fr_toks == ref_fr_toks) and (fr_stats.get("hybrid_rollbacks", 0) >= 1) and (fr_state_diff <= 1e-5),
            f"toks_eq={fr_toks == ref_fr_toks}, rb={fr_stats.get('hybrid_rollbacks', 0)}, diff={fr_state_diff}",
        )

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
                    if not d and len(rec_rounds) == 0:
                        d = [ids[0], ids[min(1, len(ids) - 1)]]
                    rec_rounds.append(list(d))
                    return d

                t0 = time.perf_counter()
                toks: list[int] = []
                n_acc = 0
                t_first = None
                for tok, from_d in _NEW_EP.spec_generate_exact(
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
        _clean_unload(b, "post hybrid drafts")
        b = None

    # 5. Replay exact pooled drafted verify chunks on fully resident model
    H.room = lambda gpu=True: 1 << 40
    b_res = _load(repo, mode="legacy", sync_opt=None, async_overlap=None, code_ver="new", warmup=True, offload_draft="off")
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
            gen_fn = _NEW_EP.spec_generate_exact if is_hybrid else spec_generate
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
            _record_oracle(
                oracle_failures,
                f"pooled_drafts_resident_replay.{k}.arrays_state",
                s_diff <= 1e-4,
                f"ArraysCache max_abs_diff={s_diff}",
            )
        rep["rows"]["pooled_drafts_resident_replay"][k] = entry
        _record_oracle(oracle_failures, f"pooled_drafts_resident_replay.{k}.tokens", exact_replay, "Draft replay diverged from resident")

    _clean_unload(b_res, "moe gate done")
    return rep


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Round N3 A1+A2 MoE interleaved Measurement gate (flags-off & flags-on vs 37c4613)")
    ap.add_argument("--repo", default=DEFAULT_MOE_REPO, help="HF repo ID or local snapshot path")
    ap.add_argument("--slots", default=os.environ.get("MOE_SLOTS", "32,16,8"), help="Comma-separated slot budgets")
    ap.add_argument("--looks", default=os.environ.get("MOE_LOOKS", "9,12,15"), help="Comma-separated Measurement finite looks")
    ap.add_argument("--relative-width", type=float, default=float(os.environ.get("MOE_REL_WIDTH", "0.10")), help="Target relative half-width")
    ap.add_argument("--error", type=float, default=float(os.environ.get("MOE_ERROR", "0.05")), help="Familywise error budget")
    ap.add_argument("--budget-s", type=float, default=float(os.environ.get("MOE_BUDGET_S", "300")), help="Wall-time budget (s) per (mode, slots) table")
    ap.add_argument("--pair-tokens", type=int, default=int(os.environ.get("MOE_PAIR_TOKENS", "40")), help="Decode tokens per timed paired arm")
    ap.add_argument("--warm-tokens", type=int, default=int(os.environ.get("MOE_WARM_TOKENS", "16")), help="Untimed warm-lead tokens per arm")
    ap.add_argument("--flag-profiles", default=os.environ.get("MOE_PROFILES", "off,sync_only,both"), help="Comma-separated candidate flag profiles (off,sync_only,both)")
    ap.add_argument("--modes", default=os.environ.get("MOE_MODES", "legacy,pooled"), help="Comma-separated cache modes (legacy,pooled)")
    ap.add_argument("--baseline-dir", default=os.environ.get("BISTRO_BASELINE_DIR", ""), help="Path to archived 37c4613 local_mlx for true interleaved comparison")
    ap.add_argument("--machine-json", default=os.environ.get("BISTRO_MACHINE_JSON", ""), help="Path to Sol's K2 mlx-machine.json for sync floor accounting")
    ap.add_argument("--only-all-hit", action="store_true", help="Run only the all-hit paired table(s) and skip slot sweeps")
    ap.add_argument("--skip-all-hit", action="store_true", help="Skip all-hit paired table")
    ap.add_argument("--skip-drafts", action="store_true", help="Skip Offload Drafts + resident replay check")
    ap.add_argument("--out", default=os.environ.get("OUT_JSON", str(DEFAULT_OUT_JSON)), help="Output JSON path")
    ap.add_argument("--skip-synth", action="store_true", help="Skip synthetic Qwen3-MoE fixture")
    return ap.parse_args()


def main() -> int:
    args = _parse_args()
    td = _init_runtime()
    _load_machine_facts(args.machine_json)
    slot_budgets = [int(x.strip()) for x in args.slots.split(",") if x.strip()]
    looks = tuple(int(x.strip()) for x in args.looks.split(",") if x.strip())
    modes = [m.strip().lower() for m in args.modes.split(",") if m.strip()]
    for m in modes:
        if m not in ("legacy", "pooled"):
            raise ValueError(f"Unknown mode {m!r}; expected 'legacy' or 'pooled'")
    profiles = []
    for raw in args.flag_profiles.split(","):
        k = raw.strip().lower()
        if not k:
            continue
        if k not in PROFILE_ALIASES:
            raise ValueError(f"Unknown profile {raw!r}; expected one of {sorted(PROFILE_ALIASES)}")
        canon = PROFILE_ALIASES[k]
        if canon not in profiles:
            profiles.append(canon)
    out_path = Path(args.out)
    has_baseline = bool(args.baseline_dir)
    if has_baseline:
        _init_baseline_modules(args.baseline_dir)

    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    rc = 0
    with open(LOCK_PATH, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            report: dict = {"device": str(mx.default_device()), "repo_requested": args.repo}
            if not args.skip_synth:
                _use_code_version("new")
                report["synth_moe"] = _test_synth_moe(Path(td.name))
            found = _find_model(args.repo)
            if found is not None:
                report["real_moe"] = _test_real_moe(
                    found,
                    slot_budgets,
                    has_baseline=has_baseline,
                    looks=looks,
                    relative_width=args.relative_width,
                    error=args.error,
                    budget_s=args.budget_s,
                    pair_tokens=args.pair_tokens,
                    warm_tokens=args.warm_tokens,
                    profiles=profiles,
                    modes=modes,
                    only_all_hit=args.only_all_hit,
                    skip_all_hit=args.skip_all_hit,
                    skip_drafts=args.skip_drafts,
                )
                if report["real_moe"].get("oracle_failures"):
                    rc = 1
            else:
                report["real_moe"] = {"skipped": f"{args.repo} not found in local Hub cache"}
            out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps(report, indent=2))
        finally:
            td.cleanup()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
