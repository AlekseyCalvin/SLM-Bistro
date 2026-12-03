"""Real Metal verification & free-form benchmark for Dory loop-0 self-drafting (`self · early exit`).

Loads `netprojects/nemotron-dory1.0-4b-mlx-8bit` through Bistro's MLX stack, runs a non-repetitive
free-form essay prompt comparing plain greedy decoding against adaptive `"self · early exit"`, plus
fixed-k acceptance probes (`k = 1, 2, 4`), reporting tok/s, per-k acceptance rates, self-gating switches,
and bit-exact greedy token identity.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import shutil
import sys
import tempfile
import threading
import time
import unittest  # noqa: F401 (parity with sibling GPU scripts)

try:
    from p1_matrix import REPO, lock
except ImportError:
    from local_mlx.tests.gpu.p1_matrix import REPO, lock

REPO_ID = "netprojects/nemotron-dory1.0-4b-mlx-8bit"
ESSAY_PROMPT = (
    "Write a thoughtful, well-structured essay explaining how maritime navigation evolved from "
    "dead reckoning and celestial sightings to modern inertial and satellite positioning systems, "
    "highlighting the practical trade-offs navigators faced in open ocean passages."
)


def _make_root() -> tuple[Path, bool]:
    tmp = Path(tempfile.mkdtemp(prefix="bistro-dory-selfspec-", dir="/private/tmp"))
    return tmp, True


def _run_app_decode(bundle, ids: list[int], max_new: int, *, self_spec: int, eos: list[int], min_new: int):
    from mlx_lm.sample_utils import make_sampler
    from bistro_local import mlx_chat
    from bistro_local.mlx_engine import EXEC, min_tokens_processor

    mlx_chat.STOP_EVENT.clear()
    stop_ev = threading.Event()
    procs = [min_tokens_processor(eos, min_new)] if (eos and min_new > 0) else []
    g = {
        "sampler": make_sampler(temp=0.0),
        "procs": procs,
        "max_new": int(max_new),
        "eos": eos,
        "pld": 0,
        "self_spec": int(self_spec),
        "greedy": True,
        "temp": 0.0,
        "seed": 0,
        "stop": stop_ev,
    }
    q: queue.Queue = queue.Queue()
    EXEC.submit(mlx_chat._decode_job, bundle, list(ids), g, q)
    tokens: list[int] = []
    stats = None
    err = None
    while True:
        kind, val = q.get()
        if kind == "tok":
            tokens.append(int(val))
        elif kind == "end":
            stats = val
        elif kind == "error":
            err = val
        elif kind == "done":
            break
    if err is not None:
        raise RuntimeError(f"MLX decode failed: {type(err).__name__}: {err}") from err
    assert stats is not None, "Missing decode completion stats"
    return tokens, stats


def _run_fixed_k_probe(model, ids: list[int], max_new: int, k: int, eos: list[int] | None = None) -> dict:
    import mlx.core as mx
    from bistro_local.dory_selfspec import Loop0Gate, dory_layer_costs, self_spec_generate, self_spec_prefill
    from bistro_local.mlx_engine import _make_cache, MS

    cache = _make_cache(model, MS.max_kv)
    costs = dory_layer_costs(model.args)
    eos_set = set(eos or ())
    # Non-disabling diagnostic gate fixed at depth `k` to measure raw free-form acceptance at `k`.
    gate = Loop0Gate(
        max_k=k,
        draft_ratio=costs["draft_ratio"],
        warmup_rounds=max_new + 8,
        warmup_k=k,
        margin=0.0,
    )
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    draft_out = self_spec_prefill(model, cache, ids[:-1], prefill_step_size=int(MS.prefill_step))
    t_first = None
    toks: list[int] = []
    stats: dict = {}
    for tok, _ in self_spec_generate(
        model, cache, ids, max_new,
        max_k=k, sampler=None, eos=eos_set, gate=gate, draft_out=draft_out, stats_out=stats,
    ):
        if t_first is None:
            t_first = time.perf_counter()
        if int(tok) in eos_set:
            break
        toks.append(int(tok))
    t_end = time.perf_counter()
    dec_s = max(1e-6, t_end - (t_first or t_end))
    return {
        "k": k,
        "n": len(toks),
        "tokens": toks,
        "tps": (len(toks) - 1) / dec_s if len(toks) > 1 else 0.0,
        "ttft": (t_first or t_end) - t0,
        "total_s": t_end - t0,
        "peak_gb": mx.get_peak_memory() / (1 << 30),
        "accept_rate": stats.get("accept_rate", 0.0),
        "accepted": stats.get("draft_accepted", 0),
        "proposed": stats.get("draft_proposed", 0),
        "per_depth_rate": stats.get("per_depth_rate", []),
    }


def _diagnose(model, ids, plain, spec):
    """Where self-spec and plain decoding part, and whether that position is a near-tie.

    The logits come from a clean full forward (fresh cache) over the prompt and the shared prefix, and from a
    4-token chunk ending at the same position, the shape a verify pass computes.
    """
    import mlx.core as mx

    i = next(j for j, (a, c) in enumerate(zip(plain, spec)) if a != c) if any(
        a != c for a, c in zip(plain, spec)) else min(len(plain), len(spec))
    prefix = list(ids) + list(plain[:i])

    def last_logits(chunks):
        cache = model.make_cache()
        out = None
        for chunk in chunks:
            out = model(mx.array(chunk)[None], cache=cache)
        return out[0, -1].astype(mx.float32)

    full = last_logits([prefix])
    chunked = last_logits([prefix[:-3], prefix[-3:]]) if len(prefix) > 4 else full
    top = mx.argsort(-full)[:2].tolist()
    vals = full[mx.array(top)].tolist()
    return dict(position=i, plain_token=plain[i] if i < len(plain) else None,
                spec_token=spec[i] if i < len(spec) else None, full_top2=top, full_margin=vals[0] - vals[1],
                chunked_argmax=int(mx.argmax(chunked).item()),
                chunk_vs_full_max_abs=float(mx.max(mx.abs(chunked - full)).item()))


def _replay(model, ids, toks, tie=0.125):
    """Teacher-force a drafted run through one clean forward: each token must be the model's argmax, or within
    `tie` of it (bf16 logits near 20 are spaced 0.125 apart). This is the check for drafted runs, whose batched
    verification can break an exact tie the other way (AGENTS.md §17, offload drafts)."""
    import mlx.core as mx

    logits = model(mx.array(list(ids) + list(toks[:-1]))[None], cache=model.make_cache())[0, len(ids) - 1:]
    logits = logits.astype(mx.float32)
    best = mx.max(logits, axis=-1)
    chosen = mx.take_along_axis(logits, mx.array(toks)[:, None], axis=-1)[:, 0]
    gap = (best - chosen).tolist()
    worst = max(gap)
    return dict(ok=worst <= tie, near_ties=sum(1 for g in gap if g > 0), worst_gap=worst, tokens=len(toks))


def main() -> int:
    lease = lock()
    root, cleanup = _make_root()
    try:
        os.environ.setdefault("BISTRO_SETTINGS_DIR", str(root / "settings"))
        os.environ.setdefault("BISTRO_LOCAL_ROOT", str(root / "root"))
        os.environ.setdefault("BISTRO_WORK_DIR", str(root / "work"))
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        for p in (str(REPO / "local_mlx"), str(REPO)):
            if p not in sys.path:
                sys.path.insert(0, p)

        from bistro.chat import build_prompt
        from bistro_local import mlx_chat
        from bistro_local.dual import DUAL
        from bistro_local.kv_tiers import KV
        from bistro_local.mlx_engine import MLX, MS, on_mlx

        KV.enabled = False
        MS.kv_tiers = False
        MS.max_kv = 0

        status = DUAL.load("", custom_repo=REPO_ID, dtype_choice="auto", quant_choice="none", load_mode="MLX")
        b = MLX.current
        assert b is not None and b.model_type == "dory", f"Expected Dory bundle, got {b} ({status})"
        assert getattr(b, "offload", None) is None, (
            f"Refusing to benchmark streamed/offloaded Dory load (offload={b.offload}): "
            "loop-0 self-speculation requires resident weights; free spare RAM first."
        )

        eos = mlx_chat._eos_ids(b)
        tok = b.tokenizer
        prompt, _ = build_prompt(
            bundle=b, raw_history=[], user_message=ESSAY_PROMPT, system_prompt="",
            max_history_turns=0, template_mode="native", custom_template="",
            reasoning_mode="auto", add_generation_prompt=True, continue_final_message=False,
        )
        bos = getattr(tok, "bos_token", None)
        ids = tok.encode(prompt, add_special_tokens=bos is None or not prompt.startswith(bos))
        n_gen = 128

        # 1) Plain autoregressive greedy baseline via app decode job (`min_new=0` avoids stateful min-token skew).
        plain_toks, plain_stats = _run_app_decode(b, ids, n_gen, self_spec=0, eos=eos, min_new=0)
        assert not plain_stats.get("offload"), f"Refusing streamed plain benchmark (offload={plain_stats.get('offload')!r})"
        assert len(plain_toks) >= 64, f"Expected essay continuation >= 64 tokens, got {len(plain_toks)}"
        print(
            f"PLAIN free-form ({len(plain_toks)} tok): {plain_stats['tps']:.2f} tok/s · TTFT {plain_stats['ttft']:.3f}s · "
            f"peak {plain_stats['peak_gb']:.2f} GB",
            flush=True,
        )

        # 2) App-mode adaptive self-early-exit (`max_k=4`, real Loop0Gate).
        b._engine_speculation = {"mode": "self · early exit", "repo": "", "tokens": 4, "skip": 0.5}
        spec_toks, spec_stats = _run_app_decode(b, ids, n_gen, self_spec=4, eos=eos, min_new=0)
        assert not spec_stats.get("offload"), f"Refusing streamed self-spec benchmark (offload={spec_stats.get('offload')!r})"
        assert spec_stats.get("draft_src") == "loop-0", (
            f"Expected app route to use draft_src='loop-0', got {spec_stats.get('draft_src')!r} (stats={spec_stats})"
        )
        gate_info = spec_stats.get("self_spec") or {}
        assert int(gate_info.get("draft_proposed", 0)) > 0, (
            f"Loop-0 self-speculator proposed 0 drafts (gate={gate_info!r}, stats={spec_stats})"
        )
        parity = "EXACT"
        if spec_toks != plain_toks:
            print("DIVERGENCE " + json.dumps(on_mlx(_diagnose, b.model, ids, plain_toks, spec_toks)), flush=True)
            replay = on_mlx(_replay, b.model, ids, spec_toks)
            print("REPLAY " + json.dumps(replay), flush=True)
            assert replay["ok"], "Self-spec emitted a token the model doesn't rank first (beyond a bf16 near-tie)"
            parity = f"replay-greedy ({replay['near_ties']} near-ties)"
        print(
            f"SELF-SPEC adaptive (k_max=4): {spec_stats['tps']:.2f} tok/s · TTFT {spec_stats['ttft']:.3f}s · "
            f"accepted={gate_info.get('draft_accepted', 0)}/{gate_info.get('draft_proposed', 0)} "
            f"({gate_info.get('accept_rate', 0.0):.1%}) · switches_off={gate_info.get('switches_off', 0)} · "
            f"ar_steps={gate_info.get('ar_steps', 0)} · parity={parity}",
            flush=True,
        )

        # 3) Fixed-k acceptance diagnostic (`k = 1, 2, 4`, up to 64 tokens each) on the exact same prompt.
        k_probes = []
        n_probe = min(64, len(plain_toks))
        for k_val in (1, 2, 4):
            row = on_mlx(_run_fixed_k_probe, b.model, ids, n_probe, k_val, eos)
            replay = None
            if row["tokens"] != plain_toks[:n_probe]:
                replay = on_mlx(_replay, b.model, ids, row["tokens"])
                assert replay["ok"], f"Fixed k={k_val} emitted a non-greedy token: {replay}"
                parity = "replay-greedy"
            else:
                parity = "EXACT"
            row_out = {key: val for key, val in row.items() if key != "tokens"}
            row_out["parity"] = parity
            row_out["replay"] = replay
            k_probes.append(row_out)
            print(
                f"PROBE k={k_val} ({n_probe} tok): {row_out['tps']:.2f} tok/s · "
                f"accept={row_out['accepted']}/{row_out['proposed']} ({row_out['accept_rate']:.1%}) · "
                f"per_depth={row_out['per_depth_rate']} · parity={parity}",
                flush=True,
            )

        receipt = {
            "repo": REPO_ID,
            "prompt_tokens": len(ids),
            "generated_tokens": n_gen,
            "greedy_identity": spec_toks == plain_toks,
            "plain": {k: plain_stats[k] for k in ("tps", "ttft", "prefill_s", "total_s", "peak_gb", "n")},
            "adaptive_self_spec": {
                **{k: spec_stats[k] for k in ("tps", "ttft", "prefill_s", "total_s", "peak_gb", "n", "from_draft")},
                "gate": gate_info,
            },
            "speedup_vs_plain": (spec_stats["tps"] / plain_stats["tps"]) if plain_stats["tps"] > 0 else 0.0,
            "k_probes": k_probes,
        }
        Path(__file__).with_name("dory_selfspec_results.json").write_text(
            json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
        )
        print("RECEIPT", json.dumps(receipt), flush=True)
        return 0
    finally:
        try:
            from bistro_local.dual import DUAL
            DUAL.unload()
        except Exception:
            pass
        if cleanup:
            shutil.rmtree(root, ignore_errors=True)
        lease.rmdir()


if __name__ == "__main__":
    raise SystemExit(main())
