"""Real Metal verification for NVIDIA Nemotron-Labs Dory (`netprojects/nemotron-dory1.0-4b-mlx-8bit`).

Runs through Bistro's MLX engine (`DUAL.load` + `mlx_chat._decode_job` + `EXEC`), checks architecture/cache
layout (`72` layers, `56` caches), runs a 128-token greedy decode reporting tok/s and TTFT, and verifies
exact greedy token parity between plain decoding and n-gram speculation past the 1024-token sliding window.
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
import unittest  # noqa: F401 (imported cleanly for standalone runner parity)

try:
    from p1_matrix import REPO, lock
except ImportError:
    from local_mlx.tests.gpu.p1_matrix import REPO, lock

REPO_ID = "netprojects/nemotron-dory1.0-4b-mlx-8bit"


def _make_root() -> tuple[Path, bool]:
    pref = Path("/Volumes/soonRICO/bistro_local/_test/dory-real")
    try:
        shutil.rmtree(pref, ignore_errors=True)
        pref.mkdir(parents=True, exist_ok=True)
        return pref, True
    except Exception:
        tmp = Path(tempfile.mkdtemp(prefix="bistro-dory-real-"))
        return tmp, True


def _run_decode(bundle, ids: list[int], max_new: int, pld: int, eos: list[int], min_new: int = 0):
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
        "pld": int(pld),
        "greedy": True,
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


def main() -> int:
    lease = lock()
    root, cleanup = _make_root()
    try:
        # Preserve existing Hub / root environment so already-downloaded weights are reused without re-downloading.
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
        from bistro_local.mlx_engine import MLX, MS, _layers, _make_cache, can_rollback_cache

        KV.enabled = False
        MS.kv_tiers = False
        MS.max_kv = 0

        status = DUAL.load("", custom_repo=REPO_ID, dtype_choice="auto", quant_choice="none", load_mode="MLX")
        b = MLX.current
        assert b is not None and b.model_type == "dory", f"Expected loaded dory MLX bundle, got {b} ({status})"

        caches = _make_cache(b.model, MS.max_kv)
        n_layers = len(_layers(b.model))
        assert n_layers == 72 and len(caches) == 56, f"Expected 72 layers / 56 caches, got {n_layers} / {len(caches)}"
        assert can_rollback_cache(caches), "Expected Dory cache to support bounded rollback"
        print(f"PASS load: {b.repo_id} · layers={n_layers} · caches={len(caches)} · {b.quant_mode}", flush=True)

        eos = mlx_chat._eos_ids(b)
        tok = b.tokenizer

        # 1. 128-token greedy benchmark through Bistro's MLX decode pipeline.
        prompt_128, _ = build_prompt(
            bundle=b,
            raw_history=[],
            user_message="Explain balanced binary search trees clearly and give a concise Python example.",
            system_prompt="",
            max_history_turns=0,
            template_mode="native",
            custom_template="",
            reasoning_mode="auto",
            add_generation_prompt=True,
            continue_final_message=False,
        )
        bos = getattr(tok, "bos_token", None)
        ids_128 = tok.encode(prompt_128, add_special_tokens=bos is None or not prompt_128.startswith(bos))
        tokens_128, stats_128 = _run_decode(b, ids_128, max_new=128, pld=0, eos=eos, min_new=128)
        assert len(tokens_128) == 128, f"Expected 128 tokens, got {len(tokens_128)}"
        print(
            f"PASS 128-tok greedy: {stats_128['tps']:.2f} tok/s · TTFT {stats_128['ttft']:.3f}s · "
            f"prefill {stats_128['prefill_tok']} tok ({stats_128['prefill_s']:.3f}s) · peak {stats_128['peak_gb']:.2f} GB",
            flush=True,
        )

        # 2. Repetitive >1024-token prompt with n-gram speculation: lossless greedy identity past sliding window.
        motif = (
            "Section alpha-17 procedure record: calibrate sensor offset=0.0177, verify ring window=1024, "
            "emit telemetry status=nominal, repeat verification sequence without alteration.\n"
        )
        text = "Repeat the following protocol log verbatim line by line.\n" + (motif * 45)
        rep_prompt, _ = build_prompt(
            bundle=b,
            raw_history=[],
            user_message=text,
            system_prompt="",
            max_history_turns=0,
            template_mode="native",
            custom_template="",
            reasoning_mode="auto",
            add_generation_prompt=True,
            continue_final_message=False,
        )
        rep_ids = tok.encode(rep_prompt, add_special_tokens=bos is None or not rep_prompt.startswith(bos))
        while len(rep_ids) <= 1120:
            text += motif * 8
            rep_prompt, _ = build_prompt(
                bundle=b,
                raw_history=[],
                user_message=text,
                system_prompt="",
                max_history_turns=0,
                template_mode="native",
                custom_template="",
                reasoning_mode="auto",
                add_generation_prompt=True,
                continue_final_message=False,
            )
            rep_ids = tok.encode(rep_prompt, add_special_tokens=bos is None or not rep_prompt.startswith(bos))
        assert len(rep_ids) > 1024, f"Expected prompt > 1024 tokens, got {len(rep_ids)}"

        plain_ids, stats_plain = _run_decode(b, rep_ids, max_new=64, pld=0, eos=[])
        spec_ids, stats_spec = _run_decode(b, rep_ids, max_new=64, pld=4, eos=[])
        assert spec_ids == plain_ids, (
            f"N-gram speculative greedy tokens diverged past window (prompt={len(rep_ids)} tok)"
        )
        assert stats_spec["pld"] == 4 and stats_spec["from_draft"] > 0, f"Expected accepted n-gram drafts, got {stats_spec}"
        print(
            f"PASS >1024-tok n-gram lossless: prompt={len(rep_ids)} tok · plain={stats_plain['tps']:.2f} tok/s "
            f"(TTFT {stats_plain['ttft']:.3f}s) · n-gram={stats_spec['tps']:.2f} tok/s (TTFT {stats_spec['ttft']:.3f}s, "
            f"accepted={stats_spec['from_draft']}/{stats_spec['n']})",
            flush=True,
        )
        receipt = {
            "repo": REPO_ID,
            "layers": n_layers,
            "caches": len(caches),
            "greedy_128": stats_128,
            "long_prompt_tokens": len(rep_ids),
            "plain_long": stats_plain,
            "spec_long": stats_spec,
        }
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
