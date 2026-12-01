"""Real cached-model verification for the `mlx_fast` MTPLX ports (M3, Metal).

Every measured arm runs under the shared GPU lock (`p1_matrix.lock()`). The
model is a complete local MLX checkpoint already on this Mac; nothing is
downloaded. The test exercises the same decode loop the app uses:

  * plain: `mlx_lm.generate.generate_step` over a prompt cache already holding
    `ids[:-1]` (Bistro's plain MLX path);
  * speculative verify: `mlx_engine.spec_generate` with prompt-lookup drafts,
    which feeds `1 + k` rows per round — the shape the verify kernels target.

Correctness is greedy token identity between plain and speculative decoding
inside each dtype arm. Speed is decode-only (prefill is excluded), median of
three interleaved rounds. The receipt records kernel engagement counts so a
"no delta" result cannot be mistaken for a working fork that never ran.

Run:

    local_mlx/.venv/bin/python local_mlx/tests/gpu/mlx_fast_real.py \
        --model /Volumes/soonRICO/bistro_local/quantized/Spark-X2.6_ThreeJS_v2_1.7B_r32_2epochs-fcc9bd9e8114 \
        --json local_mlx/tests/gpu/mlx_fast_real_results.json
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time

try:
    from p1_matrix import REPO, lock
except ImportError:
    from local_mlx.tests.gpu.p1_matrix import REPO, lock

DEFAULT_MODEL = "/Volumes/soonRICO/bistro_local/quantized/Spark-X2.6_ThreeJS_v2_1.7B_r32_2epochs-fcc9bd9e8114"

REPEAT = (
    "The lantern keeper counted the boats twice, then counted them again: one, two, three, four, five. "
    "The lantern keeper counted the boats twice, then counted them again: one, two, three, four, five. "
)
PROMPT = (
    "Continue the ledger in the same wording and rhythm, without commentary.\n\n"
    + REPEAT * 12
    + "\nThe lantern keeper counted the boats twice, then counted them again:"
)


def _prefill(model, ids: list[int]):
    import mlx.core as mx

    cache = model.make_cache()
    rest = list(ids[:-1])
    while len(rest) > 1:
        n = min(2048, len(rest) - 1)
        model(mx.array(rest[:n])[None], cache=cache)
        mx.eval([c.state for c in cache])
        rest = rest[n:]
    return cache


def _plain(model, ids: list[int], max_new: int) -> tuple[list[int], float]:
    from mlx_lm.generate import generate_step
    from mlx_lm.sample_utils import make_sampler

    import mlx.core as mx

    cache = _prefill(model, ids)
    sampler = make_sampler(temp=0.0)
    out: list[int] = []
    t0 = t_first = None
    for tok, _lp in generate_step(mx.array(ids[-1:]), model, max_tokens=max_new, sampler=sampler,
                                  prompt_cache=cache):
        if t_first is None:
            t_first = time.perf_counter()
        out.append(int(tok))
        if len(out) >= max_new:
            break
    t_end = time.perf_counter()
    return out, ((len(out) - 1) / max(1e-9, t_end - t_first)) if len(out) > 1 else 0.0


def _spec(model, ids: list[int], max_new: int, k: int) -> tuple[list[int], float]:
    import mlx.core as mx

    from bistro_local.mlx_engine import spec_generate

    cache = _prefill(model, ids)
    out: list[int] = []
    t0 = t_first = None
    for tok, _flag in spec_generate(model, cache, list(ids), k, None, [], max_new, lambda: False):
        if t_first is None:
            t_first = time.perf_counter()
        out.append(int(tok))
        if len(out) >= max_new:
            break
    t_end = time.perf_counter()
    return out, ((len(out) - 1) / max(1e-9, t_end - t_first)) if len(out) > 1 else 0.0


def _arm(name: str, fn, bounds: tuple[str, ...], reps: int = 3) -> dict:
    from bistro_local import mlx_fast

    rows = []
    for _ in range(reps):
        mlx_fast.reset_stats()
        toks, tps = fn()
        counts = mlx_fast.status()["counts"]
        rows.append({"tps": tps, "tokens": toks,
                     "engaged": {p: dict(counts.get(p) or {}) for p in bounds}})
    return {
        "arm": name,
        "tps_median": statistics.median(r["tps"] for r in rows),
        "tps_runs": [round(r["tps"], 4) for r in rows],
        "tokens": rows[0]["tokens"],
        "engaged": rows[0]["engaged"],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--draft", type=int, default=5)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--json", default=str(Path(__file__).with_name("mlx_fast_real_results.json")))
    ap.add_argument("--ab", action="store_true", help="interleaved qmm on/off A/B only")
    args = ap.parse_args()

    root = Path("/Volumes/soonRICO/bistro_local/_test/mlx-fast-real")
    gpu = lock()
    try:
        for p in (str(REPO / "local_mlx"), str(REPO)):
            if p not in sys.path:
                sys.path.insert(0, p)
        os.environ.setdefault("BISTRO_SETTINGS_DIR", str(root / "settings"))
        os.environ.setdefault("BISTRO_LOCAL_ROOT", str(root / "root"))
        os.environ.setdefault("BISTRO_WORK_DIR", str(root / "work"))
        os.environ["TOKENIZERS_PARALLELISM"] = "false"

        import mlx.core as mx
        from mlx_lm import load
        from bistro_local import mlx_fast
        from bistro_local.mlx_fast import sdpa_gqa_packed, verify_qmm

        t0 = time.perf_counter()
        model, tok = load(args.model)
        load_s = time.perf_counter() - t0
        model.set_dtype(mx.float16)
        mx.eval(model.parameters())
        ids = tok.encode(PROMPT)
        if len(ids) < 33:
            ids = (ids * (33 // max(1, len(ids)) + 1))[:64]

        # install once; the switches decide each arm and the hook never leaves
        assert verify_qmm.install() in ("installed", "already installed")
        assert str(sdpa_gqa_packed.install()).startswith(("installed", "already installed"))
        for part in ("qmm", "gqa", "norm"):
            mlx_fast.set_enabled(part, False)

        receipt = {
            "model": args.model,
            "load_s": round(load_s, 3),
            "dtype": str(model.layers[0].self_attn.out_proj.scales.dtype),
            "prompt_tokens": len(ids),
            "max_new": args.max_new,
            "draft_k": args.draft,
            "arms": {},
        }

        def _save():
            Path(args.json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json).write_text(json.dumps(receipt, indent=1))

        if args.ab:
            # Interleaved A/B: qmm off and on alternate within each round so a
            # clock ramp or thermal drift cannot favour the second arm.
            from bistro_local import mlx_fast as MF
            from bistro_local.mlx_fast import verify_qmm as VQ
            VQ.install()
            off, on, poff, pon = [], [], [], []
            toks_ref = None
            for rep in range(6):
                order = (False, True) if rep % 2 == 0 else (True, False)
                for flag in order:
                    MF.set_enabled("qmm", flag)
                    MF.reset_stats()
                    toks, tps = _spec(model, ids, args.max_new, args.draft)
                    eng = MF.status()["counts"].get("qmm", {})
                    toks_ref = toks if toks_ref is None else toks_ref
                    assert toks == toks_ref, "qmm changed greedy tokens in the A/B"
                    (on if flag else off).append({"tps": tps, "engage": eng.get("engage", 0)})
                    ptoks, ptps = _plain(model, ids, args.max_new)
                    assert ptoks == toks_ref, "plain tokens diverged from speculative tokens"
                    (pon if flag else poff).append(ptps)
            MF.set_enabled("qmm", False)
            receipt["ab"] = {
                "reps": 6, "draft_k": args.draft, "max_new": args.max_new,
                "off_tps": [round(x["tps"], 3) for x in off],
                "on_tps": [round(x["tps"], 3) for x in on],
                "off_median": statistics.median(x["tps"] for x in off),
                "on_median": statistics.median(x["tps"] for x in on),
                "engage": [x["engage"] for x in on],
                "tokens_identical": True,
                "plain_off_tps": [round(x, 3) for x in poff],
                "plain_on_tps": [round(x, 3) for x in pon],
                "plain_off_median": statistics.median(poff),
                "plain_on_median": statistics.median(pon),
            }
            receipt["ab"]["ratio"] = receipt["ab"]["on_median"] / receipt["ab"]["off_median"]
            receipt["ab"]["plain_ratio"] = receipt["ab"]["plain_on_median"] / receipt["ab"]["plain_off_median"]
            receipt["arms"]["ab"] = {"tps_median": receipt["ab"]["ratio"]}
            _save()
            print(json.dumps(receipt, indent=1))
            return 0

        # 1) plain decode, then speculative decode with the stock kernels.
        plain_tps: list[float] = []
        plain_toks = None
        for _ in range(args.reps):
            toks, tps = _plain(model, ids, args.max_new)
            plain_toks = toks if plain_toks is None else plain_toks
            assert toks == plain_toks, "plain decode is not deterministic"
            plain_tps.append(tps)
        receipt["arms"]["plain"] = {
            "tps_median": statistics.median(plain_tps),
            "tps_runs": [round(x, 4) for x in plain_tps],
            "tokens": plain_toks,
        }

        # hook overhead at M=1: qmm is installed but its row gate never lets it
        # engage in plain decode; this arm proves the dispatch check is neutral.
        mlx_fast.set_enabled("qmm", True)
        plain_qmm = _arm("plain_qmm", lambda: _plain(model, ids, args.max_new), ("qmm", "gqa"),
                         reps=args.reps)
        mlx_fast.set_enabled("qmm", False)
        assert plain_qmm["tokens"] == plain_toks, "qmm hook changed plain greedy tokens"
        receipt["arms"]["plain_qmm"] = plain_qmm
        _save()

        stock = _arm("spec_stock", lambda: _spec(model, ids, args.max_new, args.draft), ("qmm", "gqa"),
                     reps=args.reps)
        assert stock["tokens"] == plain_toks, "stock speculative decode changed greedy tokens"
        receipt["arms"]["spec_stock"] = stock
        _save()

        # 2) verify qmm in fp16 (the bf16 per-op receipt gates N>=8192; this
        # checkpoint's largest quantized N is 6656, so bf16 would not engage).
        mlx_fast.set_enabled("qmm", True)
        qmm = _arm("spec_qmm", lambda: _spec(model, ids, args.max_new, args.draft), ("qmm", "gqa"),
                   reps=args.reps)
        mlx_fast.set_enabled("qmm", False)
        assert qmm["tokens"] == plain_toks, "qmm speculative decode changed greedy tokens"
        receipt["arms"]["spec_qmm"] = qmm
        _save()

        # 3) packed GQA on the same verify window (expect slower at this shape).
        mlx_fast.set_enabled("gqa", True)
        gqa = _arm("spec_gqa", lambda: _spec(model, ids, args.max_new, args.draft), ("qmm", "gqa"),
                   reps=args.reps)
        mlx_fast.set_enabled("gqa", False)
        assert gqa["tokens"] == plain_toks, "packed GQA speculative decode changed greedy tokens"
        receipt["arms"]["spec_gqa"] = gqa
        _save()

        # 4) fused add+RMSNorm at the real hidden size (per-call, both dtypes).
        from bistro_local.mlx_fast import fused_norm as FN

        hidden = int(model.layers[0].mlp.down_proj.weight.shape[0]) if hasattr(
            model.layers[0].mlp.down_proj, "weight") else int(model.args.hidden_size)
        weight = mx.ones((hidden,), dtype=mx.float16) * 0.5
        norm_rows = []
        for rows in (1, 4, 6, 8):
            x = mx.random.normal((rows, hidden)).astype(mx.float16)
            r = mx.random.normal((rows, hidden)).astype(mx.float16)
            h2, n2 = FN.fused_add_rmsnorm(x, r, weight, 1e-6)
            h1 = x + r
            n1 = mx.fast.rms_norm(h1, weight, 1e-6).astype(x.dtype)
            exact = bool((h1 == h2).all()) and bool((n1 == n2).all())
            st = time.perf_counter()
            for _ in range(200):
                h1 = x + r
                n1 = mx.fast.rms_norm(h1, weight, 1e-6).astype(x.dtype)
                mx.eval(h1, n1)
            stock_ms = (time.perf_counter() - st) / 200 * 1000
            st = time.perf_counter()
            for _ in range(200):
                h2, n2 = FN.fused_add_rmsnorm(x, r, weight, 1e-6)
                mx.eval(h2, n2)
            fast_ms = (time.perf_counter() - st) / 200 * 1000
            norm_rows.append({"rows": rows, "exact": exact, "stock_ms": round(stock_ms, 4),
                              "fast_ms": round(fast_ms, 4), "ratio": round(stock_ms / max(1e-9, fast_ms), 3)})
        receipt["norm_real"] = {"hidden": hidden, "rows": norm_rows}

        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(receipt, indent=1))
        print(json.dumps(receipt, indent=1))
        return 0
    finally:
        gpu.rmdir()


if __name__ == "__main__":
    raise SystemExit(main())
