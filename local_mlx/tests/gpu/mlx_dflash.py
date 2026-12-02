"""Qwen3-4B DFlash versus plain MLX-LM on real weights.

Run with local_mlx/.venv/bin/python -B local_mlx/tests/gpu/mlx_dflash.py
after caching the target and its registry draft. This script owns the GPU lock.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
import time
from types import SimpleNamespace

from p1_matrix import lock

TARGET = "mlx-community/Qwen3-4B-4bit"
PROMPT = (
    "Find all integers n such that f(n) = n, if "
    "f(x) + f(y) = f(x + y) - xy - 1 for all real x and y and f(1) = 1. "
    "Explain your reasoning and check your answer."
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--block", type=int, choices=range(2, 17))
    parser.add_argument("--hybrid-only", action="store_true")
    parser.add_argument("--sample-law", action="store_true",
                        help="Check the sampled rejection law on real target and draft rows")
    parser.add_argument("--record-verdict", action="store_true", help="Save the automatic-width A/B to Bistro's local verdicts")
    args = parser.parse_args()
    if args.record_verdict and (args.hybrid_only or args.sample_law or args.block or args.repeats < 2):
        parser.error("recording needs two or more pairs with the automatic block policy")

    lease = lock()
    try:
        if args.hybrid_only:
            check_hybrid()
        elif args.sample_law:
            check_sample_law()
        else:
            compare(args)
    finally:
        lease.rmdir()


def compare(args):
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.generate import generate_step, generation_stream
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.sample_utils import make_sampler

    from bistro_local import paths
    from bistro_local.dory_selfspec import make_mlx_probs_fn
    from bistro_local.engine import spec_auto
    from bistro_local.engine.mlx_cache import PackedMLXCache
    from bistro_local.mlx_fast import dflash

    rev = spec_auto.snapshot(TARGET)
    if rev is None:
        raise RuntimeError(f"Target {TARGET} is missing")
    draft_repo = dflash.find_pair(TARGET).draft_ref
    draft_path = spec_auto.snapshot(draft_repo)
    if draft_path is None:
        raise RuntimeError(f"Draft {draft_repo} is missing in {paths.download_cache(draft_repo)}")
    model, tok = load(rev)
    draft = dflash.load(model, TARGET, draft_repo, draft_path)
    ids = tok.apply_chat_template([{"role": "user", "content": PROMPT}], add_generation_prompt=True, tokenize=True)
    generation_config = rev / "generation_config.json"
    # The MLX conversion omits Qwen's generation_config.json.
    config = (json.loads(generation_config.read_text()) if generation_config.is_file()
              else {"temperature": 0.6, "top_p": 0.95, "top_k": 20})
    assert isinstance(ids, list)
    device = mx.device_info()

    def run(mode, temperature, n, *, compressed=False):
        mx.random.seed(42)
        mx.reset_peak_memory()
        sampler = make_sampler(temp=temperature, top_p=config["top_p"], top_k=config["top_k"],
                               min_p=config.get("min_p", 0.0))
        if temperature:
            sampler._bistro_probs_fn = make_mlx_probs_fn(
                temp=temperature, top_p=config["top_p"], top_k=config["top_k"],
                min_p=config.get("min_p", 0.0),
            )
        cache = make_prompt_cache(model)
        if compressed:
            settings = {"group": 64, "k_bits": 4, "v_bits": 4, "start": len(ids) + 8, "codec": "affine"}
            cache = [PackedMLXCache(settings) for _ in cache]
        t0 = time.perf_counter()
        stats = {}
        if mode == "dflash":
            session = dflash.Session(model, draft, cache, ids, max_new=n, step=512, stop=lambda: False,
                                     sampler=sampler, processors=(), greedy=not temperature,
                                     temperature=temperature, top_k=config["top_k"], stats=stats, block_tokens=args.block)
            def stream_dflash():
                with mx.stream(generation_stream):
                    assert session.prefill()
                    yield from session.generate()

            stream = stream_dflash()
        else:
            stream = generate_step(mx.array(ids), model, sampler=sampler, prompt_cache=cache,
                                   max_tokens=n, prefill_step_size=512)
        output, ttft = [], 0.0
        for token, _ in stream:
            output.append(int(token))
            if len(output) == 1:
                ttft = time.perf_counter()
        seconds = time.perf_counter() - ttft
        result = dict(mode=mode, n=len(output), temperature=temperature, compressed=compressed,
                      tok_s=round((len(output) - 1) / seconds, 3), ttft=round(ttft - t0, 3),
                      peak_gib=round(mx.get_peak_memory() / (1 << 30), 3), **stats)
        print(json.dumps(result), flush=True)
        assert len(output) == n
        return output, result

    parity = {}
    rows = []
    parity_tokens = min(256, args.tokens)
    for use_compressed in (False, True):
        left, _ = run("plain", 0, parity_tokens, compressed=use_compressed)
        right, row = run("dflash", 0, parity_tokens, compressed=use_compressed)
        difference = next((i for i, pair in enumerate(zip(left, right)) if pair[0] != pair[1]), None)
        row["first_mismatch"] = difference
        print(f"GREEDY PARITY compressed={use_compressed}: first mismatch {difference}", flush=True)
        parity["affine-4bit" if use_compressed else "full"] = difference
    long_mismatches = []
    for temperature in (0, float(config["temperature"])):
        for rep in range(args.repeats):
            order = ("plain", "dflash") if rep % 2 == 0 else ("dflash", "plain")
            outputs = {}
            for mode in order:
                outputs[mode], row = run(mode, temperature, args.tokens)
                rows.append(row)
            if temperature == 0:
                diff = next((i for i, pair in enumerate(zip(outputs["plain"], outputs["dflash"]))
                             if pair[0] != pair[1]), None)
                long_mismatches.append(diff)
                print(f"GREEDY A/B first mismatch: {diff}", flush=True)
    rates = {}
    for temperature in (0, float(config["temperature"])):
        plain, accelerated = [median(row["tok_s"] for row in rows
                                     if row["mode"] == mode and row["temperature"] == temperature)
                              for mode in ("plain", "dflash")]
        rates[str(temperature)] = dict(plain=plain, dflash=accelerated, ratio=accelerated / plain)
    quant = json.loads((rev / "config.json").read_text())["quantization"]
    candidate = SimpleNamespace(path=rev, quant_mode=f"stored {quant.get('mode', 'affine')} {quant['bits']}-bit g{quant['group_size']}")
    verdicts = {}
    for temperature in (0, float(config["temperature"])):
        scope = spec_auto.dflash_scope(candidate, {"greedy": not temperature, "max_new": args.tokens}, len(ids))
        verdict = dict(scope=scope, **rates[str(temperature)])
        if args.record_verdict and parity["full"] is None:
            for i in range(0, len(rows), 2):
                ab = {row["mode"]: row for row in rows[i:i + 2] if row["temperature"] == temperature}
                if not ab:
                    continue
                plain, accelerated = ab["plain"], ab["dflash"]
                spec_auto.observe_dflash(TARGET, rev.name, scope, tok_s=plain["tok_s"], tokens=plain["n"], plain=True)
                verdict["saved"] = spec_auto.observe_dflash(
                    TARGET, rev.name, scope, tok_s=accelerated["tok_s"], tokens=accelerated["n"],
                    drafted=accelerated["drafted"], accepted=accelerated["accepted"],
                )
        verdicts[str(temperature)] = verdict
    receipt = dict(target=TARGET, target_revision=rev.name, draft=draft_repo, draft_revision=draft_path.name,
                   prompt=PROMPT, prompt_tokens=len(ids), runtime=spec_auto._dflash_machine(),
                   memory=device["memory_size"], greedy_first_mismatch=parity, long_greedy_first_mismatch=long_mismatches,
                   verdicts=verdicts, runs=rows)
    print(json.dumps(receipt, indent=2), flush=True)
    if args.receipt:
        args.receipt.write_text(json.dumps(receipt, indent=2) + "\n")
    assert parity["full"] is None, "Full-cache greedy output differs from plain decode"


def check_hybrid():
    """Use real Qwen3.5 GDN modules with small synthetic weights to force a reject."""
    import mlx.core as mx
    from dflash_mlx.engine.target_ops import bind_draft_to_target
    from dflash_mlx.model import DFlashDraftModel, DFlashDraftModelArgs
    from mlx_lm.generate import generate_step
    from mlx_lm.models.qwen3_5 import TextModel, TextModelArgs
    from mlx_lm.sample_utils import make_sampler

    from bistro_local.mlx_fast import dflash, mtp, spec

    mx.random.seed(19)
    args = TextModelArgs(model_type="qwen3_5", hidden_size=128, intermediate_size=256,
                         num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                         vocab_size=128, linear_num_value_heads=4, linear_num_key_heads=2,
                         linear_key_head_dim=32, linear_value_head_dim=32, tie_word_embeddings=True)
    model = TextModel(args)
    model.eval()
    head = mtp.build_head(model)
    model._bistro_mtp = head
    mx.eval(model.parameters(), head.head.parameters())
    assert mtp.can_speculate(model) == (True, "")
    prompt = [1, 2, 3, 4]
    cache = model.make_cache()
    hidden = spec.prefill(model, cache, prompt)
    rollback = mtp.recurrent_rollback(model, cache)
    assert rollback is not None
    stats = {}
    plain = [int(token) for token, _ in generate_step(mx.array(prompt), model, max_tokens=64)]
    got = [int(token) for token, _ in spec.generate(
        model, head, cache, prompt[-1], hidden, head.cache(len(prompt) - 1), hist=prompt, max_new=64,
        stats=stats, recurrent_rollback=rollback,
    )]
    mismatch = next((i for i, pair in enumerate(zip(got, plain)) if pair[0] != pair[1]), None)
    print(f"Qwen3.5 GDN tape replay: mismatch {mismatch}, stats {stats}", flush=True)
    assert len(plain) == len(got) == 64 and mismatch is None
    assert stats["drafted"] > stats["accepted"]

    # Feed an accepted prefix followed by an artificial rejected suffix. Check
    # both the convolution state and recurrence against running the prefix alone.
    def prepare():
        state = model.make_cache()
        mx.eval(model(mx.array([prompt]), cache=state))
        return state

    verify = plain[:4]
    for kept in (1, 2, 4):
        reference, trial = prepare(), prepare()
        rollback = mtp.recurrent_rollback(model, trial)
        armed = rollback.arm_cache(trial)
        mx.eval(model(mx.array([verify]), cache=trial))
        rollback.commit_cache(armed, len(verify), kept)
        mx.eval(model(mx.array([verify[:kept]]), cache=reference))
        for expected, actual in zip(reference, trial, strict=True):
            if type(expected).__name__ == "ArraysCache":
                assert bool(mx.allclose(expected[0], actual[0], atol=1e-6, rtol=1e-5))
                assert bool(mx.allclose(expected[1], actual[1], atol=1e-6, rtol=1e-5))
            else:
                assert expected.offset == actual.offset
        next_ids = mx.array([[plain[kept]]])
        expected = model(next_ids, cache=reference)
        actual = model(next_ids, cache=trial)
        assert bool(mx.allclose(expected, actual, atol=1e-6, rtol=1e-5))
    print("Qwen3.5 retained 1, 2, and 4 of 4 verified positions; GDN states and next logits agree", flush=True)

    draft = DFlashDraftModel(DFlashDraftModelArgs(
        model_type="qwen3_5", hidden_size=128, num_hidden_layers=1, intermediate_size=256,
        num_attention_heads=4, rms_norm_eps=1e-6, vocab_size=128, num_key_value_heads=2,
        max_position_embeddings=512, rope_theta=10000, head_dim=32, tie_word_embeddings=True,
        num_target_layers=4, block_size=4, dflash_config={"mask_token_id": 127},
    ))
    draft.eval()
    ops = dflash.recurrent_ops(model)
    bind_draft_to_target(draft, model, target_ops=ops)
    mx.eval(draft.parameters())
    stats = {}
    session = dflash.Session(model, dflash.Draft(draft, ops), model.make_cache(), prompt,
                             max_new=64, step=512, stop=lambda: False, sampler=make_sampler(temp=0),
                             processors=(), greedy=True, temperature=0, top_k=0, stats=stats, block_tokens=4)
    assert session.prefill()
    got = [token for token, _ in session.generate()]
    print(f"Qwen3.5 DFlash hybrid (synthetic draft weights): identical {got == plain}, stats {stats}", flush=True)
    assert got == plain and stats["drafted"] > stats["accepted"]
    widths = stats["verify_widths"]
    assert stats["block_tokens"] == max(widths) == 4
    assert sum(widths.values()) == stats["rounds"]
    assert sum((width - 1) * count for width, count in widths.items()) == stats["drafted"]


def check_sample_law():
    """Compare the first token of a real verify block with draws from its target row."""
    from unittest.mock import patch

    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.generate import generation_stream
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.sample_utils import make_sampler

    from bistro_local.dory_selfspec import make_mlx_probs_fn
    from bistro_local.engine import spec_auto
    from bistro_local.mlx_fast import dflash, spec

    model, tok = load(spec_auto.snapshot(TARGET))
    draft_repo = dflash.find_pair(TARGET).draft_ref
    draft = dflash.load(model, TARGET, draft_repo, spec_auto.snapshot(draft_repo))
    prompt = tok.apply_chat_template([{"role": "user", "content": PROMPT}],
                                     add_generation_prompt=True, tokenize=True)
    draw_count = 4000
    verify = dflash._verify
    mx.random.seed(42)
    for temperature in (0.6, 1.0):
        settings = dict(temp=temperature, top_k=20, top_p=0.95)
        sampler = make_sampler(**settings)
        probs = sampler._bistro_probs_fn = make_mlx_probs_fn(**settings)
        row = {}

        def capture(logits, proposals, qi, qp, history, *args):
            if qp is not None:
                p = probs(dflash._logp(logits[:1], (), ()))[0]
                q = spec._q_vector(qi[0], qp[0], 1.0, int(p.size))
                overlap = float(mx.minimum(p, q).sum().item())
                if 0.2 < overlap < 0.85 and float(p.max().item()) < 0.98:
                    row.update(p=p, q=q, overlap=overlap, history=history)
            return verify(logits, proposals, qi, qp, history, *args)

        with mx.stream(generation_stream), patch.object(dflash, "_verify", side_effect=capture):
            session = dflash.Session(
                model, draft, make_prompt_cache(model), prompt, max_new=96, step=512, stop=lambda: False,
                sampler=sampler, processors=(), greedy=False, temperature=temperature, top_k=20, stats={},
            )
            assert session.prefill()
            for _ in session.generate():
                if row:
                    break
            assert row, "No verify row with nontrivial target and proposal overlap"

        history = row["history"]
        cache = make_prompt_cache(model)
        model(mx.array([prompt[:-1]]), cache=cache)
        for token in history[len(prompt) - 1:]:
            logits = model(mx.array([[token]]), cache=cache)[:, -1]
        plain_p = probs(dflash._logp(logits, (), ()))[0]
        row_drift = float(mx.abs(plain_p - row["p"]).sum().item()) / 2

        # Restrict the repeated draws to the union of their supports. The
        # registered target and draft still supply every nonzero probability.
        p, q = row["p"], row["q"]
        support = sorted(i for i, mass in enumerate((p + q).tolist()) if mass > 0)
        p, q = p[mx.array(support)], q[mx.array(support)]
        proposals = mx.random.categorical(mx.log(q), shape=(draw_count,)).tolist()
        direct = Counter(mx.random.categorical(mx.log(p), shape=(draw_count,)).tolist())
        ids = mx.arange(len(support))[None]
        verify_probs = mx.stack([p, p])
        actual = Counter()
        accepted = 0
        for proposal in proposals:
            emitted, kept = spec.rejection_prefix(verify_probs, ids, q[None], [proposal])
            actual[emitted[0]] += 1
            accepted += kept

        masses = p.tolist()

        def tv(counts):
            return sum(abs(counts[i] / draw_count - mass) for i, mass in enumerate(masses)) / 2

        error, floor = tv(actual), tv(direct)
        expected = row["overlap"]
        print(json.dumps(dict(temperature=temperature, draws=draw_count, support=len(support),
                              target_row_tv=row_drift, rejection_tv=error, direct_tv=floor,
                              accepted=accepted / draw_count, expected=expected)), flush=True)
        assert error < max(0.02, 2 * floor + 0.01)
        assert abs(accepted / draw_count - expected) < 4 * (expected * (1 - expected) / draw_count) ** 0.5


if __name__ == "__main__":
    main()
