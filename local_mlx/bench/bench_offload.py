"""Offload checks on tiny random-weight 4-bit checkpoints (no downloads): streamed and expert-cached runs must give
the same logits and greedy tokens as fully resident ones; auto plans under a faked small room; rebalance and standby;
drafting from the resident layers stays lossless; then read-ahead speed on 12 × 26 MB blocks.

    .venv/bin/python bench/bench_offload.py <work dir>     # builds ~0.4 GB of models in <work dir>/synth"""
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

SP = Path(sys.argv[1])
MODELS = SP / "synth"


def tokenizer(d: Path):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel()
    text = open(__file__).read() * 4
    tok.train_from_iterator([text], trainers.BpeTrainer(vocab_size=600, special_tokens=["<unk>", "<eos>"]))
    PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<eos>", unk_token="<unk>").save_pretrained(d)
    return tok.get_vocab_size()


def build(name: str, cfg: dict, seed: int):
    from mlx_lm.utils import _get_classes, quantize_model, save_config
    d = MODELS / name
    if (d / "model.safetensors").exists():
        return d
    d.mkdir(parents=True, exist_ok=True)
    cfg["vocab_size"] = tokenizer(d)
    cfg["eos_token_id"] = 1
    mx.random.seed(seed)
    Model, Args = _get_classes(cfg)
    m = Model(Args.from_dict(cfg))
    m, cfg = quantize_model(m, cfg, 64, 4)
    mx.save_safetensors(str(d / "model.safetensors"), dict(tree_flatten(m.parameters())), metadata={"format": "mlx"})
    save_config(cfg, d / "config.json")
    return d


base = {"hidden_size": 256, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64, "rms_norm_eps": 1e-6,
        "max_position_embeddings": 4096, "rope_theta": 1e6}
DENSE = build("dense", dict(base, model_type="qwen3", num_hidden_layers=8, intermediate_size=512,
                            tie_word_embeddings=True), 1)
MOE = build("moe", dict(base, model_type="qwen3_moe", num_hidden_layers=6, intermediate_size=512,
                        moe_intermediate_size=128, num_experts=32, num_experts_per_tok=4, norm_topk_prob=True,
                        decoder_sparse_step=1, mlp_only_layers=[], tie_word_embeddings=False), 2)

from bistro_local import headroom as H
from bistro_local import offload as O
from bistro_local.mlx_engine import MLX, MS, _make_cache, on_mlx, spec_generate

PROMPT = "def build(name, cfg, seed): the model is saved with its config and a tokenizer trained on this file " * 2


def run(b, n_new=24):
    """Prompt logits (last position) and n_new greedy tokens, on a fresh cache."""
    def job():
        ids = b.tokenizer.encode(PROMPT)
        c = _make_cache(b.model)
        logits = b.model(mx.array(ids)[None], cache=c)[0]
        mx.eval(logits)
        toks, t = [], int(mx.argmax(logits[-1]).item())
        for _ in range(n_new):
            toks.append(t)
            lg = b.model(mx.array([[t]]), cache=c)[0, -1]
            t = int(mx.argmax(lg).item())
        return logits, toks, ids
    return on_mlx(job)


def run_spec(b, n_new=24):
    def job():
        ids = b.tokenizer.encode(PROMPT)
        c = _make_cache(b.model)
        b.model(mx.array(ids[:-1])[None], cache=c)
        mx.eval([x.state for x in c])
        d = O.resident_drafter(b.model, c, b.offload)
        return list(t for t, _ in spec_generate(b.model, c, ids, 8, None, [], n_new, lambda: False, d)), d
    return on_mlx(job)


def same(a, b, what):
    la, ta, _ = a
    lb, tb, _ = b
    d = float(mx.abs(la.astype(mx.float32) - lb.astype(mx.float32)).max().item())
    print(f"  {what}: logits max|Δ| {d:.3g} · tokens {'identical' if ta == tb else 'DIFFER ' + str(ta) + ' vs ' + str(tb)}",
          flush=True)
    return d, ta == tb


def load(path, **ms):
    for k, v in dict(resident_blocks=-1, expert_slots=0, prefetch=1, warmup=False, kv_tiers=False).items():
        setattr(MS, k, ms.get(k, v))
    return MLX.load(str(path), force_reload=True)


print("== dense: resident vs streamed", flush=True)
ref = run(load(DENSE))
for n, pf in ((3, 0), (3, 1), (0, 2), (6, 1)):
    b = load(DENSE, resident_blocks=n, prefetch=pf)
    print(f" resident {n}, read-ahead {pf}: {b.offload.summary()}")
    same(ref, run(b), "streamed")
    if n:
        print("  influence:", {i: round(v, 3) for i, v in b.offload.streamer.influence.items()},
              "resident:", sorted(set(range(8)) - b.offload.streamer.streamed))

print("== dense: drafting from resident layers (lossless)", flush=True)
b = load(DENSE, resident_blocks=4)
toks, d = run_spec(b)
print(f"  spec tokens {'identical' if toks == ref[1] else 'DIFFER ' + str(toks) + ' vs ' + str(ref[1])} · drafted "
      f"{b.offload.drafted}, accepted {b.offload.accepted}", flush=True)

print("== dense: rebalance (shrink then grow) keeps outputs", flush=True)
per = max(b.offload.streamer.block_bytes.values())
print("  shrink:", on_mlx(b.offload.rebalance, -3 * per, H.WARN_MARGIN), flush=True)
same(ref, run(b), "after shrink")
print("  grow:", on_mlx(b.offload.rebalance, 2 * H.WARN_MARGIN + 6 * per, H.WARN_MARGIN), flush=True)
same(ref, run(b), "after grow")

print("== dense: standby controller on a resident load", flush=True)
b = load(DENSE)
off = on_mlx(O.standby, b.model, Path(b.path), 1)
b.offload = off
print("  standby:", off.kind, off.src, "· shrink:", on_mlx(off.rebalance, -2 * per, H.WARN_MARGIN), flush=True)
same(ref, run(b), "standby-streamed")

print("== moe: resident vs expert cache", flush=True)
mref = run(load(MOE))
for slots in (6, 12, 4):
    b = load(MOE, expert_slots=slots)
    r = run(b)
    print(f" slots {slots}: {b.offload.summary()}")
    same(mref, r, "expert cache")

print("== moe: rebalance resizes slots", flush=True)
b = load(MOE, expert_slots=8)
run(b)
per = sum(C.expert_bytes() for C, _ in b.offload.experts)
MS.expert_slots = 0
print("  grow:", on_mlx(b.offload.rebalance, 2 * H.WARN_MARGIN + 10 * per, H.WARN_MARGIN), flush=True)
same(mref, run(b), "after resize")

print("== auto plans under a faked room", flush=True)
real_room = H.room
for frac in (0.5, 0.15):
    for path in (DENSE, MOE):
        from mlx_lm.utils import load_model
        m, cfg = load_model(path, lazy=True)
        total = sum(v.nbytes for _, v in tree_flatten(m.parameters()))
        fixed = O.plan(m, cfg, MS.prefill_step, MS.kv_bits).need - total
        del m
        H.room = lambda gpu=True, t=total, f=frac, x=fixed: x + int(t * f)
        b = load(path)
        print(f"  {path.name}: room = margins + {frac:.0%} of weights → {b.mem_note} · "
              f"{b.offload.summary() if b.offload else 'resident'}")
        same(ref if path == DENSE else mref, run(b), "auto-fit")
H.room = real_room

print("== speed: 12 × 26 MB blocks, from the file cache", flush=True)
BIG = build("dense-big", dict(base, model_type="qwen3", hidden_size=2048, num_attention_heads=16, num_key_value_heads=8,
                              head_dim=128, num_hidden_layers=12, intermediate_size=5632, tie_word_embeddings=True), 3)


def tps(b, n=32):
    def job():
        ids = b.tokenizer.encode("hello world")
        c = _make_cache(b.model)
        mx.eval(b.model(mx.array(ids)[None], cache=c))
        t, t0 = ids[-1], time.perf_counter()
        for _ in range(n):
            t = int(mx.argmax(b.model(mx.array([[t]]), cache=c)[0, -1]).item())
        return n / (time.perf_counter() - t0)
    return on_mlx(job)


for label, kw in (("all resident", {}), ("4/12 resident, read-ahead 0", dict(resident_blocks=4, prefetch=0)),
                  ("4/12 resident, read-ahead 1", dict(resident_blocks=4, prefetch=1)),
                  ("4/12 resident, read-ahead 2", dict(resident_blocks=4, prefetch=2))):
    b = load(BIG, **kw)
    tps(b, 4)
    w0 = b.offload.streamer.wait_s if b.offload else 0
    r = tps(b)
    w = (b.offload.streamer.wait_s - w0) if b.offload else 0
    print(f"  {label}: {r:.1f} tok/s · waited on reads {w:.2f}s over 32 tokens", flush=True)
MLX.unload("test done")
print("== done", flush=True)
