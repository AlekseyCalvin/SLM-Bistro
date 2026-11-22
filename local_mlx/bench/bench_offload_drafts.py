"""Resident-layer drafting on Qwen3-4B-4bit at room for half the weights.
1. Draft acceptance with influence-picked vs first-n resident blocks (same count, read-ahead 1, drafts on).
2. Exactness: the drafted run's verify chunks replayed on the fully resident model. Same tokens = streaming is exact
   and any difference from plain greedy comes from computing several positions in one pass (batched 4-bit kernels).
3. The reference's top-2 logit margin at the first differing position, and the logit gap between one-at-a-time and
   chunked computation there.
4. Read waits per verify round.

    HF_HUB_OFFLINE=1 .venv/bin/python bench/bench_offload_drafts.py     # needs mlx-community/Qwen3-4B-4bit"""
import queue
import time

import mlx.core as mx
from mlx.utils import tree_flatten

from bistro_local import headroom as H
from bistro_local import mlx_chat as C
from bistro_local import offload as O
from bistro_local.mlx_chat import _decode_job
from bistro_local.mlx_engine import MLX, MS, _make_cache, local_snapshot, on_mlx, spec_generate

DENSE, N = "mlx-community/Qwen3-4B-4bit", 96
PROMPTS = {
    "explain": "Explain in a few short paragraphs how a hash table handles collisions, with one concrete example.",
    "edit": "Rename the variable `total` to `count` in this function and return only the code:\n\n```python\n"
            "def tally(items):\n    total = 0\n    for item in items:\n        if item.ok:\n            total += item.weight\n"
            "        else:\n            total -= 1\n    return total\n```",
}
real_room = H.room
MLX._adapted = 1e12
ROUNDS: list = []
CUR = {"S": None}

orig_spec = C.spec_generate


def rec_spec(model, cache, prompt, k, sampler, procs, max_tokens, stop, drafter=None):
    def d(hist, y, n):
        out = drafter(hist, y, n) if drafter else C._lookup(hist, n)
        S = CUR["S"]
        ROUNDS.append((len(hist), y, list(out), S.wait_s if S else 0.0, time.perf_counter()))
        return out
    if drafter is not None and hasattr(drafter, "feedback"):
        d.feedback = drafter.feedback
    return orig_spec(model, cache, prompt, k, sampler, procs, max_tokens, stop, d)


C.spec_generate = rec_spec


def ids_for(b, text):
    msgs = [{"role": "user", "content": text}]
    try:
        text = b.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        text = b.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return b.tokenizer.encode(text, add_special_tokens=False)


def decode(b, text, n=N):
    q = queue.Queue()
    eos = [int(e) for e in (b.wrapper.eos_token_ids if b.wrapper is not None else [])]
    g = {"sampler": None, "procs": [], "max_new": n, "eos": eos, "pld": 0, "greedy": True}
    on_mlx(_decode_job, b, ids_for(b, text), g, q)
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


def load(**ms):
    for k, v in dict(resident_blocks=-1, expert_slots=0, prefetch=1, offload_draft="auto", warmup=True,
                     kv_tiers=False).items():
        setattr(MS, k, ms.get(k, v))
    return MLX.load(DENSE, force_reload=True)


def first_diff(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)))


from mlx_lm.utils import load_model  # noqa: E402
m, cfg = load_model(local_snapshot(DENSE), lazy=True)
total = sum(v.nbytes for _, v in tree_flatten(m.parameters()))
p = O.plan(m, cfg, MS.prefill_step, MS.kv_bits)
room_half = p.need - total + int(total * 0.5)
del m

# 1. acceptance, influence vs first-n, and the drafted explain run's rounds
H.room = lambda gpu=True: room_half
b = load(prefetch=1, offload_draft="auto")
S = CUR["S"] = b.offload.streamer
infl = dict(S.influence)
n_res = len(S.layers) - len(S.streamed)
runs = {}
for label in ("influence", "first-n", "influence again"):
    if label == "first-n":
        S.influence = {i: float(len(S.layers) - i) for i in range(len(S.layers))}
        on_mlx(S.set_resident, n_res)
    elif label == "influence again":
        S.influence = dict(infl)
        on_mlx(S.set_resident, n_res)
    print(f"== {label}: resident {sorted(set(range(len(S.layers))) - S.streamed)}", flush=True)
    for k, t in PROMPTS.items():
        ROUNDS.clear()
        toks, st = decode(b, t)
        rounds = list(ROUNDS)
        waits = [r2[3] - r1[3] for r1, r2 in zip(rounds, rounds[1:])]
        slow = sum(1 for w in waits if w > 0.05)
        print(f"  {k}: {st['tps']:.1f} tok/s · drafts accepted {st['from_draft']}/{st['n']} · {len(rounds)} verify rounds "
              f"· read wait {sum(waits):.2f}s (max {max(waits, default=0):.2f}s, {slow} rounds > 50 ms)", flush=True)
        runs[(label, k)] = (toks, rounds)
H.room = real_room
CUR["S"] = None

# 2-3. resident replay of the drafted rounds, and the numerics at the first difference
H.room = lambda gpu=True: 1 << 40
b = load()
H.room = real_room
model = b.model
for k, t in PROMPTS.items():
    ref, _ = decode(b, t)
    ids = ids_for(b, t)
    drafted, rounds = runs[("influence", k)]
    queue_d = [r[2] for r in rounds]

    def replay(hist, y, n, qd=queue_d):
        return qd.pop(0) if qd else []

    def job():
        c = _make_cache(model, MS.max_kv)
        rest = ids
        while len(rest) > 1:
            n = min(int(MS.prefill_step), len(rest) - 1)
            model(mx.array(rest[:n])[None], cache=c)
            mx.eval([x.state for x in c])
            rest = rest[n:]
        return [tok for tok, _ in spec_generate(model, c, ids, 8, None, [], len(drafted), lambda: False, replay)]

    rep = on_mlx(job)
    d = first_diff(drafted, ref)
    print(f"== {k}: drafted vs plain greedy: {'identical' if d is None else f'differ at {d}'} · resident replay of the "
          f"drafted chunks vs drafted: {'identical' if rep == drafted else f'differ at {first_diff(rep, drafted)}'}",
          flush=True)
    if d is not None:
        def margins():
            c = _make_cache(model, MS.max_kv)
            pre = ids + ref[:d]
            lg = model(mx.array(pre[:-1])[None], cache=c)
            mx.eval(lg)
            one = model(mx.array([[pre[-1]]]), cache=c)[0, -1].astype(mx.float32)   # position d, alone
            c2 = _make_cache(model, MS.max_kv)
            cut = max(len(ids), len(pre) - 5)
            model(mx.array(pre[:cut])[None], cache=c2)
            chunk = model(mx.array(pre[cut:])[None], cache=c2)[0, -1].astype(mx.float32)   # position d in a chunk
            top = mx.sort(one)[-2:]
            return (float(top[1] - top[0]), int(mx.argmax(one).item()), int(mx.argmax(chunk).item()),
                    float(mx.abs(one - chunk).max().item()))
        mg, a1, a2, gap = on_mlx(margins)
        print(f"   at {d}: plain {ref[d]} vs drafted {drafted[d]} · top-2 margin {mg:.4f} · argmax alone {a1}, "
              f"in a {len(ids + ref[:d]) - max(len(ids), len(ids) + d - 5)}-token chunk {a2} · max |Δlogit| {gap:.3f}",
              flush=True)
        print(f"   plain:   {b.tokenizer.decode(ref[max(0, d - 8):d + 4])!r}\n   drafted: "
              f"{b.tokenizer.decode(drafted[max(0, d - 8):d + 4])!r}", flush=True)
MLX.unload("test done")
print("== done", flush=True)
