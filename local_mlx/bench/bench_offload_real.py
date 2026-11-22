"""Offload on real checkpoints through the app's own decode job: greedy outputs against the fully resident load,
tok/s, read-ahead, drafting from resident layers (influence-picked vs first-n), the expert cache with and without
router-ahead prediction, weight entropy (EntroLLM check) and llama.cpp --fit under a small room. Needs
mlx-community/Qwen3-4B-4bit, mlx-community/OLMoE-1B-7B-0125-Instruct-4bit and Qwen/Qwen2.5-0.5B-Instruct-GGUF
(q4_k_m) in $HF_HUB_CACHE (6.1 GB), and a llama-server build with --fit. SKIP_DENSE=1 skips the dense part.

    HF_HUB_OFFLINE=1 .venv/bin/python bench/bench_offload_real.py"""
import json
import os
import queue
import sys
import time
import zlib
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

from bistro_local import headroom as H
from bistro_local import llama_local as LL
from bistro_local import offload as O
from bistro_local.mlx_chat import _decode_job
from bistro_local.mlx_engine import MLX, MS, local_snapshot, on_mlx

DENSE, MOE = "mlx-community/Qwen3-4B-4bit", "mlx-community/OLMoE-1B-7B-0125-Instruct-4bit"
N = int(os.environ.get("N_TOK", "96"))
PROMPTS = {
    "explain": "Explain in a few short paragraphs how a hash table handles collisions, with one concrete example.",
    "edit": "Rename the variable `total` to `count` in this function and return only the code:\n\n```python\n"
            "def tally(items):\n    total = 0\n    for item in items:\n        if item.ok:\n            total += item.weight\n"
            "        else:\n            total -= 1\n    return total\n```",
}
real_room, real_mode = H.room, H.mode
MLX._adapted = 1e12   # keep the watchdog from rebalancing between runs: each row is the plan as loaded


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


def load(repo, **ms):
    for k, v in dict(resident_blocks=-1, expert_slots=0, prefetch=1, offload_draft="auto", warmup=True,
                     kv_tiers=False).items():
        setattr(MS, k, ms.get(k, v))
    return MLX.load(repo, force_reload=True)


def fake_room(repo, frac, part="all"):
    from mlx_lm.utils import load_model
    m, cfg = load_model(local_snapshot(repo), lazy=True)
    total = sum(v.nbytes for _, v in tree_flatten(m.parameters()))
    p = O.plan(m, cfg, MS.prefill_step, MS.kv_bits)
    if part == "experts":
        sw = O.moe_switches(m)
        exp = sum(v.nbytes for sws in sw.values() for _, s, _ in sws for _, v in tree_flatten(s.parameters()))
        r = p.need - exp + int(exp * frac)
    else:
        r = p.need - total + int(total * frac)
    del m
    H.room = lambda gpu=True, r=r: r
    return r


def line(label, toks, ref, st):
    same = "identical" if toks == ref else f"DIFFER at {next((i for i, (a, b) in enumerate(zip(toks, ref)) if a != b), min(len(toks), len(ref)))}"
    dr = f" · drafts accepted {st['from_draft']}/{st['n']}" if st.get("pld") else ""
    print(f"  {label}: {st['tps']:.1f} tok/s · {st['n']} tok · {same}{dr} · {st.get('offload', '')} · peak {st['peak_gb']:.2f} G",
          flush=True)


print("== host:", H.describe(), flush=True)

# ── dense ──
SKIP_DENSE = os.environ.get("SKIP_DENSE") == "1"
print(f"== dense {DENSE}{' (skipped)' if SKIP_DENSE else ''}", flush=True)
if not SKIP_DENSE:
    H.room = lambda gpu=True: 1 << 40   # references are fully resident whatever the host has free
    b = load(DENSE)
    H.room = real_room
    refs = {}
    for k, t in PROMPTS.items():
        refs[k], st = decode(b, t)
        line(f"resident · {k}", refs[k], refs[k], st)
    for frac in (0.5, 0.25):
        fake_room(DENSE, frac)
        for pf, dr in ((1, "off"), (1, "auto"), (0, "off"), (2, "off")) if frac == 0.5 else ((1, "off"), (1, "auto")):
            b = load(DENSE, prefetch=pf, offload_draft=dr)
            S = b.offload.streamer
            if pf == 1 and dr == "off":
                print(f" room {frac:.0%} of weights: {b.mem_note} · resident {sorted(set(range(len(S.layers))) - S.streamed)}",
                      flush=True)
            for k, t in PROMPTS.items():
                toks, st = decode(b, t)
                line(f"{frac:.0%} · read-ahead {pf} · drafts {dr} · {k}", toks, refs[k], st)
            if frac == 0.5 and dr == "auto":   # same resident count and read-ahead, first blocks instead of the most influential
                n = len(S.layers) - len(S.streamed)
                S.influence = {i: float(len(S.layers) - i) for i in range(len(S.layers))}
                on_mlx(S.set_resident, n)
                print(f"  first-n resident set {sorted(set(range(len(S.layers))) - S.streamed)}", flush=True)
                for k, t in PROMPTS.items():
                    toks, st = decode(b, t)
                    line(f"{frac:.0%} · first-n · read-ahead {pf} · drafts {dr} · {k}", toks, refs[k], st)
H.room = real_room

# EntroLLM check: entropy of the stored 4-bit codes and a general compressor on them
snap = local_snapshot(DENSE)
w = mx.load(str(next(snap.glob("model*.safetensors"))))
key = next(k for k in w if k.endswith("mlp.down_proj.weight"))
codes = np.array(w[key]).view(np.uint8).ravel()
nib = np.concatenate([codes & 15, codes >> 4])
p = np.bincount(nib, minlength=16) / nib.size
ent = float(-(p[p > 0] * np.log2(p[p > 0])).sum())
raw = codes.tobytes()[:32 << 20]
print(f"== 4-bit code entropy ({key}): {ent:.3f} bits of 4 · zlib-6 ratio {len(raw) / len(zlib.compress(raw, 6)):.3f}",
      flush=True)
del w

# ── MoE ──
print(f"== moe {MOE}", flush=True)
H.room = lambda gpu=True: 1 << 40
b = load(MOE)
H.room = real_room
mrefs = {}
for k, t in PROMPTS.items():
    mrefs[k], st = decode(b, t)
    line(f"resident · {k}", mrefs[k], mrefs[k], st)
fake_room(MOE, 0.5, "experts")
b = load(MOE)
print(f" room with half the experts: {b.mem_note}", flush=True)
for k, t in PROMPTS.items():
    toks, st = decode(b, t)
    line(f"auto · {k}", toks, mrefs[k], st)
H.room = real_room
for slots in (16, 8):
    for pf in (0, 1, 2):
        b = load(MOE, expert_slots=slots, prefetch=pf)
        for k, t in PROMPTS.items():
            toks, st = decode(b, t)
            line(f"{slots}/64 slots · lookahead {pf} · {k}", toks, mrefs[k], st)
        print(f"    totals: {b.offload.summary()}", flush=True)
MLX.unload("test done")

# ── llama.cpp --fit ──
gguf = next(Path(os.environ["HF_HUB_CACHE"]).glob("models--Qwen--Qwen2.5-0.5B-Instruct-GGUF/snapshots/*/*.gguf"))
for label, room in (("plenty of room", None), ("room 0.15 GB", 150 << 20)):
    H.room = real_room if room is None else (lambda gpu=True, r=room: r)
    LL.LLAMA.stop()
    t0 = time.time()
    LL.LLAMA.load(str(gguf), "", "", "none", 1.0, None)
    args = LL.LLAMA.args(LL.binaries(), str(gguf), "none", 1.0, "", 0, None)
    i = args.index("--fit") if "--fit" in args else -1
    log = open(LL.LLAMA.log_path, errors="replace").read()
    keep = [ln.strip() for ln in log.splitlines() if any(s in ln for s in ("offloaded", "fit", "CPU_Mapped model buffer",
                                                                          "Metal_Mapped model buffer", "MTL0 model buffer"))]
    out, tim = "", None
    for c, _r, t in LL.LLAMA.chat([{"role": "user", "content": "Count from one to ten."}],
                                  {"max_tokens": 40, "temperature": 0.0}):
        out += c
        tim = t or tim
    print(f"== llama.cpp {label}: args {args[i:i + 4] if i >= 0 else 'no --fit'} · {LL.LLAMA.mem_note or 'no note'}",
          flush=True)
    for ln in keep[:8]:
        print("    log:", ln[:160], flush=True)
    print(f"    reply {out.strip()[:80]!r} · {tim.get('predicted_per_second', 0) if tim else 0:.1f} tok/s", flush=True)
LL.LLAMA.stop()
H.room = real_room
print("== done", flush=True)
