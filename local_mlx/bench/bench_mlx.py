"""One-sitting benchmark of the local edition against plain mlx-lm on this Mac.

    local_mlx/bench/run_all.sh            # every section, one fresh process each, into results/<date>.json
    python local_mlx/bench/bench_mlx.py --sections base,formats [--append] [--out results/<date>.json]

Every Bistro number goes through the app's own decode job (`mlx_chat._decode_job`) on the MLX thread. Speeds are
greedy decodes of 128 new tokens after one warm-up; "share" is decode tok/s × bytes read per token ÷ the measured
read bandwidth. Lossless speed-ups (prompt lookup, draft model) are checked token for token against plain greedy."""
from __future__ import annotations

import argparse
import gc
import json
import os
import queue
import statistics
import sys
import time
from pathlib import Path

import bistro_local  # noqa: F401
import mlx.core as mx

from bistro_local import macmon, paths
from bistro_local.kv_tiers import KV
from bistro_local.mlx_engine import EXEC, MLX, MS, min_tokens_processor

GB = 1 << 30
ROOT = Path(__file__).resolve().parents[2]
SHORT = "Explain why the sky is blue in three sentences."
CODE = '''Rename the variable `x` to `count` everywhere in this function and return the whole function, nothing else.

```python
def tally(items):
    x = 0
    seen = set()
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        if isinstance(item, str) and item.strip():
            x += 1
        elif isinstance(item, (int, float)) and item > 0:
            x += 1
        else:
            print("skipping", item, "because x is", x)
    if x == 0:
        raise ValueError("no countable items; x stayed at zero")
    return x
```'''


def long_prompt(n_chars: int = 7000) -> str:
    doc = (ROOT / "AGENTS.md").read_text()[:n_chars]
    return f"Read this document.\n\n{doc}\n\nSummarize the document in two sentences."


def bandwidth() -> float:
    a = mx.random.uniform(shape=(256 * 1024 * 1024,), dtype=mx.float32)   # 1 GiB
    mx.eval(a)
    best = 0.0
    for _ in range(5):
        t = time.perf_counter()
        mx.eval(mx.sum(a))
        best = max(best, GB / (time.perf_counter() - t) / 1e9)
    del a
    mx.clear_cache()
    return best


def ids_for(b, text: str) -> list[int]:
    msgs = [{"role": "user", "content": text}]
    try:
        p = b.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except Exception:
        p = b.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return b.tokenizer.encode(p, add_special_tokens=False)


def bistro_run(b, ids: list[int], max_new: int = 128, pld: int = 0):
    from mlx_lm.sample_utils import make_sampler

    from bistro_local.mlx_chat import _decode_job, _eos_ids

    eos = _eos_ids(b)
    g = {"sampler": make_sampler(temp=0.0), "procs": [min_tokens_processor(eos, 1)], "max_new": max_new, "eos": eos,
         "pld": pld, "greedy": True}
    q: queue.Queue = queue.Queue()
    pr0 = macmon.process_usage()
    EXEC.submit(_decode_job, b, ids, g, q).result()
    out, stats = [], None
    while True:
        k, v = q.get()
        if k == "tok":
            out.append(v)
        elif k == "end":
            stats = v
        elif k == "error":
            raise v
        elif k == "done":
            break
    pr1 = macmon.process_usage()
    stats["footprint_gb"] = pr1["footprint_gb"]
    stats["disk_read_mb"] = (pr1["read_gb"] - pr0["read_gb"]) * 1024
    return out, stats


def plain_run(repo: str, text: str, max_new: int = 128, reps: int = 2, draft: str = "", ndraft: int = 3):
    """mlx-lm as `mlx_lm.generate` runs it: load (eager), stream_generate (wires the working set)."""
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    t = time.perf_counter()
    model, tok = load(repo)
    load_s = time.perf_counter() - t
    dm = load(draft)[0] if draft else None
    msgs = [{"role": "user", "content": text}]
    try:
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except Exception:
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    runs = []
    for i in range(reps + 1):
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        first, toks, last = None, [], None
        kw = {"draft_model": dm, "num_draft_tokens": ndraft} if dm is not None else {}
        for r in stream_generate(model, tok, prompt, max_tokens=max_new, sampler=make_sampler(temp=0.0), **kw):
            if first is None:
                first = time.perf_counter() - t0
            toks.append(r.token)
            last = r
        if i:
            runs.append({"tps": last.generation_tps, "ttft": first, "peak_gb": mx.get_peak_memory() / GB,
                         "prompt_tps": last.prompt_tps, "n": len(toks), "tokens": toks})
    nbytes = sum(v.nbytes for _, v in __import__("mlx.utils", fromlist=["tree_flatten"]).tree_flatten(model.parameters()))
    del model, dm
    gc.collect()
    mx.clear_cache()
    best = max(runs, key=lambda r: r["tps"])
    best.update(load_s=load_s, weight_gb=nbytes / GB, tps_median=statistics.median(r["tps"] for r in runs))
    return best


def set_ms(**kw):
    for k, v in kw.items():
        setattr(MS, k, v)
    KV.hot_cap, KV.cold_cap, KV.enabled = int(MS.hot_mb) << 20, int(MS.cold_gb * GB), MS.kv_tiers


DEFAULTS = dict(wired="off", cache_limit_mb=512, memory_limit_gb=0.0, resident_blocks=-1, prefill_step=512,
                kv_bits=0, kv_group=64, kv_start=0, max_kv=0, kv_tiers=False, hot_mb=256, cold_gb=2.0, draft_repo="",
                num_draft=3, warmup=True)


def load(repo, quant="none", dtype="auto", **ms):
    set_ms(**{**DEFAULTS, **ms})
    t = time.perf_counter()
    b = MLX.load(repo, quant_choice=quant, dtype_choice=dtype, force_reload=True)
    return b, time.perf_counter() - t


def measure(b, text_or_ids, reps: int = 2, max_new: int = 128, pld: int = 0):
    ids = text_or_ids if isinstance(text_or_ids, list) else ids_for(b, text_or_ids)
    bistro_run(b, ids, 8, pld)                      # warm-up (kernels, allocator)
    runs = [bistro_run(b, ids, max_new, pld) for _ in range(reps)]
    out, best = max(runs, key=lambda r: r[1]["tps"])
    best = dict(best)
    best["tps_median"] = statistics.median(r[1]["tps"] for r in runs)
    best["tokens"] = out
    best["prompt_tokens"] = len(ids)
    return best


def row(name, s, extra=""):
    share = s.get("share")
    return {"config": name, "tps": round(s["tps"], 1), "ttft_s": round(s["ttft"], 3), "peak_gb": round(s["peak_gb"], 3),
            "share": None if share is None else round(share, 2), "extra": extra}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "local_mlx" / "bench" / "results" / f"{time.strftime('%Y-%m-%d')}.json"))
    ap.add_argument("--sections", default="base,formats,memory,stream,prefill,kv,tiers,pld,spec,compile,numerics")
    ap.add_argument("--append", action="store_true", help="add rows to an existing results file (one process per section)")
    a = ap.parse_args()
    secs = set(a.sections.split(","))
    m0 = macmon.memory()
    snap = {k: round(v, 2) if isinstance(v, float) else v for k, v in m0.items()}
    gpu_busy = (macmon.gpu() or {}).get("util_pct")
    if a.append and Path(a.out).exists():
        res = json.loads(Path(a.out).read_text())
        bw = MS.bw_gbs = res["bandwidth_gbs"]
    else:
        res = {"when": time.strftime("%Y-%m-%d %H:%M"), "chip": macmon.CHIP, "mlx": mx.__version__, "rows": [], "notes": [],
               "sections": {}}
        bw = MS.bw_gbs = bandwidth()
        paths.save_settings(bw_gbs=round(bw, 1))
        res["bandwidth_gbs"] = round(bw, 1)
    res.setdefault("sections", {})[a.sections] = {"start": time.strftime("%H:%M:%S"), "machine": snap, "gpu_busy_pct": gpu_busy}
    print(f"bandwidth {bw:.1f} GB/s · used {m0['used_gb']:.1f} GB · swap {m0['swap_used_gb']:.1f} GB · GPU busy {gpu_busy}%", flush=True)

    def save():
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))

    def add(name, s, extra=""):
        r = row(name, s, extra)
        r["section"] = a.sections
        res["rows"].append(r)
        print(json.dumps(r), flush=True)
        save()

    def note(text):
        res["notes"].append(text)
        print("NOTE", text, flush=True)
        save()

    q4, q4b, bf = "mlx-community/Qwen3-0.6B-4bit", "mlx-community/Qwen3-1.7B-4bit", "mlx-community/Qwen3-0.6B-bf16"
    ref_tokens = {}

    if "base" in secs:
        for repo in (q4, q4b, bf):
            p = plain_run(repo, SHORT)
            p["share"] = p["tps"] * p["weight_gb"] * GB / (bw * 1e9)
            add(f"plain mlx_lm · {repo.split('/')[-1]}", p, f"load {p['load_s']:.1f}s")
            ref_tokens[repo] = p["tokens"]
            b, ls = load(repo)
            s = measure(b, SHORT)
            same = s["tokens"] == p["tokens"][:len(s["tokens"])]
            add(f"Bistro MLX · {repo.split('/')[-1]}", s, f"load {ls:.1f}s · greedy text {'identical' if same else 'DIFFERS'} to plain")
            MLX.unload()

    if "formats" in secs:
        for q in ("mlx q8", "mlx q6", "mlx q4", "mlx mxfp4"):
            try:
                b, ls = load(bf, quant=q)
                s = measure(b, SHORT)
                add(f"Bistro MLX · Qwen3-0.6B bf16 → {q} on load", s, f"load {ls:.1f}s · weights {b.weight_bytes / GB:.2f} GB")
            except Exception as e:
                note(f"{q}: {type(e).__name__}: {e}")
            MLX.unload()

    if "memory" in secs:
        for name, kw in (("defaults (control)", {}), ("wired=model", dict(wired="model")), ("pool 0 MB", dict(cache_limit_mb=0)),
                         ("pool 2048 MB", dict(cache_limit_mb=2048))):
            b, ls = load(q4, **kw)
            s = measure(b, SHORT)
            add(f"Qwen3-0.6B-4bit · {name}", s, f"load {ls:.1f}s · footprint {s['footprint_gb']:.2f} GB")
            MLX.unload()

    if "stream" in secs:
        for res_blocks in (14, 4, 0):
            b, ls = load(q4, resident_blocks=res_blocks)
            s = measure(b, SHORT, reps=1, max_new=48)
            add(f"Qwen3-0.6B-4bit · {res_blocks}/{b.n_layers} blocks resident (rest streamed from {b.stream_src})", s,
                f"{b.stream_bytes / (1 << 20):.0f} MB/pass · disk read {s['disk_read_mb']:.0f} MB in run · "
                f"footprint {s['footprint_gb']:.2f} GB")
            MLX.unload()

    lp = long_prompt()
    if "prefill" in secs:
        for step in (128, 512, 2048):
            b, _ = load(q4, prefill_step=step)
            s = measure(b, lp, reps=1, max_new=32)
            add(f"long prompt ({s['prompt_tokens']} tok) · prefill chunk {step}", s,
                f"prefill {s['prefill_tok'] / max(1e-3, s['prefill_s']):.0f} tok/s")
            MLX.unload()

    if "kv" in secs:
        base = None
        for name, kw in (("KV fp16", {}), ("KV 8-bit", dict(kv_bits=8)), ("KV 4-bit", dict(kv_bits=4)),
                         ("rotating KV 1024", dict(max_kv=1024))):
            b, _ = load(q4, **kw)
            s = measure(b, lp, reps=1, max_new=96)
            base = base or s["tokens"]
            agree = sum(x == y for x, y in zip(base, s["tokens"])) / max(1, len(base))
            lcp = next((i for i, (x, y) in enumerate(zip(base, s["tokens"])) if x != y), min(len(base), len(s["tokens"])))
            add(f"long prompt · {name}", s, f"KV {s['kv_mb']:.0f} MB after {s['prompt_tokens'] + s['n']} tok · "
                f"greedy text matches fp16 KV for {lcp}/{len(base)} tokens")
            MLX.unload()

    if "tiers" in secs:
        b, _ = load(q4, kv_tiers=True)
        KV.clear(None, disk=True)
        ids = ids_for(b, lp)
        bistro_run(b, ids_for(b, "hi"), 4)
        _, miss = bistro_run(b, ids, 32)
        add(f"KV tiers · miss ({len(ids)} tok prompt)", miss, f"full prefill · entry {miss['kv_mb']:.0f} MB")
        _, hot = bistro_run(b, ids, 32)
        add("KV tiers · hot (RAM)", hot, f"reused {hot['reused']} tok")
        EXEC.submit(KV.drop_hot).result()
        _, cold = bistro_run(b, ids, 32)
        add(f"KV tiers · cold ({paths.tier_dir('kv')})", cold, f"reused {cold['reused']} tok · file load {cold['kv_load_s']:.3f}s")
        MLX.unload()

    if "pld" in secs:
        b, _ = load(q4)
        plain = measure(b, CODE, max_new=160)
        add("code edit · plain greedy", plain)
        for k in (3, 6):
            s = measure(b, CODE, max_new=160, pld=k)
            same = s["tokens"] == plain["tokens"]
            add(f"code edit · prompt lookup k={k}", s, f"accepted {s['from_draft']}/{s['n']} · text {'IDENTICAL' if same else 'DIFFERS'}")
        MLX.unload()

    if "spec" in secs:
        b, _ = load(q4b)
        p_short = measure(b, SHORT)
        p_code = measure(b, CODE, max_new=160)
        add("Qwen3-1.7B-4bit · plain (chat)", p_short)
        add("Qwen3-1.7B-4bit · plain (code edit)", p_code)
        MLX.unload()
        for nd in (2, 4):
            b, _ = load(q4b, draft_repo=q4, num_draft=nd)
            for nm, txt, ref in (("chat", SHORT, p_short), ("code edit", CODE, p_code)):
                s = measure(b, txt, max_new=160 if nm == "code edit" else 128)
                same = s["tokens"] == ref["tokens"]
                add(f"Qwen3-1.7B-4bit + 0.6B draft k={nd} ({nm})", s,
                    f"draft accepted {s['from_draft']}/{s['n']} · text {'IDENTICAL' if same else 'DIFFERS'}")
            MLX.unload()

    if "compile" in secs:
        b, _ = load(q4)
        before = measure(b, SHORT)
        from bistro_local.mlx_engine import _layers
        n = 0
        try:
            for blk in _layers(b.model):
                m = blk.mlp
                f = mx.compile(m.__call__, shapeless=True)
                m.__class__ = type(f"Compiled{type(m).__name__}", (type(m),), {"__call__": lambda self, x, _f=f: _f(x)})
                n += 1
            after = measure(b, SHORT)
            same = after["tokens"] == before["tokens"]
            add(f"mx.compile on {n} MLP blocks", after, f"plain {before['tps']:.1f} tok/s · text {'IDENTICAL' if same else 'DIFFERS'}")
        except Exception as e:
            note(f"mx.compile MLP: {type(e).__name__}: {e}")
        MLX.unload()

    if "numerics" in secs:
        from mlx_lm.models.cache import make_prompt_cache
        b, _ = load(q4)
        ids = ids_for(b, SHORT)
        k = 6
        c1 = make_prompt_cache(b.model)
        b.model(mx.array(ids[:-k])[None], cache=c1)
        batch = b.model(mx.array(ids[-k:])[None], cache=c1)[0]
        c2 = make_prompt_cache(b.model)
        b.model(mx.array(ids[:-k])[None], cache=c2)
        single = mx.concatenate([b.model(mx.array([t])[None], cache=c2)[0] for t in ids[-k:]], axis=0)
        diff = float(mx.max(mx.abs(batch.astype(mx.float32) - single.astype(mx.float32))).item())
        agree = int((mx.argmax(batch, axis=-1) == mx.argmax(single, axis=-1)).sum().item())
        note(f"4-bit matmul M={k} vs M=1: max |Δlogit| {diff:.4f}, argmax agrees {agree}/{k}")
        MLX.unload()

    res["sections"][a.sections]["end"] = time.strftime("%H:%M:%S")
    res["sections"][a.sections]["machine_after"] = {k: round(v, 2) if isinstance(v, float) else v
                                                    for k, v in macmon.memory().items()}
    save()
    print("wrote", a.out)
    os._exit(0)


if __name__ == "__main__":
    main()
