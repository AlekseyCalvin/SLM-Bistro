"""Scoring a task on a model, independent of the backend.

`score_docs()` takes an engine (anything with `loglik(ctx, conts) -> [float]` and `generate(prompt, until, max_new,
temperature, chat) -> str`, optionally `depth(ctx, conts, gold)`), a resolved task and its rows, builds each prompt with
its few-shot examples, asks the engine, scores with the task's scorer and returns the metrics with n and standard error,
the per-item records and the probe readings. `run_task()` adds the row loading. Stdlib only: the engines live in
`engines.py`, so the scoring can be checked with a fake model.
"""
from __future__ import annotations

import math
import random
import re
import time

from . import rows as R
from . import tasks as T
from .scorers import SCORERS

MC_METRICS = ("acc", "acc_norm")
SAMPLING = ("top_p", "top_k", "min_p", "repetition_penalty", "repetition_context_size", "presence_penalty",
            "frequency_penalty", "enable_thinking")


def mean_stderr(xs: list[float]) -> tuple[float, float | None]:
    n = len(xs)
    if not n:
        return float("nan"), None
    m = sum(xs) / n
    if n < 2:
        return m, None
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    return m, math.sqrt(var / n)


def _metric_names(t: dict) -> list[str]:
    return [m.get("metric") if isinstance(m, dict) else str(m) for m in t.get("metric_list") or []]


def apply_filter(text: str, spec: str | None) -> str:
    if not spec:
        return text
    if spec == "first_line":
        return next((ln for ln in text.splitlines() if ln.strip()), "").strip()
    if spec == "strip_think":
        return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(spec, text, re.S)
    return (m.group(1) if m and m.re.groups else m.group(0) if m else "").strip()


def _cut(text: str, until: list[str]) -> str:
    for u in until:
        if u and u in text:
            text = text.split(u)[0]
    return text


def _softmax(xs: list[float]) -> list[float]:
    m = max(xs)
    e = [math.exp(x - m) for x in xs]
    s = sum(e)
    return [x / s for x in e]


def calibration(recs: list[tuple[list[float], int]], bins: int = 10) -> dict:
    """ECE (equal-width confidence bins), mean margin between the top two probabilities, and mean confidence, from
    (scores, gold index) pairs."""
    n = len(recs)
    if not n:
        return {}
    conf, hit, margin = [], [], []
    for sc, gold in recs:
        p = _softmax(sc)
        order = sorted(range(len(p)), key=lambda i: -p[i])
        conf.append(p[order[0]])
        hit.append(1.0 if order[0] == gold else 0.0)
        margin.append(p[order[0]] - (p[order[1]] if len(p) > 1 else 0.0))
    ece = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        ix = [i for i, c in enumerate(conf) if (lo < c <= hi) or (b == 0 and c == 0.0)]
        if ix:
            ece += len(ix) / n * abs(sum(hit[i] for i in ix) / len(ix) - sum(conf[i] for i in ix) / len(ix))
    mm, ms = mean_stderr(margin)
    return {"ece": ece, "margin": mm, "margin_stderr": ms, "confidence": sum(conf) / n, "accuracy": sum(hit) / n, "n": n}


def depth_summary(ds: list[dict]) -> dict:
    """Logit-lens readings: for items the final layer gets right, the mean fraction of depth at which the gold answer
    first outranks the others (`first`) and after which it stays ahead (`settled`); `resolved` is that share of items;
    `layer_acc` the accuracy read off each layer."""
    n = len(ds)
    if not n:
        return {}
    L = len(ds[0]["correct"])
    ok = [d for d in ds if d["correct"][-1]]
    out = {"n": n, "layers": L, "resolved": len(ok) / n,
           "layer_acc": [sum(d["correct"][i] for d in ds) / n for i in range(L)]}
    if ok:
        f = [d["first"] for d in ok]
        s = [d["settled"] for d in ok]
        out.update(first=sum(f) / len(f), settled=sum(s) / len(s), first_stderr=mean_stderr(f)[1],
                   settled_stderr=mean_stderr(s)[1], n_resolved=len(ok))
    return out


def _chat_on(t: dict, opts: dict, shots: int) -> bool:
    mode = opts.get("chat", "auto")
    own = (t.get("bistro") or {}).get("chat", "auto")
    if mode == "auto":
        mode = own
    return mode is True or (mode == "auto" and shots == 0)


def _row_args(args: dict, doc: dict) -> dict:
    return {k: (T.render(v, doc) if isinstance(v, str) and ("{{" in v or "{%" in v) else v) for k, v in args.items()}


def score_docs(engine, t: dict, docs: list[dict], pool: list[dict], nfs: int, opts: dict, emit=None,
               stop=lambda: False) -> dict:
    """Run `engine` over `docs` of the resolved task `t`. Returns {"metrics", "items", "probes", "n", "stopped"}."""
    emit = emit or (lambda *a, **k: None)
    b = t.get("bistro") or {}
    sc, sargs = b.get("scorer"), dict(b.get("scorer_args") or {})
    otype = t["output_type"]
    seed, probes, samples = int(opts.get("seed", 1234)), set(opts.get("probes") or []), int(opts.get("samples", 3))
    key = opts.get("key") or t["task"]
    names = _metric_names(t)
    mc_names = [m for m in names if m in MC_METRICS] or ["acc"]
    vals: dict[str, list[float]] = {}
    items, cal, dep = [], [], []
    t0 = time.time()
    step = max(1, len(docs) // 10)
    stopped = False
    for n, doc in enumerate(docs):
        if stop():
            stopped = True
            break
        rng = random.Random(seed * 1_000_003 + int(doc.get("__idx", n)))
        cands = [p for p in pool if p is not doc]
        shots = rng.sample(cands, min(nfs, len(cands))) if nfs and cands else []
        ctx = T.prompt(t, doc, shots)
        item = {"task": key, "i": n, "idx": doc.get("__idx", n), "prompt": ctx[-1800:],
                **({"id": doc["id"]} if isinstance(doc.get("id"), (str, int)) else {})}
        if otype == "multiple_choice":
            ch = T.choices(t, doc)
            gold = T.gold_index(t, doc, ch)
            delim = t["target_delimiter"] if ctx.strip() else ""
            ll = engine.loglik(ctx, [delim + c for c in ch])
            lens = [len(c) for c in ch]
            got = {"acc": SCORERS[sc](ll, gold, doc, **sargs)} if sc == "pair" else {
                m: SCORERS["choice"](ll, gold, doc, norm=(m == "acc_norm"), lengths=lens) for m in mc_names}
            primary = mc_names[0]
            scores = [x / max(1, n_) for x, n_ in zip(ll, lens)] if primary == "acc_norm" and sc != "pair" else ll
            if "calibration" in probes:
                cal.append((scores, gold))
            if "depth" in probes and getattr(engine, "has_depth", False):
                d = engine.depth(ctx, [delim + c for c in ch], gold)
                if d:
                    dep.append(d)
            item.update(choices=ch, gold=gold, loglik=ll, pred=max(range(len(ll)), key=lambda i: ll[i]), **{"score_" + k: v for k, v in got.items()})
            show = {"output": ch[item["pred"]], "gold": ch[gold]}
        elif otype == "loglikelihood":
            tgt = T.reference(t, doc)
            tgt = tgt[0] if isinstance(tgt, list) else tgt
            ll = engine.loglik(ctx, [(t["target_delimiter"] if ctx.strip() else "") + tgt])[0]
            got = {"ll": ll}
            item.update(target=tgt, loglik=ll)
            show = {"output": f"{ll:.3f}", "gold": tgt}
        else:
            gk = t.get("generation_kwargs") or {}
            until = [u for u in (gk.get("until") or []) if u]
            mx = int(opts.get("max_new_tokens") or gk.get("max_gen_toks") or 256)
            temp = opts.get("temperature")
            temp = float(gk.get("temperature") or 0.0) if temp is None else float(temp)
            field, meta = b.get("messages"), {}
            if field and hasattr(engine, "generate_chat"):
                # The row's own conversation (system + user turns), with the task's system prompt when it has none.
                msgs = [{"role": m.get("role"), "content": m.get("content")} for m in (doc.get(field) or [])
                        if m.get("role") != "assistant"]
                if b.get("system") and not any(m["role"] == "system" for m in msgs):
                    msgs = [{"role": "system", "content": b["system"]}] + msgs
                gen = {k: gk[k] for k in SAMPLING if k in gk}
                gen.update({k: v for k, v in (opts.get("sampling") or {}).items() if v is not None})
                raw, meta = engine.generate_chat(msgs, until, mx, temp, gen, seed=seed + int(doc.get("__idx", n)))
                out = _cut(raw, until)
            else:
                out = _cut(engine.generate(ctx, until, mx, temp, _chat_on(t, opts, len(shots))), until)
            pred = apply_filter(out, b.get("filter"))
            ref = T.reference(t, doc)
            row = dict(doc)
            if meta:
                row["__finish"] = meta.get("finish", "")
            if opts.get("artifacts"):
                row["__out_dir"] = opts["artifacts"]
                row["__name"] = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{key}-{doc.get('id', doc.get('__idx', n))}")
            r = SCORERS[sc](pred, ref, row, **_row_args(sargs, doc))
            mname = (names[0] if names else sc) or sc
            if isinstance(r, dict):   # a scorer with several readings: `score` plus the keys it names
                score = float(r["score"])
                got = {mname: score, **{k: float(r[k]) for k in r.get("_metric_keys", ()) if k in r}}
                item.update(details={k: v for k, v in r.items() if not k.startswith("_")})
            else:
                score = float(r)
                got = {mname: score}
            item.update(output=out[:2000], reference=ref, **{"score": score}, **({"gen": meta} if meta else {}))
            if meta:
                gates = " ".join(f"{k}={int(v)}" for k, v in got.items() if k != mname)
                emit("log", text=f"{key} · {doc.get('id', n)}: score {score:.0f} · {gates} · {meta.get('tokens')} tok "
                                 f"in {meta.get('seconds')} s ({meta.get('tok_s')} tok/s, {meta.get('finish')})")
            show = {"output": pred[:400], "gold": ref}
        for m, v in got.items():
            vals.setdefault(m, []).append(float(v))
        items.append(item)
        if n < samples:
            emit("sample", task=key, prompt=ctx[-500:], score=list(got.values())[0], **show)
        if (n + 1) % step == 0 or n + 1 == len(docs):
            emit("phase", phase="eval", text=f"{key}: {n + 1}/{len(docs)}", task=key, done=n + 1, total=len(docs))
    n_done = len(items)
    metrics = {}
    for m, xs in vals.items():
        v, se = mean_stderr(xs)
        metrics[m] = {"value": v, "stderr": se, "n": len(xs)}
    pr = {}
    if cal:
        pr["calibration"] = calibration(cal)
    if dep:
        pr["depth"] = depth_summary(dep)
    return {"metrics": metrics, "items": items, "probes": pr, "n": n_done, "stopped": stopped,
            "seconds": round(time.time() - t0, 1)}


def run_task(engine, entry: dict, opts: dict, emit=None, stop=lambda: False, token=None) -> dict:
    """Load rows for one task entry `{task, limit?, num_fewshot?, args?}` and score them."""
    t0 = T.get(entry["task"])
    t = T.resolve(t0, entry.get("args"))
    if t.get("needs"):   # the task uses harness code: the harness runs it, with this engine as its model
        from . import harness
        if not harness.available():
            raise ValueError(f"{t['task']} runs inside the lm-evaluation-harness; add it in MANAGER → Components.")
        return harness.run(engine, t, entry, opts, emit, stop)
    nfs = entry.get("num_fewshot")
    nfs = int(t.get("num_fewshot") or 0) if nfs is None else int(nfs)
    key = t["task"] + (f"[{', '.join(str(v) for v in t['_args'].values())}]" if t["_args"] else "")
    data = R.load(t, entry.get("limit"), int(opts.get("seed", 1234)), nfs, token)
    res = score_docs(engine, t, data["docs"], data["pool"], nfs, {**opts, "key": key}, emit, stop)
    res.update(task=t["task"], key=key, title=(t.get("metadata") or {}).get("title") or t["task"], output_type=t["output_type"],
               scorer=(t.get("bistro") or {}).get("scorer"), total_rows=data["total"], split=data["split"],
               source=data["source"], num_fewshot=nfs, args=t["_args"], limit=entry.get("limit"))
    return res
