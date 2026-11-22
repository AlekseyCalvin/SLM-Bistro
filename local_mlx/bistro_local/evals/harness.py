"""Tasks that need lm-evaluation-harness code run inside the harness, with the app's engine as its model.

The harness keeps its own task library, prompts, filters and metrics; the bridge only answers its requests
(`loglikelihood`, `generate_until`) with the engine a SALON run already loaded, so MLX and PyTorch models, adapters and
checkpoints all work. `available()` and `local_yaml()` never import the harness."""
from __future__ import annotations

import importlib.util
import json
import re
import time
from pathlib import Path


def available() -> bool:
    return importlib.util.find_spec("lm_eval") is not None


def _root() -> Path | None:
    spec = importlib.util.find_spec("lm_eval")
    return Path(spec.origin).parent / "tasks" if spec and spec.origin else None


_TASK = re.compile(r"^task:[ \t]*['\"]?([A-Za-z0-9_.\-]+)['\"]?[ \t]*$", re.M)


def index() -> dict[str, str]:
    """Task name → YAML path (relative to the harness's task folder), read from the files and cached per version."""
    root = _root()
    if root is None:
        return {}
    from importlib import metadata as md
    from .. import paths
    cache, ver = paths.SETTINGS_DIR / "lm_eval_index.json", md.version("lm-eval")
    try:
        c = json.loads(cache.read_text())
        if c["version"] == ver:
            return c["tasks"]
    except (OSError, ValueError, KeyError):
        pass
    tasks = {}
    for p in sorted(root.rglob("*.yaml")):
        try:
            m = _TASK.search(p.read_text(encoding="utf-8", errors="ignore")[:4000])
        except OSError:
            continue
        if m:
            tasks.setdefault(m[1], str(p.relative_to(root)))
    try:
        cache.write_text(json.dumps({"version": ver, "tasks": tasks}))
    except OSError:
        pass
    return tasks


def search(q: str, limit: int = 40) -> list[str]:
    """Harness task names containing `q`, names that start with it first."""
    q = q.strip().lower()
    names = [n for n in index() if q in n.lower()] if q else []
    return sorted(names, key=lambda n: (not n.lower().startswith(q), len(n), n))[:limit]


def local_yaml(name: str) -> Path | None:
    """The installed harness's YAML for a task name, without importing the harness."""
    rel = index().get(name)
    return _root() / rel if rel else None


def run(engine, t: dict, entry: dict, opts: dict, emit=None, stop=lambda: False) -> dict:
    import lm_eval
    from lm_eval.api.model import LM

    emit = emit or (lambda *a, **k: None)
    name, t0 = t["task"], time.time()
    key = name
    seen = {"n": 0}

    def tick(total: int) -> None:
        seen["n"] += 1
        if seen["n"] % max(1, total // 20) == 0 or seen["n"] == total:
            emit("phase", phase="eval", text=f"{key}: {seen['n']}/{total} requests", task=key, done=seen["n"], total=total)
        if stop():
            raise KeyboardInterrupt

    class Bridge(LM):
        def loglikelihood(self, requests, disable_tqdm: bool = True):
            out = []
            for r in requests:
                ctx, cont = r.args
                out.append((engine.loglik(ctx, [cont])[0], False))
                tick(len(requests))
            return out

        def loglikelihood_rolling(self, requests, disable_tqdm: bool = True):
            out = []
            for r in requests:
                out.append(engine.loglik("", [r.args[0]])[0])
                tick(len(requests))
            return out

        def generate_until(self, requests, disable_tqdm: bool = True):
            out = []
            for r in requests:
                ctx, gk = r.args
                gk = dict(gk or {})
                until = gk.get("until") or []
                until = [until] if isinstance(until, str) else [u for u in until if u]
                mx = int(opts.get("max_new_tokens") or gk.get("max_gen_toks") or 256)
                temp = opts.get("temperature")
                temp = float(gk.get("temperature") or 0.0) if temp is None else float(temp)
                text = engine.generate(ctx, until, mx, temp, False)
                for u in until:
                    text = text.split(u)[0]
                out.append(text)
                tick(len(requests))
            return out

    seed = int(opts.get("seed", 1234))
    nfs = entry.get("num_fewshot")
    stopped = False
    try:
        res = lm_eval.simple_evaluate(model=Bridge(), tasks=[name], num_fewshot=None if nfs is None else int(nfs),
                                      limit=entry.get("limit"), log_samples=True, bootstrap_iters=0, random_seed=seed,
                                      numpy_random_seed=seed, torch_random_seed=seed, fewshot_random_seed=seed)
    except KeyboardInterrupt:
        res, stopped = None, True
    if not res:
        return {"metrics": {}, "items": [], "probes": {}, "n": 0, "stopped": stopped, "seconds": round(time.time() - t0, 1),
                "task": name, "key": key, "title": name, "output_type": t.get("output_type"), "scorer": "lm-eval",
                "total_rows": 0, "split": "", "source": "lm-evaluation-harness", "num_fewshot": nfs, "args": {},
                "limit": entry.get("limit")}
    row = res["results"].get(name) or next(iter(res["results"].values()))
    counts = (res.get("n-samples") or {}).get(name) or {}
    n = int(counts.get("effective") or 0)
    from .core import mean_stderr
    samples = (res.get("samples") or {}).get(name) or []
    metrics = {}
    for k, v in row.items():
        m, _, flt = k.partition(",")
        if k == "alias" or m.endswith("_stderr") or m == "sample_len" or not isinstance(v, (int, float)):
            continue
        se = row.get(f"{m}_stderr,{flt}")
        per = [float(x[m]) for x in samples if isinstance(x.get(m), (int, float))]
        if not isinstance(se, (int, float)) and len(per) == len(samples) and len(per) > 1:
            se = mean_stderr(per)[1]   # a per-row metric: the plain standard error of its mean
        metrics[m] = {"value": float(v), "stderr": float(se) if isinstance(se, (int, float)) else None, "n": n}
    first = next(iter(metrics), None)
    items = []
    for i, s in enumerate(samples):
        args = s.get("arguments") or []
        a0 = args[0] if isinstance(args, list) and args else (args.get("gen_args_0") if isinstance(args, dict) else None)
        prompt = (a0[0] if isinstance(a0, (list, tuple)) else (a0 or {}).get("arg_0", "")) if a0 else ""
        out = s.get("filtered_resps")
        item = {"i": i, "prompt": str(prompt)[-2000:], "output": str(out[0] if isinstance(out, list) and len(out) == 1 else out)[:2000],
                "reference": str(s.get("target"))[:500], "score": float(s[first]) if first and isinstance(s.get(first), (int, float)) else None}
        items.append(item)
        if i < int(opts.get("samples", 3) or 0):
            emit("sample", task=key, prompt=item["prompt"][-500:], score=item["score"], output=item["output"][:400],
                 gold=item["reference"])
    return {"metrics": metrics, "items": items, "probes": {}, "n": n, "stopped": False, "seconds": round(time.time() - t0, 1),
            "task": name, "key": key, "title": name, "output_type": t.get("output_type"), "scorer": "lm-eval",
            "total_rows": int(counts.get("original") or n), "split": "", "source": "lm-evaluation-harness",
            "num_fewshot": nfs, "args": {}, "limit": entry.get("limit")}
