"""HTTP routes of the evaluation engine, mounted on the lean host (`/api/evals/*`). Stdlib only: jobs run in their own
process (`python -m bistro_local.evals run`) through the same queue as training runs (`train/jobs.py`)."""
from __future__ import annotations

import json

from ..train import jobs as J
from . import meter as M
from . import spec as SP
from . import tasks as T


def catalog(q, body):
    return {"tasks": T.catalog(), "probes": list(SP.PROBES), "defaults": SP.DEFAULTS, "meter": M.status()}


def check(q, body):
    s, err, warn = SP.check(body.get("spec") or {})
    return {"spec": s, "errors": err, "warnings": warn}


def start(q, body):
    s, err, warn = SP.check(body.get("spec") or {})
    if err:
        return {"errors": err, "warnings": warn}
    if body.get("dry"):
        return {"spec": s, "warnings": warn}
    return {"job": J.start(s), "warnings": warn}


def _job_dir(q, body):
    return J._dir((q.get("id") or [body.get("id", "")])[0])


def results(q, body):
    """One job's results.json and a page of its items (`offset`, `limit`, optional `task`)."""
    d = _job_dir(q, body)
    res = J._read(d / "results.json", None)
    g = lambda k, dflt: (q.get(k) or [body.get(k, dflt)])[0]   # noqa: E731
    off, lim, task = int(g("offset", 0) or 0), min(500, int(g("limit", 50) or 50)), g("task", "")
    items, seen = [], 0
    p = d / "items.jsonl"
    if p.exists():
        with p.open(encoding="utf-8") as f:
            for line in f:
                try:
                    it = json.loads(line)
                except ValueError:
                    continue
                if task and it.get("task") != task:
                    continue
                if seen >= off and len(items) < lim:
                    items.append(it)
                seen += 1
    return {"status": J._status(d), "results": res, "items": items, "total_items": seen, "offset": off}


def compare(q, body):
    """Several jobs' metrics as a task × run table: {runs: [...], rows: [{task, metrics: {metric: {run_id: cell}}}]}."""
    ids = body.get("ids") or [x for x in (q.get("ids") or [""])[0].split(",") if x]
    runs, tasks_ = [], {}
    for jid in ids:
        res = J._read(J._dir(jid) / "results.json", None)
        if not res:
            continue
        runs.append({"id": jid, "name": res.get("name"), "model": res.get("model"), "adapter": res.get("adapter"),
                     "target": res.get("target")})
        for key, tr in res["tasks"].items():
            row = tasks_.setdefault(key, {})
            for m, v in tr["metrics"].items():
                row.setdefault(m, {})[jid] = v
            for pn, pv in tr.get("probes", {}).items():
                for m in ("ece", "margin", "first", "settled"):
                    if m in pv:
                        row.setdefault(f"{pn}.{m}", {})[jid] = {"value": pv[m], "stderr": pv.get(m + "_stderr"), "n": pv.get("n")}
    return {"runs": runs, "rows": [{"task": k, "metrics": v} for k, v in tasks_.items()]}


def task(q, body):
    """Get (`name`), save (`save`: a mapping or YAML text) or delete (`delete`: a name) one of the person's own tasks."""
    if body.get("save") is not None:
        return {"saved": T.save_task(body["save"]), "tasks": T.catalog()}
    if body.get("delete"):
        T.delete_task(body["delete"])
        return {"tasks": T.catalog()}
    name = (q.get("name") or [body.get("name", "")])[0]
    t = T.get(name)
    err, warn = T.validate(t)
    return {"task": {k: v for k, v in t.items() if not k.startswith("_")}, "source": t["_source"], "errors": err, "warnings": warn}


def fetch(q, body):
    return T.fetch(str(body.get("name") or (q.get("name") or [""])[0]), save=bool(body.get("save")))


def scan(q, body):
    """Scan `text` line by line; with `meter` and `feet`, also whether each line matches and the share that do."""
    feet = body.get("feet")
    return M.scan_text(str(body.get("text") or "")[:20000], body.get("meter") or None, int(feet) if feet else None)


def harness(q, body):
    """Whether the lm-evaluation-harness is installed, how many tasks it carries, and names matching `q`."""
    from . import harness as H
    ok = H.available()
    return {"installed": ok, "count": len(H.index()) if ok else 0, "names": H.search(str(body.get("q") or "")) if ok else []}


ROUTES = {f"/api/evals/{fn.__name__}": fn for fn in (catalog, check, start, results, compare, task, fetch, scan, harness)}
