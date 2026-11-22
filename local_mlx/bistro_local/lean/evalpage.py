"""What the evaluation page needs beyond `/api/evals/*`: a dry run of a task definition (`/api/evals/preview`). It validates
the task and renders the first row of its data, without a model. Standard library, PyYAML and Jinja2 only."""
from __future__ import annotations

import os


def preview(q, body):
    from ..evals import rows as R
    from ..evals import tasks as T
    raw = body.get("task")
    try:
        t = T.normalize(T.parse(raw) if isinstance(raw, str) else dict(raw or {}), source="user")
    except Exception as exc:
        return {"errors": [str(exc)], "warnings": []}
    err, warn = T.validate(t)
    out = {"errors": err, "warnings": warn}
    if err:
        return out
    try:
        d = R.load(T.resolve(t), 1, 1234, 0, os.environ.get("HF_TOKEN") or None)
        doc = d["docs"][0]
        row = {"prompt": T.prompt(t, doc, []), "target": T.reference(t, doc), "columns": sorted(k for k in doc if k != "__idx")}
        if t["output_type"] == "multiple_choice":
            ch = T.choices(t, doc)
            row.update(choices=ch, gold=T.gold_index(t, doc, ch))
        out.update(row=row, total=d["total"], source=d["source"])
    except Exception as exc:
        out["errors"] = [f"{type(exc).__name__}: {exc}"]
    return out


ROUTES = {"/api/evals/preview": preview}
