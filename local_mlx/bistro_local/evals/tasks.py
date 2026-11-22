"""Benchmark tasks as data: one YAML file per task, readable as an lm-evaluation-harness task wherever the fields overlap.

A task names its data (Hub dataset, or a local file under `bistro.local_file`), a prompt, a target, and a scorer. Templates are
Jinja2 (sandboxed). Built-in tasks live in `evals/tasks/`, the person's own in `<root>/evals/tasks/`, and `fetch()` pulls a
task from the lm-evaluation-harness repository. A task that needs `!function` code is marked `needs: lm-eval`.
Stdlib, PyYAML and Jinja2 only: the host imports this without torch, mlx or transformers.

`bistro:` block: `scorer` (see scorers.py), `scorer_args`, `limit`, `local_file`, `filter` (regex whose first group is
taken from the output, or `first_line`, `strip_think`), `fewshot_target` (template for demonstrations), `chat`
(true / false / auto) and `params` (named choices such as an MMLU subject, substituted into `{{name}}` in the data fields).
"""
from __future__ import annotations

import ast
import json
import re
import time
import urllib.request
from functools import lru_cache
from pathlib import Path

import yaml
from jinja2 import StrictUndefined, TemplateError
from jinja2.sandbox import SandboxedEnvironment

BUILTIN_DIR = Path(__file__).resolve().parent / "tasks"
TYPES = ("multiple_choice", "generate_until", "loglikelihood")
NAME_OK = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,79}$")
DEFAULTS = {"target_delimiter": " ", "fewshot_delimiter": "\n\n", "num_fewshot": 0, "description": ""}
DATA_FIELDS = ("dataset_path", "dataset_name", "test_split", "validation_split", "training_split", "fewshot_split",
               "local_file")
REPO = "EleutherAI/lm-evaluation-harness"
RAW = f"https://raw.githubusercontent.com/{REPO}/main/"
TREE = f"https://api.github.com/repos/{REPO}/git/trees/main?recursive=1"


class FuncRef(str):
    """A `!function module.name` value from an lm-eval YAML: code this app does not run."""


class _Loader(yaml.SafeLoader):
    pass


_Loader.add_constructor("!function", lambda loader, node: FuncRef(loader.construct_scalar(node)))


def user_dir() -> Path:
    from .. import paths
    return paths.ROOT / "evals" / "tasks"


# ── Jinja ──────────────────────────────────────────────────────────────────────────────────────────────────────────
_ENV = SandboxedEnvironment(undefined=StrictUndefined, keep_trailing_newline=True)
_ENV.filters["re_sub"] = lambda s, pattern, repl="": re.sub(pattern, repl, str(s))
_ONE = re.compile(r"^\s*\{\{(.+)\}\}\s*$", re.S)


@lru_cache(maxsize=512)
def _expr(src: str):
    return _ENV.compile_expression(src, undefined_to_none=False)


@lru_cache(maxsize=512)
def _tmpl(src: str):
    return _ENV.from_string(src)


def render(value, doc: dict):
    """A field's value for one row: a column name gives the column, a single `{{ expression }}` gives its native value
    (a list stays a list), other text is rendered, lists are rendered element by element, numbers pass through."""
    if isinstance(value, list):
        return [render(v, doc) for v in value]
    if not isinstance(value, str):
        return value
    if "{{" not in value and "{%" not in value:
        return doc[value] if value in doc else value
    m = _ONE.match(value)
    if m and "{{" not in m.group(1) and "{%" not in m.group(1) and "}}" not in m.group(1):
        return _expr(m.group(1).strip())(**doc)
    return _tmpl(value).render(**doc)


def _text(v) -> str:
    return "" if v is None else v if isinstance(v, str) else json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v)


# ── loading ────────────────────────────────────────────────────────────────────────────────────────────────────────
def parse(text: str) -> dict:
    d = yaml.load(text, Loader=_Loader)
    if not isinstance(d, dict):
        raise ValueError("A task file holds one mapping of settings.")
    return d


def _has_func(x) -> bool:
    if isinstance(x, FuncRef):
        return True
    if isinstance(x, dict):
        return any(_has_func(v) for v in x.values())
    if isinstance(x, list):
        return any(_has_func(v) for v in x)
    return False


def _plain(x):
    if isinstance(x, FuncRef):
        return "!function " + str(x)
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_plain(v) for v in x]
    return x


def normalize(raw: dict, file: str = "", source: str = "user") -> dict:
    """Fill defaults, infer the output type and scorer, mark `needs`, and make the dict plain data (JSON-safe)."""
    t = dict(raw)
    needs = "lm-eval" if _has_func(raw) or t.get("process_docs") or t.get("process_results") else t.get("needs", "")
    t = _plain(t)
    b = dict(t.get("bistro") or {})
    t["output_type"] = t.get("output_type") or ("multiple_choice" if "doc_to_choice" in t else "generate_until")
    b.setdefault("scorer", "choice" if t["output_type"] == "multiple_choice" else "exact")
    t["bistro"] = b
    for k, v in DEFAULTS.items():
        t.setdefault(k, v)
    t["needs"] = needs
    t["_file"], t["_source"] = file, source
    return t


def load_file(path: Path, source: str = "user") -> dict:
    return normalize(parse(path.read_text(encoding="utf-8")), str(path), source)


def validate(t: dict) -> tuple[list[str], list[str]]:
    """(errors, warnings) in plain words. Needs no data and no model."""
    from .scorers import SCORERS
    err, warn = [], []
    name = str(t.get("task") or "")
    if not NAME_OK.match(name):
        err.append("The task name uses letters, digits, `_`, `-` and `.` only, and starts with a letter or digit.")
    if t.get("output_type") not in TYPES:
        err.append(f"Output type is one of {', '.join(TYPES)}.")
    b = t.get("bistro") or {}
    if not (t.get("dataset_path") or b.get("local_file")):
        err.append("Name a Hub dataset (`dataset_path`) or a local file (`bistro.local_file`).")
    if t.get("dataset_path") and not any(t.get(k) for k in ("test_split", "validation_split", "training_split")):
        err.append("Name the split to evaluate (`test_split` or `validation_split`).")
    for k in ("doc_to_text", "doc_to_target"):
        if k not in t:
            err.append(f"`{k}` is missing.")
    if t.get("output_type") == "multiple_choice" and "doc_to_choice" not in t:
        err.append("A multiple-choice task needs `doc_to_choice`.")
    sc = b.get("scorer")
    if sc not in SCORERS:
        err.append(f"Unknown scorer `{sc}`; choose one of {', '.join(SCORERS)}.")
    elif t.get("output_type") == "multiple_choice" and sc not in ("choice", "pair"):
        err.append("Multiple-choice tasks use the `choice` or `pair` scorer.")
    elif t.get("output_type") == "generate_until" and sc in ("choice", "pair"):
        err.append(f"The `{sc}` scorer compares log-likelihoods; use a text scorer for generated answers.")
    for k in ("doc_to_text", "doc_to_target", "doc_to_choice") + DATA_FIELDS:
        v = t.get(k)
        for s in (v if isinstance(v, list) else [v]):
            if isinstance(s, str) and ("{{" in s or "{%" in s):
                try:
                    _ENV.parse(s)
                except TemplateError as e:
                    err.append(f"`{k}` is not a valid template: {e}")
    if b.get("filter") and b["filter"] not in ("first_line", "strip_think"):
        try:
            re.compile(b["filter"])
        except re.error as e:
            err.append(f"`bistro.filter` is not a valid regular expression: {e}")
    if t.get("needs"):
        from . import harness
        warn.append("This task uses lm-evaluation-harness code and runs inside the harness."
                    + ("" if harness.available() else " Add the harness in MANAGER → Components to run it."))
    return err, warn


def params(t: dict) -> list[dict]:
    """The task's named choices: `[{key, label, default, choices}]`."""
    out = []
    for key, p in ((t.get("bistro") or {}).get("params") or {}).items():
        p = p if isinstance(p, dict) else {"default": p}
        out.append({"key": key, "label": p.get("label") or key.replace("_", " "), "default": p.get("default", ""),
                    "choices": p.get("choices") or []})
    return out


def resolve(t: dict, args: dict | None = None) -> dict:
    """The task with its parameters substituted into the data fields. Unknown parameter values are refused."""
    args = dict(args or {})
    ctx = {}
    for p in params(t):
        v = args.pop(p["key"], p["default"])
        if p["choices"] and v not in p["choices"]:
            raise ValueError(f"`{v}` is not a choice for {p['label']} of {t['task']}.")
        ctx[p["key"]] = v
    if args:
        raise ValueError(f"{t['task']} has no setting named {', '.join(map(str, args))}.")
    r = json.loads(json.dumps(t))
    for k in DATA_FIELDS:
        if isinstance(r.get(k), str) and "{{" in r[k]:
            r[k] = _tmpl(r[k]).render(**ctx)
    r["_args"] = ctx
    return r


# ── per-row prompt assembly ────────────────────────────────────────────────────────────────────────────────────────
def choices(t: dict, doc: dict) -> list[str]:
    c = render(t["doc_to_choice"], doc)
    if isinstance(c, str):
        try:
            c = ast.literal_eval(c)
        except (ValueError, SyntaxError):
            raise ValueError(f"`doc_to_choice` of {t['task']} did not give a list.") from None
    return [_text(x) for x in c]


def gold_index(t: dict, doc: dict, ch: list[str]) -> int:
    g = render(t["doc_to_target"], doc)
    if isinstance(g, bool):
        return int(g)
    if isinstance(g, int):
        return g
    g = _text(g).strip()
    if g in ch:
        return ch.index(g)
    if g.lstrip("-").isdigit():
        return int(g)
    raise ValueError(f"The target `{g}` is not one of the choices of {t['task']}.")


def reference(t: dict, doc: dict):
    g = render(t["doc_to_target"], doc)
    return [_text(x) for x in g] if isinstance(g, list) else _text(g)


def question(t: dict, doc: dict) -> str:
    return _text(render(t["doc_to_text"], doc))


def demo(t: dict, doc: dict) -> str:
    """One worked example for few-shot prompts: the question, then its answer."""
    q = question(t, doc)
    ft = (t.get("bistro") or {}).get("fewshot_target")
    if ft:
        ans = _text(render(ft, doc))
    elif t["output_type"] == "multiple_choice":
        ch = choices(t, doc)
        ans = ch[gold_index(t, doc, ch)]
    else:
        r = reference(t, doc)
        ans = r[0] if isinstance(r, list) else r
    return q + (t["target_delimiter"] if q else "") + ans


def prompt(t: dict, doc: dict, shots: list[dict]) -> str:
    parts = [demo(t, s) for s in shots]
    parts.append(question(t, doc))
    head = (t.get("description") or "")
    return head + t["fewshot_delimiter"].join(parts)


# ── catalog and user tasks ─────────────────────────────────────────────────────────────────────────────────────────
def _files() -> list[tuple[Path, str]]:
    out = [(p, "builtin") for p in sorted(BUILTIN_DIR.glob("*.yaml"))]
    u = user_dir()
    if u.is_dir():
        out += [(p, "user") for p in sorted(u.glob("*.yaml")) if not p.name.startswith("._")]
    return out


def all_tasks() -> dict[str, dict]:
    out = {}
    for p, src in _files():
        try:
            t = load_file(p, src)
            out[t["task"]] = t   # a person's own task of the same name replaces the built-in one
        except (OSError, ValueError, yaml.YAMLError):
            continue
    return out


def get(name: str) -> dict:
    t = all_tasks().get(name)
    if not t:
        raise ValueError(f"No task named `{name}`.")
    return t


def summary(t: dict) -> dict:
    err, warn = validate(t)
    b = t.get("bistro") or {}
    return {"task": t["task"], "source": t["_source"], "output_type": t["output_type"], "scorer": b.get("scorer"),
            "dataset": t.get("dataset_path") or b.get("local_file"), "config": t.get("dataset_name"),
            "num_fewshot": t.get("num_fewshot", 0), "needs": t.get("needs") or "", "params": params(t),
            "title": (t.get("metadata") or {}).get("title") or t["task"], "info": (t.get("metadata") or {}).get("info", ""),
            "source_url": (t.get("metadata") or {}).get("source", ""), "errors": err, "warnings": warn,
            "metrics": [m.get("metric") if isinstance(m, dict) else m for m in t.get("metric_list") or []]}


def catalog() -> list[dict]:
    return [summary(t) for t in all_tasks().values()]


def save_task(task: dict | str) -> dict:
    """Validate and store a user task (a mapping or YAML text). A built-in's name is refused."""
    raw = parse(task) if isinstance(task, str) else dict(task)
    t = normalize(raw, source="user")
    err, _ = validate(t)
    if err:
        raise ValueError(" ".join(err))
    if (BUILTIN_DIR / f"{t['task']}.yaml").exists():
        raise ValueError(f"`{t['task']}` is a built-in task; save yours under another name.")
    d = user_dir()
    d.mkdir(parents=True, exist_ok=True)
    clean = {k: v for k, v in t.items() if not k.startswith("_") and (k != "needs" or v)}
    p = d / f"{t['task']}.yaml"
    p.write_text(yaml.safe_dump(clean, sort_keys=False, allow_unicode=True), encoding="utf-8")
    from .. import paths
    paths.clean_appledouble(d)
    return summary(load_file(p, "user"))


def delete_task(name: str) -> dict:
    p = user_dir() / f"{name}.yaml"
    if not NAME_OK.match(name) or not p.exists():
        raise ValueError(f"`{name}` is not one of your tasks.")
    p.unlink()
    return {"ok": True}


# ── fetching from lm-evaluation-harness ────────────────────────────────────────────────────────────────────────────
def _http(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "slm-bistro"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _tree() -> list[str]:
    """Paths of the harness's task YAML files (cached for a day)."""
    from .. import paths
    cache = paths.SETTINGS_DIR / "lm_eval_tree.json"
    try:
        c = json.loads(cache.read_text())
        if time.time() - c["t"] < 86400:
            return c["paths"]
    except (OSError, ValueError, KeyError):
        pass
    j = json.loads(_http(TREE, 60))
    ps = [e["path"] for e in j.get("tree", []) if e["path"].startswith("lm_eval/tasks/") and e["path"].endswith(".yaml")]
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({"t": time.time(), "paths": ps}))
    except OSError:
        pass
    return ps


def _local(path: Path, depth: int = 0) -> dict:
    """A task YAML of the installed harness, with its `include` chain."""
    d = parse(path.read_text(encoding="utf-8"))
    inc = d.pop("include", None)
    if inc and depth < 4:
        base = {}
        for i in (inc if isinstance(inc, list) else [inc]):
            base.update(_local(path.parent / str(i), depth + 1))
        d = {**base, **d}
    return d


def _remote(path: str, depth: int = 0) -> dict:
    d = parse(_http(RAW + path).decode("utf-8"))
    inc = d.pop("include", None)
    if inc and depth < 4:
        base = {}
        for i in (inc if isinstance(inc, list) else [inc]):
            base.update(_remote(str(Path(path).parent / str(i)).replace("\\", "/"), depth + 1))
        d = {**base, **d}
    return d


def fetch(name: str, save: bool = False) -> dict:
    """The task `name` from the lm-evaluation-harness repository, as a task dict. Tasks that use `!function` come back
    marked `needs: lm-eval` rather than failing. With `save`, a runnable task is stored among the person's own."""
    name = name.strip()
    if not NAME_OK.match(name):
        raise ValueError("Give the task's name as the harness lists it, e.g. `sciq`.")
    from . import harness
    here = harness.local_yaml(name)
    if here is not None:   # the installed harness has it: no network
        raw, p = _local(here), "lm_eval/tasks/" + str(here).split("/lm_eval/tasks/")[-1]
    else:
        ps = _tree()
        hits = [p for p in ps if Path(p).stem == name]
        hits.sort(key=lambda p: (Path(p).parent.name != name, len(p)))
        for p in hits:
            raw = _remote(p)
            if raw.get("task") == name or isinstance(raw.get("task"), str) and Path(p).stem == name:
                break
        else:
            raise ValueError(f"The harness has no task file named `{name}`.")
    if isinstance(raw.get("task"), list):
        raise ValueError(f"`{name}` is a group of tasks; fetch one of its members.")
    raw["task"] = name
    meta = dict(raw.get("metadata") or {})
    meta["source"] = f"https://github.com/{REPO}/blob/main/{p}"
    meta["info"] = meta.get("info") or "From the lm-evaluation-harness."
    raw["metadata"] = meta
    t = normalize(raw, source="fetched")
    err, warn = validate(t)
    out = {"task": {k: v for k, v in t.items() if not k.startswith("_")}, "errors": err, "warnings": warn, "path": p}
    if save and not err:
        out["saved"] = save_task(out["task"])
    return out
