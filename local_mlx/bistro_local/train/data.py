"""Data intake: what a dataset holds, which methods it can feed, and the rows each method receives.

`inspect()` reads a sample without downloading the dataset (the Hub's dataset viewer for repos; the first lines of a
local file), `detect()` names its data kind and the column behind each role, and `reshape()` turns any row into the
kind a method needs (conversations into prompt + answer for GRPO, pairs into labelled singles for KTO, ...).
`from_text()` turns pasted or dropped text of any common shape into rows. Stdlib only, so the host can call it.
"""
from __future__ import annotations

import csv
import io
import json
import os
import re
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

from .methods import BY_ID, DATA_KINDS

ALIASES = {
    "messages": ["messages", "conversations", "conversation", "chat", "dialog", "dialogue", "turns", "chats"],
    "prompt": ["prompt", "instruction", "question", "query", "problem", "input", "context", "user", "request"],
    "completion": ["completion", "response", "output", "answer", "solution", "target", "assistant", "reply", "chosen_response"],
    "answer": ["answer", "final_answer", "solution", "ground_truth", "reference", "gold", "target", "label_text", "expected"],
    "chosen": ["chosen", "preferred", "winner", "accepted", "positive", "response_chosen", "good"],
    "rejected": ["rejected", "dispreferred", "loser", "negative", "response_rejected", "bad"],
    "label": ["label", "kto_label", "desirable", "is_good", "good_response"],
    "text": ["text", "content", "document", "body", "passage", "article", "raw", "story", "markdown"],
    "system": ["system", "system_prompt", "sys"],
    "image": ["image", "images", "img", "picture", "photo"],
    "completions": ["completions", "steps", "reasoning_steps"],
    "labels": ["labels", "step_labels", "step_scores"],
    "state": ["state"], "questions": ["questions"], "gold": ["gold"],
    "tools": ["tools", "functions"],
}
ROLE_KEYS = {"user": "user", "human": "user", "prompter": "user", "gpt": "assistant", "assistant": "assistant",
             "bot": "assistant", "model": "assistant", "chatgpt": "assistant", "system": "system", "tool": "tool",
             "function": "tool", "ipython": "tool", "observation": "tool", "function_call": "assistant"}


# ── row helpers ────────────────────────────────────────────────────────────────────────────────────────────────────
def _turns(v):
    """A conversation in any common shape → [{"role", "content"}], or None when it is not one."""
    if isinstance(v, str):
        s = v.strip()
        if s.startswith("[") and s.endswith("]"):
            try:
                v = json.loads(s)
            except ValueError:
                return None
        else:
            return None
    if not isinstance(v, list) or not v or not all(isinstance(t, dict) for t in v):
        return None
    out = []
    for t in v:
        role = t.get("role", t.get("from", t.get("speaker", t.get("author"))))
        content = t.get("content", t.get("value", t.get("text", t.get("message"))))
        if role is None or content is None:
            return None
        role = ROLE_KEYS.get(str(role).lower(), str(role).lower())
        turn = {"role": role, "content": content if isinstance(content, (str, list)) else json.dumps(content)}
        for k in ("tool_calls", "name", "tool_call_id"):
            if k in t:
                turn[k] = t[k]
        out.append(turn)
    return out


def _text(v) -> str:
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    t = _turns(v)
    if t:
        return "\n".join(str(x["content"]) for x in t if x["role"] == "assistant") or "\n".join(str(x["content"]) for x in t)
    if isinstance(v, list):
        return "\n".join(_text(x) for x in v)
    if isinstance(v, dict):
        for k in ("content", "text", "value"):
            if k in v:
                return _text(v[k])
    return str(v)


def final_answer(text: str) -> str:
    """The checkable part of a worked answer: GSM8K's `#### x`, `\\boxed{x}`, `<answer>x</answer>`, else the text."""
    s = _text(text).strip()
    m = re.search(r"####\s*(.+?)\s*$", s)
    if m:
        return m.group(1).strip()
    m = re.search(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", s)
    if m:
        return m.group(1).strip()
    m = re.search(r"<answer>(.*?)</answer>", s, re.S)
    if m:
        return m.group(1).strip()
    return s if len(s) <= 96 else s.splitlines()[-1].strip()


def _is_bool_like(vals) -> bool:
    ok = {True, False, 0, 1, "true", "false", "True", "False", "yes", "no", "good", "bad"}
    return bool(vals) and all((v in ok) if not isinstance(v, float) else v in (0.0, 1.0) for v in vals)


def _pick(cols, role, used=()):
    low = {c.lower(): c for c in cols if c not in used}
    for a in ALIASES[role]:
        if a in low:
            return low[a]
    return None


# ── detection ──────────────────────────────────────────────────────────────────────────────────────────────────────
def detect(columns: list[str], rows: list[dict]) -> dict:
    """Name the data kind and the column behind each role. `rows` is a small sample."""
    cols = list(columns)
    first = rows[0] if rows else {}
    r = {}
    notes = []
    has = lambda role: _pick(cols, role)  # noqa: E731
    if all(c in cols for c in ("state", "questions", "gold")):
        return {"kind": "decision", "roles": {"state": "state", "questions": "questions", "gold": "gold"}, "notes": notes}
    img = has("image")
    if img:
        r = {"image": img}
        p = _pick(cols, "prompt", [img]) or _pick(cols, "messages", [img])
        c = _pick(cols, "completion", [img, p])
        r.update({k: v for k, v in (("prompt", p), ("completion", c)) if v})
        return {"kind": "vision", "roles": r, "notes": notes}
    steps, labs = has("completions"), has("labels")
    if steps and labs and isinstance(first.get(steps), list) and isinstance(first.get(labs), list):
        return {"kind": "stepwise", "roles": {"prompt": has("prompt") or "", "completions": steps, "labels": labs}, "notes": notes}
    ch, rj = has("chosen"), has("rejected")
    if ch and rj:
        r = {"chosen": ch, "rejected": rj}
        p = _pick(cols, "prompt", [ch, rj])
        if p:
            r["prompt"] = p
        else:
            notes.append("No prompt column: the prompt is the shared start of each chosen/rejected conversation.")
        s = has("system")
        if s:
            r["system"] = s
        return {"kind": "preference", "roles": r, "notes": notes}
    lab = has("label")
    comp = has("completion")
    txt = has("text")
    if lab and txt and not comp:
        return {"kind": "classification", "roles": {"text": txt, "label": lab}, "notes": notes}
    if lab and comp and _is_bool_like([x.get(lab) for x in rows]):
        return {"kind": "unpaired", "roles": {"prompt": _pick(cols, "prompt", [comp, lab]) or "", "completion": comp,
                                               "label": lab}, "notes": notes}
    msgs = has("messages")
    if msgs and _turns(first.get(msgs)) is not None:
        r = {"messages": msgs}
        t = has("tools")
        if t:
            r["tools"] = t
            notes.append("Tool definitions found: rows train tool calls.")
        return {"kind": "chat", "roles": r, "notes": notes}
    for c in cols:   # a conversation under an unexpected name (`data`, `turns_v2`, ...)
        if _turns(first.get(c)) is not None:
            notes.append(f"Conversations found in `{c}`.")
            return {"kind": "chat", "roles": {"messages": c}, "notes": notes}
    p = has("prompt")
    if p:
        r = {"prompt": p}
        if p.lower() == "instruction" and "input" in cols:
            r["input"] = "input"
            notes.append("Alpaca layout: instruction and input are joined into the prompt.")
        s = has("system")
        if s:
            r["system"] = s
        c = _pick(cols, "completion", [p, r.get("input")])
        if c:
            r["completion"] = c
            vals = [str(x.get(c, "")) for x in rows]
            short = vals and all(len(v) <= 64 for v in vals)
            if short:   # short targets read as reference answers (math, QA); both kinds stay usable
                notes.append("Short targets: usable as reference answers for reward functions.")
            return {"kind": "prompt_answer" if short else "prompt_completion", "roles": r, "notes": notes}
        return {"kind": "prompt_only", "roles": r, "notes": notes}
    t = has("text")
    if t:
        return {"kind": "text", "roles": {"text": t}, "notes": notes}
    strs = [c for c in cols if isinstance(first.get(c), str)]
    if len(strs) == 1:
        notes.append(f"Only one text column (`{strs[0]}`): treated as plain text.")
        return {"kind": "text", "roles": {"text": strs[0]}, "notes": notes}
    if len(strs) >= 2:
        notes.append(f"Guessed `{strs[0]}` → `{strs[1]}` as prompt → completion; set the columns if that is wrong.")
        return {"kind": "prompt_completion", "roles": {"prompt": strs[0], "completion": strs[1]}, "notes": notes}
    return {"kind": "", "roles": {}, "notes": notes + ["No text columns recognised."]}


# what each data kind can be turned into without inventing content
REACH = {
    "chat": ["chat", "prompt_completion", "text", "prompt_answer", "prompt_only"],
    "prompt_completion": ["prompt_completion", "chat", "text", "prompt_answer", "prompt_only"],
    "prompt_answer": ["prompt_answer", "prompt_completion", "chat", "prompt_only", "text"],
    "prompt_only": ["prompt_only"],
    "text": ["text"],
    "preference": ["preference", "unpaired", "prompt_completion", "chat", "prompt_only"],
    "unpaired": ["unpaired", "prompt_only"],
    "stepwise": ["stepwise"],
    "decision": ["decision"],
    "classification": ["classification", "text"],
    "vision": ["vision"],
}


def target_kind(method: str, kind: str) -> str | None:
    """The data kind a method trains on when fed `kind` (its first listed kind that `kind` reaches)."""
    reach = REACH.get(kind, [kind])
    for k in BY_ID[method]["data"]:
        if k in reach:
            return k
    return None


def fits(kind: str) -> dict:
    """Every method this data can feed, and whether it needs reshaping."""
    out = {}
    for mid in BY_ID:
        t = target_kind(mid, kind)
        if t:
            out[mid] = "direct" if t == kind else f"as {DATA_KINDS[t]['label'].lower()}"
    return out


# ── reshaping ──────────────────────────────────────────────────────────────────────────────────────────────────────
def _prompt_of(row, roles) -> tuple[str, str]:
    sysmsg = _text(row.get(roles["system"])) if roles.get("system") else ""
    p = _text(row.get(roles.get("prompt"))) if roles.get("prompt") else ""
    if roles.get("input") and row.get(roles["input"]):
        p = f"{p}\n\n{_text(row[roles['input']])}".strip()
    return p, sysmsg


def _split_pair(chosen, rejected):
    """Conversational pairs (HH-RLHF style): the shared turns are the prompt, the last turn is the answer."""
    tc, tr = _turns(chosen), _turns(rejected)
    if tc and tr:
        n = 0
        while n < min(len(tc), len(tr)) - 1 and tc[n] == tr[n]:
            n += 1
        prompt = tc[:n]
        return prompt, tc[n:], tr[n:]
    if isinstance(chosen, str) and isinstance(rejected, str):   # plain strings: split at the first differing line
        a, b = chosen.splitlines(keepends=True), rejected.splitlines(keepends=True)
        n = 0
        while n < min(len(a), len(b)) - 1 and a[n] == b[n]:
            n += 1
        return "".join(a[:n]), "".join(a[n:]), "".join(b[n:])
    return "", chosen, rejected


def reshape(row: dict, kind: str, roles: dict, target: str) -> list[dict]:
    """One source row → zero or more rows of `target` kind (standard column names)."""
    out = []
    if kind == "chat":
        turns = _turns(row.get(roles["messages"])) or []
        if not turns:
            return []
        tools = row.get(roles["tools"]) if roles.get("tools") else None
        if target == "chat":
            r = {"messages": turns}
            if tools:
                r["tools"] = tools if not isinstance(tools, str) else json.loads(tools) if tools.strip().startswith("[") else tools
            return [r]
        last = max((i for i, t in enumerate(turns) if t["role"] == "assistant"), default=-1)
        sysmsg = next((str(t["content"]) for t in turns if t["role"] == "system"), "")
        if target == "text":
            return [{"text": "\n\n".join(str(t["content"]) for t in turns)}]
        if last < 0:
            users = [t for t in turns if t["role"] == "user"]
            return [{"prompt": str(users[-1]["content"]), **({"system": sysmsg} if sysmsg else {})}] if users and target == "prompt_only" else []
        ctx = [t for t in turns[:last] if t["role"] != "system"]
        users = [t for t in ctx if t["role"] == "user"]
        prompt = str(users[-1]["content"]) if users else str(ctx[-1]["content"]) if ctx else ""
        ans = str(turns[last]["content"])
        base = {"system": sysmsg} if sysmsg else {}
        if len(ctx) > 1:   # earlier turns stay as turns; runners that take conversational prompts use them
            base["prompt_messages"] = turns[:last]
        if target == "prompt_completion":
            return [{"prompt": prompt, "completion": ans, **base}]
        if target == "prompt_answer":
            return [{"prompt": prompt, "answer": final_answer(ans), **base}]
        if target == "prompt_only":
            return [{"prompt": prompt, **base}]
        return []
    if kind in ("prompt_completion", "prompt_answer", "prompt_only"):
        p, sysmsg = _prompt_of(row, roles)
        c = _text(row.get(roles["completion"])) if roles.get("completion") else ""
        base = {"system": sysmsg} if sysmsg else {}
        if not p:
            return []
        if target == "prompt_completion" and c:
            return [{"prompt": p, "completion": c, **base}]
        if target == "prompt_answer" and c:
            return [{"prompt": p, "answer": final_answer(c), **base}]
        if target == "chat" and c:
            msgs = ([{"role": "system", "content": sysmsg}] if sysmsg else []) + [{"role": "user", "content": p},
                                                                                {"role": "assistant", "content": c}]
            return [{"messages": msgs}]
        if target == "text":
            return [{"text": f"{p}\n\n{c}".strip()}]
        if target == "prompt_only":
            return [{"prompt": p, **base}]
        return []
    if kind == "text":
        t = _text(row.get(roles["text"]))
        return [{"text": t}] if t.strip() and target == "text" else []
    if kind == "preference":
        ch, rj = row.get(roles["chosen"]), row.get(roles["rejected"])
        p, sysmsg = _prompt_of(row, roles) if roles.get("prompt") else ("", "")
        if not p:
            pp, ch, rj = _split_pair(ch, rj)
            p = pp if isinstance(pp, str) else "\n\n".join(str(t["content"]) for t in pp if t["role"] != "system")
            if not sysmsg and isinstance(pp, list):
                sysmsg = next((str(t["content"]) for t in pp if t["role"] == "system"), "")
        c, r = _text(ch), _text(rj)
        if not (p and c and r):
            return []
        base = {"system": sysmsg} if sysmsg else {}
        if target == "preference":
            return [{"prompt": p, "chosen": c, "rejected": r, **base}]
        if target == "unpaired":
            return [{"prompt": p, "completion": c, "label": True}, {"prompt": p, "completion": r, "label": False}]
        if target == "prompt_completion":
            return [{"prompt": p, "completion": c, **base}]
        if target == "chat":
            return [{"messages": ([{"role": "system", "content": sysmsg}] if sysmsg else []) +
                     [{"role": "user", "content": p}, {"role": "assistant", "content": c}]}]
        if target == "prompt_only":
            return [{"prompt": p, **base}]
        return []
    if kind == "unpaired":
        p, _ = _prompt_of(row, roles)
        lab = row.get(roles["label"])
        good = lab in (True, 1, 1.0) or str(lab).lower() in ("true", "yes", "good", "1")
        if target == "unpaired":
            return [{"prompt": p, "completion": _text(row.get(roles["completion"])), "label": bool(good)}]
        if target == "prompt_only" and p:
            return [{"prompt": p}]
        return []
    if kind == "stepwise" and target == "stepwise":
        steps = [str(s) for s in (row.get(roles["completions"]) or [])]
        labs = [bool(x) if not isinstance(x, (int, float)) else x > 0 for x in (row.get(roles["labels"]) or [])]
        p = _text(row.get(roles["prompt"])) if roles.get("prompt") else ""
        return [{"prompt": p, "completions": steps, "labels": labs}] if steps and len(steps) == len(labs) else []
    if kind == target:
        return [dict(row)]
    return out


# ── sampling a source without downloading it ──────────────────────────────────────────────────────────────────────
VIEWER = "https://datasets-server.huggingface.co"
DATA_EXT = {".jsonl", ".json", ".csv", ".tsv", ".parquet", ".txt", ".md", ".arrow"}


class FactsUnavailable(ValueError):
    """A fact reader's recoverable failure, safe for the page and child IPC."""
    def __init__(self, message, action="Check the dataset, model and preparation settings, then choose Re-read."):
        self.action = action
        super().__init__(message)

    def payload(self):
        return {"error": str(self), "action": self.action}


def _get(url, token=None, timeout=15):
    req = urllib.request.Request(url, headers={"User-Agent": "slm-bistro", **({"Authorization": f"Bearer {token}"} if token else {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as exc:
        action = "Check the Hub dataset id, subset and split; sign in if it is private, or choose a local dataset file. Then choose Re-read."
        message = {404: "The dataset preview service could not find this dataset or split (404).",
                   401: "The dataset preview service needs permission to read this dataset (401).",
                   403: "The dataset preview service refused access to this dataset (403).",
                   429: "The dataset preview service is busy (429)."}.get(exc.code, "The dataset preview service is unavailable.")
        if exc.code == 429 or exc.code >= 500:
            action = "Wait a little, then choose Re-read, or choose a local dataset file."
        raise FactsUnavailable(message, action) from None
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        raise FactsUnavailable("The dataset preview service could not be reached or read.",
                               "Check your connection, then choose Re-read, or choose a local dataset file.") from None


def _clip(v, n=600):
    if isinstance(v, str):
        return v if len(v) <= n else v[:n] + "…"
    if isinstance(v, list):
        return [_clip(x, n) for x in v[:12]]
    if isinstance(v, dict):
        if v.get("src") and v.get("height"):   # viewer image cell
            return {"image": v["src"]}
        return {k: _clip(x, n) for k, x in list(v.items())[:24]}
    return v


def _hub(repo, subset, split, token, n):
    q = urllib.parse.quote
    info = {"source": "hub", "repo": repo}
    try:
        sp = _get(f"{VIEWER}/splits?dataset={q(repo)}", token).get("splits", [])
    except FactsUnavailable as e:
        return {**info, **e.payload()}
    configs = list(dict.fromkeys(s["config"] for s in sp))
    cfg = subset if subset in configs else (configs[0] if configs else "")
    splits = [s["split"] for s in sp if s["config"] == cfg]
    use = split if split in splits else (splits[0] if splits else split)
    info.update(configs=configs, config=cfg, splits=splits, split=use)
    try:
        fr = _get(f"{VIEWER}/first-rows?dataset={q(repo)}&config={q(cfg)}&split={q(use)}", token, timeout=25)
        info["columns"] = [f["name"] for f in fr.get("features", [])]
        info["rows"] = [x["row"] for x in fr.get("rows", [])[:max(n, 24)]]
    except FactsUnavailable as e:
        info.update(e.payload())
        info["columns"], info["rows"] = [], []
    try:
        sz = _get(f"{VIEWER}/size?dataset={q(repo)}", token)
        for s in sz.get("size", {}).get("splits", []):
            if s.get("config") == cfg and s.get("split") == use:
                info["num_rows"] = s.get("num_rows")
    except Exception:
        pass
    return info


def _read_local(p: Path, n: int):
    ext = p.suffix.lower()
    rows = []
    if ext == ".jsonl":
        with p.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.strip():
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        continue
                if len(rows) >= n:
                    break
    elif ext == ".json":
        if p.stat().st_size > 64 << 20:
            return _subprocess_rows(p, n)
        obj = json.loads(p.read_text(encoding="utf-8", errors="replace"))
        if isinstance(obj, dict):
            obj = next((v for v in obj.values() if isinstance(v, list)), [obj])
        rows = [x if isinstance(x, dict) else {"text": _text(x)} for x in obj[:n]]
    elif ext in (".csv", ".tsv"):
        with p.open(encoding="utf-8", errors="replace", newline="") as f:
            for i, r in enumerate(csv.DictReader(f, delimiter="\t" if ext == ".tsv" else ",")):
                rows.append(r)
                if i + 1 >= n:
                    break
    elif ext in (".txt", ".md"):
        text = p.read_text(encoding="utf-8", errors="replace")[:4 << 20]
        rows = from_text(text)["rows"][:n]
    else:
        return _subprocess_rows(p, n)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    return cols, rows


_ROWS = r"""
import json, sys
from datasets import load_dataset, load_from_disk
p, n = sys.argv[1], int(sys.argv[2])
import os
if os.path.isdir(p) and (os.path.exists(os.path.join(p, "dataset_info.json")) or os.path.exists(os.path.join(p, "state.json")) or os.path.exists(os.path.join(p, "dataset_dict.json"))):
    ds = load_from_disk(p)
    if hasattr(ds, "keys"):
        ds = ds[list(ds.keys())[0]]
else:
    ext = p.rsplit(".", 1)[-1]
    kind = {"jsonl": "json", "tsv": "csv"}.get(ext, ext)
    ds = load_dataset(kind, data_files=p, split="train", **({"delimiter": "\t"} if ext == "tsv" else {}))
rows = [ds[i] for i in range(min(n, len(ds)))]
print(json.dumps({"columns": ds.column_names, "rows": rows, "num_rows": len(ds)}, default=str))
"""


def _subprocess_rows(p: Path, n: int):
    r = subprocess.run([sys.executable, "-c", _ROWS, str(p), str(n)], capture_output=True, text=True, timeout=120,
                       env=dict(os.environ, HF_DATASETS_OFFLINE="1"))
    out = json.loads(r.stdout.strip().splitlines()[-1]) if r.stdout.strip() else None
    if not out:
        raise ValueError((r.stderr.strip().splitlines() or ["could not read"])[-1])
    return out["columns"], out["rows"]


def local_files(p: Path) -> list[Path]:
    if p.is_file():
        return [p]
    pref = [p / f for f in ("train.jsonl", "train.json", "train.parquet", "train.csv", "data.jsonl")]
    hit = [f for f in pref if f.is_file()]
    if hit:
        return hit
    return sorted(f for f in p.rglob("*") if f.suffix.lower() in DATA_EXT and f.is_file() and not f.name.startswith("._"))[:64]


def inspect(source: str, subset: str = "", split: str = "train", token: str | None = None, n: int = 8,
            columns: dict | None = None) -> dict:
    """A sample of the source, its kind, its role → column map, and the methods it can feed."""
    source = (source or "").strip()
    if not source:
        return {"error": "No dataset yet"}
    p = Path(os.path.expanduser(source))
    if p.exists():
        files = local_files(p)
        info = {"source": "local", "path": str(p), "files": [str(f) for f in files[:8]], "file_count": len(files)}
        is_saved = p.is_dir() and any((p / f).exists() for f in ("dataset_info.json", "state.json", "dataset_dict.json"))
        try:
            cols, rows = _subprocess_rows(p, max(n, 24)) if is_saved else _read_local(files[0], max(n, 24)) if files else ([], [])
        except Exception as e:
            return {**info, "error": f"Could not read {p.name}: {e}"}
        info.update(columns=cols, rows=rows)
    elif re.fullmatch(r"[\w.-]+/[\w.-]+", source):
        info = _hub(source, subset, split, token or os.environ.get("HF_TOKEN"), n)
        if not info.get("columns"):
            return info
    else:
        return {"error": f"`{source}` is neither a folder or file here nor a Hub dataset id (org/name)."}
    d = detect(info["columns"], info["rows"])
    if columns:   # the person's column choices win over detection
        d["roles"].update({k: v for k, v in columns.items() if v})
    info.update(kind=d["kind"], roles=d["roles"], notes=d["notes"], fits=fits(d["kind"]) if d["kind"] else {},
                kind_label=DATA_KINDS.get(d["kind"], {}).get("label", "unrecognised"))
    info["rows"] = [_clip(r) for r in info["rows"][:n]]
    return info


def preview(info: dict, method: str, n: int = 4) -> list[dict]:
    """What the method will actually see for the first rows."""
    kind, roles = info.get("kind"), info.get("roles") or {}
    t = target_kind(method, kind) if kind else None
    if not t:
        return []
    out = []
    for r in info.get("rows", []):
        out.extend(reshape(r, kind, roles, t))
        if len(out) >= n:
            break
    return out[:n]


# ── any text → rows ────────────────────────────────────────────────────────────────────────────────────────────────
_PAIR = re.compile(r"^\s*(?:\*\*)?(user|human|q|question|prompt|instruction|assistant|ai|bot|a|answer|response|"
                   r"system|gpt|model)(?:\*\*)?\s*[:：]\s?(.*)$", re.I)
_ROLE = {"user": "user", "human": "user", "q": "user", "question": "user", "prompt": "user", "instruction": "user",
         "assistant": "assistant", "ai": "assistant", "bot": "assistant", "a": "assistant", "answer": "assistant",
         "response": "assistant", "gpt": "assistant", "model": "assistant", "system": "system"}


def from_text(text: str) -> dict:
    """Pasted or dropped text of a common shape → rows, with the shape it was read as."""
    s = text.strip()
    if not s:
        return {"shape": "empty", "rows": []}
    lines = s.splitlines()
    # JSON Lines / one JSON document
    if all(l.strip().startswith("{") for l in lines if l.strip()):
        rows = []
        for l in lines:
            try:
                rows.append(json.loads(l))
            except ValueError:
                rows = []
                break
        if rows:
            return {"shape": "JSON lines", "rows": rows}
    if s[0] in "[{":
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                obj = next((v for v in obj.values() if isinstance(v, list)), [obj])
            if isinstance(obj, list):
                if obj and _turns(obj) is not None:
                    return {"shape": "one conversation", "rows": [{"messages": _turns(obj)}]}
                return {"shape": "JSON", "rows": [x if isinstance(x, dict) else {"text": _text(x)} for x in obj]}
        except ValueError:
            pass
    # Markdown table
    if lines[0].strip().startswith("|") and len(lines) > 2 and re.match(r"^\s*\|?\s*:?-{2,}", lines[1]):
        head = [c.strip() for c in lines[0].strip().strip("|").split("|")]
        rows = [dict(zip(head, (c.strip() for c in l.strip().strip("|").split("|")))) for l in lines[2:] if l.strip().startswith("|")]
        return {"shape": "Markdown table", "rows": rows}
    # Alpaca blocks
    if re.search(r"^#{2,4}\s*(Instruction|Response)\s*:?", s, re.M | re.I):
        rows = []
        for blk in re.split(r"\n(?=#{2,4}\s*Instruction)", s, flags=re.I):
            ins = re.search(r"#{2,4}\s*Instruction\s*:?\s*(.*?)(?=\n#{2,4}\s|\Z)", blk, re.S | re.I)
            inp = re.search(r"#{2,4}\s*Input\s*:?\s*(.*?)(?=\n#{2,4}\s|\Z)", blk, re.S | re.I)
            res = re.search(r"#{2,4}\s*Response\s*:?\s*(.*?)(?=\n#{2,4}\s|\Z)", blk, re.S | re.I)
            if ins and res:
                rows.append({"instruction": ins.group(1).strip(), "input": inp.group(1).strip() if inp else "",
                             "output": res.group(1).strip()})
        if rows:
            return {"shape": "Alpaca blocks", "rows": rows}
    # Transcripts: User:/Assistant:, Q:/A:; a blank line between exchanges starts a new conversation
    if sum(bool(_PAIR.match(l)) for l in lines) >= 2:
        convs, cur, turn = [], [], None
        for l in lines + [""]:
            m = _PAIR.match(l)
            if m:
                turn = {"role": _ROLE[m.group(1).lower()], "content": m.group(2)}
                cur.append(turn)
            elif not l.strip():
                if cur and cur[-1]["role"] == "assistant":
                    convs.append(cur)
                    cur, turn = [], None
            elif turn is not None:
                turn["content"] += "\n" + l
        if cur and any(t["role"] == "assistant" for t in cur):
            convs.append(cur)
        rows = [{"messages": [{**t, "content": t["content"].strip()} for t in c]} for c in convs]
        if rows:
            return {"shape": "transcripts", "rows": rows}
    # CSV / TSV with a header
    sniff = "\t" if lines[0].count("\t") >= 1 else "," if lines[0].count(",") >= 1 else None
    if sniff and len(lines) > 1 and lines[1].count(sniff) == lines[0].count(sniff):
        rows = list(csv.DictReader(io.StringIO(s), delimiter=sniff))
        if rows and all(len(r) == len(rows[0]) for r in rows):
            return {"shape": "TSV" if sniff == "\t" else "CSV", "rows": rows}
    # documents separated by blank lines (or one per line when there are no blank lines)
    docs = [d.strip() for d in re.split(r"\n\s*\n", s) if d.strip()]
    if len(docs) == 1 and len(lines) > 3:
        docs = [l.strip() for l in lines if l.strip()]
    return {"shape": "documents", "rows": [{"text": d} for d in docs]}


def save_rows(rows: list[dict], name: str, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^\w.-]+", "-", name or "pasted").strip("-") or "pasted"
    p = folder / f"{stem}.jsonl"
    i = 2
    while p.exists():
        p = folder / f"{stem}-{i}.jsonl"
        i += 1
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return p
