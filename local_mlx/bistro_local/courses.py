"""COURSES: the local history of every working tab, and each tab's bank of dial templates.

A course is one conversation (BISTRO), training run (ATELIER) or probe (SAE, MANIFOLDS, NLA): the tab's dials and
outputs as they stood after its latest action, plus a log of the actions. Every click or submit in a course tab is
recorded into the session's active course, which is created on the first action, so nothing needs saving by hand.
Reopening a course puts its dials and outputs back.

A template is a named set of dials for one tab, without outputs. Built-in ones (Defaults, plus a few per tab) sit
beside the user's own.

Legacy JSON under courses/templates is read in place and imported once. New
history and recipe changes live in the internal SQLite state store. Explicit
exports remain JSON. Password boxes are never recorded."""
from __future__ import annotations

import dataclasses
import json
import os
import re
import secrets
import threading
import time
from pathlib import Path

from . import paths, store

COURSE_DIR = paths.ROOT / "courses"
TEMPLATE_DIR = paths.ROOT / "templates"
MAX_VALUE = 4 * 2**20          # one recorded value; bigger ones (a long log) are cut to their tail
LOG_KEEP = 400                 # action lines kept per course
NEW = "__new__"
_LOCK = threading.RLock()


# ------------------------------------------------------------------------------------------------ files
def _mkdir(d: Path) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    for p in (d, d.parent):
        try:
            os.chmod(p, 0o700)
        except OSError:
            pass
    return d


def _write(f: Path, obj) -> None:
    store.write(f, json.loads(json.dumps(obj, ensure_ascii=False, default=_default)))


def _read(f: Path) -> dict | None:
    try:
        return store.read(f, None) or None
    except Exception:
        return None


def _default(o):
    if dataclasses.is_dataclass(o) and not isinstance(o, type):
        return {k: v for k, v in dataclasses.asdict(o).items() if v is not None}
    if hasattr(o, "model_dump"):
        return o.model_dump()
    if hasattr(o, "to_dict") and hasattr(o, "columns"):      # pandas DataFrame → Gradio's Dataframe value
        return {"headers": [str(c) for c in o.columns], "data": o.astype(object).where(o.notna(), None).values.tolist()}
    if hasattr(o, "tolist"):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o).__name__)


def jsonable(v):
    """The value as JSON data, or None when it cannot be stored (an image array, a model object)."""
    try:
        s = json.dumps(v, ensure_ascii=False, default=_default)
    except Exception:
        return None
    if len(s) > MAX_VALUE:
        if isinstance(v, str):
            return "…" + v[-MAX_VALUE // 2:]
        return None
    return json.loads(s)


# ------------------------------------------------------------------------------------------------ courses
def _cfile(tab: str, cid: str) -> Path:
    return COURSE_DIR / tab / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', cid)}.json"


def new_id() -> str:
    return store.new_id()


def _documents(d):
    s = store.default_store()
    for f in d.glob('*.json') if d.is_dir() else []:
        if not f.name.startswith('.'):
            s.read_document(f)
    prefix = s.document_key(d / '_')[:-1]
    return [r['data'] for r in s.list('document') if r['legacy_key'].startswith(prefix)]


def list_courses(tab: str) -> list[dict]:
    d = COURSE_DIR / tab
    out = [c for c in _documents(d) if c and c.get('id')]
    return sorted(out, key=lambda c: c.get("updated", 0), reverse=True)


def get(tab: str, cid: str) -> dict | None:
    return _read(_cfile(tab, cid)) if cid and cid != NEW else None


def save(c: dict) -> dict:
    c["updated"] = time.time()
    with _LOCK:
        _write(_cfile(c["tab"], c["id"]), c)
    return c


def create(tab: str, title: str = "") -> dict:
    now = time.time()
    return save({"id": new_id(), "tab": tab, "title": title.strip(), "created": now, "updated": now,
                 "state": {}, "log": []})


def delete(tab: str, cid: str) -> None:
    s = store.default_store()
    path = _cfile(tab, cid)
    s.read_document(path)
    s.delete('document', s.document_key(path))


def file_of(c: dict) -> Path:
    # This function is the legacy UI's explicit download action.
    path = paths.SETTINGS_DIR / 'exports' / 'history' / (new_id() + '.json')
    store._write_export(path, store.clean(c))
    return path


def label(c: dict) -> str:
    when = time.strftime("%b %d %H:%M", time.localtime(c.get("updated") or c.get("created") or 0))
    n = len(c.get("log") or [])
    return f"{c.get('title') or 'untitled'} · {when} · {n} step{'s' * (n != 1)}"


def _first_user_text(state: dict) -> str:
    for v in state.values():
        if isinstance(v, list):
            for m in v:
                if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), str):
                    t = re.sub(r"\s+", " ", m["content"]).strip()
                    if t:
                        return t[:60] + ("…" if len(t) > 60 else "")
    return ""


# ------------------------------------------------------------------------------------------------ sessions
class Sessions:
    """Which course each browser session has open in each tab."""

    def __init__(self):
        self.active: dict[tuple[str, str], str] = {}

    def get(self, session: str, tab: str) -> str | None:
        return self.active.get((session, tab))

    def set(self, session: str, tab: str, cid: str | None) -> None:
        if cid:
            self.active[(session, tab)] = cid
        else:
            self.active.pop((session, tab), None)


SESSIONS = Sessions()
PAUSED: set[str] = set()   # browser sessions whose recording is paused (gear → history → Not this window)


def recording_on() -> bool:
    return bool(paths.settings().get("record_courses", True))


def pause(session: str, on: bool) -> None:
    (PAUSED.add if on else PAUSED.discard)(session)


def current_session() -> str:
    try:
        from gradio.context import LocalContext
        req = LocalContext.request.get(None)
        return str(getattr(req, "session_hash", "") or "local")
    except Exception:
        return "local"


def record(tab: str, session: str, action: str, values: dict) -> dict | None:
    """Fold one action's inputs and outputs into the session's course (created on the first action); nothing when
    recording is off (gear → history) or paused for this window."""
    if session in PAUSED or not recording_on():
        return None
    vals = {k: v for k, v in ((k, jsonable(v)) for k, v in values.items()) if v is not None or values[k] is None}
    if not vals:
        return None
    with _LOCK:
        c = get(tab, SESSIONS.get(session, tab) or "")
        if c is None:
            c = create(tab)
            SESSIONS.set(session, tab, c["id"])
        c["state"].update(vals)
        c["log"] = (c.get("log") or [])[-LOG_KEEP + 1:] + [{"t": time.time(), "action": action}]
        if not c.get("title"):
            c["title"] = _first_user_text(c["state"]) or f"{action} · {time.strftime('%H:%M')}"
            c["auto_title"] = True
        elif c.get("auto_title") and tab == "bistro":
            c["title"] = _first_user_text(c["state"]) or c["title"]
        return save(c)


# ------------------------------------------------------------------------------------------------ templates
BUILTIN: dict[str, dict[str, dict]] = {
    "bistro": {
        "Precise · greedy": {"Sample (do_sample)": False, "Temperature": 0.01, "Repetition Penalty": 1.0,
                             "Num Beams": 1, "Max New Tokens": 512},
        "Balanced chat": {"Sample (do_sample)": True, "Temperature": 0.7, "Top-P (Nucleus)": 0.9, "Top-K": 40,
                          "Min-P": 0.05, "Repetition Penalty": 1.05, "Max New Tokens": 1024},
        "Creative writing": {"Sample (do_sample)": True, "Temperature": 1.0, "Top-P (Nucleus)": 0.95, "Top-K": 0,
                             "Min-P": 0.08, "Repetition Penalty": 1.08, "Max New Tokens": 2048},
        "Reasoning · long": {"Sample (do_sample)": True, "Temperature": 0.6, "Top-P (Nucleus)": 0.95, "Top-K": 20,
                             "Min-P": 0.0, "Repetition Penalty": 1.0, "Max New Tokens": 8192,
                             "Reasoning / Thinking (Inference)": "on"},
        # Liquid's LFM3 settings (model card); long single answers such as a whole program in one reply.
        "Long code · one shot": {"Sample (do_sample)": True, "Temperature": 0.1, "Top-P (Nucleus)": 1.0, "Top-K": 50,
                                 "Min-P": 0.0, "Repetition Penalty": 1.1, "Max New Tokens": 65536,
                                 "Reasoning / Thinking (Inference)": "auto"},
        "Three.js scene · one shot": {"Sample (do_sample)": True, "Temperature": 0.1, "Top-P (Nucleus)": 1.0,
                                      "Top-K": 50, "Min-P": 0.0, "Repetition Penalty": 1.1, "Max New Tokens": 65536,
                                      "Reasoning / Thinking (Inference)": "on",
                                      "System Prompt": "Use only the Three.js core ES module from "
                                      "https://cdnjs.cloudflare.com/ajax/libs/three.js/0.160.0/three.module.min.js. "
                                      "Do not import addons or legacy examples/js paths; implement any camera "
                                      "controls directly inside the HTML."},
    },
    "atelier": {
        "SFT · LoRA smoke test": {"Training Method": "SFT", "LoRA Rank (r)": 8, "LoRA Alpha (α)": 16,
                                  "Max Steps": 4, "Micro-Batch Size": 1, "Gradient Accumulation": 1,
                                  "Learning Rate": 2e-4, "Max Sequence Length": 512},
        "SFT · LoRA r16 1 epoch": {"Training Method": "SFT", "LoRA Rank (r)": 16, "LoRA Alpha (α)": 32,
                                   "Max Steps": 0, "Epochs": 1, "Micro-Batch Size": 2, "Gradient Accumulation": 4,
                                   "Learning Rate": 1e-4, "Warmup Ratio": 0.03, "Max Sequence Length": 1024},
        "DPO · reference-free": {"Training Method": "DPO", "Reference-Free DPO (2x Faster CPU)": True,
                                 "DPO Beta (β)": 0.1, "Learning Rate": 5e-6, "Max Steps": 50},
    },
}
NAME_RE = re.compile(r"^[^/\\]{1,80}$")


def _tfile(tab: str, name: str) -> Path:
    return TEMPLATE_DIR / tab / (re.sub(r"[^A-Za-z0-9_.-]", "_", name) + ".json")


def list_templates(tab: str) -> list[str]:
    d = TEMPLATE_DIR / tab
    own = sorted((t['name'] for t in _documents(d) if t), key=str.lower)
    return own


def get_template(tab: str, name: str, defaults: dict) -> dict | None:
    if name == "Defaults":
        return defaults
    if name in BUILTIN.get(tab, {}):
        return BUILTIN[tab][name]
    t = _read(_tfile(tab, name))
    return t.get("values") if t else None


def save_template(tab: str, name: str, values: dict) -> None:
    name = (name or "").strip()
    if not NAME_RE.match(name) or name == "Defaults" or name in BUILTIN.get(tab, {}):
        raise ValueError("Type a new template name in the box first (built-in names are taken).")
    _write(_tfile(tab, name), {"name": name, "tab": tab, "saved": time.time(),
                               "values": {k: v for k, v in ((k, jsonable(v)) for k, v in values.items()) if v is not None}})


def delete_template(tab: str, name: str) -> bool:
    f = _tfile(tab, name)
    if _read(f):
        s = store.default_store()
        s.delete('document', s.document_key(f))
        return True
    return False
