"""The COURSE · TEMPLATE strip at the top of each working tab (see `bistro_local.courses`).

`mount(demo, tabs)` runs once every tab is built: it lists each tab's restorable components, wraps the tab's click
and submit handlers so their inputs and outputs are recorded into the session's course, and puts the strip at the
top of the tab."""
from __future__ import annotations

import functools
import inspect
import re
from pathlib import Path

from ..lean import registry as gr
from ..lean.registry import LocalContext

from .. import courses as C
from .. import paths

DIALS = (gr.Slider, gr.Number, gr.Dropdown, gr.Radio, gr.Checkbox, gr.CheckboxGroup, gr.Textbox, gr.Code, gr.ColorPicker)
OUTS = (gr.Chatbot, gr.HTML, gr.Markdown, gr.JSON, gr.Dataframe, gr.HighlightedText, gr.Label)
MEDIA = (gr.Image, gr.Audio, gr.Video, gr.File, gr.Gallery, gr.Plot, gr.MultimodalTextbox, gr.Model3D)
SPECIAL = (gr.Request, gr.Progress, gr.EventData)
HINTS = {
    "COURSE": "A course is this tab's history: one conversation, training run or probe. Every action is saved into the "
              "open course on this computer (the root folder's courses/). Pick one to reopen it; + starts a new one, "
              "✎ renames, ↓ ↑ export and import.",
    "TEMPLATE": "Named sets of this tab's dials. Pick one to apply it; ✓ saves the current dials under a new name.",
}
TIPS = {"nx-cb-new": "start a new course", "nx-cb-ren": "rename this course", "nx-cb-exp": "export this course (JSON)", "nx-cb-imp": "import a course",
        "nx-cb-del": "delete this course", "nx-cb-tsave": "save the current dials as a template",
        "nx-cb-tdel": "delete this template"}
_MISSING = object()


def _tab_of(comp, tab_ids: dict[int, str]) -> str | None:
    c = comp
    while c is not None:
        if id(c) in tab_ids:
            return tab_ids[id(c)]
        c = getattr(c, "parent", None)
    return None


class Bank:
    """One tab's restorable components with stable keys (label, numbered when a label repeats)."""

    def __init__(self, tab: str, comps: list, typed: set[int] = frozenset()):
        self.tab, self.comps, self.keys, self.kind = tab, [], {}, {}
        seen: dict[str, int] = {}
        for c in comps:
            kind = self._kind(c)
            if kind == "dial" and c._id in typed:   # a message box: part of the course, not of a template
                kind = "out"
            if kind is None:
                continue
            base = str(getattr(c, "label", "") or "") or f"{type(c).__name__}"
            n = seen[base] = seen.get(base, 0) + 1
            key = base if n == 1 else f"{base}#{n}"
            self.comps.append(c)
            self.keys[c._id] = key
            self.kind[c._id] = kind
        self.defaults = {self.keys[c._id]: C.jsonable(getattr(c, "value", None)) for c in self.dials}

    @staticmethod
    def _kind(c) -> str | None:
        if isinstance(c, gr.State):
            return "state"
        if isinstance(c, MEDIA) or "nx-cb" in " ".join(getattr(c, "elem_classes", None) or []):
            return None
        if isinstance(c, gr.Textbox) and (getattr(c, "type", None) == "password"):
            return None
        if isinstance(c, DIALS) and getattr(c, "interactive", None) is not False:
            return "dial"
        if isinstance(c, DIALS + OUTS):
            return "out"
        return None

    @property
    def dials(self):
        return [c for c in self.comps if self.kind[c._id] == "dial"]

    def values(self, comps, vals) -> dict:
        return {self.keys[c._id]: v for c, v in zip(comps, vals) if c._id in self.keys}

    def restore(self, state: dict, comps=None) -> list:
        """One output per component: its saved value, or no change."""
        out = []
        for c in comps or self.comps:
            v = state.get(self.keys[c._id], _MISSING)
            out.append(gr.update() if v is _MISSING else _restore_value(c, v))
        return out

    def initial(self) -> list:
        """Outputs and states back to their build-time values; dials stay as they are (a new course keeps them)."""
        return [gr.update() if self.kind[c._id] == "dial" else _restore_value(c, C.jsonable(getattr(c, "value", None)))
                for c in self.comps]


def _choice_values(c) -> list:
    return [x[1] if isinstance(x, (tuple, list)) else x for x in (getattr(c, "choices", None) or [])]


def _restore_value(c, v):
    if isinstance(c, gr.State):
        return v
    if isinstance(c, (gr.Dropdown, gr.Radio)) and not getattr(c, "allow_custom_value", False):
        opts = _choice_values(c)
        vs = v if isinstance(v, list) else [v]
        fixed = []
        for x in vs:
            if x in opts or x is None:
                fixed.append(x)
                continue
            near = [o for o in opts if isinstance(o, str) and isinstance(x, str) and o.lower().startswith(x.lower())]
            if not near:
                return gr.update()
            fixed.append(near[0])
        v = fixed if isinstance(v, list) else fixed[0]
    if isinstance(c, gr.Chatbot) and isinstance(v, list):
        v = [m for m in v if not (isinstance(m, dict) and isinstance(m.get("content"), dict)
                                  and m["content"].get("path") and not Path(str(m["content"]["path"])).exists())]
    return gr.update(value=v)


# ------------------------------------------------------------------------------------------------ recording
def _session() -> str:
    r = LocalContext.request.get(None)
    return getattr(r, "session_hash", None) or "local"


def _unwrap(v):
    if isinstance(v, dict) and v.get("__type__") == "update":
        return v.get("value", _MISSING)
    return v


def _record(bank: Bank, bf, args, result, name: str):
    vals = {}
    plain = [a for a in args if not isinstance(a, SPECIAL)]
    if len(plain) == len(bf.inputs or []):
        vals.update(bank.values(bf.inputs, plain))
    outs = list(bf.outputs or [])
    if result is not None and outs:
        if isinstance(result, dict) and any(hasattr(k, "_id") for k in result):
            pairs = [(k, v) for k, v in result.items() if hasattr(k, "_id")]
        else:
            res = result if (len(outs) > 1 and isinstance(result, (tuple, list))) else [result]
            pairs = list(zip(outs, res))
        for comp, v in pairs:
            v = _unwrap(v)
            if v is not _MISSING and comp._id in bank.keys:
                vals[bank.keys[comp._id]] = v
    try:
        from .. import projects
        projects.capture(bank.tab,name,vals)
    except Exception as e:   # a history write never breaks the action itself
        from bistro.telemetry import log_space
        log_space("COURSE", f"could not record {bank.tab}/{name}: {type(e).__name__}: {e}")


def _wrap(fn, bank: Bank, bf):
    name = (bf.api_name if isinstance(bf.api_name, str) else None) or getattr(fn, "__name__", "action")
    name = re.sub(r"\s\d+$", "", name.strip("_").replace("_", " "))
    if inspect.isasyncgenfunction(fn):
        @functools.wraps(fn)
        async def run(*a, **k):
            last = None
            async for x in fn(*a, **k):
                last = x
                yield x
            _record(bank, bf, a, last, name)
    elif inspect.isgeneratorfunction(fn):
        @functools.wraps(fn)
        def run(*a, **k):
            last = None
            for x in fn(*a, **k):
                last = x
                yield x
            _record(bank, bf, a, last, name)
    elif inspect.iscoroutinefunction(fn):
        @functools.wraps(fn)
        async def run(*a, **k):
            r = await fn(*a, **k)
            _record(bank, bf, a, r, name)
            return r
    else:
        @functools.wraps(fn)
        def run(*a, **k):
            r = fn(*a, **k)
            _record(bank, bf, a, r, name)
            return r
    return run


def _hook(demo: gr.Blocks, banks: dict[str, Bank], tab_ids: dict[int, str]) -> int:
    """Wrap every click / submit handler of a course tab, and the handlers chained after them with `.then`."""
    fns = list(demo.fns.values())
    picked: dict[int, str] = {}
    for i, bf in enumerate(fns):
        if bf.fn is None or getattr(bf.fn, "_nx_course", False) or bf.inputs_as_dict:
            continue
        tab = None
        for tid, ev in bf.targets or []:
            blk = demo.blocks.get(tid)
            if ev in ("click", "submit") and blk is not None:
                tab = _tab_of(blk, tab_ids) or tab
        if tab is None and bf.trigger_after is not None:
            tab = picked.get(bf.trigger_after)
        if tab in banks:
            picked[getattr(bf, "_id", i)] = tab
    for bf in fns:
        tab = picked.get(getattr(bf, "_id", None))
        if tab:
            bf.fn = _wrap(bf.fn, banks[tab], bf)
    return len(picked)


# ------------------------------------------------------------------------------------------------ the strip
def _course_choices(tab: str) -> list[tuple[str, str]]:
    return [("＋ new course", C.NEW)] + [(C.label(c), c["id"]) for c in C.list_courses(tab)]


def _tpl_choices(tab: str) -> list[str]:
    return ["Defaults", *C.BUILTIN.get(tab, {}), *C.list_templates(tab)]


def _course(fn):
    fn._nx_course = True
    return fn


def build_strip(bank: Bank):
    tab = bank.tab
    with gr.Row(elem_classes=["nx-course", "nx-cb"], equal_height=True) as row:
        gr.HTML('<span class="nx-cb-lab nx-hint" data-nxk="COURSE">course</span>', elem_classes=["nx-cb", "nx-cb-labw"],
                padding=False)
        dd = gr.Dropdown(_course_choices(tab), value=C.NEW, show_label=False, container=False,
                         scale=5, min_width=160, elem_classes=["nx-cb", "nx-cb-course"], interactive=True)
        new_b = gr.Button("+", size="sm", min_width=0, scale=0, elem_classes=["nx-cb", "nx-cb-btn", "nx-cb-new"])
        ren_b = gr.Button("✎", size="sm", min_width=0, scale=0, elem_classes=["nx-cb", "nx-cb-btn", "nx-cb-ren"])
        exp_b = gr.Button("↓", size="sm", min_width=0, scale=0, elem_classes=["nx-cb", "nx-cb-btn", "nx-cb-exp"])
        imp_b = gr.UploadButton("↑", file_types=[".json"], size="sm", min_width=0, scale=0,
                                elem_classes=["nx-cb", "nx-cb-btn", "nx-cb-imp"])
        del_b = gr.Button("×", size="sm", min_width=0, scale=0, elem_classes=["nx-cb", "nx-cb-btn", "nx-cb-del"])
        gr.HTML('<span class="nx-cb-lab nx-hint" data-nxk="TEMPLATE">template</span>',
                elem_classes=["nx-cb", "nx-cb-labw"], padding=False)
        tdd = gr.Dropdown(_tpl_choices(tab), value=None, show_label=False, container=False,
                          scale=3, min_width=140, elem_classes=["nx-cb", "nx-cb-tpl"], interactive=True)
        tsave = gr.Button("✓", size="sm", min_width=0, scale=0, elem_classes=["nx-cb", "nx-cb-btn", "nx-cb-tsave"])
        tdel = gr.Button("×", size="sm", min_width=0, scale=0, elem_classes=["nx-cb", "nx-cb-btn", "nx-cb-tdel"])
        name = gr.Textbox(show_label=False, container=False, visible=False, scale=3, min_width=160, max_lines=1,
                          elem_classes=["nx-cb", "nx-cb-name"])
        mode = gr.State("")
        dl = gr.DownloadButton("export", visible=True, elem_classes=["nx-cb", "nx-cb-dl", f"nx-cb-dl-{tab}"])
    comps, dials = bank.comps, bank.dials

    def _dd(cid):
        return gr.update(choices=_course_choices(tab), value=cid or C.NEW)

    def _snapshot(session, vals):
        cid = C.SESSIONS.get(session, tab)
        c = C.get(tab, cid or "")
        if c is not None:
            c["state"].update({k: v for k, v in ((k, C.jsonable(v)) for k, v in bank.values(comps, vals).items())
                               if v is not None})
            C.save(c)
        return c

    @_course
    def pick(value, *vals):
        s = _session()
        if value in (None, ""):
            return [gr.update()] + [gr.update()] * len(comps)
        if value == C.NEW:
            _snapshot(s, vals)
            C.SESSIONS.set(s, tab, None)
            return [_dd(None)] + bank.initial()
        c = C.get(tab, value)
        if c is None:
            return [_dd(C.SESSIONS.get(s, tab))] + [gr.update()] * len(comps)
        if C.SESSIONS.get(s, tab) != c["id"]:
            _snapshot(s, vals)
        C.SESSIONS.set(s, tab, c["id"])
        return [_dd(c["id"])] + bank.restore(c.get("state") or {})

    @_course
    def new(*vals):
        _snapshot(_session(), vals)
        C.SESSIONS.set(_session(), tab, None)
        return [_dd(None)] + bank.initial()

    @_course
    def remove():
        cid = C.SESSIONS.get(_session(), tab)
        if not cid:
            gr.Info("No course is open in this tab.")
            return [_dd(None)] + [gr.update()] * len(comps)
        C.delete(tab, cid)
        C.SESSIONS.set(_session(), tab, None)
        gr.Info("Course deleted.")
        return [_dd(None)] + bank.initial()

    @_course
    def export(*vals):
        c = _snapshot(_session(), vals)
        if c is None:
            raise gr.Error("Nothing to export yet: this tab has no open course.")
        return gr.update(value=str(C.file_of(c)))

    @_course
    def import_(f):
        try:
            c = __import__("json").loads(Path(f if isinstance(f, str) else f.name).read_text())
            assert isinstance(c.get("state"), dict)
        except Exception:
            raise gr.Error("That file is not an exported course.") from None
        if c.get("tab") not in (None, tab):
            raise gr.Error(f"That course belongs to the {str(c.get('tab')).upper()} tab.")
        c.update(id=C.new_id(), tab=tab, title=(c.get("title") or "imported") + " (imported)")
        C.save(c)
        C.SESSIONS.set(_session(), tab, c["id"])
        return [_dd(c["id"])] + bank.restore(c["state"])

    @_course
    def tpl_pick(name):
        vals = C.get_template(tab, name, bank.defaults) if name else None
        if vals is None:
            return [gr.update()] * len(dials)
        by_label = {}
        for c in dials:   # built-in templates name dials by label; saved ones by key
            by_label.setdefault(str(getattr(c, "label", "") or ""), c)
        state = dict(vals)
        for k, v in vals.items():
            c = by_label.get(k)
            if c is not None:
                state[bank.keys[c._id]] = v
        return bank.restore(state, dials)

    @_course
    def ask(what):
        if what == "rename":
            cur = C.get(tab, C.SESSIONS.get(_session(), tab) or "")
            return gr.update(visible=True, value=(cur or {}).get("title", ""),
                             placeholder="name this course, then ⏎"), what
        return gr.update(visible=True, value="", placeholder="name for these dials as a template, then ⏎"), what

    @_course
    def named(text, what, *vals):
        text = (text or "").strip()
        hide = gr.update(visible=False, value="")
        if not text:
            return hide, gr.update(), gr.update()
        if what == "rename":
            s = _session()
            cur = C.get(tab, C.SESSIONS.get(s, tab) or "")
            if cur is None:
                cur = C.create(tab, text)
                C.SESSIONS.set(s, tab, cur["id"])
            else:
                cur.update(title=text[:120], auto_title=False)
                C.save(cur)
            return hide, _dd(cur["id"]), gr.update()
        try:
            C.save_template(tab, text, bank.values(dials, vals))
        except ValueError as e:
            raise gr.Error(str(e)) from None
        gr.Info(f"Template “{text}” saved.")
        return hide, gr.update(), gr.update(choices=_tpl_choices(tab), value=text)

    @_course
    def tpl_delete(name):
        if not C.delete_template(tab, name or ""):
            raise gr.Error("Only your own templates can be deleted.")
        return gr.update(choices=_tpl_choices(tab), value=None)

    dd.input(pick, [dd, *comps], [dd, *comps], api_name=False, show_progress="hidden")
    new_b.click(new, comps, [dd, *comps], api_name=False, show_progress="hidden")
    del_b.click(remove, None, [dd, *comps], api_name=False, show_progress="hidden")
    exp_b.click(export, comps, dl, api_name=False, show_progress="hidden").then(
        None, None, None, js=f"() => {{ const a = document.querySelector('.nx-cb-dl-{tab} a, .nx-cb-dl-{tab}');"
                             f" if (a) a.click(); }}")
    imp_b.upload(import_, imp_b, [dd, *comps], api_name=False, show_progress="hidden")
    tdd.input(tpl_pick, tdd, dials, api_name=False, show_progress="hidden")
    ren_b.click(lambda: ask("rename"), None, [name, mode], api_name=False, show_progress="hidden", queue=False)
    tsave.click(lambda: ask("template"), None, [name, mode], api_name=False, show_progress="hidden", queue=False)
    name.submit(named, [name, mode, *dials], [name, dd, tdd], api_name=False, show_progress="hidden")
    tdel.click(tpl_delete, tdd, tdd, api_name=False, show_progress="hidden")
    row.nx_dd = dd
    return row


def _follow(tabs: list[str], dds: list) -> None:
    """A course created by an action (the first message of a chat) shows up in its strip within a few seconds. Only a
    changed strip gets an update: refreshing an open dropdown's choices would filter them down to the shown label."""
    seen = gr.State({})

    @_course
    def tick(last):
        s, out, last = _session(), [], dict(last or {})
        for tab in tabs:
            c = C.get(tab, C.SESSIONS.get(s, tab) or "")
            sig = f"{c['id']}:{c.get('title')}:{len(c.get('log') or [])}" if c else ""
            if sig == last.get(tab, ""):
                out.append(gr.update())
                continue
            last[tab] = sig
            out.append(gr.update(choices=_course_choices(tab), value=c["id"] if c else C.NEW))
        return [*out, last]

    gr.Timer(3.0).tick(tick, seen, [*dds, seen], api_name=False, show_progress="hidden", queue=False)


def mount(demo: gr.Blocks, tabs: dict[str, gr.Tab]) -> dict[str, Bank]:
    tab_ids = {id(t): k for k, t in tabs.items()}
    per: dict[str, list] = {k: [] for k in tabs}
    for blk in demo.blocks.values():
        k = _tab_of(blk, tab_ids)
        if k is not None and isinstance(blk, gr.components.Component):
            per[k].append(blk)
    typed = {tid for bf in demo.fns.values() for tid, ev in (bf.targets or []) if ev == "submit"}
    banks, rows = {}, []
    for k, t in tabs.items():
        bank = banks[k] = Bank(k, sorted(per[k], key=lambda c: c._id), typed)
        parent = t.parent
        with t:
            row = build_strip(bank)
        t.parent = parent
        t.children.remove(row)
        t.children.insert(0, row)
        rows.append(row)
    _follow(list(banks), [r.nx_dd for r in rows])
    n = _hook(demo, banks, tab_ids)
    from bistro.telemetry import log_space
    log_space("COURSE", f"courses on {', '.join(tabs)} · {n} actions recorded · {paths.ROOT / 'courses'}")
    return banks
