"""Local files in every field that takes a repo id: a 📁 inside the field opens the macOS open panel (the path is used
where it is, nothing is copied); the BISTRO model menu lists the library of local models (`imports.menu`), a status
line says what a path holds and where it will run, and a Base Model or Config Source field appears only when the
weights lack a config or tokenizer, or an adapter's base is unknown."""
from __future__ import annotations

import re
from collections import OrderedDict

from ..lean import registry as gr

from bistro import config as BC

from .. import IS_MAC, paths
from .. import imports as IM

HINTS = {
    "Base Model or Config Source": "What the chosen weights lack: a Hub repo or a folder whose `config.json` and "
                                   "tokenizer they share (usually the model they were trained from), or the base model "
                                   "of an adapter. Saved with the path in the model library.",
}

MODEL_FIELDS = ("Custom Repo · Local Path", "Custom Hub Repo ID")
DONOR = "Base Model or Config Source"
# label pattern → panel mode (any = files and folders)
TARGETS = [
    (r"^Custom (Hub )?Repo", "any"), (r"Adapter( \(| Source|s\b)|^Primary Adapter|^Secondary Adapter", "any"),
    (r"^GGUF File", "file"), (r"Dataset ID", "any"), (r"^Resume from Checkpoint", "folder"),
    (r"^SAE Repo or Local Folder", "folder"), (r"^" + DONOR, "any"), (r"^Convert to MLX", "folder"),
    (r"^Base Model Repo|^Model Repo \(Manifolds|^Subject Model Repo|^Comparison Model Repo|^Oracle Base Model", "any"),
    (r"^llama-server Folder|^Fast Folder", "folder"),
] + [(r"^" + re.escape(lab) + r"$", "folder") for lab in paths.FOLDERS.values()]

CURATED: "OrderedDict[str, str]" = OrderedDict()
MENUS: list = []


def _patch(comp, **props):
    for k, v in props.items():
        setattr(comp, k, v)
        comp.constructor_args[k] = v


def sync_menu() -> list:
    """The model menus' choices: the library first (newest use first), then the curated list; also what
    `resolve_repo_id` maps labels to."""
    lib = IM.menu()
    BC.MODEL_NAMES.clear()
    BC.MODEL_NAMES.update(OrderedDict(list(lib.items()) + list(CURATED.items())))
    choices = [(k, k) for k in BC.MODEL_NAMES]
    for m in MENUS:
        _patch(m, choices=choices)
    return choices


def _mode_for(label: str) -> str | None:
    for pat, mode in TARGETS:
        if re.search(pat, label or ""):
            return mode
    return None


def _insert_after(anchor, build):
    """Build a component in `anchor`'s layout parent and place it right after `anchor`."""
    parent = anchor.parent
    grand = parent.parent
    with parent:
        comp = build()
    parent.children.remove(comp)
    parent.children.insert(parent.children.index(anchor) + 1, comp)
    parent.parent = grand
    return comp


def _status_for(raw: str) -> str:
    f = IM.inspect(raw)
    line = f.line()
    d = IM.donor_for(f.path)
    if d:
        line += f" · source {d}"
        if f.needs:
            line = line.replace(" · needs " + " + ".join(f.needs) + ": name a source in Base Model or Config Source", "")
    return line


def _donor_update(raw: str):
    if not IM.looks_local(raw):
        return gr.update(visible=False, value="")
    f = IM.inspect(raw)
    d = IM.donor_for(f.path)
    show = bool(f.needs or d or (f.kind == "adapter"))
    if f.kind == "adapter":
        lab, ph = "Base Model or Config Source", f"base model for this adapter (its own: {f.base or 'unknown'})"
    else:
        lab, ph = DONOR, "Hub repo or folder with the config and tokenizer these weights share"
    return gr.update(visible=show, value=d, label=lab, placeholder=ph)


def mount(demo: gr.Blocks, bw, menus: list) -> None:
    """Library menu, status line and Base Model or Config Source field on BISTRO; a 📁 in every path field."""
    from ..dual import _plain_resolve
    CURATED.clear()
    CURATED.update((k, v) for k, v in BC.MODEL_NAMES.items() if not k.startswith("📁"))
    MENUS[:] = menus
    _patch(bw.custom_repo, label=MODEL_FIELDS[0],
           placeholder="owner/model, or a file / folder on this computer")
    sync_menu()

    donor = _insert_after(bw.custom_repo, lambda: gr.Textbox(
        label=DONOR, visible=False, lines=1, placeholder="Hub repo or folder with the config and tokenizer"))
    bw.donor = donor

    # the BISTRO selection line names what a local path holds
    for bf in demo.fns.values():
        fn = getattr(bf, "fn", None)
        if getattr(fn, "__name__", "") == "on_selection_changed" and not getattr(fn, "_nx_local", False):
            def wrapped(m, c, dt, qt, _fn=fn):
                out = _fn(m, c, dt, qt)
                raw = _plain_resolve(m, c)
                if IM.looks_local(raw):
                    try:
                        out = out + "\n" + _status_for(raw)
                    except Exception as e:
                        out = out + f"\n📁 could not read {raw}: {type(e).__name__}"
                return out
            wrapped._nx_local = True
            bf.fn = wrapped

    def on_pick_model(m, c):
        return _donor_update(_plain_resolve(m, c))

    for comp in (bw.model_choice, bw.custom_repo):
        comp.change(on_pick_model, [bw.model_choice, bw.custom_repo], donor, queue=False, api_name=False,
                    show_progress="hidden")

    def on_donor(m, c, d):
        raw = _plain_resolve(m, c)
        if not IM.looks_local(raw):
            return gr.update()
        try:
            IM.set_donor(raw, d)
        except ValueError as e:
            gr.Warning(str(e))
            return gr.update()
        return f"Selected: {raw}\n{_status_for(raw)}"

    donor.submit(on_donor, [bw.model_choice, bw.custom_repo, donor], bw.model_status, api_name=False)
    donor.blur(on_donor, [bw.model_choice, bw.custom_repo, donor], bw.model_status, api_name=False)

    if IS_MAC:
        _mount_pickers(demo, menus)


def _mount_pickers(demo: gr.Blocks, menus: list) -> None:
    targets = []
    for blk in list(demo.blocks.values()):
        dd = isinstance(blk, gr.Dropdown) and getattr(blk, "allow_custom_value", False) and not blk.multiselect
        if not (isinstance(blk, gr.Textbox) or dd) or getattr(blk, "type", "text") == "password":
            continue
        if blk.interactive is False:
            continue
        mode = _mode_for(str(blk.label or ""))
        if mode:
            targets.append((blk, mode))
    with gr.Row(elem_classes=["nx-pk-row"]):
        for tb, mode in targets:
            eid = tb.elem_id or f"nx-pk-{tb._id}"
            extra = ["nx-pickable"] + (["nx-pickable-dd"] if isinstance(tb, gr.Dropdown) else [])
            _patch(tb, elem_id=eid, elem_classes=list(tb.elem_classes or []) + extra)
            go = gr.Button("pick", elem_id=f"{eid}-go", elem_classes=["nx-pk-go"])
            is_model = str(tb.label or "").startswith(MODEL_FIELDS)
            label = str(tb.label or "")

            def run(cur, _mode=mode, _label=label, _model=is_model):
                p = IM.pick(_mode, f"Choose {_label.lower()}", cur or "")
                if not p:
                    return (gr.update(),) * (1 + (len(menus) if _model else 0))
                if not _model:
                    return p
                e = IM.remember(p, source="picked")
                if e is None:
                    gr.Warning(IM.inspect(p).line())
                ch = sync_menu()
                return (p, *[gr.update(choices=ch) for _ in menus])

            run._nx_course = True
            go.click(run, tb, [tb, *menus] if is_model else tb, api_name=False, concurrency_limit=1,
                     concurrency_id="nx-pick", show_progress="hidden")


CSS = """
.nx-pk-row { display: none !important; }
.nx-pickable { position: relative; }
.nx-pickable textarea, .nx-pickable input[type=text] { padding-right: 34px !important; }
.nx-pickable-dd input { padding-right: 26px !important; }
.nx-pk-ico { all: unset; position: absolute; right: 7px; bottom: 7px; width: 22px; height: 22px; cursor: pointer;
  color: var(--nx-sepia); display: flex; align-items: center; justify-content: center; z-index: 5; }
.nx-pk-ico:hover { color: var(--nx-gilt); }
.nx-pickable-dd .nx-pk-ico { right: 30px; bottom: auto; top: 50%; transform: translateY(-50%); }
.nx-pk-ico svg { width: 17px; height: 17px; }
.nx-pk-ico.busy { color: var(--nx-teal); animation: nx-pk-pulse 1s ease-in-out infinite; }
@keyframes nx-pk-pulse { 50% { opacity: .35; } }
"""

JS = r"""
(function () {
  var ICON = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round">' +
    '<path d="M3 6.5A1.5 1.5 0 0 1 4.5 5h4.2l2 2.2h8.8A1.5 1.5 0 0 1 21 8.7v9.8a1.5 1.5 0 0 1-1.5 1.5h-15A1.5 1.5 0 0 1 3 18.5z"/>' +
    '<path d="M12 10.5v6m-3-3h6"/></svg>';
  function arm() {
    document.querySelectorAll(".nx-pickable").forEach(function (box) {
      if (box.querySelector(".nx-pk-ico")) return;
      var field = box.querySelector("textarea, input[type=text], input:not([type])");
      var go = document.getElementById(box.id + "-go");
      if (!field || !go) return;
      var b = document.createElement("button");
      b.type = "button"; b.className = "nx-pk-ico"; b.innerHTML = ICON;
      b.setAttribute("data-tip", "choose on this computer · used in place, nothing is copied");
      b.setAttribute("aria-label", "choose a file or folder on this computer");
      b.addEventListener("click", function (e) {
        e.preventDefault(); e.stopPropagation();
        b.classList.add("busy"); setTimeout(function () { b.classList.remove("busy"); }, 4000);
        var g = document.getElementById(box.id + "-go");   // Gradio may have re-rendered it since
        if (g) g.click();
      });
      (field.parentElement || box).style.position = "relative";
      (field.parentElement || box).appendChild(b);
    });
  }
  setInterval(arm, 900);
  // a file dropped outside an upload area must not navigate the app away from itself
  ["dragover", "drop"].forEach(function (ev) {
    window.addEventListener(ev, function (e) {
      if (e.defaultPrevented || !e.dataTransfer || [].indexOf.call(e.dataTransfer.types || [], "Files") < 0) return;
      e.preventDefault();
      if (ev === "drop") {
        var t = e.target.closest && e.target.closest(".nx-pickable");
        var g = t && document.getElementById(t.id + "-go");
        if (g) g.click();   // a path field: open the panel there (a browser never sees a dropped file's path)
      }
    });
  });
})();
"""
