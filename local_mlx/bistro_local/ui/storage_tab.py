"""◉ STORED: every download and artifact on the internal and external disks, with deletion (plan, then
confirm) and moves of Hub repos between caches; root folder and budgets."""
from __future__ import annotations

from ..lean import registry as gr

from bistro.ui.common import ctl, out, split, sub

from .. import HAS_MLX, paths, storage

HINTS = {
    "◉ STORED": "Everything downloaded or produced: Hub models, datasets and spaces in every Hub cache found, the datasets and xet caches, MLX conversions, KV files, streamed blocks, adapters and exports.",
    "Select Items": "Tick items, then Plan Deletion to see what will be freed; Confirm Delete runs it.",
    "Move Selected Hub Repos To": "Copy the selected Hub repos into another Hub cache, verify sizes, then delete the source.",
    "Root Folder": "Where downloads, conversions, adapters and exports go. Saved; applies on the next launch.",
    "Root Budget (GB)": "Real allocated bytes allowed under the root (counts the exFAT 128 KB-per-file tax). 0 = none.",
    "Fast Budget (GB)": "Real bytes allowed in the internal fast folder (KV cold tier, streamed block copies).",
}

GB = 1 << 30
COLS = ["kind", "name", "size GB", "real GB", "last used", "location", "note", "path"]
_STATE: dict = {"items": [], "plan": None}


def _mlx_current():
    if not HAS_MLX:
        return None
    import sys
    module = sys.modules.get('bistro_local.mlx_engine')
    return module.MLX.current if module else None


def _real(it: storage.Item) -> float:
    return (it.real if it.real >= 0 else paths.real_bytes(it.path)) / GB


def _label(it: storage.Item) -> str:
    return f"{it.kind} · {it.name} · {it.size / GB:.2f} GB · {it.location} · {it.path}"


def refresh(filter_txt: str = ""):
    from ..progress import operation
    with operation('Scan storage roots',paths.ROOT):items = storage.scan()
    f = (filter_txt or "").lower().strip()
    if f:
        items = [i for i in items if f in i.name.lower() or f in i.kind or f in i.location.lower()]
    items.sort(key=lambda i: -i.size)
    _STATE["items"], _STATE["plan"] = items, None
    rows = [[i.kind, i.name, round(i.size / GB, 3), round(_real(i), 3), storage.fmt_age(i.last_used), i.location, i.note,
             i.path] for i in items]
    tot = sum(i.size for i in items) / GB
    summ = (f"{len(items)} items · {tot:.2f} GB apparent · root {paths.ROOT} ({paths.ROOT_NOTE}) · "
            f"root real {paths.usage('root') / GB:.2f} GB / budget {paths.budget('root') or '∞'} · "
            f"fast {paths.FAST} real {paths.usage('fast') / GB:.2f} GB / budget {paths.budget('fast') or '∞'}")
    return rows, gr.update(choices=[_label(i) for i in items], value=[]), summ, gr.update(interactive=False)


def _selected(labels):
    by = {_label(i): i for i in _STATE["items"]}
    return [by[l] for l in labels or [] if l in by]


def plan(labels):
    its = _selected(labels)
    if not its:
        return "select items first", gr.update(interactive=False)
    cur = _mlx_current()
    if cur is not None and any(cur.repo_id == i.name or cur.path.startswith(i.path) for i in its):
        return f"✗ {cur.repo_id} is loaded in MLX: unload it first", gr.update(interactive=False)
    from .. import statefiles
    runtime=statefiles.read(paths.SETTINGS_DIR/'runtime-state.json');live=runtime.get('repo','')
    protected={live,*runtime.get('protected_paths',[])}-{''}
    if any(i.name in protected or i.path in protected for i in its):
        return f'{live} is active; unload the shared model before deleting its files',gr.update(interactive=False)
    n, lines = storage.plan_delete(its)
    _STATE["plan"] = its
    return f"Will free {n / GB:.3f} GB (apparent):\n" + "\n".join(lines), gr.update(interactive=True)


def confirm(filter_txt):
    its = _STATE.get("plan") or []
    if not its:
        rows, cg, summ, btn = refresh(filter_txt)
        return "nothing planned", rows, cg, summ, btn
    import shutil
    vols = {paths.volume_of(i.path) for i in its}
    before = {v: shutil.disk_usage("/System/Volumes/Data" if v == "/" else v).free for v in vols}
    freed, log = storage.delete(its)
    after = {v: shutil.disk_usage("/System/Volumes/Data" if v == "/" else v).free for v in vols}
    gained = sum(after[v] - before[v] for v in vols)
    msg = "\n".join(log) + (f"\nplanned {freed / GB:.3f} GB · disk free grew by {gained / GB:.3f} GB "
                            "(internal disk: Time Machine local snapshots can hold freed space until macOS drops them)")
    rows, cg, summ, btn = refresh(filter_txt)
    return msg, rows, cg, summ, btn


def move(labels, target):
    its = [i for i in _selected(labels) if i.kind in ("model", "dataset", "space")]
    if not its or not target:
        yield "select Hub repos and a target cache"
        return
    for it in its:
        lines = []
        yield f"moving {it.name}…"
        res = storage.move_repo(it, target, progress=lines.append)
        yield res


def build_storage_tab(embedded=False) -> None:
    with (gr.Accordion("Storage · files and downloads", open=True) if embedded else gr.Tab("◉ STORED")):
        with split():
            with ctl():
                sub("catalogue")
                flt = gr.Textbox(label="Filter", placeholder="name, kind or volume")
                scan_btn = gr.Button("Scan Disks", variant="primary")
                sel = gr.CheckboxGroup(choices=[], label="Select Items")
                with gr.Row():
                    plan_btn = gr.Button("Plan Deletion", variant="secondary")
                    conf_btn = gr.Button("Confirm Delete", variant="stop", interactive=False)
                with gr.Row():
                    target = gr.Dropdown(choices=[str(c) for c in paths.hub_caches()], label="Move Selected Hub Repos To",
                                         allow_custom_value=True, scale=3)
                    move_btn = gr.Button("Move", variant="secondary", scale=1)
                msg = gr.Textbox(label="Storage Log", interactive=False, lines=6, elem_classes=["nx-status"])
            with out():
                summ = gr.Textbox(label="Summary", interactive=False, lines=2, elem_classes=["nx-status"])
                table = gr.Dataframe(headers=COLS, datatype=["str", "str", "number", "number", "str", "str", "str", "str"],
                                     interactive=False, wrap=False, max_height=620,
                                     column_widths=["80px", "260px", "80px", "80px", "90px", "100px", "180px", "520px"])
        # other disks are read only when asked: a first read of an external drive waits on a macOS consent dialog
        scan_btn.click(refresh, flt, [table, sel, summ, conf_btn], api_name="storage_scan").then(
            lambda: gr.update(choices=[str(c) for c in storage.find_hub_caches()]), None, target, api_name=False)
        plan_btn.click(plan, sel, [msg, conf_btn], api_name="storage_plan")
        conf_btn.click(confirm, flt, [msg, table, sel, summ, conf_btn], api_name="storage_delete")
        move_btn.click(move, [sel, target], msg, api_name="storage_move")
