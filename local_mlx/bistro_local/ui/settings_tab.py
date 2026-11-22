"""◉ PREFS: compute devices, runtimes, every output folder, and library updates. Sign-ins and keys are the masthead's
popovers (`chrome`)."""
from __future__ import annotations

from html import escape as _h

from ..lean import registry as gr

from bistro.ui.common import ctl, out, split, sub

from .. import HAS_MLX, attention, headroom, llama_local, native, paths, updater
from ..dual import GPU_MODE, TORCH_CPU, TORCH_CUDA

from ..runtime_updates import local_policy
local_policy()


DEVICES = (["cuda" if GPU_MODE == TORCH_CUDA else "mps"] if GPU_MODE != TORCH_CPU else []) + ["cpu"]


def _compute(train_dev, tools_dev, threads, preflight):
    from bistro import trainer
    paths.save_settings(train_device=train_dev, torch_device=tools_dev, torch_threads=int(threads or 0),
                        preflight=preflight)
    trainer.TRAIN_DEVICE = train_dev
    return (f"saved · ATELIER trains on {train_dev} · interpretability tools under MLX backends use {tools_dev} · "
            f"oversize loads: {preflight}")


def _folders(root, rb, fb, fast, *vals):
    folders = {k: v.strip() for k, v in zip(paths.FOLDERS, vals) if (v or "").strip()}
    # owner, 2026-11-19: the one storage rule is how much space to keep free on the library's disk
    paths.save_settings(root=root, keep_free_gb=max(0.0, float(rb if rb not in (None, "") else 10)), folders=folders)
    return "saved · folder changes apply after a restart"


def _runtimes() -> list[list[str]]:
    from .module_settings import runtime_rows
    return [[r['runtime'], r['version'], r['device'], r['use']] for r in runtime_rows()]


def _table(rows: list[tuple[str, str, str]]) -> str:
    """Label · value · dim note rows in the MONITOR tab's style; wraps in a narrow column, unlike a Dataframe."""
    tr = "".join(f'<tr><td>{_h(a)}</td><td style="overflow-wrap:anywhere">{_h(b)}<br><span class="nx-dim">{_h(c)}</span>'
                 '</td></tr>' for a, b, c in rows)
    return f'<table class="nx-kv">{tr}</table>'



def _runtimes_html() -> str:
    return _table([(r[0], f"{r[1]} · {r[2]}", r[3]) for r in _runtimes()])


def _builds_html() -> str:
    rows = llama_local.status()
    if not rows:
        return _table([("llama.cpp", "no llama-server found", "Install / Update fetches the official macOS build")])
    return _table([(f"{'● ' if r[0] else ''}{r[1]}", r[2] + (" · in use" if r[0] else ""), r[3]) for r in rows])


def _llama_check():
    try:
        tag, _url, size = llama_local.latest_release()
        c = llama_local.choose()
        cur = f"b{c['build']}" if c else "none"
        msg = (f"newest official build {tag} ({size / 2**20:.1f} MB) · in use {cur}"
               + (" · up to date" if cur == tag else " · Install fetches it"))
    except Exception as e:
        msg = f"could not reach GitHub ({type(e).__name__})"
    return msg, _builds_html()


def _llama_install():
    lines: list[str] = []
    try:
        lines.append(llama_local.install(progress=lines.append))
    except Exception as e:
        lines.append(f"✗ {type(e).__name__}: {str(e)[:300]}")
    return "\n".join(lines), _builds_html(), _runtimes_html()


def _llama_pin(folder):
    paths.save_settings(llamacpp_bin=(folder or "").strip() or None)
    return "llama-server: " + ((folder or "").strip() or "newest build found"), _builds_html(), _runtimes_html()


def _libs():
    rows = updater.table()
    avail = [r[0] for r in rows if r[3].startswith("update available")]
    return rows, gr.CheckboxGroup(choices=[r[0] for r in rows], value=avail)


def _native_check():
    try:
        values = native.WORKER.call("versions")
        return "\n".join(f"{name}: {value}" for name, value in values.items()), _runtimes_html()
    finally:
        if native.current() is None:
            native.WORKER.close()


def _native_update(folder):
    from ..lean.build_runtime import build
    from collections import deque
    lines = deque(maxlen=120)
    for line in build(latest=True, work=folder):
        lines.append(line)
        yield "\n".join(lines)


def _native_save(python, folder):
    native.unload()
    paths.save_settings(native_python=None, layer_work=folder.strip() or None)
    return "Runtime workspace saved; every worker uses the application environment", _runtimes_html()


def build_settings_tab(demo: gr.Blocks, embedded=False) -> None:
    s = paths.settings()
    with (gr.Accordion("Compute · runtimes · folders · updates", open=False) if embedded else gr.Tab("◉ PREFS")):
        with split():
            with ctl():
                sub("runtimes")
                rt = gr.HTML(_runtimes_html())
                llb = gr.HTML(_builds_html())
                pin = gr.Textbox(label="llama-server Folder", value=str(s.get("llamacpp_bin") or ""),
                                 placeholder="blank = the newest build found",
                                 info="pin one build, e.g. /opt/homebrew/bin")
                with gr.Row():
                    ll_chk = gr.Button("Check llama.cpp", variant="secondary")
                    ll_inst = gr.Button("Install / Update llama.cpp", variant="secondary")
                    ll_pin = gr.Button("Pin Folder", variant="secondary")
                ll_log = gr.Textbox(label="llama.cpp", interactive=False, lines=2, elem_classes=["nx-status"])
                with gr.Accordion("Multimodal Runtime", open=False):
                    nt_python = gr.Textbox(value=native.python(), label="Python environment", interactive=False,
                                          info="The page, training and multimedia workers share this environment")
                    nt_work = gr.Textbox(value=str(s.get("layer_work") or ""), label="Runtime Build Workspace",
                                        info="Working folder used when preparing an independent runtime update")
                    with gr.Row():
                        nt_save = gr.Button("Save Multimodal Runtime")
                        nt_check = gr.Button("Check Multimodal Runtime")
                        nt_update = gr.Button("Build / Update Multimodal Runtime")
                    nt_log = gr.Textbox(label="Multimodal Runtime Log", interactive=False, lines=6)
                sub("compute")
                train_dev = gr.Radio(DEVICES, value=s.get("train_device", DEVICES[0]), label="ATELIER Training Device",
                                     info="torch trainers; ATELIER → MLX Fast Path trains on MLX")
                tools_dev = gr.Radio(DEVICES, value=s.get("torch_device", "cpu"), label="Torch Device Under MLX Backends",
                                     info="SAE, MANIFOLDS, NLA and steering need torch hooks; the other backends name "
                                          "their own device")
                threads = gr.Number(value=int(s.get("torch_threads", 0) or 0), precision=0,
                                    label="CPU Threads (0 = one per performance core)")
                preflight = gr.Radio(headroom.MODES, value=headroom.mode(), label="Oversize Loads",
                                     info="a model larger than free memory: fit streams MLX blocks or caches experts, "
                                          "sends torch to disk offload and lets llama.cpp fit its GPU layers; as set "
                                          "loads it as the settings say")
                with gr.Row():
                    comp_btn = gr.Button("Save Compute", variant="secondary")
                    forget_btn = gr.Button("Forget Attention Measurements", variant="secondary")
            with out():
                log = gr.Markdown("", elem_classes=["nx-pop-md"])
                sub("folders")
                vols = [str(paths.INTERNAL_ROOT)] + [f"{v}/bistro_local" for v in paths.external_volumes()]
                root = gr.Dropdown(vols, value=str(paths.ROOT), allow_custom_value=True, label="Root Folder",
                                   info="every folder below defaults to a subfolder of this one")
                with gr.Row():
                    rb = gr.Number(value=paths.keep_free(), label="Keep Free (GB)", minimum=0,
                                   info="downloads, conversions and saves stop before free space on the library's disk "
                                        "would fall below this")
                    fb = gr.Number(value=0, visible=False)
                fast = gr.Textbox(value=str(paths.FAST), visible=False)
                saved = s.get("folders") or {}
                boxes = [gr.Textbox(value=saved.get(k, ""), label=label, placeholder=str(paths.ROOT / k))
                         for k, label in paths.FOLDERS.items()]
                fold_btn = gr.Button("Save Folders", variant="secondary")
                sub("libraries")
                libs = gr.Dataframe(headers=["package", "installed", "latest", "status", "role"], interactive=False,
                                    wrap=False, max_height=420)
                pick = gr.CheckboxGroup(choices=[p for p, _ in updater.PACKAGES], label="Packages")
                with gr.Row():
                    chk_btn = gr.Button("Check for Updates", variant="secondary")
                    plan_btn = gr.Button("Preview Changes", variant="secondary")
                    upd_btn = gr.Button("Update", variant="primary")
                    rst_btn = gr.Button("Restart App", variant="stop")
                rollback_btn = gr.Button("Roll Back Library Update", variant="secondary")
                ulog = gr.Textbox(label="Installer", interactive=False, lines=10, elem_classes=["nx-status"])
        ll_chk.click(_llama_check, None, [ll_log, llb], api_name="settings_llama_check")
        ll_inst.click(_llama_install, None, [ll_log, llb, rt], api_name="settings_llama_install")
        ll_pin.click(_llama_pin, pin, [ll_log, llb, rt], api_name=False)
        nt_save.click(_native_save, [nt_python, nt_work], [nt_log, rt], api_name="settings_native_save")
        nt_check.click(_native_check, None, [nt_log, rt], api_name="settings_native_check")
        nt_update.click(_native_update, nt_work, nt_log, api_name="settings_native_update")
        comp_btn.click(_compute, [train_dev, tools_dev, threads, preflight], log, api_name="settings_compute")
        forget_btn.click(lambda: (attention._cache_file().unlink(missing_ok=True), "attention will be measured again "
                                  "on the next load of each model")[1], None, log, api_name=False)
        fold_btn.click(_folders, [root, rb, fb, fast, *boxes], log, api_name="settings_folders")
        chk_btn.click(_libs, None, [libs, pick], api_name="settings_libraries")
        plan_btn.click(updater.plan, pick, ulog, api_name=False)
        upd_btn.click(updater.upgrade, pick, ulog, api_name=False)
        rst_btn.click(updater.restart, None, None, api_name="settings_restart")
        from ..runtime_updates import rollback
        rollback_btn.click(rollback, None, ulog, api_name="settings_runtime_rollback")
