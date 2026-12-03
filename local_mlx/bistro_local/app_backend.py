"""Small LM Bistro, local edition: every tab of the Space build (BISTRO, ATELIER, SAE, MANIFOLDS, NLA with steering,
QwenScope and the activation oracle) on this machine, plus MLX panels and the MONITOR and STORAGE tabs.
Run `slm-bistro` (or `python -m bistro_local.app`)."""
from __future__ import annotations

import functools
import inspect
import os
import platform
import sys
import threading
import time
from collections import OrderedDict

import bistro_local  # noqa: F401  (paths and caches first)
from bistro_local import HAS_MLX, IS_MAC, paths

from .lean import registry as gr
gr.install()   # shared Space builders use the compatibility vocabulary
import bistro  # noqa: F401  (thread env + torchvision guard before torch)
import torch

from bistro import config as BC
from bistro.ui import glossary as G

from bistro_local import account, attention, import_hooks, llama_local, macmon, remote, serve, skills
from bistro_local import tools as TL
from bistro_local.ui import chrome, course_bar, discovery_tab, extensions_tab, guided_panel, llama_panel, pickers, retrieval_panel, server_tab, settings_tab, storage_tab, tools_panel
from bistro_local.ui import frame, workspace_ui, course_ui

_TABS = [workspace_ui,storage_tab, llama_panel, server_tab, tools_panel, chrome, course_bar, pickers, extensions_tab, discovery_tab, guided_panel, retrieval_panel]
if IS_MAC:
    from bistro_local.ui import monitor_tab
    _TABS.append(monitor_tab)
if HAS_MLX:
    from bistro_local.ui import mlx_atelier, mlx_panel
    _TABS += [mlx_panel, mlx_atelier]
for _m in _TABS:
    G.HINTS.update(_m.HINTS)
G.HINTS.update({
    "Custom Repo · Local Path": "A Hugging Face Hub id (`owner/model`, `repo::subfolder`), a folder or file on this Mac "
                                "(model folder, weights, GGUF, LoRA adapter: the 📁 picks one, nothing is copied), or a "
                                "remote model (`openrouter:vendor/model`, `openai:…`, `anthropic:…`, `ollama:…`). It "
                                "overrides the menu.",
    "Hub Dataset ID or Local Path": "A Hub dataset id, or a local data file (.jsonl, .json, .csv, .tsv, .parquet, .txt) "
                                    "or folder (data files, or a `save_to_disk` folder), used in place.",
    "Execution Backend": ("`MLX (auto → torch)`: Apple-GPU MLX when mlx-lm supports the repo, a GGUF on llama.cpp, "
                          "else torch on the GPU. " if HAS_MLX else "") +
                         "`llama.cpp`: GGUF files as they are (K-quants, I-quants), all layers on the GPU. " +
                         "`torch · MPS` / `torch · CUDA` move the model to the GPU; `torch · CPU` keeps it in RAM; "
                         "offload and pipeline modes are torch's.",
})

from bistro.ui import theme as T  # noqa: E402

T.HEAD = (T._head() + "<script>" + T.MAP_JS + "</script>\n<script>"
          + chrome.JS.replace("%TIPS%", __import__("json").dumps(course_bar.TIPS)) + "</script>\n<script>"
          + pickers.JS + "</script>\n")
T.HEAD += '<script>' + frame.JS + '</script>'

from bistro.sources import sources_html  # noqa: E402
from bistro.telemetry import log_space  # noqa: E402
from bistro.ui import advisor as AD  # noqa: E402
from bistro.ui import bistro_tab as BTAB  # noqa: E402
from bistro.ui.common import _filter_kw, html_block  # noqa: E402
from bistro.ui.manifold_tab import build_manifold_tab  # noqa: E402
from bistro.ui.nla_tab import build_nla_tab  # noqa: E402
from bistro.ui.sae_tab import build_sae_tab  # noqa: E402
from bistro.ui.trainer_tab import build_trainer_tab  # noqa: E402

from bistro_local import cpu_quant  # noqa: E402
from bistro_local.dual import DEFAULT_MODE, DUAL, GPU_MODE, LOAD_MODES, torch_stream_response  # noqa: E402
from bistro_local.sources_local import LOCAL_SOURCES  # noqa: E402
from bistro_local import interp_compat  # noqa: E402

interp_compat.install()

if HAS_MLX:
    from bistro_local import mlx_chat
    from bistro_local.mlx_engine import MLX_QUANTS

VERSION = "2.1 · local"
CSS = T.css() + chrome.CSS + pickers.CSS + frame.CSS
CPU_QUANTS: list[str] = []   # torch-CPU schemes this machine adds (cpu_quant.install)

LOCAL_MODELS = OrderedDict([
    ("Qwen3 0.6B · MLX 4bit", "mlx-community/Qwen3-0.6B-4bit"),
    ("Qwen3 1.7B · MLX 4bit", "mlx-community/Qwen3-1.7B-4bit"),
    ("Qwen3.5 0.8B · MLX 4bit", "mlx-community/Qwen3.5-0.8B-4bit"),
    ("Qwen3.5 2B · MLX 4bit", "mlx-community/Qwen3.5-2B-4bit"),
    ("Qwen2.5 0.5B Instruct · MLX 4bit", "mlx-community/Qwen2.5-0.5B-Instruct-4bit"),
    ("Llama 3.2 1B Instruct · MLX 4bit", "mlx-community/Llama-3.2-1B-Instruct-4bit"),
    ("Gemma 3 270m it · MLX 4bit", "mlx-community/gemma-3-270m-it-4bit"),
    ("Gemma 3 1B it · MLX 4bit", "mlx-community/gemma-3-1b-it-4bit"),
    ("LFM2.5 1.2B Instruct · MLX 4bit", "mlx-community/LFM2.5-1.2B-Instruct-4bit"),
    ("Granite 4.0 H 350m · MLX 4bit", "mlx-community/granite-4.0-h-350m-4bit"),
])
DEFAULT_LOCAL = "Qwen3 0.6B · MLX 4bit" if HAS_MLX else "Baguettotron 600m"


def _size_b(name: str, repo: str) -> float:
    """Parameter count in billions read from a menu name or repo id (`1.7B`, `600m`, `135M`); 0 when unknown."""
    import re
    for text in (name, repo):
        m = re.search(r"(\d+(?:\.\d+)?)\s*([BbMmKk])(?![a-zA-Z])", text.replace("-", " "))
        if m:
            return float(m.group(1)) * {"b": 1.0, "m": 1e-3, "k": 1e-6}[m.group(2).lower()]
    return 0.0


def _big_first(models: OrderedDict) -> OrderedDict:
    """Models of 1B parameters and more lead the menu, largest first; the rest keep their curated order."""
    big = sorted((k for k, v in models.items() if _size_b(k, v) >= 1.0), key=lambda k: -_size_b(k, models[k]))
    return OrderedDict([(k, models[k]) for k in big] + [(k, v) for k, v in models.items() if k not in big])


def _patch_runtime():
    """Route the BISTRO tab through the runtime facade (MLX and/or the torch GPU move) and, on macOS, give every
    module the Mac telemetry; elsewhere Bistro's own cgroup / psutil bar stays."""
    from .chat_display import install as install_media_display
    install_media_display()
    from . import workspace
    workspace_ui.badge = workspace.menu_badge
    workspace_ui.poll_values = workspace.menu_poll
    workspace_ui.install_advisor()
    if HAS_MLX:
        merged = OrderedDict(list(LOCAL_MODELS.items()) + [(k, v) for k, v in BC.MODEL_NAMES.items() if k not in LOCAL_MODELS])
    else:
        merged = OrderedDict(BC.MODEL_NAMES)
    BC.MODEL_NAMES.clear()
    BC.MODEL_NAMES.update(_big_first(merged))
    from .ui.bistro_controls import install_prompt_history
    install_prompt_history()
    names = ['Default Assistant', 'Poet', 'Raw (No System Prompt)', 'Stepwise Reasoner', 'SML Sommelier']
    if list(BC.SYSTEM_PRESETS) != names:
        prompts = [BC.SYSTEM_PRESETS[k] for k in ["Default Concise Assistant", "Avant-Garde Poet & Lyricist", "Raw / Base Completion (No System Prompt)", "Step-by-Step Analytical Reasoner", "Bistro Sommelier of Small Models"]]
        BC.SYSTEM_PRESETS.clear()
        BC.SYSTEM_PRESETS.update(zip(names, prompts))
    from .ui.module_settings import capture_capabilities, apply_runtime_settings
    capture_capabilities()
    apply_runtime_settings()
    BTAB.ENGINE = DUAL
    from bistro import chat as _bchat
    _bchat.PROMPT_HOOK, _bchat.RAW_PROMPT_HOOK = TL.prompt_hook, TL.raw_prompt_hook
    if TL.display_filter not in _bchat.DISPLAY_FILTERS:
        _bchat.DISPLAY_FILTERS.append(TL.display_filter)
    from .ui.bistro_controls import context_stream
    BTAB.stream_response = TL.with_tools(context_stream(mlx_chat.stream_response if HAS_MLX else torch_stream_response, _chat_bundle), _chat_bundle)
    threads = int(paths.settings().get("torch_threads", 0) or (macmon.N_P if IS_MAC and macmon.N_P else BC.CPU_THREADS))
    for name, mod in list(sys.modules.items()):
        if not (name == "bistro" or name.startswith("bistro.")) or mod is None:
            continue
        if IS_MAC:
            if getattr(mod, "format_telemetry_html", None) is not None:
                mod.format_telemetry_html = macmon.telemetry_html
            if getattr(mod, "ram_telemetry", None) is not None:
                mod.ram_telemetry = macmon.ram_telemetry
        if isinstance(getattr(mod, "CPU_THREADS", None), int):
            mod.CPU_THREADS = threads
    torch.set_num_threads(threads)
    _patch_folders()
    from bistro import trainer
    trainer.TRAIN_DEVICE = paths.settings().get("train_device", settings_tab.DEVICES[0])
    attention.install()
    import_hooks.install()
    account.apply()
    skills.install_tools()
    paths.install_download_cleaner()
    from .quanto_ext import install as quanto_extensions
    quanto_extensions()
    CPU_QUANTS[:] = cpu_quant.install()
    from .portable_int4 import install as portable_int4
    portable_int4()
    if HAS_MLX:
        _guard_steering()


def _chat_bundle(kw: dict):
    """The bundle a BISTRO chat turn runs on (loaded, or already in memory), for the tool-call format."""
    return DUAL.load(**{k: kw[k] for k in ("model_choice", "custom_repo", "dtype_choice", "quant_choice", "load_mode",
                                           "attn_impl", "rope_mode", "rope_factor", "trust_remote_code", "gguf_file",
                                           "hf_token")})


def _patch_folders():
    """Training outputs, exports and quantized models go to the folders set in SETTINGS (the rest of Bistro's work
    dir already follows `paths.WORK` through $BISTRO_WORK_DIR)."""
    dirs = {"ADAPTER_DIR": paths.ADAPTERS, "EXPORT_DIR": paths.EXPORTS, "QUANT_DIR": paths.folder("quantized"),'SAE_DIR':paths.folder('saes'),'NLA_DIR':paths.folder('nlas')}
    dirs["QUANT_DIR"].mkdir(parents=True, exist_ok=True)
    for name, mod in list(sys.modules.items()):
        if (name == "bistro" or name.startswith("bistro.")) and mod is not None:
            for attr, d in dirs.items():
                if isinstance(getattr(mod, attr, None), str):
                    setattr(mod, attr, str(d))


def _single_sign_in(demo: gr.Blocks) -> None:
    """One sign-in in SETTINGS instead of a token box per tab: the per-tab boxes are hidden, and their blank value
    makes every loader fall back to $HF_TOKEN (`account.apply`). The OpenRouter box is hidden too; a blank value is
    replaced on the server by the saved key, so no key ever reaches the browser."""
    keyed = set()
    for blk in demo.blocks.values():
        if isinstance(blk, gr.Textbox) and getattr(blk, "type", None) == "password":
            blk.visible = False
            if "OpenRouter" in str(blk.label or ""):
                keyed.add(blk._id)
    for bf in demo.fns.values():
        idx = [i for i, c in enumerate(bf.inputs or []) if getattr(c, "_id", None) in keyed]
        if idx and not (inspect.isgeneratorfunction(bf.fn) or inspect.iscoroutinefunction(bf.fn)):
            bf.fn = _with_saved_key(bf.fn, idx)


def _with_saved_key(fn, idx):
    @functools.wraps(fn)
    def run(*a, **k):
        a = list(a)
        for i in idx:
            if i < len(a) and not str(a[i] or "").strip():
                a[i] = os.environ.get("OPENROUTER_API_KEY", "")
                if not a[i]:
                    raise gr.Error("Sign in to OpenRouter first (the OpenRouter icon in the masthead).")
        return fn(*a, **k)

    return run


def _guard_steering():
    """The STEER panel hooks torch modules; say so when the chat model is on MLX instead of 'Load a model first'."""
    from bistro.ui import steer_panel as SP

    from bistro_local.mlx_engine import MLX

    orig = SP._model

    def _model():
        from .native import current
        from .engine.remote_runtime import RemoteBundle
        if isinstance(SP.ENGINE.current, RemoteBundle):
            raise gr.Error(
                f"Activation steering attaches PyTorch forward hooks directly to layer modules and is not supported "
                f"on remote Colab/vLLM sessions ({SP.ENGINE.current.repo_id}). Load a local PyTorch checkpoint to "
                f"compute and attach steering vectors."
            )
        other = MLX.current or current() or llama_local.current()
        if SP.ENGINE.current is None and other is not None:
            where = "MLX" if MLX.current is not None or current() is not None else "llama.cpp"
            raise gr.Error(f"Steering hooks need a local PyTorch runtime, and {other.repo_id} runs on {where}. Set Execution "
                           "Backend to a local PyTorch target and Load the model's float checkpoint, then attach.")
        return orig()

    SP._model = _model


def _ancestor(comp, cls):
    c = comp
    while c is not None and not isinstance(c, cls):
        c = getattr(c, "parent", None)
    return c


def _append_into(block, build):
    """Add components at the end of an already built layout block, restoring its parent pointer."""
    parent = block.parent
    with block:
        r = build()
    block.parent = parent
    return r


def _patch(comp, **props):
    """Set props on a built component and in its constructor arguments: an event that updates the component rebuilds
    it per session from those arguments (gradio.blocks), which would bring back the Space's choices."""
    for k, v in props.items():
        setattr(comp, k, v)
        comp.constructor_args[k] = v


COMPOSER = "Mixed-Precision Quantization · per module type"


def _customize_bistro(bw, demo):
    from .ui.bistro_controls import customize
    customize(demo, bw, _patch, _ancestor, _append_into)
    _patch(bw.sys_preset, value="Default Assistant")
    _patch(bw.max_new_tokens, maximum=131072)   # long reasoning + code answers; the Space keeps 32,768 (2 vCPU)
    _patch(bw.load_mode, choices=[(c, c) for c in LOAD_MODES], value=chrome._default_mode(), scale=2, min_width=220)
    acc = _ancestor(bw.qp_act, gr.Accordion) if hasattr(bw, "qp_act") else None
    if acc is not None and "Composer" in str(acc.label):
        _patch(acc, label=COMPOSER)
        _patch(bw.qp_inspect, value="Inspect checkpoint modules (no download)")
    _patch(bw.model_choice, choices=[(k, k) for k in BC.MODEL_NAMES])
    _patch(bw.quant_choice, choices=list(bw.quant_choice.choices) + [(q, q) for q in CPU_QUANTS + (MLX_QUANTS if HAS_MLX else [])])
    _append_into(_ancestor(bw.model_choice, gr.Column), lambda: llama_panel.build_llama_panel(bw))
    _append_into(_ancestor(bw.model_choice, gr.Column), lambda: tools_panel.build_tools_panel(bw))
    _append_into(_ancestor(bw.model_choice, gr.Column), lambda: guided_panel.build_guided_panel(bw))
    _append_into(_ancestor(bw.model_choice, gr.Column), lambda: retrieval_panel.build_retrieval_panel(bw))
    if not HAS_MLX:
        return None
    _patch(bw.model_choice, choices=[(k, k) for k in BC.MODEL_NAMES], value=DEFAULT_LOCAL)
    bw.model_status.value = " · ".join([f"Default: {LOCAL_MODELS[DEFAULT_LOCAL]} on MLX (loads on first message or Load / "
                                        f"Inspect)", f"root {paths.ROOT}", *filter(None, [paths.ROOT_NOTE, *paths.FOLDER_NOTES])])
    # the dropdown's direct parent is Gradio's implicit Form; the accordion belongs at the foot of the column
    return _append_into(_ancestor(bw.model_choice, gr.Column), lambda: mlx_panel.build_mlx_panel(bw))


def _sources_html() -> str:
    from bistro import sources as S

    saved = list(S.SOURCES)
    S.SOURCES.extend(LOCAL_SOURCES)
    try:
        return sources_html()
    finally:
        S.SOURCES[:] = saved


def _host_training(demo, tw, aw):
    """Replace legacy entry callbacks before workspace/course wrapping or layout export."""
    from .train import jobs
    from bistro import trainer
    names = list(inspect.signature(trainer.run_cpu_training).parameters)
    def run_cpu_training(*values,**kw):
        yield from jobs.classic_torch(dict(zip(names,values)) | kw)
    run_cpu_training.__signature__ = inspect.signature(trainer.run_cpu_training)
    run_cpu_training._bistro_light = 'training_torch'
    run_cpu_training._bistro_roles = names
    def train(model,ftype,ds_id,split,n,layers,rank,scale,lr,iters,batch,seq,opt,mask,ckpt):
        yield from jobs.classic_mlx(model,ftype,ds_id,split,n,layers,rank,scale,lr,iters,batch,seq,opt,mask,ckpt)
    train._bistro_light = 'training_mlx'
    def stop():jobs.stop_training()
    stop._bistro_light = 'training_stop'
    for bf in demo.fns.values():
        targets = {target for target,event in bf.targets or [] if event=='click'}
        fn = (run_cpu_training if tw.train_btn._id in targets else stop if tw.stop_btn._id in targets
              else train if aw is not None and aw.train._id in targets else None)
        if fn is not None:
            bf.fn=fn;bf.name=fn.__name__;bf.types_generator=inspect.isgeneratorfunction(fn)


def _warm_metal_flash_attention():
    """Start UMFA's isolated Metal check off the load path, once per process.

    The check is a child process (an MPS stream trap kills only that child) and
    its verdict is cached under the Torch/OS/build fingerprint. Model loads read
    the verdict instead of running the check, so a person's first token never
    waits on it. See bistro_local/kernels/mfa.py (D8).
    """
    def run():
        try:
            from .kernels import mfa
            mfa.probe_async()
        except Exception:
            pass
    threading.Thread(target=run, daemon=True, name="bistro-umfa-probe-start").start()


def create_demo() -> gr.Blocks:
    _patch_runtime()
    _warm_metal_flash_attention()
    from . import statefiles
    statefiles.write(paths.SETTINGS_DIR/'model-catalog.json',{'models':list(BC.MODEL_NAMES.items())})
    blocks_kw = _filter_kw(gr.Blocks.__init__, title="SLM Bistro · local", fill_width=True, theme=T.theme(),
                           css=CSS, head=T.HEAD)
    with gr.Blocks(**blocks_kw) as demo:
        html_block(chrome.masthead(), elem_classes=["nx-mast-wrap"], padding=False)
        visual = html_block((macmon.telemetry_html if IS_MAC else BTAB.format_telemetry_html)("no model loaded"),elem_id="nx-telem-live")
        with gr.Group(elem_classes=["nx-no-layout"]):
            telem=gr.Textbox(value="",elem_classes=["nx-hidden"],show_label=False)
            AD.mount()
        telem.change(None,telem,None,js=frame.COMPACT_UPDATE,queue=False,api_name=False)
        with gr.Group(elem_id='nx-shared-anchor') as shared_anchor:
            pass
        with gr.Tabs(elem_id="nx-main-tabs"):
            bw = BTAB.build_bistro_tab(telem)
            _customize_bistro(bw, demo)
            tw = build_trainer_tab(telem, bw)
            aw=None
            if HAS_MLX:
                tab = _ancestor(tw.model_choice, gr.Tab)
                if tab is not None:
                    aw=_append_into(tab, lambda: mlx_atelier.build_mlx_atelier(bw))
            sw=build_sae_tab(telem, bw)
            mw=build_manifold_tab(telem, bw)
            nw=build_nla_tab(telem, bw)
            _single_sign_in(demo)
            with gr.Tab("◉ MANAGER") as manager:
                workspace_ui.build_library_manager()
                storage_tab.build_storage_tab(embedded=True)
                with gr.Accordion('Cache maintenance',open=False) as maintenance:
                    workspace_ui.move(bw.prune_btn,maintenance)
                server_tab.build_server_tab(bw,embedded=True)
                extensions_tab.build_extensions_tab(bw,embedded=True)
                settings_tab.build_settings_tab(demo,embedded=True)
        ui,linked=_append_into(shared_anchor,lambda:workspace_ui.build(bw,tw,sw,nw,aw,mw))
        workspace_ui.build_dialogs(bw,tw)
        _host_training(demo,tw,aw)
        _local_labels(demo)
        pickers.mount(demo, bw, [bw.model_choice, tw.model_choice])
        frame_widgets=chrome.build(demo, bw, [bw.model_choice, tw.model_choice])
        def history_tools():
            workspace_ui.hide(frame_widgets.rec);workspace_ui.hide(frame_widgets.pause)
            with gr.Accordion('Application lifecycle',open=False) as box:
                for c in (frame_widgets.free,frame_widgets.restart,frame_widgets.app_md):workspace_ui.move(c,box)
        _append_into(manager,history_tools)
        # The gear keeps display preferences; utilities have one home in MANAGER.
        group=next((b for b in demo.blocks.values() if getattr(b,'elem_id',None)=='nx-pop-prefs'),None)
        if group:
            for child in group.children[1:]:workspace_ui.hide(child)
            first=group.children[0]
            if isinstance(first,gr.HTML):first.value=first.value.split('<div class="nx-pop-sec">models</div>')[0]
            _append_into(group,lambda:gr.HTML('<button class="nx-pop-link" data-goto="MANAGER">Open MANAGER · storage, servers and runtimes →</button>'))
        with gr.Accordion("Sources & References", open=False, elem_classes=["nx-sources-acc"]):
            html_block(_sources_html())
        html_block(chrome.footer())

        tele = macmon.telemetry_html if IS_MAC else BTAB.format_telemetry_html

        def _sync():
            from .workspace import runtime_state
            live = runtime_state()
            if live.get('status')=='training':return tele(live.get('repo',''),live.get('stats',''))
            cur = DUAL.current
            if cur is None and DUAL.remote is not None and remote.LAST.get("repo") == DUAL.remote.repo_id:
                return tele(DUAL.remote.repo_id, remote.LAST["line"])
            if cur is not None:
                line = ""
                if llama_local.LAST.get("repo") == cur.repo_id and isinstance(cur, llama_local.LlamaBundle):
                    line = llama_local.LAST["line"]
                elif HAS_MLX and mlx_chat.LAST and mlx_chat.LAST.get("repo") == cur.repo_id:
                    line = mlx_chat._stat_line(mlx_chat.LAST)
                return tele(import_hooks.IM.shown(cur.repo_id), line)
            return tele("no model loaded")

        _sync._bistro_light='compact'
        demo.load(_sync, [], [telem], queue=False)
        gr.Timer(2.0).tick(_sync, None, telem, queue=False, show_progress="hidden", api_name=False)
        course_ui.mount(demo, _course_tabs(demo),ui)
        workspace_ui.wire_operations(demo,linked,dict(zip(('dtype_choice','quant_choice','load_mode','attn_impl','rope_mode','rope_factor'),(bw.dtype_choice,bw.quant_effective,bw.load_mode,bw.attn_impl,bw.rope_mode,bw.rope_factor))))
    return demo


def _local_labels(demo: gr.Blocks) -> None:
    """Fields that take a Hub id take a local path too (`imports`); their labels say so."""
    for blk in demo.blocks.values():
        if isinstance(blk, gr.Textbox) and blk.label == "Custom Hub Repo ID":
            _patch(blk, label=pickers.MODEL_FIELDS[0],
                   placeholder="owner/model, or a file / folder on this Mac")
        elif isinstance(blk, (gr.Textbox, gr.Dropdown)) and blk.label == "Hub Dataset ID":
            _patch(blk, label="Hub Dataset ID or Local Path")
        if isinstance(blk, gr.Textbox) and '#tokens' in str(getattr(blk, 'placeholder', '') or ''):
            _patch(blk, placeholder='repo:text_column:value_column (#tokens counts whitespace-separated words)',
                   info=(str(getattr(blk, 'info', '') or '') + ' The legacy #tokens value counts whitespace-separated words, not tokenizer tokens.').strip())


COURSE_TABS = {"bistro": "◉ BISTRO", "atelier": "◉ ATELIER", "sae": "◉ SAE", "manifolds": "◉ MANIFOLDS", "nla": "◉ NLA"}


def _course_tabs(demo: gr.Blocks) -> dict:
    tabs = {}
    for blk in demo.blocks.values():
        if isinstance(blk, gr.Tab):
            for k, prefix in COURSE_TABS.items():
                if str(blk.label or "").startswith(prefix) and k not in tabs:
                    tabs[k] = blk
    return tabs


def _exit_with_parent():
    """The desktop shell passes its pid: when the shell goes away, even by a crash, the server follows it."""
    pid = os.environ.get("BISTRO_PARENT_PID")
    if not pid:
        return

    def watch():
        while os.getppid() == int(pid):
            time.sleep(2)
        llama_local.LLAMA.stop()   # os._exit skips atexit, and llama-server is a process of its own
        from .mcp_runtime import MANAGER
        MANAGER.close()
        from .native import unload
        unload()
        os._exit(0)

    threading.Thread(target=watch, daemon=True, name="bistro-parent-watch").start()


def main():
    from .lean.server import main as launch
    return launch()


if __name__ == "__main__":
    main()
