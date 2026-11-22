"""SLM BISTRO — Cyber-Communist Small Language & Multimodal Model Inference, Pre-Quantization, PEFT Mixing & TRL Studio."""
import bistro  # noqa: F401 — MUST run first to configure OpenMP/MKL threads before torch import
import inspect
import os

import gradio as gr

from bistro import sysinfo
from bistro.config import CPU_THREADS, MODEL_NAMES, WORK_DIR  # noqa: F401
from bistro.engine import ENGINE
from bistro.sources import sources_html
from bistro.telemetry import format_telemetry_html, log_space
from bistro.ui import advisor as AD
from bistro.ui import theme as T
from bistro.ui.bistro_tab import build_bistro_tab
from bistro.ui.common import _filter_kw, html_block
from bistro.ui.manifold_tab import build_manifold_tab
from bistro.ui.nla_tab import build_nla_tab
from bistro.ui.sae_tab import build_sae_tab
from bistro.ui.trainer_tab import build_trainer_tab

if hasattr(gr, "set_static_paths"):
    try:
        gr.set_static_paths(paths=[T.ASSETS])
    except Exception:
        pass

VERSION = "2.1"

sysinfo.log_profile()
sysinfo.maybe_probe(CPU_THREADS)


def create_demo() -> gr.Blocks:
    blocks_kw = _filter_kw(
        gr.Blocks.__init__,
        title="SLM Bistro",
        fill_width=True,
        theme=T.theme(),
        css=T.css(),
        head=T.HEAD,
    )
    with gr.Blocks(**blocks_kw) as demo:
        html_block(T.masthead(), elem_classes=["nx-mast-wrap"], padding=False)
        telem_bar = html_block(
            format_telemetry_html("Baguettotron 600m (ready)"),
            elem_classes=["nx-telem-wrap"],
        )
        AD.mount()
        with gr.Tabs():
            bw = build_bistro_tab(telem_bar)
            build_trainer_tab(telem_bar, bw)
            build_sae_tab(telem_bar, bw)
            build_manifold_tab(telem_bar, bw)
            build_nla_tab(telem_bar, bw)
        with gr.Accordion("Sources & References", open=False, elem_classes=["nx-sources-acc"]):
            html_block(sources_html())
        html_block(T.footer(VERSION))

        def _sync_telemetry():
            cur = ENGINE.current
            if cur is not None:
                return format_telemetry_html(cur.repo_id, "Active in RAM"), cur.summary()
            return (
                format_telemetry_html("PleIAs/baguettotron-600m (ready)"),
                "Default: PleIAs/baguettotron-600m (loads automatically on first message or click Load / Inspect)",
            )

        demo.load(_sync_telemetry, [], [telem_bar, bw.model_status], queue=False)

    return demo


demo = create_demo()
try:
    demo.queue(default_concurrency_limit=2, max_size=24)
except TypeError:
    demo.queue()

if __name__ == "__main__":
    log_space("BOOT", f"Launching Small LM Bistro v{VERSION} on port {os.environ.get('PORT', 7860)}")
    launch_kw = _filter_kw(
        demo.launch,
        theme=T.theme(),
        css=T.css(),
        head=T.HEAD,
        ssr_mode=False,
        allowed_paths=[WORK_DIR, T.ASSETS],
        server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.environ.get("PORT", 7860)),
    )
    demo.launch(**launch_kw)
