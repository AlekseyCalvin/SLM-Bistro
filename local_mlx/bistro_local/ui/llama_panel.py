"""llama.cpp controls, appended to the BISTRO tab's left column: which GGUF type to fetch, KV cache type, context and
GPU layers. Each control writes to `bistro.llamacpp.LSET` / `llama_local.GPU`; the next load uses them."""
from __future__ import annotations

from types import SimpleNamespace

from ..lean import registry as gr

from bistro import llamacpp as L

from .. import llama_local as LL

HINTS = {
    "llama.cpp · GGUF": "GGUF models on llama.cpp's own kernels (Metal on Apple silicon). GGUF repos route here by "
                        "themselves; other repos use a GGUF sibling repo on the Hub, or are converted once.",
    "GGUF Type": "Which file to fetch when a repo has several. The nearest type is taken when the exact one is "
                 "missing. Bits per weight: Q4_K_M $\\approx 4.8$, Q5_K_M $\\approx 5.7$, Q6_K $\\approx 6.6$, "
                 "Q8_0 $\\approx 8.5$.",
    "KV Cache Type": "Key and value cache format. `q8_0` halves the cache against `f16`, `q4_0` quarters it; a "
                     "quantized V cache turns flash attention on.",
    "Context (tokens)": "llama-server's context window: KV memory grows with it "
                        "($\\approx 2 \\cdot L \\cdot n_{kv} \\cdot d_{head} \\cdot \\text{ctx} \\cdot$ bytes per value).",
    "GPU Layers": "Layers placed on the GPU. -1 = all of them; 0 = CPU only; in between splits the model.",
}


def build_llama_panel(B: SimpleNamespace) -> SimpleNamespace:
    P = SimpleNamespace()
    with gr.Accordion("llama.cpp · GGUF", open=False):
        with gr.Row():
            P.quant = gr.Dropdown(L.GGUF_QUANTS, value=L.LSET.gguf_quant, label="GGUF Type", scale=2)
            P.kv = gr.Dropdown(L.KV_TYPES, value=L.LSET.kv_type, label="KV Cache Type", scale=1)
        with gr.Row():
            P.ctx = gr.Number(value=L.LSET.ctx, precision=0, label="Context (tokens)")
            P.ngl = gr.Number(value=LL.GPU["layers"], precision=0, label="GPU Layers")
        P.status = gr.Textbox(label="llama.cpp", interactive=False, lines=2, elem_classes=["nx-status"])

    def apply(q, kv, ctx, ngl):
        LL.GPU["layers"] = int(-1 if ngl is None else ngl)
        msg = L.LSET.set(q, kv, ctx)
        c = LL.choose()
        bin_s = f"llama-server b{c['build']} ({c['source']})" if c else "llama.cpp not installed: ◉ PREFS → runtimes"
        return f"{msg} · GPU layers {'all' if LL.GPU['layers'] < 0 else LL.GPU['layers']} · {bin_s} · applies at the next Load"

    for comp in (P.quant, P.kv, P.ctx, P.ngl):
        comp.change(apply, [P.quant, P.kv, P.ctx, P.ngl], P.status, queue=False, api_name=False)
    return P
