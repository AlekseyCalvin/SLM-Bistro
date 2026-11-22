"""Activation-steering panel at the foot of ◉ BISTRO · INFERENCE: contrastive steering vectors (CAA / ActAdd),
directional ablation at every layer, α sweeps, and the shared steering registry that the chat applies
(SAE- and NLA-tab interventions included)."""
import html as _html
import os
import time

import gradio as gr
import torch

from ..config import WORK_DIR
from ..engine import ENGINE
from ..interp.hooks import SITES, locate
from ..interp.steering import STEER, Intervention, contrastive_vector, steer_sweep
from ..telemetry import log_space
from .common import ctl, guard, html_block, out, split, sub
from .viz import empty_html

METHODS = ["add (CAA / ActAdd)", "directional ablation (all layers)"]
POSITIONS = ["all", "last", "generated", "prompt"]
LABEL = "contrastive"
VEC_DIR = os.path.join(WORK_DIR, "steering")


def _model():
    b = ENGINE.current
    if b is None or getattr(b, "model", None) is None:
        raise gr.Error("Load a model first (Model & Architecture above).")
    return b


def _layer(model, layer) -> int:
    n = locate(model).n_layers
    L = int(layer) if layer is not None else -1
    L = n // 2 if L < 0 else L
    if not 0 <= L < n:
        raise gr.Error(f"Layer {layer} is outside 0…{n - 1}.")
    return L


def _sweep_html(rows, title) -> str:
    html = [f'<div class="nx-card"><h4>{_html.escape(title)}</h4>']
    for a, t in rows:
        html.append(f'<div class="nx-ctx"><b>α = {a:g}</b>  {_html.escape(t)}</div>')
    html.append("</div>")
    return "".join(html)


def _save(v: torch.Tensor, meta: dict) -> str:
    from safetensors.torch import save_file

    os.makedirs(VEC_DIR, exist_ok=True)
    path = os.path.join(VEC_DIR, f"steer-{meta['site']}-L{meta['layer']}-{time.strftime('%Y%m%d-%H%M%S')}.safetensors")
    save_file({"vector": v.detach().float().contiguous().cpu()}, path, metadata={k: str(x) for k, x in meta.items()})
    return path


def build_steer_panel(B) -> None:
    """Adds `B.st_*` components and their handlers; call inside the tab, after the main split."""
    with gr.Accordion("Activation Steering (CAA · ActAdd · Directional Ablation)", open=False):
        with split():
            with ctl():
                sub("contrastive direction")
                B.st_method = gr.Dropdown(METHODS, value=METHODS[0], label="Steering Method")
                B.st_pos_prompts = gr.Textbox(label="Positive Prompts", value="Love", lines=3,
                                              placeholder="one prompt per line (or separated by |)")
                B.st_neg_prompts = gr.Textbox(label="Negative Prompts", value="Hate", lines=3,
                                              placeholder="one prompt per line (or separated by |)")
                with gr.Row():
                    B.st_layer = gr.Number(value=-1, precision=0, label="Steering Layer")
                    B.st_site = gr.Dropdown(list(SITES[:4]), value="resid_post", label="Steering Site")
                with gr.Row():
                    B.st_reduce = gr.Dropdown(["last", "mean"], value="last", label="Contrast Reduction")
                    B.st_positions = gr.Dropdown(POSITIONS, value="all", label="Chat Steered Positions", allow_custom_value=True)
                with gr.Row():
                    B.st_alpha = gr.Slider(-8.0, 8.0, value=1.0, step=0.05, label="Steering Strength α")
                    B.st_norm = gr.Checkbox(value=False, label="Norm-Preserving Steering")
                with gr.Row():
                    B.st_attach = gr.Button("Compute & Attach Steering", variant="primary")
                    B.st_detach = gr.Button("Detach All Steering", variant="secondary")
                sub("α sweep")
                B.st_prompt = gr.Textbox(label="Sweep Prompt", value="I hate you because", lines=1)
                with gr.Row():
                    B.st_alphas = gr.Textbox(label="Sweep α Values", value="-1, -0.5, 0, 0.5, 1", lines=1)
                    B.st_tokens = gr.Slider(8, 96, value=32, step=8, label="Sweep Tokens")
                B.st_sweep = gr.Button("Run α Sweep", variant="secondary")
            with out():
                B.st_status = gr.Textbox(label="Steering Status", value=STEER.describe(), lines=4, interactive=False,
                                         elem_classes=["nx-status"])
                B.st_view = html_block(empty_html("α SWEEP", "Greedy continuations at each α render here."))
                B.st_file = gr.File(label="Steering Vector (.safetensors)")

    @guard
    def on_attach(method, pos_p, neg_p, layer, site, reduce, positions, alpha, norm):
        b = _model()
        L = _layer(b.model, layer)
        try:
            with STEER.lifted(b.model):      # the contrast is read from the unsteered model
                v, st = contrastive_vector(b.model, b.tokenizer, pos_p, neg_p, L, site, reduce)
        except ValueError as e:
            raise gr.Error(str(e))
        n_layers = locate(b.model).n_layers
        if method.startswith("directional"):
            # Arditi et al. 2024: remove r̂ from every residual-stream activation (input of each block, output of the last)
            items = [Intervention(kind="ablate", layer=0, site="resid_pre", vector=v, layers=list(range(n_layers)),
                                  positions="all", label=f"{LABEL} ablation"),
                     Intervention(kind="ablate", layer=n_layers - 1, site="resid_post", vector=v, positions="all",
                                  label=f"{LABEL} ablation (final)")]
            extra = f"r̂ from L{L}.{site} ({reduce} token), ablated at all {n_layers} layers"
        else:
            items = [Intervention(kind="add", layer=L, site=site, vector=v, alpha=float(alpha), positions=positions,
                                  norm_preserve=bool(norm), label=f"{LABEL} add")]
            extra = (f"‖v‖ = {st['norm']:.3g} · ‖αv‖ = {abs(float(alpha)) * st['norm']:.3g} vs mean ‖h‖ = "
                     f"{st['resid_norm']:.3g} at L{L}.{site}")
        STEER.items = [it for it in STEER.items if not it.label.startswith(LABEL)] + items
        STEER.attach(b.model)
        path = _save(v, {"layer": L, "site": site, "reduce": reduce, "model": b.repo_id, "method": method,
                         "positive": pos_p, "negative": neg_p, "n_pos": st["n_pos"], "n_neg": st["n_neg"]})
        log_space("STEER", f"{method} · {extra}")
        return f"{STEER.describe()}\n{extra} · {st['n_pos']}+ / {st['n_neg']}− prompts", path

    @guard
    def on_detach():
        return STEER.clear()

    @guard
    def on_sweep(prompt, alphas, n_tok):
        b = _model()
        if not STEER.items:
            raise gr.Error("Attach a steering intervention first.")
        try:
            al = [float(a) for a in str(alphas).replace(";", ",").split(",") if a.strip()]
        except ValueError:
            raise gr.Error("Sweep α values: numbers separated by commas.")
        rows = steer_sweep(b.model, b.tokenizer, prompt, al, max_new_tokens=int(n_tok))
        return _sweep_html(rows, f"α SWEEP · {STEER.describe()}"), STEER.describe()

    B.st_attach.click(on_attach, [B.st_method, B.st_pos_prompts, B.st_neg_prompts, B.st_layer, B.st_site, B.st_reduce,
                                  B.st_positions, B.st_alpha, B.st_norm], [B.st_status, B.st_file])
    B.st_detach.click(on_detach, [], B.st_status)
    B.st_sweep.click(on_sweep, [B.st_prompt, B.st_alphas, B.st_tokens], [B.st_view, B.st_status])
