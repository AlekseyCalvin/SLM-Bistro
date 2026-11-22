"""MLX fast path inside ◉ ATELIER · TRAINING: LoRA / QLoRA (quantized base) / DoRA / full fine-tuning via mlx-lm, with
hot-swap of the adapter into the BISTRO chat."""
from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

from ..lean import registry as gr

from bistro.ui.common import guard

from .. import paths
from ..mlx_engine import MLX
from ..mlx_train import FINE_TUNE_TYPES, OPTIMIZERS, adapter_has_nan, default_adapter_dir, prepare_data, run_lora

HINTS = {
    "MLX Fast Path (LoRA · QLoRA · DoRA · full)": "Fine-tune on the Apple GPU with mlx-lm in a subprocess (all memory returns when it ends). A 4-bit base gives QLoRA. DPO, DFT, CPT, Decision, Vision and the optimizer registry run on the torch trainer above.",
    "MLX Base Model": "MLX or Hub safetensors repo (quantized mlx-community repos give QLoRA).",
    "MLX Dataset": "Hub dataset id; rows are normalized by Bistro's turn parser into `messages`, `prompt`/`completion` or `text`.",
    "MLX Fine-Tune Type": "`lora`: $W + \\frac{\\alpha}{r} BA$; `dora`: magnitude × direction of $W + BA$; `full`: every weight (no adapter).",
    "LoRA Layers": "How many of the last transformer blocks get adapters.",
    "LoRA Rank": "Rank $r$ of $B \\in \\mathbb{R}^{d\\times r}$, $A \\in \\mathbb{R}^{r\\times k}$.",
    "LoRA Scale": "mlx-lm's multiplier on $BA$ (plays the role of $\\alpha / r$; default 20).",
    "MLX Iterations": "Optimizer steps.",
    "Mask Prompt": "Loss only on completion / assistant tokens.",
    "Grad Checkpointing": "Recompute block activations in the backward pass: less memory, ≈30% slower.",
}


def build_mlx_atelier(bw: SimpleNamespace) -> SimpleNamespace:
    A = SimpleNamespace()
    with gr.Accordion("MLX Fast Path (LoRA · QLoRA · DoRA · full)", open=False):
        with gr.Row():
            A.model = gr.Dropdown(["mlx-community/Qwen3-0.6B-4bit", "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
                                   "mlx-community/Llama-3.2-1B-Instruct-4bit"], value="mlx-community/Qwen3-0.6B-4bit",
                                  allow_custom_value=True, label="MLX Base Model", scale=3)
            A.ftype = gr.Dropdown(FINE_TUNE_TYPES, value="lora", label="MLX Fine-Tune Type", scale=1)
        with gr.Row():
            A.dataset = gr.Textbox(value="trl-lib/Capybara", label="MLX Dataset", scale=3)
            A.split = gr.Textbox(value="train", label="Split", scale=1)
            A.n = gr.Slider(8, 5000, value=64, step=8, label="Rows")
        with gr.Row():
            A.layers = gr.Slider(1, 64, value=8, step=1, label="LoRA Layers")
            A.rank = gr.Slider(1, 128, value=8, step=1, label="LoRA Rank")
            A.scale = gr.Slider(1, 64, value=20, step=1, label="LoRA Scale")
        with gr.Row():
            A.lr = gr.Number(value=1e-5, label="Learning Rate", precision=7)
            A.iters = gr.Slider(1, 2000, value=20, step=1, label="MLX Iterations")
            A.batch = gr.Slider(1, 16, value=2, step=1, label="Batch Size")
        with gr.Row():
            A.seq = gr.Slider(128, 8192, value=1024, step=128, label="Max Sequence Length")
            A.opt = gr.Dropdown(OPTIMIZERS, value="adamw", label="Optimizer")
            A.mask = gr.Checkbox(value=True, label="Mask Prompt")
            A.ckpt = gr.Checkbox(value=True, label="Grad Checkpointing")
        with gr.Row():
            A.train = gr.Button("Train on MLX ▶", variant="primary", scale=2)
            A.swap = gr.Button("Load Adapter into BISTRO Chat", variant="secondary", scale=2)
        A.adapter = gr.Textbox(label="Adapter Folder", interactive=True)
        A.log = gr.Textbox(label="MLX Training Log", interactive=False, lines=8, elem_classes=["nx-status"])

    @guard
    def train(model, ftype, ds_id, split, n, layers, rank, scale, lr, iters, batch, seq, opt, mask, ckpt):
        from bistro.data_pipeline import load_dataset_universal

        log = []
        yield "", "loading dataset…"
        ds = load_dataset_universal("Hugging Face Hub", ds_id.strip(), "", split.strip() or "train", None, "", int(n),
                                    True, 42, True, "")
        from transformers import AutoTokenizer

        from ..mlx_engine import local_snapshot

        src = str(local_snapshot(model) or model)
        ad = default_adapter_dir(model)
        n_tr, n_va, fmt, dropped = prepare_data(ds, ad / "data", tokenizer=AutoTokenizer.from_pretrained(src),
                                                max_seq=int(seq), mask_prompt=bool(mask))
        log.append(f"data: {n_tr} train / {n_va} valid rows as `{fmt}` → {ad / 'data'}"
                   + (f" · {dropped} rows dropped (no target tokens within {int(seq)} tokens)" if dropped else ""))
        yield str(ad), "\n".join(log)
        MLX.unload("MLX training needs the memory")
        for line in run_lora(src, ad / "data", ad, ftype, int(layers), int(rank), float(scale), 0.0, float(lr),
                             int(iters), int(batch), int(seq), bool(ckpt), bool(mask), opt):
            log.append(line)
            yield str(ad), "\n".join(log[-14:])

    A.train.click(train, [A.model, A.ftype, A.dataset, A.split, A.n, A.layers, A.rank, A.scale, A.lr, A.iters, A.batch,
                          A.seq, A.opt, A.mask, A.ckpt], [A.adapter, A.log], api_name="mlx_train")

    @guard
    def swap(model, adapter):
        p = Path(adapter or "")
        if not (p / "adapters.safetensors").exists() and not (p / "model.safetensors").exists():
            return "no adapters.safetensors in that folder", gr.update(), gr.update()
        if (p / "adapters.safetensors").exists() and adapter_has_nan(p):
            return "✗ this adapter's weights are NaN (training diverged); retrain it", gr.update(), gr.update()
        if (p / "model.safetensors").exists():     # full fine-tune writes a whole model
            MLX.adapters.pop(model, None)
            return f"full fine-tune: load {p} as the repo in BISTRO", gr.update(), gr.update(value=str(p))
        MLX.adapters[model] = str(p)
        t = time.perf_counter()
        b = MLX.load(model, adapter_path=str(p), force_reload=True)
        return (f"✓ {model} + adapter {p.name} in MLX ({time.perf_counter() - t:.1f}s); BISTRO chat now uses it",
                gr.update(value=model), gr.update(value=""))

    A.swap.click(swap, [A.model, A.adapter], [A.log, bw.model_choice, bw.custom_repo], api_name="mlx_hotswap")
    return A
