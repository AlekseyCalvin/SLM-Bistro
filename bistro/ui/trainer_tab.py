"""Tab 2: ◉ ATELIER · TRAINING — CPU PEFT/QLoRA Trainer, TRL Data/Template Pipeline & TensorBoard."""
from types import SimpleNamespace

import gradio as gr

from ..config import (
    CHAT_TEMPLATE_PRESETS,
    MODEL_NAMES,
    TRL_DPO_DATASET_PRESETS,
    TRL_SFT_DATASET_PRESETS,
)
from ..optimizers import (
    META_WRAPPER_CHOICES,
    OPTIMIZER_CHOICES,
    SCHEDULER_CHOICES,
    run_optimizer_arena_svg,
)
from ..engine import ENGINE
from ..telemetry import format_telemetry_html
from ..trainer import (
    get_preview_table_schema,
    hotswap_trained_adapter_to_bistro,
    inspect_and_preview_dataset,
    render_training_svg,
    request_stop_training,
    run_cpu_training,
    run_live_decision_prediction,
)
from . import advisor as AD
from .common import ctl, guard, html_block, out, split, sub

SAMPLE_PASTE_JSONL = """{"prompt": "Explain the essence of Constructivist art in one sentence.", "chosen": "Constructivism treats art as an engineered instrument of geometric clarity, dynamic diagonals, and social purpose.", "rejected": "It is old paintings from a hundred years ago."}
{"prompt": "Write a two-line surrealist stanza about a neural network.", "chosen": "Across the brioche lattice of sleeping weights,\\na clockwork dahlia blooms in softmax rain.", "rejected": "Neural networks have layers and weights.\\nThey compute numbers on computers."}
{"prompt": "How do small language models run efficiently on CPU?", "chosen": "By combining compact parameter counts, bfloat16 AVX-512 vectorization, KV caching, and low-rank PEFT adapters.", "rejected": "They require eight H100 GPUs at all times."}
{"prompt": "Give a concise toast at the Small LM Bistro.", "chosen": "To micro-weights, lucid templates, and cyber-communist ease—may every token land sharp and warm!", "rejected": "Hello everyone at the restaurant."}"""

SAMPLE_DECISION_QUESTIONS = """{
  "team": {
    "type": "choice",
    "instructions": "Which team should handle this?",
    "criteria": {
      "billing": "invoices, payments, refunds",
      "technical": "bugs, outages, errors",
      "sales": "pricing, new plans"
    }
  },
  "refund": {
    "type": "noul",
    "instructions": "Does the customer ask for a refund?"
  },
  "urgency": {
    "type": "score",
    "instructions": "How urgent is this?",
    "criteria": ["not urgent", "soon", "today"]
  }
}"""


# Runnable starting point per method: (dataset, model, learning rate). Applied on method change only to fields
# still holding one of these defaults, so anything the user typed is kept.
MODE_DEFAULTS = {
    "SFT": ("trl-lib/Capybara", "SmolLM2 135M", 2e-4),
    "DFT": ("openai/gsm8k", "SmolLM2 135M", 1e-4),
    "CPT": ("roneneldan/TinyStories", "SmolLM2 135M", 2e-4),
    "DPO": ("trl-lib/ultrafeedback_binarized", "SmolLM2-135M-Instruct", 5e-5),
    "DECISION": ("LocalLLaMA/typed-decisions", "SmolLM2 135M", 2e-4),
    "VISION": ("unsloth/LaTeX_OCR", "SmolVLM-256M-Instruct (Vision+Text)", 2e-4),
}

# Preference losses accepted by TRL ≥ 1.0 (unsupported choices fall back to `sigmoid` at train time)
DPO_LOSS_CHOICES = [
    "sigmoid", "ipo", "hinge", "robust", "exo_pair", "nca_pair", "bco_pair", "sppo_hard",
    "apo_zero", "apo_down", "discopop", "sigmoid_norm",
]


def _mode_key(t_type: str) -> str:
    m = (t_type or "SFT").upper()
    for k in ("DFT", "CPT", "DPO", "DECISION", "VISION"):
        if k in m:
            return k
    return "SFT"


def build_trainer_tab(telem_html_comp: gr.HTML, bistro_ns: SimpleNamespace) -> SimpleNamespace:
    T = SimpleNamespace()
    all_ds_presets = TRL_SFT_DATASET_PRESETS + TRL_DPO_DATASET_PRESETS

    with gr.Tab("◉ ATELIER · TRAINING"):
        T.adv_mode, T.adv_box = AD.bar()
        with split():
            # ── LEFT COLUMN: Dataset, Templates, Masking, Validation, Checkpointing & 132 Optimizers ──
            with ctl():
                sub("dataset, streaming & trl preprocessing")
                with gr.Row():
                    T.trainer_type = gr.Dropdown(
                        choices=[
                            "SFT",
                            "DFT (Dynamic Fine-Tuning)",
                            "CPT (Continued Pretraining)",
                            "DPO",
                            "Decision / Classification",
                            "Vision SFT (VLM)",
                        ],
                        value="SFT",
                        label="Training Method",
                    )
                    T.peft_method = gr.Dropdown(
                        choices=[
                            "LoRA",
                            "QLoRA-INT4 (Quanto CPU)",
                            "QLoRA-INT8 (Quanto CPU)",
                            "DoRA",
                            "IA3",
                            "GPart (global partition)",
                            "GAWS (grouped weight sharing)",
                            "GAWS-D (grouped weight sharing, diagonal)",
                            "Full Fine-Tuning (Micro SLMs)",
                        ],
                        value="LoRA",
                        label="Adapter Architecture",
                    )
                with gr.Row():
                    T.model_choice = gr.Dropdown(
                        label="Select Model",
                        choices=list(MODEL_NAMES.keys()),
                        value="SmolLM2 135M",
                        allow_custom_value=True,
                    )
                    T.custom_repo = gr.Textbox(
                        label="Custom Hub Repo ID",
                        placeholder="optional: owner/model-name",
                        lines=1,
                    )

                T.source_type = gr.Radio(
                    choices=["Hugging Face Hub", "Upload File (JSON/CSV/TSV/Parquet/TXT)", "Paste JSONL / Text"],
                    value="Hugging Face Hub",
                    label="Dataset Source",
                )
                with gr.Row():
                    T.hub_dataset = gr.Dropdown(
                        label="Hub Dataset ID",
                        choices=all_ds_presets,
                        value="trl-lib/Capybara",
                        allow_custom_value=True,
                        scale=3,
                    )
                    T.hub_subset = gr.Textbox(
                        label="Subset / Config",
                        placeholder="optional (e.g. all)",
                        scale=1,
                    )
                with gr.Row():
                    T.hub_split = gr.Textbox(label="Split", value="train", scale=1)
                    T.max_samples = gr.Slider(
                        0, 100000, value=100, step=10, label="Max Samples Cap (0 = Full Split)", scale=2
                    )
                with gr.Row():
                    T.shuffle_samples = gr.Checkbox(value=True, label="Random Sample Shuffle", scale=1)
                    T.streaming = gr.Checkbox(value=False, label="Stream Dataset (Zero Disk)", scale=1)
                    T.inspect_row_idx = gr.Number(value=0, precision=0, label="Inspect Specific Row #", scale=1)

                with gr.Accordion("Chat Templates, Response-Only Loss Masking & Column Mapping", open=False):
                    with gr.Row():
                        T.chat_template_mode = gr.Dropdown(
                            choices=list(CHAT_TEMPLATE_PRESETS.keys()),
                            value="auto (Model Native or ChatML)",
                            allow_custom_value=True,
                            label="Chat Template Format",
                            scale=2,
                        )
                        T.clone_template_repo = gr.Textbox(
                            label="Clone Template from Hub Repo",
                            placeholder="optional: e.g. Qwen/Qwen2.5-0.5B-Instruct",
                            scale=1,
                        )
                    with gr.Row():
                        T.train_on_responses_only = gr.Checkbox(
                            value=True,
                            label="Train on Responses Only (Mask Prompt -100)",
                            scale=2,
                        )
                        T.response_template = gr.Textbox(
                            label="Response Start Tag (auto if blank)",
                            placeholder="auto-detected from template (e.g. <|im_start|>assistant\\n)",
                            scale=2,
                        )
                    with gr.Row():
                        T.prompt_col = gr.Textbox(label="Prompt / Instruction / Conv Col", value="auto")
                        T.response_col = gr.Textbox(label="Completion / Chosen / Label Col", value="auto")
                    with gr.Row():
                        T.rejected_col = gr.Textbox(label="Rejected Col (DPO)", value="auto")
                        T.system_col = gr.Textbox(label="System Col", value="auto")
                    T.custom_tpl = gr.Textbox(
                        label="Custom Format Template (optional, e.g. ### Prompt: {prompt}\\n### Answer: {chosen})",
                        placeholder="Leave blank for automatic TRL conversational / embedded-turn / DPO / CPT mapping",
                        lines=2,
                    )

                with gr.Accordion("Validation / Evaluation Split & Metrics (`eval_loss`, Perplexity, Token Acc)", open=False):
                    with gr.Row():
                        T.eval_mode = gr.Dropdown(
                            choices=[
                                "None (Train Only)",
                                "Auto Holdout Split (15%)",
                                "Dataset Built-in Split (test / validation)",
                                "Custom Eval Split",
                            ],
                            value="None (Train Only)",
                            label="Validation / Eval Mode",
                            scale=2,
                        )
                        T.eval_split_name = gr.Textbox(label="Eval Split Name", value="test", scale=1)
                    with gr.Row():
                        T.eval_steps = gr.Slider(1, 100, value=4, step=1, label="Eval Steps Interval")
                        T.eval_batch_size = gr.Slider(1, 8, value=1, step=1, label="Eval Batch Size")

                with gr.Accordion("Upload File or Paste Custom JSONL / Text Data", open=False):
                    T.upload_file = gr.File(
                        label="Upload Dataset (.json, .jsonl, .csv, .tsv, .parquet, .txt)",
                        file_types=[".json", ".jsonl", ".csv", ".tsv", ".parquet", ".txt"],
                    )
                    T.pasted_text = gr.Textbox(
                        label="Pasted JSONL / Text Records (Ready for SFT, CPT & DPO)",
                        value=SAMPLE_PASTE_JSONL,
                        lines=5,
                    )

                T.inspect_btn = gr.Button("Inspect Dataset & View Specific Row #", variant="secondary")

                sub("peft, qlora, cpt & cpu speed dials")
                with gr.Row():
                    T.lora_r = gr.Slider(2, 64, value=16, step=2, label="LoRA Rank (r)")
                    T.lora_alpha = gr.Slider(4, 128, value=32, step=4, label="LoRA Alpha (α)")
                with gr.Row():
                    T.lora_dropout = gr.Slider(0.0, 0.3, value=0.05, step=0.01, label="LoRA Dropout")
                    T.target_modules = gr.Dropdown(
                        choices=[
                            "q_proj, v_proj (Fast CPU)",
                            "q_proj, k_proj, v_proj, o_proj (Attention)",
                            "all-linear",
                        ],
                        value="all-linear",
                        allow_custom_value=True,
                        label="Target Modules",
                    )
                    T.layers_scope = gr.Dropdown(
                        choices=[
                            "all",
                            "top-half (2x faster backward)",
                            "top-quarter (3x faster backward)",
                        ],
                        value="all",
                        label="Layer Scope",
                    )
                with gr.Accordion("GPart · GAWS Structured Adapters", open=False, visible=False) as T.struct_acc:
                    with gr.Row():
                        T.struct_d = gr.Number(value=131072, precision=0, label="GPart Groups (d)")
                        T.struct_seed = gr.Number(value=42, precision=0, label="GPart Partition Seed")
                    with gr.Row():
                        T.struct_grouping = gr.Dropdown(
                            choices=["random", "signed_magnitude"], value="random", label="GPart Grouping"
                        )
                        T.struct_isometric = gr.Checkbox(value=True, label="Isometric Scaling (1/√n_g)")
                    with gr.Row():
                        T.struct_splits = gr.Slider(1, 128, value=8, step=1, label="GAWS Splits (s)")
                        T.struct_init = gr.Dropdown(choices=["zero", "kaiming", "none"], value="zero", label="GAWS Init")
                        T.struct_diag = gr.Checkbox(value=False, label="GAWS Diagonal Gain")
                with gr.Row():
                    T.train_embeddings_lm_head = gr.Checkbox(
                        value=False,
                        label="Train embed_tokens & lm_head (CPT)",
                    )
                    T.embedding_lr = gr.Number(
                        value=5e-6,
                        label="Embedding Learning Rate (CPT)",
                    )

                with gr.Row():
                    T.max_length = gr.Slider(64, 131072, value=1024, step=64, label="Max Sequence Length")
                    T.truncation_mode = gr.Dropdown(
                        choices=["keep_end", "keep_start"],
                        value="keep_end",
                        label="Truncation Mode",
                    )
                with gr.Row():
                    T.max_steps = gr.Slider(0, 50000, value=16, step=1, label="Max Steps")
                    T.num_epochs = gr.Slider(0.5, 10.0, value=1.0, step=0.5, label="Epochs")
                with gr.Row():
                    T.batch_size = gr.Slider(1, 8, value=1, step=1, label="Micro-Batch Size")
                    T.grad_accum = gr.Slider(1, 32, value=2, step=1, label="Gradient Accumulation")

                sub("optimizer, scheduler & experimental laboratory")
                with gr.Row():
                    T.optim = gr.Dropdown(
                        choices=OPTIMIZER_CHOICES,
                        value="adamw_8bit_cpu",
                        allow_custom_value=True,
                        label="Optimizer (130+ pytorch-optimizer & CPU 8/4-bit)",
                        scale=2,
                    )
                    T.scheduler = gr.Dropdown(
                        choices=SCHEDULER_CHOICES,
                        value="cosine",
                        allow_custom_value=True,
                        label="LR Scheduler",
                        scale=1,
                    )
                with gr.Row():
                    T.lr = gr.Number(value=2e-4, label="Learning Rate", scale=1)
                    T.weight_decay = gr.Slider(0.0, 0.2, value=0.01, step=0.005, label="Weight Decay", scale=1)
                    T.warmup_ratio = gr.Slider(0.0, 0.3, value=0.1, step=0.02, label="Warmup Ratio", scale=1)
                with gr.Row():
                    T.meta_wrapper = gr.Dropdown(
                        choices=META_WRAPPER_CHOICES,
                        value="none",
                        allow_custom_value=True,
                        label="Meta-Optimizer Wrapper",
                        scale=2,
                    )
                    T.use_gc = gr.Checkbox(value=False, label="Gradient Centralization", scale=1)
                with gr.Row(visible=False) as T.also_row:
                    T.also_pi_lr = gr.Number(value=0.1, label="ALSO π Step (γπ)", scale=1)
                    T.also_pi_kl = gr.Number(value=0.01, label="ALSO π KL (λ)", scale=1)

                with gr.Row():
                    T.dtype_choice = gr.Dropdown(
                        choices=["auto (fastest on this CPU)", "bfloat16", "float32"],
                        value="auto (fastest on this CPU)",
                        label="Training Precision",
                    )
                    T.grad_ckpt = gr.Checkbox(value=False, label="Gradient Checkpointing")
                    T.packing = gr.Checkbox(value=False, label="Sequence Packing (SFT)")

                with gr.Accordion("DPO & SFT Extras (Beta · Loss Type · Ref-Free CPU Speed · NEFTune)", open=False):
                    with gr.Row():
                        T.dpo_beta = gr.Slider(0.05, 1.0, value=0.1, step=0.05, label="DPO Beta (β)")
                        T.dpo_loss = gr.Dropdown(
                            choices=DPO_LOSS_CHOICES,
                            value="sigmoid",
                            label="DPO Loss Type",
                        )
                    with gr.Row():
                        T.precompute_ref = gr.Checkbox(value=False, label="Precompute Ref Log-Probs (DPO)")
                        T.ref_free_dpo = gr.Checkbox(value=False, label="Reference-Free DPO (2x Faster CPU)")
                    with gr.Row():
                        T.neftune = gr.Slider(0.0, 15.0, value=5.0, step=1.0, label="NEFTune Noise α (SFT)")
                        T.seed = gr.Number(value=42, precision=0, label="Seed")

                with gr.Accordion("Checkpointing, Step Saves, Optimizer State, Resume & Hub Push", open=True):
                    with gr.Row():
                        T.logging_steps = gr.Slider(1, 50, value=1, step=1, label="Logging Steps")
                        T.save_strategy = gr.Dropdown(
                            choices=["steps", "epoch", "no"],
                            value="steps",
                            label="Save Strategy",
                        )
                        T.save_steps = gr.Slider(1, 200, value=8, step=1, label="Save Steps Interval")
                    with gr.Row():
                        T.hub_strategy = gr.Dropdown(
                            choices=["every_save", "checkpoint", "end"],
                            value="every_save",
                            label="Hub Save Strategy",
                        )
                        T.save_optimizer_state = gr.Checkbox(
                            value=True,
                            label="Save Optimizer & Scheduler States",
                        )
                    T.resume_ckpt = gr.Textbox(
                        label="Resume from Checkpoint (optional)",
                        placeholder="Leave blank, type 'auto', local checkpoint path, or Hub repo ID",
                    )
                    with gr.Row():
                        T.run_name = gr.Textbox(label="Run / Adapter Name", value="bistro-slm-adapter")
                        T.push_hub = gr.Checkbox(value=False, label="Push to Hub (Every Save & End)")
                    with gr.Row():
                        T.hub_model_id = gr.Textbox(
                            label="Target Hub Repo ID",
                            placeholder="username/bistro-slm-lora",
                        )
                        T.private_repo = gr.Checkbox(value=False, label="Private Repository")
                    T.hf_token = gr.Textbox(
                        label="HF Token",
                        type="password",
                        placeholder="hf_... (write token for Hub push; read token for private models/datasets/adapters)",
                    )

                with gr.Accordion("Typed Decision Model Predictor (`FastDecisionModel.predict`)", open=False):
                    T.dec_state = gr.Textbox(
                        label="Decision Input / State",
                        value="Hi, I was charged twice for invoice #4411. Please refund the duplicate today.",
                        lines=2,
                    )
                    T.dec_questions = gr.Textbox(
                        label="Questions Schema JSON (`choice`, `noul`, `score`)",
                        value=SAMPLE_DECISION_QUESTIONS,
                        lines=7,
                    )
                    T.dec_btn = gr.Button("Run Calibrated Decision Prediction ▶", variant="secondary")

                with gr.Accordion("Optimizer & Scheduler Empirical Arena (2D Trajectory & Loss Surface Visualizer)", open=False):
                    with gr.Row():
                        T.arena_surface = gr.Dropdown(
                            choices=["rosenbrock", "rastrigin", "beale", "saddle_valley"],
                            value="rosenbrock",
                            label="Benchmark Loss Surface",
                        )
                        T.arena_lr = gr.Number(value=0.015, label="Arena Step Size (LR)")
                        T.arena_steps = gr.Slider(20, 200, value=75, step=5, label="Arena Steps")
                    with gr.Row():
                        T.arena_opt1 = gr.Dropdown(choices=OPTIMIZER_CHOICES, value="adamw_8bit_cpu", allow_custom_value=True, label="Optimizer 1 (Red)")
                        T.arena_opt2 = gr.Dropdown(choices=OPTIMIZER_CHOICES, value="muon", allow_custom_value=True, label="Optimizer 2 (Gold)")
                    with gr.Row():
                        T.arena_opt3 = gr.Dropdown(choices=OPTIMIZER_CHOICES, value="came", allow_custom_value=True, label="Optimizer 3 (Green)")
                        T.arena_opt4 = gr.Dropdown(choices=OPTIMIZER_CHOICES, value="lion", allow_custom_value=True, label="Optimizer 4 (Violet)")
                    T.arena_btn = gr.Button("Run Empirical Optimizer Trajectory Race ◈", variant="secondary")

                T.hotswap_src = gr.Textbox(
                    label="Hot-Swap Adapter Source (optional)",
                    placeholder="blank = last trained · or Hub repo ID (private OK: uses HF token above) · repo::checkpoint-8",
                    lines=1,
                )
                with gr.Row():
                    T.train_btn = gr.Button("Train Adapter on CPU ▶", variant="primary", scale=3)
                    T.stop_btn = gr.Button("Stop", variant="stop", scale=1)
                    T.hotswap_btn = gr.Button("Hot-Swap to Bistro", variant="secondary", scale=2)

            # ── RIGHT COLUMN: Live 3-Panel TensorBoard SVG, Logs, Row Inspector & Download ──
            with out("nx-sticky"):
                T.chart_html = html_block(render_training_svg([]))
                T.train_log = gr.Textbox(
                    label="Atelier TensorBoard, Row Inspector, Checkpoint & Training Log",
                    value="Select a dataset (or click Inspect Dataset & View Specific Row #), configure SFT / CPT / DPO / Decision / Vision, and click Train Adapter on CPU ▶",
                    lines=10,
                    max_lines=22,
                    interactive=False,
                    elem_classes=["nx-status"],
                )
                init_headers, init_label = get_preview_table_schema("SFT")
                T.preview_table = gr.Dataframe(
                    headers=init_headers,
                    interactive=False,
                    wrap=True,
                    label=init_label,
                )
                with gr.Accordion("Visual Dataset Samples & Adapter Bundle (.zip)", open=False):
                    with gr.Row():
                        T.sample_gallery = gr.Gallery(label="Multimodal Dataset Images", columns=4, height=160)
                        T.zip_out = gr.File(label="Trained Adapter Bundle (.zip)")

        # ── Event Wiring ──────────────────────────────────────────────────────

        def on_trainer_type_change(t_type: str, cur_ds: str, cur_model: str, cur_lr: float):
            headers, table_label = get_preview_table_schema(t_type)
            ds_new, model_new, lr_new = MODE_DEFAULTS[_mode_key(t_type)]
            defaults = list(MODE_DEFAULTS.values())
            ds_upd = gr.update(value=ds_new) if (cur_ds or "") in {d[0] for d in defaults} else gr.update()
            model_upd = gr.update(value=model_new) if (cur_model or "") in {d[1] for d in defaults} else gr.update()
            try:
                lr_is_default = any(abs(float(cur_lr) - d[2]) < 1e-12 for d in defaults)
            except Exception:
                lr_is_default = False
            lr_upd = gr.update(value=lr_new) if lr_is_default else gr.update()
            mode = (t_type or "SFT").upper()
            if "DPO" in mode:
                p_lbl, r_lbl, rj_lbl = "Prompt Col (DPO)", "Chosen Col (DPO)", "Rejected Col (DPO)"
                cpt_emb = False
            elif "CPT" in mode:
                p_lbl, r_lbl, rj_lbl = "Document / Text Col (CPT)", "Unused in CPT", "Unused in CPT"
                cpt_emb = True
            elif "DECISION" in mode:
                p_lbl, r_lbl, rj_lbl = "State / Input Text Col", "Questions / Class Label Col", "Gold Col (Decision)"
                cpt_emb = False
            elif "VISION" in mode:
                p_lbl, r_lbl, rj_lbl = "User Prompt / Instruction Col", "Assistant Caption / Answer Col", "Image Col (auto)"
                cpt_emb = False
            else:
                p_lbl, r_lbl, rj_lbl = "Prompt / Messages / Conv Col", "Completion / Response Col", "Rejected Col (DPO only)"
                cpt_emb = False
            return (
                gr.update(headers=headers, value=[], label=table_label),
                gr.update(label=p_lbl),
                gr.update(label=r_lbl),
                gr.update(label=rj_lbl),
                gr.update(value=cpt_emb),
                ds_upd,
                model_upd,
                lr_upd,
            )

        @guard
        def on_inspect(
            src, h_id, h_sub, h_sp, up_f, pst, max_s, shuf, sd, strm,
            t_type, ct_mode, cl_repo, resp_only, resp_tpl, r_idx,
            p_c, r_c, rj_c, s_c, c_tpl, m_ch, c_rp, tok
        ):
            status, rows, imgs = inspect_and_preview_dataset(
                source_type=src,
                hub_dataset_id=h_id,
                hub_subset=h_sub,
                hub_split=h_sp,
                upload_file=up_f,
                pasted_text=pst,
                max_samples=max_s,
                shuffle_samples=shuf,
                seed=sd,
                streaming=strm,
                trainer_type=t_type,
                chat_template_mode=ct_mode,
                clone_template_repo=cl_repo,
                train_on_responses_only=resp_only,
                response_template=resp_tpl,
                inspect_row_idx=r_idx,
                prompt_col=p_c,
                response_col=r_c,
                rejected_col=rj_c,
                system_col=s_c,
                custom_template_str=c_tpl,
                model_choice=m_ch,
                custom_repo=c_rp,
                hf_token=tok,
            )
            headers, table_label = get_preview_table_schema(t_type)
            return status, gr.update(headers=headers, value=rows, label=table_label), imgs

        @guard
        def on_arena(surf, o1, o2, o3, o4, lr_val, st_val):
            svg_html, summary_txt = run_optimizer_arena_svg(
                opt_list=[o1, o2, o3, o4],
                surface_name=surf,
                lr=float(lr_val),
                steps=int(st_val),
            )
            return svg_html, summary_txt

        @guard
        def on_decision_predict(m_choice, c_repo, st_in, q_json):
            return run_live_decision_prediction(m_choice, c_repo, st_in, q_json)

        @guard
        def on_hotswap(m_choice, c_repo, src, tok, b_dt, b_qt, b_lm, b_attn, b_rope, b_rf, b_trc, b_gguf):
            # Load with the Bistro tab's own settings so its chat reuses this exact model + adapter
            load_kw = dict(
                dtype_choice=b_dt, quant_choice=b_qt, load_mode=b_lm, attn_impl=b_attn,
                rope_mode=b_rope, rope_factor=b_rf, trust_remote_code=b_trc, gguf_file=b_gguf,
            )
            msg, base = hotswap_trained_adapter_to_bistro(m_choice, c_repo, src, tok, load_kwargs=load_kw)
            telem = format_telemetry_html(base, "Trained PEFT loaded")
            status = f"{ENGINE.current.summary()}\n{msg}" if ENGINE.current else msg
            return msg, status, telem, gr.update(value=base)

        T.trainer_type.change(
            on_trainer_type_change,
            [T.trainer_type, T.hub_dataset, T.model_choice, T.lr],
            [
                T.preview_table, T.prompt_col, T.response_col, T.rejected_col, T.train_embeddings_lm_head,
                T.hub_dataset, T.model_choice, T.lr,
            ],
        )

        inspect_inputs = [
            T.source_type, T.hub_dataset, T.hub_subset, T.hub_split,
            T.upload_file, T.pasted_text, T.max_samples, T.shuffle_samples, T.seed, T.streaming,
            T.trainer_type, T.chat_template_mode, T.clone_template_repo,
            T.train_on_responses_only, T.response_template, T.inspect_row_idx,
            T.prompt_col, T.response_col, T.rejected_col, T.system_col, T.custom_tpl,
            T.model_choice, T.custom_repo, T.hf_token,
        ]
        T.inspect_btn.click(
            on_inspect,
            inspect_inputs,
            [T.train_log, T.preview_table, T.sample_gallery],
        )

        T.arena_btn.click(
            on_arena,
            [
                T.arena_surface, T.arena_opt1, T.arena_opt2, T.arena_opt3, T.arena_opt4,
                T.arena_lr, T.arena_steps,
            ],
            [T.chart_html, T.train_log],
        )

        T.dec_btn.click(
            on_decision_predict,
            [T.model_choice, T.custom_repo, T.dec_state, T.dec_questions],
            [T.train_log],
        )

        train_inputs = [
            T.model_choice, T.custom_repo, T.trainer_type, T.peft_method,
            T.source_type, T.hub_dataset, T.hub_subset, T.hub_split,
            T.upload_file, T.pasted_text, T.max_samples, T.shuffle_samples, T.streaming,
            T.chat_template_mode, T.clone_template_repo, T.train_on_responses_only, T.response_template,
            T.eval_mode, T.eval_split_name, T.eval_steps, T.eval_batch_size,
            T.prompt_col, T.response_col, T.rejected_col, T.system_col, T.custom_tpl,
            T.lora_r, T.lora_alpha, T.lora_dropout, T.target_modules, T.layers_scope,
            T.train_embeddings_lm_head, T.embedding_lr,
            T.max_length, T.truncation_mode, T.max_steps, T.num_epochs,
            T.batch_size, T.grad_accum, T.lr, T.optim, T.scheduler,
            T.weight_decay, T.warmup_ratio, T.meta_wrapper, T.use_gc,
            T.dtype_choice, T.grad_ckpt, T.packing, T.neftune,
            T.dpo_beta, T.dpo_loss, T.precompute_ref, T.ref_free_dpo, T.seed,
            T.logging_steps, T.save_strategy, T.save_steps, T.hub_strategy,
            T.save_optimizer_state, T.resume_ckpt,
            T.run_name, T.push_hub, T.hub_model_id, T.hf_token, T.private_repo,
            T.struct_d, T.struct_seed, T.struct_isometric, T.struct_grouping, T.struct_splits,
            T.struct_init, T.struct_diag,
            T.also_pi_lr, T.also_pi_kl,
        ]
        T.optim.change(
            lambda o: gr.update(visible=str(o or "").split()[:1] == ["also"]), T.optim, T.also_row, queue=False,
        )
        T.peft_method.change(
            lambda pm: gr.update(visible=any(k in str(pm) for k in ("GPart", "GAWS")), open=any(k in str(pm) for k in ("GPart", "GAWS"))),
            T.peft_method, T.struct_acc, queue=False,
        )
        T.train_btn.click(
            guard(run_cpu_training),
            train_inputs,
            [T.chart_html, T.train_log, T.zip_out, telem_html_comp],
        )
        T.stop_btn.click(lambda: request_stop_training(), None, None, queue=False)
        T.hotswap_btn.click(
            on_hotswap,
            [
                T.model_choice, T.custom_repo, T.hotswap_src, T.hf_token,
                bistro_ns.dtype_choice, bistro_ns.quant_choice, bistro_ns.load_mode, bistro_ns.attn_impl,
                bistro_ns.rope_mode, bistro_ns.rope_factor, bistro_ns.trust_remote, bistro_ns.gguf_file,
            ],
            [T.train_log, bistro_ns.model_status, telem_html_comp, bistro_ns.custom_repo],
        )

        adv = AD.Advisor("atelier")
        adv.watch(**{k: getattr(T, k) for k in (
            "trainer_type", "peft_method", "lora_r", "lora_alpha", "lora_dropout", "lr", "dpo_beta", "warmup_ratio",
            "train_embeddings_lm_head", "embedding_lr", "ref_free_dpo", "precompute_ref", "optim", "weight_decay",
            "scheduler", "neftune", "packing", "train_on_responses_only", "save_steps", "max_steps", "num_epochs")})
        AD.trainer_rules(adv)
        adv.wire(T.adv_mode, T.adv_box)

    return T
