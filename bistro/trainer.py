"""CPU-Optimized SFT, CPT, DPO, Vision SFT, Classification & Typed Decision Model Trainer.

Features:
- Full TRL & Datasets preprocessing (`bistro/data_pipeline.py`): embedded role/turn parsing, ChatML/Llama-3/Gemma/Zephyr/Alpaca/ShareGPT templates, `trl.clone_chat_template`, zero-disk dataset streaming (`streaming=True`), and single-row inspector
- Completion-Only / Response-Only loss masking (`train_on_responses_only` / `CompletionOnlyDataCollator`) + Seq2Seq encoder-decoder support
- Continued Pretraining (CPT) with `embed_tokens` + `lm_head` adaptation and differential `embedding_learning_rate`
- Vision-Language SFT (`VisionSFTDataCollator`) & CPU-native `FastDecisionModel` (`LocalLLaMA/typed-decisions`, temperature calibration `ECE`, evaluation & live structured decision prediction)
- Validation / Eval splits (`Auto Holdout`, `Built-in test/validation`, custom split) with memory-safe `preprocess_logits_for_metrics` & `compute_metrics` (Token Accuracy & Perplexity)
- Step-interval checkpointing (`save_strategy="steps"`, `save_steps`, `hub_strategy="every_save"`), optimizer state saving (`optimizer.pt`, `scheduler.pt`, `trainer_state.json`), and local/Hub `resume_from_checkpoint`
- Multi-panel TensorBoard-style SVG live telemetry dashboard (Train/Eval Loss, Checkpoint markers, Accuracy/Margin/PPL, LR & Grad Norm)
"""
import gc
import html
import importlib.util
import inspect
import json
import math
import os
import shutil
import time
from collections.abc import Generator
from threading import Event, Thread
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from huggingface_hub import HfApi, snapshot_download
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    TrainerCallback,
)

from .config import (
    ADAPTER_DIR,
    CPU_THREADS,
    EXPORT_DIR,
    FASTEST_TRAIN_DTYPE,
    resolve_repo_id,
)
from .data_pipeline import (
    CPUFastDecisionModel,
    CompletionOnlyDataCollator,
    VisionSFTDataCollator,
    apply_chat_template_preset_to_tokenizer,
    chunk_documents_for_cpt,
    format_single_row_inspection,
    load_dataset_universal,
    preprocess_for_trl_universal,
    render_messages_to_text_dataset,
)
from .engine import ENGINE, _tokenizer_from_file, materialize_and_fix_model
from .muse2_compat import patch_muse2_tokenizer
from .optimizers import CPUALSO, build_custom_optimizer_and_scheduler
from .quant_peft import load_and_mix_peft_adapters, model_footprint_mb
from .telemetry import format_telemetry_html, log_space, ram_telemetry, release_process_ram, seed_everything

TRAIN_STOP_EVENT = Event()
TRAIN_DEVICE = "cpu"   # the Space trains on its CPU; the local edition may set "mps"
LAST_TRAINED_ADAPTER_PATH: str = ""
LAST_DECISION_BUNDLE: dict[str, Any] = {}
# Extra training methods keyed by the first word of `trainer_type` (upper case). Empty on the Space; the local edition
# registers ORPO, CPO, KTO, GRPO, RLOO, reward and process-reward models. A hook may give `dataset(raw_ds, **ctx)` →
# (train_ds, eval_ds, message), `model_cls` + `model_kw`, `task_type`, `head_modules`, and must give `build(ctx)` → trainer.
METHOD_HOOKS: dict[str, dict[str, Any]] = {}
# Local runners may attach lifecycle instrumentation; empty on the hosted Space.
RUN_HOOKS: dict[str, Any] = {}


def request_stop_training():
    TRAIN_STOP_EVENT.set()


# ── 1. Dataset Inspection, Dynamic Column Schema & Single-Row Explorer ────────

def get_preview_table_schema(trainer_type: str = "SFT", proc_cols: list[str] | None = None) -> tuple[list[str], str]:
    """Return dynamic `(headers, table_label)` tailored to the selected `trainer_type` and processed dataset columns."""
    mode = (trainer_type or "SFT").upper()
    cols = set(proc_cols or [])

    if "DPO" in mode or {"prompt", "chosen", "rejected"}.issubset(cols):
        return (
            ["#", "prompt (shared context / history)", "chosen (preferred response y_w)", "rejected (dispreferred response y_l)"],
            "DPO Preference Dataset Preview (prompt · chosen · rejected)",
        )
    if "CPT" in mode or "PRETRAIN" in mode:
        return (
            ["#", "text (raw document + EOS token)", "char_length", "eos_appended"],
            "Continued Pretraining (CPT) Document Preview (text · length · EOS)",
        )
    if "VISION" in mode or "image" in cols:
        return (
            ["#", "image (resolution & mode)", "user multimodal prompt", "assistant target completion"],
            "Vision SFT Multimodal Dataset Preview (image · prompt · completion)",
        )
    if "DECISION" in mode or "CLASSIF" in mode:
        if "class_label" in cols and "state" not in cols:
            return (
                ["#", "input text & candidate classes", "assistant target completion", "class_label"],
                "Classification Dataset Preview (input · target · class_label)",
            )
        return (
            ["#", "state (context / input)", "questions (choice · noul · score schema)", "gold (labels & probabilities)"],
            "Typed Decision / Classification Dataset Preview (state · questions · gold)",
        )
    if "text" in cols and "messages" not in cols:
        return (
            ["#", "text (formatted sequence)", "char_length", "format"],
            "SFT Formatted Text Dataset Preview (text · length · format)",
        )
    return (
        ["#", "context / user turns (messages[:-1])", "assistant target response (messages[-1])", "turn count"],
        "SFT Conversational / Instruction Dataset Preview (context · response · turns)",
    )


def inspect_and_preview_dataset(
    source_type: str,
    hub_dataset_id: str,
    hub_subset: str,
    hub_split: str,
    upload_file: str | None,
    pasted_text: str,
    max_samples: int,
    shuffle_samples: bool,
    seed: int,
    streaming: bool,
    trainer_type: str,
    chat_template_mode: str,
    clone_template_repo: str,
    train_on_responses_only: bool,
    response_template: str,
    inspect_row_idx: int,
    prompt_col: str,
    response_col: str,
    rejected_col: str,
    system_col: str,
    custom_template_str: str,
    model_choice: str = "SmolLM2 135M",
    custom_repo: str = "",
    hf_token: str = "",
) -> tuple[str, list[list[str]], list[Any]]:
    """Load, inspect, preprocess, and return `(detailed_row_and_status_log, preview_table_rows, sample_images)`."""
    raw_ds = load_dataset_universal(
        source_type=source_type,
        hub_dataset_id=hub_dataset_id,
        hub_subset=hub_subset,
        hub_split=hub_split,
        upload_file=upload_file,
        pasted_text=pasted_text,
        max_samples=max_samples,
        shuffle_samples=shuffle_samples,
        seed=seed,
        streaming=streaming,
        hf_token=hf_token,
    )
    raw_cols = list(raw_ds.column_names)

    # Extract any PIL images for visual preview if dataset is multimodal
    sample_images = []
    for c in raw_cols:
        if any(k in c.lower() for k in ("image", "img", "photo", "picture")):
            for i in range(min(8, len(raw_ds))):
                val = raw_ds[i].get(c)
                if hasattr(val, "convert"):
                    sample_images.append(val)
                elif isinstance(val, list) and val and hasattr(val[0], "convert"):
                    sample_images.append(val[0])

    # Load lightweight tokenizer to preview exact chat template & token count
    tok = None
    repo_id = resolve_repo_id(model_choice, custom_repo)
    if repo_id:
        try:
            tok = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True, token=(hf_token or None))
        except Exception:
            tok = None

    proc_ds, status_msg = preprocess_for_trl_universal(
        raw_ds,
        trainer_type=trainer_type,
        prompt_col=prompt_col,
        response_col=response_col,
        rejected_col=rejected_col,
        system_col=system_col,
        custom_template_str=custom_template_str,
        tok=tok,
        chat_template_mode=chat_template_mode,
    )

    p_cols = list(proc_ds.column_names)
    mode = (trainer_type or "SFT").upper()
    eos_tok = getattr(tok, "eos_token", "") or ""
    rows_out: list[list[str]] = []

    for i in range(min(25, len(proc_ds))):
        item = proc_ds[i]
        if "DPO" in mode or all(k in item for k in ("prompt", "chosen", "rejected")):
            rows_out.append([
                str(i),
                str(item.get("prompt", ""))[:360],
                str(item.get("chosen", ""))[:360],
                str(item.get("rejected", ""))[:360],
            ])
        elif "CPT" in mode or "PRETRAIN" in mode:
            txt_v = str(item.get("text", ""))
            has_eos = "✓ EOS" if (eos_tok and txt_v.endswith(eos_tok)) else "raw text"
            rows_out.append([str(i), txt_v[:360], f"{len(txt_v)} chars", has_eos])
        elif "VISION" in mode or "image" in item or "images" in item:
            imgs = item.get("images") or ([item["image"]] if item.get("image") is not None else [])
            img_obj = imgs[0] if imgs else None
            if hasattr(img_obj, "size") and hasattr(img_obj, "mode"):
                img_desc = f"PIL {img_obj.size[0]}×{img_obj.size[1]} ({img_obj.mode})"
            else:
                img_desc = str(type(img_obj).__name__) if img_obj is not None else "no image"
            if "prompt" in item:
                prm, comp = item.get("prompt") or [], item.get("completion") or []
                u_txt = str(prm[-1].get("content", "")) if prm else ""
                a_txt = str(comp[-1].get("content", "")) if comp else ""
            else:
                msgs = item.get("messages", [])
                u_txt = str(msgs[0].get("content", "")) if len(msgs) > 0 else ""
                a_txt = str(msgs[-1].get("content", "")) if len(msgs) > 1 else ""
            rows_out.append([str(i), img_desc, u_txt[:360], a_txt[:360]])
        elif ("DECISION" in mode or "CLASSIF" in mode) and all(k in item for k in ("state", "questions", "gold")):
            st_v = item.get("state", "")
            q_v = item.get("questions", "")
            g_v = item.get("gold", "")
            rows_out.append([
                str(i),
                (json.dumps(st_v, ensure_ascii=False) if isinstance(st_v, (dict, list)) else str(st_v))[:360],
                (json.dumps(q_v, ensure_ascii=False) if isinstance(q_v, (dict, list)) else str(q_v))[:360],
                (json.dumps(g_v, ensure_ascii=False) if isinstance(g_v, (dict, list)) else str(g_v))[:360],
            ])
        elif "class_label" in item and "messages" in item:
            msgs = item["messages"]
            u_turns = str(msgs[0].get("content", "")) if msgs else ""
            a_turn = str(msgs[-1].get("content", "")) if len(msgs) > 1 else ""
            rows_out.append([str(i), u_turns[:360], a_turn[:360], f"class: {item['class_label']}"])
        elif "messages" in item and isinstance(item["messages"], list):
            msgs = item["messages"]
            u_turns = " | ".join(f"[{m['role']}]: {m['content']}" for m in msgs[:-1]) if len(msgs) > 1 else str(msgs[0].get("content", ""))
            a_turn = f"[{msgs[-1]['role']}]: {msgs[-1]['content']}" if len(msgs) > 1 else ""
            rows_out.append([str(i), u_turns[:360], a_turn[:360], f"{len(msgs)} turns"])
        elif "text" in item and len(p_cols) == 1:
            txt_v = str(item.get("text", ""))
            rows_out.append([str(i), txt_v[:360], f"{len(txt_v)} chars", "text"])
        else:
            c1 = p_cols[0] if len(p_cols) > 0 else ""
            c2 = p_cols[1] if len(p_cols) > 1 else ""
            c3 = p_cols[2] if len(p_cols) > 2 else ""
            v1 = json.dumps(item[c1], ensure_ascii=False) if isinstance(item.get(c1), (list, dict)) else str(item.get(c1, ""))
            v2 = json.dumps(item[c2], ensure_ascii=False) if isinstance(item.get(c2), (list, dict)) else str(item.get(c2, ""))
            v3 = json.dumps(item[c3], ensure_ascii=False) if isinstance(item.get(c3), (list, dict)) else str(item.get(c3, ""))
            rows_out.append([str(i), v1[:360], v2[:360], v3[:360]])

    row_detail = format_single_row_inspection(
        raw_ds=raw_ds,
        proc_ds=proc_ds,
        row_idx=int(inspect_row_idx or 0),
        tok=tok,
        chat_template_mode=chat_template_mode,
        train_on_responses_only=bool(train_on_responses_only),
        response_template=response_template,
    )
    full_status = (
        f"{status_msg} · streaming={streaming} · shuffled={shuffle_samples} (seed={seed})\n"
        f"{row_detail}"
    )
    log_space("DATA", f"{status_msg} | row_inspected={inspect_row_idx}")
    return full_status, rows_out, sample_images


# ── 2. TensorBoard-Style Multi-Panel SVG Telemetry Renderer ───────────────────

def render_training_svg(metrics: list[dict[str, float]], title: str = "SFT / CPT / DPO / Decision Telemetry") -> str:
    """Render a 3-panel Constructivist TensorBoard-style SVG dashboard:
    Panel 1: Train Loss (Raw + EMA), Validation/Eval Loss, and Saved Checkpoint Markers
    Panel 2: Token Accuracy / Eval Perplexity / DPO Reward Margin / Decision Accuracy
    Panel 3: Learning Rate Trajectory & Gradient L2 Norm
    """
    if not metrics:
        return """
        <div class="nx-svg-wrap">
          <svg viewBox="0 0 820 230" width="100%" height="230" xmlns="http://www.w3.org/2000/svg">
            <rect width="820" height="230" fill="#0d0907" stroke="#c1272d" stroke-width="1.5"/>
            <line x1="0" y1="115" x2="820" y2="115" stroke="#2c1d16" stroke-dasharray="4,4"/>
            <line x1="295" y1="0" x2="295" y2="230" stroke="#2c1d16" stroke-dasharray="3,3"/>
            <line x1="560" y1="0" x2="560" y2="230" stroke="#2c1d16" stroke-dasharray="3,3"/>
            <text x="410" y="108" fill="#d4af37" font-family="JetBrains Mono, monospace" font-size="13" text-anchor="middle" letter-spacing="2">
              ATELIER TENSORBOARD · AWAITING TRAINING STREAM
            </text>
            <text x="410" y="132" fill="#8c7a6b" font-family="JetBrains Mono, monospace" font-size="11" text-anchor="middle">
              Panel 1: Train &amp; Eval Loss + Checkpoints · Panel 2: Accuracy / PPL / Margin · Panel 3: LR &amp; Grad Norm
            </text>
          </svg>
        </div>
        """

    # Separate train step metrics, eval metrics, and checkpoint events
    train_pts = [m for m in metrics if "loss" in m]
    eval_pts = [m for m in metrics if "eval_loss" in m]
    ckpt_steps = [int(m["ckpt_step"]) for m in metrics if "ckpt_step" in m]

    max_step = max([m.get("step", 1) for m in metrics] + [1])

    def _x_map(step_val: float, x0: float, w: float) -> float:
        if max_step <= 1:
            return x0 + w / 2
        return x0 + ((step_val - 1.0) / max(1.0, max_step - 1.0)) * w

    # ── PANEL 1: Train Loss + EMA + Eval Loss + Checkpoint Flags (x: 42..275) ──
    p1_x0, p1_w, p_y0, p_h = 42.0, 232.0, 32.0, 158.0
    all_losses = [m["loss"] for m in train_pts] + [m["eval_loss"] for m in eval_pts]
    l_min = min(all_losses) if all_losses else 0.0
    l_max = max(all_losses) if all_losses else 1.0
    if abs(l_max - l_min) < 1e-5:
        l_max = l_min + 1.0

    def _y_loss(v: float) -> float:
        return p_y0 + p_h - ((v - l_min) / (l_max - l_min)) * p_h

    raw_loss_poly = " ".join(f"{_x_map(m['step'], p1_x0, p1_w):.1f},{_y_loss(m['loss']):.1f}" for m in train_pts)
    # EMA smoothed loss (beta=0.6)
    ema_pts = []
    ema_v = train_pts[0]["loss"] if train_pts else 0.0
    for m in train_pts:
        ema_v = 0.6 * ema_v + 0.4 * m["loss"]
        ema_pts.append(f"{_x_map(m['step'], p1_x0, p1_w):.1f},{_y_loss(ema_v):.1f}")
    ema_poly = " ".join(ema_pts)

    eval_poly = " ".join(f"{_x_map(m['step'], p1_x0, p1_w):.1f},{_y_loss(m['eval_loss']):.1f}" for m in eval_pts)
    eval_circles = "".join(
        f'<circle cx="{_x_map(m["step"], p1_x0, p1_w):.1f}" cy="{_y_loss(m["eval_loss"]):.1f}" r="3.5" fill="#3ecfe0" stroke="#0d0907" stroke-width="1"/>'
        for m in eval_pts
    )
    ckpt_lines = "".join(
        f'<line x1="{_x_map(s, p1_x0, p1_w):.1f}" y1="{p_y0}" x2="{_x_map(s, p1_x0, p1_w):.1f}" y2="{p_y0 + p_h}" stroke="#d4af37" stroke-width="1.2" stroke-dasharray="3,2"/>'
        f'<text x="{_x_map(s, p1_x0, p1_w):.1f}" y="{p_y0 + 10}" fill="#d4af37" font-family="JetBrains Mono" font-size="8.5" text-anchor="middle">💾{s}</text>'
        for s in ckpt_steps
    )

    # ── PANEL 2: Token Acc / Reward Margin / Eval Accuracy (x: 318..542) ──
    p2_x0, p2_w = 318.0, 224.0
    has_margin = any("margin" in m for m in train_pts)
    p2_pts = []
    for m in train_pts:
        if has_margin and "margin" in m:
            p2_pts.append((m["step"], m["margin"]))
        elif "acc" in m:
            p2_pts.append((m["step"], m["acc"] * 100.0))
    for m in eval_pts:
        if not p2_pts and "eval_acc" in m:
            p2_pts.append((m["step"], m["eval_acc"] * 100.0))

    p2_vals = [v for _, v in p2_pts] if p2_pts else [0.0, 1.0]
    v2_min, v2_max = min(p2_vals), max(p2_vals)
    if abs(v2_max - v2_min) < 1e-5:
        v2_max = v2_min + 1.0

    def _y_p2(v: float) -> float:
        return p_y0 + p_h - ((v - v2_min) / (v2_max - v2_min)) * p_h

    p2_poly = " ".join(f"{_x_map(s, p2_x0, p2_w):.1f},{_y_p2(v):.1f}" for s, v in p2_pts)
    p2_label = "DPO MARGIN (β Δlogπ)" if has_margin else "TOKEN / EVAL ACC (%)"
    last_p2_val = f"{p2_vals[-1]:+.3f}" if has_margin else f"{p2_vals[-1]:.1f}%"

    # ── PANEL 3: Learning Rate & Grad Norm (x: 584..802) ──
    p3_x0, p3_w = 584.0, 218.0
    lr_pts = [(m["step"], m.get("lr", 0.0)) for m in train_pts if "lr" in m]
    gn_pts = [(m["step"], m.get("grad_norm", 0.0)) for m in train_pts if "grad_norm" in m]

    lr_vals = [v for _, v in lr_pts] if lr_pts else [0.0, 1e-4]
    lr_min, lr_max = min(lr_vals), max(lr_vals)
    if abs(lr_max - lr_min) < 1e-12:
        lr_max = lr_min + 1e-4

    gn_vals = [v for _, v in gn_pts] if gn_pts else [0.0, 1.0]
    gn_min, gn_max = min(gn_vals), max(gn_vals)
    if abs(gn_max - gn_min) < 1e-6:
        gn_max = gn_min + 1.0

    lr_poly = " ".join(
        f"{_x_map(s, p3_x0, p3_w):.1f},{p_y0 + p_h - ((v - lr_min) / (lr_max - lr_min)) * p_h:.1f}"
        for s, v in lr_pts
    )
    gn_poly = " ".join(
        f"{_x_map(s, p3_x0, p3_w):.1f},{p_y0 + p_h - ((v - gn_min) / (gn_max - gn_min)) * p_h:.1f}"
        for s, v in gn_pts
    )

    last_loss_str = f"{train_pts[-1]['loss']:.4f}" if train_pts else "-"
    last_eval_str = f" · eval={eval_pts[-1]['eval_loss']:.4f}" if eval_pts else ""
    last_gn_str = f"{gn_vals[-1]:.2f}" if gn_pts else "-"

    return f"""
    <div class="nx-svg-wrap">
      <svg viewBox="0 0 820 230" width="100%" height="230" xmlns="http://www.w3.org/2000/svg">
        <rect width="820" height="230" fill="#0d0907" stroke="#c1272d" stroke-width="1.5"/>
        <!-- Panel Frames -->
        <rect x="{p1_x0}" y="{p_y0}" width="{p1_w}" height="{p_h}" fill="#140d0a" stroke="#2c1d16" stroke-width="1"/>
        <rect x="{p2_x0}" y="{p_y0}" width="{p2_w}" height="{p_h}" fill="#140d0a" stroke="#2c1d16" stroke-width="1"/>
        <rect x="{p3_x0}" y="{p_y0}" width="{p3_w}" height="{p_h}" fill="#140d0a" stroke="#2c1d16" stroke-width="1"/>

        <!-- Titles -->
        <text x="{p1_x0}" y="20" fill="#f5ead6" font-family="JetBrains Mono, monospace" font-size="10" font-weight="bold">
          LOSS ({last_loss_str}{last_eval_str})
        </text>
        <text x="{p2_x0}" y="20" fill="#7ee081" font-family="JetBrains Mono, monospace" font-size="10" font-weight="bold">
          {p2_label}: {last_p2_val}
        </text>
        <text x="{p3_x0}" y="20" fill="#d4af37" font-family="JetBrains Mono, monospace" font-size="10" font-weight="bold">
          LR (gold) &amp; ‖∇‖={last_gn_str} (orange)
        </text>

        <!-- Panel 1: Loss & Eval Loss + Checkpoints -->
        <text x="{p1_x0 - 4}" y="{p_y0 + 9}" fill="#8c7a6b" font-family="JetBrains Mono" font-size="8.5" text-anchor="end">{l_max:.2f}</text>
        <text x="{p1_x0 - 4}" y="{p_y0 + p_h}" fill="#8c7a6b" font-family="JetBrains Mono" font-size="8.5" text-anchor="end">{l_min:.2f}</text>
        {ckpt_lines}
        {f'<polyline fill="none" stroke="#c1272d" stroke-opacity="0.38" stroke-width="1.2" points="{raw_loss_poly}"/>' if len(train_pts) > 1 else ''}
        {f'<polyline fill="none" stroke="#ff5252" stroke-width="2.2" points="{ema_poly}"/>' if len(train_pts) > 1 else ''}
        {f'<polyline fill="none" stroke="#3ecfe0" stroke-width="2.0" stroke-dasharray="4,2" points="{eval_poly}"/>' if len(eval_pts) > 1 else ''}
        {eval_circles}

        <!-- Panel 2: Acc / Margin -->
        <text x="{p2_x0 - 4}" y="{p_y0 + 9}" fill="#8c7a6b" font-family="JetBrains Mono" font-size="8.5" text-anchor="end">{v2_max:.1f}</text>
        <text x="{p2_x0 - 4}" y="{p_y0 + p_h}" fill="#8c7a6b" font-family="JetBrains Mono" font-size="8.5" text-anchor="end">{v2_min:.1f}</text>
        {f'<polyline fill="none" stroke="#7ee081" stroke-width="2.0" points="{p2_poly}"/>' if len(p2_pts) > 1 else ''}

        <!-- Panel 3: LR & Grad Norm -->
        {f'<polyline fill="none" stroke="#d4af37" stroke-width="1.8" points="{lr_poly}"/>' if len(lr_pts) > 1 else ''}
        {f'<polyline fill="none" stroke="#ff8552" stroke-width="1.5" stroke-dasharray="3,2" points="{gn_poly}"/>' if len(gn_pts) > 1 else ''}

        <!-- Footer -->
        <text x="410" y="214" fill="#a89482" font-family="JetBrains Mono, monospace" font-size="10" text-anchor="middle">
          {html.escape(title)} · Step {max_step} · Red=Train Loss (EMA) · Cyan=Eval Loss · Gold💾=Saved Checkpoint
        </text>
      </svg>
    </div>
    """


# ── 3. Live Callback with Step-Interval Hub Checkpoint Pusher ─────────────────

class _LiveStreamCallback(TrainerCallback):
    """Captures train/eval metrics, enforces Stop button, and pushes step-interval checkpoints + optimizer states."""

    def __init__(
        self,
        metrics_store: list[dict[str, float]],
        log_lines: list[str],
        start_t: float,
        push_to_hub: bool = False,
        hub_model_id: str = "",
        hub_strategy: str = "every_save",
        hf_token: str = "",
        private_repo: bool = False,
        save_optimizer_state: bool = True,
        report_ppl: bool = True,
    ):
        self.metrics_store = metrics_store
        # perplexity = exp(loss) only for a cross-entropy loss (not DFT's −p·log p)
        self.report_ppl = bool(report_ppl)
        self.log_lines = log_lines
        self.start_t = start_t
        self.last_step_t = start_t
        self.push_to_hub = push_to_hub
        self.hub_model_id = (hub_model_id or "").strip()
        self.hub_strategy = (hub_strategy or "every_save").lower()
        self.hf_token = (hf_token or os.environ.get("HF_TOKEN") or "").strip()
        self.private_repo = bool(private_repo)
        self.save_optimizer_state = bool(save_optimizer_state)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        now = time.time()
        elapsed = now - self.start_t
        step_dt = max(0.01, now - self.last_step_t)
        self.last_step_t = now
        step = int(state.global_step or len(self.metrics_store) + 1)

        # Check if this is an Evaluation log entry
        if "eval_loss" in logs:
            ev_loss = float(logs["eval_loss"])
            ev_ppl = float(logs.get("eval_perplexity", math.exp(min(20.0, ev_loss))))
            ev_acc = float(logs.get("eval_token_acc", logs.get("eval_accuracy", 0.0)))
            entry: dict[str, float] = {"step": step, "eval_loss": ev_loss}
            if self.report_ppl:
                entry["eval_ppl"] = ev_ppl
            if ev_acc > 0:
                entry["eval_acc"] = ev_acc
            self.metrics_store.append(entry)
            ppl_txt = f" · perplexity={ev_ppl:.2f}" if self.report_ppl else ""
            line = f"[{elapsed:6.1f}s] 🧪 EVAL @ step {step} · eval_loss={ev_loss:.4f}{ppl_txt}" + (
                f" · eval_acc={ev_acc * 100:.1f}%" if ev_acc > 0 else ""
            )
            self.log_lines.append(line)
            log_space("EVAL", line)
            return

        loss = logs.get("loss", logs.get("train_loss"))
        if loss is None:
            return

        entry = {"step": step, "loss": float(loss)}
        if "learning_rate" in logs:
            entry["lr"] = float(logs["learning_rate"])
        if "grad_norm" in logs:
            entry["grad_norm"] = float(logs["grad_norm"])

        acc = logs.get("rewards/accuracies", logs.get("mean_token_accuracy"))
        if acc is not None:
            entry["acc"] = float(acc)
        margin = logs.get("rewards/margins")
        if margin is not None:
            entry["margin"] = float(margin)

        self.metrics_store.append(entry)
        lr_s = f" · lr={entry['lr']:.2e}" if "lr" in entry else ""
        gn_s = f" · ‖∇‖={entry['grad_norm']:.2f}" if "grad_norm" in entry else ""
        acc_s = f" · acc={entry['acc']:.3f}" if "acc" in entry else ""
        m_s = f" · margin={entry['margin']:+.3f}" if "margin" in entry else ""
        line = f"[{elapsed:6.1f}s] step {step}/{state.max_steps} ({step_dt:.2f}s/step) · loss={float(loss):.4f}{lr_s}{gn_s}{acc_s}{m_s}"
        self.log_lines.append(line)
        log_space("TRAIN", line)
        if TRAIN_STOP_EVENT.is_set():
            control.should_training_stop = True

    def on_save(self, args, state, control, **kwargs):
        step = int(state.global_step)
        ckpt_dir = os.path.join(args.output_dir, f"checkpoint-{step}")
        elapsed = time.time() - self.start_t
        self.metrics_store.append({"step": step, "ckpt_step": float(step)})

        # Optionally prune optimizer.pt if user unchecked `save_optimizer_state`
        if not self.save_optimizer_state and os.path.isdir(ckpt_dir):
            for fname in ("optimizer.pt", "optimizer.bin"):
                p = os.path.join(ckpt_dir, fname)
                if os.path.exists(p):
                    try:
                        os.remove(p)
                    except Exception:
                        pass

        has_opt = os.path.exists(os.path.join(ckpt_dir, "optimizer.pt"))
        msg = f"[{elapsed:6.1f}s] 💾 Saved checkpoint-{step} (optimizer_state={has_opt}) at `{ckpt_dir}`"

        # If push_to_hub + every_save/checkpoint is active, push mid-training checkpoint to Hub immediately!
        if self.push_to_hub and self.hub_model_id and self.hf_token and self.hub_strategy in ("every_save", "checkpoint", "all_checkpoints"):
            try:
                api = HfApi(token=self.hf_token)
                target_repo = self.hub_model_id
                if "/" not in target_repo:
                    uname = api.whoami().get("name", "user")
                    target_repo = f"{uname}/{target_repo}"
                api.create_repo(repo_id=target_repo, repo_type="model", private=self.private_repo, exist_ok=True)
                if os.path.isdir(ckpt_dir):
                    # Upload both to root (latest weights) and `checkpoint-{step}/` subfolder (for resumable training!)
                    api.upload_folder(
                        repo_id=target_repo,
                        folder_path=ckpt_dir,
                        path_in_repo=f"checkpoint-{step}",
                        repo_type="model",
                        commit_message=f"Save mid-training checkpoint-{step} (step {step})",
                    )
                    msg += f" → Pushed `checkpoint-{step}` to Hub `{target_repo}`!"
            except Exception as e:
                msg += f" (Hub ckpt push warning: {e})"

        self.log_lines.append(msg)
        log_space("CKPT", msg)

    def on_step_end(self, args, state, control, **kwargs):
        if TRAIN_STOP_EVENT.is_set():
            control.should_training_stop = True


# ── 4. Helper Functions for PEFT, CPU QLoRA, Evaluation & Checkpoint Resume ───

def _discover_linear_modules(model: nn.Module, include_embeddings: bool = False) -> list[str]:
    names = set()
    skip = {"lm_head", "embed_tokens", "wte", "wpe", "shared"} if not include_embeddings else set()
    # PEFT forbids LoRA on Mamba/SSM `out_proj` / `conv1d` (Falcon-H1, Granite-Hybrid, Mamba, Jamba, Bamba, Zamba…)
    if _is_ssm_model(model):
        skip = skip | _MAMBA_INCOMPATIBLE
    for n, m in model.named_modules():
        if isinstance(m, nn.Linear) or m.__class__.__name__ == "Conv1D":
            leaf = n.split(".")[-1]
            if leaf not in skip:
                names.add(leaf)
    return sorted(names)


_MAMBA_INCOMPATIBLE = {"out_proj", "conv1d"}


def _is_ssm_model(model: nn.Module) -> bool:
    mt = str(getattr(getattr(model, "config", None), "model_type", "")).lower()
    if any(k in mt for k in ("mamba", "falcon_h1", "falcon_mamba", "jamba", "bamba", "zamba", "granitemoehybrid", "nemotron_h")):
        return True
    return any("mamba" in m.__class__.__name__.lower() for m in model.modules())


def _patch_structured_checkpointing(trainer: Any, tok: Any) -> None:
    """GPart / GAWS checkpoints hold only θ / G (+ any trainable embeddings) in safetensors, never the frozen base:
    `Trainer._save` writes the adapter, and `_load_from_checkpoint` restores it into the live wrappers on resume."""
    from transformers.trainer import TRAINING_ARGS_NAME

    from .structured_adapters import load_structured, save_structured

    def _save(output_dir: str | None = None, state_dict: dict | None = None) -> None:
        out = output_dir or trainer.args.output_dir
        os.makedirs(out, exist_ok=True)
        save_structured(trainer.model, out)
        try:
            tok.save_pretrained(out)
        except Exception:
            pass
        torch.save(trainer.args, os.path.join(out, TRAINING_ARGS_NAME))

    def _load_from_checkpoint(resume_from_checkpoint: str, model: nn.Module | None = None) -> None:
        load_structured(model if model is not None else trainer.model, resume_from_checkpoint, freeze=False)

    trainer._save = _save
    trainer._load_from_checkpoint = _load_from_checkpoint


def _safe_get_peft_model(model: nn.Module, peft_cfg: Any) -> nn.Module:
    """`get_peft_model` with automatic recovery from PEFT's Mamba/SSM target-module compatibility errors."""
    from peft import get_peft_model

    try:
        return get_peft_model(model, peft_cfg)
    except ValueError as e:
        if "ncompatible" not in str(e):
            raise
        tm = getattr(peft_cfg, "target_modules", None)
        if isinstance(tm, (set, list, tuple)):
            cleaned = [t for t in tm if t not in _MAMBA_INCOMPATIBLE]
            if cleaned:
                peft_cfg.target_modules = set(cleaned) if isinstance(tm, set) else cleaned
                for attr in ("feedforward_modules",):
                    ff = getattr(peft_cfg, attr, None)
                    if isinstance(ff, (set, list, tuple)):
                        setattr(peft_cfg, attr, type(ff)(t for t in ff if t not in _MAMBA_INCOMPATIBLE))
                log_space("PEFT", f"Dropped Mamba-incompatible LoRA targets {sorted(_MAMBA_INCOMPATIBLE)}; retrying.")
                return get_peft_model(model, peft_cfg)
        raise


def _resolve_layers_to_transform(model: nn.Module, layers_scope: str) -> list[int] | None:
    if isinstance(layers_scope, (list, dict)):
        cfg = getattr(model, 'config', None)
        n = int(getattr(cfg, 'num_hidden_layers', getattr(cfg, 'n_layer', 0)))
        if isinstance(layers_scope, dict):
            start, end = int(layers_scope.get('start', 0)), int(layers_scope.get('end', n))
            indices = list(range(start, end))
        else:
            indices = layers_scope
        if not indices or any(not isinstance(i, int) or i < 0 or i >= n for i in indices):
            raise ValueError(f'Layer indices must lie within 0–{n - 1}.')
        return sorted(set(indices))
    scope = (layers_scope or "all").lower()
    if "all" in scope:
        return None
    cfg = getattr(model, "config", None)
    n_layers = getattr(cfg, "num_hidden_layers", getattr(cfg, "n_layer", 0))
    if not n_layers or n_layers < 4:
        return None
    if "quarter" in scope or "25%" in scope:
        start = max(1, int(n_layers * 0.75))
        return list(range(start, n_layers))
    if "half" in scope or "50%" in scope:
        start = max(1, n_layers // 2)
        return list(range(start, n_layers))
    return None


_DECISION_EVAL_N = 32
_DECISION_CFG_FILE = "bistro_decision_config.json"
_LEGACY_DECISION_CFG_FILE = "unsloth_decision_config.json"
TRAIN_META_FILE = "bistro_train_meta.json"
_VISION_TOWER_KEYS = ("vision_model", "vision_tower", "visual", "vision_encoder", "image_encoder", "vision_embed")


def _ties_embeddings(model: nn.Module) -> bool:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return False
    try:
        cfg = cfg.get_text_config()
    except Exception:
        pass
    if not getattr(cfg, "tie_word_embeddings", False):
        return False
    try:
        return model.get_input_embeddings().weight is model.get_output_embeddings().weight
    except Exception:
        return False


def _vision_tower_regex(model: nn.Module) -> str | None:
    """PEFT `exclude_modules` regex covering the model's vision encoder, if it has one."""
    present = {k for n, _ in model.named_modules() for k in _VISION_TOWER_KEYS if k in n.split(".")}
    return rf".*\.({'|'.join(sorted(present))})\..*" if present else None


def _supported_dpo_loss_types() -> set[str]:
    """Loss types accepted by the installed TRL (parsed from `DPOConfig.loss_type`'s help text)."""
    import re as _re

    from trl import DPOConfig

    try:
        help_txt = DPOConfig.__dataclass_fields__["loss_type"].metadata.get("help", "")
        found = set(_re.findall(r"`'([a-z_]+)'`", help_txt))
        if found:
            return found
    except Exception:
        pass
    return {"sigmoid", "hinge", "ipo", "robust", "bco_pair", "sppo_hard", "nca_pair"}


def _reference_free_dpo_cls(base_cls: type) -> type:
    """DPOTrainer whose reference log-probs are all zero (TRL ≥ 1.0 dropped `reference_free`): the loss then depends
    on the policy alone and no reference forward pass ever runs (~2x faster CPU steps, no reference model in RAM)."""

    class _RefFreeDPOTrainer(base_cls):
        def _precompute_ref_logps(self, dataset, name, batch_size):
            n = len(dataset)
            return dataset.add_column("ref_chosen_logps", [0.0] * n).add_column("ref_rejected_logps", [0.0] * n)

    return _RefFreeDPOTrainer


def _sft_supports_dft() -> bool:
    """Whether the installed TRL's `SFTConfig` takes `loss_type="dft"` (TRL ≥ 0.22)."""
    try:
        from trl import SFTConfig

        fld = SFTConfig.__dataclass_fields__.get("loss_type")
        return fld is not None and "dft" in f"{fld.metadata.get('choices', '')} {fld.metadata.get('help', '')}"
    except Exception:
        return False


def _find_also(opt: Any) -> CPUALSO | None:
    """The `CPUALSO` inside Accelerate's and the meta-wrappers' optimizer wrappers, if any."""
    for _ in range(5):
        if isinstance(opt, CPUALSO):
            return opt
        opt = next((getattr(opt, a) for a in ("optimizer", "base_optimizer") if getattr(opt, a, None) is not None), None)
        if opt is None:
            break
    return None


def _token_logps(outputs: Any, labels: torch.Tensor | None) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Target-token log-probs `[B, L]` (0 where masked) and the label mask, from TRL's fused-head outputs or, with an
    older TRL, from the full logits."""
    if getattr(outputs, "log_probs", None) is not None:
        return outputs.log_probs, outputs.label_mask
    logits = getattr(outputs, "logits", None)
    if logits is None or labels is None:
        return None, None
    lab = labels[:, 1:]
    mask = lab != -100
    lp = torch.log_softmax(logits[:, :-1].float(), dim=-1).gather(-1, lab.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return lp.masked_fill(~mask, 0.0), mask


class _RowIndexCollator:
    """Carries each row's `bistro_idx` past a collator that only batches model inputs."""

    def __init__(self, inner: Any):
        self.inner = inner

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        idx = [ex.pop("bistro_idx") for ex in examples] if examples and "bistro_idx" in examples[0] else None
        batch = self.inner(examples)
        if idx is not None:
            batch["bistro_idx"] = torch.tensor(idx, dtype=torch.long)
        return batch


def _bistro_sft_cls(base_cls: type, dft: bool, dft_native: bool) -> type:
    """SFTTrainer whose token loss is DFT when the installed TRL lacks `loss_type="dft"`, and whose rows are weighted
    by ALSO's π (rows carry their dataset index in `bistro_idx`)."""

    class _BistroSFTTrainer(base_cls):
        def _set_signature_columns_if_needed(self):
            super()._set_signature_columns_if_needed()
            if self._signature_columns is not None and "bistro_idx" not in self._signature_columns:
                self._signature_columns = list(self._signature_columns) + ["bistro_idx"]

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            idx = inputs.pop("bistro_idx", None)
            also = _find_also(self.optimizer) if (idx is not None and model.training) else None
            if also is not None and also.pi is None:
                also = None
            if not ((dft and not dft_native) or also is not None):
                return super().compute_loss(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)
            # TRL's `return_outputs=True` re-runs the model under no_grad, so read the live forward output with a hook
            seen: list[Any] = []
            hook = model.register_forward_hook(lambda _m, _a, out: seen.append(out))
            try:
                res = super().compute_loss(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)
            finally:
                hook.remove()
            loss, outputs = res if return_outputs else (res, None)
            live = [o for o in seen if getattr(o, "log_probs", None) is not None] or [o for o in seen if getattr(o, "logits", None) is not None]
            live = next((o for o in live if getattr(getattr(o, "log_probs", None), "requires_grad", False)
                         or getattr(getattr(o, "logits", None), "requires_grad", False)), live[0] if live else None)
            if live is not None:
                lp, mask = _token_logps(live, inputs.get("labels"))
                if lp is not None:
                    nll = -lp
                    # DFT (Wu et al. 2025): each token's loss times its own detached probability, −sg(p)·log p
                    obj = nll * lp.exp().detach() if dft else nll
                    trl_tok = nll if (dft and not dft_native) else obj  # the per-token loss TRL already summed
                    n = torch.as_tensor(num_items_in_batch if num_items_in_batch is not None else mask.sum()).clamp(min=1)
                    rows = obj.sum(-1)
                    w = torch.ones_like(rows)
                    if also is not None:
                        w = also.weights(idx).to(rows)
                        also.observe(idx, rows / mask.sum(-1).clamp(min=1))
                    target, plain = (w * rows).sum() / n, rows.sum() / n
                    # gradient of the weighted objective (plus TRL's extra terms); logged value stays unweighted
                    loss = loss + (target - trl_tok.sum() / n) - (target - plain).detach()
            return (loss, outputs) if return_outputs else loss

    return _BistroSFTTrainer


def _remote_param_count(repo_id: str, token: str | None) -> int:
    """Parameter count from the repo's safetensors headers (HTTP range reads, no weight download); 0 if unknown."""
    try:
        from huggingface_hub import get_safetensors_metadata

        return int(sum(get_safetensors_metadata(repo_id, token=token).parameter_count.values()))
    except Exception:
        return 0


def _has_fused_head_backbone(model: nn.Module) -> bool:
    """TRL's fused LM head runs `model.base_model(...)` and projects its `last_hidden_state` through
    `get_output_embeddings()`; bespoke / synthesized architectures often expose neither."""
    base = getattr(model, "base_model", None)
    try:
        head = model.get_output_embeddings()
    except Exception:
        head = None
    if base is None or base is model or getattr(head, "weight", None) is None:
        return False
    try:
        dev = next(model.parameters()).device
        with torch.no_grad():
            out = base(input_ids=torch.tensor([[0, 1]], device=dev), use_cache=False)
        return getattr(out, "last_hidden_state", None) is not None
    except Exception:
        return False


def _add_hf_model_hooks(model: nn.Module) -> None:
    """Give plain `nn.Module` checkpoints the few `PreTrainedModel` hooks PEFT, TRL and `Trainer` call on them."""
    import types

    def _num_parameters(self, only_trainable: bool = False, exclude_embeddings: bool = False) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad or not only_trainable)

    for name, fn in (
        ("add_model_tags", lambda self, tags: None),
        ("tie_weights", lambda self, *a, **k: None),
        ("num_parameters", _num_parameters),
    ):
        if not callable(getattr(model, name, None)):
            setattr(model, name, types.MethodType(fn, model))
    if not hasattr(model, "main_input_name"):
        model.main_input_name = "input_ids"
    if not hasattr(model, "is_gradient_checkpointing"):
        model.is_gradient_checkpointing = False
    if not isinstance(getattr(model, "warnings_issued", None), dict):
        model.warnings_issued = {}

    vocab = int(getattr(getattr(model, "config", None), "vocab_size", 0) or 0)
    embs = [m for m in model.modules() if isinstance(m, nn.Embedding)]
    heads = [m for m in model.modules() if isinstance(m, nn.Linear) and vocab and m.out_features == vocab]
    emb = next((m for m in embs if vocab and m.num_embeddings == vocab), max(embs, key=lambda m: m.num_embeddings, default=None))
    head = heads[-1] if heads else None
    for name, mod in (("get_input_embeddings", emb), ("get_output_embeddings", head)):
        try:
            getattr(model, name)()
        except Exception:
            setattr(model, name, types.MethodType(lambda self, _m=mod: _m, model))


def _serve_fused_lm_head_from_logits(model: nn.Module) -> None:
    """Answer TRL's `fused_lm_head=True` calls from the model's own full logits (for models without a standard
    backbone), returning the same per-token log-probs / entropy / top-1 fields TRL's losses and metrics read."""
    import types

    import torch.nn.functional as F
    from trl.trainer.utils import FusedCausalLMOutput

    plain_forward = type(model).forward.__get__(model)
    params = inspect.signature(type(model).forward).parameters
    takes_any = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())

    def _call(*args: Any, **kwargs: Any) -> Any:
        if not takes_any:
            kwargs = {k: v for k, v in kwargs.items() if k in params}
        return plain_forward(*args, **kwargs)

    def _forward(self, *args, fused_lm_head=False, labels=None, shift_labels=None, num_items_in_batch=None, **kwargs):
        if not fused_lm_head:
            for k, v in (("labels", labels), ("shift_labels", shift_labels), ("num_items_in_batch", num_items_in_batch)):
                if v is not None:
                    kwargs[k] = v
            return _call(*args, **kwargs)
        kwargs["use_cache"] = False
        out = _call(*args, **kwargs)
        logits = out.logits if hasattr(out, "logits") else out[0]
        if shift_labels is None:
            logits, labels = logits[:, :-1], labels[:, 1:]
        else:
            labels = shift_labels
        logits = logits.float()
        mask = labels != -100
        tgt = labels.clamp(min=0)
        log_all = F.log_softmax(logits, dim=-1)
        log_probs = log_all.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).masked_fill(~mask, 0.0)
        log_sum_sq_probs = torch.logsumexp(2.0 * log_all, dim=-1).masked_fill(~mask, 0.0)
        with torch.no_grad():
            entropy = -(log_all.exp() * log_all).sum(-1).masked_fill(~mask, 0.0)
            mean_logits = logits.mean(dim=-1).masked_fill(~mask, 0.0)
            is_top1 = (logits.argmax(dim=-1) == tgt) & mask
        n_tok = mask.sum().clamp(min=1) if num_items_in_batch is None else num_items_in_batch
        return FusedCausalLMOutput(
            loss=-log_probs.sum() / n_tok, log_probs=log_probs, entropy=entropy, log_sum_sq_probs=log_sum_sq_probs,
            mean_logits=mean_logits, is_top1=is_top1, label_mask=mask, aux_loss=None,
        )

    model.forward = types.MethodType(_forward, model)


def _apply_cpu_qlora_base_quantization(peft_model: nn.Module, qmode: str) -> tuple[float, float]:
    from optimum.quanto import freeze, qint4, qint8, quantize

    before_mb = model_footprint_mb(peft_model)
    qtype = qint4 if "int4" in qmode.lower() else qint8

    quantize(peft_model, weights=qtype, exclude=["*lora*", "*ia3*", "*lm_head*", "*embed_tokens*", "*wte*"])
    freeze(peft_model)

    for n, p in peft_model.named_parameters():
        is_adapter = any(k in n for k in ("lora_", "ia3_", "oft_", "modules_to_save"))
        p.requires_grad_(is_adapter)

    gc.collect()
    after_mb = model_footprint_mb(peft_model)
    log_space("QLORA", f"Quantized frozen Linear layers to `{qtype}` · {before_mb:.1f} MB -> {after_mb:.1f} MB")
    return before_mb, after_mb


def _preprocess_logits_for_metrics(logits: Any, labels: Any) -> torch.Tensor:
    """Immediately reduce `[B, L, V]` logits to `[B, L]` argmax token IDs during eval to save gigabytes of CPU RAM."""
    if isinstance(logits, tuple):
        logits = logits[0]
    return logits.argmax(dim=-1)


def _compute_eval_metrics(eval_pred: Any) -> dict[str, float]:
    """Compute token-level accuracy on non-masked (`labels != -100`) validation positions."""
    preds, labels = eval_pred
    if isinstance(preds, tuple):
        preds = preds[0]
    preds = np.asarray(preds)
    labels = np.asarray(labels)
    if preds.shape == labels.shape and preds.ndim >= 2:
        # Causal LM shift: position t predicts token t+1
        shift_preds = preds[:, :-1]
        shift_labels = labels[:, 1:]
        mask = shift_labels != -100
        if np.any(mask):
            acc = float(np.mean(shift_preds[mask] == shift_labels[mask]))
            return {"token_acc": round(acc, 4)}
    return {"token_acc": 0.0}


def _resolve_resume_checkpoint(resume_str: str, out_dir: str, hub_model_id: str, hf_token: str) -> str | bool | None:
    """Resolve `resume_from_checkpoint` from a local directory, `'latest'`/`'auto'`, or a Hugging Face Hub repository."""
    r = (resume_str or "").strip()
    if not r or r.lower() in ("none", "false", "no", "off"):
        return None

    # 1. Check if `r` is an existing local path
    if os.path.isdir(r):
        ckpts = sorted(
            [os.path.join(r, d) for d in os.listdir(r) if d.startswith("checkpoint-")],
            key=lambda x: int(x.split("-")[-1]) if x.split("-")[-1].isdigit() else 0,
        )
        return ckpts[-1] if ckpts else r

    # 2. Check if `out_dir` already has local `checkpoint-*` folders
    if os.path.isdir(out_dir):
        ckpts = sorted(
            [os.path.join(out_dir, d) for d in os.listdir(out_dir) if d.startswith("checkpoint-")],
            key=lambda x: int(x.split("-")[-1]) if x.split("-")[-1].isdigit() else 0,
        )
        if ckpts:
            return ckpts[-1]

    # 3. Check if `r` is a Hub repo ID (or `"auto"`/`"true"` with `hub_model_id` set) and download latest checkpoint-* from Hub!
    hub_src = r if ("/" in r and not r.startswith("/")) else hub_model_id
    if hub_src and "/" in hub_src:
        try:
            dl_dir = snapshot_download(
                repo_id=hub_src.strip(),
                token=(hf_token or os.environ.get("HF_TOKEN") or None),
                local_dir=os.path.join(ADAPTER_DIR, "_resumed_hub_ckpt"),
            )
            ckpts = sorted(
                [os.path.join(dl_dir, d) for d in os.listdir(dl_dir) if d.startswith("checkpoint-") and os.path.isdir(os.path.join(dl_dir, d))],
                key=lambda x: int(x.split("-")[-1]) if x.split("-")[-1].isdigit() else 0,
            )
            if ckpts:
                log_space("RESUME", f"Downloaded & resolved `{ckpts[-1]}` from Hub repo `{hub_src}`!")
                return ckpts[-1]
            return dl_dir
        except Exception as e:
            log_space("RESUME", f"Could not pull checkpoint from Hub `{hub_src}` ({e}).")

    return True if r.lower() in ("true", "auto", "latest") else None


# ── 5. Main CPU Training Generator (SFT / CPT / DPO / Vision / Decision) ──────

def run_cpu_training(
    # Model & Method
    model_choice: str,
    custom_repo: str,
    trainer_type: str,
    peft_method: str,
    # Dataset & Streaming & Templates
    source_type: str,
    hub_dataset_id: str,
    hub_subset: str,
    hub_split: str,
    upload_file: str | None,
    pasted_text: str,
    max_samples: int,
    shuffle_samples: bool,
    streaming: bool,
    chat_template_mode: str,
    clone_template_repo: str,
    train_on_responses_only: bool,
    response_template: str,
    # Validation / Evaluation
    eval_mode: str,
    eval_split_name: str,
    eval_steps: int,
    eval_batch_size: int,
    # Column Mapping
    prompt_col: str,
    response_col: str,
    rejected_col: str,
    system_col: str,
    custom_template_str: str,
    # PEFT & CPT Hyperparameters
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    target_modules_str: str,
    layers_scope: str,
    train_embeddings_lm_head: bool,
    embedding_lr: float,
    # Training & Memory-Saving Hyperparameters
    max_length: int,
    truncation_mode: str,
    max_steps: int,
    num_epochs: float,
    batch_size: int,
    grad_accum: int,
    learning_rate: float,
    optimizer_name: str,
    scheduler_name: str,
    weight_decay: float,
    warmup_ratio: float,
    meta_wrapper: str,
    use_gc: bool,
    dtype_choice: str,
    grad_checkpointing: bool,
    packing: bool,
    neftune_alpha: float,
    dpo_beta: float,
    dpo_loss_type: str,
    precompute_ref: bool,
    ref_free_dpo: bool,
    seed: int,
    # Logging, Step Checkpointing, Resume & Hub Push
    logging_steps: int,
    save_strategy: str,
    save_steps: int,
    hub_strategy: str,
    save_optimizer_state: bool,
    resume_from_checkpoint: str,
    run_name: str,
    push_to_hub: bool,
    hub_model_id: str,
    hf_write_token: str,
    private_repo: bool,
    # Structured adapters (GPart / GAWS / GAWS-D)
    struct_d: int = 16384,
    struct_seed: int = 42,
    struct_isometric: bool = True,
    struct_grouping: str = "random",
    struct_splits: int = 8,
    struct_init: str = "zero",
    struct_diag: bool = False,
    # ALSO per-row weights π
    also_pi_lr: float = 0.1,
    also_pi_kl: float = 0.01,
    method_params: dict[str, Any] | None = None,
    output_dir: str | None = None,
) -> Generator[tuple[str, str, str | None, str], None, None]:
    """Run SFT, DFT, CPT, DPO, Vision SFT, or Typed Decision / Classification training on CPU."""
    global LAST_TRAINED_ADAPTER_PATH, LAST_DECISION_BUNDLE
    LAST_TRAINED_ADAPTER_PATH = ""
    TRAIN_STOP_EVENT.clear()
    seed_everything(seed)

    ENGINE.unload_all(prune_disk=False)

    repo_id = resolve_repo_id(model_choice, custom_repo)
    if not repo_id:
        raise ValueError("Select a base model or type a Hugging Face repo ID.")

    safe_run = (run_name or f"bistro_{trainer_type.split()[0].lower()}_{int(time.time())}").strip()
    safe_run = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in safe_run)
    out_dir = output_dir or os.path.join(ADAPTER_DIR, safe_run)
    if not (resume_from_checkpoint and resume_from_checkpoint.strip() not in ("", "none", "false")):
        shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir, exist_ok=True)

    mode_upper = (trainer_type or "SFT").upper()
    is_cpt = "CPT" in mode_upper or "PRETRAIN" in mode_upper
    is_dpo = "DPO" in mode_upper
    is_vision = "VISION" in mode_upper
    is_decision = "DECISION" in mode_upper or "CLASSIF" in mode_upper
    is_dft = "DFT" in mode_upper
    hook = METHOD_HOOKS.get(mode_upper.split(" ")[0]) if METHOD_HOOKS else None

    log_lines = [f"[0.0s] Preparing `{trainer_type}` ({peft_method}) on `{repo_id}` (streaming={streaming})…"]
    log_space("TRAIN", f"Starting {trainer_type} ({peft_method}) job `{safe_run}` on `{repo_id}`...")
    metrics_list: list[dict[str, float]] = []
    yield render_training_svg(metrics_list, f"{trainer_type} · {repo_id}"), "\n".join(log_lines), None, format_telemetry_html(repo_id, "Preparing…")

    token = (hf_write_token or os.environ.get("HF_TOKEN") or "").strip() or None

    # 1. Load Tokenizer & Config
    _trc = True
    try:
        from .arch_bridge import load_config_with_fallbacks

        cfg, _trc = load_config_with_fallbacks(repo_id, token)
    except Exception as _e:
        cfg = None
        if type(_e).__name__ == "UnsupportedArchitecture":
            raise ValueError(str(_e)) from _e
    is_seq2seq = bool(getattr(cfg, "is_encoder_decoder", False))

    try:
        tok = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True, token=token)
    except Exception:
        tok = None
        try:
            tok = AutoTokenizer.from_pretrained(repo_id, use_fast=False, trust_remote_code=True, token=token)
        except Exception:
            tok = _tokenizer_from_file(repo_id, token)
        if tok is None:
            tok = AutoTokenizer.from_pretrained("gpt2")
            log_space("TRAIN", f"⚠️ No loadable tokenizer in `{repo_id}`; falling back to the GPT-2 tokenizer.")
    patch_muse2_tokenizer(tok, cfg)
    if getattr(tok, "eos_token", None) is None and hasattr(tok, "get_vocab"):
        try:
            vocab = tok.get_vocab()
            for cand_eos in ("<|endoftext|>", "</s>", "<eos>", "<|eos|>", "<|im_end|>"):
                if cand_eos in vocab:
                    tok.eos_token = cand_eos
                    break
        except Exception:
            pass
    if getattr(tok, "pad_token", None) is None and getattr(tok, "eos_token", None) is not None:
        tok.pad_token = tok.eos_token

    tok, detected_resp_tag, detected_end_tag = apply_chat_template_preset_to_tokenizer(
        tok, None, chat_template_mode=chat_template_mode, clone_source_repo=clone_template_repo, hf_token=token
    )

    # 2. Load Raw Dataset (and optional Eval Dataset)
    raw_ds = load_dataset_universal(
        source_type=source_type,
        hub_dataset_id=hub_dataset_id,
        hub_subset=hub_subset,
        hub_split=hub_split,
        upload_file=upload_file,
        pasted_text=pasted_text,
        max_samples=max_samples,
        shuffle_samples=shuffle_samples,
        seed=seed,
        streaming=streaming,
        hf_token=hf_write_token,
    )

    # Typed Decision datasets (`state`, `questions`, `gold`, e.g. `LocalLLaMA/typed-decisions`) and label-classification
    # datasets (converted to a one-question `choice` decision during preprocessing) share the decision trainer.
    decision_src = raw_ds
    if is_decision and not all(c in raw_ds.column_names for c in ("state", "questions", "gold")):
        decision_src, dec_msg = preprocess_for_trl_universal(
            raw_ds,
            trainer_type=trainer_type,
            prompt_col=prompt_col,
            response_col=response_col,
            rejected_col=rejected_col,
            system_col=system_col,
            custom_template_str=custom_template_str,
            tok=tok,
            chat_template_mode=chat_template_mode,
        )
        log_lines.append(f"[0.4s] {dec_msg}")
    is_typed_decision_ds = is_decision and all(c in decision_src.column_names for c in ("state", "questions", "gold"))
    if is_decision and not is_typed_decision_ds:
        raise ValueError(
            "Decision / Classification needs `state` + `questions` + `gold` columns (e.g. LocalLLaMA/typed-decisions) "
            f"or a text column plus a label column (set them in Column Mapping). Found: {raw_ds.column_names}"
        )
    decision_eval_items: list[dict[str, Any]] = []

    if is_typed_decision_ds:
        from datasets import Dataset
        all_items, dec_report = CPUFastDecisionModel.build_dataset(decision_src, tok, None)
        if not all_items:
            raise ValueError(f"No usable decisions found (skipped={dec_report['skipped']}). Check `questions` / `gold` JSON.")
        train_items, decision_eval_items = CPUFastDecisionModel.split_holdout(all_items, holdout_ratio=0.2, seed=seed)
        np.random.default_rng(int(seed)).shuffle(train_items)
        # Raw `prompt` → `completion` (label + EOS): exactly the text the decision scorer evaluates at inference,
        # with TRL masking the prompt so only the answer is learned.
        train_ds = Dataset.from_list([{"prompt": it["prompt"], "completion": it["label"]} for it in train_items])
        eval_ds = None
        if decision_eval_items and "none" not in (eval_mode or "none").lower():
            eval_ds = Dataset.from_list([{"prompt": it["prompt"], "completion": it["label"]} for it in decision_eval_items])
        log_lines.append(
            f"[0.5s] ✓ FastDecisionModel.build_dataset: {dec_report['kept']} decisions ({len(train_items)} train, "
            f"{len(decision_eval_items)} held-out by source row · skipped={dec_report['skipped']})."
        )
    elif hook is not None and hook.get("dataset"):
        # the method shapes its own rows (unpaired labels, prompts + answers, step labels); no SFT/DPO auto-detection
        train_ds, eval_ds, ds_msg = hook["dataset"](raw_ds, tok=tok, seed=int(seed), eval_mode=eval_mode or "None",
                                                    params=method_params or {})
        log_lines.append(f"[0.4s] {ds_msg}")
    else:
        train_ds, ds_msg = preprocess_for_trl_universal(
            raw_ds,
            trainer_type=trainer_type,
            prompt_col=prompt_col,
            response_col=response_col,
            rejected_col=rejected_col,
            system_col=system_col,
            custom_template_str=custom_template_str,
            tok=tok,
            chat_template_mode=chat_template_mode,
        )
        log_lines.append(f"[0.4s] {ds_msg} (streaming={streaming}, shuffled={shuffle_samples})")

        # Build Validation / Eval Dataset if requested
        eval_ds = None
        ev_mode = (eval_mode or "None").lower()
        if "holdout" in ev_mode or "auto" in ev_mode:
            if len(train_ds) >= 4:
                split_dict = train_ds.train_test_split(test_size=max(2, min(16, int(len(train_ds) * 0.15))), seed=int(seed))
                train_ds = split_dict["train"]
                eval_ds = split_dict["test"]
                log_lines.append(f"[0.5s] ✓ Auto Holdout Split: {len(train_ds)} train rows · {len(eval_ds)} eval rows.")
        elif "built-in" in ev_mode or "custom" in ev_mode:
            ev_sp = (eval_split_name or "test").strip()
            for cand_sp in ([ev_sp] if ev_sp else []) + ["validation", "test", "dev"]:
                try:
                    raw_ev = load_dataset_universal(
                        source_type=source_type,
                        hub_dataset_id=hub_dataset_id,
                        hub_subset=hub_subset,
                        hub_split=cand_sp,
                        upload_file=upload_file,
                        pasted_text=pasted_text,
                        max_samples=min(24, max(4, int(max_samples) // 4)),
                        shuffle_samples=True,
                        seed=seed,
                        streaming=streaming,
                        hf_token=hf_write_token,
                    )
                    eval_ds, _ = preprocess_for_trl_universal(
                        raw_ev,
                        trainer_type=trainer_type,
                        prompt_col=prompt_col,
                        response_col=response_col,
                        rejected_col=rejected_col,
                        system_col=system_col,
                        custom_template_str=custom_template_str,
                        tok=tok,
                        chat_template_mode=chat_template_mode,
                    )
                    log_lines.append(f"[0.5s] ✓ Loaded validation split `{cand_sp}` ({len(eval_ds)} eval rows).")
                    break
                except Exception:
                    continue

    eff_bs = max(1, int(batch_size)) * max(1, int(grad_accum))

    # CPT: tokenize documents into ≤ max_length blocks (long documents are split, never truncated; with packing,
    # documents are concatenated into full blocks with no padding)
    if is_cpt and "text" in train_ds.column_names:
        need_blocks = int(max_steps) * eff_bs if (int(max_steps) > 0 and float(num_epochs) <= 1.0) else 0
        train_ds, chunk_msg = chunk_documents_for_cpt(train_ds, tok, int(max_length), pack=bool(packing), max_blocks=need_blocks)
        log_lines.append(f"[0.5s] {chunk_msg}")
        if eval_ds is not None and "text" in eval_ds.column_names:
            eval_ds, _ = chunk_documents_for_cpt(eval_ds, tok, int(max_length), pack=bool(packing))

    # Active-Step Subset Slicing for rapid CPU turnaround
    if int(max_steps) > 0 and float(num_epochs) <= 1.0:
        needed_rows = int(max_steps) * eff_bs
        if len(train_ds) > needed_rows:
            orig_len = len(train_ds)
            train_ds = train_ds.select(range(needed_rows))
            log_lines.append(
                f"[0.6s] ⚡ CPU Speed Optimization: Sampled {orig_len} rows; slicing active pass to {needed_rows} rows for {int(max_steps)} steps."
            )

    # Render conversational `messages` into `text` using the selected chat template so completion-only masking & custom models work seamlessly
    if hook is None and not is_dpo and not is_vision and "messages" in train_ds.column_names:
        train_ds, detected_resp_tag, detected_end_tag = render_messages_to_text_dataset(
            train_ds, tok, chat_template_mode=chat_template_mode, clone_source_repo=clone_template_repo, hf_token=token
        )
        if eval_ds is not None and "messages" in eval_ds.column_names:
            eval_ds, _, _ = render_messages_to_text_dataset(
                eval_ds, tok, chat_template_mode=chat_template_mode, clone_source_repo=clone_template_repo, hf_token=token
            )

    yield render_training_svg(metrics_list, f"{trainer_type} · {repo_id}"), "\n".join(log_lines), None, format_telemetry_html(repo_id, "Loading base model…")

    # 3. Load Base Model (CausalLM, Seq2SeqLM, or Vision2Seq/ImageTextToText)
    dt_req = (dtype_choice or "auto").lower()
    use_bf16 = dt_req.startswith("bfloat16") or (dt_req.startswith("auto") and (FASTEST_TRAIN_DTYPE == torch.bfloat16
                                                                               or TRAIN_DEVICE != "cpu"))
    if dt_req.startswith("auto"):
        why = "fastest backward pass on this CPU" if TRAIN_DEVICE == "cpu" else f"16-bit weights on {TRAIN_DEVICE}"
        n_params = _remote_param_count(repo_id, token) if not use_bf16 else 0
        ram_gb = ram_telemetry()["total_gb"]
        if n_params and n_params * 4 / 1024 ** 3 > ram_gb / 3:
            # fp32 weights alone would take over a third of RAM: halve them with bf16 instead
            use_bf16 = True
            why = f"{n_params / 1e9:.2f}B params are too large for float32 in {ram_gb:.1f} GB RAM"
        log_lines.append(f"[0.7s] ✓ Training precision auto → {'bfloat16' if use_bf16 else 'float32'} ({why}).")
    t_dtype = torch.bfloat16 if use_bf16 else torch.float32

    model = None
    vlm_processor = None
    is_vision = is_vision or any(c in train_ds.column_names for c in ("image", "images"))
    if is_vision:
        from transformers import AutoProcessor
        try:
            vlm_processor = AutoProcessor.from_pretrained(repo_id, trust_remote_code=_trc, token=token)
        except Exception:
            vlm_processor = None
        if vlm_processor is None or not hasattr(vlm_processor, "image_processor"):
            raise ValueError(f"Vision SFT needs a vision-language model with an image processor; `{repo_id}` has none.")
        import transformers as _tf
        for cls_name in ("AutoModelForImageTextToText", "AutoModelForVision2Seq"):
            v_cls = getattr(_tf, cls_name, None)
            if v_cls is None or model is not None:
                continue
            for dt_key in ("dtype", "torch_dtype"):
                try:
                    model = v_cls.from_pretrained(
                        repo_id, low_cpu_mem_usage=False, trust_remote_code=_trc, token=token, **{dt_key: t_dtype}
                    )
                    break
                except Exception:
                    continue

    if model is None and is_seq2seq:
        model = AutoModelForSeq2SeqLM.from_pretrained(
            repo_id, torch_dtype=t_dtype, low_cpu_mem_usage=False, trust_remote_code=_trc, token=token
        )

    if model is None:
        last_load_err: Exception | None = None
        for load_kw in (
            {"dtype": t_dtype, "low_cpu_mem_usage": False},
            {"torch_dtype": t_dtype, "low_cpu_mem_usage": False},
            {"torch_dtype": torch.float32, "low_cpu_mem_usage": False},
        ):
            try:
                model = ((hook or {}).get("model_cls") or AutoModelForCausalLM).from_pretrained(
                    repo_id, trust_remote_code=_trc, token=token, **(hook or {}).get("model_kw", {}), **load_kw
                )
                break
            except Exception as e:
                last_load_err = e
                continue
        if model is None:
            # Bespoke / config-less checkpoints: reuse the Bistro loader (arch shims, in-repo code, weight synthesis)
            try:
                bundle = ENGINE.load(
                    model_choice="", custom_repo=repo_id, dtype_choice="bfloat16" if use_bf16 else "float32",
                    trust_remote_code=_trc, hf_token=token or "", force_reload=True,
                )
                model = bundle.model
                ENGINE.unload_all()
                for p in model.parameters():
                    p.requires_grad_(True)
                log_lines.append(f"[0.9s] ✓ Loaded `{repo_id}` via the Bistro universal loader ({type(model).__name__}).")
            except Exception as e:
                log_space("TRAIN", f"Universal loader failed for `{repo_id}`: {type(e).__name__}: {e}")
                model = None
        if model is None:
            raise RuntimeError(f"Could not load `{repo_id}` for training: {type(last_load_err).__name__}: {last_load_err}")

    as_loaded_quant = bool(getattr(model, "is_quantized", False) or getattr(model, "_bistro_prequantized", False)
                           or any(type(m).__module__.startswith("optimum.quanto") for m in model.modules()))
    if as_loaded_quant:
        model = model.to(TRAIN_DEVICE)
        for p in model.parameters():
            p.requires_grad_(False)
        log_lines.append("Training adapters on quantized weights as loaded; no requantization.")
    else:
        model = materialize_and_fix_model(model, target_device=TRAIN_DEVICE, target_dtype=t_dtype)
    logits_head = not is_vision and not _has_fused_head_backbone(model)
    if logits_head:
        _add_hf_model_hooks(model)
        log_lines.append(f"[0.9s] ✓ `{type(model).__name__}` has no standard backbone: loss from its full logits.")
    if hasattr(model, "config"):
        model.config.use_cache = False
        if is_cpt:
            # Ensure logits are explicitly returned during Continued Pretraining
            os.environ["UNSLOTH_RETURN_LOGITS"] = "1"

    if grad_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable()
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
        except Exception:
            pass

    # If Typed Decision Model: run pre-training baseline evaluation (same held-out subset as the final evaluation)
    pre_eval: dict[str, Any] | None = None
    if is_typed_decision_ds and decision_eval_items:
        pre_eval = CPUFastDecisionModel.evaluate(model, tok, decision_eval_items, max_eval=_DECISION_EVAL_N)
        log_lines.append(
            f"[1.2s] 📊 Pre-Training Decision Baseline ({pre_eval['n_evaluated']} held-out): accuracy={pre_eval['accuracy'] * 100:.1f}% · ECE={pre_eval['ece']:.4f} · by_type={pre_eval['by_type']}"
        )

    # 4. Configure PEFT (LoRA / CPU QLoRA-INT4 / CPU QLoRA-INT8 / DoRA / IA3 / CPT with embed_tokens+lm_head)
    from peft import IA3Config, LoraConfig, TaskType, get_peft_model
    peft_cfg = None
    pm = (peft_method or "LoRA").lower()
    is_qlora = "qlora" in pm
    include_emb = bool(train_embeddings_lm_head)

    # Mamba-1 without `mamba_ssm` kernels backpropagates through a per-token Python scan (Mamba-2/hybrids are chunked)
    if str(getattr(model.config, "model_type", "")) in ("mamba", "falcon_mamba") and importlib.util.find_spec("mamba_ssm") is None:
        log_lines.append(
            "[1.5s] ⚠️ Mamba-1 on CPU uses the sequential reference scan (no `mamba_ssm` kernels): "
            "steps are slow and scale with sequence length; lower Max Sequence Length for faster steps."
        )

    explicit_targets = isinstance(target_modules_str, list)
    t_mods_raw = ','.join(target_modules_str) if explicit_targets else (target_modules_str or "all-linear").split("(")[0].strip()
    discovered = _discover_linear_modules(model, include_embeddings=False)
    if t_mods_raw in ("all-linear", "auto", ""):
        target_mods: Any = discovered if discovered else "all-linear"
    else:
        req_mods = [m.strip() for m in t_mods_raw.split(",") if m.strip()]
        if _is_ssm_model(model):
            req_mods = [m for m in req_mods if m not in _MAMBA_INCOMPATIBLE]
        all_names = [n for n, _ in model.named_modules()]
        valid_req = [m for m in req_mods if not discovered or m in discovered or
                     any(n == m or n.endswith('.' + m) for n in all_names)]
        if explicit_targets and len(valid_req) != len(req_mods):
            raise ValueError('Some selected target modules do not occur in this model.')
        target_mods = valid_req if valid_req else (discovered if discovered else "all-linear")

    # For CPT or when `train_embeddings_lm_head=True`, add `embed_tokens` and `lm_head` to `modules_to_save` or `target_modules`
    mods_to_save = None
    if include_emb:
        cand_emb = [n for n in ("embed_tokens", "lm_head", "wte") if any(n in mn for mn, _ in model.named_modules())]
        if cand_emb:
            mods_to_save = cand_emb

    layers_to_transform = _resolve_layers_to_transform(model, layers_scope)
    task_t = TaskType.SEQ_2_SEQ_LM if is_seq2seq else TaskType.CAUSAL_LM
    if hook is not None and hook.get("task_type"):
        task_t = getattr(TaskType, hook["task_type"])
    if hook is not None and hook.get("head_modules"):   # a new scoring head trains in full beside the adapter
        heads = [n for n in hook["head_modules"] if any(mn.split(".")[-1] == n for mn, _ in model.named_modules())]
        mods_to_save = list(dict.fromkeys((mods_to_save or []) + heads)) or None

    structured_cfg = None
    if "ia3" in pm:
        peft_cfg = IA3Config(task_type=task_t, target_modules=target_mods, feedforward_modules=target_mods)
    elif "gpart" in pm or "gaws" in pm:
        # GPart (Mandica et al. 2026) / GAWS, GAWS-D (Alsuradi et al. 2026): Bistro-native structured adapters
        from .structured_adapters import inject_structured, mark_trainable

        structured_cfg = inject_structured(
            model, pm, target_modules=target_mods, layers=layers_to_transform, d=int(struct_d),
            seed=int(struct_seed), isometric=bool(struct_isometric), grouping=str(struct_grouping or "random"),
            splits=int(struct_splits), init=str(struct_init or "zero"), diag=bool(struct_diag),
        )
        n_struct = mark_trainable(model)
        if mods_to_save:
            for n_, p_ in model.named_parameters():
                if any(f"{e}." in f"{n_}." or n_.startswith(e) for e in mods_to_save):
                    p_.requires_grad_(True)
        extra_s = f" · skipped {len(structured_cfg['skipped'])} (splits ∤ width)" if structured_cfg.get("skipped") else ""
        log_lines.append(
            f"[1.5s] ✓ {peft_method}: {n_struct:,} adapter params over {len(structured_cfg['modules'])} linears{extra_s}."
        )
    elif "full" not in pm:
        use_dora = "dora" in pm
        lora_kw: dict[str, Any] = dict(
            r=int(lora_r),
            lora_alpha=int(lora_alpha),
            lora_dropout=float(lora_dropout),
            target_modules=target_mods,
            bias="none",
            task_type=task_t,
            use_dora=use_dora,
        )
        lora_fields = getattr(LoraConfig, "__dataclass_fields__", {})
        if layers_to_transform is not None:
            lora_kw["layers_to_transform"] = layers_to_transform
        if mods_to_save:
            lora_kw["modules_to_save"] = mods_to_save
            # Tied input/output embeddings stay one trainable matrix instead of two diverging copies
            if _ties_embeddings(model) and "ensure_weight_tying" in lora_fields:
                lora_kw["ensure_weight_tying"] = True
        vis_rx = _vision_tower_regex(model) if is_vision else None
        if vis_rx and "exclude_modules" in lora_fields:
            # Adapters on the language model only: the frozen vision encoder then needs no backward pass on CPU
            lora_kw["exclude_modules"] = vis_rx
        peft_cfg = LoraConfig(**lora_kw)

    if peft_cfg is not None:
        model = _safe_get_peft_model(model, peft_cfg)
        if is_qlora and not as_loaded_quant:
            q_label = "qint4" if "int4" in pm else "qint8"
            b_mb, a_mb = _apply_cpu_qlora_base_quantization(model, q_label)
            log_lines.append(
                f"[1.5s] ✓ QLoRA ({q_label.upper()}, {TRAIN_DEVICE.upper()}): Quantized frozen Linear layers ({b_mb:.1f} MB → {a_mb:.1f} MB)."
            )

    # 5. Instantiate Custom Optimizer & LR Scheduler (with differential `embedding_learning_rate` for CPT!)
    tot_train_steps = int(max_steps) if int(max_steps) > 0 else max(1, int((len(train_ds) * float(num_epochs)) / eff_bs))
    eff_emb_lr = float(embedding_lr) if (include_emb and embedding_lr and float(embedding_lr) > 0.0) else 0.0
    custom_opt, custom_sched, opt_summary = build_custom_optimizer_and_scheduler(
        model=model,
        optimizer_name=optimizer_name,
        learning_rate=float(learning_rate),
        weight_decay=float(weight_decay),
        total_steps=tot_train_steps,
        warmup_ratio=float(warmup_ratio),
        scheduler_name=scheduler_name,
        meta_wrapper=meta_wrapper,
        use_gc=bool(use_gc),
        embedding_learning_rate=eff_emb_lr,
        also_pi_lr=float(also_pi_lr if also_pi_lr is not None else 0.1),
        also_pi_kl=float(also_pi_kl if also_pi_kl is not None else 0.01),
        optimizer_params=(method_params or {}).get("optimizer_params"),
    )
    also_opt = _find_also(custom_opt)

    # 6. Build TRL SFTTrainer / DPOTrainer with Checkpointing, Eval, and Response-Only Masking
    t0 = time.time()
    cb = _LiveStreamCallback(
        metrics_list,
        log_lines,
        t0,
        push_to_hub=bool(push_to_hub),
        hub_model_id=hub_model_id,
        hub_strategy=hub_strategy,
        hf_token=hf_write_token,
        private_repo=bool(private_repo),
        save_optimizer_state=bool(save_optimizer_state),
        report_ppl=not is_dft and hook is None,
    )

    sv_strat = (save_strategy or "no").lower()
    if sv_strat not in ("steps", "epoch", "no"):
        sv_strat = "steps" if int(save_steps or 0) > 0 else "no"

    common_cfg_kw: dict[str, Any] = {
        "output_dir": out_dir,
        "per_device_train_batch_size": max(1, int(batch_size)),
        "per_device_eval_batch_size": max(1, int(eval_batch_size or 1)),
        "gradient_accumulation_steps": max(1, int(grad_accum)),
        "learning_rate": float(learning_rate),
        "max_steps": int(max_steps) if int(max_steps) > 0 else -1,
        "num_train_epochs": float(num_epochs),
        "logging_steps": max(1, int(logging_steps or 1)),
        "save_strategy": sv_strat,
        "save_steps": max(1, int(save_steps or 8)),
        "report_to": "none",
        "use_cpu": TRAIN_DEVICE == "cpu",
        "bf16": bool(use_bf16),
        "fp16": False,
        "gradient_checkpointing": bool(grad_checkpointing),
        "seed": int(seed),
        "dataloader_pin_memory": False,
        "dataloader_num_workers": 0,
    }

    if eval_ds is not None:
        common_cfg_kw["eval_strategy"] = "steps"
        common_cfg_kw["evaluation_strategy"] = "steps"
        common_cfg_kw["eval_steps"] = max(1, int(eval_steps or 4))

    trainer = None
    if hook is not None:
        trainer = hook["build"]({
            "model": model, "tok": tok, "train_ds": train_ds, "eval_ds": eval_ds, "config": dict(common_cfg_kw),
            "callbacks": [cb], "optimizers": (custom_opt, custom_sched) if custom_opt is not None else None,
            "params": method_params or {}, "log": log_lines, "max_length": int(max_length),
            "truncation_mode": truncation_mode, "seed": int(seed), "beta": float(dpo_beta),
        })
        if logits_head and not hook.get("model_cls"):
            _serve_fused_lm_head_from_logits(trainer.model.get_base_model() if hasattr(trainer.model, "get_base_model") else trainer.model)
    elif is_dpo:
        from trl import DPOConfig, DPOTrainer
        dpo_sig = inspect.signature(DPOConfig.__init__).parameters
        dpo_kw = dict(common_cfg_kw)
        dpo_kw["beta"] = float(dpo_beta)
        loss_t = (dpo_loss_type or "sigmoid").strip()
        supported_losses = _supported_dpo_loss_types()
        if loss_t not in supported_losses:
            log_lines.append(f"[1.6s] ⚠️ DPO loss `{loss_t}` is not supported by the installed TRL; using `sigmoid`.")
            loss_t = "sigmoid"
        dpo_kw["loss_type"] = loss_t
        # EXO needs ε > 0 and Robust DPO a flip rate to differ from sigmoid (paper-recommended values)
        if loss_t == "exo_pair":
            dpo_kw["label_smoothing"] = 1e-3
        elif loss_t == "robust":
            dpo_kw["label_smoothing"] = 0.1
        if "max_length" in dpo_sig:
            dpo_kw["max_length"] = int(max_length)
        if "max_prompt_length" in dpo_sig:
            dpo_kw["max_prompt_length"] = max(128, int(int(max_length) * 0.75))
        if "truncation_mode" in dpo_sig and truncation_mode:
            dpo_kw["truncation_mode"] = truncation_mode
        if "precompute_ref_log_probs" in dpo_sig:
            dpo_kw["precompute_ref_log_probs"] = bool(precompute_ref)
        dpo_cls = DPOTrainer
        if ref_free_dpo:
            # Without a reference, summed log-probs reward whichever answer is shorter; averaging per token
            # (SimPO-style `sigmoid_norm`) removes that length bias.
            if loss_t == "sigmoid" and "sigmoid_norm" in supported_losses:
                dpo_kw["loss_type"] = loss_t = "sigmoid_norm"
                log_lines.append("[1.6s] ✓ Reference-free DPO: using length-normalized `sigmoid_norm` (SimPO-style).")
            if "reference_free" in dpo_sig:
                dpo_kw["reference_free"] = True
            elif hasattr(DPOTrainer, "_precompute_ref_logps") and "precompute_ref_log_probs" in dpo_sig:
                dpo_kw["precompute_ref_log_probs"] = True
                dpo_cls = _reference_free_dpo_cls(DPOTrainer)
            else:
                log_lines.append("[1.6s] ⚠️ Reference-free DPO is unavailable in the installed TRL; using the reference model.")

        if also_opt is not None:
            log_lines.append("[1.6s] ⚠️ ALSO on DPO: θ update only (per-row weights π need per-row SFT losses).")
        valid_dpo_kw = {k: v for k, v in dpo_kw.items() if k in dpo_sig}
        cfg_obj = DPOConfig(**valid_dpo_kw)
        if ref_free_dpo:
            log_lines.append("[1.6s] ✓ Reference-free DPO: no reference forward pass (policy log-ratios only).")

        tr_sig = inspect.signature(DPOTrainer.__init__).parameters
        tr_kw: dict[str, Any] = {
            "model": model,
            "ref_model": None,
            "args": cfg_obj,
            "train_dataset": train_ds,
            "callbacks": [cb],
        }
        if eval_ds is not None and "eval_dataset" in tr_sig:
            tr_kw["eval_dataset"] = eval_ds
        if custom_opt is not None and "optimizers" in tr_sig:
            tr_kw["optimizers"] = (custom_opt, custom_sched)
        if "processing_class" in tr_sig:
            tr_kw["processing_class"] = tok
        elif "tokenizer" in tr_sig:
            tr_kw["tokenizer"] = tok
        trainer = dpo_cls(**tr_kw)
        if logits_head:
            _serve_fused_lm_head_from_logits(trainer.model.get_base_model() if hasattr(trainer.model, "get_base_model") else trainer.model)

    else:
        from trl import SFTConfig, SFTTrainer
        sft_sig = inspect.signature(SFTConfig.__init__).parameters
        sft_kw = dict(common_cfg_kw)
        is_text_rows = "text" in train_ds.column_names
        is_plain_sft = not (is_cpt or is_vision or is_typed_decision_ds)
        # Vision rows keep every image token (a truncated image breaks the forward pass); TRL truncates the answer end
        seq_cap = None if is_vision else int(max_length)
        if "max_length" in sft_sig:
            sft_kw["max_length"] = seq_cap
        elif "max_seq_length" in sft_sig:
            sft_kw["max_seq_length"] = seq_cap
        # CPT is already packed/chunked into token blocks; masked SFT keeps one conversation per row
        will_pack = "packing" in sft_sig and bool(packing and is_plain_sft and not train_on_responses_only)
        if "packing" in sft_sig:
            sft_kw["packing"] = will_pack
        if "dataset_text_field" in sft_sig and is_text_rows:
            sft_kw["dataset_text_field"] = "text"
        # NEFTune is an instruction-tuning regularizer: off for raw-text CPT, decisions and vision
        if float(neftune_alpha) > 0.0 and "neftune_noise_alpha" in sft_sig and is_plain_sft:
            sft_kw["neftune_noise_alpha"] = float(neftune_alpha)

        # Loss masking: TRL masks prompts of `prompt`/`completion` rows (decisions, vision) natively; rendered chat
        # `text` rows use the response-template collator; CPT token blocks train on every token.
        custom_collator = None
        if is_vision:
            log_lines.append("[1.6s] ✓ Vision SFT: TRL multimodal collator (answer-only loss; prompt & image tokens masked).")
        elif is_typed_decision_ds:
            log_lines.append("[1.6s] ✓ Decision loss on the answer + EOS only (prompt masked).")
        elif train_on_responses_only and is_text_rows and not is_cpt:
            r_tag = (response_template or "").strip() or detected_resp_tag
            custom_collator = CompletionOnlyDataCollator(
                tok,
                response_template=r_tag,
                instruction_template=detected_end_tag,
                max_length=int(max_length),
            )
            log_lines.append(f"[1.6s] ✓ Response-Only Loss Masking enabled (`response_template={repr(r_tag)}`).")

        dft_native = is_dft and _sft_supports_dft()
        if dft_native:
            sft_kw["loss_type"] = "dft"
        if is_dft:
            dft_msg = f"✓ DFT: token loss −sg(p)·log p ({'TRL loss_type=dft' if dft_native else 'Bistro loss hook'})."
            log_lines.append(f"[1.6s] {dft_msg}")
            log_space("TRAIN", dft_msg)
        also_rows = False
        if also_opt is not None:
            if will_pack:
                log_lines.append("[1.6s] ⚠️ ALSO: packed sequences mix rows, so π stays uniform (Adam with negative momentum).")
            elif hasattr(train_ds, "add_column"):
                train_ds = train_ds.add_column("bistro_idx", list(range(len(train_ds))))
                also_opt.attach(len(train_ds))
                also_rows = True
                also_msg = (f"✓ ALSO: one weight π_i per training row ({len(train_ds)} rows · γπ={also_opt.pi_lr:g} · "
                            f"λ={also_opt.pi_decay:g} · α={also_opt.alpha:g}).")
                log_lines.append(f"[1.6s] {also_msg}")
                log_space("TRAIN", also_msg)

        valid_sft_kw = {k: v for k, v in sft_kw.items() if k in sft_sig}
        cfg_obj = SFTConfig(**valid_sft_kw)

        tr_sig = inspect.signature(SFTTrainer.__init__).parameters
        tr_kw = {
            "model": model,
            "args": cfg_obj,
            "train_dataset": train_ds,
            "callbacks": [cb],
        }
        if eval_ds is not None and "eval_dataset" in tr_sig:
            tr_kw["eval_dataset"] = eval_ds
            if "compute_metrics" in tr_sig:
                tr_kw["compute_metrics"] = _compute_eval_metrics
            if "preprocess_logits_for_metrics" in tr_sig:
                tr_kw["preprocess_logits_for_metrics"] = _preprocess_logits_for_metrics
        if custom_collator is not None and "data_collator" in tr_sig:
            tr_kw["data_collator"] = custom_collator
        if custom_opt is not None and "optimizers" in tr_sig:
            tr_kw["optimizers"] = (custom_opt, custom_sched)
        proc_cls = vlm_processor if (is_vision and vlm_processor is not None) else tok
        if "processing_class" in tr_sig:
            tr_kw["processing_class"] = proc_cls
        elif "tokenizer" in tr_sig:
            tr_kw["tokenizer"] = proc_cls
        sft_cls = _bistro_sft_cls(SFTTrainer, dft=is_dft, dft_native=dft_native) if (also_rows or (is_dft and not dft_native)) else SFTTrainer
        trainer = sft_cls(**tr_kw)
        if also_rows:
            trainer.data_collator = _RowIndexCollator(trainer.data_collator)
        if logits_head:
            _serve_fused_lm_head_from_logits(trainer.model.get_base_model() if hasattr(trainer.model, "get_base_model") else trainer.model)

    # Resolve `resume_from_checkpoint` if requested
    resolved_resume = _resolve_resume_checkpoint(resume_from_checkpoint, out_dir, hub_model_id, hf_write_token)
    if resolved_resume:
        log_lines.append(f"[1.8s] 🔄 Resuming training from checkpoint: `{resolved_resume}`")

    if structured_cfg is not None:
        _patch_structured_checkpointing(trainer, tok)
    trainable_p = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    total_p = sum(p.numel() for p in trainer.model.parameters())
    pct_p = (trainable_p / max(1, total_p)) * 100.0
    l_scope_str = f" · layers={layers_scope}" if layers_to_transform else ""
    start_line = (
        f"[{time.time() - t0:6.1f}s] Started {trainer_type} ({peft_method}{l_scope_str}) · "
        f"Trainable: {trainable_p:,} / {total_p:,} params ({pct_p:.2f}%) · Optim={opt_summary}"
    )
    log_lines.append(start_line)
    log_space("TRAIN", start_line)

    # 7. Run trainer.train() in background worker thread
    if RUN_HOOKS.get("ready"):
        RUN_HOOKS["ready"](trainer, tok)
    train_err: list[Exception] = []

    def _train_worker():
        try:
            torch.set_num_threads(CPU_THREADS)
            torch.set_flush_denormal(True)
        except Exception:
            pass
        try:
            if resolved_resume is not None:
                trainer.train(resume_from_checkpoint=resolved_resume)
            else:
                trainer.train()
        except Exception as e:
            train_err.append(e)

    worker = Thread(target=_train_worker, daemon=True)
    worker.start()

    while worker.is_alive():
        time.sleep(0.6)
        step_str = f"Step {int(metrics_list[-1]['step'])}/{tot_train_steps}" if metrics_list else "Step 1 running…"
        yield (
            render_training_svg(metrics_list, f"{trainer_type} · {repo_id}"),
            "\n".join(log_lines[-24:]),
            None,
            format_telemetry_html(repo_id, f"⚒ Training ({step_str})", active=True),
        )

    worker.join(timeout=2.0)

    if train_err:
        e = train_err[-1]
        err_msg = f"⚠️ Training error: {type(e).__name__}: {e}"
        log_lines.append(err_msg)
        log_space("ERROR", err_msg)
        # Full traceback to the Space container log only (the UI keeps the one-line message)
        import traceback

        traceback.print_exception(type(e), e, e.__traceback__, limit=12)
        del trainer
        del model
        release_process_ram()
        yield (
            render_training_svg(metrics_list, f"{trainer_type} · {repo_id}"),
            "\n".join(log_lines[-24:]),
            None,
            format_telemetry_html(repo_id, "Training failed"),
        )
        raise RuntimeError(str(e)) from e

    if also_opt is not None and also_opt.pi is not None:
        w = also_opt.pi * also_opt.pi.numel()
        also_line = (
            f"[{time.time() - t0:6.1f}s] ⚖️ ALSO row weights c·π: min {w.min():.3f} · max {w.max():.3f} · "
            f"{int((w > 1.1).sum())} of {w.numel()} rows above 1.1× (heaviest: rows {w.topk(min(3, w.numel())).indices.tolist()})"
        )
        log_lines.append(also_line)
        log_space("TRAIN", also_line)

    # 8. If Typed Decision Model: run `FastDecisionModel.calibrate` & `evaluate`!
    if is_typed_decision_ds and decision_eval_items:
        cal_stats = CPUFastDecisionModel.calibrate(trainer.model, tok, decision_eval_items, max_cal=_DECISION_EVAL_N)
        pre_acc = f"{pre_eval['accuracy'] * 100:.1f}% → " if pre_eval else ""
        cal_line = (
            f"[{time.time() - t0:6.1f}s] 🎯 FastDecisionModel.calibrate & evaluate ({cal_stats['n_evaluated']} held-out): "
            f"Acc={pre_acc}{cal_stats['accuracy'] * 100:.1f}% · T*={cal_stats['temperature']:.3f} · "
            f"ECE={cal_stats['ece_before']:.4f} → {cal_stats['ece_after']:.4f} · by_type={cal_stats['by_type']}"
        )
        log_lines.append(cal_line)
        log_space("DECISION", cal_line)
        # Save calibration config into output directory (read back by the live predictor)
        with open(os.path.join(out_dir, _DECISION_CFG_FILE), "w", encoding="utf-8") as f:
            json.dump({"temperature": cal_stats["temperature"], "eval": cal_stats}, f, indent=2)

    # 9. Final Evaluation Pass if `eval_ds` is present
    elif eval_ds is not None:
        try:
            ev_res = trainer.evaluate()
            ev_l = float(ev_res.get("eval_loss", 0.0))
            ev_ppl = math.exp(min(20.0, ev_l))
            ev_acc = float(ev_res.get("eval_token_acc", 0.0))
            ppl_txt = "" if is_dft else f" · perplexity={ev_ppl:.2f}"
            fin_ev = f"[{time.time() - t0:6.1f}s] 🧪 Final Evaluation: eval_loss={ev_l:.4f}{ppl_txt} · token_acc={ev_acc * 100:.1f}%"
            log_lines.append(fin_ev)
            log_space("EVAL", fin_ev)
        except Exception as e:
            log_lines.append(f"⚠️ Final eval warning: {e}")

    # 10. Save Final Adapter, Tokenizer & Optional Optimizer States, Create .zip, and Push to Hub
    if hasattr(custom_opt, "eval") and callable(getattr(custom_opt, "eval")):
        try:
            custom_opt.eval()
        except Exception:
            pass

    if (method_params or {}).get("single_checkpoint"):
        out_dir = os.path.join(out_dir, f"checkpoint-{int(trainer.state.global_step)}")
        os.makedirs(out_dir, exist_ok=True)
    if structured_cfg is not None:
        trainer._save(out_dir)
    elif not ((method_params or {}).get("single_checkpoint") and
              (os.path.exists(os.path.join(out_dir, "adapter_model.safetensors")) or os.path.exists(os.path.join(out_dir, "model.safetensors")))):
        trainer.model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    # How this checkpoint expects to be prompted, so hot-swap serves it with the training format
    raw_trained = bool(is_cpt or is_typed_decision_ds or "raw" in (chat_template_mode or "").lower())
    try:
        with open(os.path.join(out_dir, TRAIN_META_FILE), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "base_model": repo_id,
                    "trainer_type": trainer_type,
                    "peft_method": peft_method,
                    "chat_template_mode": chat_template_mode,
                    "raw_completion": raw_trained,
                    "full_model": peft_cfg is None and structured_cfg is None,
                },
                f,
                indent=2,
            )
    except Exception:
        pass
    if save_optimizer_state and trainer.optimizer is not None and not (
        (method_params or {}).get("single_checkpoint") and os.path.exists(os.path.join(out_dir, "optimizer.pt"))
    ):
        try:
            torch.save(trainer.optimizer.state_dict(), os.path.join(out_dir, "optimizer.pt"))
            if trainer.lr_scheduler is not None:
                torch.save(trainer.lr_scheduler.state_dict(), os.path.join(out_dir, "scheduler.pt"))
        except Exception:
            pass

    LAST_TRAINED_ADAPTER_PATH = out_dir

    zip_base = os.path.join(EXPORT_DIR, safe_run)
    zip_path = None if (method_params or {}).get("no_export_archive") else shutil.make_archive(zip_base, "zip", out_dir)
    elapsed_total = time.time() - t0
    train_step_count = max(1, int(getattr(trainer.state, "global_step", 0) or 0) or len([m for m in metrics_list if "loss" in m]))
    avg_step_s = elapsed_total / train_step_count
    done_msg = (
        f"[{elapsed_total:6.1f}s] ✓ Saved trained {peft_method} checkpoint to `{out_dir}` "
        f"({train_step_count} steps, avg {avg_step_s:.2f}s/step · optimizer_state={save_optimizer_state}"
        f"{' · .zip ready' if zip_path else ''})."
    )
    log_lines.append(done_msg)
    log_space("TRAIN", done_msg)

    if push_to_hub:
        target_hub = (hub_model_id or "").strip()
        w_tok = (hf_write_token or os.environ.get("HF_TOKEN") or "").strip()
        if target_hub and w_tok:
            try:
                api = HfApi(token=w_tok)
                if "/" not in target_hub:
                    uname = api.whoami().get("name", "user")
                    target_hub = f"{uname}/{target_hub}"
                api.create_repo(repo_id=target_hub, repo_type="model", private=bool(private_repo), exist_ok=True)
                train_losses = [m["loss"] for m in metrics_list if "loss" in m]
                final_loss = train_losses[-1] if train_losses else 0.0
                ckpts_saved = [int(m["ckpt_step"]) for m in metrics_list if "ckpt_step" in m]
                card = f"""---
base_model: {repo_id}
library_name: peft
tags:
- small-lm-bistro
- {trainer_type.lower().replace(' ', '-')}
- {peft_method.lower().replace(' ', '-')}
- trl
- cpu-trained
---

# {target_hub} ({trainer_type} · {peft_method})

Trained on CPU in **Small LM Bistro** (`v2.2`).

- **Base Model:** [`{repo_id}`](https://huggingface.co/{repo_id})
- **Dataset:** `{hub_dataset_id if 'hub' in source_type.lower() else source_type}` (`{len(train_ds)}` train rows, streaming=`{streaming}`, shuffled=`{shuffle_samples}`)
- **Method:** `{trainer_type}` · `{peft_method}` (`r={lora_r}`, `alpha={lora_alpha}`, `targets={target_modules_str}`, `responses_only={train_on_responses_only}`)
- **Optimizer & Schedule:** `{opt_summary}`
- **Checkpoints Saved:** `{ckpts_saved}` (`save_strategy={sv_strat}`, `save_steps={save_steps}`, `hub_strategy={hub_strategy}`, `optimizer_state={save_optimizer_state}`)
- **Training Speed:** `{train_step_count}` steps in `{elapsed_total:.1f}s` (`{avg_step_s:.2f}s/step` on 2 Xeon vCPUs) · Final Loss: `{final_loss:.4f}`
"""
                with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as f:
                    f.write(card)
                api.upload_folder(
                    repo_id=target_hub,
                    folder_path=out_dir,
                    repo_type="model",
                    commit_message=f"Upload final {trainer_type} {peft_method} adapter + checkpoints ({train_step_count} steps)",
                )
                hub_msg = f"[{time.time() - t0:6.1f}s] ✓ Pushed final adapter & checkpoints to Hub: https://huggingface.co/{target_hub} ({'private' if private_repo else 'public'})"
                log_lines.append(hub_msg)
                log_space("HUB", hub_msg)
            except Exception as e:
                err_h = f"⚠️ Hub push error: {e}"
                log_lines.append(err_h)
                log_space("ERROR", err_h)
        else:
            log_lines.append("⚠️ Skipped Hub push: specify Target Hub Repo ID and HF Write Token.")

    del trainer
    del model
    release_process_ram()

    yield (
        render_training_svg(metrics_list, f"{trainer_type} · {repo_id} (COMPLETE)"),
        "\n".join(log_lines[-24:]),
        zip_path,
        format_telemetry_html(repo_id, f"✓ Trained in {elapsed_total:.1f}s ({avg_step_s:.1f}s/st)"),
    )


# ── 6. Live Typed Decision Predictor (`FastDecisionModel.predict`) ────────────

def _read_adapter_side_files(src: str, token: str | None) -> tuple[dict[str, Any], str | None]:
    """Return `(train_meta, chat_template)` saved with a local or Hub adapter (`repo::checkpoint-N` allowed)."""
    from huggingface_hub import hf_hub_download

    from .quant_peft import _resolve_adapter_source

    meta: dict[str, Any] = {}
    tpl: str | None = None
    try:
        loc, kw = _resolve_adapter_source(src, token)
    except Exception:
        return meta, tpl
    sub = kw.get("subfolder", "")

    def _fetch(name: str) -> str | None:
        for folder in ([sub, ""] if sub else [""]):
            if os.path.isdir(loc):
                p = os.path.join(loc, name) if not folder else os.path.join(loc, folder, name)
                if os.path.isfile(p):
                    return p
                # a local `checkpoint-N` dir keeps its meta one level up
                parent = os.path.join(os.path.dirname(loc.rstrip("/")), name)
                if folder == "" and os.path.isfile(parent):
                    return parent
                continue
            try:
                return hf_hub_download(loc, name, subfolder=folder or None, token=token)
            except Exception:
                continue
        return None

    try:
        p = _fetch(TRAIN_META_FILE)
        if p:
            meta = json.load(open(p, encoding="utf-8"))
    except Exception:
        meta = {}
    try:
        p = _fetch("chat_template.jinja")
        if p:
            tpl = open(p, encoding="utf-8").read()
        else:
            p = _fetch("tokenizer_config.json")
            if p:
                ct = json.load(open(p, encoding="utf-8")).get("chat_template")
                if isinstance(ct, list):
                    ct = next((c.get("template") for c in ct if c.get("name") == "default"), None)
                tpl = ct if isinstance(ct, str) and ct.strip() else None
    except Exception:
        tpl = None
    return meta, tpl


def _apply_training_prompt_format(bundle: Any, meta: dict[str, Any], tpl: str | None) -> str:
    """Make Bistro chat prompt the hot-swapped model the way it was trained (template, or raw completion)."""
    if bundle is None:
        return ""
    if not hasattr(bundle, "_orig_prompt_fmt"):
        bundle._orig_prompt_fmt = (
            getattr(bundle.tokenizer, "chat_template", None), bundle.is_base_model, bundle.template_source
        )
    if meta.get("raw_completion"):
        bundle.is_base_model = True
        bundle.template_source = "atelier (raw completion)"
        return " · prompts as raw completion (as trained)"
    if tpl and bundle.tokenizer is not None:
        try:
            bundle.tokenizer.chat_template = tpl
        except Exception:
            return ""
        bundle.is_base_model = False
        bundle.template_source = "atelier-trained"
        return " · chat template from training"
    return ""


def _decision_temperature(adapter_dir: str) -> float | None:
    for name in (_DECISION_CFG_FILE, _LEGACY_DECISION_CFG_FILE):
        p = os.path.join(adapter_dir, name)
        if os.path.exists(p):
            try:
                return float(json.load(open(p, encoding="utf-8")).get("temperature", 1.0))
            except Exception:
                return None
    return None


def run_live_decision_prediction(
    model_choice: str,
    custom_repo: str,
    state_input: str,
    questions_json_str: str,
) -> str:
    """Run `CPUFastDecisionModel.predict(model, tokenizer, state, questions)` using the active or freshly trained model."""
    try:
        questions = json.loads(questions_json_str)
    except Exception as e:
        raise ValueError(f"Questions schema is not valid JSON: {e}") from e
    if not isinstance(questions, dict) or not questions:
        raise ValueError('Questions schema must be a JSON object, e.g. {"label": {"type": "choice", "criteria": ["a", "b"]}}.')

    bundle = ENGINE.load(model_choice=model_choice, custom_repo=custom_repo)
    src_note = "base model"
    adapter = LAST_TRAINED_ADAPTER_PATH
    if adapter and os.path.isdir(adapter):
        meta, _ = _read_adapter_side_files(adapter, None)
        same_base = not meta.get("base_model") or meta.get("base_model") == bundle.repo_id
        if same_base and not meta.get("full_model"):
            if not any(adapter in a for a in (bundle.active_adapters or [])):
                load_and_mix_peft_adapters(adapter_1=adapter, weight_1=1.0)
            t_cal = _decision_temperature(adapter)
            if t_cal is not None:
                CPUFastDecisionModel.TEMPERATURE[id(bundle.model)] = t_cal
            src_note = f"trained adapter `{os.path.basename(adapter)}`" + (f", T*={t_cal:.3f}" if t_cal else "")

    answers = CPUFastDecisionModel.predict(bundle.model, bundle.tokenizer, state_input, questions)
    lines = [f"=== FAST DECISION MODEL PREDICTION ({bundle.repo_id} · {src_note}) ==="]
    for name, res in answers.items():
        probs_fmt = {k: round(v, 3) for k, v in res["probabilities"].items()}
        lines.append(f"• {name} ({res['type']}) → answer: {repr(res['answer'])} (conf={res['confidence']:.3f}) | probs={probs_fmt}")
    out_txt = "\n".join(lines)
    log_space("DECISION", out_txt.replace("\n", " | "))
    return out_txt


def hotswap_trained_adapter_to_bistro(
    model_choice: str,
    custom_repo: str,
    adapter_source: str = "",
    hf_token: str = "",
    load_kwargs: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Load the base model and attach an adapter (or load a full fine-tune) into the Bistro Chat tab.

    `adapter_source` (optional): Hub repo ID (public/private, `repo::subfolder` allowed) or local path;
    blank = the checkpoint trained in this session. `hf_token` enables private base/adapter repos.
    `load_kwargs`: the Bistro tab's load settings (dtype, quant, ...), so the chat reuses this exact model.
    Returns `(status_message, repo_or_path_loaded_as_base)`.
    """
    src = (adapter_source or "").strip()
    if not src:
        if not LAST_TRAINED_ADAPTER_PATH or not os.path.exists(LAST_TRAINED_ADAPTER_PATH):
            raise ValueError(
                "No adapter trained in this session. Enter an adapter Hub repo ID / path in the hot-swap field "
                "(add an HF token for private repos), or train one first."
            )
        src = LAST_TRAINED_ADAPTER_PATH
    tok = (hf_token or "").strip()
    lkw = dict(load_kwargs or {})
    meta, tpl = _read_adapter_side_files(src, tok or None)

    is_full = bool(meta.get("full_model")) or (
        os.path.isdir(src)
        and not os.path.isfile(os.path.join(src, "adapter_config.json"))
        and os.path.isfile(os.path.join(src, "config.json"))
    )
    if is_full:
        # Full fine-tune: the checkpoint itself is the model
        bundle = ENGINE.load(model_choice=model_choice, custom_repo=src, hf_token=tok, **lkw)
        fmt = _apply_training_prompt_format(bundle, meta, tpl)
        return f"✓ Loaded full fine-tuned model `{src}`{fmt} · Ready in ◉ BISTRO tab!", src

    base = (meta.get("base_model") or "").strip() or resolve_repo_id(model_choice, custom_repo)
    bundle = ENGINE.load(model_choice=model_choice, custom_repo=base, hf_token=tok, **lkw)
    msg = load_and_mix_peft_adapters(adapter_1=src, weight_1=1.0, hf_token=tok)
    fmt = _apply_training_prompt_format(ENGINE.current, meta, tpl)
    return f"{msg}{fmt} · Ready in ◉ BISTRO tab!", base
