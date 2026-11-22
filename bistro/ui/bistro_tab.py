"""Tab 1: ◉ BISTRO · INFERENCE — Universal SLM & Multimodal Chat, Sampling, Pre-Quantization & PEFT Mixing."""
import inspect
import json
from types import SimpleNamespace

import gradio as gr

from ..chat import (
    export_chat_history,
    rebuild_display_history,
    request_stop_generation,
    stream_response,
)
from ..config import (
    CHAT_TEMPLATE_PRESETS,
    DEFAULT_STOP_STRINGS,
    DEFAULT_SYSTEM_PROMPT,
    MODEL_NAMES,
    SYSTEM_PRESETS,
    resolve_repo_id,
)
from ..accel import ACCEL, COMPILE_MODES
from ..engine import ENGINE
from .. import quant_plan as QP
from ..quant_peft import (
    load_and_mix_peft_adapters,
    quantize_and_optionally_push,
    unload_peft_adapters,
)
from ..telemetry import clear_hf_disk_cache, format_telemetry_html
from . import advisor as AD
from .common import _filter_kw, ctl, guard, out, split, sub
from ..speculative import DRAFT_PRESETS, SPEC_MODES
from .steer_panel import build_steer_panel


def _make_chatbot(**kwargs) -> gr.Chatbot:
    sig = inspect.signature(gr.Chatbot.__init__).parameters
    if "type" in sig:
        kwargs["type"] = "messages"
    return gr.Chatbot(**_filter_kw(gr.Chatbot.__init__, **kwargs))


NATIVE_TEMPLATE = "native (model's own)"
NANOQUANT_CHOICE = "nanoquant (sub-1-bit)"


def build_bistro_tab(telem_html_comp: gr.HTML) -> SimpleNamespace:
    B = SimpleNamespace()

    with gr.Tab("◉ BISTRO · INFERENCE"):
        B.raw_history = gr.State([])
        B.adv_mode, B.adv_box = AD.bar()

        with split():
            # ── LEFT COLUMN: Model, Sampling, Quantization & PEFT Dials ──────
            with ctl():
                sub("model & architecture")
                B.model_choice = gr.Dropdown(
                    label="Select Model",
                    choices=list(MODEL_NAMES.keys()),
                    value="Baguettotron 600m",
                    allow_custom_value=True,
                )
                B.custom_repo = gr.Textbox(
                    label="Custom Hub Repo ID",
                    placeholder="optional: owner/model-name (any HF Hub repo)",
                    lines=1,
                )
                with gr.Row():
                    B.dtype_choice = gr.Dropdown(
                        label="Weights Dtype",
                        choices=["auto", "bfloat16", "float32", "float16"],
                        value="auto",
                    )
                    B.quant_choice = gr.Dropdown(
                        label="On-Load Quantization",
                        choices=["none", "dynamic_int8", "dynamic_int8_channel", "dynamic_fp16", "int8_weight_only", "int4_weight_only", "quanto_int8",
                                 "quanto_int4", "quanto_float8", "nf4 (bitsandbytes)"],
                        value="none",
                    )
                with gr.Row():
                    B.load_mode = gr.Dropdown(
                        label="Execution Backend",
                        choices=["in RAM", "disk offload (layer stream)", "transformers pipeline"],
                        value="in RAM",
                    )
                    B.attn_impl = gr.Dropdown(
                        label="Attention Kernel",
                        choices=["auto", "sdpa", "eager"],
                        value="auto",
                    )
                with gr.Row():
                    B.load_btn = gr.Button("Load / Inspect", variant="primary", scale=2)
                    B.unload_btn = gr.Button("Unload RAM", variant="secondary", scale=1)
                    B.prune_btn = gr.Button("Prune Cache", variant="secondary", scale=1)

                with gr.Accordion("Quantization Composer · per part of the model", open=False):
                    B.qp_on = gr.Checkbox(value=False, label="Use this plan instead of On-Load Quantization")
                    with gr.Row():
                        B.qp_act = gr.Dropdown(label="Activations (all quantized Linears)", choices=list(QP.ACT_MODES), value="auto")
                        B.qp_inspect = gr.Button("Inspect checkpoint parts (no download)", variant="secondary")
                    B.qp = {}
                    grid = [g for g in QP.GROUPS]
                    for i in range(0, len(grid), 4):
                        with gr.Row():
                            for g in grid[i:i + 4]:
                                emb = g in ("embeddings", "per_layer_embeddings")
                                B.qp[g] = gr.Dropdown(label=QP.GROUP_LABELS[g], value="keep",
                                                      choices=list(QP.EMBED_FORMATS if emb else QP.LINEAR_FORMATS))
                    B.qp_table = gr.Dataframe(headers=["part", "size in checkpoint", "weights", "kernel", "note"],
                                              value=QP.plan_rows({}), interactive=False, wrap=True)
                B.quant_effective = gr.Textbox(value="none", visible=False)

                B.model_status = gr.Textbox(
                    label="Active Model & Reasoning Telemetry",
                    value="Default: PleIAs/baguettotron-600m (loads automatically on first message or click Load / Inspect)",
                    interactive=False,
                    lines=3,
                    elem_classes=["nx-status"],
                )

                # ── Submenu 1: System Prompt & Chat Template ──
                with gr.Accordion("System Prompt & Chat Template", open=False):
                    B.sys_preset = gr.Dropdown(
                        label="System Preset",
                        choices=list(SYSTEM_PRESETS.keys()),
                        value="Default Concise Assistant",
                    )
                    B.system_prompt = gr.Textbox(
                        label="System Prompt",
                        value=DEFAULT_SYSTEM_PROMPT,
                        lines=3,
                    )
                    with gr.Row():
                        B.max_history_turns = gr.Slider(
                            0, 32, value=6, step=1, label="History Turns"
                        )
                        B.template_mode = gr.Dropdown(
                            label="Template Mode",
                            choices=["auto (model template)", "raw completion (no chat tags)"],
                            value="auto (model template)",
                        )
                    with gr.Row():
                        B.add_gen_prompt = gr.Checkbox(value=True, label="Add Generation Prompt")
                        B.continue_final = gr.Checkbox(value=False, label="Continue Final Message")
                    B.template_preset = gr.Dropdown(
                        label="Template Preset",
                        choices=[NATIVE_TEMPLATE] + [k for k, v in CHAT_TEMPLATE_PRESETS.items() if v["template"] and v["response_tag"]],
                        value=NATIVE_TEMPLATE,
                    )
                    B.custom_template = gr.Textbox(
                        label="Custom Jinja Chat Template",
                        placeholder="Leave blank to use the model's native chat_template (or ChatML fallback)",
                        lines=3,
                    )

                # ── Submenu 2: Core Sampling Parameters ──
                with gr.Accordion("Core Sampling (Temp · Top-P · Top-K · Min-P · Rep Penalty)", open=True):
                    with gr.Row():
                        B.max_new_tokens = gr.Slider(
                            16, 32768, value=512, step=16, label="Max New Tokens"
                        )
                        B.temperature = gr.Slider(
                            0.01, 2.0, value=0.4, step=0.01, label="Temperature"
                        )
                    with gr.Row():
                        B.top_p = gr.Slider(
                            0.05, 1.0, value=0.9, step=0.01, label="Top-P (Nucleus)"
                        )
                        B.top_k = gr.Slider(
                            0, 200, value=50, step=1, label="Top-K"
                        )
                    with gr.Row():
                        B.min_p = gr.Slider(
                            0.0, 0.5, value=0.0, step=0.01, label="Min-P"
                        )
                        B.repetition_penalty = gr.Slider(
                            1.0, 2.0, value=1.05, step=0.01, label="Repetition Penalty"
                        )
                    with gr.Row():
                        B.do_sample = gr.Checkbox(value=True, label="Sample (do_sample)")
                        B.seed = gr.Number(value=-1, precision=0, label="Seed")
                        B.prompt_lookup = gr.Slider(
                            0, 10, value=0, step=1, label="Prompt Lookup Tokens (CPU Speedup)"
                        )

                # ── Submenu 3: Advanced Decoding & Context Scaling ──
                with gr.Accordion("Advanced Decoding (Beam · DoLa · CFG · Contrastive · KV Cache · PLD)", open=False):
                    with gr.Row():
                        B.typical_p = gr.Slider(0.1, 1.0, value=1.0, step=0.05, label="Typical-P")
                        B.no_repeat_ngram = gr.Slider(0, 10, value=0, step=1, label="No-Repeat N-Gram")
                    with gr.Row():
                        B.num_beams = gr.Slider(1, 8, value=1, step=1, label="Num Beams")
                        B.length_penalty = gr.Slider(-2.0, 2.0, value=1.0, step=0.1, label="Length Penalty")
                    with gr.Row():
                        B.penalty_alpha = gr.Slider(0.0, 1.0, value=0.0, step=0.05, label="Contrastive Penalty α")
                        B.dola_layers = gr.Dropdown(
                            label="DoLa Contrasting Layers",
                            choices=["none", "low", "high"],
                            value="none",
                        )
                    with gr.Row():
                        B.guidance_scale = gr.Slider(1.0, 5.0, value=1.0, step=0.1, label="CFG Guidance Scale")
                        B.negative_prompt = gr.Textbox(
                            label="Negative Prompt (for CFG)",
                            placeholder="used when CFG > 1.0",
                            lines=1,
                        )
                    with gr.Row():
                        B.cache_impl = gr.Dropdown(
                            label="KV Cache Strategy",
                            choices=["auto (default)", "dynamic", "static", "offloaded"],
                            value="auto (default)",
                        )
                        B.use_cache = gr.Checkbox(value=True, label="Use KV Cache")
                    with gr.Row():
                        B.max_input_tokens = gr.Slider(
                            128, 131072, value=4096, step=128, label="Max Input Context Tokens"
                        )
                        B.min_new_tokens = gr.Slider(0, 8192, value=0, step=8, label="Min New Tokens")
                    with gr.Row():
                        B.rope_mode = gr.Dropdown(
                            label="RoPE Context Scaling",
                            choices=["none", "linear", "dynamic", "yarn"],
                            value="none",
                        )
                        B.rope_factor = gr.Slider(1.0, 32.0, value=1.0, step=0.5, label="RoPE Factor")
                    with gr.Row():
                        B.stop_strings = gr.Textbox(
                            label="Stop Strings",
                            value=", ".join(DEFAULT_STOP_STRINGS),
                            lines=1,
                        )
                        B.skip_special = gr.Checkbox(value=True, label="Skip Special Tokens")
                    with gr.Row():
                        B.gguf_file = gr.Textbox(
                            label="GGUF File (optional)",
                            placeholder="auto-detected for GGUF repos",
                            lines=1,
                        )
                        B.trust_remote = gr.Checkbox(value=True, label="Trust Remote Code")
                        B.auto_prune = gr.Checkbox(value=False, label="Auto-Prune Disk Cache")

                # ── Submenu 3b: decode speed-ups ──
                with gr.Accordion("Speed-Ups (Speculative Decoding · torch.compile)", open=False):
                    B.spec_mode = gr.Dropdown(label="Speculative Decoding", choices=SPEC_MODES, value="off")
                    B.spec_repo = gr.Dropdown(label="Draft Model or Drafter Repo", choices=DRAFT_PRESETS, value=DRAFT_PRESETS[0],
                                              allow_custom_value=True)
                    with gr.Row():
                        B.spec_tokens = gr.Slider(0, 16, value=0, step=1, label="Draft Tokens per Check")
                        B.spec_skip = gr.Slider(0.1, 0.8, value=0.5, step=0.05, label="Skipped Layer Fraction")
                    with gr.Row():
                        B.spec_conf = gr.Slider(0.0, 0.9, value=0.0, step=0.05, label="Drafter Confidence Floor")
                        B.compile_mode = gr.Dropdown(label="torch.compile", choices=COMPILE_MODES, value="off")
                    B.accel_status = gr.Textbox(label="Speed-Up Status", value=ACCEL.describe(), lines=1, interactive=False)

                # ── Submenu 4: Pre-Quantize & Save to Hub (Closed by default) ──
                with gr.Accordion("Pre-Quantize & Save to Hub", open=False):
                    with gr.Row():
                        B.q_scheme = gr.Dropdown(
                            label="Quantization Scheme",
                            choices=[
                                "as loaded (On-Load scheme or Composer plan)",
                                "quanto_int8",
                                "quanto_int4",
                                "quanto_float8",
                                "dynamic_int8",
                                "bfloat16",
                                "float16",
                                NANOQUANT_CHOICE,
                            ],
                            value="quanto_int8",
                        )
                        B.q_push = gr.Checkbox(value=False, label="Push Quantized Model to Hub")
                    with gr.Group(visible=False) as B.nq_group:
                        with gr.Row():
                            B.nq_bits = gr.Slider(0.3, 2.0, value=1.0, step=0.05, label="NanoQuant Bits / Weight")
                            B.nq_schedule = gr.Dropdown(
                                label="Reconstruction Schedule",
                                choices=["per-block (fast)", "per-linear (reference)"],
                                value="per-block (fast)",
                            )
                        with gr.Row():
                            B.nq_calib = gr.Slider(4, 128, value=16, step=4, label="Calibration Windows")
                            B.nq_seqlen = gr.Slider(64, 2048, value=128, step=64, label="Calibration Window Tokens")
                        with gr.Row():
                            B.nq_admm = gr.Slider(0, 400, value=60, step=10, label="ADMM Iterations")
                            B.nq_lr = gr.Number(value=1e-3, label="Block Tuning LR", precision=6)
                        with gr.Row():
                            B.nq_nonfact = gr.Slider(0, 8, value=2, step=1, label="Pre-Factorization Tuning Epochs")
                            B.nq_fact = gr.Slider(0, 8, value=4, step=1, label="Binary-Factor Tuning Epochs")
                            B.nq_kd = gr.Slider(0, 8, value=1, step=1, label="Scale Distillation Epochs")
                        B.nq_data = gr.Textbox(
                            label="Calibration Data",
                            value="wikitext",
                            placeholder="wikitext · any Hub text dataset ID · or paste text",
                            lines=1,
                        )
                    with gr.Row():
                        B.q_repo = gr.Textbox(
                            label="Target Hub Repo ID",
                            placeholder="username/model-quantized",
                            lines=1,
                        )
                        B.q_private = gr.Checkbox(value=True, label="Private Repository")
                    B.hf_token = gr.Textbox(
                        label="HF Token",
                        type="password",
                        placeholder="hf_... (read token for private/gated models & adapters; write token for pushing)",
                        lines=1,
                    )
                    B.q_btn = gr.Button("Quantize Loaded Model (and Push if checked)", variant="secondary")
                    B.q_status = gr.Textbox(
                        label="Quantization Status",
                        interactive=False,
                        lines=2,
                        elem_classes=["nx-status"],
                    )

                # ── Submenu 5: Co-Load & Mix LoRA / PEFT Adapters (Closed by default) ──
                with gr.Accordion("Co-Load & Mix LoRA / PEFT Adapters", open=False):
                    with gr.Row():
                        B.peft_repo1 = gr.Textbox(
                            label="Primary Adapter (Repo ID or Local Path)",
                            placeholder="username/lora-adapter or /tmp/bistro_workspace/adapters/...",
                            scale=3,
                        )
                        B.peft_w1 = gr.Slider(0.0, 2.0, value=1.0, step=0.05, label="Adapter 1 Weight", scale=2)
                    with gr.Row():
                        B.peft_repo2 = gr.Textbox(
                            label="Secondary Adapter (Optional Mix)",
                            placeholder="optional 2nd adapter to combine",
                            scale=3,
                        )
                        B.peft_w2 = gr.Slider(0.0, 2.0, value=0.5, step=0.05, label="Adapter 2 Weight", scale=2)
                    with gr.Row():
                        B.peft_comb = gr.Dropdown(
                            label="Adapter Combination Type",
                            choices=["linear", "ties", "dare_linear", "dare_ties", "svd"],
                            value="linear",
                        )
                        B.peft_merge = gr.Checkbox(value=False, label="Merge into Base Weights")
                    B.peft_token = gr.Textbox(
                        label="HF Token (for private adapter repos)",
                        type="password",
                        placeholder="hf_... read token; blank = use token from Model Loading / Quantize section. Subfolder: repo::checkpoint-8",
                        lines=1,
                    )
                    with gr.Row():
                        B.peft_load_btn = gr.Button("Attach / Mix Adapter(s)", variant="secondary")
                        B.peft_unload_btn = gr.Button("Detach Adapters", variant="secondary")
                    B.peft_status = gr.Textbox(
                        label="PEFT Status",
                        interactive=False,
                        lines=2,
                        elem_classes=["nx-status"],
                    )

            # ── RIGHT COLUMN: Chatbot, Reasoning Controls, Multimodal & Export ──
            with out("nx-sticky"):
                B.chatbot = _make_chatbot(label="Conversation", height=510)

                with gr.Row(elem_classes=["nx-reasoning-row"]):
                    B.reasoning_mode = gr.Radio(
                        choices=["auto", "on", "off"],
                        value="auto",
                        label="Reasoning / Thinking (Inference)",
                        scale=3,
                    )
                    B.show_reasoning = gr.Checkbox(
                        value=True,
                        label="Display Reasoning in Chat",
                        scale=2,
                    )

                B.msg = gr.Textbox(
                    label="Your message",
                    placeholder="Enter a prompt or attach multimodal media below…",
                    lines=3,
                    max_lines=10,
                    elem_classes=["nx-msg-box"],
                )
                with gr.Row(elem_classes=["nx-action-row"]):
                    B.submit_btn = gr.Button("Send ▶", variant="primary", scale=3, min_width=90)
                    B.stop_btn = gr.Button("Stop", variant="stop", scale=1, min_width=70)
                    B.clear_btn = gr.Button("Clear", variant="secondary", scale=1, min_width=70)

                with gr.Accordion("Multimodal Inputs (Image · Audio · Video)", open=False):
                    with gr.Row():
                        B.img_in = gr.Image(type="filepath", label="Image Input (VLM)", height=150)
                        B.aud_in = gr.Audio(type="filepath", label="Audio Input (Speech/Audio LM)")
                        B.vid_in = gr.Video(label="Video Input (Keyframes VLM)", height=150)

                with gr.Accordion("Export & Transcript", open=False):
                    with gr.Row():
                        B.exp_fmt = gr.Dropdown(
                            label="Export Format",
                            choices=["txt", "md", "json"],
                            value="txt",
                        )
                        B.exp_think = gr.Checkbox(
                            value=True,
                            label="Include Reasoning in Export",
                        )
                        B.exp_btn = gr.Button("Download Chat History", variant="secondary")
                    B.exp_file = gr.File(label="Exported Transcript")

        # ── Foot of the tab: activation steering (closed by default) ──
        build_steer_panel(B)

        # ── Event Handlers ───────────────────────────────────────────────────

        @guard
        def on_load_model(
            m_choice, c_repo, dt, qt, l_mode, a_impl, r_mode, r_fac, tr_rem, gguf, tok, prune
        ):
            bundle = ENGINE.load(
                model_choice=m_choice,
                custom_repo=c_repo,
                dtype_choice=dt,
                quant_choice=qt,
                load_mode=l_mode,
                attn_impl=a_impl,
                rope_mode=r_mode,
                rope_factor=r_fac,
                trust_remote_code=tr_rem,
                gguf_file=gguf,
                hf_token=tok,
                auto_prune_disk=prune,
                force_reload=True,
            )
            rc = bundle.reasoning
            status = f"{bundle.summary()}\nReasoning: {rc.note}"
            telem = format_telemetry_html(bundle.repo_id, "Ready")
            return status, telem

        @guard
        def on_unload():
            msg = ENGINE.unload_all(prune_disk=False)
            return msg, format_telemetry_html("no model loaded")

        @guard
        def on_prune():
            cur_repo = ENGINE.current.repo_id if ENGINE.current else ""
            msg = clear_hf_disk_cache(keep_repo_id=cur_repo)
            return msg, format_telemetry_html(cur_repo or "no model loaded", "Cache pruned")

        def on_preset_change(preset_name):
            return SYSTEM_PRESETS.get(preset_name, DEFAULT_SYSTEM_PROMPT)

        def on_template_preset_change(preset_name):
            return CHAT_TEMPLATE_PRESETS.get(preset_name, {}).get("template", "")

        def on_user_submit(user_msg, raw_hist, show_r, img_p, aud_p, vid_p):
            text = (user_msg or "").strip()
            media_tags = []
            if img_p:
                media_tags.append("[🖼️ Image attached]")
            if aud_p:
                media_tags.append("[🎙️ Audio attached]")
            if vid_p:
                media_tags.append("[🎞️ Video attached]")
            combined = " ".join(media_tags + ([text] if text else []))
            if not combined:
                combined = "Hello!"
            new_raw = list(raw_hist or []) + [{"role": "user", "content": combined}]
            return "", new_raw, rebuild_display_history(new_raw, show_r)

        @guard
        def on_chat_generate(
            raw_hist,
            fallback_msg,
            show_r,
            m_choice, c_repo, dt, qt, l_mode, a_impl, r_mode, r_fac, tr_rem, gguf, tok,
            sys_p, hist_turns, tpl_mode, cust_tpl, reas_mode, add_gen, cont_fin,
            max_new, min_new, max_in, do_s, temp, tp, tk, mp, typ_p, rep_p, nr_ng, len_p,
            beams, p_alpha, dola, cfg_s, neg_p, c_impl, u_cache, pld, seed, stops, skip_sp,
            img_p, aud_p, vid_p,
        ):
            if not raw_hist:
                fb = (fallback_msg or "").strip()
                if not fb:
                    return
                raw_hist = [{"role": "user", "content": fb}]
            user_msg = raw_hist[-1]["content"]
            yield from stream_response(
                user_message=user_msg,
                raw_history=raw_hist,
                show_reasoning=show_r,
                model_choice=m_choice,
                custom_repo=c_repo,
                dtype_choice=dt,
                quant_choice=qt,
                load_mode=l_mode,
                attn_impl=a_impl,
                rope_mode=r_mode,
                rope_factor=r_fac,
                trust_remote_code=tr_rem,
                gguf_file=gguf,
                hf_token=tok,
                system_prompt=sys_p,
                max_history_turns=hist_turns,
                template_mode=tpl_mode,
                custom_template=cust_tpl,
                reasoning_mode=reas_mode,
                add_gen_prompt=add_gen,
                continue_final=cont_fin,
                max_new_tokens=max_new,
                min_new_tokens=min_new,
                max_input_tokens=max_in,
                do_sample=do_s,
                temperature=temp,
                top_p=tp,
                top_k=tk,
                min_p=mp,
                typical_p=typ_p,
                repetition_penalty=rep_p,
                no_repeat_ngram_size=nr_ng,
                length_penalty=len_p,
                num_beams=beams,
                penalty_alpha=p_alpha,
                dola_layers=dola,
                guidance_scale=cfg_s,
                negative_prompt=neg_p,
                cache_impl=c_impl,
                use_cache=u_cache,
                prompt_lookup_num_tokens=pld,
                seed=seed,
                stop_strings_str=stops,
                skip_special_tokens=skip_sp,
                image_path=img_p,
                audio_path=aud_p,
                video_path=vid_p,
            )

        def on_toggle_reasoning_display(raw_hist, show_r):
            return rebuild_display_history(raw_hist or [], show_r)

        def on_clear():
            request_stop_generation()
            return [], []

        def _quantized_outputs(msg, scheme):
            cur = ENGINE.current
            cur_Summary = cur.summary() if cur else ""
            telem = format_telemetry_html(cur.repo_id if cur else "quantized", f"Quantized ({scheme})")
            if cur is not None:
                for k in list(ENGINE.cache.keys()):
                    ENGINE.cache[k] = cur
            return msg, cur_Summary, telem

        @guard
        def on_quantize(scheme, push, repo, tok, priv, nq_bits, nq_sched, nq_calib, nq_seqlen, nq_admm, nq_lr,
                        nq_nonfact, nq_fact, nq_kd, nq_data):
            if scheme != NANOQUANT_CHOICE:
                msg = quantize_and_optionally_push(
                    scheme=scheme,
                    push_to_hub=push,
                    target_repo_id=repo,
                    hf_write_token=tok,
                    private_repo=priv,
                )
                yield _quantized_outputs(msg, scheme)
                return
            import queue
            import threading

            lines: queue.Queue = queue.Queue()
            box: dict = {}
            nq_kwargs = dict(
                bits=float(nq_bits), schedule=str(nq_sched).split(" ")[0], n_calib=int(nq_calib),
                seqlen=int(nq_seqlen), admm_iters=int(nq_admm), lr=float(nq_lr or 1e-3),
                nonfact_epochs=int(nq_nonfact), fact_epochs=int(nq_fact), kd_epochs=int(nq_kd),
                dataset=(nq_data or "wikitext"),
            )

            def work():
                try:
                    box["msg"] = quantize_and_optionally_push(
                        scheme="nanoquant", push_to_hub=push, target_repo_id=repo, hf_write_token=tok,
                        private_repo=priv, nq_kwargs=nq_kwargs, progress=lines.put,
                    )
                except Exception as e:  # surfaced below through guard
                    box["err"] = e

            th = threading.Thread(target=work, daemon=True)
            th.start()
            log: list[str] = []
            while th.is_alive() or not lines.empty():
                try:
                    log.append(lines.get(timeout=1.0))
                except queue.Empty:
                    continue
                yield "\n".join(log[-6:]), gr.update(), gr.update()
            th.join()
            if "err" in box:
                raise box["err"]
            yield _quantized_outputs(box["msg"], "nanoquant")

        @guard
        def on_peft_load(r1, w1, r2, w2, comb, merge, tok, peft_tok):
            msg = load_and_mix_peft_adapters(
                adapter_1=r1,
                weight_1=w1,
                adapter_2=r2,
                weight_2=w2,
                combination_type=comb,
                merge_into_base=merge,
                hf_token=(peft_tok or "").strip() or tok,
            )
            cur_s = ENGINE.current.summary() if ENGINE.current else ""
            telem = format_telemetry_html(ENGINE.current.repo_id if ENGINE.current else "PEFT", "PEFT active")
            return msg, cur_s, telem

        @guard
        def on_peft_unload():
            msg = unload_peft_adapters()
            cur_s = ENGINE.current.summary() if ENGINE.current else ""
            telem = format_telemetry_html(ENGINE.current.repo_id if ENGINE.current else "base", "PEFT detached")
            return msg, cur_s, telem

        @guard
        def on_export(raw_hist, fmt, inc_think, sys_p):
            return export_chat_history(
                raw_history=raw_hist or [],
                export_format=fmt,
                include_reasoning=inc_think,
                system_prompt=sys_p,
            )

        # Wire events
        load_inputs = [
            B.model_choice, B.custom_repo, B.dtype_choice, B.quant_effective,
            B.load_mode, B.attn_impl, B.rope_mode, B.rope_factor,
            B.trust_remote, B.gguf_file, B.hf_token, B.auto_prune,
        ]
        B.load_btn.click(on_load_model, load_inputs, [B.model_status, telem_html_comp])
        # Picking a model, dtype or quantization only stages it: nothing loads until Load / Inspect (or the first message)
        def on_selection_changed(m_choice, c_repo, dt, qt):
            cur = ENGINE.current
            loaded = f"Loaded now: {cur.repo_id}" if cur is not None else "Nothing loaded yet"
            pick = (c_repo or "").strip() or m_choice
            if str(qt).startswith("plan:"):
                qt = QP.plan_label(json.loads(qt[5:]))
            return f"Selected: {pick} · dtype {dt} · quantization {qt}\nPress Load / Inspect to load it. {loaded}."

        qp_groups = [B.qp[g] for g in QP.GROUPS]
        qp_counts = {}

        def _plan(act, *fmts):
            return {"act": act, **dict(zip(QP.GROUPS, fmts))}

        def on_plan_changed(qt, on, act, *fmts):
            plan = _plan(act, *fmts)
            eff = ("plan:" + json.dumps(plan)) if on else qt
            return eff, QP.plan_rows(plan, qp_counts.get("c"))

        plan_inputs = [B.quant_choice, B.qp_on, B.qp_act, *qp_groups]
        for c_ in plan_inputs:
            c_.change(on_plan_changed, plan_inputs, [B.quant_effective, B.qp_table], queue=False, api_name=False)

        @guard
        def on_inspect_parts(m_choice, c_repo, tok, act, *fmts):
            repo = resolve_repo_id(m_choice, c_repo)
            try:
                qp_counts["c"] = QP.composition(repo, tok or None)
            except Exception as e:
                cur = ENGINE.current
                if cur is None or cur.repo_id != repo:
                    raise ValueError(f"No safetensors header readable for `{repo}` ({type(e).__name__}); load it, then inspect.")
                qp_counts["c"] = QP.composition_of(cur.model)
            return QP.plan_rows(_plan(act, *fmts), qp_counts["c"])

        B.qp_inspect.click(on_inspect_parts, [B.model_choice, B.custom_repo, B.hf_token, B.qp_act, *qp_groups],
                           [B.qp_table], api_name=False)

        for c_ in (B.model_choice, B.custom_repo, B.dtype_choice, B.quant_effective):
            c_.change(on_selection_changed, [B.model_choice, B.custom_repo, B.dtype_choice, B.quant_effective],
                      [B.model_status], queue=False, api_name=False)
        B.unload_btn.click(on_unload, [], [B.model_status, telem_html_comp])
        B.prune_btn.click(on_prune, [], [B.model_status, telem_html_comp])

        B.sys_preset.change(on_preset_change, [B.sys_preset], [B.system_prompt], queue=False)
        B.template_preset.change(on_template_preset_change, [B.template_preset], [B.custom_template], queue=False)
        B.show_reasoning.change(
            on_toggle_reasoning_display, [B.raw_history, B.show_reasoning], [B.chatbot], queue=False
        )

        gen_inputs = [
            B.raw_history,
            B.msg,
            B.show_reasoning,
            B.model_choice, B.custom_repo, B.dtype_choice, B.quant_effective,
            B.load_mode, B.attn_impl, B.rope_mode, B.rope_factor,
            B.trust_remote, B.gguf_file, B.hf_token,
            B.system_prompt, B.max_history_turns, B.template_mode, B.custom_template,
            B.reasoning_mode, B.add_gen_prompt, B.continue_final,
            B.max_new_tokens, B.min_new_tokens, B.max_input_tokens,
            B.do_sample, B.temperature, B.top_p, B.top_k, B.min_p,
            B.typical_p, B.repetition_penalty, B.no_repeat_ngram, B.length_penalty,
            B.num_beams, B.penalty_alpha, B.dola_layers, B.guidance_scale, B.negative_prompt,
            B.cache_impl, B.use_cache, B.prompt_lookup, B.seed, B.stop_strings, B.skip_special,
            B.img_in, B.aud_in, B.vid_in,
        ]
        gen_outputs = [B.chatbot, B.raw_history, B.model_status, telem_html_comp]

        B.msg.submit(
            on_user_submit,
            [B.msg, B.raw_history, B.show_reasoning, B.img_in, B.aud_in, B.vid_in],
            [B.msg, B.raw_history, B.chatbot],
            queue=False,
        ).then(on_chat_generate, gen_inputs, gen_outputs)

        B.submit_btn.click(
            on_user_submit,
            [B.msg, B.raw_history, B.show_reasoning, B.img_in, B.aud_in, B.vid_in],
            [B.msg, B.raw_history, B.chatbot],
            queue=False,
        ).then(on_chat_generate, gen_inputs, gen_outputs)

        accel_inputs = [B.compile_mode, B.spec_mode, B.spec_repo, B.spec_tokens, B.spec_skip, B.spec_conf]
        for c_ in accel_inputs:
            c_.change(ACCEL.set, accel_inputs, [B.accel_status], queue=False,
                      api_name="set_accel" if c_ is B.compile_mode else False)

        B.stop_btn.click(lambda: request_stop_generation(), None, None, queue=False)
        B.clear_btn.click(on_clear, None, [B.chatbot, B.raw_history], queue=False)

        B.q_scheme.change(lambda sc: gr.update(visible=sc == NANOQUANT_CHOICE), B.q_scheme, B.nq_group, queue=False)
        B.q_btn.click(
            on_quantize,
            [B.q_scheme, B.q_push, B.q_repo, B.hf_token, B.q_private, B.nq_bits, B.nq_schedule, B.nq_calib,
             B.nq_seqlen, B.nq_admm, B.nq_lr, B.nq_nonfact, B.nq_fact, B.nq_kd, B.nq_data],
            [B.q_status, B.model_status, telem_html_comp],
        )
        B.peft_load_btn.click(
            on_peft_load,
            [B.peft_repo1, B.peft_w1, B.peft_repo2, B.peft_w2, B.peft_comb, B.peft_merge, B.hf_token, B.peft_token],
            [B.peft_status, B.model_status, telem_html_comp],
        )
        B.peft_unload_btn.click(
            on_peft_unload,
            [],
            [B.peft_status, B.model_status, telem_html_comp],
        )
        B.exp_btn.click(
            on_export,
            [B.raw_history, B.exp_fmt, B.exp_think, B.system_prompt],
            [B.exp_file],
        )

        adv = AD.Advisor("bistro")
        adv.watch(**{k: getattr(B, k) for k in (
            "model_choice", "custom_repo", "dtype_choice", "quant_choice", "reasoning_mode", "max_new_tokens", "temperature", "top_p",
            "top_k", "min_p", "repetition_penalty", "do_sample", "num_beams", "no_repeat_ngram", "length_penalty",
            "penalty_alpha", "dola_layers", "typical_p", "guidance_scale", "prompt_lookup", "rope_mode", "rope_factor",
            "spec_mode", "spec_repo", "spec_tokens", "compile_mode")})
        AD.bistro_rules(adv, MODEL_NAMES)
        adv.wire(B.adv_mode, B.adv_box, {"__model__": (B.model_status, AD.model_loaded_gate())})

    return B
