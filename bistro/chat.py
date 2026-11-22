"""Adaptive chat template engine, multimodal input processor, streaming generator, and history exporter."""
import html
import inspect
import json
import os
import re
import time
from threading import Event, Thread
from typing import Any, Callable, Generator

import numpy as np
import torch
from PIL import Image
from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

from . import speculative as SP
from .accel import ACCEL, ensure_compiled
from .config import CPU_THREADS, DEFAULT_STOP_STRINGS, DEFAULT_SYSTEM_PROMPT, EXPORT_DIR
from .engine import ENGINE, LoadedBundle
from .telemetry import format_telemetry_html, log_space, seed_everything

STOP_EVENT = Event()

# Empty on the Space; the local edition sets them for tool calls. PROMPT_HOOK(messages, template_kwargs, tokenizer)
# returns both, changed, before the chat template runs; RAW_PROMPT_HOOK() returns text put first in a raw-completion
# prompt; DISPLAY_FILTERS rewrite assistant text for the chat view.
PROMPT_HOOK: Callable | None = None
RAW_PROMPT_HOOK: Callable[[], str] | None = None
DISPLAY_FILTERS: list[Callable[[str], str]] = []


class _CancelStoppingCriteria(StoppingCriteria):
    def __init__(self, stop_event: Event):
        self.stop_event = stop_event

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        return self.stop_event.is_set()


def request_stop_generation():
    STOP_EVENT.set()


# ── Reasoning trace formatting & filtering ────────────────────────────────────

_THINK_PATTERNS = [
    (re.compile(r"<think>(.*?)</think>\s*", re.DOTALL), "<think>", "</think>"),
    (re.compile(r"<\|thought\|>(.*?)<\|/thought\|>\s*", re.DOTALL), "<|thought|>", "<|/thought|>"),
    (re.compile(r"<\|begin_of_thought\|>(.*?)<\|end_of_thought\|>\s*", re.DOTALL), "<|begin_of_thought|>", "<|end_of_thought|>"),
]


def format_message_for_display(raw_text: str, show_reasoning: bool = True) -> str:
    """Format or strip <think>...</think> reasoning traces for the Chatbot display."""
    if not raw_text:
        return ""
    text = raw_text

    # Handle complete <think>...</think> blocks
    for pat, st, et in _THINK_PATTERNS:
        if pat.search(text):
            if show_reasoning:
                def _repl(m):
                    inner = html.escape(m.group(1).strip())
                    return (
                        f'<details class="nx-think" open>'
                        f'<summary>◈ REASONING TRACE</summary>'
                        f'<div class="nx-think-body">{inner}</div>'
                        f'</details>\n\n'
                    )
                text = pat.sub(_repl, text)
            else:
                text = pat.sub("", text)

    # Handle an in-progress (unclosed) <think> block during live streaming
    for _, st, et in _THINK_PATTERNS:
        if st in text and et not in text:
            idx = text.find(st)
            prefix = text[:idx]
            in_prog = text[idx + len(st):]
            if show_reasoning:
                inner = html.escape(in_prog.strip())
                text = (
                    f'{prefix}<details class="nx-think" open>'
                    f'<summary>◈ REASONING TRACE (streaming…)</summary>'
                    f'<div class="nx-think-body">{inner}</div>'
                    f'</details>'
                )
            else:
                text = f"{prefix}*(◈ thinking…)*"
            break

    return text.strip() or ("*(◈ thinking…)*" if not show_reasoning and any(st in raw_text for _, st, _ in _THINK_PATTERNS) else text)


def strip_reasoning_for_export(raw_text: str) -> str:
    text = raw_text or ""
    for pat, _, _ in _THINK_PATTERNS:
        text = pat.sub("", text)
    return text.strip()


def rebuild_display_history(raw_history: list[dict[str, str]], show_reasoning: bool) -> list[dict[str, str]]:
    """Convert raw history list into Gradio Chatbot messages list with reasoning shown or hidden."""
    out = []
    for msg in raw_history:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role == "tool":   # tool results (local edition); the chat view has no tool role
            role, content = "assistant", (f'<details class="nx-think"><summary>🛠 TOOL RESULT · '
                                          f'{html.escape(str(msg.get("name") or "tool"))}</summary>'
                                          f'<div class="nx-think-body">{html.escape(str(content))}</div></details>')
        elif role == "assistant":
            content = format_message_for_display(content, show_reasoning=show_reasoning)
            for f in DISPLAY_FILTERS:
                content = f(content)
        out.append({"role": role, "content": content})
    return out


# ── Multimodal helpers ────────────────────────────────────────────────────────

def _extract_video_frames(video_path: str, max_frames: int = 4) -> list[Image.Image]:
    """Sample key PIL frames from an uploaded video file for VLMs."""
    frames = []
    try:
        import imageio.v3 as iio
        meta = iio.improps(video_path)
        n_total = getattr(meta, "shape", [0])[0] if hasattr(meta, "shape") else 0
        if n_total and n_total > 0:
            indices = np.linspace(0, max(0, n_total - 1), min(max_frames, n_total), dtype=int)
            for idx in indices:
                arr = iio.imread(video_path, index=int(idx))
                frames.append(Image.fromarray(arr).convert("RGB"))
        else:
            for i, arr in enumerate(iio.imiter(video_path)):
                if i % 15 == 0:
                    frames.append(Image.fromarray(arr).convert("RGB"))
                if len(frames) >= max_frames:
                    break
    except Exception:
        pass
    return frames


def _load_pil_images(image_path: str | None, video_path: str | None) -> list[Image.Image]:
    imgs: list[Image.Image] = []
    if image_path and os.path.exists(image_path):
        try:
            imgs.append(Image.open(image_path).convert("RGB"))
        except Exception:
            pass
    if video_path and os.path.exists(video_path):
        imgs.extend(_extract_video_frames(video_path, max_frames=4))
    return imgs


# ── Prompt & Template Construction ────────────────────────────────────────────

def _should_auto_think(bundle: LoadedBundle) -> bool:
    """In 'auto' mode, enable thinking only for dedicated reasoning models, not creative/lyrics fine-tunes."""
    if not bundle.reasoning.supported:
        return False
    rl = bundle.repo_id.lower()
    if any(k in rl for k in ("lyrics", "poetry", "poet", "song")):
        return False
    return any(k in rl for k in ("reasoning", "-r-", "r1", "qwq", "qwen3-0.6b", "think", "cot"))


def build_prompt(
    bundle: LoadedBundle,
    raw_history: list[dict[str, str]],
    user_message: str,
    system_prompt: str,
    max_history_turns: int = 8,
    template_mode: str = "auto (model template)",
    custom_template: str = "",
    reasoning_mode: str = "auto",
    add_generation_prompt: bool = True,
    continue_final_message: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Format conversation history + system prompt using the model's native or custom chat template."""
    tok = bundle.tokenizer
    extra_gen_kwargs: dict[str, Any] = {}

    # Strip previous <think>...</think> blocks from assistant history turns (best practice for Qwen3/R1 multi-turn)
    clean_hist = []
    if max_history_turns > 0 and raw_history:
        for m in raw_history[-(max_history_turns * 2):]:
            c = strip_reasoning_for_export(m["content"]) if m.get("role") == "assistant" else m.get("content", "")
            turn = {"role": m.get("role", "user"), "content": c}
            for k in ("name", "tool_call_id"):   # tool turns
                if m.get(k):
                    turn[k] = m[k]
            clean_hist.append(turn)

    # Raw Completion mode (explicitly selected OR auto-selected for unaligned base/pretrain models)
    is_auto_base = bool(
        getattr(bundle, "is_base_model", False)
        and "auto" in template_mode.lower()
        and not (custom_template and custom_template.strip())
    )
    if "raw" in template_mode.lower() or is_auto_base:
        parts = []
        sys_clean = (system_prompt or "").strip()
        # Only prepend system prompt on raw/base models if user customized it away from the UI default
        if sys_clean and (not is_auto_base or sys_clean != DEFAULT_SYSTEM_PROMPT):
            parts.append(sys_clean)
        if RAW_PROMPT_HOOK is not None and (pre := RAW_PROMPT_HOOK()):
            parts.insert(0, pre)
        for m in clean_hist:
            role_label = {"user": "User", "tool": "Tool"}.get(m["role"], "Assistant")
            parts.append(f"{role_label}: {m['content']}")
        if user_message:
            parts.append(user_message)
        return "\n\n".join(parts), extra_gen_kwargs

    messages: list[dict[str, str]] = []
    sys_text = (system_prompt or "").strip()

    # Resolve whether thinking should be active for this turn
    rc = bundle.reasoning
    rm = (reasoning_mode or "auto").lower().strip()
    want_think = (
        True if rm == "on"
        else (False if rm == "off" else _should_auto_think(bundle))
    )
    if rm == "on" and not rc.supported:
        cot_hint = "Think step-by-step inside <think>...</think> tags before giving your final response."
        sys_text = f"{sys_text}\n{cot_hint}".strip() if sys_text else cot_hint

    # Omit default boilerplate system prompt if the model's native chat template has no system role handling
    # or is an ultra-small (<300M) SFT model trained purely on user/assistant turns (e.g. Supra2-100M-Instruct)
    tpl_str = str(getattr(tok, "chat_template", "") or "")
    if (
        sys_text == DEFAULT_SYSTEM_PROMPT
        and rm != "on"
        and ("system" not in tpl_str or (0 < getattr(bundle, "n_params", 0) <= 250_000_000 and bundle.template_source == "native"))
    ):
        sys_text = ""

    if sys_text:
        messages.append({"role": "system", "content": sys_text})
    messages.extend(clean_hist)
    if user_message is not None:   # None: continue after a tool turn
        messages.append({"role": "user", "content": user_message})

    # Prepare template kwargs for native thinking parameters
    tpl_kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": bool(add_generation_prompt and not continue_final_message),
    }
    if continue_final_message:
        tpl_kwargs["continue_final_message"] = True
    if custom_template and custom_template.strip():
        tpl_kwargs["chat_template"] = custom_template.strip()

    if rc.supported and rc.mechanism.startswith("template_kwarg:"):
        tpl_kwargs[rc.param_name] = want_think
    elif rc.supported and rc.mechanism.startswith("generate_kwarg:"):
        extra_gen_kwargs[rc.param_name] = want_think
    if PROMPT_HOOK is not None:
        messages, tpl_kwargs = PROMPT_HOOK(messages, tpl_kwargs, tok)

    # Apply chat_template with automatic fallback if model rejects "system" role or strict alternation
    prompt = None
    for attempt in range(3):
        try:
            try_msgs = list(messages)
            try_kw = dict(tpl_kwargs)
            if attempt == 1 and try_msgs and try_msgs[0]["role"] == "system":
                # Merge system message into the first user message (for Gemma/Mistral strict templates)
                sys_c = try_msgs[0]["content"]
                rest = try_msgs[1:]
                if rest and rest[0]["role"] == "user":
                    rest[0] = {"role": "user", "content": f"{sys_c}\n\n{rest[0]['content']}"}
                try_msgs = rest
            elif attempt == 2:
                try_kw.pop(rc.param_name, None)
                try_kw.pop("continue_final_message", None)
            prompt = tok.apply_chat_template(try_msgs, **try_kw)
            break
        except Exception:
            continue

    if prompt is None:
        # Fallback formatting
        lines = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>" for m in messages]
        if add_generation_prompt:
            lines.append("<|im_start|>assistant\n")
        prompt = "\n".join(lines)

    # Handle tag_prefill reasoning triggers (only prefill <think> when thinking is explicitly wanted)
    if rc.mechanism.startswith("tag_prefill:") or (rm == "on" and not rc.supported):
        st = rc.start_tag
        if want_think and not prompt.rstrip().endswith(st):
            prompt = f"{prompt}{st}\n"

    return prompt, extra_gen_kwargs


# ── Universal Streaming Inference ─────────────────────────────────────────────

def stream_response(
    user_message: str,
    raw_history: list[dict[str, str]],
    show_reasoning: bool,
    # Model loading settings
    model_choice: str,
    custom_repo: str,
    dtype_choice: str,
    quant_choice: str,
    load_mode: str,
    attn_impl: str,
    rope_mode: str,
    rope_factor: float,
    trust_remote_code: bool,
    gguf_file: str,
    hf_token: str,
    # Prompt & Reasoning settings
    system_prompt: str,
    max_history_turns: int,
    template_mode: str,
    custom_template: str,
    reasoning_mode: str,
    add_gen_prompt: bool,
    continue_final: bool,
    # Sampling & Generation settings
    max_new_tokens: int,
    min_new_tokens: int,
    max_input_tokens: int,
    do_sample: bool,
    temperature: float,
    top_p: float,
    top_k: int,
    min_p: float,
    typical_p: float,
    repetition_penalty: float,
    no_repeat_ngram_size: int,
    length_penalty: float,
    num_beams: int,
    penalty_alpha: float,
    dola_layers: str,
    guidance_scale: float,
    negative_prompt: str,
    cache_impl: str,
    use_cache: bool,
    prompt_lookup_num_tokens: int,
    seed: int,
    stop_strings_str: str,
    skip_special_tokens: bool,
    # Multimodal inputs
    image_path: str | None = None,
    audio_path: str | None = None,
    video_path: str | None = None,
) -> Generator[tuple[list[dict[str, str]], list[dict[str, str]], str, str], None, None]:
    """Stream tokens from the loaded model, yielding (display_history, raw_history, status_str, telem_html)."""
    STOP_EVENT.clear()
    seed_everything(seed)

    # Ensure thread count is locked to container quota
    try:
        if torch.get_num_threads() != CPU_THREADS:
            torch.set_num_threads(CPU_THREADS)
    except Exception:
        pass

    bundle = ENGINE.load(
        model_choice=model_choice,
        custom_repo=custom_repo,
        dtype_choice=dtype_choice,
        quant_choice=quant_choice,
        load_mode=load_mode,
        attn_impl=attn_impl,
        rope_mode=rope_mode,
        rope_factor=rope_factor,
        trust_remote_code=trust_remote_code,
        gguf_file=gguf_file,
        hf_token=hf_token,
    )

    model = bundle.model
    tok = bundle.tokenizer
    proc = bundle.processor
    device = next(model.parameters()).device if bundle.n_params > 0 else torch.device("cpu")
    try:  # keep SAE / manifold / contrastive steering attached across model reloads (same width only)
        from .interp.steering import STEER

        STEER.sync(model)
    except Exception:
        pass

    # 1. Handle pure Audio/Speech-to-Text models when audio is provided
    if audio_path and os.path.exists(audio_path) and bundle.modality == "audio-text":
        t0 = time.time()
        log_space("GEN", f"Running audio transcription on `{bundle.repo_id}`...")
        try:
            pipe_asr = bundle.pipe
            if pipe_asr is None:
                from transformers import pipeline as hf_pipeline
                pipe_asr = hf_pipeline(
                    bundle.task,
                    model=model,
                    tokenizer=tok,
                    feature_extractor=bundle.feature_extractor or getattr(proc, "feature_extractor", None),
                )
            res = pipe_asr(audio_path, max_new_tokens=int(max_new_tokens))
            text_out = res.get("text", str(res)) if isinstance(res, dict) else str(res)
            if user_message and user_message.strip():
                text_out = f"**[Audio Transcript]:** {text_out}"
            dt = max(0.01, time.time() - t0)
            new_raw = raw_history + [{"role": "assistant", "content": text_out}]
            disp = rebuild_display_history(new_raw, show_reasoning)
            stats = f"Audio transcribed in {dt:.2f}s"
            log_space("GEN", f"✓ Audio transcription completed on `{bundle.repo_id}` in {dt:.2f}s")
            yield disp, new_raw, bundle.summary(), format_telemetry_html(bundle.repo_id, stats)
            return
        except Exception as e:
            err_txt = f"Audio inference error: `{type(e).__name__}: {e}`"
            new_raw = raw_history + [{"role": "assistant", "content": err_txt}]
            yield rebuild_display_history(new_raw, show_reasoning), new_raw, bundle.summary(), format_telemetry_html(bundle.repo_id)
            return

    # 2. Load any attached PIL images (from image upload or video keyframes)
    pil_images = _load_pil_images(image_path, video_path)

    # Special handling for custom VLM methods (e.g. moondream2's encode_image / answer_question)
    if pil_images and hasattr(model, "encode_image") and hasattr(model, "answer_question"):
        t0 = time.time()
        log_space("GEN", f"Running VLM custom image QA on `{bundle.repo_id}`...")
        enc_img = model.encode_image(pil_images[0])
        ans = model.answer_question(enc_img, user_message or "Describe this image in detail.", tok)
        dt = max(0.01, time.time() - t0)
        new_raw = raw_history + [{"role": "assistant", "content": ans}]
        log_space("GEN", f"✓ VLM QA completed on `{bundle.repo_id}` in {dt:.2f}s")
        yield rebuild_display_history(new_raw, show_reasoning), new_raw, bundle.summary(), format_telemetry_html(bundle.repo_id, f"{dt:.2f}s")
        return

    # 3. Build prompt & tokenize (Multimodal VLM vs Text)
    prompt, extra_gen_kw = build_prompt(
        bundle=bundle,
        raw_history=raw_history[:-1] if (raw_history and raw_history[-1].get("role") == "user") else raw_history,
        user_message=user_message,
        system_prompt=system_prompt,
        max_history_turns=int(max_history_turns),
        template_mode=template_mode,
        custom_template=custom_template,
        reasoning_mode=reasoning_mode,
        add_generation_prompt=add_gen_prompt,
        continue_final_message=continue_final,
    )

    inputs: dict[str, Any] = {}
    if pil_images and proc is not None:
        try:
            if hasattr(proc, "apply_chat_template") and "florence" not in bundle.repo_id.lower():
                mm_content = [{"type": "image"} for _ in pil_images] + [{"type": "text", "text": user_message or "Describe the image."}]
                mm_msgs = []
                if system_prompt and system_prompt.strip():
                    mm_msgs.append({"role": "system", "content": [{"type": "text", "text": system_prompt.strip()}]})
                mm_msgs.append({"role": "user", "content": mm_content})
                vlm_prompt = proc.apply_chat_template(mm_msgs, add_generation_prompt=True)
                inputs = proc(text=[vlm_prompt], images=pil_images, return_tensors="pt", padding=True)
            else:
                inputs = proc(text=user_message or "<MORE_DETAILED_CAPTION>", images=pil_images[0], return_tensors="pt")
        except Exception:
            inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=int(max_input_tokens))
    else:
        inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=int(max_input_tokens))

    # Move tensor inputs to device & match model dtype for pixel_values
    clean_inputs: dict[str, Any] = {}
    first_p = next(model.parameters(), None)
    model_dtype = first_p.dtype if (first_p is not None and first_p.is_floating_point()) else torch.float32
    for k, v in inputs.items():
        if isinstance(v, torch.Tensor):
            if v.is_floating_point():
                clean_inputs[k] = v.to(device=device, dtype=model_dtype)
            else:
                clean_inputs[k] = v.to(device=device)
        else:
            clean_inputs[k] = v

    # Many custom architectures (Mamba, Falcon-H1, LFM, GPTNeoX variants) reject `token_type_ids`
    if "token_type_ids" in clean_inputs:
        try:
            fwd_sig = inspect.signature(model.forward)
            if "token_type_ids" not in fwd_sig.parameters:
                clean_inputs.pop("token_type_ids", None)
        except Exception:
            clean_inputs.pop("token_type_ids", None)

    # Custom models like PragyaForCausalLM reject attention_mask if it triggers their padding check
    if "pragya" in bundle.arch_class.lower() and "attention_mask" in clean_inputs:
        clean_inputs.pop("attention_mask", None)

    in_tok_len = clean_inputs["input_ids"].shape[-1] if "input_ids" in clean_inputs else 0

    # 4. Assemble Generation kwargs & comprehensive EOS token IDs (including <|im_end|>, <|eot_id|>, <end_of_turn>)
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=bool(skip_special_tokens))
    pad_id = tok.eos_token_id if tok.eos_token_id is not None else tok.pad_token_id
    if isinstance(pad_id, (list, tuple)):
        pad_id = pad_id[0] if pad_id else None

    eos_ids: list[int] = []
    for raw_eos in (
        getattr(tok, "eos_token_id", None),
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
    ):
        if isinstance(raw_eos, int) and raw_eos >= 0 and raw_eos not in eos_ids:
            eos_ids.append(raw_eos)
        elif isinstance(raw_eos, (list, tuple)):
            for eid in raw_eos:
                if isinstance(eid, int) and eid >= 0 and eid not in eos_ids:
                    eos_ids.append(eid)

    if tok is not None and hasattr(tok, "convert_tokens_to_ids"):
        unk_id = getattr(tok, "unk_token_id", None)
        vocab = tok.get_vocab() if hasattr(tok, "get_vocab") else {}
        for stop_tok in ("<|im_end|>", "<|eot_id|>", "<end_of_turn>", "<|end_of_text|>", "<|endoftext|>", "<|eos|>", "</s>", "<eos>"):
            if stop_tok in vocab:
                tid = tok.convert_tokens_to_ids(stop_tok)
                if isinstance(tid, int) and tid >= 0 and tid != unk_id and tid not in eos_ids:
                    eos_ids.append(tid)

    gen_kwargs: dict[str, Any] = dict(
        **clean_inputs,
        streamer=streamer,
        max_new_tokens=int(max_new_tokens),
        do_sample=bool(do_sample),
        use_cache=bool(use_cache),
        stopping_criteria=StoppingCriteriaList([_CancelStoppingCriteria(STOP_EVENT)]),
        **extra_gen_kw,
    )
    if pad_id is not None:
        gen_kwargs["pad_token_id"] = pad_id
    if eos_ids:
        gen_kwargs["eos_token_id"] = eos_ids if len(eos_ids) > 1 else eos_ids[0]

    # Prevent 0-token null completions on models where bos_token_id == eos_token_id (e.g. Pragya-EXP2, cagliostro, Supra2.1, GPT2)
    bos_eq_eos = (
        tok is not None
        and getattr(tok, "bos_token_id", None) is not None
        and getattr(tok, "bos_token_id", None) in eos_ids
    )
    if int(min_new_tokens) > 0:
        gen_kwargs["min_new_tokens"] = int(min_new_tokens)
    elif bos_eq_eos:
        gen_kwargs["min_new_tokens"] = 4
    else:
        gen_kwargs["min_new_tokens"] = 2

    if do_sample:
        gen_kwargs["temperature"] = max(1e-3, float(temperature))
        if float(top_p) < 1.0:
            gen_kwargs["top_p"] = float(top_p)
        if int(top_k) > 0:
            gen_kwargs["top_k"] = int(top_k)
        if float(min_p) > 0.0:
            gen_kwargs["min_p"] = float(min_p)
        if float(typical_p) < 1.0:
            gen_kwargs["typical_p"] = float(typical_p)

    # Micro-models (<= 250M params, e.g. Supra2-100M, Pragya-EXP2 28.5M, KLM, void.1) need n-gram & repetition guards against looping
    eff_rep_pen = float(repetition_penalty)
    eff_ngram = int(no_repeat_ngram_size)
    if 0 < getattr(bundle, "n_params", 0) <= 250_000_000:
        if eff_ngram == 0:
            eff_ngram = 3
        if bundle.n_params <= 50_000_000 and eff_rep_pen <= 1.06:
            eff_rep_pen = 1.18

    if eff_rep_pen != 1.0:
        gen_kwargs["repetition_penalty"] = eff_rep_pen
    if eff_ngram > 0:
        gen_kwargs["no_repeat_ngram_size"] = eff_ngram
    if int(num_beams) > 1:
        gen_kwargs["num_beams"] = int(num_beams)
        if float(length_penalty) != 1.0:
            gen_kwargs["length_penalty"] = float(length_penalty)
    if float(penalty_alpha) > 0.0 and int(top_k) > 1:
        gen_kwargs["penalty_alpha"] = float(penalty_alpha)
        gen_kwargs["top_k"] = int(top_k)
    if dola_layers and dola_layers not in ("none", ""):
        gen_kwargs["dola_layers"] = dola_layers
    if float(guidance_scale) > 1.0:
        gen_kwargs["guidance_scale"] = float(guidance_scale)
        if negative_prompt and negative_prompt.strip():
            neg_ids = tok(negative_prompt.strip(), return_tensors="pt").input_ids.to(device)
            gen_kwargs["negative_prompt_ids"] = neg_ids
    if cache_impl and not any(k in cache_impl.lower() for k in ("default", "auto")) and cache_impl.strip():
        if cache_impl.lower().startswith("quantized"):
            # quanto stores keys/values as int4/int2 (per-channel keys, per-token values) beyond a short float residual
            gen_kwargs["cache_implementation"] = "quantized"
            gen_kwargs["cache_config"] = {"backend": "quanto", "nbits": 2 if "int2" in cache_impl else 4}
        else:
            gen_kwargs["cache_implementation"] = cache_impl.strip()
    if int(prompt_lookup_num_tokens) > 0 and int(num_beams) == 1:
        gen_kwargs["prompt_lookup_num_tokens"] = int(prompt_lookup_num_tokens)

    # Custom stop strings
    stop_words = list(DEFAULT_STOP_STRINGS)
    if stop_strings_str and stop_strings_str.strip():
        custom_stops = [s.strip() for s in stop_strings_str.split(",") if s.strip()]
        stop_words = custom_stops + [w for w in stop_words if w not in custom_stops]

    log_space(
        "GEN",
        f"Starting generation on `{bundle.repo_id}` (dtype={bundle.dtype_str}, quant={bundle.quant_mode}, "
        f"prompt_tokens={in_tok_len}, max_new_tokens={max_new_tokens}, reasoning={reasoning_mode})...",
    )

    # 5. Speed-ups: torch.compile wrapper and speculative decoding (assisted kwargs, or a block-drafter runner)
    compile_msg = None
    try:
        compile_msg = ensure_compiled(model)
    except Exception as e:
        log_space("COMPILE", f"torch.compile unavailable ({type(e).__name__}: {e}); running eager")
    spec_runner = None
    try:
        spec_runner = SP.prepare(bundle, gen_kwargs, token=(hf_token or "").strip() or os.environ.get("HF_TOKEN"))
    except Exception as e:
        log_space("SPEC", f"Speculative setup failed ({type(e).__name__}: {e}); decoding normally")
        for k_ in ("assistant_model", "tokenizer", "assistant_tokenizer"):
            gen_kwargs.pop(k_, None)

    # 6. Launch generation thread with automatic kwarg fallback for custom architectures
    gen_error: list[Exception] = []

    def _run_generate():
        kw = dict(gen_kwargs)
        if spec_runner is not None:
            try:
                spec_runner(**kw)
                return
            except Exception as e:
                log_space("SPEC", f"Block drafter failed ({type(e).__name__}: {e})")
                if SP.LAST.steps:
                    gen_error.append(e)
                    streamer.end()
                    return
                streamer.next_tokens_are_prompt = True
        for attempt in range(4):
            try:
                with torch.inference_mode():
                    if ACCEL.spec_mode != "off" and "assistant_model" in kw:
                        with SP.count_passes(model):
                            model.generate(**kw)
                    else:
                        model.generate(**kw)
                return
            except Exception as e:
                err_s = str(e)
                log_space("GEN", f"generate attempt {attempt + 1}/4 failed: {type(e).__name__}: {err_s[:300]}")
                # generate() streams the prompt first; the retry's prompt must be skipped again, not shown as output
                streamer.next_tokens_are_prompt = True
                if attempt == 0:
                    if "assistant_model" in kw:
                        log_space("SPEC", f"Assisted generation failed ({type(e).__name__}: {err_s[:160]}); decoding normally")
                    # Drop advanced optional kwargs that custom remote-code models or SSMs might reject
                    for opt_k in (
                        "assistant_model",
                        "tokenizer",
                        "assistant_tokenizer",
                        "cache_implementation",
                        "cache_config",
                        "prompt_lookup_num_tokens",
                        "dola_layers",
                        "min_p",
                        "typical_p",
                        "guidance_scale",
                        "negative_prompt_ids",
                        "penalty_alpha",
                    ):
                        kw.pop(opt_k, None)
                    if "token_type_ids" in err_s:
                        kw.pop("token_type_ids", None)
                elif attempt == 1:
                    kw.pop("use_cache", None)
                    kw.pop("attention_mask", None)
                    kw.pop("stopping_criteria", None)
                elif attempt == 2:
                    # Barebones fallback
                    kw = {
                        "input_ids": clean_inputs["input_ids"],
                        "streamer": streamer,
                        "max_new_tokens": int(max_new_tokens),
                    }
                    if pad_id is not None:
                        kw["pad_token_id"] = pad_id
                else:
                    gen_error.append(e)
                    try:
                        streamer.end()
                    except Exception:
                        pass

    t_start = time.perf_counter()
    t_first: float | None = None
    t_last_yield = 0.0
    t_last_telem = 0.0
    n_chunks = 0
    # time inside the target's forward vs the whole generation: the rest is generate()'s per-step Python, sampling,
    # streaming and drafting (logged, not shown)
    fwd = {"s": 0.0, "n": 0, "t": 0.0}

    def _fwd_pre(*_a, **_k):
        fwd["t"] = time.perf_counter()

    def _fwd_post(*_a, **_k):
        fwd["s"] += time.perf_counter() - fwd["t"]
        fwd["n"] += 1

    fwd_hooks = []
    try:
        fwd_hooks = [model.register_forward_pre_hook(_fwd_pre), model.register_forward_hook(_fwd_post)]
    except Exception:
        pass
    thread = Thread(target=_run_generate, daemon=True)
    thread.start()

    cached_summary = bundle.summary()
    cached_telem = format_telemetry_html(bundle.repo_id, "Generating…")

    partial_raw = ""
    for chunk in streamer:
        now = time.perf_counter()
        if t_first is None:
            t_first = now
            log_space("GEN", f"First token from `{bundle.repo_id}` in {t_first - t_start:.2f}s (TTFT)")
        n_chunks += 1
        partial_raw += chunk

        # Check stop strings (only outside unclosed <think> tags for soft stops like '###')
        stopped = False
        in_unclosed_think = ("<think>" in partial_raw and "</think>" not in partial_raw)
        check_region = partial_raw.split("</think>")[-1] if "</think>" in partial_raw else ("" if in_unclosed_think else partial_raw)
        for sw in stop_words:
            if not sw:
                continue
            # Hard special tokens can stop anywhere; conversational markers only stop outside <think>
            target_str = partial_raw if sw.startswith("<|") or sw.startswith("<end") else check_region
            if sw.lower() in target_str.lower():
                cut_idx = partial_raw.lower().rfind(sw.lower())
                if cut_idx == 0 and not partial_raw[:cut_idx].strip():
                    # Model emitted a leading tag/marker before any actual text; strip it and keep generating
                    partial_raw = partial_raw[len(sw):].lstrip()
                    continue
                if cut_idx > 0:
                    partial_raw = partial_raw[:cut_idx].rstrip()
                STOP_EVENT.set()
                stopped = True
                break

        # Throttle UI yields (~60ms) and telemetry bar recalculation (~600ms) so Python/Gradio never bottlenecks CPU generation
        if stopped or STOP_EVENT.is_set() or (now - t_last_yield) >= 0.06:
            t_last_yield = now
            elapsed = max(0.01, now - t_start)
            tps = n_chunks / elapsed
            ttft = (t_first - t_start) if t_first else elapsed
            gen_stat = f"⚡ {tps:.1f} tok/s · {n_chunks} tok · TTFT {ttft:.2f}s"
            if (now - t_last_telem) >= 0.6 or stopped:
                t_last_telem = now
                cached_telem = format_telemetry_html(bundle.repo_id, gen_stat, active=True)

            new_raw = raw_history + [{"role": "assistant", "content": partial_raw}]
            disp = rebuild_display_history(new_raw, show_reasoning)
            yield disp, new_raw, cached_summary, cached_telem

        if stopped or STOP_EVENT.is_set():
            break

    thread.join(timeout=2.0)

    if gen_error and not partial_raw:
        e = gen_error[-1]
        log_space("ERROR", f"Generation error on `{bundle.repo_id}`: {type(e).__name__}: {e}")
        partial_raw = f"⚠️ Generation error on `{bundle.repo_id}`: `{type(e).__name__}: {e}`"

    elapsed = max(0.01, time.perf_counter() - t_start)
    out_toks = len(tok.encode(partial_raw)) if (tok is not None and partial_raw) else n_chunks
    tps = out_toks / elapsed
    ttft = (t_first - t_start) if t_first else elapsed
    final_stat = f"✓ {tps:.1f} tok/s · {out_toks} tok in {elapsed:.1f}s (TTFT {ttft:.2f}s)"
    spec_line = SP.finish_line(out_toks)
    if spec_line:
        final_stat += f" · {spec_line}"
    if compile_msg and "armed" in compile_msg:
        final_stat += f" · compile+prefill {ttft:.1f}s"
    for h in fwd_hooks:
        h.remove()
    if fwd["n"]:
        log_space("GEN", f"forward {fwd['s']:.2f}s of {elapsed:.2f}s ({fwd['s'] / elapsed:.0%}) over {fwd['n']} passes · "
                         f"{fwd['s'] / fwd['n'] * 1000:.0f} ms/pass")
    log_space("GEN", f"{final_stat} on `{bundle.repo_id}` [{bundle.dtype_str} / quant={bundle.quant_mode}]")

    final_raw = raw_history + [{"role": "assistant", "content": partial_raw}]
    final_disp = rebuild_display_history(final_raw, show_reasoning)
    yield final_disp, final_raw, bundle.summary(), format_telemetry_html(bundle.repo_id, final_stat)


# ── Chat History Exporter ─────────────────────────────────────────────────────

def export_chat_history(
    raw_history: list[dict[str, str]],
    export_format: str = "txt",
    include_reasoning: bool = True,
    system_prompt: str = "",
) -> str:
    """Export the full conversation history to a downloadable file (.txt, .md, or .json)."""
    bundle = ENGINE.current
    model_id = bundle.repo_id if bundle else "Small_LM_Bistro"
    ts = time.strftime("%Y%m%d_%H%M%S")
    safe_m = re.sub(r"[^a-zA-Z0-9_.-]+", "_", model_id)
    ext = (export_format or "txt").lower().strip(".")
    if ext not in ("txt", "md", "json"):
        ext = "txt"
    out_path = os.path.join(EXPORT_DIR, f"bistro_chat_{safe_m}_{ts}.{ext}")

    processed_msgs = []
    for m in raw_history or []:
        role = m.get("role", "user")
        content = m.get("content", "")
        if role == "assistant" and not include_reasoning:
            content = strip_reasoning_for_export(content)
        processed_msgs.append({"role": role, "content": content})

    if ext == "json":
        payload = {
            "model": model_id,
            "timestamp": ts,
            "include_reasoning": include_reasoning,
            "system_prompt": system_prompt,
            "messages": processed_msgs,
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
    elif ext == "md":
        lines = [
            f"# Small LM Bistro — Conversation Log",
            f"- **Model:** `{model_id}`",
            f"- **Timestamp:** `{ts}`",
            f"- **Reasoning Traces Included:** `{include_reasoning}`",
        ]
        if system_prompt:
            lines.append(f"- **System Prompt:** {system_prompt}\n")
        lines.append("---\n")
        for m in processed_msgs:
            lines.append(f"### {m['role'].upper()}\n\n{m['content']}\n")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
    else:
        lines = [
            f"=== SMALL LM BISTRO · CONVERSATION TRANSCRIPT ===",
            f"Model: {model_id} | Date: {ts} | Reasoning Included: {include_reasoning}",
        ]
        if system_prompt:
            lines.append(f"System Prompt: {system_prompt}")
        lines.append("=" * 50 + "\n")
        for m in processed_msgs:
            lines.append(f"[{m['role'].upper()}]\n{m['content']}\n" + ("-" * 40))
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

    return out_path
