"""Universal TRL & Datasets Preprocessing Pipeline, Chat Template Adapter, Streaming Loader,
Completion-Only Response Masking, Vision SFT Collator, and CPU-Native FastDecisionModel.

Implements best practices from:
- https://huggingface.co/docs/trl/main/en/dataset_formats
- https://huggingface.co/docs/trl/main/en/chat_templates
- https://huggingface.co/docs/trl/main/en/chat_template_utils
- https://huggingface.co/docs/trl/main/en/data_utils
- https://huggingface.co/docs/datasets/en/process & https://huggingface.co/docs/datasets/en/stream
- Unsloth CPT, Vision SFT, Classification, and FastDecisionModel (LocalLLaMA/typed-decisions) pipelines.
"""
import ast
import json
import math
import os
import re
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import CHAT_TEMPLATE_PRESETS, CHATML_FALLBACK_TEMPLATE
from .telemetry import log_space


# ── 1. Embedded Role / Turn & Conversational Parser ──────────────────────────

ROLE_NORM_MAP = {
    "system": "system",
    "sys": "system",
    "developer": "system",
    "instruction": "system",
    "user": "user",
    "human": "user",
    "prompter": "user",
    "customer": "user",
    "question": "user",
    "input": "user",
    "assistant": "assistant",
    "gpt": "assistant",
    "bot": "assistant",
    "model": "assistant",
    "bing": "assistant",
    "chatgpt": "assistant",
    " bard": "assistant",
    "claude": "assistant",
    "response": "assistant",
    "answer": "assistant",
    "output": "assistant",
    "tool": "tool",
    "function": "tool",
    "observation": "tool",
}


def _norm_role(raw_role: Any) -> str:
    r = str(raw_role or "user").strip().lower()
    return ROLE_NORM_MAP.get(r, "user" if "user" in r or "human" in r else ("assistant" if "assist" in r or "gpt" in r or "model" in r else ("system" if "sys" in r else "user")))


def _extract_text_content(val: Any) -> str:
    """Extract text from string or multimodal content list [{'type': 'text', 'text': '...'}]."""
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        parts = []
        for item in val:
            if isinstance(item, dict):
                if item.get("type") == "text" and "text" in item:
                    parts.append(str(item["text"]))
                elif "content" in item:
                    parts.append(str(item["content"]))
                elif "value" in item:
                    parts.append(str(item["value"]))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(p for p in parts if p)
    if isinstance(val, dict):
        return str(val.get("text", val.get("content", val.get("value", json.dumps(val, ensure_ascii=False)))))
    return str(val or "")


def parse_embedded_conversation(raw_val: Any) -> list[dict[str, str]] | None:
    """Parse any nested, ShareGPT, dict-of-lists, JSON-encoded, or tag-embedded string into canonical TRL `messages`:
    `[{'role': 'system'|'user'|'assistant', 'content': '...'}, ...]`.
    Returns None if `raw_val` is plain unstructured text without turn markers.
    """
    if raw_val is None:
        return None

    # Case A: Already a list of dicts (Standard TRL `messages` or ShareGPT `conversations`)
    if isinstance(raw_val, list):
        if not raw_val:
            return None
        msgs: list[dict[str, str]] = []
        for turn in raw_val:
            if isinstance(turn, dict):
                role_raw = turn.get("role", turn.get("from", turn.get("speaker", turn.get("author", "user"))))
                content_raw = turn.get("content", turn.get("value", turn.get("text", turn.get("message", ""))))
                msgs.append({"role": _norm_role(role_raw), "content": _extract_text_content(content_raw).strip()})
            elif isinstance(turn, (list, tuple)) and len(turn) == 2:
                msgs.append({"role": "user", "content": str(turn[0]).strip()})
                msgs.append({"role": "assistant", "content": str(turn[1]).strip()})
        return msgs if msgs else None

    # Case B: Dict of parallel lists (HF Sequence of dicts, e.g. {'role': ['user', 'assistant'], 'content': ['hi', 'hello']})
    if isinstance(raw_val, dict):
        roles = raw_val.get("role", raw_val.get("from", raw_val.get("speaker")))
        contents = raw_val.get("content", raw_val.get("value", raw_val.get("text")))
        if isinstance(roles, list) and isinstance(contents, list) and len(roles) == len(contents) and len(roles) > 0:
            return [{"role": _norm_role(r), "content": _extract_text_content(c).strip()} for r, c in zip(roles, contents)]
        if "role" in raw_val and ("content" in raw_val or "value" in raw_val):
            return [{"role": _norm_role(raw_val["role"]), "content": _extract_text_content(raw_val.get("content", raw_val.get("value", ""))).strip()}]
        if "messages" in raw_val:
            return parse_embedded_conversation(raw_val["messages"])
        if "conversations" in raw_val:
            return parse_embedded_conversation(raw_val["conversations"])
        return None

    if not isinstance(raw_val, str):
        return None

    text = raw_val.strip()
    if not text:
        return None

    # Case C: Stringified JSON or Python literal list/dict
    if (text.startswith("[") and text.endswith("]")) or (text.startswith("{") and text.endswith("}")):
        for loader in (json.loads, ast.literal_eval):
            try:
                parsed = loader(text)
                res = parse_embedded_conversation(parsed)
                if res:
                    return res
            except Exception:
                pass

    # Case D1: ChatML / Qwen `<|im_start|>role\ncontent<|im_end|>`
    if "<|im_start|>" in text:
        blocks = re.findall(r"<\|im_start\|>\s*([a-zA-Z0-9_-]+)\s*\n(.*?)(?:<\|im_end\|>|$)", text, flags=re.DOTALL)
        if blocks:
            return [{"role": _norm_role(r), "content": c.strip()} for r, c in blocks if c.strip()]

    # Case D2: Llama-3 `<|start_header_id|>role<|end_header_id|>\n\ncontent<|eot_id|>`
    if "<|start_header_id|>" in text:
        blocks = re.findall(
            r"<\|start_header_id\|>\s*([a-zA-Z0-9_-]+)\s*<\|end_header_id\|>\s*(.*?)(?:<\|eot_id\|>|$)",
            text,
            flags=re.DOTALL,
        )
        if blocks:
            return [{"role": _norm_role(r), "content": c.strip()} for r, c in blocks if c.strip()]

    # Case D3: Gemma `<start_of_turn>role\ncontent<end_of_turn>`
    if "<start_of_turn>" in text:
        blocks = re.findall(r"<start_of_turn>\s*([a-zA-Z0-9_-]+)\s*\n(.*?)(?:<end_of_turn>|$)", text, flags=re.DOTALL)
        if blocks:
            return [{"role": _norm_role(r), "content": c.strip()} for r, c in blocks if c.strip()]

    # Case D4: Zephyr / StarChat `<|system|>...<|user|>...<|assistant|>`
    if "<|user|>" in text and "<|assistant|>" in text:
        blocks = re.findall(
            r"<\|(system|user|assistant|human|model)\|>\s*(.*?)(?=<\|(?:system|user|assistant|human|model)\|>|$)",
            text,
            flags=re.DOTALL | re.IGNORECASE,
        )
        if blocks:
            return [{"role": _norm_role(r), "content": c.replace("</s>", "").strip()} for r, c in blocks if c.strip()]

    # Case D5: Llama-2 / Mistral `[INST] ... [/INST]`
    if "[INST]" in text and "[/INST]" in text:
        msgs = []
        sys_m = re.search(r"<<SYS>>\s*(.*?)\s*<</SYS>>", text, flags=re.DOTALL)
        clean_t = text
        if sys_m:
            msgs.append({"role": "system", "content": sys_m.group(1).strip()})
            clean_t = re.sub(r"<<SYS>>.*?<</SYS>>", "", clean_t, flags=re.DOTALL)
        inst_blocks = re.findall(r"\[INST\]\s*(.*?)\s*\[/INST\]\s*(.*?)(?=\[INST\]|$)", clean_t, flags=re.DOTALL)
        for u_txt, a_txt in inst_blocks:
            if u_txt.strip():
                msgs.append({"role": "user", "content": u_txt.replace("<s>", "").strip()})
            if a_txt.strip():
                msgs.append({"role": "assistant", "content": a_txt.replace("</s>", "").strip()})
        if msgs:
            return msgs

    # Case D6: Alpaca `### Instruction:\n...\n### Response:\n...`
    if "### Instruction:" in text and "### Response:" in text:
        m_inst = re.search(r"### Instruction:\s*(.*?)(?=### Input:|### Response:|$)", text, flags=re.DOTALL)
        m_inp = re.search(r"### Input:\s*(.*?)(?=### Response:|$)", text, flags=re.DOTALL)
        m_resp = re.search(r"### Response:\s*(.*?)$", text, flags=re.DOTALL)
        if m_inst and m_resp:
            u_c = m_inst.group(1).strip()
            if m_inp and m_inp.group(1).strip():
                u_c = f"{u_c}\n\n{m_inp.group(1).strip()}"
            return [
                {"role": "user", "content": u_c},
                {"role": "assistant", "content": m_resp.group(1).strip()},
            ]

    # Case D7: Anthropic HH / Vicuna / ShareGPT plain-text (`Human: ... Assistant: ...` or `USER: ... ASSISTANT: ...`)
    if re.search(r"(?:^|\n)\s*(?:###\s*)?(?:Human|User|USER|Prompter)\s*:", text) and re.search(
        r"(?:^|\n)\s*(?:###\s*)?(?:Assistant|ASSISTANT|GPT|Bot|AI)\s*:", text
    ):
        parts = re.split(
            r"(?:^|\n)\s*(?:###\s*)?(System|SYSTEM|Human|User|USER|Prompter|Assistant|ASSISTANT|GPT|Bot|AI)\s*:\s*",
            text,
        )
        # parts = [leading_text, role1, content1, role2, content2, ...]
        if len(parts) >= 5:
            msgs = []
            if parts[0].strip():
                msgs.append({"role": "system", "content": parts[0].strip()})
            for idx in range(1, len(parts) - 1, 2):
                r_lbl = parts[idx]
                c_txt = parts[idx + 1].replace("</s>", "").strip()
                if c_txt:
                    msgs.append({"role": _norm_role(r_lbl), "content": c_txt})
            if len(msgs) >= 2:
                return msgs

    return None


# ── 2. TRL `data_utils` & `chat_template_utils` Integration ───────────────────

def _tokenizer_adds_bos(tok: Any) -> bool:
    """True if `tok(text)` prepends BOS itself (Llama/Gemma), so chat-rendered text must not carry its own."""
    bos_id = getattr(tok, "bos_token_id", None)
    if bos_id is None:
        return False
    try:
        ids = tok("a")["input_ids"]
        return bool(ids) and ids[0] == bos_id
    except Exception:
        return False


def strip_template_bos(tok: Any, text: str) -> str:
    """Drop a leading BOS rendered by the chat template when the tokenizer will add one anyway (avoids double BOS)."""
    bos = getattr(tok, "bos_token", None)
    if bos and text.startswith(bos) and _tokenizer_adds_bos(tok):
        return text[len(bos):]
    return text


def render_chat(tok: Any, msgs: list[dict[str, Any]], add_generation_prompt: bool = False) -> str | None:
    """`apply_chat_template` to text, retrying with the system turn merged into the first user turn
    (for templates that reject a `system` role). Returns None if the template cannot render `msgs`."""
    if tok is None or not hasattr(tok, "apply_chat_template"):
        return None
    attempts = [msgs]
    if msgs and msgs[0].get("role") == "system" and len(msgs) > 1 and msgs[1].get("role") == "user":
        merged = {"role": "user", "content": f"{msgs[0]['content']}\n\n{msgs[1]['content']}"}
        attempts.append([merged] + list(msgs[2:]))
    for m in attempts:
        try:
            out = tok.apply_chat_template(m, tokenize=False, add_generation_prompt=add_generation_prompt)
            if isinstance(out, str) and out:
                return out
        except Exception:
            continue
    return None


def apply_chat_template_preset_to_tokenizer(
    tok: Any,
    model: Any = None,
    chat_template_mode: str = "auto (Model Native or ChatML)",
    clone_source_repo: str = "",
    hf_token: str | None = None,
) -> tuple[Any, str, str]:
    """Configure `tok.chat_template` using TRL's `clone_chat_template` / `setup_chat_format` or Bistro presets.
    Returns `(tok, response_start_tag, response_end_tag)`.
    """
    mode = (chat_template_mode or "auto").strip()

    # 1. Option: Clone chat template from another Hub repo via TRL's `clone_chat_template` (or fallback)
    if clone_source_repo and clone_source_repo.strip():
        src_repo = clone_source_repo.strip()
        try:
            import trl
            if hasattr(trl, "clone_chat_template") and model is not None:
                model, tok = trl.clone_chat_template(model, tok, src_repo, token=hf_token)
                log_space("TEMPLATE", f"Cloned chat_template & special tokens from `{src_repo}` via `trl.clone_chat_template`.")
            else:
                from transformers import AutoTokenizer
                src_tok = AutoTokenizer.from_pretrained(src_repo, token=hf_token, trust_remote_code=True)
                if getattr(src_tok, "chat_template", None):
                    tok.chat_template = src_tok.chat_template
                    log_space("TEMPLATE", f"Copied chat_template from `{src_repo}` tokenizer.")
        except Exception as e:
            log_space("TEMPLATE", f"Fallback copying chat_template from `{src_repo}` ({e}).")

    # 2. Check preset dictionary
    preset = CHAT_TEMPLATE_PRESETS.get(mode)
    if preset and preset.get("template"):
        tok.chat_template = preset["template"]
        return tok, preset.get("response_tag", "<|im_start|>assistant\n"), preset.get("end_tag", "<|im_end|>")

    # 3. Auto mode: keep model's native chat_template if present, else assign ChatML (or TRL setup_chat_format)
    if getattr(tok, "chat_template", None) is None:
        tok.chat_template = CHATML_FALLBACK_TEMPLATE

    tpl_str = str(getattr(tok, "chat_template", ""))
    # Auto-detect response start tag from the active Jinja template
    resp_tag = "<|im_start|>assistant\n"
    end_tag = "<|im_end|>"
    if "<|start_header_id|>" in tpl_str:
        resp_tag, end_tag = "<|start_header_id|>assistant<|end_header_id|>\n\n", "<|eot_id|>"
    elif "<start_of_turn>model" in tpl_str:
        resp_tag, end_tag = "<start_of_turn>model\n", "<end_of_turn>"
    elif "<|assistant|>" in tpl_str:
        resp_tag, end_tag = "<|assistant|>\n", "</s>"
    elif "### Response:" in tpl_str:
        resp_tag, end_tag = "### Response:\n", "### Instruction:"
    elif "ASSISTANT:" in tpl_str:
        resp_tag, end_tag = "ASSISTANT: ", "</s>"
    elif "[/INST]" in tpl_str:
        resp_tag, end_tag = "[/INST]", "</s>"

    return tok, resp_tag, end_tag


# ── 3. Universal Dataset Loading (with Streaming & Train/Eval Splits) ─────────

def load_dataset_universal(
    source_type: str,
    hub_dataset_id: str,
    hub_subset: str = "",
    hub_split: str = "train",
    upload_file: str | None = None,
    pasted_text: str = "",
    max_samples: int = 100,
    shuffle_samples: bool = True,
    seed: int = 42,
    streaming: bool = False,
    hf_token: str = "",
) -> Any:
    """Load dataset from Hugging Face Hub (standard or zero-disk streaming), local upload, or pasted JSONL/text."""
    from datasets import Dataset, IterableDataset, load_dataset

    token = (hf_token or os.environ.get("HF_TOKEN") or "").strip() or None
    st = (source_type or "Hugging Face Hub").lower()
    rng_seed = int(seed if seed is not None and int(seed) >= 0 else 42)
    cap = int(max_samples) if (max_samples and int(max_samples) > 0) else 0

    if "hub" in st:
        ds_id = (hub_dataset_id or "").strip()
        if not ds_id:
            raise ValueError("Enter a Hugging Face Hub dataset ID (e.g., `trl-lib/Capybara`).")
        sub = (hub_subset or "").strip() or None
        sp = (hub_split or "train").strip()

        # When streaming=True, strip slice syntax like `train[:100]` since IterableDataset uses `.take()`
        base_sp = re.sub(r"\[.*\]$", "", sp) if streaming else sp

        try:
            if sub:
                ds = load_dataset(ds_id, sub, split=base_sp, token=token, streaming=bool(streaming))
            else:
                ds = load_dataset(ds_id, split=base_sp, token=token, streaming=bool(streaming))
        except Exception:
            # Automatic fallback if dataset requires a config name (like LocalLLaMA/typed-decisions -> 'all')
            from datasets import get_dataset_config_names
            configs = get_dataset_config_names(ds_id, token=token)
            chosen_cfg = "all" if "all" in configs else (configs[0] if configs else None)
            ds = load_dataset(ds_id, chosen_cfg, split=base_sp, token=token, streaming=bool(streaming))

        if isinstance(ds, IterableDataset) or streaming:
            if shuffle_samples:
                ds = ds.shuffle(seed=rng_seed, buffer_size=max(200, cap * 3 if cap else 500))
            take_n = cap if cap > 0 else 200
            rows = list(ds.take(take_n))
            if not rows:
                raise ValueError(f"Streamed 0 rows from `{ds_id}` (split={base_sp}).")
            log_space("STREAM", f"Streamed {len(rows)} rows from `{ds_id}` with zero disk archive download.")
            return Dataset.from_list(rows)

    elif "upload" in st or "file" in st:
        if not upload_file or not os.path.exists(str(upload_file)):
            raise ValueError("Please upload a `.json`, `.jsonl`, `.csv`, `.tsv`, `.parquet`, or `.txt` file.")
        fpath = str(upload_file)
        ext = os.path.splitext(fpath)[1].lower()
        if ext in (".json", ".jsonl"):
            ds = load_dataset("json", data_files=fpath, split="train")
        elif ext == ".csv":
            ds = load_dataset("csv", data_files=fpath, split="train")
        elif ext == ".tsv":
            ds = load_dataset("csv", data_files=fpath, delimiter="\t", split="train")
        elif ext == ".parquet":
            ds = load_dataset("parquet", data_files=fpath, split="train")
        else:
            with open(fpath, "r", encoding="utf-8", errors="replace") as f:
                lines = [ln.strip() for ln in f.read().splitlines() if ln.strip()]
            ds = Dataset.from_list([{"text": ln} for ln in lines])

    else:
        raw = (pasted_text or "").strip()
        if not raw:
            raise ValueError("Paste JSONL records or text lines into the editor.")
        rows = []
        for ln in raw.splitlines():
            ln_s = ln.strip()
            if not ln_s:
                continue
            if ln_s.startswith("{") and ln_s.endswith("}"):
                try:
                    rows.append(json.loads(ln_s))
                    continue
                except Exception:
                    pass
            rows.append({"text": ln_s})
        ds = Dataset.from_list(rows)

    if ds is None or len(ds) == 0:
        raise ValueError("Loaded dataset is empty.")

    if shuffle_samples and len(ds) > 1:
        ds = ds.shuffle(seed=rng_seed)

    if cap > 0 and len(ds) > cap:
        ds = ds.select(range(cap))

    return ds


# ── 4. Canonical TRL Preprocessing for SFT, CPT, DPO, Vision, Classification & Decision ──

def preprocess_for_trl_universal(
    ds: Any,
    trainer_type: str = "SFT",
    prompt_col: str = "auto",
    response_col: str = "auto",
    rejected_col: str = "auto",
    system_col: str = "auto",
    custom_template_str: str = "",
    tok: Any = None,
    chat_template_mode: str = "auto (Model Native or ChatML)",
) -> tuple[Any, str]:
    """Normalize any dataset into canonical TRL format for SFT, CPT, DPO, Vision SFT, Classification, or Decision."""
    cols = list(ds.column_names)
    mode = (trainer_type or "SFT").upper()

    # Try applying TRL's native `maybe_convert_to_chatml` first if present and appropriate
    try:
        from trl.data_utils import maybe_convert_to_chatml
        if "conversations" in cols and "DPO" not in mode and "DECISION" not in mode:
            ds = ds.map(maybe_convert_to_chatml)
            cols = list(ds.column_names)
    except Exception:
        pass

    def _pick(user_val: str, candidates: list[str]) -> str | None:
        u = (user_val or "").strip()
        if u and u.lower() != "auto" and u in cols:
            return u
        for c in candidates:
            if c in cols:
                return c
        for c in cols:
            if any(cand == c.lower() or cand in c.lower() for cand in candidates):
                return c
        return None

    # ── A. Typed Decision Model (`LocalLLaMA/typed-decisions` or `state` + `questions` + `gold`) ──
    if "DECISION" in mode and all(c in cols for c in ("state", "questions", "gold")):
        return ds, f"✓ TYPED DECISION DATASET READY (`state`, `questions`, `gold` · {len(ds)} rows)"

    # ── B. Vision SFT (`image`/`images` + conversational `messages` or `instruction`/`text`) ──
    img_c = _pick("auto", ["image", "images", "img", "photo"])
    if ("VISION" in mode or img_c) and img_c in cols and "DPO" not in mode:
        p_c = _pick(prompt_col, ["instruction", "question", "prompt", "query", "caption_prompt"])
        r_c = _pick(response_col, ["text", "answer", "response", "caption", "latex", "output", "completion"])

        conv_c = _pick("auto", ["messages", "conversations", "conversation"])

        # TRL's conversational prompt-completion VLM format: text-only turns + an `images` list. TRL inserts the image
        # placeholder before the first user turn and trains on the completion only (prompt + image tokens masked).
        def _map_vision(ex):
            img = ex.get(img_c)
            if isinstance(img, list):
                img = img[0] if img else None
            if hasattr(img, "convert"):
                img = img.convert("RGB")
            turns = parse_embedded_conversation(ex.get(conv_c)) if conv_c else None
            if turns and len(turns) >= 2 and turns[-1]["role"] == "assistant":
                prompt = [{"role": t["role"], "content": t["content"]} for t in turns[:-1]]
                ans = turns[-1]["content"]
            else:
                inst = (
                    str(ex.get(p_c) or "Describe this image in detail.")
                    if p_c and p_c != r_c
                    else "Write the text or LaTeX representation for this image."
                )
                prompt = [{"role": "user", "content": inst}]
                ans = str(ex.get(r_c, "")) if r_c else ""
            return {
                "images": [img] if img is not None else [],
                "prompt": prompt,
                "completion": [{"role": "assistant", "content": ans}],
            }

        mapped = ds.map(_map_vision, remove_columns=cols)
        return mapped, f"✓ VISION SFT READY (`{img_c}` → `images` + conversational `prompt`/`completion` · {len(mapped)} rows)"

    # ── C. DPO (Direct Preference Optimization: Standard & Conversational) ──
    if "DPO" in mode:
        p_c = _pick(prompt_col, ["prompt", "instruction", "question", "query", "context"])
        ch_c = _pick(response_col, ["chosen", "chosen_response", "accepted", "better", "positive", "response_a"])
        rj_c = _pick(rejected_col, ["rejected", "rejected_response", "worse", "negative", "response_b"])
        s_c = _pick(system_col, ["system", "system_prompt"])
        inp_c = "input" if ("input" in cols and p_c and p_c != "input") else None

        if not ch_c or not rj_c:
            raise ValueError(
                f"DPO requires `chosen` and `rejected` columns. Found columns: {cols}. "
                f"Specify column names in Column Mapping."
            )

        # Every DPO row is rendered with the same chat template SFT and Bistro inference use, so preferences are
        # learned in the context the model is chatted with. "Raw Completion" keeps plain text (base-model style).
        raw_mode = "raw" in (chat_template_mode or "").lower()
        use_tpl = tok is not None and hasattr(tok, "apply_chat_template") and not raw_mode
        if use_tpl:
            tok, _, _ = apply_chat_template_preset_to_tokenizer(tok, None, chat_template_mode=chat_template_mode)
        eos_tok = getattr(tok, "eos_token", "") or ""

        def _last_content(msgs: list[dict[str, str]] | None, raw: Any) -> str:
            if msgs:
                for m in reversed(msgs):
                    if m["role"] == "assistant":
                        return m["content"]
                return msgs[-1]["content"]
            return _extract_text_content(raw)

        def _completion(prompt_msgs: list[dict[str, str]], prompt_txt: str, answer: str) -> str:
            full = render_chat(tok, prompt_msgs + [{"role": "assistant", "content": answer}])
            if full and full.startswith(prompt_txt):
                comp = full[len(prompt_txt):].rstrip()
            else:
                comp = answer
            # TRL appends exactly one EOS to string completions; don't leave it doubled after the end-of-turn tag
            if eos_tok and comp.endswith(eos_tok):
                comp = comp[: -len(eos_tok)]
            return comp

        def _map_dpo_row(ex):
            c_raw = ex.get(ch_c)
            r_raw = ex.get(rj_c)
            p_raw = ex.get(p_c, "") if p_c else ""

            # Conversational chosen/rejected (UltraFeedback, Anthropic HH) and conversational prompts (TRL format)
            c_msgs = parse_embedded_conversation(c_raw)
            r_msgs = parse_embedded_conversation(r_raw)
            p_msgs = parse_embedded_conversation(p_raw) if isinstance(p_raw, (list, dict)) or (
                isinstance(p_raw, str) and p_raw.strip()[:1] in "[{"
            ) else None

            if p_msgs:
                prompt_msgs = [m for m in p_msgs if m["content"]]
            elif not p_raw and c_msgs and len(c_msgs) >= 2:
                prompt_msgs = c_msgs[:-1]
            else:
                p_str = _extract_text_content(p_raw) if p_raw else ""
                if inp_c and ex.get(inp_c):
                    p_str = f"{p_str}\n\n{ex[inp_c]}".strip() if p_str else str(ex[inp_c])
                prompt_msgs = []
                if s_c and ex.get(s_c):
                    prompt_msgs.append({"role": "system", "content": str(ex[s_c]).strip()})
                if p_str:
                    prompt_msgs.append({"role": "user", "content": p_str})

            c_str = _last_content(c_msgs, c_raw)
            r_str = _last_content(r_msgs, r_raw)
            has_user = any(m["role"] == "user" for m in prompt_msgs)
            prompt_txt = render_chat(tok, prompt_msgs, add_generation_prompt=True) if (use_tpl and has_user) else None

            if prompt_txt is None:
                # Raw text: keep a separator so prompt and completion tokens don't merge across the boundary
                p_join = "\n\n".join(
                    (f"{m['role'].capitalize()}: {m['content']}" if len(prompt_msgs) > 2 else m["content"])
                    for m in prompt_msgs
                )
                if p_join and not p_join[-1].isspace():
                    p_join += "\n"
                return {"prompt": p_join, "chosen": str(c_str), "rejected": str(r_str)}

            return {
                "prompt": strip_template_bos(tok, prompt_txt),
                "chosen": _completion(prompt_msgs, prompt_txt, str(c_str)),
                "rejected": _completion(prompt_msgs, prompt_txt, str(r_str)),
            }

        mapped = ds.map(_map_dpo_row, remove_columns=cols)
        fmt = "chat template" if use_tpl else "raw text"
        return mapped, f"✓ DPO READY (`prompt`, `chosen`, `rejected` · {fmt} · {len(mapped)} rows)"

    # ── D. Continued Pretraining (CPT) / Raw Text Completion ──
    if "CPT" in mode or "PRETRAIN" in mode or "Raw Completion" in (chat_template_mode or ""):
        eos_tok = getattr(tok, "eos_token", "") or ""
        t_c = _pick(prompt_col, ["text", "content", "story", "poem", "lyrics", "code", "body", "article", "prompt"])

        def _map_cpt(ex):
            if t_c and ex.get(t_c) is not None:
                val = ex[t_c]
                conv = parse_embedded_conversation(val)
                if conv:
                    body = "\n\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in conv)
                else:
                    body = str(val)
            else:
                body = "\n\n".join(str(v) for v in ex.values() if v is not None)
            if eos_tok and not body.endswith(eos_tok):
                body = body + eos_tok
            return {"text": body}

        mapped = ds.map(_map_cpt, remove_columns=cols)
        return mapped, f"✓ CPT / RAW TEXT READY (`text` column + EOS `{eos_tok}` · {len(mapped)} rows)"

    # ── E. Text Classification (when `label` / `class` column is present in Classification/Decision mode) ──
    lbl_c = _pick(response_col, ["label", "labels", "class", "category", "sentiment"])
    txt_c = _pick(prompt_col, ["text", "sentence", "review", "premise", "question", "content"])
    if ("CLASSIF" in mode or "DECISION" in mode) and lbl_c and txt_c and lbl_c != txt_c:
        # Label classification becomes a one-question typed decision (`choice` over the class names), so it shares
        # the decision trainer: scored options, held-out accuracy, temperature calibration and live prediction.
        feat = getattr(ds, "features", {}).get(lbl_c) if hasattr(ds, "features") else None
        names = list(getattr(feat, "names", []) or [])

        def _lbl_name(v: Any) -> str:
            if names and isinstance(v, (int, np.integer)) and 0 <= int(v) < len(names):
                return names[int(v)]
            return str(v).strip()

        classes = names or sorted({_lbl_name(ds[i][lbl_c]) for i in range(min(len(ds), 500))})
        classes = [c for c in classes if c][:64]
        q_json = json.dumps(
            {"label": {"type": "choice", "instructions": "Which class best fits the text?", "criteria": classes}},
            ensure_ascii=False,
        )

        def _map_cls(ex):
            return {
                "state": str(ex.get(txt_c, "")).strip(),
                "questions": q_json,
                "gold": json.dumps({"label": {"label": _lbl_name(ex.get(lbl_c))}}, ensure_ascii=False),
            }

        mapped = ds.map(_map_cls, remove_columns=cols)
        return mapped, f"✓ CLASSIFICATION → TYPED DECISION (`{txt_c}` + `{lbl_c}` → {len(classes)} classes · {len(mapped)} rows)"

    # ── F. Custom User Format String ──
    if custom_template_str and custom_template_str.strip():
        fmt_str = custom_template_str.strip()

        def _map_custom(ex):
            try:
                txt = fmt_str.format(**ex)
            except Exception:
                txt = "\n".join(f"{k}: {v}" for k, v in ex.items())
            return {"text": txt}

        mapped = ds.map(_map_custom, remove_columns=cols)
        return mapped, f"✓ SFT CUSTOM TEMPLATE (`text` column rendered · {len(mapped)} rows)"

    # ── F2. Tool-calling SFT (`tools` + `tool_calls` / `tool` turns, ShareGPT tool turns, xLAM `query`/`tools`/`answers`) ──
    if "DPO" not in mode:
        from .tool_format import flat_row, tool_row
        if any(tool_row(dict(ds[i])) for i in range(min(8, len(ds)))):
            conv_c = _pick("auto", ["messages", "conversations", "conversation", "chat"])

            def _map_tool(ex):
                r = tool_row(dict(ex))
                if r is None:   # a plain chat row in a tool dataset
                    r = {"messages": parse_embedded_conversation(ex.get(conv_c)) if conv_c else None, "tools": []}
                    r["messages"] = r["messages"] or [{"role": "user", "content": str(ex.get(conv_c, ""))}]
                return flat_row(r)

            mapped = ds.map(_map_tool, remove_columns=cols)
            n_calls = sum(1 for i in range(min(64, len(mapped))) for m in mapped[i]["messages"] if m.get("tool_calls"))
            return mapped, (f"✓ TOOL-CALLING SFT READY (`messages` with tool calls + `tools` · {len(mapped)} rows · "
                            f"{n_calls} calls in the first {min(64, len(mapped))} rows)")

    # ── G. Standard & Embedded Conversational SFT (`messages`, `conversation`, `conversations`, `chat`, `dialog`, `text`) ──
    conv_col = _pick(
        prompt_col if prompt_col != "auto" else "auto",
        ["messages", "conversation", "conversations", "chat", "dialogue", "dialog", "turns"],
    )
    if conv_col:
        sample_conv = parse_embedded_conversation(ds[0].get(conv_col))
        if sample_conv:
            def _norm_conv_col(ex):
                parsed = parse_embedded_conversation(ex.get(conv_col))
                if not parsed:
                    parsed = [{"role": "user", "content": str(ex.get(conv_col, ""))}]
                return {"messages": parsed}

            mapped = ds.map(_norm_conv_col, remove_columns=cols)
            return mapped, f"✓ CONVERSATIONAL SFT READY (`{conv_col}` → canonical `messages` [{len(sample_conv)} turns/row] · {len(mapped)} rows)"

    # Check if a single column (`text`, `prompt`, `content`, etc.) holds embedded role/turn tags (ChatML, Llama, Alpaca, Vicuna, JSON)
    single_col = _pick(prompt_col, ["text", "content", "conversation", "messages", "chat", "prompt"])
    if single_col:
        embedded_turns = parse_embedded_conversation(ds[0].get(single_col))
        if embedded_turns and len(embedded_turns) >= 2:
            def _extract_embedded(ex):
                parsed = parse_embedded_conversation(ex.get(single_col))
                if parsed and len(parsed) >= 2:
                    return {"messages": parsed}
                return {"messages": [{"role": "user", "content": str(ex.get(single_col, ""))}]}

            mapped = ds.map(_extract_embedded, remove_columns=cols)
            return (
                mapped,
                f"✓ EMBEDDED ROLE/TURN TAGS PARSED (`{single_col}` → canonical `messages` [{len(embedded_turns)} turns] · {len(mapped)} rows)",
            )

    # ── H. Prompt / Instruction + Completion / Response -> Conversational `messages` ──
    p_c = _pick(prompt_col, ["prompt", "instruction", "question", "act", "query", "input"])
    r_c = _pick(response_col, ["completion", "output", "response", "answer", "chosen", "target"])
    s_c = _pick(system_col, ["system", "system_prompt"])
    inp_c = "input" if ("input" in cols and p_c and p_c != "input" and r_c != "input") else None

    if p_c and r_c and p_c != r_c:
        def _map_pc(ex):
            msgs = []
            if s_c and ex.get(s_c):
                msgs.append({"role": "system", "content": str(ex[s_c]).strip()})
            u_txt = str(ex.get(p_c, "")).strip()
            if inp_c and ex.get(inp_c):
                u_txt = f"{u_txt}\n\n{ex[inp_c]}".strip()
            msgs.append({"role": "user", "content": u_txt})
            msgs.append({"role": "assistant", "content": str(ex.get(r_c, "")).strip()})
            return {"messages": msgs}

        mapped = ds.map(_map_pc, remove_columns=cols)
        return mapped, f"✓ PROMPT-COMPLETION AUTO-MAPPED (`{p_c}` + `{r_c}` → `messages` · {len(mapped)} rows)"

    # ── I. Plain Text Column (`text`, `quote`, `poem`, `lyrics`) ──
    if single_col:
        if single_col == "text" and len(cols) == 1:
            return ds, f"✓ SFT TEXT READY (Native `text` column · {len(ds)} rows)"
        mapped = ds.map(lambda ex: {"text": str(ex.get(single_col, ""))}, remove_columns=cols)
        return mapped, f"✓ SFT TEXT AUTO-MAPPED (`{single_col}` → `text` · {len(mapped)} rows)"

    mapped = ds.map(
        lambda ex: {"text": "\n".join(f"{k}: {v}" for k, v in ex.items() if v is not None)},
        remove_columns=cols,
    )
    return mapped, f"✓ SFT FALLBACK MAPPED (Concatenated {cols} → `text` · {len(mapped)} rows)"


def chunk_documents_for_cpt(
    ds: Any,
    tok: Any,
    max_length: int,
    pack: bool = False,
    max_blocks: int = 0,
) -> tuple[Any, str]:
    """Tokenize CPT documents (each ending in EOS) into `input_ids` blocks of at most `max_length` tokens.

    `pack=False`: one document per row, and documents longer than `max_length` are split into consecutive windows
    instead of being truncated (no text is thrown away). `pack=True`: documents are concatenated EOS-separated and
    cut into full `max_length` blocks (classic causal-LM pretraining; no padding, every token trains).
    `max_blocks > 0` stops tokenizing once enough blocks exist for the requested steps.
    """
    from datasets import Dataset

    eos_id = getattr(tok, "eos_token_id", None)
    seq_len = max(8, int(max_length))
    blocks: list[list[int]] = []
    buf: list[int] = []
    n_docs = n_split = 0
    for ex in ds:
        ids = list(tok(str(ex.get("text", "")))["input_ids"])
        if not ids:
            continue
        if eos_id is not None and ids[-1] != eos_id:
            ids.append(eos_id)
        n_docs += 1
        if pack:
            buf.extend(ids)
            while len(buf) >= seq_len:
                blocks.append(buf[:seq_len])
                buf = buf[seq_len:]
        else:
            if len(ids) > seq_len:
                n_split += 1
            for s in range(0, len(ids), seq_len):
                piece = ids[s : s + seq_len]
                if len(piece) >= 2:
                    blocks.append(piece)
        if max_blocks and len(blocks) >= max_blocks:
            break
    if pack and len(buf) >= 2 and not (max_blocks and len(blocks) >= max_blocks):
        blocks.append(buf)
    if not blocks:
        raise ValueError("CPT dataset produced no tokens.")
    n_tok = sum(len(b) for b in blocks)
    if pack:
        msg = f"✓ CPT PACKED: {n_docs} docs → {len(blocks)} blocks × {seq_len} tokens ({n_tok:,} tokens, no padding)"
    else:
        msg = f"✓ CPT CHUNKED: {n_docs} docs → {len(blocks)} sequences ≤ {seq_len} tokens ({n_tok:,} tokens; {n_split} long docs split, not truncated)"
    return Dataset.from_dict({"input_ids": blocks}), msg


def render_messages_to_text_dataset(
    ds: Any,
    tok: Any,
    chat_template_mode: str = "auto (Model Native or ChatML)",
    clone_source_repo: str = "",
    hf_token: str | None = None,
) -> tuple[Any, str, str]:
    """If `ds` has a conversational `messages` column (and no `image` column), render it into a `text` column
    using the configured chat template so EVERY model architecture and completion-only masking collator works reliably.
    Returns `(rendered_ds, response_start_tag, response_end_tag)`.
    """
    tok, resp_tag, end_tag = apply_chat_template_preset_to_tokenizer(
        tok, None, chat_template_mode=chat_template_mode, clone_source_repo=clone_source_repo, hf_token=hf_token
    )
    if "messages" not in ds.column_names or "image" in ds.column_names:
        return ds, resp_tag, end_tag

    eos_tok = getattr(tok, "eos_token", "") or ""

    def _render_row(ex):
        msgs = ex.get("messages") or []
        rendered = ""
        if tok is not None and hasattr(tok, "apply_chat_template") and "tools" in ex:   # tool-calling rows (F2)
            from .tool_format import render_tools, unflat
            rendered = render_tools(tok, *unflat(msgs, ex.get("tools"))) or ""
        elif tok is not None and hasattr(tok, "apply_chat_template"):
            try:
                rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            except Exception:
                rendered = ""
        if not rendered:
            parts = []
            for m in msgs:
                r = m.get("role", "user")
                c = m.get("content", "")
                parts.append(f"<|im_start|>{r}\n{c}<|im_end|>")
            rendered = "\n".join(parts) + "\n"
        # Trailing newline after the end-of-turn tag would make TRL append a second EOS when EOS == end tag
        rendered = strip_template_bos(tok, rendered.rstrip())
        if eos_tok and not rendered.endswith(eos_tok) and "<|im_end|>" not in rendered:
            rendered = rendered + eos_tok
        return {"text": rendered}

    return ds.map(_render_row, remove_columns=list(ds.column_names)), resp_tag, end_tag


# ── 5. Specific Row Inspector (Detailed Single-Row Breakdown) ─────────────────

def format_single_row_inspection(
    raw_ds: Any,
    proc_ds: Any,
    row_idx: int = 0,
    tok: Any = None,
    chat_template_mode: str = "auto (Model Native or ChatML)",
    train_on_responses_only: bool = False,
    response_template: str = "",
) -> str:
    """Format a complete, human-readable breakdown of a specific row index `row_idx` from the dataset."""
    if len(proc_ds) == 0:
        return "Dataset is empty."
    idx = max(0, min(int(row_idx or 0), len(proc_ds) - 1))
    raw_item = raw_ds[idx] if (raw_ds is not None and idx < len(raw_ds)) else {}
    proc_item = proc_ds[idx]

    lines = [
        f"═══ ROW #{idx} / {len(proc_ds) - 1} DETAILED INSPECTOR ═══",
        f"• Raw Columns: {list(raw_item.keys())}",
        f"• Processed Columns: {list(proc_item.keys())}",
    ]

    if "messages" in proc_item and isinstance(proc_item["messages"], list):
        msgs = proc_item["messages"]
        lines.append(f"\n── Parsed Conversational Turns ({len(msgs)} messages) ──")
        for t_i, m in enumerate(msgs):
            role = str(m.get("role", "user")).upper()
            content = _extract_text_content(m.get("content", ""))
            lines.append(f"  [{t_i}] {role}: {content[:600]}{'…' if len(content) > 600 else ''}")

    elif "prompt" in proc_item and "chosen" in proc_item:
        lines.append("\n── DPO Preference Triplet ──")
        lines.append(f"  [PROMPT]  : {str(proc_item.get('prompt', ''))[:500]}")
        lines.append(f"  [CHOSEN]  : {str(proc_item.get('chosen', ''))[:500]}")
        lines.append(f"  [REJECTED]: {str(proc_item.get('rejected', ''))[:500]}")

    elif "prompt" in proc_item and "completion" in proc_item:
        lines.append("\n── Prompt → Completion (loss on completion only) ──")
        n_img = len(proc_item.get("images") or [])
        if n_img:
            lines.append(f"  [IMAGES]    : {n_img}")
        for side in ("prompt", "completion"):
            val = proc_item.get(side)
            if isinstance(val, list):
                for m in val:
                    lines.append(f"  [{side.upper()} · {str(m.get('role', '')).upper()}]: {_extract_text_content(m.get('content', ''))[:500]}")
            else:
                lines.append(f"  [{side.upper()}]: {str(val)[:500]}")

    elif "state" in proc_item and "questions" in proc_item:
        lines.append("\n── Typed Decision Record ──")
        lines.append(f"  [STATE]    : {str(proc_item.get('state', ''))[:400]}")
        lines.append(f"  [QUESTIONS]: {str(proc_item.get('questions', ''))[:400]}")
        lines.append(f"  [GOLD]     : {str(proc_item.get('gold', ''))[:400]}")
        try:
            from datasets import Dataset as _Ds

            items, _ = CPUFastDecisionModel.build_dataset(_Ds.from_list([dict(proc_item)]), tok)
            if items:
                it = items[0]
                eos = (getattr(tok, "eos_token", "") or "") if tok is not None else ""
                lines.append(f"\n── Trained Decision Sequence ({len(items)} question(s) in this row; first shown) ──")
                lines.append(f"{it['prompt']}[{it['label']}{eos}]   ← loss only on the bracketed answer")
                lines.append(f"  options scored: {it['options']}")
        except Exception:
            pass

    # Render chat template & token count if tokenizer is available
    rendered_txt = proc_item.get("text", "")
    if not rendered_txt and "messages" in proc_item and tok is not None:
        tok, auto_resp_tag, _ = apply_chat_template_preset_to_tokenizer(tok, None, chat_template_mode=chat_template_mode)
        try:
            if "tools" in proc_item:   # tool-calling rows (F2)
                from .tool_format import render_tools, unflat
                rendered_txt = render_tools(tok, *unflat(proc_item["messages"], proc_item["tools"])) or ""
            else:
                rendered_txt = tok.apply_chat_template(proc_item["messages"], tokenize=False, add_generation_prompt=False)
        except Exception:
            rendered_txt = ""
    else:
        _, auto_resp_tag, _ = apply_chat_template_preset_to_tokenizer(tok, None, chat_template_mode=chat_template_mode) if tok else (None, "<|im_start|>assistant\n", "<|im_end|>")

    if rendered_txt:
        lines.append("\n── Rendered Training Sequence (`text`) ──")
        lines.append(rendered_txt[:1000] + ("…" if len(rendered_txt) > 1000 else ""))
        if tok is not None:
            ids = tok.encode(rendered_txt, add_special_tokens=False)
            r_tag = (response_template or "").strip() or auto_resp_tag
            if train_on_responses_only and r_tag and r_tag in rendered_txt:
                # Estimate masked vs unmasked tokens
                parts = rendered_txt.split(r_tag)
                prompt_toks = len(tok.encode(parts[0] + r_tag, add_special_tokens=False))
                resp_toks = max(0, len(ids) - prompt_toks)
                lines.append(
                    f"\n• Token Count: {len(ids)} total tokens · Response-Only Masking ON (`{repr(r_tag)}`): "
                    f"~{prompt_toks} prompt tokens masked (-100) | ~{resp_toks} assistant tokens trained!"
                )
            else:
                lines.append(f"\n• Token Count: {len(ids)} tokens")

    return "\n".join(lines)


# ── 6. Completion-Only / Response-Only Masking Data Collator ──────────────────

class CompletionOnlyDataCollator:
    """TRL-style completion-only data collator (`train_on_responses_only` / `DataCollatorForCompletionOnlyLM`).
    Masks all prompt/user/system tokens with `-100` so cross-entropy loss is only computed on assistant responses.
    Supports multi-turn dialogues (masks between `end_tag` and the next `response_tag`) and falls back safely
    to full-sequence loss if a sample does not contain the response marker.
    """

    def __init__(
        self,
        tokenizer: Any,
        response_template: str = "<|im_start|>assistant\n",
        instruction_template: str = "",
        max_length: int = 1024,
    ):
        self.tokenizer = tokenizer
        self.response_template = response_template or "<|im_start|>assistant\n"
        self.instruction_template = instruction_template or ""
        self.max_length = int(max_length)
        _pid = getattr(tokenizer, "pad_token_id", None)
        self.pad_id = int(_pid if _pid is not None else (getattr(tokenizer, "eos_token_id", None) or 0))

        # Pre-encode response template token IDs (also strip leading newline/space variants for BPE boundary safety)
        self.resp_ids_variants: list[list[int]] = []
        for cand in {self.response_template, self.response_template.strip(), "\n" + self.response_template.strip()}:
            if cand:
                enc = tokenizer.encode(cand, add_special_tokens=False)
                if enc and enc not in self.resp_ids_variants:
                    self.resp_ids_variants.append(enc)

        self.inst_ids_variants: list[list[int]] = []
        if self.instruction_template:
            for cand in {self.instruction_template, self.instruction_template.strip()}:
                if cand:
                    enc = tokenizer.encode(cand, add_special_tokens=False)
                    if enc and enc not in self.inst_ids_variants:
                        self.inst_ids_variants.append(enc)

    @staticmethod
    def _find_subsequence(seq: list[int], sub: list[int], start: int = 0) -> int:
        n, m = len(seq), len(sub)
        if m == 0 or m > n:
            return -1
        for i in range(start, n - m + 1):
            if seq[i : i + m] == sub:
                return i
        return -1

    def _mask_single(self, input_ids: list[int]) -> list[int]:
        labels = [-100] * len(input_ids)
        pos = 0
        found_any = False
        while pos < len(input_ids):
            best_idx = -1
            best_len = 0
            for var in self.resp_ids_variants:
                idx = self._find_subsequence(input_ids, var, pos)
                if idx != -1 and (best_idx == -1 or idx < best_idx):
                    best_idx = idx
                    best_len = len(var)
            if best_idx == -1:
                break
            resp_start = best_idx + best_len
            # Find where the assistant turn ends (next instruction marker or end of sequence)
            resp_end = len(input_ids)
            for ivar in self.inst_ids_variants:
                i_idx = self._find_subsequence(input_ids, ivar, resp_start)
                if i_idx != -1 and i_idx < resp_end:
                    resp_end = i_idx + len(ivar)
            for j in range(resp_start, min(resp_end, len(input_ids))):
                labels[j] = input_ids[j]
                found_any = True
            pos = resp_end

        # Safety fallback: if response marker wasn't found in this row, train on the whole row to avoid NaN loss.
        # (Padding is masked by length in `__call__`; masking by pad id would also drop real EOS when pad == eos.)
        if not found_any:
            labels = list(input_ids)
        return labels

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        batch_ids: list[list[int]] = []
        for f in features:
            if "input_ids" in f:
                ids = list(f["input_ids"])[: self.max_length]
            elif "text" in f:
                ids = self.tokenizer.encode(str(f["text"]), truncation=True, max_length=self.max_length)
            else:
                ids = [self.pad_id]
            batch_ids.append(ids)

        max_len = max(len(x) for x in batch_ids)
        padded_ids = []
        padded_mask = []
        padded_labels = []
        for ids in batch_ids:
            lbls = self._mask_single(ids)
            pad_n = max_len - len(ids)
            padded_ids.append(ids + [self.pad_id] * pad_n)
            padded_mask.append([1] * len(ids) + [0] * pad_n)
            padded_labels.append(lbls + [-100] * pad_n)

        return {
            "input_ids": torch.tensor(padded_ids, dtype=torch.long),
            "attention_mask": torch.tensor(padded_mask, dtype=torch.long),
            "labels": torch.tensor(padded_labels, dtype=torch.long),
        }


# ── 7. Vision-Language SFT Collator (CPU VLM Fine-Tuning) ─────────────────────

class VisionSFTDataCollator:
    """CPU Vision-Language Data Collator inspired by `UnslothVisionDataCollator` (`Qwen3_5_(0_8B)_Vision.ipynb`)."""

    def __init__(self, processor: Any, tokenizer: Any, max_length: int = 1024):
        self.processor = processor
        self.tokenizer = tokenizer
        self.max_length = int(max_length)
        _pid = getattr(tokenizer, "pad_token_id", None)
        self.pad_id = int(_pid if _pid is not None else (getattr(tokenizer, "eos_token_id", None) or 0))

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        texts = []
        images = []
        for ex in examples:
            msgs = ex.get("messages", [])
            img = ex.get("image")
            if img is not None and hasattr(img, "convert"):
                img = img.convert("RGB")
            images.append(img)
            if self.processor is not None and hasattr(self.processor, "apply_chat_template"):
                try:
                    t = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
                except Exception:
                    t = str(msgs)
            elif self.tokenizer is not None and hasattr(self.tokenizer, "apply_chat_template"):
                try:
                    t = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
                except Exception:
                    t = str(msgs)
            else:
                t = str(msgs)
            texts.append(t)

        if self.processor is not None:
            batch = self.processor(
                text=texts,
                images=images if any(i is not None for i in images) else None,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length,
            )
        else:
            batch = self.tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length,
            )

        labels = batch["input_ids"].clone()
        if "attention_mask" in batch:
            labels[batch["attention_mask"] == 0] = -100
        else:
            labels[labels == self.pad_id] = -100
        batch["labels"] = labels
        return batch


# ── 8. CPU-Native `FastDecisionModel` & `DecisionTrainer` (`LocalLLaMA/typed-decisions`) ──

class CPUFastDecisionModel:
    """CPU-native implementation of `FastDecisionModel` (`Qwen3_5_(4B)-Decision.ipynb`) for any Small Language Model!
    Supports:
    - `build_dataset(dataset, tokenizer, model)` on `LocalLLaMA/typed-decisions` or custom `(state, questions, gold)` rows
    - `split_holdout(items, seed=3407)`
    - `evaluate(model, tokenizer, items)` -> accuracy across `choice`, `noul`, and `score` decisions + ECE
    - `calibrate(model, tokenizer, eval_items)` -> optimizes temperature scaling $T^*$ via NLL to minimize Expected Calibration Error (`ECE`)
    - `predict(model, tokenizer, state, questions)` -> returns `{q_name: {'answer': ..., 'probabilities': {...}}}`
    """

    TEMPERATURE: dict[int, float] = {}

    @staticmethod
    def format_question_prompt(state: str, q_name: str, q_spec: dict[str, Any]) -> tuple[str, list[str], str]:
        """Format a single typed decision (`choice`, `noul`, or `score`) into a structured scoring prompt and candidate option keys."""
        q_type = str(q_spec.get("type", "choice")).lower()
        instr = str(q_spec.get("instructions", q_name)).strip()
        criteria = q_spec.get("criteria")

        if q_type == "noul":
            options = ["false", "true"]
            crit_lines = []
            if isinstance(criteria, dict):
                for k in options:
                    if k in criteria:
                        crit_lines.append(f"- {k}: {criteria[k]}")
            else:
                crit_lines = ["- false: No / False", "- true: Yes / True"]
        elif q_type == "score":
            if isinstance(criteria, list):
                options = [str(i) for i in range(len(criteria))]
                crit_lines = [f"- {i}: {desc}" for i, desc in enumerate(criteria)]
            elif isinstance(criteria, dict):
                options = sorted(list(criteria.keys()))
                crit_lines = [f"- {k}: {criteria[k]}" for k in options]
            else:
                options = ["0", "1", "2", "3"]
                crit_lines = [f"- {k}: Level {k}" for k in options]
        else:
            # choice
            if isinstance(criteria, dict):
                options = list(criteria.keys())
                crit_lines = [f"- {k}: {criteria[k]}" for k in options]
            elif isinstance(criteria, list):
                options = [str(c) for c in criteria]
                crit_lines = [f"- {c}" for c in options]
            else:
                options = ["yes", "no"]
                crit_lines = ["- yes", "- no"]

        crit_block = "\n".join(crit_lines)
        prompt = (
            f"### State:\n{state.strip()}\n\n"
            f"### Decision Question ({q_name} · type={q_type}):\n{instr}\n\n"
            f"### Options:\n{crit_block}\n\n"
            f"### Decision Answer:\n"
        )
        return prompt, options, q_type

    @classmethod
    def build_dataset(cls, raw_ds: Any, tokenizer: Any = None, model: Any = None) -> tuple[list[dict[str, Any]], dict[str, int]]:
        """Unpack `LocalLLaMA/typed-decisions` rows (`state`, `questions`, `gold`) into structured decision items."""
        items: list[dict[str, Any]] = []
        total_decisions = 0
        skipped = 0

        for idx in range(len(raw_ds)):
            row = raw_ds[idx]
            state_raw = row.get("state", "")
            state_str = state_raw if isinstance(state_raw, str) else json.dumps(state_raw, ensure_ascii=False)
            q_raw = row.get("questions", "{}")
            g_raw = row.get("gold", "{}")
            try:
                questions = json.loads(q_raw) if isinstance(q_raw, str) else dict(q_raw)
                gold = json.loads(g_raw) if isinstance(g_raw, str) else dict(g_raw)
            except Exception:
                skipped += 1
                continue

            for q_name, q_spec in questions.items():
                total_decisions += 1
                if q_name not in gold or not isinstance(q_spec, dict):
                    skipped += 1
                    continue
                g_info = gold[q_name]
                label = str(g_info.get("label", "")).strip()
                prompt, options, q_type = cls.format_question_prompt(state_str, q_name, q_spec)
                if label not in options and options:
                    # Match case-insensitively
                    m_opts = [o for o in options if o.lower() == label.lower()]
                    if m_opts:
                        label = m_opts[0]
                    else:
                        skipped += 1
                        continue
                items.append({
                    "row_id": idx,
                    "q_name": q_name,
                    "q_type": q_type,
                    "prompt": prompt,
                    "options": options,
                    "label": label,
                    "gold_probs": g_info.get("probabilities", {}),
                })

        report = {"total": total_decisions, "kept": len(items), "skipped": skipped}
        return items, report

    @staticmethod
    def split_holdout(items: list[dict[str, Any]], holdout_ratio: float = 0.2, seed: int = 3407) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Hold out whole source rows (all questions about one state go to the same side, so nothing leaks)."""
        rng = np.random.default_rng(int(seed))
        row_ids = sorted({it.get("row_id", i) for i, it in enumerate(items)})
        rng.shuffle(row_ids)
        if len(row_ids) >= 2:
            n_eval_rows = max(1, int(round(len(row_ids) * holdout_ratio)))
            eval_rows = set(row_ids[:n_eval_rows])
            train_items = [it for i, it in enumerate(items) if it.get("row_id", i) not in eval_rows]
            eval_items = [it for i, it in enumerate(items) if it.get("row_id", i) in eval_rows]
        else:
            idx = list(range(len(items)))
            rng.shuffle(idx)
            n_eval = max(1, len(items) // 5)
            eval_items = [items[i] for i in idx[:n_eval]]
            train_items = [items[i] for i in idx[n_eval:]]
        if not train_items:
            train_items = eval_items
        return train_items, eval_items

    @classmethod
    @torch.no_grad()
    def _score_options_logprobs(cls, model: Any, tokenizer: Any, prompt: str, options: list[str]) -> torch.Tensor:
        """Log-probability of each complete option (all of its tokens, then EOS) as a continuation of `prompt`.

        Tokenized in context exactly like training (`prompt + option + EOS`), so multi-token options, options that
        share a first token, and SentencePiece word-boundary pieces are all scored correctly. All options run in one
        right-padded batch; only the logits of the option window are materialized when the model supports it.
        """
        device = next(model.parameters()).device
        eos = getattr(tokenizer, "eos_token", None) or ""
        p_ids = list(tokenizer(prompt)["input_ids"])
        seqs: list[list[int]] = []
        starts: list[int] = []
        for opt in options:
            ids = list(tokenizer(prompt + opt + eos)["input_ids"])
            k = 0
            while k < min(len(p_ids), len(ids)) and p_ids[k] == ids[k]:
                k += 1
            seqs.append(ids)
            starts.append(min(max(1, k), len(ids) - 1))
        max_ctx = int(getattr(getattr(model, "config", None), "max_position_embeddings", 0) or 0)
        longest = max(len(s) for s in seqs)
        if 0 < max_ctx < longest:
            cut = longest - max_ctx
            seqs = [s[cut:] for s in seqs]
            starts = [max(1, k - cut) for k in starts]
            longest = max_ctx
        pad_id = getattr(tokenizer, "pad_token_id", None)
        pad_id = int(pad_id if pad_id is not None else (getattr(tokenizer, "eos_token_id", None) or 0))
        ids_t = torch.full((len(seqs), longest), pad_id, dtype=torch.long)
        att_t = torch.zeros_like(ids_t)
        for i, s in enumerate(seqs):
            ids_t[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            att_t[i, : len(s)] = 1
        ids_t, att_t = ids_t.to(device), att_t.to(device)
        keep = longest - min(starts) + 1
        logits = None
        try:
            logits = model(input_ids=ids_t, attention_mask=att_t, logits_to_keep=keep).logits
            if logits.shape[1] != keep:
                logits = logits[:, -keep:]
        except Exception:
            logits = None
        if logits is None:
            logits = model(input_ids=ids_t, attention_mask=att_t).logits[:, -keep:]
        log_probs = F.log_softmax(logits.to(torch.float32), dim=-1)
        base = longest - keep  # absolute position of logits[:, 0]
        scores = []
        for i, s in enumerate(seqs):
            pos = torch.arange(starts[i], len(s), device=device)
            tgt = ids_t[i, pos]
            scores.append(log_probs[i, pos - 1 - base].gather(-1, tgt.unsqueeze(-1)).sum())
        return torch.stack(scores)

    @staticmethod
    def _compute_ece(confidences: list[float], corrects: list[int], n_bins: int = 5) -> float:
        if not confidences:
            return 0.0
        confs = np.array(confidences, dtype=np.float64)
        accs = np.array(corrects, dtype=np.float64)
        bins = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        for b0, b1 in zip(bins[:-1], bins[1:]):
            mask = (confs >= b0) & (confs <= b1 if b1 == 1.0 else confs < b1)
            if np.any(mask):
                ece += (np.sum(mask) / len(confs)) * abs(float(np.mean(accs[mask])) - float(np.mean(confs[mask])))
        return float(ece)

    @classmethod
    @torch.no_grad()
    def evaluate(cls, model: Any, tokenizer: Any, items: list[dict[str, Any]], max_eval: int = 32) -> dict[str, Any]:
        """Evaluate decision accuracy and calibration error (ECE) across `choice`, `noul`, and `score` questions."""
        was_training = model.training
        model.eval()
        temp = cls.TEMPERATURE.get(id(model), 1.0)
        sample_items = items[:max_eval]
        correct = 0
        confs: list[float] = []
        corrs: list[int] = []
        by_type: dict[str, list[int]] = {}

        for it in sample_items:
            raw_scores = cls._score_options_logprobs(model, tokenizer, it["prompt"], it["options"])
            probs = F.softmax(raw_scores / max(0.05, temp), dim=-1).cpu().numpy()
            pred_idx = int(np.argmax(probs))
            pred_label = it["options"][pred_idx]
            is_ok = int(pred_label == it["label"])
            correct += is_ok
            confs.append(float(probs[pred_idx]))
            corrs.append(is_ok)
            by_type.setdefault(it["q_type"], []).append(is_ok)

        if was_training:
            model.train()

        acc = correct / max(1, len(sample_items))
        ece = cls._compute_ece(confs, corrs)
        type_acc = {k: round(sum(v) / max(1, len(v)), 3) for k, v in by_type.items()}
        return {
            "accuracy": round(acc, 4),
            "ece": round(ece, 4),
            "temperature": round(temp, 3),
            "n_evaluated": len(sample_items),
            "by_type": type_acc,
        }

    @classmethod
    def calibrate(cls, model: Any, tokenizer: Any, eval_items: list[dict[str, Any]], max_cal: int = 32) -> dict[str, float]:
        """Optimize temperature scaling parameter $T > 0$ on held-out decisions to minimize NLL & ECE.
        Options are scored once; accuracy, per-type accuracy and ECE before/after come from those cached scores."""
        was_training = model.training
        model.eval()
        sample_items = eval_items[:max_cal]
        cached_logits: list[torch.Tensor] = []
        cached_targets: list[int] = []
        cached_types: list[str] = []

        with torch.no_grad():
            for it in sample_items:
                if it["label"] in it["options"]:
                    scores = cls._score_options_logprobs(model, tokenizer, it["prompt"], it["options"])
                    cached_logits.append(scores.to(torch.float32).cpu())
                    cached_targets.append(it["options"].index(it["label"]))
                    cached_types.append(it["q_type"])

        if was_training:
            model.train()
        if not cached_logits:
            return {"temperature": 1.0, "accuracy": 0.0, "ece_before": 0.0, "ece_after": 0.0, "by_type": {}, "n_evaluated": 0}

        def _stats(t_val: float) -> tuple[float, list[float], list[int]]:
            nll, confs, corrs = 0.0, [], []
            for lg, tgt in zip(cached_logits, cached_targets):
                lp = F.log_softmax(lg / t_val, dim=-1)
                k = int(lp.argmax())
                nll -= float(lp[tgt])
                confs.append(float(lp[k].exp()))
                corrs.append(int(k == tgt))
            return nll, confs, corrs

        # Log-spaced grid search over temperature T in [0.1, 10] for the global NLL optimum on CPU
        best_t = min((float(t) for t in np.geomspace(0.1, 10.0, 81)), key=lambda t: _stats(t)[0])
        _, conf_0, corr_0 = _stats(1.0)
        _, conf_1, corr_1 = _stats(best_t)
        cls.TEMPERATURE[id(model)] = best_t

        by_type: dict[str, list[int]] = {}
        for q_t, ok in zip(cached_types, corr_1):
            by_type.setdefault(q_t, []).append(ok)
        return {
            "temperature": round(best_t, 3),
            "accuracy": round(sum(corr_1) / len(corr_1), 4),
            "ece_before": round(cls._compute_ece(conf_0, corr_0), 4),
            "ece_after": round(cls._compute_ece(conf_1, corr_1), 4),
            "by_type": {k: round(sum(v) / max(1, len(v)), 3) for k, v in by_type.items()},
            "n_evaluated": len(cached_logits),
        }

    @classmethod
    @torch.no_grad()
    def predict(
        cls,
        model: Any,
        tokenizer: Any,
        state: str,
        questions: dict[str, dict[str, Any]],
    ) -> dict[str, dict[str, Any]]:
        """Run calibrated decision inference on `state` and `questions` (matching `FastDecisionModel.predict`)."""
        model.eval()
        temp = cls.TEMPERATURE.get(id(model), 1.0)
        results: dict[str, dict[str, Any]] = {}

        for q_name, q_spec in questions.items():
            prompt, options, q_type = cls.format_question_prompt(state, q_name, q_spec)
            raw_scores = cls._score_options_logprobs(model, tokenizer, prompt, options)
            probs = F.softmax(raw_scores / max(0.05, temp), dim=-1).cpu().numpy()
            best_i = int(np.argmax(probs))
            raw_ans = options[best_i]
            if q_type == "noul":
                ans: Any = raw_ans.lower() == "true"
            elif q_type == "score":
                try:
                    ans = int(raw_ans)
                except Exception:
                    ans = raw_ans
            else:
                ans = raw_ans
            prob_dict = {opt: round(float(p), 4) for opt, p in zip(options, probs)}
            results[q_name] = {
                "type": q_type,
                "answer": ans,
                "confidence": round(float(probs[best_i]), 4),
                "probabilities": prob_dict,
            }
        return results
