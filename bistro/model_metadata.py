"""Framework-independent model and tokenizer capability inspection."""
from __future__ import annotations
import inspect
import re
from dataclasses import dataclass
from typing import Any


def _detect_is_base_model(repo_id: str, model_choice: str, had_native_template: bool, cfg: Any = None) -> bool:
    """Detect whether a model is a raw base/pretrain/completion model (not instruction/chat aligned)."""
    tag = f"{repo_id} {model_choice}".lower()
    if any(
        k in tag
        for k in (
            "-base",
            " base",
            "_base",
            "pretrain",
            "pragya",
            "-pile",
            "mamba-",
            "mamba2-",
            "circuit-sparsity",
            "vkore",
        )
    ):
        return True
    has_instruct_marker = any(
        k in tag
        for k in (
            "instruct",
            "chat",
            "-it",
            "_it",
            "sft",
            "rlhf",
            "dpo",
            "axiom",
            "reasoning",
            "-r-",
            "baguettotron",
            "smolvlm",
            "qwen2-vl",
            "moondream",
            "gargi",
            "laghu",
            "tinyllama",
        )
    )
    if has_instruct_marker:
        return False
    if not had_native_template:
        return True
    return False



@dataclass
class ReasoningCapability:
    supported: bool = False
    mechanism: str = "none"          # e.g. "template_kwarg:enable_thinking", "tag_prefill:<think>", "generate_kwarg:..."
    param_name: str = ""
    start_tag: str = "<think>"
    end_tag: str = "</think>"
    note: str = "No native thinking parameter detected (can still force CoT via System Prompt / prefill)."



def _detect_max_context(cfg: Any, tok: Any = None) -> int:
    """Extract the model's true maximum context window from config or tokenizer."""
    candidates = []
    for obj in (cfg, getattr(cfg, "text_config", None), getattr(cfg, "llm_config", None)):
        if obj is None:
            continue
        for attr in (
            "max_position_embeddings",
            "n_positions",
            "seq_length",
            "max_seq_len",
            "max_sequence_length",
            "sliding_window",
            "model_max_length",
        ):
            val = getattr(obj, attr, None)
            if isinstance(val, int) and 64 <= val <= 1_000_000:
                candidates.append(val)
    if tok is not None:
        t_max = getattr(tok, "model_max_length", None)
        if isinstance(t_max, int) and 64 <= t_max <= 262_144:
            candidates.append(t_max)
    return max(candidates) if candidates else 4096



def detect_reasoning_support(model: Any, tok: Any, proc: Any, cfg: Any, repo_id: str) -> ReasoningCapability:
    """Dynamically inspect chat template, custom model code signatures, and vocab for thinking/reasoning triggers."""
    tpl = ""
    for obj in (tok, proc):
        if obj is not None and getattr(obj, "chat_template", None):
            t = obj.chat_template
            tpl = str(t) if not isinstance(t, str) else t
            break

    # 1. Check chat_template variables for explicit thinking flags (e.g. Qwen3, Falcon-H1-R, SmolLM3, DeepSeek)
    for kw in ("enable_thinking", "thinking", "think_mode", "use_thinking", "reasoning_effort", "include_reasoning"):
        if re.search(rf"\b{kw}\b", tpl):
            start_t = "<|thought|>" if "<|thought|>" in tpl else "<think>"
            end_t = "<|/thought|>" if "<|/thought|>" in tpl else "</think>"
            return ReasoningCapability(
                supported=True,
                mechanism=f"template_kwarg:{kw}",
                param_name=kw,
                start_tag=start_t,
                end_tag=end_t,
                note=f"Matched `{kw}` directly inside the model's Jinja chat_template.",
            )

    # 2. Check model.generate / model.forward / custom methods for reasoning/thinking kwargs
    for fn_name in ("generate", "forward", "chat"):
        fn = getattr(model, fn_name, None)
        if callable(fn):
            try:
                sig = inspect.signature(fn)
                for p_name in sig.parameters:
                    if p_name in ("enable_thinking", "thinking", "reasoning", "think", "use_thought"):
                        return ReasoningCapability(
                            supported=True,
                            mechanism=f"{fn_name}_kwarg:{p_name}",
                            param_name=p_name,
                            start_tag="<think>",
                            end_tag="</think>",
                            note=f"Matched `{p_name}` in `model.{fn_name}()` signature.",
                        )
            except Exception:
                pass

    # 3. Check chat template or repo name for <think> / <|thought|> tags
    tpl_has_think = False
    start_tag, end_tag = "<think>", "</think>"
    for st, et in (("<think>", "</think>"), ("<|thought|>", "<|/thought|>"), ("<|begin_of_thought|>", "<|end_of_thought|>")):
        if st in tpl:
            tpl_has_think = True
            start_tag, end_tag = st, et
            break

    repo_lower = repo_id.lower()
    is_reasoning_name = any(
        k in repo_lower for k in ("reasoning", "-r-", "r1", "qwq", "qwen3", "think", "o1", "cot", "zarya")
    )
    if tpl_has_think or is_reasoning_name:
        return ReasoningCapability(
            supported=True,
            mechanism=f"tag_prefill:{start_tag}",
            param_name="tag_prefill",
            start_tag=start_tag,
            end_tag=end_tag,
            note=f"Detected reasoning tags (`{start_tag}...{end_tag}`) in chat template/model architecture.",
        )

    return ReasoningCapability(supported=False)

