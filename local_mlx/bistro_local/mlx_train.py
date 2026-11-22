"""MLX data helpers and the legacy LoRA iterator, backed by the common training jobs.

Prepared rows keep their explicit train/validation split. Compatibility callers receive
the same isolated runner, preflight, governor, checkpoints and bounded STOP as ATELIER.
"""
from __future__ import annotations

import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterator

from . import paths

FINE_TUNE_TYPES = ["lora", "dora", "full"]
OPTIMIZERS = ["adamw", "adam", "muon", "sgd", "adafactor"]


def _row(r: dict) -> dict | None:
    from bistro.data_pipeline import parse_embedded_conversation
    from bistro.tool_format import tool_row

    t = tool_row(r)   # tool calls, tool turns and the tools (mlx-lm's chat dataset passes `tools` to the template)
    if t:
        return {"messages": t["messages"], **({"tools": t["tools"]} if t["tools"] else {})}
    for k in ("messages", "conversations", "conversation", "chat", "dialog"):
        if k in r:
            msgs = parse_embedded_conversation(r[k])
            if msgs:
                return {"messages": msgs}
    pairs = (("prompt", "completion"), ("prompt", "response"), ("instruction", "output"), ("question", "answer"),
             ("input", "output"), ("query", "response"))
    for a, b in pairs:
        if r.get(a) and r.get(b):
            p = str(r[a])
            if a == "instruction" and r.get("input"):
                p = f"{p}\n\n{r['input']}"
            return {"prompt": p, "completion": str(r[b])}
    if r.get("chosen") and isinstance(r.get("chosen"), (list, str)):   # preference rows: train on the chosen turn
        msgs = parse_embedded_conversation(r["chosen"])
        if msgs:
            return {"messages": msgs}
        if r.get("prompt"):
            return {"prompt": str(r["prompt"]), "completion": str(r["chosen"])}
    for k in ("text", "content", "document", "body"):
        if isinstance(r.get(k), str) and r[k].strip():
            msgs = parse_embedded_conversation(r[k])
            return {"messages": msgs} if msgs else {"text": r[k]}
    return None


def _has_tool_turns(r: dict) -> bool:
    return any(m.get("tool_calls") or m.get("role") == "tool" for m in r.get("messages") or [])


def _for_template(tok, r: dict) -> dict:
    """Tool rows for a template without a tool format: the Hermes form (tools in the system turn, calls and results
    as text), so mlx-lm's chat dataset renders them."""
    from bistro.tool_format import template_messages
    tpl = str(getattr(tok, "chat_template", "") or "")
    if "messages" not in r or "tools" in tpl or "tool_calls" in tpl:
        return r
    return {"messages": template_messages(r["messages"], False, r.get("tools"))}


def _prompt_tokens(tok, r: dict) -> int:
    """Tokens before the trained part, as mlx-lm's datasets build it with prompt masking."""
    if "messages" in r:
        text = tok.apply_chat_template(r["messages"][:-1], tokenize=False, add_generation_prompt=True,
                                       **({"tools": r["tools"]} if r.get("tools") else {}))
    else:
        text = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False,
                                       add_generation_prompt=True)
    return len(tok(text, add_special_tokens=False)["input_ids"])


def prepare_data(ds, out_dir: Path, valid_frac: float = 0.1, seed: int = 42, tokenizer=None, max_seq: int = 0,
                 mask_prompt: bool = False) -> tuple[int, int, str, int]:
    """Write train.jsonl / valid.jsonl; returns (train rows, valid rows, format, rows dropped). All rows must share
    one mlx-lm format, so the majority format wins. With prompt masking, mlx-lm trains only the last message and
    truncates at `max_seq`: a row whose prompt fills the window keeps no target tokens, its loss is 0/0, and one such
    batch turns every adapter weight into NaN. Those rows (and chats not ending on an assistant turn) are dropped."""
    rows = [x for x in (_row(dict(r)) for r in ds) if x]
    if tokenizer is not None and any(r.get("tools") or _has_tool_turns(r) for r in rows):
        rows = [_for_template(tokenizer, r) for r in rows]
    if not rows:
        raise ValueError("no usable rows (need messages, prompt/completion, instruction/output or text columns)")
    fmt = max({"messages", "prompt", "text"}, key=lambda f: sum(1 for r in rows if f in r))
    rows = [r for r in rows if fmt in r]
    n0 = len(rows)
    if mask_prompt and fmt == "messages":
        rows = [r for r in rows if len(r["messages"]) > 1 and r["messages"][-1].get("role") == "assistant"]
    if mask_prompt and fmt != "text" and tokenizer is not None and max_seq:
        rows = [r for r in rows if _prompt_tokens(tokenizer, r) <= int(max_seq) - 16]
    if len(rows) < 2:
        raise ValueError(f"only {len(rows)} of {n0} rows leave target tokens within {max_seq} tokens: raise Max Sequence "
                         "Length or turn off Mask Prompt")
    random.Random(seed).shuffle(rows)
    n_val = max(1, int(len(rows) * valid_frac)) if len(rows) > 4 else 1
    out_dir.mkdir(parents=True, exist_ok=True)
    val, train = rows[:n_val], rows[n_val:] or rows[:1]
    for name, part in (("train", train), ("valid", val)):
        with open(out_dir / f"{name}.jsonl", "w") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(train), len(val), fmt, n0 - len(rows)


def adapter_has_nan(adapter_dir: Path) -> bool:
    import torch
    from safetensors.torch import load_file

    w = load_file(str(Path(adapter_dir) / "adapters.safetensors"))
    return any(bool(torch.isnan(t).any()) for t in w.values() if t.is_floating_point())


_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def run_lora(model: str, data_dir: Path, adapter_dir: Path, fine_tune_type: str = "lora", num_layers: int = 8,
             rank: int = 8, scale: float = 20.0, dropout: float = 0.0, lr: float = 1e-5, iters: int = 50,
             batch_size: int = 2, max_seq_length: int = 1024, grad_checkpoint: bool = True, mask_prompt: bool = True,
             optimizer: str = "adamw", steps_per_report: int = 5, save_every: int = 0, seed: int = 0) -> Iterator[str]:
    """Compatibility iterator over the same isolated, governed jobs as ATELIER."""
    from .train import jobs
    spec = {'model':model,'data':str(data_dir),'output_dir':str(adapter_dir),
            'name':Path(adapter_dir).name,'method':'sft','adapter':fine_tune_type,'target':'mlx:gpu',
            'mlx_prepared_data':True,'mlx_num_layers':int(num_layers),'lora_r':int(rank),
            'lora_alpha':float(scale)*int(rank),'mlx_lora_scale':float(scale),'lora_dropout':float(dropout),'learning_rate':float(lr),
            'max_steps':int(iters),'batch_size':int(batch_size),'grad_accum':1,'max_length':int(max_seq_length),
            'grad_checkpoint':bool(grad_checkpoint),'responses_only':bool(mask_prompt),'optimizer':optimizer,
            'log_every':int(steps_per_report),'save_every':int(save_every),'seed':int(seed),'eval':'holdout'}
    st=jobs.checked_start(spec)
    for result in jobs.follow(st['id']):
        for event in result['events']:
            if event['kind'] in ('log','phase','error','done','stopped'):
                yield event.get('text','')


def default_adapter_dir(model: str) -> Path:
    return paths.ADAPTERS / f"mlx-{paths.slug(model).split('--')[-1]}-{time.strftime('%Y%m%d-%H%M%S')}"
