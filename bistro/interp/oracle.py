"""Activation Oracles (Karvonen et al. 2025, arXiv 2512.15674; github.com/adamkarvonen/activation_oracles): an LLM
fine-tuned (LoRA) to answer natural-language questions about activations of its own base model.

Recipe, as in the reference code (`nl_probes/`):
- activations h are read with the oracle adapter disabled (`materialize_missing_steering_vectors`), at the output of
  decoder layer L (`get_hf_submodule`), L one of the checkpoint's `act_layer_combinations` (25 / 50 / 75 % depth);
- the oracle prompt is one user turn, `Layer: {L}\\n` + `" ?"` × N + `" \\n"` + question (`get_introspection_prefix`),
  templated with `add_generation_prompt=True, enable_thinking=False` (`create_training_datapoint`);
- during the prompt pass only, a hook on the output of decoder layer `hook_onto_layer` (1) adds the activations at the
  N placeholder positions with norm matching, h_p ← h_p + c · ‖h_p‖ · v / ‖v‖, c = 1 (`get_hf_activation_steering_hook`);
- answers are greedy with 20 new tokens in the checkpoints' own `generation_kwargs`; the demo samples at T = 1.

One copy of the base model holds the unmerged oracle LoRA: it is the subject model with the adapter off and the oracle
with it on. The chat model, its adapters and the steering registry are never touched."""
from __future__ import annotations

import contextlib
import gc
import json
import os
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hooks import HookSet, add_edit_hook, locate

SPECIAL_TOKEN = " ?"
ORACLE_PRESETS: "OrderedDict[str, dict[str, str]]" = OrderedDict([
    ("Activation Oracle · gemma-3-1b-it (Karvonen et al.)", dict(
        lora="adamkarvonen/checkpoints_cls_latentqa_past_lens_gemma-3-1b-it", base="google/gemma-3-1b-it")),
    ("Activation Oracle · Llama-3.2-1B-Instruct (Karvonen et al.)", dict(
        lora="adamkarvonen/checkpoints_cls_latentqa_past_lens_Llama-3_2-1B-Instruct", base="meta-llama/Llama-3.2-1B-Instruct")),
])
ORACLE_CUSTOM = "custom (any Activation Oracle LoRA with ao_config.json)"
MAX_POSITIONS = 64


def prefix(layer: int, n: int) -> str:
    """Reference `get_introspection_prefix`."""
    return f"Layer: {int(layer)}\n" + SPECIAL_TOKEN * int(n) + " \n"


@dataclass
class Oracle:
    model: nn.Module          # PeftModel: base model + oracle LoRA (unmerged)
    tok: Any
    base: str
    layers: list[int]
    hook_layer: int = 1
    coefficient: float = 1.0
    label: str = ""
    special_id: int = -1
    cfg: dict[str, Any] = field(default_factory=dict)

    @property
    def sites(self):
        return locate(self.model)

    @property
    def d_model(self) -> int:
        return int(self.sites.d_model)

    def default_layer(self) -> int:
        return self.layers[len(self.layers) // 2] if self.layers else self.sites.n_layers // 2

    def subject(self):
        """Context in which `model` is the plain base model (adapter off)."""
        return self.model.disable_adapter() if hasattr(self.model, "disable_adapter") else contextlib.nullcontext()

    def prompt(self, layer: int, n: int, question: str) -> tuple[list[int], list[int]]:
        content = prefix(layer, n) + question
        msgs = [{"role": "user", "content": content}]
        try:
            ids = self.tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            ids = self.tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
        if isinstance(ids, dict) or hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        ids = [int(t) for t in ids]
        pos = [i for i, t in enumerate(ids) if t == self.special_id][: int(n)]   # reference `find_pattern_in_tokens`
        if len(pos) != int(n) or pos[-1] - pos[0] != int(n) - 1:
            raise ValueError(f"Found {len(pos)} consecutive '{SPECIAL_TOKEN}' placeholders in the oracle prompt, expected {n}.")
        return ids, pos

    @torch.no_grad()
    def ask(self, V: torch.Tensor, layer: int, question: str, k: int = 1, temperature: float = 0.0,
            max_new_tokens: int = 20, seed: int | None = 0) -> list[list[str]]:
        """Answers to `question` about activation sets V [B, N, d] (or one set [N, d]) read at `layer`: B lists of
        K answers. Every set gets the same prompt, so the B × K rows run as one batch."""
        V = V.detach().float()
        V = V.unsqueeze(0) if V.dim() == 2 else V
        B, n, d = V.shape
        if d != self.d_model:
            raise ValueError(f"activation width {d} ≠ oracle d_model {self.d_model}")
        ids, pos = self.prompt(layer, n, question)
        dev = next(self.model.parameters()).device
        k = max(1, int(k))
        x = torch.tensor([ids] * (B * k), device=dev)
        units = F.normalize(V, dim=-1).repeat_interleave(k, dim=0).to(dev)       # [B·K, N, d]
        p = torch.tensor(pos, device=dev)

        def inject(h):
            if h.dim() != 3 or h.shape[1] <= int(p[-1]):
                return h                     # decoding steps: only the prompt pass is steered
            out = h.clone()
            hp = h[:, p].float()
            out[:, p] = (hp + float(self.coefficient) * hp.norm(dim=-1, keepdim=True) * units).to(h.dtype)
            return out

        if seed is not None and int(seed) >= 0:
            torch.manual_seed(int(seed))
        eos = self.tok.eos_token_id
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else (eos[0] if isinstance(eos, (list, tuple)) else eos)
        sample = float(temperature) > 0
        kw = dict(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=int(max_new_tokens), do_sample=sample,
                  repetition_penalty=1.0, pad_token_id=pad if pad is not None else 0)
        if sample:
            kw.update(temperature=float(temperature), top_p=1.0, top_k=0)
        else:
            kw.update(temperature=None, top_p=None, top_k=None)
        with HookSet() as hs:
            add_edit_hook(self.model, self.hook_layer, "resid_post", inject, hs)
            out = self.model.generate(**kw)
        txt = [s.strip() for s in self.tok.batch_decode(out[:, len(ids):], skip_special_tokens=True)]
        return [txt[i * k:(i + 1) * k] for i in range(B)]

    def footprint_mb(self) -> float:
        return sum(q.numel() * q.element_size() for q in self.model.parameters()) / 2 ** 20


def _json(repo: str, name: str, token) -> dict[str, Any]:
    if os.path.isdir(repo):
        p = os.path.join(repo, name)
        return json.load(open(p, encoding="utf-8")) if os.path.isfile(p) else {}
    from huggingface_hub import hf_hub_download

    try:
        return json.load(open(hf_hub_download(repo, name, token=token or None), encoding="utf-8"))
    except Exception:
        return {}


def load_oracle(lora: str, base: str = "", token: str | None = None, dtype: torch.dtype | None = None,
                progress=None) -> Oracle:
    from peft import PeftModel
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    say = progress or (lambda m: None)
    lora = (lora or "").strip()
    ac = _json(lora, "adapter_config.json", token)
    if not ac:
        raise FileNotFoundError(f"No adapter_config.json in {lora}: not a PEFT oracle checkpoint.")
    cfg = _json(lora, "ao_config.json", token)
    base = (base or "").strip() or cfg.get("model_name") or ac.get("base_model_name_or_path") or ""
    if not base:
        raise ValueError("The oracle names no base model; give it.")
    say(f"loading oracle base {base} …")
    tok = AutoTokenizer.from_pretrained(base, token=token or None)
    kw = dict(token=token or None, dtype=dtype or torch.bfloat16, low_cpu_mem_usage=True)
    mt = str(getattr(AutoConfig.from_pretrained(base, token=token or None), "model_type", ""))
    if mt.startswith("gemma"):
        kw["attn_implementation"] = "eager"        # reference `load_model`: "Gemma prefers eager attention"
    model = AutoModelForCausalLM.from_pretrained(base, **kw)
    say(f"attaching oracle LoRA {lora} …")
    model = PeftModel.from_pretrained(model, lora, token=token or None, is_trainable=False).eval()
    for q in model.parameters():
        q.requires_grad_(False)
    special = tok.encode(cfg.get("special_token", SPECIAL_TOKEN), add_special_tokens=False)
    if len(special) != 1:
        raise ValueError(f"'{SPECIAL_TOKEN}' is {len(special)} tokens for this tokenizer (the oracle needs one).")
    layers = [int(c[0]) for c in cfg.get("act_layer_combinations") or [] if c]
    gc.collect()
    return Oracle(model=model, tok=tok, base=base, layers=layers, hook_layer=int(cfg.get("hook_onto_layer", 1)),
                  coefficient=float(cfg.get("steering_coefficient", 1.0)), label=lora, special_id=int(special[0]),
                  cfg=cfg)


@torch.no_grad()
def context_activations(model, tok, text: str, layer: int, chat: bool = True, max_len: int = 512):
    """Output of decoder layer `layer` at every token of `text`: (H [T, d], tokens, ids). With `chat`, the text is one
    user turn without a generation prompt, as the oracle's classification contexts were built
    (`create_vector_dataset`: `apply_chat_template(..., tokenize=False)` then `add_special_tokens=False`)."""
    from .hooks import capture
    from .sae_ops import _tok_str

    s, add = text, True
    if chat:
        try:
            s, add = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False), False
        except Exception:
            s, add = text, True
    got, ids, mask = capture(model, tok, [s], [("resid_post", int(layer))], max_len=max_len, add_special=add)
    h = got[("resid_post", int(layer))][0]
    m = mask[0].bool()
    row = ids[0][m].tolist()
    return h[m.to(h.device)].float().cpu(), [_tok_str(tok, t) for t in row], row


def window(T: int, end: int, n: int) -> list[int]:
    """`n` consecutive positions ending at `end` (negative counts from the end), clipped to the text."""
    e = T + int(end) if int(end) < 0 else int(end)
    if not 0 <= e < T:
        raise ValueError(f"Position {end} is outside the {T}-token text.")
    return list(range(max(0, e - int(n) + 1), e + 1))


class OracleRegistry:
    def __init__(self):
        self.oracle: Oracle | None = None

    def unload(self) -> str:
        self.oracle = None
        gc.collect()
        try:
            from ..telemetry import release_process_ram

            release_process_ram()
        except Exception:
            pass
        return "Oracle unloaded."


ORACLE_REG = OracleRegistry()
