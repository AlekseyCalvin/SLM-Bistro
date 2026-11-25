"""Prompt and runtime gates for the existing draft-and-verify loop.

The repeated n-gram score and accepted-tokens-per-step gate follow mlx-serve's
pld_index.zig and pld.zig. Defaults are conservative for small Mac checkpoints.
"""
from __future__ import annotations


def repetition_score(tokens, width=3):
    window = tokens[-2048:]
    grams = [tuple(window[i:i + width]) for i in range(len(window) - width + 1)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.


class LookupGate:
    def __init__(self, prompt, lookup):
        self.lookup = lookup
        self.enabled = repetition_score(prompt) >= .02
        self.steps = self.accepted = self.cooldown = 0

    def __call__(self, history, last, count):
        if not self.enabled:
            self.cooldown += 1
            if self.cooldown < 32:
                return []
            self.cooldown = 0
            self.enabled = repetition_score(history[-128:]) >= .05
            if not self.enabled:
                return []
        return self.lookup(history, count)

    def feedback(self, proposed, accepted):
        if not self.enabled:
            return
        self.steps += 1
        self.accepted += accepted
        if self.steps == 16:
            self.enabled = self.accepted >= 4
            self.steps = self.accepted = 0


def prepare_torch(bundle, spec, why):
    """Load an optional drafter as part of loading the target, never on a chat turn."""
    mode = spec["mode"]
    if mode in ("off", "prompt lookup"):
        return
    if not getattr(bundle, "runtime", "").startswith("torch · "):
        why["speculative"] = "Draft and self-speculative Torch modes require a Torch runtime."
        spec["mode"] = "off"
        return
    if mode.startswith("self"):
        return
    source = spec.get("repo", "")
    if not source:
        why["speculative"] = "Choose a draft checkpoint first."
        spec["mode"] = "off"
        return
    import torch
    from bistro import speculative
    from .. import library
    from pathlib import Path

    lease = None
    try:
        if "::" not in source and not Path(source).is_dir():
            lease = library.Lease(source)
            source = str(lease.prepare())
        if mode == "draft model":
            p = next((x for x in bundle.model.parameters() if x.is_floating_point()), None)
            dtype = p.dtype if p is not None else torch.float32
            device = p.device if p is not None else torch.device("cpu")
            draft_dtype = dtype if (device.type != "cpu" or dtype != torch.float16) else torch.float32
            try:
                bundle._engine_draft, tok = speculative._load_draft(
                    source, None, draft_dtype, speculative._target_scheme(bundle.model), device=device)
            finally:
                speculative._DRAFTS.clear()
            bundle._engine_draft_tokenizer = tok
        else:
            bundle._engine_block = speculative.BlockDrafter(source, bundle.model, None)
        if lease is not None:
            lease.success()
    except Exception as exc:
        if lease is not None:
            lease.fail()
        spec["mode"] = "off"
        why["speculative"] = f"The draft checkpoint could not be loaded: {type(exc).__name__}: {exc}"


def torch_draft(bundle, spec, kwargs):
    """Attach the requested Torch proposal route to a generation call."""
    from bistro import speculative

    mode = spec["mode"]
    if mode == "block drafter":
        return getattr(bundle, "_engine_block", None)
    if mode == "draft model":
        assistant, tok = getattr(bundle, "_engine_draft", None), getattr(bundle, "_engine_draft_tokenizer", None)
        if assistant is None:
            return None
        if not speculative._same_vocab(bundle.tokenizer, tok):
            kwargs.update(tokenizer=bundle.tokenizer, assistant_tokenizer=tok)
    else:
        model, ids = bundle.model, kwargs["input_ids"]
        fraction = min(.9, max(.05, float(spec.get("skip") or .5)))
        layers = speculative.pick_skip(model, ids, fraction, mode)
        assistant = speculative.skip_view(model, set(layers), speculative.block_kinds(model, ids))
    kwargs["assistant_model"] = assistant
    if getattr(assistant, "generation_config", None) is not None:
        assistant.generation_config.num_assistant_tokens = spec["tokens"]
        assistant.generation_config.num_assistant_tokens_schedule = "constant"
    return None
