"""Forward passes for weight-space programming: concept directions and before / after comparison.

A concept direction is measured on the model itself (as in webWeightSpace's `make_steer_vector.py`): the mean residual
state after block L on prompts that carry the concept, minus the mean on prompts that do not. Subtracting near
neighbours (other festivals, other styles) keeps what is specific to the concept. For `steer`, the mean input of each
layer's `mlp.down_proj` on ordinary text is kept too, so `ā/|ā|²` reads about 1 for a typical token.

Comparison loads one model at a time: greedy answers to the same prompts, and the mean next-token KL divergence
KL(base ‖ edited) over every prompt position, a single number for how far the edit moved the model.
"""
from __future__ import annotations

import gc
from pathlib import Path

from . import names as N

NEUTRAL = ["The meeting was moved to Thursday afternoon.", "Water boils at a lower temperature at high altitude.",
           "She opened the window and the room filled with cold air.", "Add the flour slowly and stir until smooth.",
           "The train left the station a few minutes late.", "Prime numbers have exactly two divisors."]


def _device():
    import os
    import torch
    if os.environ.get("BISTRO_ATHANOR_DEVICE"):
        return os.environ["BISTRO_ATHANOR_DEVICE"]
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load(folder: str | Path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = _device()
    tok = AutoTokenizer.from_pretrained(str(folder), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(str(folder), dtype=torch.float32 if dev == "cpu" else "auto",
                                                 trust_remote_code=True).to(dev).eval()
    return model, tok


def free(*objs):
    import torch
    for o in objs:
        if isinstance(o, torch.nn.Module): o.to('cpu')
        del o
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _down_projs(model) -> dict:
    out = {}
    for name, mod in model.named_modules():
        c = N.canonical(name + ".weight")
        if c.endswith("mlp.down_proj.weight"):
            out[N.layer_of(c)] = mod
    return out


def concept(model, tok, positive: list[str], negative: list[str], layer: int) -> dict:
    """{'u': residual direction after block `layer`, 'a': {layer: mean down_proj input on ordinary text}}"""
    import torch
    depth = model.config.get_text_config().num_hidden_layers
    if not 0 <= layer < depth:
        raise ValueError(f'Concept block must be between 0 and {depth - 1}')

    def mean_state(texts):
        acc, n = None, 0
        for t in texts:
            ids = tok(t, return_tensors="pt").to(model.device)
            with torch.no_grad():
                hs = model(**ids, output_hidden_states=True).hidden_states[layer + 1][0].float()
            hs = hs[1:] if hs.shape[0] > 1 else hs   # the first position is an attention sink with outsized activations
            s = hs.sum(0)
            acc = s if acc is None else acc + s
            n += hs.shape[0]
        return acc / max(1, n)

    if not positive:
        raise ValueError("A concept needs prompts that carry it")
    u = mean_state(positive) - mean_state(negative or NEUTRAL)
    sums, sq, counts, sink, hooks = {}, {}, {}, {}, []
    for li, mod in _down_projs(model).items():
        def hook(m, args, li=li):
            x = args[0][0].float()
            sink[li] = sink.get(li, 0) + x[0]
            x = x[1:] if x.shape[0] > 1 else x
            sums[li] = sums.get(li, 0) + x.sum(0)
            sq[li] = sq.get(li, 0) + x.pow(2).sum(0)
            counts[li] = counts.get(li, 0) + x.shape[0]
        hooks.append(mod.register_forward_pre_hook(hook))
    try:
        for t in NEUTRAL + list(negative or []):
            with torch.no_grad():
                model(**tok(t, return_tensors="pt").to(model.device))
    finally:
        for h in hooks:
            h.remove()
    mean = {li: sums[li] / counts[li] for li in sums}
    sd = {li: (sq[li] / counts[li] - mean[li].pow(2)).clamp_min(0).sqrt() for li in sums}
    return {"u": u.cpu(), "a": {li: mean[li].cpu() for li in mean}, "sd": {li: sd[li].cpu() for li in sd},
            "sink": {li: sink[li].cpu() for li in sink}, "positive": positive,
            "negative": negative, "layer": layer, "norm": float(u.norm())}


def _prompt_ids(tok, text: str, chat: bool):
    if chat and getattr(tok, "chat_template", None):
        return tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, return_tensors="pt",
                                       return_dict=True)["input_ids"]
    return tok(text, return_tensors="pt")["input_ids"]


def run_prompts(model, tok, prompts: list[str], *, max_new_tokens: int = 80, chat: bool = True) -> list[dict]:
    """Greedy answers plus the log-probabilities at every prompt position (for KL against another model)."""
    import torch
    out = []
    for p in prompts:
        ids = _prompt_ids(tok, p, chat).to(model.device)
        with torch.no_grad():
            lp = torch.log_softmax(model(ids).logits[0].float(), -1).cpu()
            gen = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
        out.append({"prompt": p, "text": tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True).strip(), "logp": lp})
    return out


def answers(folder, prompts, **kwargs):
    """Release the graph before a comparison loads its next model, including on a failed forward."""
    model, tok = load(folder)
    try:
        return run_prompts(model, tok, prompts, **kwargs)
    finally:
        free(model, tok)
        del model, tok
        free()


def kl(base: list[dict], edited: list[dict]) -> list[float]:
    import torch
    vals = []
    if len(base) != len(edited): raise ValueError('Comparison prompt counts differ')
    for b, e in zip(base, edited):
        pb, pe = b["logp"].float(), e["logp"].float()
        if pb.shape != pe.shape: raise ValueError('Comparison token/vocabulary shapes differ')
        pb, pe = torch.log_softmax(pb, -1), torch.log_softmax(pe, -1)
        vals.append(max(0., float((pb.exp() * (pb - pe)).sum(-1).mean())))
    return vals
