"""Model-level test of the Metal int4 GEMV on torch MPS (Neon K3's candidate).

Runs one prompt three ways with greedy decoding: fp16, int4 through `kernels.mps_int4`, and the same int4 weights
dequantized into dense fp16 layers (the kernel's exact reference). Reports decode tok/s, token agreement, the kernel's
largest logit difference against its reference, and the int4 model's KL against fp16 along the fp16 continuation.

  PYTHONPATH=local_mlx local_mlx/.venv/bin/python -B local_mlx/tests/gpu/claude_mps_int4.py --model Qwen/Qwen2.5-0.5B-Instruct
"""
from __future__ import annotations

import argparse
import fcntl
import json
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


def decode(model, ids, steps):
    from transformers import DynamicCache
    cache = DynamicCache(config=model.config)
    with torch.no_grad():
        out = model(input_ids=ids, past_key_values=cache, use_cache=True)
        token = out.logits[:, -1:].argmax(-1)
        tokens = [int(token)]
        torch.mps.synchronize()
        start = time.perf_counter()
        for _ in range(steps - 1):
            out = model(input_ids=token, past_key_values=cache, use_cache=True)
            token = out.logits[:, -1:].argmax(-1)
            tokens.append(int(token))
        torch.mps.synchronize()
    return tokens, (steps - 1) / (time.perf_counter() - start)


def forced_logits(model, ids, tokens):
    with torch.no_grad():
        full = torch.cat([ids, torch.tensor([tokens[:-1]], device=ids.device)], 1)
        return model(input_ids=full).logits[0, ids.shape[1] - 1:].float()


def forced_step_logits(model, ids, tokens):
    """The same continuation fed one token at a time, so every Linear sees one row (the GEMV path)."""
    from transformers import DynamicCache
    cache = DynamicCache(config=model.config)
    rows = []
    with torch.no_grad():
        out = model(input_ids=ids, past_key_values=cache, use_cache=True)
        rows.append(out.logits[0, -1].float())
        for t in tokens[:-1]:
            out = model(input_ids=torch.tensor([[t]], device=ids.device), past_key_values=cache, use_cache=True)
            rows.append(out.logits[0, -1].float())
    return torch.stack(rows)


def weight_bytes(model):
    return sum(t.numel() * t.element_size() for t in list(model.parameters()) + list(model.buffers()))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    cli.add_argument("--tokens", type=int, default=96)
    cli.add_argument("--group", type=int, default=128)
    cli.add_argument("--cache-dir", default=None)
    cli.add_argument("--no-search", action="store_true", help="Plain round-to-nearest, no clipping search")
    args = cli.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from bistro_local.kernels import mps_int4

    with open("/tmp/bistro-gpu.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        tok = AutoTokenizer.from_pretrained(args.model, cache_dir=args.cache_dir)
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16, cache_dir=args.cache_dir,
                                                     attn_implementation="sdpa").to("mps").eval()
        text = tok.apply_chat_template([{"role": "user", "content": "Explain why the sky is blue, in five sentences."}],
                                       tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").input_ids.to("mps")
        result = dict(model=args.model, prompt_tokens=ids.shape[1], steps=args.tokens, group=args.group)
        decode(model, ids, 8)
        fp16_tokens, result["fp16_tok_s"] = decode(model, ids, args.tokens)
        result["fp16_bytes"] = weight_bytes(model)
        reference_logits = forced_logits(model, ids, fp16_tokens)

        result["layers"] = mps_int4.quantize_linears(model, args.group, search=not args.no_search)
        result["search"] = not args.no_search
        torch.mps.empty_cache()
        result["int4_bytes"] = weight_bytes(model)
        decode(model, ids, 8)
        int4_tokens, result["int4_tok_s"] = decode(model, ids, args.tokens)
        kernel_steps = forced_step_logits(model, ids, fp16_tokens)
        int4_logits = forced_logits(model, ids, fp16_tokens)

        for name, module in list(model.named_modules()):
            for child_name, child in list(module.named_children()):
                if isinstance(child, mps_int4.Int4Linear):
                    dense = nn.Linear(child.in_features, child.out_features, bias=child.has_bias,
                                      device="mps", dtype=torch.float16)
                    dense.weight.data.copy_(child.dequantize(torch.float16))
                    if child.has_bias:
                        dense.bias.data.copy_(child.bias)
                    setattr(module, child_name, dense)
        torch.mps.empty_cache()
        decode(model, ids, 8)
        dense_tokens, result["dequantized_tok_s"] = decode(model, ids, args.tokens)
        dense_steps = forced_step_logits(model, ids, fp16_tokens)

        def agree(a, b):
            return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), len(a))

        kl = F.kl_div(F.log_softmax(int4_logits, -1), F.log_softmax(reference_logits, -1),
                      log_target=True, reduction="none").sum(-1)
        result.update(
            kernel_max_logit_diff=float((kernel_steps - dense_steps).abs().max()),
            kernel_vs_dense_top1=float((kernel_steps.argmax(-1) == dense_steps.argmax(-1)).float().mean()),
            int4_vs_dense_first_diff=agree(int4_tokens, dense_tokens),
            int4_vs_fp16_first_diff=agree(int4_tokens, fp16_tokens),
            int4_kl_vs_fp16_mean=float(kl.mean()), int4_kl_vs_fp16_max=float(kl.max()),
            fp16_text=tok.decode(fp16_tokens), int4_text=tok.decode(int4_tokens))
        print(json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
