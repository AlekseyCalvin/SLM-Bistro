"""Block drafters on torch · mps: greedy output against plain decoding of the same target.

Run outside the sandbox on an Apple-silicon Mac, under the GPU lock:
  HF_HUB_OFFLINE=1 local_mlx/.venv/bin/python -B local_mlx/tests/gpu/mps_block_drafter_check.py [--out FILE]

A mismatch is reported with the plain run's top-2 logit margin at the first differing position: batched
verification rounds differently from one-token decoding, so a near-tie can flip without a fault.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = Path(__file__).resolve().parents[3]
for p in (REPO, REPO / "local_mlx"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from bistro import speculative  # noqa: E402
from bistro_local.engine.speculation import prepare_torch, torch_draft  # noqa: E402

PAIRS = (
    ("Qwen/Qwen3.5-0.8B", "satgeze/Qwen3.5-0.8B-DSpark::v03"),
    ("Qwen/Qwen3-1.7B", "rasyosef/Qwen3-1.7B-DFlash2"),
)
PROMPTS = (
    "Solve step by step: a train travels 180 km in 2.5 hours. What is its average speed in km/h?",
    "Write a short paragraph explaining why the sky appears blue during the day.",
)
NEW = 64


class Collect:
    def __init__(self):
        self.rows, self.first = [], True

    def put(self, t):
        if self.first:
            self.first = False
            return
        self.rows.extend(int(x) for x in t.reshape(-1).tolist())

    def end(self):
        pass


def _sync(device):
    if device == "mps":
        torch.mps.synchronize()


def run_pair(target, drafter, device="mps", dtype=torch.float16, direct=False):
    if device == "cpu" and torch.backends.quantized.engine == "none":
        torch.backends.quantized.engine = torch.backends.quantized.supported_engines[0]
    tok = AutoTokenizer.from_pretrained(target)
    model = AutoModelForCausalLM.from_pretrained(target, dtype=dtype).to(device).eval()
    if device == "cpu" and "fbgemm" not in torch.backends.quantized.supported_engines \
            and "x86" not in torch.backends.quantized.supported_engines:
        speculative._quantize_tree = lambda root, scheme: 0  # QNNPACK has no fp16 prepack: keep the drafter fp32
    if direct:  # the Space constructor, bypassing the local engine's library lease
        d = speculative.BlockDrafter(drafter, model, None)
    else:
        bundle = type("B", (), {"model": model, "tokenizer": tok, "runtime": f"torch · {device}"})()
        spec = {"mode": "block drafter", "repo": drafter, "tokens": 0}
        why: dict[str, str] = {}
        prepare_torch(bundle, spec, why)
        if spec["mode"] != "block drafter":
            return {"status": "failed", "why": why}
        d = torch_draft(bundle, spec, {})
        del bundle
    rows = {"drafter_dtype": str(d.dtype), "drafter_device": str(d.device), "quant": d.quant, "prompts": []}
    for text in PROMPTS:
        msgs = [{"role": "user", "content": text}]
        try:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except Exception:
            s = text
        ids = tok(s, return_tensors="pt").input_ids.to(device)
        with torch.inference_mode():
            mask = torch.ones_like(ids)  # explicit: Qwen prompts contain the EOS id, which an inferred mask drops
            model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=4, do_sample=False)
            _sync(device)
            t0 = time.perf_counter()
            out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=NEW, do_sample=False, output_scores=True,
                                 return_dict_in_generate=True, min_new_tokens=NEW, pad_token_id=tok.eos_token_id)
            _sync(device)
            plain_s = time.perf_counter() - t0
        plain = out.sequences[0, ids.shape[1]:].tolist()
        sink = Collect()
        stats = speculative.SpecStats()
        kw = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "max_new_tokens": NEW, "do_sample": False,
              "streamer": sink, "min_new_tokens": NEW, "eos_token_id": model.generation_config.eos_token_id}
        with torch.inference_mode():
            _sync(device)
            t0 = time.perf_counter()
            speculative.block_generate(model, d, kw, stats)
            _sync(device)
            block_s = time.perf_counter() - t0
        got = sink.rows[:NEW]
        first = next((i for i, (a, b) in enumerate(zip(plain, got)) if a != b), None)
        row = {"prompt": text[:40], "equal": got == plain, "plain_tok_s": len(plain) / plain_s,
               "block_tok_s": len(got) / block_s, "steps": stats.steps, "drafted": stats.drafted,
               "accepted": stats.accepted, "passes": stats.passes, "n_plain": len(plain), "n_block": len(got)}
        if first is not None:
            top = out.scores[first][0].float().topk(2)
            row.update(first_diff=first, plain_margin=float(top.values[0] - top.values[1]),
                       plain_tok=plain[first], block_tok=got[first])
        rows["prompts"].append(row)
        print(json.dumps(row), flush=True)
    del model, d
    speculative._DRAFTS.clear()
    if device == "mps":
        torch.mps.empty_cache()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="mps", choices=("mps", "cpu"))
    ap.add_argument("--dtype", default="float16", choices=("float16", "bfloat16", "float32"))
    ap.add_argument("--pair", type=int, action="append", help="index into PAIRS; repeatable")
    ap.add_argument("--direct", action="store_true", help="build the drafter with the Space constructor")
    args = ap.parse_args()
    report = {}
    for target, drafter in [PAIRS[i] for i in (args.pair or range(len(PAIRS)))]:
        try:
            report[f"{target} + {drafter}"] = run_pair(target, drafter, args.device, getattr(torch, args.dtype),
                                                       args.direct)
        except Exception as exc:
            report[f"{target} + {drafter}"] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            print(target, "failed", exc, flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))
    ok = all(p.get("equal") for r in report.values() for p in r.get("prompts", [{}]))
    print("ALL EQUAL" if ok else "MISMATCH OR FAILURE")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
