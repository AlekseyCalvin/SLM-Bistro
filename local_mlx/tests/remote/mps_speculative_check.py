"""MPS GPU verification script for Claude (`torch · mps` speculative modes on `bistro/speculative.py`).

Run outside sandbox on the M3 host:
  HF_HUB_OFFLINE=1 local_mlx/.venv/bin/python local_mlx/tests/remote/mps_speculative_check.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "local_mlx") not in sys.path:
    sys.path.insert(0, str(REPO / "local_mlx"))

from bistro import speculative  # noqa: E402
from bistro_local.engine.speculation import prepare_torch, torch_draft  # noqa: E402


def main() -> None:
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        raise RuntimeError("MPS is not available in this process")
    snap = "/Users/SOON/.cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-135M/snapshots/93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
    tok = AutoTokenizer.from_pretrained(snap)
    model = AutoModelForCausalLM.from_pretrained(snap, dtype=torch.float16).to("mps").eval()
    ids = tok("The sky looks blue because", return_tensors="pt").input_ids.to("mps")

    with torch.inference_mode():
        plain = tok.decode(
            model.generate(input_ids=ids, max_new_tokens=20, do_sample=False, pad_token_id=tok.eos_token_id)[0, ids.shape[1]:]
        )

    results = {"device": "mps", "plain": plain}
    for mode in ("self · early exit", "self · layer skip", "draft model"):
        bundle = type("B", (), {"model": model, "tokenizer": tok, "runtime": "torch · mps"})()
        spec = {"mode": mode, "repo": snap if mode == "draft model" else "", "tokens": 4, "skip": 0.3}
        why: dict[str, str] = {}
        prepare_torch(bundle, spec, why)
        assert spec["mode"] == mode, (mode, why)
        kw = {"input_ids": ids, "max_new_tokens": 20, "do_sample": False, "pad_token_id": tok.eos_token_id}
        torch_draft(bundle, spec, kw)
        with torch.inference_mode():
            out = tok.decode(model.generate(**kw)[0, ids.shape[1]:])
        results[mode] = {"text": out, "equal": out == plain}
        assert out == plain, (mode, out, plain)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
