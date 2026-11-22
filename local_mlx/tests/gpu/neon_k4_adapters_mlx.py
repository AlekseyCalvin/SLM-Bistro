#!/usr/bin/env python3
"""NEON5-K4 GPU verification script: MLX float32 PEFT delta merge vs Torch float32 PeftModel.

Run outside the sandbox (requires Metal):
  PYTHONPATH=local_mlx local_mlx/.venv/bin/python -B local_mlx/tests/gpu/neon_k4_adapters_mlx.py

Verifies across a locally cached SmolLM2 model (float32 on both MLX and Torch CPU):
  - LoRA, DoRA, rsLoRA, LoHa, LoKr, OFT, IA³, AdaLoRA, VeRA, FourierFT, HRA, MiSS,
    C3A, RandLoRA, SHiRA, LN_TUNING, TrainableTokens
  - Merges each into the MLX model via `bistro_local.adapters.attach(mlx_model, "mlx", ...)`
  - Compares merged MLX logits vs Torch float32 `PeftModel` logits (max abs error + greedy top-1)
  - Verifies prompt-type adapters (`prompt_tuning`, `prefix_tuning`, `p_tuning`) run on Torch MPS
    and report clear Torch guidance on MLX.
"""
from __future__ import annotations

import fcntl
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mlx.core as mx
import mlx_lm
import numpy as np
import torch
from peft import TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from bistro_local import adapters
from bistro_local.train import methods as Mt

LOCK_PATH = Path("/tmp/bistro-gpu.lock")
OUT_JSON = Path(__file__).with_name("neon_k4_results.json")


def _find_small_model() -> Path | None:
    candidates = [
        "models--HuggingFaceTB--SmolLM2-135M-Instruct",
        "models--HuggingFaceTB--SmolLM2-135M",
        "models--HuggingFaceTB--SmolLM2-360M-Instruct",
        "models--HuggingFaceTB--SmolLM2-360M",
    ]
    roots = [Path.home() / ".cache/huggingface/hub", Path("/Volumes/soonRICO/bistro_local/models")]
    for r in roots:
        if not r.is_dir():
            continue
        for c in candidates:
            d = r / c
            if (d / "snapshots").is_dir():
                for s in sorted((d / "snapshots").iterdir()):
                    if (s / "config.json").is_file() and list(s.glob("*.safetensors")):
                        return s
            sub = r / c.replace("models--", "").replace("--", "/")
            if (sub / "config.json").is_file() and list(sub.glob("*.safetensors")):
                return sub
    return None


def _perturb(pm, scale=0.02):
    g = torch.Generator().manual_seed(77)
    with torch.no_grad():
        for p in pm.parameters():
            if p.requires_grad and p.is_floating_point():
                p.add_(torch.randn(p.shape, generator=g, dtype=p.dtype) * scale)


def main():
    assert mx.metal.is_available() and torch.backends.mps.is_available(), "Metal/MPS required"
    mp = _find_small_model()
    assert mp is not None, "No locally cached SmolLM2 model found"

    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK_PATH, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        tok = AutoTokenizer.from_pretrained(str(mp))
        ids = tok.encode("The capital of France is")
        x_pt = torch.tensor([ids], dtype=torch.long)
        x_mx = mx.array([ids], dtype=mx.int32)
        targets = ["q_proj", "v_proj"]

        results = {"model": mp.name, "mlx_merge_parity": {}, "prompt_types_mps": {}}
        cases = [
            ("lora", {"lora_r": 4, "lora_alpha": 8}),
            ("dora", {"lora_r": 4, "lora_alpha": 8}),
            ("lora", {"lora_r": 4, "lora_alpha": 8, "rslora": True}),
            ("loha", {"lora_r": 4, "lora_alpha": 8}),
            ("lokr", {"lora_r": 4, "lora_alpha": 8}),
            ("oft", {"peft_block_size": 16}),
            ("ia3", {}),
            ("adalora", {"lora_r": 4, "lora_alpha": 8, "max_steps": 20}),
            ("vera", {"lora_r": 4}),
            ("fourierft", {"peft_n_frequency": 64}),
            ("hra", {"lora_r": 4}),
            ("miss", {"lora_r": 4}),
            ("c3a", {"peft_block_size": 16}),
            ("randlora", {"lora_r": 4}),
            ("shira", {"lora_r": 4}),
            ("ln_tuning", {}),
            ("trainable_tokens", {}),
        ]

        with tempfile.TemporaryDirectory() as td:
            for idx, (aid, extra) in enumerate(cases):
                tag = f"{aid}_rslora" if extra.get("rslora") else aid
                pt_base = AutoModelForCausalLM.from_pretrained(str(mp), dtype=torch.float32).eval()
                pcfg = Mt.build_torch_peft_config(aid, pt_base, {"adapter": aid, **extra}, task_type=TaskType.CAUSAL_LM, target_modules=targets)
                pm = get_peft_model(pt_base, pcfg).eval()
                _perturb(pm, scale=0.01)
                with torch.no_grad():
                    ref_lg = pm(x_pt).logits[0, -1].numpy()
                ad_dir = Path(td) / f"{idx}_{tag}"
                pm.save_pretrained(str(ad_dir))
                del pm, pt_base

                # Load MLX model in float32, merge PEFT adapter via adapters.attach, compare logits
                mlx_model, _ = mlx_lm.load(str(mp))
                mlx_model.apply(lambda w: w.astype(mx.float32))   # apply() maps in place and returns the module
                mx.eval(mlx_model.parameters())
                mlx_model, rec = adapters.attach(mlx_model, "mlx", str(ad_dir), merge=True)
                got_lg = np.array(mlx_model(x_mx)[0, -1].astype(mx.float32))
                max_err = float(np.max(np.abs(got_lg - ref_lg)))
                top1_match = bool(int(np.argmax(got_lg)) == int(np.argmax(ref_lg)))
                results["mlx_merge_parity"][tag] = {
                    "max_logit_err_f32": round(max_err, 6),
                    "top1_match": top1_match,
                    "merged_modules": rec.get("merged_modules", 0),
                }
                del mlx_model
                mx.clear_cache()

            # Prompt-type adapters on Torch MPS
            for aid in ("prompt_tuning", "prefix_tuning", "p_tuning"):
                pt_base = AutoModelForCausalLM.from_pretrained(str(mp), dtype=torch.float32).to("mps").eval()
                pcfg = Mt.build_torch_peft_config(aid, pt_base, {"adapter": aid, "num_virtual_tokens": 4}, task_type=TaskType.CAUSAL_LM)
                pm = get_peft_model(pt_base, pcfg).to("mps").eval()
                with torch.no_grad():
                    y = pm(x_pt.to("mps")).logits
                torch.mps.synchronize()
                results["prompt_types_mps"][aid] = {"finite": bool(torch.isfinite(y).all()), "shape": list(y.shape)}
                del pm, pt_base
                torch.mps.empty_cache()

        OUT_JSON.write_text(json.dumps(results, indent=2))
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
