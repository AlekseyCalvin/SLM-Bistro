"""E2 weight-format matrix on one small cached model (MLX).

Run from `local_mlx` with the app's Python:
    .venv/bin/python tests/gpu/e2_quant_matrix.py "mlx q4" "mlx gptq4" "mlx turbo4"
It takes the project's single-GPU lock, records load time, decode tok/s and teacher-forced KL against the float
model, and writes `docs/plans/2026-11-25-big-gpu/runs/e2-mlx.json`. The receipt's full table is `runs/e2.json`.
"""
import fcntl
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_CACHE", "/Users/SOON/.cache/huggingface/hub")
os.environ.setdefault("BISTRO_SETTINGS_DIR", "/private/tmp/bistro-e2/settings-measure")

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.utils import load_model, load_tokenizer

LOCAL = Path(__file__).resolve().parents[2]
MODEL = Path(os.environ.get("E2_MODEL", "/Users/SOON/.cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-135M/"
                                          "snapshots/93efa2f097d58c2a74874c7e644dbc9b0cee75a2"))
OUT = LOCAL / "docs" / "plans" / "2026-11-25-big-gpu" / "runs" / "e2-mlx.json"
LOCK = "/tmp/bistro-gpu.lock"
PROMPT = ("A refrigerator moves heat from inside to outside. The compressor squeezes a refrigerant gas, which heats "
          "it, and the coils at the back shed that heat to the room. The liquid then passes an expansion valve and "
          "evaporates inside the cabinet, absorbing heat. The cycle repeats, and the motor's work pays for moving "
          "heat from cold to hot. In the same way, a heat pump can warm a house by moving heat indoors.")
CONT = " The efficiency of this cycle depends on the temperature difference between the two sides."


def ids_of(tok):
    a = tok.encode(PROMPT)
    b = tok.encode(CONT, add_special_tokens=False)
    return a + b, len(a)


def logits(model, ids, split):
    out = model(mx.array([ids]))
    out = getattr(out, "logits", out)
    mx.eval(out)
    return out[0, split - 1:-1].astype(mx.float32)


def kl(ref, other):
    p = mx.softmax(ref, axis=-1)
    rows = (p * (mx.log(p + 1e-12) - mx.log(mx.softmax(other, axis=-1) + 1e-12))).sum(-1)
    mx.eval(rows)
    return float(rows.mean()), float(rows.max()), float((mx.argmax(ref, -1) == mx.argmax(other, -1)).mean())


def decode(model, ids, n=48):
    cache = make_prompt_cache(model)
    out = model(mx.array([ids]), cache=cache)
    mx.eval(out)
    t0 = time.perf_counter()
    for _ in range(n):
        out = model(mx.array([[int(mx.argmax(out[0, -1]))]]), cache=cache)
        mx.eval(out)
    dt = time.perf_counter() - t0
    del cache
    mx.clear_cache()
    return n / dt


def run(fmt, tok, ids, split, ref):
    from bistro_local import turbo_weight as TW
    from bistro_local.mlx_engine import _quantize
    from bistro_local.quantized_artifacts import mlx_save

    t0 = time.perf_counter()
    if fmt == "float":
        model, cfg = load_model(MODEL, lazy=False)
        summary = {}
    else:
        model, cfg = load_model(MODEL, lazy=True)
        summary = _quantize(model, fmt, tokenizer=tok, config=cfg) or {}
        if summary.get("_model") is not None:
            model = summary.pop("_model")
        mx.eval(model.parameters())
    load_s = time.perf_counter() - t0
    size = sum(v.nbytes for _, v in tree_flatten(model.parameters()))
    mean, worst, agree = (0.0, 0.0, 1.0) if fmt == "float" else kl(ref, logits(model, ids, split))
    row = dict(format=fmt, load_s=round(load_s, 1), size_bytes=size, kl_mean=mean, kl_max=worst,
               top1_agreement=agree, tok_s=round(decode(model, ids), 2),
               summary={k: v for k, v in summary.items() if k not in ("turbo", "kl_low")})
    if fmt in ("mlx q4", "mlx mixed_4_6", "mlx mxfp4", "mlx gptq4", "mlx awq4", "mlx dwq4", "mlx turbo4"):
        out = Path("/private/tmp/bistro-e2") / "artifacts" / fmt.replace(" ", "_")
        shutil.rmtree(out.parent, ignore_errors=True)
        saved = (TW.save(model, cfg, tok, MODEL, "e2/smoke", fmt, out, plan=summary, offer_delete=False)
                 if fmt.startswith("mlx turbo")
                 else mlx_save(model, cfg, tok, MODEL, "e2/smoke", fmt, out=out, offer_delete=False))
        if saved:
            t0 = time.perf_counter()
            m2, _ = TW.load(saved) if fmt.startswith("mlx turbo") else load_model(Path(saved), lazy=False)
            mx.eval(m2.parameters())
            row.update(stored_load_s=round(time.perf_counter() - t0, 1),
                       stored_bytes=sum(f.stat().st_size for f in Path(saved).glob("*.safetensors")))
            del m2
            mx.clear_cache()
    return row


def main():
    formats = sys.argv[1:] or ["float", "mlx q4", "mlx gptq4", "mlx turbo4"]
    tok = load_tokenizer(MODEL)
    ids, split = ids_of(tok)
    ref_model, _ = load_model(MODEL, lazy=False)
    ref = logits(ref_model, ids, split)
    del ref_model
    mx.clear_cache()
    rows = []
    with open(LOCK, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for fmt in formats:
            rows.append(run(fmt, tok, ids, split, ref))
            print(json.dumps(rows[-1]), flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rows, indent=1))
    print("WROTE", OUT)


if __name__ == "__main__":
    main()
