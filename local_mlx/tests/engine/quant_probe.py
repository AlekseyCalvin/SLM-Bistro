"""Measure small, fixed-prompt distribution changes from MLX weight quantization."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

PROMPTS = (
    "The capital of France is",
    "A railway platform at dawn",
    "For an equilateral triangle with side length",
    "Compose a short poem about rain on a tin roof.",
    "The following report describes the experiment:",
    "Explain Python list slicing in one sentence.",
    "Solar panels generate electricity when",
    "In the quiet library, two readers were",
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--precision", default="mlx q4")
    args = parser.parse_args()
    root = Path("/Volumes/soonRICO/bistro_local/_test/sol")
    for key in ("BISTRO_SETTINGS_DIR", "BISTRO_LOCAL_ROOT", "BISTRO_FAST_DIR", "BISTRO_WORK_DIR"):
        assert Path(os.environ[key]).resolve().is_relative_to(root)

    import numpy as np
    from bistro_local import rpc
    from bistro_local.dual import DUAL
    from bistro_local.mlx_engine import on_mlx

    assert not rpc.load_modules("worker")

    def call(name, **kw):
        return list(rpc.call(name, kw, rpc.Ctx()))[-1][1]

    def logits(bundle):
        import mlx.core as mx

        return np.stack([
            np.asarray(bundle.model(mx.array([bundle.tokenizer.encode(prompt)]))[0, -1].astype(mx.float32))
            for prompt in PROMPTS
        ]).astype(np.float64)

    rows = []
    try:
        for precision in ("keep", args.precision):
            live = call("engine.load", spec=dict(repo=args.model, backend="mlx", precision=precision, kv={"reuse": False}))
            rows.append(on_mlx(logits, DUAL.current))
            print(precision, live["memory"]["weight_bytes"], "tensor bytes", flush=True)
            call("engine.unload")
    finally:
        if DUAL.current is not None:
            call("engine.unload")

    def log_probs(scores):
        z = scores - scores.max(axis=-1, keepdims=True)
        return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))

    base, new = map(log_probs, rows)
    kl = (np.exp(base) * (base - new)).sum(axis=-1)
    print(f"mean KLD {kl.mean():.6f} nats; top-1 agreement {(base.argmax(-1) == new.argmax(-1)).sum()}/{len(PROMPTS)}")


if __name__ == "__main__":
    main()
