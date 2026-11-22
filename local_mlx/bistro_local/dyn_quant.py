"""Dynamic (sensitivity-ranked) mixed-precision MLX quantization: `mlx dyn6`, `mlx dyn4`, `mlx dyn6@7.0`.

Each unit (one transformer block, the embedding, an untied head) is quantize-dequantized alone at the low width, and
its cost is the KL divergence of the model's next-token distribution from the float model's on calibration text.
Units are then raised to the high width in order of KL per weight until the bits-per-weight budget is spent; the
rest stay at the low width. This follows mlx-lm's `dynamic_quant` (low/high widths, a bpw target, a measured
sensitivity per layer), but measures the output KL directly instead of a gradient alignment, so it needs one model
in memory and no backward pass. Vision, audio and projector modules are never quantized here.

Widths and budgets: dyn6 = 6/8-bit at 6.75 bpw (Liquid's MLX 6-bit builds are uniform 6-bit, 6.5 bpw), dyn4 = 4/6-bit
at 4.75 bpw. `@x` sets another budget. Group size 64, affine, scales and biases in the weights' float type.
"""
from __future__ import annotations

import re

SCHEMES = {"dyn6": (6, 8, 6.75), "dyn4": (4, 6, 4.75)}
GROUP = 64
_SKIP = re.compile(r"(^|\.)(vision_tower|vision_model|visual|audio_tower|audio_model|audio_encoder|"
                   r"multi_modal_projector|mm_projector|projector|vision_encoder)(\.|$)")

# A small, mixed calibration set: prose, code, markup, arithmetic. Ranking units needs relative costs only.
CALIBRATION = [
    ("Explain how a refrigerator moves heat from inside to outside.",
     "A refrigerator pumps heat against its natural direction. A compressor squeezes a refrigerant gas, which heats "
     "it; the hot gas passes through coils at the back, where it sheds heat to the room and condenses into a liquid. "
     "The liquid then goes through an expansion valve, its pressure drops sharply, and it evaporates inside the coils "
     "around the food compartment. Evaporation absorbs heat, so the inside cools. The gas returns to the compressor "
     "and the cycle repeats. The motor's work is what pays for moving heat from cold to hot."),
    ("Write a Python function that returns the n-th Fibonacci number iteratively.",
     "```python\ndef fibonacci(n: int) -> int:\n    if n < 0:\n        raise ValueError(\"n must be non-negative\")\n"
     "    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n\n\nif __name__ == \"__main__\":\n"
     "    print([fibonacci(i) for i in range(10)])\n```\nThe loop keeps only the last two values, so it runs in O(n) "
     "time and O(1) memory."),
    ("Make a minimal web page that draws a spinning square on a canvas.",
     "```html\n<!doctype html>\n<html lang=\"en\">\n<head>\n  <meta charset=\"utf-8\">\n  <style>html,body{margin:0;height:100%;"
     "background:#111}canvas{display:block;width:100%;height:100%}</style>\n</head>\n<body>\n<canvas id=\"c\"></canvas>\n"
     "<script>\nconst c = document.getElementById('c');\nconst g = c.getContext('2d');\nfunction resize() {\n"
     "  c.width = innerWidth; c.height = innerHeight;\n}\naddEventListener('resize', resize); resize();\n"
     "function frame(t) {\n  g.clearRect(0, 0, c.width, c.height);\n  g.save();\n  g.translate(c.width / 2, c.height / 2);\n"
     "  g.rotate(t / 1000);\n  g.fillStyle = '#e0a030';\n  g.fillRect(-50, -50, 100, 100);\n  g.restore();\n"
     "  requestAnimationFrame(frame);\n}\nrequestAnimationFrame(frame);\n</script>\n</body>\n</html>\n```"),
    ("A train leaves at 9:40 and arrives at 13:05. How long is the trip in minutes?",
     "From 9:40 to 12:40 is 3 hours, which is 180 minutes. From 12:40 to 13:05 is 25 minutes. The trip takes "
     "180 + 25 = 205 minutes."),
]


def parse(name: str) -> tuple[int, int, float] | None:
    """`dyn6`, `dyn4`, `dyn6@7.0` → (low bits, high bits, target bpw), else None."""
    base, _, budget = name.partition("@")
    if base not in SCHEMES:
        return None
    lo, hi, bpw = SCHEMES[base]
    return lo, hi, float(budget) if budget else bpw


def _bpw(bits: int) -> float:
    return bits + 32 / GROUP   # a float16/bfloat16 scale and bias per group


def _quantizable(path: str, m) -> bool:
    w = getattr(m, "weight", None)
    return (hasattr(m, "to_quantized") and w is not None and w.ndim == 2 and w.shape[-1] % GROUP == 0
            and not _SKIP.search(path))


def units(model) -> dict[str, list[str]]:
    """Unit name → module paths. A unit is a block (`layers.N`) or one module outside the blocks."""
    out: dict[str, list[str]] = {}
    for path, m in model.named_modules():
        if not _quantizable(path, m):
            continue
        hit = re.search(r"(^|\.)layers\.(\d+)\.", path)
        key = f"block {int(hit.group(2)):02d}" if hit else path
        out.setdefault(key, []).append(path)
    return out


def calibration_ids(tokenizer, texts=None, limit: int = 2048) -> list[list[int]]:
    """Token rows from (prompt, answer) pairs rendered with the chat template when the tokenizer has one."""
    tok = getattr(tokenizer, "tokenizer", tokenizer)            # a processor's tokenizer
    if type(tok).__name__ == "TokenizerWrapper":                 # mlx-lm's wrapper around the HF tokenizer
        tok = tok._tokenizer
    rows = []
    for item in texts or CALIBRATION:
        if isinstance(item, str):
            ids = tok.encode(item)
        else:
            q, a = item
            try:
                s = tok.apply_chat_template([{"role": "user", "content": q}, {"role": "assistant", "content": a}],
                                            tokenize=False)
                ids = tok.encode(s, add_special_tokens=False)
            except Exception:
                ids = tok.encode(q + "\n" + a)
        rows.append(list(ids)[:limit])
    return [r for r in rows if len(r) > 8]


def _logits(model, ids):
    import mlx.core as mx
    lm = getattr(model, "language_model", model)
    out = lm(mx.array([ids]))
    out = getattr(out, "logits", out)
    return out[0].astype(mx.float32)


def sensitivities(model, rows: list[list[int]], low: int, progress=None) -> dict[str, tuple[float, int]]:
    """Unit → (mean KL in nats/token at the low width, parameter count)."""
    import mlx.core as mx
    mods = dict(model.named_modules())
    plan = units(model)
    refs = []
    for ids in rows:
        lp = _logits(model, ids)
        lp = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
        mx.eval(lp)
        refs.append(lp)
    out = {}
    for n, (unit, paths) in enumerate(plan.items(), 1):
        saved = {}
        for p in paths:
            w = mods[p].weight
            saved[p] = w
            q, s, b = mx.quantize(w, group_size=GROUP, bits=low)
            mods[p].weight = mx.dequantize(q, s, b, group_size=GROUP, bits=low).astype(w.dtype)
        kl, toks = 0.0, 0
        for ids, ref in zip(rows, refs):
            lq = _logits(model, ids)
            lq = lq - mx.logsumexp(lq, axis=-1, keepdims=True)
            v = (mx.exp(ref) * (ref - lq)).sum(-1).sum()
            kl += float(v.item())
            toks += len(ids)
        for p, w in saved.items():
            mods[p].weight = w
        out[unit] = (kl / max(1, toks), sum(int(mods[p].weight.size) for p in paths))
        mx.clear_cache()
        if progress:
            progress(n, len(plan))
    return out


def choose(sens: dict[str, tuple[float, int]], low: int, high: int, target: float) -> set[str]:
    """Units to raise to the high width: greedy by KL per weight, while the mean bpw stays within `target`."""
    total = sum(n for _, n in sens.values())
    budget = target * total - _bpw(low) * total
    extra = _bpw(high) - _bpw(low)
    raised = set()
    for unit, (kl, n) in sorted(sens.items(), key=lambda kv: -kv[1][0] / max(1, kv[1][1])):
        if n * extra <= budget and kl > 0:
            raised.add(unit)
            budget -= n * extra
    return raised


def quantize(model, name: str, tokenizer, calibration=None, progress=None, report=None) -> dict:
    """Measure, choose, quantize in place. Returns a summary (also stored in the config by the saver)."""
    import mlx.nn as nn
    lo, hi, target = parse(name)
    rows = calibration_ids(tokenizer, calibration)
    if not rows:
        raise ValueError("dynamic quantization needs calibration text the tokenizer can encode")
    sens = sensitivities(model, rows, lo, progress)
    raised = choose(sens, lo, hi, target)
    plan = units(model)
    high_paths = {p for u in raised for p in plan[u]}
    every = {p for ps in plan.values() for p in ps}

    def pred(path, m):
        if report and hasattr(m, "to_quantized"):
            report()
        if path not in every:
            return False
        return {"group_size": GROUP, "bits": hi if path in high_paths else lo, "mode": "affine"}

    nn.quantize(model, group_size=GROUP, bits=lo, class_predicate=pred)
    total = sum(n for _, n in sens.values())
    bpw = sum(n * (_bpw(hi) if u in raised else _bpw(lo)) for u, (_, n) in sens.items()) / max(1, total)
    return {"scheme": name, "low_bits": lo, "high_bits": hi, "target_bpw": target, "bpw": round(bpw, 3),
            "raised": sorted(raised), "kl_low": {u: round(k, 5) for u, (k, _) in sens.items()},
            "calibration_tokens": sum(len(r) for r in rows)}
