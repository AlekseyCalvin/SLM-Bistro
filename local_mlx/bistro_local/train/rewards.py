"""Reward functions for GRPO-family training, shared by the torch (TRL) and MLX (mlx-lm-lora) runners.

Each takes the batch as lists, `f(prompts, completions, answer=None, **kw) -> list[float]`, where a completion is a
string or a chat turn list. TRL passes dataset columns as keyword arguments (`answer`); mlx-lm-lora passes `answer`
positionally. A custom file may define more functions with the same signature; every public callable in it counts.
"""
from __future__ import annotations

import importlib.util
import math
import re
from pathlib import Path

from .data import final_answer


def _s(c) -> str:
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "".join(t.get("content", "") if isinstance(t, dict) else str(t) for t in c)
    if isinstance(c, dict):
        return str(c.get("content", ""))
    return str(c)


def _norm(x: str) -> str:
    x = re.sub(r"\\text\{([^}]*)\}", r"\1", _s(x)).strip().lower()
    x = re.sub(r"[\s$,]+", "", x).rstrip(".")
    return x


_NUM = re.compile(r"-?\d+(?:[.,]\d+)*(?:/\d+)?")


def _num(x: str):
    m = _NUM.findall(_s(x).replace(",", ""))
    if not m:
        return None
    v = m[-1]
    try:
        if "/" in v:
            a, b = v.split("/")
            return float(a) / float(b)
        return float(v)
    except (ValueError, ZeroDivisionError):
        return None


def accuracy(prompts, completions, answer=None, **kw):
    """1 when the completion's final answer equals the reference answer (normalised text)."""
    ref = answer or kw.get("solution") or [None] * len(completions)
    return [1.0 if a is not None and _norm(final_answer(_s(c))) == _norm(final_answer(_s(a))) else 0.0
            for c, a in zip(completions, ref)]


def numeric(prompts, completions, answer=None, **kw):
    """1 when the last number in the completion equals the reference's (to 1e-6 relative)."""
    ref = answer or [None] * len(completions)
    out = []
    for c, a in zip(completions, ref):
        x, y = _num(final_answer(_s(c))), _num(final_answer(_s(a))) if a is not None else None
        out.append(1.0 if x is not None and y is not None and math.isclose(x, y, rel_tol=1e-6, abs_tol=1e-9) else 0.0)
    return out


_FMT = re.compile(r"^\s*<think>.+?</think>\s*\S", re.S)


def format(prompts, completions, answer=None, **kw):   # noqa: A001 (the method's documented name)
    """1 for reasoning inside <think>…</think> followed by an answer."""
    return [1.0 if _FMT.match(_s(c)) else 0.0 for c in completions]


def tagged_answer(prompts, completions, answer=None, **kw):
    """1 when the answer sits inside <answer>…</answer>."""
    return [1.0 if re.search(r"<answer>.+?</answer>", _s(c), re.S) else 0.0 for c in completions]


def length(prompts, completions, answer=None, target_words=150, **kw):
    """1 at the target length, falling linearly to 0 at zero or twice the target."""
    t = max(1, int(target_words))
    return [max(0.0, 1.0 - abs(len(_s(c).split()) - t) / t) for c in completions]


def repetition(prompts, completions, answer=None, n=4, **kw):
    """1 minus the share of repeated word n-grams."""
    out = []
    for c in completions:
        w = _s(c).split()
        grams = [tuple(w[i:i + n]) for i in range(max(0, len(w) - n + 1))]
        out.append(1.0 if not grams else len(set(grams)) / len(grams))
    return out


BUILTIN = {"accuracy": accuracy, "numeric": numeric, "format": format, "tagged_answer": tagged_answer,
           "length": length, "repetition": repetition}

try:   # benchmark scorers (evals/scorers.py) as rewards: score_exact, score_contains, score_regex, score_number, score_meter
    from ..evals.scorers import TEXT as _TEXT, reward as _score_reward
    BUILTIN.update({f"score_{n}": _score_reward(n) for n in _TEXT})
except Exception:   # never keep training from importing
    pass


def load_file(path: str | Path) -> dict:
    p = Path(path)
    spec = importlib.util.spec_from_file_location(f"bistro_rewards_{p.stem}", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return {k: v for k, v in vars(mod).items() if callable(v) and not k.startswith("_") and getattr(v, "__module__", "") == mod.__name__}


def resolve(names, file: str = "") -> dict:
    """name → function for the chosen built-ins plus every function in a custom file."""
    out = {n: BUILTIN[n] for n in names or [] if n in BUILTIN}
    if file:
        out.update(load_file(file))
    if not out:
        raise ValueError("Choose at least one reward function (or a custom rewards file).")
    return out


def weights(text: str, n: int):
    if not (text or "").strip():
        return None
    w = [float(x) for x in re.split(r"[,\s]+", text.strip()) if x]
    if len(w) != n:
        raise ValueError(f"{len(w)} reward weights for {n} reward functions.")
    return w


def mlx_file(names, file: str, out: Path) -> tuple[Path, list[str]]:
    """A module mlx-lm-lora loads with --reward-functions-file: registers the chosen functions under bistro_* names."""
    funcs = resolve(names, file)
    lines = ["import sys", f"sys.path.insert(0, {str(Path(__file__).resolve().parents[2])!r})",
             "from mlx_lm_lora.trainer.grpo_reward_functions import register_reward_function",
             "from bistro_local.train import rewards as R"]
    if file:
        lines.append(f"_custom = R.load_file({str(file)!r})")
    reg = []
    custom = load_file(file) if file else {}
    for name in funcs:
        fn = f"bistro_{re.sub(r'[^0-9A-Za-z_]', '_', name)}"
        src = f"_custom[{name!r}]" if name in custom else f"R.BUILTIN[{name!r}]"
        lines += ["", "@register_reward_function()",
                  f"def {fn}(prompts, completions, answer, types=None):",
                  f"    return [float(x) for x in {src}(prompts, completions, answer=answer, types=types)]"]
        reg.append(fn)
    out.write_text("\n".join(lines) + "\n")
    return out, reg

