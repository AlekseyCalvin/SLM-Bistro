"""Scorers: `SCORERS[name](prediction, reference, row, **args) -> float in [0, 1]`.

Text scorers (`exact`, `contains`, `regex`, `number`, `meter`) read a generated answer. Likelihood scorers take the
model's log-likelihoods: `choice` gets one per answer choice (argmax, `acc`, or length-normalized with `norm=True`,
`acc_norm`) and `pair` gets [P(good), P(bad)] for a minimal pair. `reward()` turns any text scorer into an RL reward
with the signature of `train/rewards.py`. Stdlib only.
"""
from __future__ import annotations

import math
import re


def _s(x) -> str:
    if isinstance(x, str):
        return x
    if isinstance(x, list):
        return "".join(t.get("content", "") if isinstance(t, dict) else str(t) for t in x)
    if isinstance(x, dict):
        return str(x.get("content", ""))
    return "" if x is None else str(x)


def _refs(reference) -> list[str]:
    return [_s(r) for r in reference] if isinstance(reference, (list, tuple)) else [_s(reference)]


def _norm(x: str, ignore_case: bool, strip: bool) -> str:
    x = _s(x)
    x = x.strip() if strip else x
    return x.lower() if ignore_case else x


def exact(prediction, reference, row=None, ignore_case=False, strip=True, **_) -> float:
    """1 when the answer equals the reference (or any of several references) after trimming."""
    p = _norm(prediction, ignore_case, strip)
    return 1.0 if any(p == _norm(r, ignore_case, strip) for r in _refs(reference)) else 0.0


def contains(prediction, reference, row=None, ignore_case=True, **_) -> float:
    """1 when the reference text appears in the answer."""
    p = _norm(prediction, ignore_case, False)
    return 1.0 if any(r.strip() and _norm(r, ignore_case, True) in p for r in _refs(reference)) else 0.0


def regex(prediction, reference, row=None, pattern="", group=1, ignore_case=False, **_) -> float:
    """With `pattern`: 1 when its `group` in the answer equals the reference. Without: 1 when the reference, read as a
    pattern, is found in the answer."""
    flags = re.I if ignore_case else 0
    p = _s(prediction)
    if pattern:
        m = re.search(pattern, p, flags | re.S)
        if not m:
            return 0.0
        got = m.group(group) if m.re.groups >= group else m.group(0)
        return 1.0 if any(got.strip() == r.strip() for r in _refs(reference)) else 0.0
    return 1.0 if any(re.search(r, p, flags | re.S) for r in _refs(reference) if r) else 0.0


_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?(?:/\d+)?")


def to_number(x):
    """The final number in a text (the one after the last `####` if there is one), or None."""
    s = _s(x)
    if "####" in s:
        s = s.rsplit("####", 1)[1]
    found = _NUM.findall(s.replace("$", " "))
    if not found:
        return None
    v = found[-1].replace(",", "").rstrip(".")
    try:
        if "/" in v:
            a, b = v.split("/")
            return float(a) / float(b)
        return float(v)
    except (ValueError, ZeroDivisionError):
        return None


def number(prediction, reference, row=None, **_) -> float:
    """1 when the final number of the answer equals the reference number (GSM8K style)."""
    p = to_number(prediction)
    return 1.0 if p is not None and any(
        (r := to_number(x)) is not None and math.isclose(p, r, rel_tol=1e-6, abs_tol=1e-9) for x in _refs(reference)) else 0.0


def choice(prediction, reference, row=None, norm=False, lengths=None, **_) -> float:
    """`prediction` is one log-likelihood per choice, `reference` the index of the right one. With `norm`, scores are
    divided by each choice's length first (the harness's `acc_norm`)."""
    ll = [float(x) for x in prediction]
    if norm:
        ln = lengths or [1] * len(ll)
        ll = [x / max(1, n) for x, n in zip(ll, ln)]
    return 1.0 if ll.index(max(ll)) == int(reference) else 0.0


def pair(prediction, reference=None, row=None, **_) -> float:
    """`prediction` is [log P(good), log P(bad)]: 1 when the good sentence is the likelier one."""
    return 1.0 if float(prediction[0]) > float(prediction[1]) else 0.0


def meter(prediction, reference=None, row=None, meter=None, feet=None, lines=None, **_) -> float:
    """The share of lines in the text that scan as the asked meter with the asked number of feet. `meter` and `feet` come
    from the scorer arguments or the row; with `lines` (or a row's `lines`) a text with fewer lines is divided by that."""
    from . import meter as M
    row = row or {}
    m, f = meter or row.get("meter"), feet if feet is not None else row.get("feet")
    if not m or not f:
        raise ValueError("The meter scorer needs `meter` and `feet` (as arguments or row columns).")
    return M.share(_s(prediction), str(m), int(f), int(lines or row.get("lines") or 0))


def threejs(prediction, reference=None, row=None, allowed=None, render=True, **_) -> dict:
    """One complete HTML page with a Three.js scene: html, imports, syntax, runs, drawn, no_loop, finished; `score` is 1
    when all pass (`threejs.py`). The row may carry `__finish` (stop / length), `__out_dir` and `__name` for the
    page, screenshot and report files."""
    from . import threejs as TJ
    row = row or {}
    return TJ.score(_s(prediction), str(row.get("__finish", "")), allowed, row.get("__out_dir"),
                    str(row.get("__name", "sample")), bool(render))


SCORERS = {"exact": exact, "contains": contains, "regex": regex, "number": number, "choice": choice, "pair": pair,
           "meter": meter, "threejs": threejs}
TEXT = ("exact", "contains", "regex", "number", "meter", "threejs")
LIKELIHOOD = ("choice", "pair")


def reward(name: str, **args):
    """A text scorer as an RL reward: `f(prompts, completions, answer=None, **columns) -> list[float]`. Dataset columns
    (`meter`, `feet`, ...) reach the scorer as its `row`."""
    if name not in TEXT:
        raise ValueError(f"`{name}` scores log-likelihoods, not generated text; use one of {', '.join(TEXT)}.")
    fn = SCORERS[name]

    def f(prompts, completions, answer=None, **kw):
        n = len(completions)
        refs = answer if answer is not None else kw.get("solution") or [None] * n
        out = []
        for i, c in enumerate(completions):
            row = {k: v[i] for k, v in kw.items() if isinstance(v, (list, tuple)) and len(v) == n}
            v = fn(_s(c), refs[i], row, **args)
            out.append(float(v["score"] if isinstance(v, dict) else v))
        return out
    f.__name__ = f"score_{name}"
    f.__doc__ = f"The `{name}` benchmark scorer as a reward."
    return f
