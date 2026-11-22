"""Degenerate-repetition detection for long generations (code, documents), cheap enough to run while streaming.

Two signals on the tail of the text:
- an exact span of 24-400 characters repeated six or more times back to back at the very end;
- near-copies: over the last WINDOW word/punctuation tokens, the share of distinct N-grams falls below FLOOR. Small
  models loop by re-emitting a block with a renamed variable or selector, which the exact test misses.

Calibration (2026-11-15, N=12, WINDOW=1500): over all 213 validation answers of ccore/ThreeJS-3D-Scenes the lowest
window share is 0.87 in the reasoning traces and 0.59 in the HTML, finished LFM3 answers stay at or above 0.77, and two
runaway answers sat at 0.07 and 0.14. FLOOR 0.35 leaves a wide margin on both sides.
"""
from __future__ import annotations

import re

N, WINDOW, FLOOR = 12, 1500, 0.35
_TOK = re.compile(r"\w+|[^\w\s]")
_EXACT = re.compile(r"(.{24,400}?)\1{5,}$", re.S)


def distinct_share(text: str, n: int = N, window: int = WINDOW) -> float | None:
    """Share of distinct n-grams among the last `window` tokens, or None when the text is shorter than that."""
    toks = _TOK.findall(text[-window * 12:])[-window:]
    if len(toks) < window:
        return None
    grams = [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]
    return len(set(grams)) / len(grams)


def looping(text: str) -> bool:
    if _EXACT.search(text[-4000:]):
        return True
    share = distinct_share(text)
    return share is not None and share < FLOOR
