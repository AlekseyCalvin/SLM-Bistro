"""Finite-look confidence intervals for paired replay gains."""
from __future__ import annotations

from dataclasses import dataclass
from math import comb, isfinite
from statistics import median


@dataclass(frozen=True)
class Measurement:
    """Spend the error budget across prespecified looks, including early stops."""
    looks: tuple[int, ...] = (9, 12, 15)
    relative_width: float = .10
    error: float = .05
    budget_s: float = 25.

    def __post_init__(self):
        if (not self.looks or tuple(sorted(set(self.looks))) != self.looks
                or any(type(n) is not int or n < 2 for n in self.looks)
                or not 0 < self.relative_width < 1 or not 0 < self.error < 1
                or not isfinite(self.budget_s) or self.budget_s <= 0):
            raise ValueError("Invalid replay measurement plan")

    def interval(self, samples):
        checked = max((n for n in self.looks if n <= len(samples)), default=0)
        values = sorted(samples[:checked])
        center = median(values) if values else None
        low = high = None
        if checked:
            tail = 0.
            for k in range(checked // 2):
                tail += comb(checked, k) / (2 ** checked)
                if 2 * tail * len(self.looks) > self.error:
                    break
                low, high = values[k], values[-k - 1]
        resolved = low is not None and max(center - low, high - center) <= self.relative_width * center
        row = dict(samples=len(samples), checked_samples=checked, median=center, low=low, high=high, resolved=resolved)
        return dict(row, decision=self.decide(row))

    @staticmethod
    def decide(interval):
        """Direction and precision are separate questions at each prespecified look."""
        low, high = interval["low"], interval["high"]
        if low is None or high is None:
            return "open"
        if low > 1.:
            return "above"
        if high < 1.:
            return "below"
        return "equal" if interval["resolved"] else "open"

    @staticmethod
    def outcome(decisions, *, deadline=False):
        """Classify one candidate across all of its workloads."""
        decisions = tuple(decisions)
        if "below" in decisions:
            return "excluded"
        if decisions and all(value == "above" for value in decisions):
            return "eligible"
        if "open" in decisions:
            return "budget_expired" if deadline else "unresolved"
        return "pending"
