"""Scoring checked on hand-made rows with fake models: one that always answers with the gold answer must score 1.0, one
that always answers wrong 0.0, for every scorer and output type. `python -m bistro_local.evals selftest`."""
from __future__ import annotations

from . import core, meter, scorers, tasks as T

MC = {"task": "t_mc", "output_type": "multiple_choice", "doc_to_text": "Q: {{q}}\nA:", "doc_to_target": "{{opts.index(a)}}",
      "doc_to_choice": "{{opts}}", "bistro": {"scorer": "choice"}, "metric_list": [{"metric": "acc"}, {"metric": "acc_norm"}]}
GEN = {"task": "t_gen", "output_type": "generate_until", "doc_to_text": "Q: {{q}}\nA:", "doc_to_target": "{{a}}",
       "bistro": {"scorer": "exact"}, "metric_list": [{"metric": "exact_match"}]}
PAIR = {"task": "t_pair", "output_type": "multiple_choice", "doc_to_text": "", "doc_to_target": 0,
        "doc_to_choice": "{{[good, bad]}}", "bistro": {"scorer": "pair"}}
DOCS = [{"q": f"q{i}", "opts": ["x", "yy", "zzz"], "a": ["x", "yy", "zzz"][i % 3], "good": f"g{i}", "bad": f"b{i}", "__idx": i}
        for i in range(12)]


class Fake:
    """`mode` is 'gold' or 'wrong'. It knows the answers by looking at the prompt."""
    has_depth = False

    def __init__(self, mode, gold_of):
        self.mode, self.gold_of = mode, gold_of

    def loglik(self, ctx, conts):
        g = self.gold_of(ctx, conts)
        good = -1.0 if self.mode == "gold" else -9.0
        bad = -9.0 if self.mode == "gold" else -1.0
        return [good if i == g else bad for i in range(len(conts))]

    def generate(self, prompt, until, max_new, temperature, chat):
        a = self.gold_of(prompt, None)
        return a if self.mode == "gold" else a + "-wrong"


def _mk(t):
    n = T.normalize(t)
    return T.resolve(n)


def checks() -> list[tuple[str, bool, str]]:
    out = []

    def ok(name, cond, note=""):
        out.append((name, bool(cond), note))
    by_q = {d["q"]: d for d in DOCS}
    qa = lambda ctx: by_q[ctx.split("Q: ")[1].split("\n")[0]]   # noqa: E731
    for mode, want in (("gold", 1.0), ("wrong", 0.0)):
        r = core.score_docs(Fake(mode, lambda c, k: qa(c)["opts"].index(qa(c)["a"])), _mk(MC), DOCS, [], 0, {})
        ok(f"multiple choice, {mode} model: acc", r["metrics"]["acc"]["value"] == want, r["metrics"]["acc"])
        ok(f"multiple choice, {mode} model: acc_norm", r["metrics"]["acc_norm"]["value"] == want)
        r = core.score_docs(Fake(mode, lambda c, k: qa(c)["a"]), _mk(GEN), DOCS, [], 0, {})
        ok(f"generation exact, {mode} model", r["metrics"]["exact_match"]["value"] == want)
        r = core.score_docs(Fake(mode, lambda c, k: 0), _mk(PAIR), DOCS, [], 0, {})
        ok(f"minimal pairs, {mode} model", r["metrics"]["acc"]["value"] == want)
    ok("exact", scorers.exact(" a ", "a", {}) == 1 and scorers.exact("b", "a", {}) == 0 and scorers.exact("b", ["a", "b"], {}) == 1)
    ok("contains", scorers.contains("The answer is Paris.", "paris") == 1 and scorers.contains("Rome", "paris") == 0)
    ok("regex", scorers.regex("x=42!", "42", {}, pattern=r"x=(\d+)") == 1 and scorers.regex("x=41", "42", {}, pattern=r"x=(\d+)") == 0)
    ok("number", scorers.number("so 3+4=7. #### 1,234", "1234") == 1 and scorers.number("it is 12", "13") == 0
       and scorers.number("about 0.5", "1/2") == 1)
    ok("choice argmax and norm", scorers.choice([-3, -2, -4], 1) == 1 and scorers.choice([-3, -2, -4], 0) == 0
       and scorers.choice([-4, -6], 1, norm=True, lengths=[1, 10]) == 1 and scorers.choice([-4, -6], 1) == 0)
    ok("pair", scorers.pair([-1, -2]) == 1 and scorers.pair([-2, -1]) == 0)
    good = "Take her up tenderly, lift her with care\nCannon to right of them, cannon to left of them"
    ok("meter: matching verse 1.0", scorers.meter(good, None, {}, meter="dactylic", feet=4) == 1.0)
    ok("meter: prose 0.0", scorers.meter("The quick brown fox jumps over the lazy dog", None, {}, meter="dactylic", feet=4) == 0.0)
    ok("meter: half right 0.5", scorers.meter("Take her up tenderly, lift her with care\nThe quick brown fox jumps over the dog",
                                                None, {"meter": "dactylic", "feet": 4}) == 0.5)
    rw = scorers.reward("number")
    ok("reward adapter", rw(["p"], ["the answer is 7"], answer=["7"]) == [1.0] and rw(["p"], ["8"], answer=["7"]) == [0.0])
    cal = core.calibration([([0.0, -20.0], 0), ([0.0, -20.0], 0)])
    ok("calibration: confident and right has ECE ~0", cal["ece"] < 1e-6 and cal["margin"] > 0.99, cal)
    cal = core.calibration([([0.0, -20.0], 1), ([0.0, -20.0], 1)])
    ok("calibration: confident and wrong has ECE ~1", cal["ece"] > 0.99, cal)
    m, se = core.mean_stderr([1, 0, 1, 0])
    ok("mean and stderr", m == 0.5 and abs(se - (0.3333333 / 2) ** 0.5 / 1) < 1 and abs(se - 0.28867513) < 1e-6, (m, se))
    t = _mk({**MC, "num_fewshot": 2})
    p = T.prompt(t, DOCS[3], [DOCS[0], DOCS[1]])
    ok("few-shot prompt assembly", p == "Q: q0\nA: x\n\nQ: q1\nA: yy\n\nQ: q3\nA:", repr(p))
    return out


def main() -> int:
    bad = 0
    for name, good, note in checks():
        print(("ok   " if good else "FAIL ") + name + ("" if good else f"  {note}"))
        bad += not good
    print(f"{bad} failed")
    return 1 if bad else 0
