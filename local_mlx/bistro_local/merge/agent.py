"""An external LLM programs the weights: it reads the model's weight map and the results of each attempt, writes the
next program, scores what it saw, and stops when the goal is met (after iWSP, Singh et al.: a coding agent writes the
model by hand, scores it and revises; no optimizer).

Each round the LLM answers with
  ```wsp            the program (the rule language of wsl.py)
  ```concepts       optional: {"name": {"layer": L, "positive": [...], "negative": [...]}} directions to measure
  SCORE: n          how well the previous round met the goal, 0–10
  VERDICT: continue | done
The host applies the program, compares greedy answers with the base model and measures next-token KL on the goal
prompts and on the keep prompts (what must not change), and sends that back.
"""
from __future__ import annotations

import json
import math
import re

from . import wsl

SYSTEM = """You edit a language model's weights directly, with no training, to reach a goal. You write programs in a small
rule language. One rule per line: `<selector> <op> [args]`, applied in order to the ORIGINAL model each round (rounds
do not accumulate).

Selectors (canonical tensor paths, matched segment by segment from the start): `*`, `embed`, `head`, `norm`,
`layers.10-13`, `layers.*.mlp`, `layers.*.attn.o_proj`, `layers.0-5.*norm`, `layers.12.mlp.down_proj`.

Ops:
{ops}

`concept` names are directions you define in a ```concepts block: the mean residual state after block `layer` on the
positive prompts minus the mean on the negative ones (negatives should be near neighbours, so the direction keeps
what is specific). `steer c 1.0` adds about c·u to every token's MLP output in the selected layers; a few adjacent
middle layers with c between 0.5 and 2 is a usual start. Large edits break fluency: watch the keep-prompt KL.

Answer every round with exactly:
```wsp
<program>
```
(optional) ```concepts
{{"name": {{"layer": 8, "positive": ["…", "…"], "negative": ["…", "…"]}}}}
```
SCORE: <0-10, how well the PREVIOUS round met the goal; 0 on the first round>
VERDICT: continue | done
Then one or two sentences on what you expect this program to do."""


def system_prompt() -> str:
    return SYSTEM.format(ops="\n".join(f"  {k:<11} {v}" for k, v in wsl.OPS.items()))


def model_brief(wm: dict) -> str:
    one = sorted({t["path"].split(".", 2)[2] for t in wm["tensors"] if t["layer"] == 0})
    lines = [f"Model type {wm.get('model_type')}, {wm['layers']} blocks, hidden size {wm.get('hidden')}, "
             f"{wm['heads']} attention heads ({wm['kv_heads']} key/value), head size {wm['head_dim']}.",
             "Tensors in each block: " + ", ".join(one)]
    norms = [t for t in wm["tensors"] if "norm" in t and t["path"].endswith(("mlp.down_proj.weight", "attn.o_proj.weight"))]
    if norms:
        lines.append("Frobenius norms of the output projections by block (o_proj / down_proj):")
        by = {}
        for t in norms:
            by.setdefault(t["layer"], {})["o" if "o_proj" in t["path"] else "d"] = t["norm"]
        lines.append(", ".join(f"{li}: {v.get('o', 0):.1f}/{v.get('d', 0):.1f}" for li, v in sorted(by.items())))
    return "\n".join(lines)


def first_message(goal: str, brief: str, goal_prompts: list[str], keep_prompts: list[str], base_rows: list[dict]) -> str:
    out = [f"GOAL: {goal}", "", "MODEL", brief, "", "BASE MODEL ANSWERS (greedy)"]
    for r in base_rows:
        out += [f"[{r['set']}] Q: {r['prompt']}", f"A: {r['text'][:600]}", ""]
    out.append("Write round 1.")
    return "\n".join(out)


def feedback(n: int, rows: list[dict], kl_goal: float, kl_keep: float, error: str = "") -> str:
    if error:
        return f"ROUND {n} FAILED: {error}\nFix the program and try again."
    out = [f"ROUND {n} RESULT · mean next-token KL from the base: goal prompts {kl_goal:.3f}, keep prompts {kl_keep:.3f}", ""]
    for r in rows:
        out += [f"[{r['set']}] Q: {r['prompt']}", f"base:   {r['base'][:400]}", f"edited: {r['text'][:400]}", ""]
    out.append(f"Score round {n} and write round {n + 1} (or VERDICT: done).")
    return "\n".join(out)


def parse_reply(text: str) -> dict:
    prog = re.search(r"```wsp\s*\n(.*?)```", text, re.S)
    conc = re.search(r"```concepts\s*\n(.*?)```", text, re.S)
    score = re.search(r"SCORE:\s*(\S+)", text, re.I)
    verdict = re.search(r"VERDICT:\s*(continue|done)", text, re.I)
    concepts = {}
    if conc:
        try:
            concepts = json.loads(conc.group(1))
        except json.JSONDecodeError as e:
            raise ValueError(f"the concepts block is not valid JSON ({e.msg})") from None
        if not isinstance(concepts, dict) or any(not isinstance(v, dict) for v in concepts.values()):
            raise ValueError('Concepts must be an object of named definitions')
    value = None
    if score:
        try: value = float(score.group(1))
        except ValueError: raise ValueError('SCORE must be a finite number from 0 to 10') from None
        if not math.isfinite(value) or not 0 <= value <= 10:
            raise ValueError('SCORE must be a finite number from 0 to 10')
    return {"program": prog.group(1).strip() if prog else "", "concepts": concepts,
            "score": value,
            "done": bool(verdict and verdict.group(1).lower() == "done"),
            "note": re.sub(r"(?im)^\s*(?:SCORE|VERDICT):[^\n]*", "", re.sub(r"```.*?```", "", text, flags=re.S)).strip()[:600]}


def ask(model_id: str, messages: list[dict], max_tokens: int = 2000) -> str:
    """One reply from a remote model (openrouter:, openai:, anthropic:, ollama:)."""
    from .. import remote
    b = remote.load(model_id)
    kw = {"temperature": 0.4, "do_sample": True, "top_p": 0.95, "top_k": 0, "min_p": 0.0, "repetition_penalty": 1.0,
          "max_new_tokens": max_tokens, "reasoning_mode": "auto", "seed": -1}
    text = ""
    for c, _r, _tc, _u in remote._events(b, messages, kw, []):
        text += c
    return text
