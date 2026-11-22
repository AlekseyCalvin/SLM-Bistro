"""QwenScope-style SAE instruments (after the Qwen-Scope feature explorer, Qwen Team 2026):

- two-text feature comparison: per layer, rank SAE features by the gap in activation rate (share of kept positions where
  the feature fires) between two texts, |r_A − r_B|, with options to skip the first token, drop tokens both texts share
  and drop their common prefix;
- explicit steering positions (`all`, `5`, `3-7`, `0,2,5-8`, plus `generated` / `prompt` / `last`) and a token
  position preview;
- steering-strength presets: Light / Medium / Strong scale the comparison's rate gap by 0.5 / 2 / 10 (QwenScope's
  multipliers);
- original vs steered generation with every chosen token coloured by its probability and its top-k alternatives on
  hover."""
from __future__ import annotations

import html as _html
import re
from typing import Any

import torch

from .hooks import capture, locate
from .sae import SAE

KEYWORDS = ("all", "last", "generated", "prompt")
STRENGTH_MODES = ["Custom", "Light", "Medium", "Strong"]
MULT = {"Light": 0.5, "Medium": 2.0, "Strong": 10.0}
RAW_DEFAULT = {"Light": 5.0, "Medium": 20.0, "Strong": 100.0}


def parse_positions(spec: str) -> tuple[set[str], set[int]]:
    """'0,2,5-8,generated' → ({'generated'}, {0, 2, 5, 6, 7, 8}); empty or unparsable → ({'all'}, ∅)."""
    words, pos = set(), set()
    for part in str(spec or "all").lower().replace(" ", "").split(","):
        if not part:
            continue
        if part in KEYWORDS:
            words.add(part)
        elif re.fullmatch(r"\d+-\d+", part):
            a, b = map(int, part.split("-"))
            pos.update(range(min(a, b), max(a, b) + 1))
        elif part.isdigit():
            pos.add(int(part))
        else:
            return {"all"}, set()
    if not words and not pos:
        words.add("all")
    return words, pos


def row_mask(spec: str, offset: int, T: int, prompt_len: int | None) -> torch.Tensor | None:
    """Boolean [T] mask of the rows a forward pass covering absolute positions offset..offset+T−1 should edit
    (None = every row)."""
    words, pos = parse_positions(spec)
    if "all" in words:
        return None
    rows = torch.arange(offset, offset + T)
    m = torch.zeros(T, dtype=torch.bool)
    if pos:
        m |= torch.isin(rows, torch.tensor(sorted(pos)))
    if "last" in words:
        m[-1] = True
    if prompt_len is not None:
        if "generated" in words:
            m |= rows >= prompt_len
        if "prompt" in words:
            m |= rows < prompt_len
    else:
        if "generated" in words and T == 1:
            m[:] = True
        if "prompt" in words and T > 1:
            m[:] = True
    return m


def positions_preview_html(tokens: list[str], spec: str) -> str:
    words, pos = parse_positions(spec)
    n = len(tokens)
    if not tokens:
        return '<div class="nx-card"><h4>POSITIONS</h4><small>Enter a prompt to preview steered positions.</small></div>'
    on = set(range(n)) if ("all" in words or "prompt" in words) else {p for p in pos if p < n}
    if "last" in words:
        on.add(n - 1)
    spans = []
    for i, t in enumerate(tokens):
        cls = "nx-pos on" if i in on else "nx-pos"
        spans.append(f'<span class="{cls}" title="pos {i}: {_html.escape(repr(t), quote=True)}"><sub>{i}</sub>{_html.escape(t)}</span>')
    later = sorted(p for p in pos if p >= n)
    gen = ("every generated token" if ("all" in words or "generated" in words)
           else (f"generated positions {', '.join(map(str, later[:12]))}{'…' if len(later) > 12 else ''}" if later else "none"))
    return (f'<div class="nx-card"><h4>POSITIONS · {len(on)}/{n} prompt tokens steered · generated: {_html.escape(gen)}</h4>'
            f'<div class="nx-tokens">{"".join(spans)}</div></div>')


def layer_ids(sae: SAE) -> tuple[str, int] | None:
    """If the SAE id names its layer once (e.g. `layer12.sae.pt`, `layers.14`, `…layer_14/…`), return a template
    with `{L}` in its place, for loading sibling layers."""
    sid, L = sae.cfg.sae_id or "", int(sae.cfg.hook_layer)
    hits = [m for m in re.finditer(r"\d+", sid) if int(m.group()) == L]
    if len(hits) != 1:
        return None
    m = hits[0]
    return sid[: m.start()] + "{L}" + sid[m.end():], L


def parse_layers(spec: str, default: int, n_layers: int) -> list[int]:
    out = set()
    for part in str(spec or "").replace(" ", "").split(","):
        if re.fullmatch(r"\d+-\d+", part):
            a, b = map(int, part.split("-"))
            out.update(range(min(a, b), max(a, b) + 1))
        elif part.isdigit():
            out.add(int(part))
    return sorted(l for l in (out or {default}) if 0 <= l < n_layers)


def _keep(ids: list[int], skip_first: bool, common: set[int], prefix: int) -> list[int]:
    return [i for i, t in enumerate(ids) if not (skip_first and i == 0) and i >= prefix and t not in common]


@torch.no_grad()
def compare(model, tok, layers: list[int], get_sae, site: str, text_a: str, text_b: str, top_k: int = 12,
            skip_first: bool = True, remove_common: bool = False, remove_prefix: bool = False) -> dict[str, Any]:
    """Rank features of each layer's SAE by |rate_A − rate_B| over kept positions. `get_sae(layer)` returns that layer's
    SAE; each one is released before the next loads (wide SAEs run to hundreds of MB)."""
    specs = [(site, l) for l in layers]
    ga, ida, ma = capture(model, tok, [text_a], specs, max_len=512, stop_early=False)
    gb, idb, mb = capture(model, tok, [text_b], specs, max_len=512, stop_early=False)
    ta = ida[0][ma[0].bool()].tolist()
    tb = idb[0][mb[0].bool()].tolist()
    prefix = 0
    if remove_prefix:
        for x, y in zip(ta, tb):
            if x != y:
                break
            prefix += 1
    common = set(ta) & set(tb) if remove_common else set()
    ka, kb = _keep(ta, skip_first, common, prefix), _keep(tb, skip_first, common, prefix)
    nl = locate(model).n_layers
    rows = []
    for l in layers:
        key = (site, max(0, min(l, nl - 1)))
        sae = get_sae(l)
        fa = sae.encode(ga[key][0][ma[0].bool()].float())
        fb = sae.encode(gb[key][0][mb[0].bool()].float())
        del sae
        ra = (fa[ka] > 0).float().mean(0) if ka else torch.zeros(fa.shape[1])
        rb = (fb[kb] > 0).float().mean(0) if kb else torch.zeros(fb.shape[1])
        diff = (ra - rb).abs()
        v, ix = diff.topk(min(int(top_k), diff.numel()))
        for d, i in zip(v.tolist(), ix.tolist()):
            if d <= 0:
                continue
            rows.append(dict(layer=l, feature=int(i), ra=float(ra[i]), rb=float(rb[i]), diff=float(d),
                             acts_a=[round(float(x), 3) for x in fa[:, i]], acts_b=[round(float(x), 3) for x in fb[:, i]]))
    tok_str = lambda ids: [tok.decode([t]) for t in ids]  # noqa: E731
    return dict(rows=rows, tokens_a=tok_str(ta), tokens_b=tok_str(tb), keep_a=ka, keep_b=kb,
                lookup={(r["layer"], r["feature"]): r["diff"] for r in rows})


def strength(mode: str, diff: float | None, custom: float, peak_known: bool) -> float:
    """α for the steering presets. With the feature's peak activation known, α is in peak units (Light/Medium/Strong =
    0.5/2/10 × the comparison's rate gap, gap = 1 without a comparison); otherwise raw decoder units as QwenScope
    (defaults 5/20/100)."""
    if mode not in MULT:
        return float(custom)
    if diff is not None and diff > 0:
        return round(MULT[mode] * diff, 3)
    return MULT[mode] if peak_known else RAW_DEFAULT[mode]


def _row_html(tokens: list[str], acts: list[float], keep: list[int]) -> str:
    vm = max([a for a in acts] + [1e-9])
    keep = set(keep)
    out = []
    for i, (t, a) in enumerate(zip(tokens, acts)):
        al = 0.06 + 0.74 * max(0.0, min(1.0, a / vm)) if a > 0 else 0
        bg = f"rgba(62,207,224,{al:.3f})" if a > 0 else "transparent"
        dim = "" if i in keep else ' style="opacity:.45"'
        out.append(f'<span class="t"{dim}><span style="background:{bg}" title="pos {i} · {a:.3f}">{_html.escape(t)}</span></span>')
    return "".join(out)


def compare_html(res: dict[str, Any], pick_target: str) -> str:
    rows = res["rows"]
    if not rows:
        return '<div class="nx-card"><h4>COMPARISON</h4><small>No feature separates the two texts at these layers.</small></div>'
    body = []
    for r in sorted(rows, key=lambda r: (-r["diff"]))[:64]:
        send = f' data-nx-target="{pick_target}" data-nx-send=\'{{"kind":"feature","index":{r["feature"]},"layer":{r["layer"]}}}\''
        side = "A" if r["ra"] > r["rb"] else "B"
        body.append(
            f'<details class="nx-cmp"><summary><span class="nx-chip"{send}>L{r["layer"]} #{r["feature"]}</span> '
            f'<b>|Δ| {r["diff"]:.2f}</b> · rate A {r["ra"]:.2f} · rate B {r["rb"]:.2f} · fires more in {side}</summary>'
            f'<div class="nx-tokens">A │ {_row_html(res["tokens_a"], r["acts_a"], res["keep_a"])}</div>'
            f'<div class="nx-tokens">B │ {_row_html(res["tokens_b"], r["acts_b"], res["keep_b"])}</div></details>')
    return (f'<div class="nx-card"><h4>FEATURES BY ACTIVATION-RATE GAP · {len(rows)} candidates · click a chip to open it</h4>'
            + "".join(body) + "</div>")


@torch.no_grad()
def generate_scored(model, tok, prompt_ids: torch.Tensor, max_new: int, greedy: bool, temperature: float, top_p: float,
                    top_k: int, rep: float, show_k: int = 8) -> dict[str, Any]:
    kw = dict(max_new_tokens=int(max_new), return_dict_in_generate=True, output_scores=True, output_logits=True,
              pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    if greedy:
        kw["do_sample"] = False
    else:
        kw.update(do_sample=True, temperature=max(1e-3, float(temperature)), top_p=float(top_p), top_k=int(top_k),
                  repetition_penalty=float(rep))
    out = model.generate(input_ids=prompt_ids, attention_mask=torch.ones_like(prompt_ids), **kw)
    new = out.sequences[0, prompt_ids.shape[1]:].tolist()
    toks, probs, tops = [], [], []
    # raw logits: the model's own probabilities, before temperature / top-k / top-p reshape them
    for s, t in zip(getattr(out, "logits", None) or out.scores, new):
        p = torch.softmax(s[0].float(), -1)
        v, i = p.topk(show_k)
        toks.append(tok.decode([t]))
        probs.append(float(p[t]))
        tops.append([(tok.decode([int(a)]), float(b), int(a) == t) for a, b in zip(i, v)])
    return dict(text=tok.decode(new, skip_special_tokens=True), tokens=toks, probs=probs, tops=tops)


def prob_chips_html(res: dict[str, Any] | None, title: str, steered: bool = False) -> str:
    if not res or not res.get("tokens"):
        return f'<div class="nx-card"><h4>{_html.escape(title)}</h4><small>No tokens yet.</small></div>'
    col = (255, 107, 94) if steered else (62, 207, 224)
    chips = []
    for t, p, top in zip(res["tokens"], res["probs"], res["tops"]):
        rows = "".join(f'<tr{" class=on" if on else ""}><td>{_html.escape(repr(s))}</td><td>{q:.3f}</td></tr>' for s, q, on in top)
        chips.append(f'<span class="nx-pc" tabindex="0" style="background:rgba({col[0]},{col[1]},{col[2]},{0.08 + 0.8 * p:.3f})">'
                     f'{_html.escape(t)}<span class="nx-pc-pop"><b>p = {p:.3f}</b><table>{rows}</table></span></span>')
    mean = sum(res["probs"]) / len(res["probs"])
    return (f'<div class="nx-card"><h4>{_html.escape(title)} · mean p {mean:.2f} · hover or tap a token for its top-k</h4>'
            f'<div class="nx-tokens nx-pcs">{"".join(chips)}</div></div>')
