"""Tab 4: ◉ NLA · SHOW & TELL — natural language autoencoders on the live model: read activations into words
(single vectors, differences, analogies, model diffs), score every explanation by reconstruction, scan positions,
and steer the chat by rewriting an explanation."""
import html as _html
import json
import os
import time
from types import SimpleNamespace

import gradio as gr
import torch

from ..config import FASTEST_TRAIN_DTYPE, WORK_DIR
from ..engine import ENGINE
from ..interp import nla as N
from ..interp import sae_ops as ops
from ..interp.hooks import locate
from ..interp.steering import STEER, Intervention
from ..telemetry import log_space
from . import advisor as AD
from .common import ctl, guard, html_block, out, split, sub
from .oracle_panel import build_oracle_panel
from .sae_tab import _metric_grid, _pump, _telem
from .viz import empty_html, tokens_html

PICK_ID = "nx-nla-pick"
MODES = ["single", "mean-pooled h̄ over a span", "difference h₂ − h₁", "analogy h₂ + h₃ − h₁", "model diff θ_ft − θ_orig"]
SCAN_LAYOUTS = ["adjacent · ending at Read Position", "spread · evenly over the text"]
CHAT_POSITIONS = ["all", "last", "generated", "prompt"]
DEFAULT_TEXT = ("The history of the printing press begins in the fifteenth century, when Johannes Gutenberg combined "
                "movable metal type, oil-based ink and a wooden screw press in Mainz. Within fifty years, presses had "
                "spread to more than two hundred cities across Europe, and the price of books fell sharply. Scholars "
                "could now compare identical copies of a text, which changed how")
EDIT_LABEL = "NLA edit"
NLA_DIR = os.path.join(WORK_DIR, "nla")
CUR: dict = {}      # last read on the live model: text, chat, H, tokens, ids, pos, rows, info, scan


# ── state & checks ───────────────────────────────────────────────────────────

def _need_nla() -> N.NLA:
    if N.NLA_REG.nla is None:
        raise gr.Error("Load an NLA first.")
    return N.NLA_REG.nla


def _bundle():
    b = ENGINE.current
    if b is None or getattr(b, "model", None) is None:
        raise gr.Error("Load the subject model first (Load Subject Model here, or the BISTRO tab).")
    if CUR.get("model_key") != ENGINE.current_key:
        CUR.clear()
        CUR["model_key"] = ENGINE.current_key
    return b


def _check(model, nla: N.NLA):
    s = locate(model)
    if s.d_model != nla.meta.d_model:
        raise gr.Error(f"Width mismatch: the NLA reads d_model = {nla.meta.d_model}, the loaded model gives {s.d_model}. "
                       f"Load the NLA's subject model ({nla.meta.base or 'see its card'}).")
    if not 0 <= nla.meta.layer < s.n_layers:
        raise gr.Error(f"The NLA reads layer {nla.meta.layer}; the loaded model has {s.n_layers} layers.")


def _ref_key(nla: N.NLA):
    return (ENGINE.current_key, nla.meta.layer)


def _ensure_ref(nla: N.NLA, b, corpus: str, n_docs: int, min_pos: int, token):
    key = _ref_key(nla)
    if key in nla.ref:
        return nla.ref[key]
    src = (corpus or "").strip() or "fineweb"
    try:
        texts, note = ops.corpus_texts(src, int(n_docs), token, min_chars=400), src
    except Exception as e:  # offline / gated: fall back to the built-in sentences
        texts, note, min_pos = None, f"built-in reference text ({type(e).__name__} streaming {src})", 0
    return nla.reference(b.model, b.tokenizer, key, texts, min_pos=int(min_pos), max_tokens=4096, note=note)


def _sigma2(nla: N.NLA):
    r = nla.ref.get(_ref_key(nla))
    return None if r is None else r[1]


def _param_count(repo: str, token) -> int:
    """Parameters from the remote safetensors headers (HTTP range reads, nothing downloaded); 0 when unknown."""
    try:
        from huggingface_hub import get_safetensors_metadata

        return int(sum(get_safetensors_metadata(repo, token=token or None).parameter_count.values()))
    except Exception:
        return 0


def _subject_dtype(repo: str, dt: str, token) -> str:
    # single-sequence analysis: fp32 when it is the faster GEMM dtype and the model is small enough to sit beside the NLA
    if dt != "auto" or FASTEST_TRAIN_DTYPE != torch.float32:
        return dt
    n = _param_count(repo, token)
    return "float32" if 0 < n <= 700_000_000 else dt


def _export(kind: str) -> str:
    """JSON record of the last read / scan (texts, explanations, scores; no tensors) under WORK_DIR/nla."""
    nla = N.NLA_REG.nla
    b = ENGINE.current
    rec = {"kind": kind, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "subject_model": getattr(b, "repo_id", ""),
           "nla": nla.label if nla else "", "layer": nla.meta.layer if nla else None,
           "sigma2": _sigma2(nla) if nla else None, "reference": (nla.ref.get(_ref_key(nla)) or (0, 0, ""))[2] if nla else "",
           "text": CUR.get("text", ""), "chat_template": bool(CUR.get("chat")), "position": CUR.get("pos"),
           "token": (CUR.get("tokens") or [""])[CUR["pos"]] if CUR.get("tokens") and CUR.get("pos") is not None else ""}
    if kind == "read":
        info = CUR.get("info", {})
        rec.update(mode=CUR.get("mode", ""), vector=info.get("desc", ""), actshift=info.get("actshift"),
                   explanations=[{k: r.get(k) for k in ("explanation", "cos", "fve", "mse", "closed")} for r in CUR.get("rows") or []])
    else:
        toks = CUR.get("tokens") or []
        rec["scan"] = [{"position": p, "token": toks[p] if p < len(toks) else "", **v} for p, v in sorted((CUR.get("scan") or {}).items())]
    os.makedirs(NLA_DIR, exist_ok=True)
    path = os.path.join(NLA_DIR, f"nla-{kind}-{time.strftime('%Y%m%d-%H%M%S')}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=1)
    return path


# ── renderers ────────────────────────────────────────────────────────────────

def _status(extra: str = "") -> str:
    b = ENGINE.current
    lines = []
    if b is not None and getattr(b, "model", None) is not None:
        try:
            s = locate(b.model)
            lines.append(f"Model: {b.repo_id} · {s.n_layers} layers · d_model {s.d_model}")
        except Exception:
            lines.append(f"Model: {b.repo_id}")
    else:
        lines.append("Model: none loaded")
    nla = N.NLA_REG.nla
    if nla is not None:
        lines.append(f"NLA: {nla.label} · resid_post.{nla.meta.layer} · {nla.footprint_mb():.0f} MB"
                     + ("" if nla.ar_body is not None else " · verbalizer only"))
        r = nla.ref.get(_ref_key(nla))
        if r is not None:
            lines.append(f"σ² = {r[1]:.4f} · {r[2]}")
    lines.append(STEER.describe())
    if extra:
        lines.append(extra)
    return "\n".join(lines)


def _overview_html() -> str:
    nla = N.NLA_REG.nla
    if nla is None:
        return empty_html("NLA · SHOW & TELL", "Load a verbalizer (AV) and reconstructor (AR); explanations render here.")
    m = nla.meta
    n_av = sum(p.numel() for p in nla.av.parameters())
    dt = str(next(nla.av.parameters()).dtype).replace("torch.", "")
    kv = [("reads", f"resid_post.{m.layer}"), ("d_model", str(m.d_model)), ("AV", f"{n_av / 1e9:.2f}B · {dt}"),
          ("injection ‖v‖", f"{m.injection_scale:g}")]
    if nla.ar_body is not None:
        kv.append(("AR blocks", str(len(getattr(nla.ar_body, "layers", [])) or "?")))
    r = nla.ref.get(_ref_key(nla))
    if r is not None:
        kv.append(("σ² (mean pred.)", f"{r[1]:.4f}"))
    body = f'<div class="nx-kv"><span>{_html.escape(r[2])}</span></div>' if r is not None else ""
    return f'<div class="nx-card"><h4>{_html.escape(nla.label)}</h4>{_metric_grid(kv)}{body}</div>'


def _strip_html() -> str:
    toks = CUR.get("tokens")
    if not toks:
        return ""
    H = CUR["H"]
    nrm = H.norm(dim=-1).tolist()
    scan = CUR.get("scan") or {}
    vals = [0.0] * len(toks)
    if scan:
        cs = [s["cos"] for s in scan.values() if s.get("cos") is not None]
        lo, hi = (min(cs), max(cs)) if cs else (0.0, 1.0)
        for i, s in scan.items():
            if s.get("cos") is not None:
                vals[i] = 0.15 + 0.85 * (s["cos"] - lo) / max(hi - lo, 1e-6)
    hover = [f"pos {i} · {t!r} · ‖h‖ {nrm[i]:.1f}" + (f" · cos {scan[i]['cos']:.3f}" if scan.get(i, {}).get("cos") is not None else "")
             for i, t in enumerate(toks)]
    title = f"TOKENS · {len(toks)} · READ POSITION {CUR.get('pos', len(toks) - 1)}"
    return tokens_html(toks, vals, hover=hover, vmax=1.0, selected=CUR.get("pos"), title=title, send_target=PICK_ID)


def _fmt(x, nd=3) -> str:
    return "—" if x is None else f"{x:.{nd}f}"


def _themes_html(rows: list[tuple[str, int]], n: int, what: str) -> str:
    if not rows:
        return f'<div class="nx-kv"><span>no content word recurs across the {n} {what}</span></div>'
    chips = "".join(f'<span class="nx-chip">{_html.escape(w)} <b>{c}/{n}</b></span>' for w, c in rows)
    return f'<div class="nx-kv"><span>recurring across {what}:</span></div><div class="nx-chips">{chips}</div>'


def _context_html() -> str:
    """The read token in its left context, so an explanation is never read detached from where it was taken."""
    toks, p = CUR.get("tokens"), CUR.get("pos")
    if not toks or p is None:
        return ""
    left = "".join(toks[max(0, p - 24):p])
    return (f'<div class="nx-ctx">…{_html.escape(left[-160:])}<b>[{_html.escape(toks[p])}]</b>'
            f'<span class="nx-dim"> · pos {p} of {len(toks)}</span></div>')


def _reads_html() -> str:
    rows = CUR.get("rows")
    if not rows:
        return empty_html("EXPLANATIONS", "Read an activation: K explanations, ranked by reconstruction, render here.")
    info = CUR.get("info", {})
    scored = "mse" in rows[0]
    head = [("explanations", str(len(rows)))]
    if scored:
        fv = [r["fve"] for r in rows if r.get("fve") is not None]
        head += [("best cos", _fmt(rows[0]["cos"])), ("best FVE", _fmt(rows[0].get("fve"))),
                 ("mean FVE", _fmt(sum(fv) / len(fv) if fv else None)),
                 ("mean cos", _fmt(sum(r["cos"] for r in rows) / len(rows)))]
    if info.get("actshift") is not None:
        head += [("ActShift", _fmt(info["actshift"])), ("cos(h_ft, h_orig)", _fmt(info.get("cos_ft")))]
    html = [f'<div class="nx-card"><h4>EXPLANATIONS · {_html.escape(info.get("desc", ""))}</h4>{_metric_grid(head)}',
            _context_html()]
    if len(rows) > 1:
        html.append(_themes_html(N.recurrence([r["explanation"] or r["raw"] for r in rows]), len(rows), "samples"))
    for i, r in enumerate(rows):
        kv = [f"<span><b>#{i + 1}</b></span>"]
        if scored:
            kv += [f"<span>cos <b>{r['cos']:.3f}</b></span>", f"<span>FVE <b>{_fmt(r.get('fve'))}</b></span>",
                   f"<span>MSE <b>{r['mse']:.3f}</b></span>"]
        if not r["closed"]:
            kv.append("<span>unclosed &lt;explanation&gt;</span>")
        cls = "nx-rank nx-best" if i == 0 and scored else "nx-rank"
        html.append(f'<div class="{cls}"><div class="nx-kv">{"".join(kv)}</div>'
                    f'<div class="nx-expl nx-pre">{_html.escape(r["explanation"] or r["raw"])}</div></div>')
    html.append("</div>")
    return "".join(html)


def _scan_html() -> str:
    scan = CUR.get("scan") or {}
    toks = CUR.get("tokens") or []
    if not scan:
        return ""
    ps = sorted(scan)
    html = [f'<div class="nx-card"><h4>POSITION SCAN · {len(ps)} POSITIONS {ps[0]}…{ps[-1]}</h4>',
            _themes_html(N.recurrence([scan[p]["ex"] for p in ps]), len(ps), "positions")]
    for p in ps:
        s = scan[p]
        chip = (f'<span class="nx-chip" data-nx-target="{PICK_ID}" data-nx-send=\'{{"kind":"pos","index":{p}}}\'>'
                f'pos {p} {_html.escape(repr(toks[p]) if p < len(toks) else "")}</span>')
        sc = f" · cos <b>{s['cos']:.3f}</b> · FVE <b>{_fmt(s.get('fve'))}</b>" if s.get("cos") is not None else ""
        html.append(f'<div class="nx-rank"><div class="nx-kv"><span>{chip}{sc}</span></div>'
                    f'<div class="nx-expl nx-pre">{_html.escape(s["ex"])}</div></div>')
    html.append("</div>")
    return "".join(html)


def _preview_html(rows, st, where, ctrl=None) -> str:
    kv = [("rollouts", str(st["n"])), ("cos(AR edit, AR orig)", _fmt(st["cos_edit_orig"])),
          ("‖ΔAR‖ / ‖AR‖", _fmt(st["rel_delta"])), ("rollout agreement", _fmt(st["agreement"]))]
    html = [f'<div class="nx-card"><h4>STEERED CONTINUATIONS · {_html.escape(where)}</h4>{_metric_grid(kv)}']
    rand = dict(ctrl or [])
    for a, t in rows:
        html.append(f'<div class="nx-ctx"><b>α = {a:g}</b>  {_html.escape(t)}</div>')
        if a in rand:
            html.append(f'<div class="nx-ctx nx-dim"><b>α = {a:g} · random Δ</b>  {_html.escape(rand[a])}</div>')
    html.append("</div>")
    return "".join(html)


def _claims_html(base: float, rows: list[dict], n_pos: int, n_samp: int) -> str:
    s2 = _sigma2(N.NLA_REG.nla)
    kv = [("claims", str(len(rows))), ("MSE full", _fmt(base)), ("FVE full", _fmt(1 - base / s2 if s2 else None)),
          ("positions compared", str(n_pos)), ("samples compared", str(n_samp))]
    html = [f'<div class="nx-card"><h4>CLAIM CHECK · BEST EXPLANATION</h4>{_metric_grid(kv)}', _context_html(),
            '<table class="nx-table"><tr><th>claim</th><th>ΔMSE if deleted</th><th>positions</th><th>samples</th></tr>']
    for r in sorted(rows, key=lambda r: -r["d_mse"]):
        sp = "—" if r.get("pos") is None else f"{r['pos']:.0%}"
        ss = "—" if r.get("samp") is None else f"{r['samp']:.0%}"
        html.append(f'<tr><td>{_html.escape(r["claim"])}</td><td><b>{r["d_mse"]:+.4f}</b></td><td>{sp}</td><td>{ss}</td></tr>')
    html.append("</table></div>")
    return "".join(html)


# ── vectors ──────────────────────────────────────────────────────────────────

def _resolve_pos(pos, T: int) -> int:
    p = int(pos) if pos is not None else -1
    p = T + p if p < 0 else p
    if not 0 <= p < T:
        raise gr.Error(f"Read position {pos} is outside the {T}-token text.")
    return p


def _last(b, nla, text: str, chat: bool) -> torch.Tensor:
    if not (text or "").strip():
        raise gr.Error("This vector mode needs the second (and third) text.")
    H, _, _ = N.activations(b.model, b.tokenizer, text, nla.meta.layer, chat=chat)
    return H[-1]


def _vector(b, nla, mode, text, text2, text3, pos, pool_start, chat, cmp_repo, token, progress):
    if not (text or "").strip():
        raise gr.Error("Give an input text.")
    L = nla.meta.layer
    H, toks, ids = N.activations(b.model, b.tokenizer, text, L, chat=chat)
    p = _resolve_pos(pos, len(toks))
    if CUR.get("text") != text or CUR.get("chat") != chat:
        CUR["scan"] = {}
    CUR.update(text=text, chat=chat, H=H, tokens=toks, ids=ids, pos=p)
    h1, at = H[p], f"pos {p} {toks[p]!r}"
    info = {}
    if mode.startswith("mean-pooled"):
        s0 = int(pool_start) if pool_start is not None and int(pool_start) >= 0 else 0
        try:
            v = N.pooled(H, s0, p)
        except ValueError as e:
            raise gr.Error(str(e))
        info["desc"] = f"h̄ over pos {max(s0, 1)}…{p} (pooled: off the AV's training distribution)"
    elif mode.startswith("difference"):
        v, info["desc"] = _last(b, nla, text2, chat) - h1, f"h₂ − h₁ · h₁ at {at}"
    elif mode.startswith("analogy"):
        v = _last(b, nla, text2, chat) + _last(b, nla, text3, chat) - h1
        info["desc"] = f"h₂ + h₃ − h₁ · h₁ at {at}"
    elif mode.startswith("model diff"):
        cmp_repo = (cmp_repo or "").strip()
        if cmp_repo:
            if N.has_finetune(b.model):     # θ_orig is the clean subject model the NLA was trained on
                with N.original_weights(b.model):
                    h1 = N.activations(b.model, b.tokenizer, text, L, chat=chat)[0][p]
            progress(f"reading {cmp_repo} on the same tokens …")
            dt = next(b.model.parameters()).dtype
            h_ft = N.foreign_activations(cmp_repo, ids, L, token=token, dtype=dt, progress=progress)[p]
            info["desc"] = f"{cmp_repo} − {b.repo_id} at {at}"
        elif N.has_finetune(b.model):
            with N.original_weights(b.model):
                H0, _, _ = N.activations(b.model, b.tokenizer, text, L, chat=chat)
            h_ft, h1 = h1, H0[p]
            info["desc"] = f"adapter/steering on − off at {at}"
        else:
            raise gr.Error("Model diff needs a Comparison Model Repo, a PEFT adapter on the subject model (BISTRO tab), "
                           "or attached steering.")
        v = h_ft - h1
        info["shift_mse"] = float(nla.mse(h_ft.reshape(1, -1), h1)[0])
        info["cos_ft"] = float(torch.nn.functional.cosine_similarity(h_ft.float(), h1.float(), dim=0))
    else:
        v, info["desc"] = h1, f"h at {at}"
    if float(v.norm()) < 1e-6:
        raise gr.Error("The vector is zero (identical activations).")
    return v, info


def _edit(nla, rules_txt: str, edited: str):
    rows = CUR.get("rows")
    if not rows:
        raise gr.Error("Read an activation first; the edit is taken against its explanations.")
    rules = N.parse_rules(rules_txt)
    if rules:
        origs = [r["explanation"] for r in rows]
        edits = [N.apply_rules(o, rules) for o in origs]
    elif (edited or "").strip():
        origs, edits = [rows[0]["explanation"]], [edited]
    else:
        raise gr.Error("Give replacement rules (old -> new) or an edited explanation.")
    try:
        return N.edit_direction(nla, origs, edits)
    except ValueError as e:
        raise gr.Error(str(e))


# ── tab ──────────────────────────────────────────────────────────────────────

def build_nla_tab(telem_html_comp: gr.HTML, bw: SimpleNamespace) -> SimpleNamespace:
    S = SimpleNamespace()
    first = next(iter(N.NLA_PRESETS))
    p0 = N.NLA_PRESETS[first]

    with gr.Tab("◉ NLA · SHOW & TELL"):
        S.adv_mode, S.adv_box = AD.bar()
        with split():
            with ctl():
                sub("autoencoder & subject model")
                S.preset = gr.Dropdown(label="NLA Preset", choices=list(N.NLA_PRESETS) + [N.CUSTOM], value=first)
                with gr.Row():
                    S.av = gr.Textbox(label="Verbalizer Repo (AV)", value=p0["av"], lines=1, scale=3)
                    S.av_sub = gr.Textbox(label="AV Subfolder", value=p0["av_sub"], lines=1, scale=1, min_width=90)
                with gr.Row():
                    S.ar = gr.Textbox(label="Reconstructor Repo (AR)", value=p0["ar"], lines=1, scale=3)
                    S.ar_sub = gr.Textbox(label="AR Subfolder", value=p0["ar_sub"], lines=1, scale=1, min_width=90)
                S.base = gr.Textbox(label="Subject Model Repo", value=p0["base"], lines=1)
                S.token = gr.Textbox(label="HF Token (NLA Tab)", type="password",
                                     placeholder="optional: gated / private checkpoints")
                with gr.Row():
                    S.load_base_btn = gr.Button("Load Subject Model", variant="secondary")
                    S.load_btn = gr.Button("Load NLA", variant="primary")
                    S.unload_btn = gr.Button("Unload NLA", variant="secondary")
                S.status = gr.Textbox(label="Model · NLA · Steering", value=_status(), lines=5, interactive=False,
                                      elem_classes=["nx-status"])

                with gr.Accordion("Read an Activation", open=True):
                    S.text = gr.Textbox(label="Input Text", value=DEFAULT_TEXT, lines=4)
                    with gr.Row():
                        S.mode = gr.Dropdown(MODES, value=MODES[0], label="Vector Mode", scale=2)
                        S.pos = gr.Number(value=-1, precision=0, label="Read Position", scale=1, min_width=90)
                        S.pool = gr.Number(value=-1, precision=0, label="Pool Start", scale=1, min_width=90)
                    S.text2 = gr.Textbox(label="Second Text", lines=1, placeholder="h₂: read at its last token")
                    S.text3 = gr.Textbox(label="Third Text", lines=1, placeholder="h₃: read at its last token (analogy)")
                    S.cmp = gr.Textbox(label="Comparison Model Repo", lines=1,
                                       placeholder="model diff: a fine-tune of the subject model (blank = its adapter / steering)")
                    S.chat = gr.Checkbox(value=False, label="Read Through Chat Template")
                    with gr.Row():
                        S.k = gr.Slider(1, 8, value=4, step=1, label="Explanations K")
                        S.temp = gr.Slider(0.0, 1.5, value=1.0, step=0.05, label="Sampling Temperature")
                    with gr.Row():
                        S.max_tok = gr.Slider(32, 512, value=150, step=2, label="Explanation Tokens")
                        S.seed = gr.Number(value=0, precision=0, label="NLA Seed")
                    with gr.Row():
                        S.tok_btn = gr.Button("Show Tokens", variant="secondary")
                        S.read_btn = gr.Button("Read Activation", variant="primary")
                    S.claims_btn = gr.Button("Check Claims (AR Ablation)", variant="secondary")

                with gr.Accordion("Reference Variance σ²", open=False):
                    S.ref_corpus = gr.Textbox(label="Reference Corpus", value="fineweb", lines=1,
                                              placeholder="fineweb · wikitext · fineweb-edu · any Hub text dataset · or paste text")
                    with gr.Row():
                        S.ref_docs = gr.Slider(4, 128, value=24, step=4, label="Reference Documents")
                        S.ref_min = gr.Slider(0, 256, value=50, step=1, label="Minimum Position")
                    S.ref_btn = gr.Button("Compute σ²", variant="secondary")

                with gr.Accordion("Position Scan", open=False):
                    S.scan_layout = gr.Dropdown(SCAN_LAYOUTS, value=SCAN_LAYOUTS[0], label="Scan Layout")
                    with gr.Row():
                        S.scan_n = gr.Slider(2, 16, value=10, step=1, label="Scan Positions")
                        S.scan_start = gr.Number(value=-1, precision=0, label="Scan Start")
                    S.scan_btn = gr.Button("Scan Positions", variant="secondary")

                with gr.Accordion("Rewrite & Steer", open=False):
                    S.rules = gr.Textbox(label="Replacements", lines=2, placeholder="old -> new (one per line; applied to all K explanations)")
                    S.edited = gr.Textbox(label="Edited Explanation", lines=4,
                                          placeholder="or rewrite the best explanation (used when no replacements are given)")
                    with gr.Row():
                        S.alphas = gr.Textbox(label="Preview α Values", value="0, 0.1, 0.2, 0.3, 0.5", lines=1)
                        S.prev_tok = gr.Slider(8, 128, value=32, step=8, label="Steered Preview Tokens")
                    with gr.Row():
                        S.control = gr.Checkbox(value=True, label="Random-Direction Control")
                        S.patch = gr.Checkbox(value=False, label="Direct Patching")
                    S.prev_btn = gr.Button("Preview Steered Continuations", variant="secondary")
                    with gr.Row():
                        S.alpha = gr.Slider(-1.0, 1.0, value=0.2, step=0.01, label="Edit Strength α")
                        S.e_pos = gr.Dropdown(CHAT_POSITIONS, value="all", label="Edit Steered Positions")
                    with gr.Row():
                        S.steer_btn = gr.Button("Steer Chat with Edit", variant="primary")
                        S.detach_btn = gr.Button("Detach All Steering", variant="secondary")

            with out():
                S.overview = html_block(_overview_html())
                S.strip = html_block("")
                S.card = html_block(empty_html("EXPLANATIONS", "Read an activation: K explanations, ranked by reconstruction, render here."))
                S.aux = html_block("")
                S.file = gr.File(label="NLA Record (.json)")
                S.pick_box = gr.Textbox(elem_id=PICK_ID, elem_classes=["nx-hidden"], show_label=False, container=False)


        # ── handlers ─────────────────────────────────────────────────────────
        bw_load = [bw.model_choice, bw.dtype_choice, bw.quant_choice, bw.load_mode, bw.attn_impl,
                   bw.rope_mode, bw.rope_factor, bw.trust_remote, bw.hf_token, bw.auto_prune]

        def _load_base(base, mc, dt, qt, lm, ai, rm, rf, trc, btok, prune, tok):
            return ENGINE.load(model_choice=mc, custom_repo=base, dtype_choice=_subject_dtype(base, dt, tok or btok),
                               quant_choice=qt, load_mode=lm, attn_impl=ai, rope_mode=rm, rope_factor=rf,
                               trust_remote_code=trc, gguf_file="", hf_token=tok or btok, auto_prune_disk=prune)

        def on_preset(label):
            if label == N.CUSTOM or label not in N.NLA_PRESETS:
                return [gr.update(value="")] * 5
            p = N.NLA_PRESETS[label]
            return [gr.update(value=p[k]) for k in ("av", "av_sub", "ar", "ar_sub", "base")]

        @guard
        def on_load_base(base, mc, dt, qt, lm, ai, rm, rf, trc, btok, prune, tok):
            base = (base or "").strip()
            if not base:
                raise gr.Error("Give the subject model repo.")
            b = _load_base(base, mc, dt, qt, lm, ai, rm, rf, trc, btok, prune, tok)
            _bundle()
            return _status(), b.summary(), _telem("Ready (NLA subject)"), gr.update(value=base)

        @guard
        def on_load(av, av_sub, ar, ar_sub, base, mc, dt, qt, lm, ai, rm, rf, trc, btok, prune, tok,
                    ref_corpus, ref_docs, ref_min):
            av, base = (av or "").strip(), (base or "").strip()
            if not av:
                raise gr.Error("Give the verbalizer (AV) repo or local folder.")
            o = [gr.update()] * 5
            cur = ENGINE.current
            if base and (cur is None or getattr(cur, "model", None) is None or cur.repo_id != base):
                yield [_status(f"Loading subject model {base} …")] + o[1:]
                _load_base(base, mc, dt, qt, lm, ai, rm, rf, trc, btok, prune, tok)
            b = _bundle()
            if N.NLA_REG.nla is not None:
                N.NLA_REG.unload()
            token = tok or btok or None

            def render(msg):
                return [_status(msg)] + o[1:]

            nla = yield from _pump(lambda pr: N.load_nla(av, av_sub, ar, ar_sub, base or b.repo_id, token,
                                                          dtype="auto", progress=pr), render)
            _check(b.model, nla)
            N.NLA_REG.nla = nla
            CUR.pop("rows", None)
            if nla.ar_body is not None:
                yield [_status("reference variance σ² (streaming the reference corpus) …"), _overview_html()] + o[2:]
                yield from _pump(lambda pr: _ensure_ref(nla, b, ref_corpus, ref_docs, ref_min, token), render)
            log_space("NLA", f"loaded {nla.label} · L{nla.meta.layer} · {nla.footprint_mb():.0f} MB")
            yield [_status(), _overview_html(), b.summary(), _telem("NLA loaded"), gr.update(value=base or b.repo_id)]

        @guard
        def on_unload():
            msg = N.NLA_REG.unload()
            CUR.pop("rows", None)
            return _status(msg), _overview_html()

        @guard
        def on_tokens(text, pos, chat):
            nla, b = _need_nla(), _bundle()
            _check(b.model, nla)
            H, toks, ids = N.activations(b.model, b.tokenizer, text, nla.meta.layer, chat=chat)
            if CUR.get("text") != text or CUR.get("chat") != chat:
                CUR["scan"] = {}
            CUR.update(text=text, chat=chat, H=H, tokens=toks, ids=ids, pos=_resolve_pos(pos, len(toks)))
            return _strip_html()

        @guard
        def on_pick(raw):
            try:
                d = json.loads(raw or "{}")
            except Exception:
                return gr.update(), gr.update()
            if d.get("kind") != "pos" or not CUR.get("tokens"):
                return gr.update(), gr.update()
            CUR["pos"] = max(0, min(int(d.get("index", 0)), len(CUR["tokens"]) - 1))
            return _strip_html(), gr.update(value=CUR["pos"])

        @guard
        def on_read(mode, text, text2, text3, pos, pool_start, chat, cmp_repo, k, temp, max_tok, seed,
                    ref_corpus, ref_docs, ref_min, tok, btok):
            nla, b = _need_nla(), _bundle()
            _check(b.model, nla)
            token = tok or btok or None
            o = [gr.update()] * 5

            def render(msg):
                return [_status(msg)] + o

            def work(progress):
                progress("reading activations …")
                v, info = _vector(b, nla, mode, text, text2, text3, pos, pool_start, chat, cmp_repo, token, progress)
                if nla.ar_body is not None and _sigma2(nla) is None:
                    progress("reference variance σ² (streaming the reference corpus) …")
                    _ensure_ref(nla, b, ref_corpus, ref_docs, ref_min, token)
                progress(f"verbalizing {int(k)} explanation(s) at resid_post.{nla.meta.layer} …")
                rows = nla.read(v, k=int(k), temperature=float(temp), max_new_tokens=int(max_tok),
                                seed=int(seed) if seed is not None else 0, key=_ref_key(nla))
                return v, info, rows

            v, info, rows = yield from _pump(work, render)
            s2 = _sigma2(nla)
            if "shift_mse" in info and s2:
                info["actshift"] = info["shift_mse"] / s2      # Blasi Núñez et al. 2026, eq. 7
            CUR.update(rows=rows, info=info, mode=mode, v=v)
            best = rows[0]
            log_space("NLA", f"read {info['desc']} · K={len(rows)}"
                      + (f" · best cos {best['cos']:.3f}" if "cos" in best else ""))
            yield [_status(), _strip_html(), _reads_html(), gr.update(value=best["explanation"]), _overview_html(),
                   _export("read")]

        @guard
        def on_ref(ref_corpus, ref_docs, ref_min, tok, btok):
            nla, b = _need_nla(), _bundle()
            _check(b.model, nla)
            nla.ref.pop(_ref_key(nla), None)

            def render(msg):
                return [_status(msg), gr.update(), gr.update()]

            yield render("reference variance σ² …")
            yield from _pump(lambda pr: _ensure_ref(nla, b, ref_corpus, ref_docs, ref_min, tok or btok or None), render)
            for r in CUR.get("rows") or []:
                if "mse" in r:
                    r["fve"] = 1.0 - r["mse"] / _sigma2(nla)
            yield [_status(), _overview_html(), _reads_html()]

        @guard
        def on_scan(text, chat, layout, n_pos, start, pos, temp, max_tok, seed, ref_corpus, ref_docs, ref_min, tok, btok):
            nla, b = _need_nla(), _bundle()
            _check(b.model, nla)
            o = [gr.update()] * 3

            def render(msg):
                return [_status(msg)] + o

            def work(progress):
                H, toks, ids = N.activations(b.model, b.tokenizer, text, nla.meta.layer, chat=chat)
                T = len(toks)
                if str(layout).startswith("adjacent"):   # paper: claims recurring over the last ~10 tokens
                    end = _resolve_pos(pos, T)
                    ps = list(range(max(1 if T > 1 else 0, end - int(n_pos) + 1), end + 1))
                else:
                    s0 = int(start) if start is not None and int(start) >= 0 else min(50, T - 1)
                    s0 = min(max(s0, 0), T - 1)
                    ps = sorted(set(torch.linspace(s0, T - 1, int(n_pos)).round().long().tolist()))
                if CUR.get("text") != text or CUR.get("chat") != chat:
                    CUR["scan"] = {}
                CUR.update(text=text, chat=chat, H=H, tokens=toks, ids=ids)
                CUR["scan"] = {}                         # themes are computed over this scan's positions only
                CUR.setdefault("pos", T - 1)
                if nla.ar_body is not None and _sigma2(nla) is None:
                    progress("reference variance σ² …")
                    _ensure_ref(nla, b, ref_corpus, ref_docs, ref_min, tok or btok or None)
                progress(f"verbalizing {len(ps)} positions in one batch …")
                V = H[ps]
                ex = [nla.explanation(r) for r in nla.verbalize(V, n=1, temperature=float(temp), max_new_tokens=int(max_tok),
                                                                 seed=int(seed) if seed is not None else 0)]
                cos = fve = [None] * len(ps)
                if nla.ar_body is not None:
                    mse = (nla.normalise(nla.reconstruct(ex)) - nla.normalise(V)).pow(2).mean(-1)
                    cos = (1.0 - mse / 2.0).tolist()
                    f = nla.fve(mse, _ref_key(nla))
                    fve = f.tolist() if f is not None else fve
                scan = CUR.setdefault("scan", {})
                for p, e, c, f in zip(ps, ex, cos, fve):
                    scan[p] = {"ex": e, "cos": c, "fve": f}
                return len(ps)

            n = yield from _pump(work, render)
            log_space("NLA", f"scanned {n} positions")
            yield [_status(f"scanned {n} positions"), _strip_html(), _scan_html(), _export("scan")]

        @guard
        def on_claims():
            nla, b = _need_nla(), _bundle()
            if nla.ar_body is None:
                raise gr.Error("Claim checks need the reconstructor (AR).")
            rows, v = CUR.get("rows"), CUR.get("v")
            if not rows or v is None:
                raise gr.Error("Read an activation first.")
            best = rows[0]["explanation"] or rows[0]["raw"]
            try:
                base, cl = N.claim_ablation(nla, best, v)
            except ValueError as e:
                raise gr.Error(str(e))
            scan, p = CUR.get("scan") or {}, CUR.get("pos")
            others_pos = [x["ex"] for q, x in scan.items() if q != p]
            others_s = [r["explanation"] or r["raw"] for r in rows[1:]]
            for r in cl:
                r["pos"] = N.claim_support(r["claim"], others_pos) if others_pos else None
                r["samp"] = N.claim_support(r["claim"], others_s) if others_s else None
            log_space("NLA", f"claim check · {len(cl)} claims")
            return _claims_html(base, cl, len(others_pos), len(others_s))

        @guard
        def on_preview(rules, edited, alphas, n_tok, control, patch):
            nla, b = _need_nla(), _bundle()
            if nla.ar_body is None:
                raise gr.Error("Steering by explanation edits needs the reconstructor (AR).")
            u, st = _edit(nla, rules, edited)
            try:
                al = [float(a) for a in str(alphas).replace(";", ",").split(",") if a.strip()]
            except ValueError:
                raise gr.Error("Preview α values: numbers separated by commas.")
            if 0.0 not in al:
                al = [0.0] + al
            p = CUR["pos"]
            d = st["target"] if patch else u
            kw = dict(max_new_tokens=int(n_tok), chat=bool(CUR.get("chat")), patch=bool(patch))
            rows = N.steer_preview(b.model, b.tokenizer, CUR["text"], nla.meta.layer, p, d, al, **kw)
            ctrl = None
            if control:   # paper: compare the edit direction with a random direction at the same α
                nz = [a for a in al if a != 0.0]
                ctrl = N.steer_preview(b.model, b.tokenizer, CUR["text"], nla.meta.layer, p,
                                       N.random_unit(d.numel(), seed=0), nz, **kw) if nz else None
            rule = "h ← ‖h‖·normalise((1−α)ĥ + α·AR(edit))" if patch else "h + α‖h‖Δ̂"
            where = f"{rule} once at pos {p} {CUR['tokens'][p]!r} · resid_post.{nla.meta.layer}"
            return _preview_html(rows, st, where, ctrl)

        @guard
        def on_steer(rules, edited, alpha, positions):
            nla, b = _need_nla(), _bundle()
            if nla.ar_body is None:
                raise gr.Error("Steering by explanation edits needs the reconstructor (AR).")
            u, st = _edit(nla, rules, edited)
            item = Intervention(kind="relative", layer=nla.meta.layer, site="resid_post", vector=u.cpu(),
                                alpha=float(alpha), positions=positions, label=EDIT_LABEL)
            STEER.items = [it for it in STEER.items if it.label != EDIT_LABEL] + [item]
            STEER.attach(b.model)
            return _status(f"edit direction from {st['n']} rollout(s) · cos(AR edit, AR orig) {st['cos_edit_orig']:.3f} "
                           f"· adds {abs(float(alpha)):.0%} of ‖h‖")

        @guard
        def on_detach():
            return _status(STEER.clear())

        S.preset.change(on_preset, S.preset, [S.av, S.av_sub, S.ar, S.ar_sub, S.base], queue=False)
        S.load_base_btn.click(on_load_base, [S.base] + bw_load + [S.token],
                              [S.status, bw.model_status, telem_html_comp, bw.custom_repo])
        S.load_btn.click(on_load, [S.av, S.av_sub, S.ar, S.ar_sub, S.base] + bw_load
                         + [S.token, S.ref_corpus, S.ref_docs, S.ref_min],
                         [S.status, S.overview, bw.model_status, telem_html_comp, bw.custom_repo])
        S.unload_btn.click(on_unload, [], [S.status, S.overview])
        S.tok_btn.click(on_tokens, [S.text, S.pos, S.chat], S.strip)
        S.pick_box.change(on_pick, S.pick_box, [S.strip, S.pos])
        S.read_btn.click(on_read, [S.mode, S.text, S.text2, S.text3, S.pos, S.pool, S.chat, S.cmp, S.k, S.temp, S.max_tok,
                                   S.seed, S.ref_corpus, S.ref_docs, S.ref_min, S.token, bw.hf_token],
                         [S.status, S.strip, S.card, S.edited, S.overview, S.file])
        S.ref_btn.click(on_ref, [S.ref_corpus, S.ref_docs, S.ref_min, S.token, bw.hf_token],
                        [S.status, S.overview, S.card])
        S.claims_btn.click(on_claims, [], S.aux)
        S.scan_btn.click(on_scan, [S.text, S.chat, S.scan_layout, S.scan_n, S.scan_start, S.pos, S.temp, S.max_tok, S.seed,
                                   S.ref_corpus, S.ref_docs, S.ref_min, S.token, bw.hf_token],
                         [S.status, S.strip, S.aux, S.file])
        S.prev_btn.click(on_preview, [S.rules, S.edited, S.alphas, S.prev_tok, S.control, S.patch], S.aux)
        S.steer_btn.click(on_steer, [S.rules, S.edited, S.alpha, S.e_pos], S.status)
        S.detach_btn.click(on_detach, [], S.status)

        O = build_oracle_panel(S.token, bw, telem_html_comp, DEFAULT_TEXT)

        adv = AD.Advisor("nla")
        adv.watch(**{k: getattr(S, k) for k in ("mode", "k", "temp", "max_tok", "scan_layout", "scan_n", "alphas",
                                                 "control", "patch", "alpha")},
                  o_temp=O.temp, o_ntok=O.n_tok, o_control=O.control)
        AD.nla_rules(adv)
        adv.wire(S.adv_mode, S.adv_box)
    return S
