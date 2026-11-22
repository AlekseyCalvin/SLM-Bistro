"""Tab 3: ◉ SAE · COANALYSIS — Hub & trained sparse autoencoders on the live model: evaluation, feature dashboards
(sae_vis layout), 3-D feature atlas, SAE-guided steering, behavioural compositionality (SAR), and CPU SAE training.
Concept manifolds live in the MANIFOLDS · ⁿd 𝛭⨀n∂℮ tab, which reads this tab's SAE and corpus."""
import html as _html
import json
import math
import os
import queue
import shutil
import threading
from types import SimpleNamespace

import gradio as gr
import numpy as np
import torch
import torch.nn.functional as F

from ..config import FASTEST_TRAIN_DTYPE, WORK_DIR
from ..engine import ENGINE
from ..interp import sae_ops as ops
from ..interp.hooks import SITES, locate
from ..interp.lab import LAB
from ..interp.sae import StackedSAE, calibrate_conventions, load_local_sae
from ..interp import sar as SR
from ..interp.sae_hub import CUSTOM, SAE_PRESETS, list_saes, load_sae
from ..interp.sae_recipes import NONE as RECIPE_NONE, SAE_RECIPES, recipe_values
from ..interp.sae_train import (ARCH_LABELS, JUMP_MODES, NORMS, SAE_SCHEDULE, STOP, TOPK_FAMILY, model_card, push_folder,
                                save_trained, train_sae)
from ..interp import scope as SC
from ..interp.steering import STEER, Intervention, feature_direction
from ..optimizers import OPTIMIZER_CHOICES, SCHEDULER_CHOICES
from ..telemetry import format_telemetry_html, log_space, release_process_ram
from . import advisor as AD
from .common import ctl, guard, html_block, out, split, sub
from .viz import bars_svg, empty_html, heat_svg, hist_svg, line_svg, map_html, tokens_html

PICK_ID = "nx-sae-pick"
SAE_DIR = os.path.join(WORK_DIR, "saes")
DATA_SOURCES = ["model activations (layer · site)", "residual stack (x − SAE(x) of the loaded SAE)",
                "meta-SAE (decoder rows of the loaded SAE)"]
PICKS = ["by index", "random alive", "densest", "strongest", "rarest alive"]
# short, generic sentences for resolving checkpoint conventions before a corpus is collected
CALIB_TEXT = [
    "The river rose after three days of rain, and the bridge on the north road was closed until morning.",
    "She opened the notebook, read the first equation twice, and began to rewrite the proof from the start.",
    "In 1907 the company built a second factory near the harbour, where most of the workers lived.",
    "def mean(values):\n    return sum(values) / len(values) if values else 0.0",
    "He asked whether the train to the capital would leave on time; the clerk only shrugged.",
    "Light from the distant star takes about four years to reach us, so we see it as it was.",
    "Add the flour slowly, stir until smooth, then let the dough rest for at least an hour.",
    "The committee voted seven to two in favour of the proposal, with one member abstaining.",
]


# ── shared helpers ───────────────────────────────────────────────────────────

def _bundle():
    b = ENGINE.current
    if b is None or getattr(b, "model", None) is None:
        raise gr.Error("Load a model first (Load Base Model here, or the BISTRO tab).")
    if LAB.model_key != ENGINE.current_key:
        LAB.reset_measurements()
        LAB.manifold = None
        LAB.model_key = ENGINE.current_key
    return b


def _need_sae():
    if LAB.sae is None:
        raise gr.Error("Load or train an SAE first.")
    return LAB.sae


def _site_width(model, site: str, layer: int) -> int:
    if site == "mlp_post":
        down = ops._down_proj(model, layer)
        w = getattr(down, "weight", None)
        if w is not None and w.dim() == 2:
            return int(w.shape[1]) if not type(down).__name__.lower().startswith("conv1d") else int(w.shape[0])
    return int(locate(model).d_model)


def _check_width(model, sae):
    n = locate(model).n_layers
    if not 0 <= sae.cfg.hook_layer < n:
        raise gr.Error(f"The SAE reads layer {sae.cfg.hook_layer}, but the loaded model has {n} layers.")
    w = _site_width(model, sae.cfg.hook_site, sae.cfg.hook_layer)
    if w != sae.cfg.d_in:
        raise gr.Error(f"Width mismatch: the SAE expects d_in = {sae.cfg.d_in} at {sae.cfg.hook_site}.{sae.cfg.hook_layer}, "
                       f"the loaded model gives {w}. Load the SAE's base model.")


def _pump(work, render):
    """Run work(progress) in a thread, yield render(message) for every progress message, return work's result."""
    q: "queue.Queue[str | None]" = queue.Queue()
    box: dict = {}

    def run():
        try:
            box["r"] = work(q.put)
        except BaseException as e:  # noqa: BLE001 — re-raised in the request thread
            box["e"] = e
        finally:
            q.put(None)

    threading.Thread(target=run, daemon=True).start()
    while True:
        m = q.get()
        if m is None:
            break
        yield render(m)
    if "e" in box:
        raise box["e"]
    return box.get("r")


def _sae_label(sae) -> str:
    c = sae.cfg
    k = f" k={c.k}" if c.architecture in ("topk", "batchtopk", "matryoshka", "stack") and c.k else ""
    return f"{c.architecture}{k} · {c.d_in}→{c.d_sae} @ {c.hook_site}.{c.hook_layer}"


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
    if LAB.sae is not None:
        lines.append(f"SAE: {_sae_label(LAB.sae)} · {LAB.sae.footprint_mb():.0f} MB · {LAB.sae.cfg.source or 'trained here'}")
    if LAB.corpus is not None:
        lines.append(f"Corpus: {LAB.corpus.acts.shape[0]:,} tokens at {LAB.corpus.site}.{LAB.corpus.layer}")
    if LAB.meta is not None:
        lines.append(f"Meta-SAE: {LAB.meta.cfg.d_sae} meta-latents, k={LAB.meta.cfg.k}")
    lines.append(STEER.describe())
    if extra:
        lines.append(extra)
    return "\n".join(lines)


def _telem(stage: str):
    b = ENGINE.current
    return format_telemetry_html(b.repo_id if b is not None else "no model loaded", stage)


def _metric_grid(pairs) -> str:
    cells = "".join(f"<div><b>{_html.escape(v)}</b><span>{_html.escape(k)}</span></div>" for k, v in pairs)
    return f'<div class="nx-metrics">{cells}</div>'


def _chip(i: int, text: str = "") -> str:
    return (f'<span class="nx-chip" data-nx-target="{PICK_ID}" data-nx-send=\'{{"kind":"feature","index":{int(i)}}}\'>'
            f'#{int(i)}{(" " + _html.escape(text)) if text else ""}</span>')


def _overview_html() -> str:
    sae = LAB.sae
    if sae is None:
        return empty_html("SAE · COANALYSIS", "Load a Hub SAE or train one; metrics appear here.")
    c = sae.cfg
    kv = [("architecture", c.architecture), ("latents", f"{c.d_sae:,}"), ("d_in", str(c.d_in)),
          ("hook", f"{c.hook_site}.{c.hook_layer}")]
    if c.k:
        kv.append(("k", str(c.k)))
    head = _metric_grid(kv)
    body = ""
    st, ev = LAB.stats, LAB.evalr
    if st is not None:
        rows = [("explained var.", f"{st['fve']:.3f}"), ("FVE, centred err.", f"{st['fve_centred']:.3f}"),
                ("cosine", f"{st['cos']:.3f}"), ("L0", f"{st['l0']:.1f}"),
                ("dead", f"{st['dead']:.1%}"), ("tokens", f"{st['n_tokens']:,}")]
        if ev is not None:
            rows += [("CE recovered", f"{ev['ce_recovered']:.3f}"), ("KL score", f"{ev['kl_score']:.3f}"),
                     ("CE orig / SAE", f"{ev['ce_orig']:.2f} / {ev['ce_sae']:.2f}"), ("CE zero-abl.", f"{ev['ce_zero']:.2f}")]
        body += _metric_grid(rows)
        dens = st["density"]
        alive = dens[dens > 0]
        if alive.numel():
            body += hist_svg(torch.log10(alive).tolist(), bins=48, title="LOG₁₀ FEATURE DENSITY (ALIVE)", width=520, height=80)
        if LAB.corpus is not None and LAB.corpus.excluded:
            body += f'<div class="nx-kv"><span>excluded from statistics: <b>{LAB.corpus.excluded:,}</b> sink/outlier positions (norm cap {LAB.corpus.norm_cap:.0f})</span></div>'
    notes = " · ".join(x for x in (LAB.calib_note, c.notes) if x)
    if notes:
        body += f'<div class="nx-kv"><span>{_html.escape(notes)}</span></div>'
    return f'<div class="nx-card"><h4>{_html.escape(c.sae_id or c.source or "SAE")}</h4>{head}{body}</div>'


# ── feature cards ────────────────────────────────────────────────────────────

EXPLANATIONS: dict[tuple[str, int], str] = {}


def _sae_key() -> str:
    s = LAB.sae
    return f"{s.cfg.source}|{s.cfg.sae_id}|{s.cfg.hook_site}.{s.cfg.hook_layer}|{s.cfg.d_sae}" if s is not None else ""


def _resolve_feature(feat, pick) -> int:
    sae = _need_sae()
    m = sae.cfg.d_sae
    st = LAB.stats
    i = int(feat or 0)
    if pick != "by index" and st is None:
        raise gr.Error("Collect activations first to pick features by density or strength.")
    if pick == "random alive":
        alive = torch.nonzero(st["density"] > 0).flatten()
        i = int(alive[torch.randint(0, alive.numel(), (1,))]) if alive.numel() else 0
    elif pick == "densest":
        i = int(st["density"].argmax())
    elif pick == "strongest":
        i = int(st["max"].argmax())
    elif pick == "rarest alive":
        d = st["density"].clone()
        d[d <= 0] = 2.0
        i = int(d.argmin())
    if not 0 <= i < m:
        raise gr.Error(f"Feature index must be in [0, {m - 1}].")
    return i


def _meta_html(i: int) -> str:
    if LAB.meta is None or LAB.meta_codes is None or i >= LAB.meta_codes.shape[0]:
        return ""
    codes = LAB.meta_codes
    row = codes[i]
    nz = torch.nonzero(row > 0).flatten()
    if not nz.numel():
        return '<h4>META-LATENTS</h4><div class="nx-kv"><span>none active for this feature</span></div>'
    parts = []
    for j in nz[torch.argsort(row[nz], descending=True)][:6].tolist():
        share = torch.nonzero(codes[:, j] > 0).flatten()
        share = share[share != i]
        top = share[torch.argsort(codes[share, j], descending=True)][:8].tolist() if share.numel() else []
        parts.append(f'<div class="nx-ctx"><b>meta #{j}</b> {float(row[j]):.2f} · shared by {share.numel()} · '
                     + "".join(_chip(t) for t in top) + "</div>")
    return "<h4>META-LATENTS</h4>" + "".join(parts)


@torch.no_grad()
def _feature_card(i: int) -> str:
    sae = _need_sae()
    b = _bundle()
    st, corp = LAB.stats, LAB.corpus
    c = sae.cfg
    kv = [f"<span>{c.hook_site}.{c.hook_layer}</span>",
          f"<span>‖d‖ <b>{float(feature_direction(sae, i).norm()):.3f}</b></span>"]
    if st is not None:
        kv = [f"<span>density <b>{float(st['density'][i]):.3%}</b></span>",
              f"<span>max <b>{float(st['max'][i]):.3g}</b></span>",
              f"<span>mean active <b>{float(st['mean_active'][i]):.3g}</b></span>"] + kv
    expl = EXPLANATIONS.get((_sae_key(), i))
    html = [f'<div class="nx-card"><h4>FEATURE #{i}</h4><div class="nx-kv">{"".join(kv)}</div>']
    if expl:
        html.append(f'<div class="nx-expl">{_html.escape(expl)}</div>')
    left, right = "", ""
    if corp is not None:
        col = ops.feature_column(sae, corp.acts, i)
        nzv = col[col > 0]
        if nzv.numel():
            left += hist_svg(nzv.tolist(), bins=36, title="ACTIVATION DENSITY (NON-ZERO)", width=300, height=80)
    pos, neg = ops.logit_effects(b.model, b.tokenizer, sae, i, k=10)
    if pos:
        right += bars_svg(pos, title="PROMOTED TOKENS (W_U · d)", width=300)
        right += bars_svg(neg, title="SUPPRESSED TOKENS", width=300)
    if left or right:
        html.append(f'<div class="nx-grid2"><div>{left}</div><div>{right}</div></div>')
    if corp is not None:
        ctx = ops.top_contexts(corp, col, n=10, width=12)
        if ctx:
            vm = max(x["act"] for x in ctx)
            html.append("<h4>TOP-ACTIVATING CONTEXTS</h4>")
            for x in ctx:
                hov = [f"{t!r}: {v:.3f}" for t, v in zip(x["tokens"], x["values"])]
                spans = []
                for q, (t, v) in enumerate(zip(x["tokens"], x["values"])):
                    a = max(0.0, min(1.0, v / vm)) if vm > 0 else 0.0
                    bg = f"rgba(201,162,39,{0.06 + 0.74 * a:.3f})" if v > 0 else "transparent"
                    cls = ' class="nx-tok-sel"' if q == x["focus"] else ""
                    spans.append(f'<span{cls} style="background:{bg}" title="{_html.escape(hov[q], quote=True)}">{_html.escape(t)}</span>')
                html.append(f'<div class="nx-ctx"><b>{x["act"]:.2f}</b>  {"".join(spans)}</div>')
        else:
            html.append('<div class="nx-kv"><span>never active on the collected corpus</span></div>')
    else:
        html.append('<div class="nx-kv"><span>collect activations to see contexts and densities</span></div>')
    nb = ops.decoder_neighbours(sae, i, k=8)
    html.append("<h4>NEAREST DECODER DIRECTIONS</h4><div>" + "".join(_chip(j, f"{s:.2f}") for j, s in nb) + "</div>")
    html.append(_meta_html(i))
    html.append("</div>")
    return "".join(html)


def _bills_prompt(i: int) -> str:
    """Explanation prompt in the format of Bills et al. 2023 (openai/automated-interpretability,
    `TokenActivationPairExplainer`): token<TAB>activation records with activations scaled to 0–10."""
    corp = LAB.corpus
    col = ops.feature_column(LAB.sae, corp.acts, i)
    ctx = ops.top_contexts(corp, col, n=8, width=24)
    if not ctx:
        raise gr.Error("This feature never fires on the collected corpus.")
    vm = max(x["act"] for x in ctx) or 1.0
    recs = []
    for x in ctx:
        rows = "\n".join(f"{t}\t{int(round(10 * max(0.0, v) / vm))}" for t, v in zip(x["tokens"], x["values"]))
        recs.append(f"<start>\n{rows}\n<end>")
    return ("We're studying neurons in a neural network. Each neuron looks for some particular thing in a short document. "
            "Look at the parts of the document the neuron activates for and summarize in a single sentence what the neuron "
            "is looking for. Don't list examples of words.\n\nThe activation format is token<tab>activation. Activation values "
            "range from 0 to 10. A neuron finding what it's looking for is represented by a non-zero activation value. The "
            "higher the activation value, the stronger the match.\n\nNeuron 1\nActivations:\n" + "\n".join(recs)
            + "\n\nExplanation of neuron 1 behavior: the main thing this neuron does is find")


def _openrouter(key: str, model: str, prompt: str) -> str:
    import requests

    r = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={"model": model or "openrouter/auto", "temperature": 0.2, "max_tokens": 120,
              "messages": [{"role": "user", "content": prompt + "\n\n(Reply with only the rest of that sentence.)"}]},
        timeout=90,
    )
    if r.status_code != 200:
        raise gr.Error(f"OpenRouter {r.status_code}: {r.text[:300]}")
    txt = (r.json()["choices"][0]["message"].get("content") or "").strip()
    return "finds " + txt.lstrip(" .:").rstrip()


# ── atlas & manifolds ───────────────────────────────────────────────────────

def _top_token_per_feature(sel: torch.Tensor) -> dict[int, str]:
    st, corp = LAB.stats, LAB.corpus
    if st is None or corp is None:
        return {}
    ti, tv = st["top_idx"], st["top_val"]
    m = LAB.sae.cfg.d_sae
    feat = ti.reshape(-1)
    val = tv.reshape(-1).float()
    tokpos = torch.arange(ti.shape[0]).repeat_interleave(ti.shape[1])
    mx = torch.zeros(m).scatter_reduce(0, feat, val, "amax")
    hit = (val >= mx[feat]) & (val > 0)
    best = torch.full((m,), -1, dtype=torch.long).scatter_reduce(0, feat[hit], tokpos[hit], "amax")
    tok = ENGINE.current.tokenizer
    out = {}
    for f in sel.tolist():
        p = int(best[f])
        if p >= 0:
            out[f] = ops._tok_str(tok, int(corp.ids[p]))
    return out


@torch.no_grad()
def _atlas_payload(src: str, n: int, knn: int, k: int) -> dict:
    sae = _need_sae()
    st = LAB.stats
    m = sae.cfg.d_sae
    if st is not None:
        dens = st["density"]
        alive = torch.nonzero(dens > 0).flatten()
        sel = alive[torch.argsort(dens[alive], descending=True)][: int(n)]
    else:
        g = torch.Generator().manual_seed(0)
        sel = torch.randperm(m, generator=g)[: int(n)]
        dens = None
    if sel.numel() < 8:
        raise gr.Error("Too few alive features to map; collect activations on more tokens.")
    if src == "co-activation" and st is not None:
        lut = torch.full((m,), -1, dtype=torch.long)
        lut[sel] = torch.arange(sel.numel())
        cols = lut[st["top_idx"]]
        rows = torch.arange(cols.shape[0])[:, None].expand_as(cols)
        ok = (cols >= 0) & (st["top_val"] > 0)
        A = torch.zeros(cols.shape[0], sel.numel())
        A[rows[ok], cols[ok]] = 1.0
        co = A.T @ A
        dg = co.diag().clamp_min(1.0)
        S = co / torch.sqrt(dg[:, None] * dg[None, :])
    else:
        U = sae.decoder_unit()[sel]
        S = U @ U.T
    Y = ops.spectral_embed(S, knn=int(knn), dims=3)
    lab = ops.kmeans(Y, int(min(k, sel.numel())))
    toks = _top_token_per_feature(sel)
    pts = []
    if dens is not None:
        ld = torch.log10(dens[sel].clamp_min(1e-7))
        lo, hi = float(ld.min()), float(ld.max())
    for j, f in enumerate(sel.tolist()):
        tk = toks.get(f, "")
        info = []
        if dens is not None:
            info.append(f"density {float(dens[f]):.3%} · max {float(st['max'][f]):.3g}")
        e = EXPLANATIONS.get((_sae_key(), f))
        if e:
            info.append(e)
        nn_ = 0.3 + 0.7 * ((float(ld[j]) - lo) / max(1e-9, hi - lo)) if dens is not None else 1.0
        pts.append({"i": int(f), "xyz": [round(float(v), 4) for v in Y[j]], "n": round(nn_, 3), "g": int(lab[j]),
                    "t": f"#{f} {tk!r}" if tk else f"#{f}", "info": " · ".join(info), "r": 1.6 + 1.6 * nn_})
    legend = []
    for c in range(int(lab.max()) + 1):
        members = [p for p in pts if p["g"] == c]
        if not members:
            continue
        top = sorted(members, key=lambda p: -p["n"])[:3]
        words = [toks.get(p["i"], "").strip() for p in top]
        legend.append({"t": f"{len(members)} · " + " ".join(w for w in words if w)[:28], "g": c})
    return {"key": "atlas", "title": "FEATURE ATLAS", "unit": "features", "total": m, "target": PICK_ID,
            "subtitle": f"{'co-activation' if src == 'co-activation' and st is not None else 'decoder-cosine'} k-NN graph · Laplacian eigenmap",
            "points": pts, "legend": legend, "axes": ["φ1", "φ2", "φ3"],
            "hint": "Hover a feature; click to open its dashboard."}


# ── tab ──────────────────────────────────────────────────────────────────────

def build_sae_tab(telem_html_comp: gr.HTML, bw: SimpleNamespace) -> SimpleNamespace:
    S = SimpleNamespace()
    first = next(iter(SAE_PRESETS))
    p0 = SAE_PRESETS[first]

    with gr.Tab("◉ SAE · COANALYSIS"):
        S.adv_mode, S.adv_box = AD.bar()
        with split():
            with ctl():
                sub("base model & autoencoder")
                S.preset = gr.Dropdown(label="SAE Preset", choices=list(SAE_PRESETS) + [CUSTOM], value=first)
                S.repo = gr.Textbox(label="SAE Repo or Local Folder", value=p0["repo"], lines=1)
                with gr.Row():
                    S.sae_id = gr.Dropdown(label="SAE ID", choices=[p0["sae_id"]], value=p0["sae_id"],
                                           allow_custom_value=True, scale=3)
                    S.list_btn = gr.Button("List SAEs", variant="secondary", scale=1, min_width=90)
                S.base = gr.Textbox(label="Base Model Repo", value=p0["base"], lines=1)
                S.token = gr.Textbox(label="HF Token (SAE Tab)", type="password",
                                     placeholder="optional: gated SAEs / datasets, and Hub push")
                with gr.Row():
                    S.load_base_btn = gr.Button("Load Base Model", variant="secondary")
                    S.load_btn = gr.Button("Load SAE", variant="primary")
                S.status = gr.Textbox(label="Model · SAE · Steering", value=_status(), lines=5, interactive=False,
                                      elem_classes=["nx-status"])

                with gr.Accordion("Corpus & Evaluation", open=True):
                    S.corpus = gr.Textbox(label="Corpus", value="wikitext", lines=1,
                                          placeholder="wikitext · tinystories · fineweb-edu · pile-uncopyrighted · any Hub text dataset · or paste text")
                    with gr.Row():
                        S.n_docs = gr.Slider(8, 1024, value=96, step=8, label="Documents")
                        S.ctx_len = gr.Slider(32, 1024, value=128, step=32, label="Context Tokens")
                    with gr.Row():
                        S.max_tok = gr.Slider(1024, 131072, value=8192, step=1024, label="Activation Tokens")
                        S.splice_docs = gr.Slider(0, 128, value=16, step=4, label="Splice Eval Documents")
                    S.eval_btn = gr.Button("Collect Activations & Evaluate", variant="primary")

                with gr.Accordion("Feature Dashboard", open=True):
                    with gr.Row():
                        S.feat = gr.Number(value=0, precision=0, label="Feature #")
                        S.pick = gr.Dropdown(PICKS, value="by index", label="Pick")
                    S.feat_btn = gr.Button("Show Feature", variant="secondary")
                    with gr.Accordion("Auto-Interpretation (OpenRouter)", open=False):
                        S.or_key = gr.Textbox(label="OpenRouter API Key", type="password", placeholder="sk-or-…")
                        S.or_model = gr.Textbox(label="Explainer Model", value="openrouter/auto", lines=1)
                        S.interp_btn = gr.Button("Explain Feature", variant="secondary")
                    sub("steer chat with this feature")
                    with gr.Row():
                        S.f_mode = gr.Dropdown(["add", "clamp", "ablate"], value="add", label="Feature Steering Mode")
                        S.f_pos = gr.Dropdown(["all", "last", "generated", "prompt", "0,2,5-8"], value="all",
                                              label="Steered Positions", allow_custom_value=True)
                    with gr.Row():
                        S.f_strength = gr.Radio(SC.STRENGTH_MODES, value="Custom", label="Steering Strength")
                        S.f_gen = gr.Checkbox(value=False, label="Also Steer Generated Tokens")
                    with gr.Row():
                        S.f_alpha = gr.Slider(-100.0, 100.0, value=1.5, step=0.25, label="Feature Strength α")
                        S.f_norm = gr.Checkbox(value=False, label="Norm-Preserving")
                    with gr.Row():
                        S.f_steer_btn = gr.Button("Steer Chat with Feature", variant="primary")
                        S.detach_btn = gr.Button("Detach All Steering", variant="secondary")
                    sub("original vs steered")
                    S.sc_prompt = gr.Textbox(label="Steering Prompt", lines=2, value="Tell me about your weekend.")
                    with gr.Row():
                        S.sc_template = gr.Checkbox(value=True, label="Apply Chat Template")
                        S.sc_think = gr.Checkbox(value=False, label="Thinking Mode")
                        S.sc_greedy = gr.Checkbox(value=True, label="Greedy")
                    with gr.Row():
                        S.sc_tokens = gr.Slider(8, 256, value=48, step=8, label="Generated Tokens")
                        S.sc_temp = gr.Slider(0.05, 1.5, value=0.7, step=0.05, label="Steering Temperature")
                    with gr.Row():
                        S.sc_prev_btn = gr.Button("Preview Positions", variant="secondary")
                        S.sc_gen_btn = gr.Button("Generate Original vs Steered", variant="primary")

                with gr.Accordion("Feature Comparison (Two Texts)", open=False):
                    S.cmp_a = gr.Textbox(label="Text A", lines=2, value="I am so happy today, everything went wonderfully!")
                    S.cmp_b = gr.Textbox(label="Text B", lines=2, value="I am so sad today, everything went terribly wrong.")
                    with gr.Row():
                        S.cmp_layers = gr.Textbox(label="Comparison Layers", placeholder="loaded SAE layer, or e.g. 8-14", lines=1)
                        S.cmp_topk = gr.Slider(1, 64, value=12, step=1, label="Top-K per Layer")
                    with gr.Row():
                        S.cmp_skip = gr.Checkbox(value=True, label="Skip First Token")
                        S.cmp_common = gr.Checkbox(value=False, label="Remove Common Tokens")
                        S.cmp_prefix = gr.Checkbox(value=False, label="Remove Shared Prefix")
                    S.cmp_btn = gr.Button("Compare Texts", variant="secondary")

                with gr.Accordion("Behavioural Compositionality (SAR)", open=False):
                    S.sar_task = gr.Dropdown(list(SR.BEHAVIOURS) + ["custom"], value=next(iter(SR.BEHAVIOURS)),
                                             label="Behaviour")
                    S.sar_prompt = gr.Textbox(label="SAR Prompt", value="Alice Emma Alice", lines=1)
                    with gr.Row():
                        S.sar_target = gr.Textbox(label="Target Token", value=" Emma", lines=1)
                        S.sar_foil = gr.Textbox(label="Foil Token", value=" Rachel", lines=1)
                    with gr.Row():
                        S.sar_k = gr.Slider(2, 16, value=8, step=1, label="Selected Features K")
                        S.sar_n = gr.Slider(1, 24, value=4, step=1, label="Task Prompts")
                    with gr.Row():
                        S.sar_m = gr.Slider(48, 512, value=144, step=8, label="Coalitions M")
                        S.sar_fit = gr.Slider(16, 400, value=104, step=4, label="Fitting Coalitions")
                    with gr.Row():
                        S.sar_p = gr.Slider(0.1, 0.9, value=0.5, step=0.05, label="Keep Probability p")
                        S.sar_seed = gr.Number(value=7, precision=0, label="SAR Seed")
                    with gr.Row():
                        S.sar_bos = gr.Checkbox(value=True, label="Prepend BOS")
                        S.sar_rot = gr.Checkbox(value=True, label="Rotation Control")
                    S.sar_btn = gr.Button("Measure SAR", variant="secondary")

                with gr.Accordion("Probe Text", open=False):
                    S.probe = gr.Textbox(label="Probe Text", lines=3,
                                         value="The quick brown fox jumps over the lazy dog, then naps until Monday.")
                    S.probe_btn = gr.Button("Probe", variant="secondary")

                with gr.Accordion("Feature Atlas (3-D)", open=False):
                    with gr.Row():
                        S.atlas_src = gr.Dropdown(["decoder geometry", "co-activation"], value="decoder geometry",
                                                  label="Atlas Geometry")
                        S.atlas_n = gr.Slider(64, 4096, value=1200, step=64, label="Atlas Features")
                    with gr.Row():
                        S.atlas_knn = gr.Slider(4, 48, value=12, step=1, label="Graph Neighbours (k)")
                        S.atlas_k = gr.Slider(2, 10, value=8, step=1, label="Atlas Clusters")
                    S.atlas_btn = gr.Button("Build Atlas", variant="secondary")

                with gr.Accordion("Train SAE", open=False):
                    S.t_recipe = gr.Dropdown([RECIPE_NONE] + list(SAE_RECIPES), value=RECIPE_NONE, label="SAE Recipe")
                    S.t_data = gr.Dropdown(DATA_SOURCES, value=DATA_SOURCES[0], label="Training Data")
                    with gr.Row():
                        S.t_layer = gr.Number(value=-1, precision=0, label="Train Layer")
                        S.t_site = gr.Dropdown(list(SITES), value="resid_post", label="Train Site")
                    with gr.Row():
                        S.t_arch = gr.Dropdown(ARCH_LABELS, value="batchtopk", label="SAE Architecture")
                        S.t_dsae = gr.Number(value=4096, precision=0, label="Latents (d_sae)")
                    with gr.Row():
                        S.t_k = gr.Slider(1, 256, value=32, step=1, label="Active Latents k")
                        S.t_lam = gr.Number(value=1.0, label="Sparsity Coefficient λ")
                    with gr.Row():
                        S.t_lr = gr.Number(value=0.0, label="SAE Learning Rate", precision=7)
                        S.t_bs = gr.Slider(128, 8192, value=1024, step=128, label="Batch Tokens")
                    with gr.Row():
                        S.t_epochs = gr.Slider(0.5, 50, value=4, step=0.5, label="Epochs over Tokens")
                        S.t_norm = gr.Dropdown(NORMS, value="expected_average_only_in", label="Activation Normalization")
                    with gr.Accordion("Objective & Schedule", open=False):
                        with gr.Row():
                            S.t_jump = gr.Dropdown(JUMP_MODES, value="step", label="JumpReLU Sparsity Loss")
                            S.t_bw = gr.Number(value=0.05, label="JumpReLU Bandwidth ε", precision=4)
                        with gr.Row():
                            S.t_theta = gr.Number(value=0.0, label="Initial Threshold θ₀", precision=4)
                            S.t_preact = gr.Number(value=0.0, label="Pre-Activation Loss", precision=8)
                        with gr.Row():
                            S.t_ste = gr.Checkbox(value=False, label="STE to Input")
                            S.t_aux = gr.Number(value=0.03125, label="AuxK Coefficient α", precision=5)
                        with gr.Row():
                            S.t_warm = gr.Slider(0.0, 0.2, value=0.01, step=0.002, label="LR Warm-up Fraction")
                            S.t_decay = gr.Slider(0.0, 0.5, value=0.2, step=0.01, label="LR Decay Fraction")
                        with gr.Row():
                            S.t_swarm = gr.Slider(0.0, 1.0, value=0.05, step=0.01, label="Sparsity Warm-up Fraction")
                            S.t_kanneal = gr.Slider(0.0, 0.2, value=0.01, step=0.005, label="k Anneal Fraction")
                        with gr.Row():
                            S.t_opt = gr.Dropdown(["adam"] + [o for o in OPTIMIZER_CHOICES if o != "adam"], value="adam",
                                                  label="SAE Optimizer")
                            S.t_beta1 = gr.Number(value=0.9, label="Adam β₁", precision=3)
                        S.t_sched = gr.Dropdown([SAE_SCHEDULE] + SCHEDULER_CHOICES, value=SAE_SCHEDULE, label="SAE Scheduler")
                        S.t_delta = gr.Number(value=1.0, label="Archetypal Relaxation δ")
                    with gr.Row():
                        S.t_init = gr.Checkbox(value=False, label="Start From Loaded SAE")
                        S.t_seed = gr.Number(value=0, precision=0, label="SAE Seed")
                    with gr.Row():
                        S.t_sweep = gr.Textbox(label="Sweep Values", lines=1, placeholder="k or λ values, e.g. 16, 32, 64",
                                               scale=2)
                        S.t_name = gr.Textbox(label="Output Name", placeholder="auto", lines=1, scale=1)
                    S.t_src = gr.Markdown("", elem_classes=["nx-advice"])
                    with gr.Row():
                        S.t_btn = gr.Button("Train SAE", variant="primary")
                        S.t_stop = gr.Button("Stop", variant="stop")
                    with gr.Row():
                        S.t_repo = gr.Textbox(label="SAE Hub Repo", placeholder="username/my-sae", lines=1, scale=3)
                        S.t_private = gr.Checkbox(value=True, label="Private Repository", scale=1)
                    S.t_push = gr.Button("Push Last Trained SAE to Hub", variant="secondary")

            with out():
                S.overview = html_block(_overview_html())
                S.view = html_block(empty_html("MAP", "The 3-D feature atlas renders here."))
                S.card = html_block(empty_html("FEATURE", "Feature dashboards, probes and previews render here."))
                S.train_view = html_block("")
                S.zip = gr.File(label="SAE Bundle (.zip)")
                S.pick_box = gr.Textbox(elem_id=PICK_ID, elem_classes=["nx-hidden"], show_label=False, container=False)

        # ── handlers ─────────────────────────────────────────────────────────
        bw_load = [bw.model_choice, bw.dtype_choice, bw.quant_choice, bw.load_mode, bw.attn_impl,
                   bw.rope_mode, bw.rope_factor, bw.trust_remote, bw.hf_token, bw.auto_prune]

        def _analysis_dtype(dt):
            # batched analysis passes are GEMMs: under "auto", use the dtype the startup GEMM benchmark found faster
            return "float32" if dt == "auto" and FASTEST_TRAIN_DTYPE == torch.float32 else dt

        def _needs_reload(base, dt, qt) -> bool:
            cur = ENGINE.current
            if cur is None or getattr(cur, "model", None) is None or cur.repo_id != base:
                return True
            try:
                p = next(cur.model.parameters())
                return _analysis_dtype(dt) == "float32" and qt == "none" and p.dtype == torch.bfloat16
            except Exception:
                return False

        def _load_base(base, mc, dt, qt, lm, ai, rm, rf, trc, btok, prune, tok):
            return ENGINE.load(model_choice=mc, custom_repo=base, dtype_choice=_analysis_dtype(dt), quant_choice=qt,
                               load_mode=lm, attn_impl=ai, rope_mode=rm, rope_factor=rf, trust_remote_code=trc,
                               gguf_file="", hf_token=tok or btok, auto_prune_disk=prune)

        def on_preset(label):
            if label == CUSTOM or label not in SAE_PRESETS:
                return gr.update(value=""), gr.update(choices=[], value=""), gr.update(value="")
            p = SAE_PRESETS[label]
            return gr.update(value=p["repo"]), gr.update(choices=[p["sae_id"]], value=p["sae_id"]), gr.update(value=p["base"])

        @guard
        def on_list(repo, sid, tok):
            ids = list_saes((repo or "").strip(), tok or None)
            if not ids:
                raise gr.Error("No SAE weights found in that repo or folder.")
            val = sid if sid in ids else ids[0]
            return gr.update(choices=ids, value=val), _status(f"{len(ids)} SAE(s) in {repo}")

        @guard
        def on_load_base(base, mc, dt, qt, lm, ai, rm, rf, trc, btok, prune, tok):
            base = (base or "").strip()
            if not base:
                raise gr.Error("Give a base model repo.")
            b = _load_base(base, mc, dt, qt, lm, ai, rm, rf, trc, btok, prune, tok)
            _bundle()
            if LAB.sae is not None:
                try:
                    _check_width(b.model, LAB.sae)
                except gr.Error:
                    pass
            return _status(), b.summary(), _telem("Ready (SAE base)"), gr.update(value=base)

        @guard
        def on_load_sae(repo, sid, base, mc, dt, qt, lm, ai, rm, rf, trc, btok, prune, tok):
            repo, base = (repo or "").strip(), (base or "").strip()
            if not repo:
                raise gr.Error("Give an SAE repo id or local folder.")
            o = [gr.update()] * 7
            if base and _needs_reload(base, dt, qt):
                yield [_status(f"Loading base model {base} ({_analysis_dtype(dt)}) …")] + o[1:]
                cur = _load_base(base, mc, dt, qt, lm, ai, rm, rf, trc, btok, prune, tok)
            b = _bundle()
            yield [_status(f"Downloading SAE {repo} {sid or ''} …")] + o[1:]
            if os.path.isdir(repo) and os.path.isfile(os.path.join(repo, "bistro_stack.json")):
                sae = load_local_sae(repo)
            else:
                sae = load_sae(repo, sid or "", tok or btok or None)
            sae.eval()
            for p in sae.parameters():
                p.requires_grad_(False)
            _check_width(b.model, sae)
            LAB.reset_measurements()
            LAB.meta = LAB.meta_codes = None
            LAB.sae = sae
            STEER.sae = sae
            if not sae.cfg.b_dec_explicit:
                c = ops.collect_corpus(b.model, b.tokenizer, sae.cfg.hook_site, sae.cfg.hook_layer, CALIB_TEXT,
                                       max_len=64, max_tokens=2048)
                LAB.calib_note = calibrate_conventions(sae, c.acts, margin=0.05)
            log_space("SAE", f"loaded {repo} {sid} · {_sae_label(sae)}")
            yield [_status(), _overview_html(), b.summary(), _telem("SAE loaded"), gr.update(value=base or b.repo_id),
                   gr.update(value=sae.cfg.hook_layer), gr.update(value=sae.cfg.hook_site)]

        @guard
        def on_eval(corpus, n_docs, ctx, max_tok, n_splice, feat, tok, btok):
            sae = _need_sae()
            b = _bundle()
            _check_width(b.model, sae)
            keep = [gr.update()] * 4

            def render(msg):
                return [_status(msg)] + keep

            def work(progress):
                progress("streaming corpus …")
                texts = ops.corpus_texts(corpus, int(n_docs), tok or btok or None)
                c = ops.collect_corpus(b.model, b.tokenizer, sae.cfg.hook_site, sae.cfg.hook_layer, texts,
                                       max_len=int(ctx), max_tokens=int(max_tok), progress=progress)
                note = calibrate_conventions(sae, c.acts)
                progress("feature statistics …")
                st = ops.feature_stats(sae, c.acts)
                ev = None
                if int(n_splice) > 0:
                    ev = ops.splice_eval(b.model, b.tokenizer, sae, texts[: int(n_splice)], max_len=int(ctx),
                                         progress=progress, norm_cap=c.norm_cap)
                return c, st, ev, note

            c, st, ev, note = yield from _pump(work, render)
            LAB.corpus, LAB.stats, LAB.evalr = c, st, ev
            if note:
                LAB.calib_note = note
            i = int(feat or 0)
            if not 0 <= i < sae.cfg.d_sae or float(st["density"][i]) == 0:
                alive = torch.nonzero(st["density"] > 0).flatten()
                i = int(alive[0]) if alive.numel() else 0
            release_process_ram()
            yield [_status(), _overview_html(), _feature_card(i), gr.update(value=i), _telem("SAE evaluated")]

        @guard
        def on_feature(feat, pick):
            i = _resolve_feature(feat, pick)
            return _feature_card(i), gr.update(value=i)

        @guard
        def on_pick(raw):
            try:
                ev = json.loads(raw or "{}")
            except Exception:
                return gr.update(), gr.update()
            kind, idx = ev.get("kind"), ev.get("index")
            if idx is None:
                return gr.update(), gr.update()
            if LAB.sae is None or not 0 <= int(idx) < LAB.sae.cfg.d_sae:
                return gr.update(), gr.update()
            lay = ev.get("layer")
            if lay is not None and int(lay) != int(LAB.sae.cfg.hook_layer):
                tpl = SC.layer_ids(LAB.sae)
                sid = tpl[0].format(L=int(lay)) if tpl else f"layer {lay}"
                return (empty_html("FEATURE", f"Feature #{idx} belongs to layer {lay}: load SAE ID `{sid}` to open its "
                                              f"dashboard or steer with it."), gr.update(value=int(idx)))
            return _feature_card(int(idx)), gr.update(value=int(idx))

        @guard
        def on_explain(feat, key, model):
            if not (key or "").strip():
                raise gr.Error("Enter an OpenRouter API key.")
            if LAB.corpus is None:
                raise gr.Error("Collect activations first.")
            i = _resolve_feature(feat, "by index")
            EXPLANATIONS[(_sae_key(), i)] = _openrouter(key.strip(), (model or "").strip(), _bills_prompt(i))
            return _feature_card(i)

        @guard
        def on_probe(text, feat):
            sae = _need_sae()
            b = _bundle()
            _check_width(b.model, sae)
            r = ops.probe_text(b.model, b.tokenizer, sae, text or "")
            f = r["f"]
            nrm = r["norm"]
            # same exclusions as the corpus statistics: position 0 (attention sink) and norm outliers (> 8× median)
            keep = nrm <= 8.0 * float(nrm.median())
            keep[0] = False
            if not bool(keep.any()):
                keep[:] = True
            i = int(feat or 0)
            sel = f[:, i] if 0 <= i < f.shape[1] else torch.zeros(f.shape[0])
            vm = float(sel.max()) if float(sel.max()) > 0 else 1.0
            spans = []
            for q, t in enumerate(r["tokens"]):
                v, ix = f[q].topk(min(5, f.shape[1]))
                tops = [(int(a), float(c)) for c, a in zip(v, ix) if float(c) > 0]
                tip = f"{t!r} · cos {float(r['cos_tok'][q]):.2f} · " + ", ".join(f"#{a} {c:.2f}" for a, c in tops)
                a = max(0.0, min(1.0, float(sel[q]) / vm))
                bg = f"rgba(62,207,224,{0.06 + 0.74 * a:.3f})" if float(sel[q]) > 0 else "transparent"
                send = f' data-nx-target="{PICK_ID}" data-nx-send=\'{{"kind":"feature","index":{tops[0][0]}}}\'' if tops else ""
                ex = "" if bool(keep[q]) else ' style="outline:1px dashed #6e6236"'
                if not bool(keep[q]):
                    tip += " · excluded from summary (sink / norm outlier)"
                spans.append(f'<span class="t"{ex}><span style="background:{bg}" title="{_html.escape(tip, quote=True)}"{send}>{_html.escape(t)}</span></span>')
            fk = f[keep]
            tot = fk.sum(0)
            top = torch.argsort(tot, descending=True)[:16]
            chips = "".join(_chip(int(j), f"{float(tot[j]):.1f}") for j in top if float(tot[j]) > 0)
            body = (f'<div class="nx-card"><h4>PROBE · colour = feature #{i}</h4>'
                    f'<div class="nx-kv"><span>tokens <b>{len(r["tokens"])}</b></span>'
                    f'<span>mean cos <b>{float(r["cos_tok"][keep].mean()):.3f}</b></span>'
                    f'<span>mean L0 <b>{float((fk > 0).float().sum(-1).mean()):.1f}</b></span>'
                    f'<span>excluded <b>{int((~keep).sum())}</b></span></div>'
                    f'<div class="nx-tokens">{"".join(spans)}</div><h4>STRONGEST FEATURES ON THIS TEXT</h4><div>{chips}</div></div>')
            return body

        @guard
        def on_atlas(src, n, knn, k):
            _bundle()
            return map_html(_atlas_payload(src, int(n), int(knn), int(k)))

        def _replace(item: Intervention, kinds: tuple) -> str:
            b = _bundle()
            STEER.items = [it for it in STEER.items if it.kind not in kinds and it.label != item.label] + [item]
            return STEER.attach(b.model)

        def _positions(pos, gen) -> str:
            pos = (pos or "all").strip() or "all"
            return pos if not gen or "generated" in pos or pos == "all" else f"{pos},generated"

        def _feature_item(sae, i, mode, alpha, pos):
            s = float(LAB.stats["max"][i]) if LAB.stats is not None and float(LAB.stats["max"][i]) > 0 else 1.0
            d = feature_direction(sae, i)
            c = sae.cfg
            if mode == "clamp":
                return Intervention(kind="clamp", layer=c.hook_layer, site=c.hook_site, feature=i, clamp=float(alpha) * s,
                                    alpha=float(alpha), positions=pos, label=f"SAE #{i} clamp"), s, d
            if mode == "ablate":
                return Intervention(kind="ablate", layer=c.hook_layer, site=c.hook_site, vector=d, alpha=1.0,
                                    positions=pos, label=f"SAE #{i} ablate"), s, d
            return Intervention(kind="add", layer=c.hook_layer, site=c.hook_site, vector=d * s, alpha=float(alpha),
                                positions=pos, label=f"SAE #{i} add (s={s:.3g})"), s, d

        def on_strength(mode, feat, alpha):
            if mode == "Custom" or LAB.sae is None:
                return gr.update()
            i = int(feat or 0)
            lookup = (LAB.compare or {}).get("lookup", {})
            # QwenScope: the feature's own rate gap, else the largest gap of the comparison
            gap = lookup.get((int(LAB.sae.cfg.hook_layer), i), max(lookup.values(), default=None))
            peak = LAB.stats is not None and float(LAB.stats["max"][i]) > 0
            return gr.update(value=max(-100.0, min(100.0, SC.strength(mode, gap, alpha, peak))))

        def _scope_ids(b, prompt, template, think):
            tok = b.tokenizer
            if template and getattr(tok, "chat_template", None):
                text = tok.apply_chat_template([{"role": "user", "content": prompt or ""}], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=bool(think))
                ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids
            else:
                ids = tok(prompt or "", return_tensors="pt").input_ids
            dev = next(b.model.parameters()).device
            return ids.to(dev), [tok.decode([t]) for t in ids[0].tolist()]

        @guard
        def on_scope_preview(prompt, template, think, pos, gen):
            b = _bundle()
            _, toks = _scope_ids(b, prompt, template, think)
            return SC.positions_preview_html(toks, _positions(pos, gen))

        _orig = {}

        @guard
        def on_scope_generate(prompt, template, think, n_tok, greedy, temp, feat, mode, alpha, pos, gen, norm):
            sae = _need_sae()
            b = _bundle()
            _check_width(b.model, sae)
            i = _resolve_feature(feat, "by index")
            spec = _positions(pos, gen)
            ids, toks = _scope_ids(b, prompt, template, think)
            gkw = dict(max_new=int(n_tok), greedy=bool(greedy), temperature=float(temp), top_p=0.95, top_k=50, rep=1.0)
            key = (b.repo_id, tuple(ids[0].tolist()), tuple(sorted(gkw.items())))
            if _orig.get("key") != key or not greedy:
                with STEER.lifted(b.model):
                    _orig.update(key=key, res=SC.generate_scored(b.model, b.tokenizer, ids, **gkw))
            item, _, _ = _feature_item(sae, i, mode, alpha, spec)
            item.norm_preserve = bool(norm)
            saved = list(STEER.items)
            STEER.sae = sae
            STEER.items = [item]
            STEER.attach(b.model)
            try:
                steered = SC.generate_scored(b.model, b.tokenizer, ids, **gkw)
            finally:
                STEER.items = saved
                STEER.attach(b.model) if saved else STEER.detach()
            head = SC.positions_preview_html(toks, spec)
            return (head + SC.prob_chips_html(_orig["res"], "ORIGINAL")
                    + SC.prob_chips_html(steered, f"STEERED · #{i} {mode} α={float(alpha):g} @ {spec}", steered=True))

        @guard
        def on_compare(a, b_, layers_spec, k, skip, common, prefix, tok, btok):
            sae = _need_sae()
            b = _bundle()
            _check_width(b.model, sae)
            nl = locate(b.model).n_layers
            L0 = int(sae.cfg.hook_layer)
            layers = SC.parse_layers(layers_spec, L0, nl)
            tpl = SC.layer_ids(sae)
            if layers != [L0] and tpl is None:
                raise gr.Error(f"The loaded SAE id `{sae.cfg.sae_id}` does not name its layer; comparing layer {L0} only.")

            def get(l):
                if l == L0:
                    return sae
                s2 = load_sae(sae.cfg.source, tpl[0].format(L=l), tok or btok or None)
                s2.eval()
                return s2
            res = SC.compare(b.model, b.tokenizer, layers, get, sae.cfg.hook_site, a or "", b_ or "", int(k),
                             bool(skip), bool(common), bool(prefix))
            LAB.compare = res
            release_process_ram()
            return SC.compare_html(res, PICK_ID)

        @guard
        def on_feature_steer(feat, mode, alpha, pos, norm, gen=False):
            sae = _need_sae()
            i = _resolve_feature(feat, "by index")
            item, s, d = _feature_item(sae, i, mode, alpha, _positions(pos, gen))
            item.norm_preserve = bool(norm)
            STEER.sae = sae
            msg = _replace(item, ())
            if mode == "add" and LAB.corpus is not None and math.isfinite(LAB.corpus.norm_cap):
                msg += f"\nadded ‖αsd‖ = {abs(float(alpha)) * s * float(d.norm()):.3g} vs median ‖h‖ = {LAB.corpus.norm_cap / 8:.3g} at this hook"
            return _status(msg)

        @guard
        def on_detach():
            return _status(STEER.clear())

        def on_recipe(label, layer_now):
            o = [gr.update()] * 21
            r = recipe_values(label, 0)
            if r is None:
                return o + [gr.update(value="")]
            b = ENGINE.current
            d_in = 0
            if b is not None and getattr(b, "model", None) is not None:
                try:
                    d_in = locate(b.model).d_model
                except Exception:
                    d_in = 0
            r = recipe_values(label, d_in)
            src = f"**{label}** — {r['src']}"
            if r.get("model"):
                src += f"  \nmodel `{r['model']}` · `{r.get('site', '')}.{r.get('layer', '')}` · corpus `{r.get('corpus', '')}`"
            if not d_in:
                src += "  \nload the model first to size d_sae from the recipe's expansion factor"
            up = gr.update
            vals = [up(value=r["arch"]), up(value=r["d_sae"]) if r["d_sae"] else up(), up(value=r["k"]), up(value=r["lam"]),
                    up(value=r["lr"]), up(value=r["batch"]), up(value=r["normalize"]), up(value=r["jump_mode"]),
                    up(value=r["bandwidth"]), up(value=r["theta0"]), up(value=r["pre_act"]), up(value=r["ste_in"]),
                    up(value=r["warmup"]), up(value=r["decay"]), up(value=r["s_warmup"]), up(value=r["k_anneal"]),
                    up(value=r["beta1"]), up(value="adam"), up(value=SAE_SCHEDULE),
                    up(value=r["layer"]) if "layer" in r else up(), up(value=r["site"]) if "site" in r else up()]
            return vals + [up(value=src)]

        @guard
        def on_train(src, layer, site, arch, d_sae, k, lam, lr, bs, epochs, norm, jump, bw_, theta0, preact, ste, aux_a,
                     warm, decay, swarm, kanneal, opt, beta1, sched, delta, init, seed, sweep, name,
                     corpus, n_docs, ctx, max_tok, tok, btok):
            b = _bundle()
            n_layers = locate(b.model).n_layers
            sae0 = LAB.sae
            meta_mode = src == DATA_SOURCES[2]
            stack_mode = src == DATA_SOURCES[1]
            if (meta_mode or stack_mode or init) and sae0 is None:
                raise gr.Error("Load or train an SAE first: this option is built from it.")
            if meta_mode or stack_mode:
                L, st_ = sae0.cfg.hook_layer, sae0.cfg.hook_site
            else:
                L = int(layer) if layer is not None and int(layer) >= 0 else n_layers // 2
                L = max(0, min(L, n_layers - 1))
                st_ = site
            sweep_by_k = arch in TOPK_FAMILY or (arch == "jumprelu" and jump in ("quadratic", "target"))
            try:
                sw = [float(v) for v in str(sweep or "").replace(";", ",").split(",") if v.strip()]
            except ValueError:
                raise gr.Error("Sweep Values: numbers separated by commas.")
            hist = {"fvu": [], "l0": [], "dead": []}
            keep = [gr.update()] * 3

            def chart(h, title):
                return line_svg([("FVU", h["fvu"], "#c9a227"), ("L0", h["l0"], "#3ecfe0"), ("dead", h["dead"], "#ff6b5e")],
                                title=title, width=560, height=160, xlabel="logged steps")

            def render(msg):
                return [_status(msg), chart(hist, "SAE TRAINING")] + keep

            # 1 · data
            if meta_mode:
                X = F.normalize(sae0.W_dec.detach().float(), dim=-1)
                held = None
                note = f"decoder rows of {sae0.cfg.source or 'the loaded SAE'} ({X.shape[0]:,} × {X.shape[1]})"
            else:
                def collect(progress):
                    c = LAB.corpus
                    if c is not None and c.site == st_ and c.layer == L and c.acts.shape[0] >= int(max_tok) * 0.9:
                        return c, ""
                    progress("streaming corpus …")
                    texts = ops.corpus_texts(corpus, int(n_docs), tok or btok or None)
                    return ops.collect_corpus(b.model, b.tokenizer, st_, L, texts, max_len=int(ctx),
                                              max_tokens=int(max_tok), progress=progress), corpus
                c, _ = yield from _pump(collect, render)
                g = torch.Generator().manual_seed(int(seed or 0))
                perm = torch.randperm(c.acts.shape[0], generator=g)
                nh = max(256, c.acts.shape[0] // 10)
                hold_idx, train_idx = perm[:nh], perm[nh:]
                X = c.acts[train_idx]
                held = c.acts[hold_idx]
                if stack_mode:
                    with torch.no_grad():
                        X = X - sae0.decode(sae0.encode(X)).float()
                        held = held - sae0.decode(sae0.encode(held)).float()
                note = f"{X.shape[0]:,} tokens of {corpus if len(str(corpus)) < 80 else 'pasted text'} at {st_}.{L}" + \
                       (" (residuals of the loaded SAE)" if stack_mode else "") + f"; {held.shape[0]:,} held out"
            meta_info = dict(site=st_, layer=L, model_name=b.repo_id, dataset=str(corpus)[:200], context_size=int(ctx))
            runs = sw or [None]
            front = []
            new = last = None
            for ri, val in enumerate(runs):
                kk = int(val) if (val is not None and sweep_by_k) else int(k)
                ll = float(val) if (val is not None and not sweep_by_k) else float(lam)
                tag_v = "" if val is None else (f"k{kk}" if sweep_by_k else f"l{ll:g}")
                # 2 · train
                for ev in train_sae(X, arch=arch, d_sae=int(d_sae), k=kk, sparsity=ll, lr=float(lr or 0), batch_tokens=int(bs),
                                    epochs=float(epochs), optimizer=opt, scheduler=sched, warmup=float(warm),
                                    # derived SAEs get their own init stream, so their atoms never start as copies of
                                    # the base SAE's (same seed ⇒ same first rows of the random dictionary)
                                    seed=int(seed or 0) + (7919 if (meta_mode or stack_mode) else 0),
                                    meta=meta_info, delta=float(delta), jump_mode=jump, bandwidth=float(bw_),
                                    theta0=float(theta0 or 0), decay=float(decay), sparsity_warmup=float(swarm),
                                    k_anneal=float(kanneal), normalize=norm, beta1=float(beta1), pre_act=float(preact or 0),
                                    ste_to_input=bool(ste), aux_alpha=float(aux_a),
                                    init_from=sae0 if (init and not (meta_mode or stack_mode)) else None):
                    last = ev
                    if ev.get("done"):
                        break
                    hist = ev["hist"]
                    run = f"run {ri + 1}/{len(runs)} {tag_v} · " if len(runs) > 1 else ""
                    yield [_status(f"{run}step {ev['step']}/{ev['steps']} · FVU {ev['fvu']:.3f} · L0 {ev['l0']:.1f} · "
                                   f"dead {ev['dead']:.1%} · lr {ev['lr']:.2e} · {ev['elapsed']:.0f}s · {ev['opt']}"),
                           chart(hist, "SAE TRAINING")] + keep
                new = last["sae"]
                if not meta_mode:
                    m_ = new.metrics(held)
                    front.append((tag_v or "run", float(m_["l0"]), float(m_["fve"]), new))
                if STOP.is_set():
                    break
            # 3 · install & evaluate (the last run of a sweep stays loaded; every run is saved)
            if meta_mode:
                LAB.meta = new
                with torch.no_grad():
                    LAB.meta_codes = new.encode(X)
                met = new.metrics(X)
                tag = "meta"
            else:
                active = StackedSAE(sae0, new) if stack_mode else new
                LAB.sae = active
                STEER.sae = active
                LAB.reset_measurements()
                LAB.meta = LAB.meta_codes = None
                LAB.corpus = c
                LAB.stats = ops.feature_stats(active, c.acts)
                met = active.metrics(c.acts[hold_idx])
                tag = "stack" if stack_mode else new.cfg.architecture
            LAB.trained = new if meta_mode else LAB.sae
            base_name = (name or "").strip() or f"{b.repo_id.split('/')[-1]}-{st_}{L}-{tag}-{new.cfg.d_sae}"
            out_dir = os.path.join(SAE_DIR, base_name)
            card = model_card(new, b.repo_id, {f"{'decoder-row' if meta_mode else 'held-out'} {k_}": v for k_, v in met.items()}, note)
            if stack_mode:
                shutil.rmtree(out_dir, ignore_errors=True)
                LAB.sae.save(out_dir)
                with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as f:
                    f.write(card)
            else:
                save_trained(new, out_dir, LAB.stats["density"] if (LAB.stats is not None and not meta_mode) else None, card)
                for tg, _l0, _fve, sae_r in front[:-1]:
                    save_trained(sae_r, f"{out_dir}-{tg}", None,
                                 model_card(sae_r, b.repo_id, {"held-out L0": _l0, "held-out fve": _fve}, note))
            LAB.trained_dir = out_dir
            zpath = shutil.make_archive(out_dir, "zip", out_dir)
            log_space("SAE", f"trained {tag} {new.cfg.d_sae} on {note} → {out_dir}")
            summary = (f"{'stopped' if last.get('stopped') else 'done'} · {last['step']} steps · {last['elapsed']:.0f}s · "
                       f"lr {last.get('lr', 0):.2e} · {'decoder-row' if meta_mode else 'held-out'} FVE {met['fve']:.3f} · "
                       f"L0 {met['l0']:.1f} · saved {out_dir}")
            view = chart(last["hist"], "SAE TRAINING")
            if len(front) > 1:
                rows = "".join(f'<tr><td>{_html.escape(t)}</td><td class="num">{l0:.1f}</td><td class="num">{fv:.3f}</td>'
                               f'<td>{_html.escape(os.path.basename(out_dir) + ("" if i == len(front) - 1 else "-" + t))}</td></tr>'
                               for i, (t, l0, fv, _) in enumerate(front))
                fr = sorted(front, key=lambda r: r[1])
                view += (line_svg([("held-out FVE", [r[2] for r in fr], "#3ecfe0")],
                                  title="SPARSITY–FIDELITY FRONTIER (runs ordered by L0)", width=560, height=130,
                                  xlabel="L0 " + " · ".join(f"{r[1]:.0f}" for r in fr), ylim=(0.0, 1.0))
                         + '<table class="nx-table"><tr><th>run</th><th>L0</th><th>FVE</th><th>folder</th></tr>' + rows + "</table>")
            yield [_status(summary), view, _overview_html(), zpath, _telem("SAE trained")]

        def on_sar_task(task):
            rows = SR.BEHAVIOURS.get(task)
            if not rows:
                return gr.update(), gr.update(), gr.update()
            p, t, f = rows[0]
            return gr.update(value=p), gr.update(value=t), gr.update(value=f)

        @guard
        def on_sar(task, prompt, target, foil, K, n_prompts, M, n_fit, p, seed, bos, rot):
            b, sae = _bundle(), _need_sae()
            K, M, n_fit = int(K), int(M), int(n_fit)
            need = 1 + K + K * (K - 1) // 2
            if n_fit < need or n_fit >= M:
                raise gr.Error(f"The pairwise fit for K = {K} needs ≥ {need} fitting coalitions and fewer than M = {M}.")
            rows = SR.BEHAVIOURS.get(task) if task != "custom" else None
            items = rows[: int(n_prompts)] if rows else [(prompt, target, foil)]
            # a custom prompt leads the task's prompts; one left over from another built-in behaviour is dropped
            stale = rows and prompt not in {r[0] for r in rows} and any(
                prompt == r[0] for rs in SR.BEHAVIOURS.values() for r in rs)
            if rows and items[0][0] != prompt and prompt.strip() and not stale:
                items = [(prompt, target, foil)] + [r for r in rows if r[0] != prompt][: int(n_prompts) - 1]

            def render(msg):
                return [_status(msg), gr.update()]

            def work(progress):
                runs = []
                for i, (pp, tt, ff) in enumerate(items):
                    progress(f"SAR · prompt {i + 1}/{len(items)} · {M} coalitions …")
                    runs.append(SR.run(b.model, b.tokenizer, sae, pp, tt, ff, K=K, M=M, n_fit=n_fit, p=float(p),
                                       seed=int(seed or 0), bos=bool(bos), rotate=bool(rot)))
                return runs

            try:
                runs = yield from _pump(work, render)
            except ValueError as e:
                raise gr.Error(str(e))
            sm = SR.summary(runs)
            r0 = runs[0]
            f = lambda k: "—" if not math.isfinite(sm[k]) else f"{sm[k]:.3f}"
            pm = lambda k: f"{f(k)} ± {sm[k + '_sd']:.3f}" if len(runs) > 1 and math.isfinite(sm[k]) else f(k)
            kv = [("SAR₁ (non-additive share)", pm("sar1")), ("SAR₂", pm("sar2")), ("Δ₂ = SAR₁ − SAR₂", f("delta2")),
                  ("ρ₂ (pairwise share)", f("rho2")), ("rank fidelity 1 → 2", f"{f('rank1')} → {f('rank2')}"),
                  ("sign error 1 → 2", f"{f('sign1')} → {f('sign2')}"), ("regret 1 → 2", f"{f('regret1')} → {f('regret2')}"),
                  ("rotation control SAR₁", f("rot_sar1")), ("affine control SAR₁", "—" if not math.isfinite(sm["affine_sar1"])
                                                             else f"{sm['affine_sar1']:.1e}")]
            K_ = len(r0["features"])
            lab = [f"#{i}" for i in r0["features"]]
            Th = np.abs(r0["interactions"])
            html = [f'<div class="nx-card"><h4>SAR · {_html.escape(task)} · {r0["site"]}.{r0["layer"]} · {len(runs)} prompt(s)</h4>',
                    _metric_grid(kv),
                    f'<div class="nx-kv"><span>prompt 1: <b>{_html.escape(r0["prompt"])}</b> → logit({_html.escape(r0["target"])}) − '
                    f'logit({_html.escape(r0["foil"])}) = <b>{r0["clean"]:.3f}</b> · replay {r0["g_full"]:.3f}</span></div>',
                    "<div>" + "".join(_chip(i, f"|δ| {n:.2f}") for i, n in zip(r0["features"], r0["norms"])) + "</div>",
                    heat_svg([[float(Th[i, j]) for j in range(K_)] for i in range(K_)], lab, lab,
                             title="PAIRWISE INTERACTIONS |θᵢⱼ| (prompt 1)", col=(255, 107, 94))]
            if r0["strongest"]:
                a_, b_, v_ = r0["strongest"]
                html.append(f'<div class="nx-kv"><span>strongest interacting pair: <b>#{a_} × #{b_}</b> (θ = {v_:+.3f}); '
                            f'steering several of these features together is predicted by the pairwise model, not by summing '
                            f'single-feature effects</span></div>')
            html.append("</div>")
            log_space("SAE", f"SAR {task} · SAR1 {sm['sar1']:.3f} · rho2 {sm['rho2']:.2f}")
            yield [_status(f"SAR₁ {f('sar1')} · ρ₂ {f('rho2')} · rotation {f('rot_sar1')}"), "".join(html)]

        @guard
        def on_push(repo, private, tok, btok):
            if not LAB.trained_dir or not os.path.isdir(LAB.trained_dir):
                raise gr.Error("Train an SAE first.")
            token = tok or btok
            if not token:
                raise gr.Error("A write token is needed (HF Token field).")
            r = (repo or "").strip() or os.path.basename(LAB.trained_dir)
            url = push_folder(LAB.trained_dir, r, token, private=bool(private), message="Upload SAE trained in Small LM Bistro")
            return _status(f"pushed → {url}")

        S.preset.change(on_preset, S.preset, [S.repo, S.sae_id, S.base], queue=False)
        S.list_btn.click(on_list, [S.repo, S.sae_id, S.token], [S.sae_id, S.status])
        S.load_base_btn.click(on_load_base, [S.base] + bw_load + [S.token],
                              [S.status, bw.model_status, telem_html_comp, bw.custom_repo])
        S.load_btn.click(on_load_sae, [S.repo, S.sae_id, S.base] + bw_load + [S.token],
                         [S.status, S.overview, bw.model_status, telem_html_comp, bw.custom_repo,
                          S.t_layer, S.t_site])
        S.eval_btn.click(on_eval, [S.corpus, S.n_docs, S.ctx_len, S.max_tok, S.splice_docs, S.feat, S.token, bw.hf_token],
                         [S.status, S.overview, S.card, S.feat, telem_html_comp])
        S.feat_btn.click(on_feature, [S.feat, S.pick], [S.card, S.feat])
        S.pick_box.change(on_pick, S.pick_box, [S.card, S.feat])
        S.interp_btn.click(on_explain, [S.feat, S.or_key, S.or_model], S.card)
        S.probe_btn.click(on_probe, [S.probe, S.feat], S.card)
        S.atlas_btn.click(on_atlas, [S.atlas_src, S.atlas_n, S.atlas_knn, S.atlas_k], S.view)
        S.f_steer_btn.click(on_feature_steer, [S.feat, S.f_mode, S.f_alpha, S.f_pos, S.f_norm, S.f_gen], S.status)
        S.f_strength.change(on_strength, [S.f_strength, S.feat, S.f_alpha], S.f_alpha, queue=False)
        S.sc_prev_btn.click(on_scope_preview, [S.sc_prompt, S.sc_template, S.sc_think, S.f_pos, S.f_gen], S.card)
        S.sc_gen_btn.click(on_scope_generate, [S.sc_prompt, S.sc_template, S.sc_think, S.sc_tokens, S.sc_greedy, S.sc_temp,
                                               S.feat, S.f_mode, S.f_alpha, S.f_pos, S.f_gen, S.f_norm], S.card)
        S.cmp_btn.click(on_compare, [S.cmp_a, S.cmp_b, S.cmp_layers, S.cmp_topk, S.cmp_skip, S.cmp_common, S.cmp_prefix,
                                     S.token, bw.hf_token], S.card)
        S.detach_btn.click(on_detach, [], S.status)
        S.t_recipe.change(on_recipe, [S.t_recipe, S.t_layer],
                          [S.t_arch, S.t_dsae, S.t_k, S.t_lam, S.t_lr, S.t_bs, S.t_norm, S.t_jump, S.t_bw, S.t_theta,
                           S.t_preact, S.t_ste, S.t_warm, S.t_decay, S.t_swarm, S.t_kanneal, S.t_beta1, S.t_opt, S.t_sched,
                           S.t_layer, S.t_site, S.t_src], queue=False)
        S.t_btn.click(on_train, [S.t_data, S.t_layer, S.t_site, S.t_arch, S.t_dsae, S.t_k, S.t_lam, S.t_lr, S.t_bs,
                                 S.t_epochs, S.t_norm, S.t_jump, S.t_bw, S.t_theta, S.t_preact, S.t_ste, S.t_aux,
                                 S.t_warm, S.t_decay, S.t_swarm, S.t_kanneal, S.t_opt, S.t_beta1, S.t_sched, S.t_delta,
                                 S.t_init, S.t_seed, S.t_sweep, S.t_name,
                                 S.corpus, S.n_docs, S.ctx_len, S.max_tok, S.token, bw.hf_token],
                      [S.status, S.train_view, S.overview, S.zip, telem_html_comp])
        S.sar_task.change(on_sar_task, S.sar_task, [S.sar_prompt, S.sar_target, S.sar_foil], queue=False)
        S.sar_btn.click(on_sar, [S.sar_task, S.sar_prompt, S.sar_target, S.sar_foil, S.sar_k, S.sar_n, S.sar_m, S.sar_fit,
                                 S.sar_p, S.sar_seed, S.sar_bos, S.sar_rot], [S.status, S.card])
        S.t_stop.click(lambda: STOP.set(), None, None, queue=False)
        S.t_push.click(on_push, [S.t_repo, S.t_private, S.token, bw.hf_token], S.status)

        adv = AD.Advisor("sae")
        adv.watch(**{k: getattr(S, k) for k in (
            "t_arch", "t_jump", "t_bw", "t_theta", "t_lam", "t_preact", "t_ste", "t_swarm", "t_norm", "t_beta1", "t_lr",
            "t_dsae", "t_epochs", "t_bs", "max_tok", "sar_k", "sar_fit", "sar_m", "f_alpha", "f_mode", "f_norm")})
        AD.sae_rules(adv)
        adv.wire(S.adv_mode, S.adv_box)

    return S
