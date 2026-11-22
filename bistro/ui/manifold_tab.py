"""Tab: ◉ MANIFOLDS · ⁿd 𝛭⨀n∂℮ — concept manifolds of the live model: fit (1-D splines, 2-D thin-plate surfaces),
behaviour manifold and isometry, manifold vs linear steering with naturalness E_BC, SAE readings (restricted R²,
tuning curves, regime), unsupervised discovery in SAE features, and a layer scan (Bhalla et al. 2026; Wurgaft et al.
2026)."""
import html as _html
import json
import math
from types import SimpleNamespace

import gradio as gr
import torch

from ..engine import ENGINE
from ..interp import manifolds as MF
from ..interp import sae_ops as ops
from ..interp.hooks import SITES, locate
from ..interp.lab import LAB
from ..interp.steering import STEER, Intervention, t_sweep
from ..telemetry import log_space
from . import advisor as AD
from .common import ctl, guard, html_block, out, split, sub
from .sae_tab import _metric_grid, _pump, _telem
from .viz import empty_html, heat_svg, line_svg, map_html

PICK_ID = "nx-mf-pick"
FAMILY_CHOICES = list(MF.FAMILIES) + [MF.CUSTOM_VALUES, MF.CUSTOM_DATASET]
VIEWS = ["activation manifold · PCA", "activation manifold · geodesic MDS", "behaviour manifold · MDS",
         "receptive fields · SAE argmax", "discovered group · decoder-subspace projection"]
CUR: dict = {}     # family, rows, M (also LAB.manifold), Y, R (SAE reading), D (discovery), G, P (paths), scan
PAL_HEX = ["#3ecfe0", "#c9a227", "#ff6b5e", "#3fd07f", "#b48cff", "#ff9f43", "#e9e6dd", "#6fa8ff", "#f368e0", "#94917f"]


def _bundle():
    b = ENGINE.current
    if b is None or getattr(b, "model", None) is None:
        raise gr.Error("Load a model first (Load Model here, or the BISTRO tab).")
    if CUR.get("model_key") != ENGINE.current_key:
        CUR.clear()
        CUR["model_key"] = ENGINE.current_key
    return b


def _need_M():
    M = CUR.get("M")
    if M is None:
        raise gr.Error("Fit a manifold first.")
    return M


def _family(name, values, templates, topology, ds_spec, token):
    if name == MF.CUSTOM_VALUES:
        rows = MF.custom_rows(values, templates)
        fam = MF.Family("custom", "cyclic" if topology == "cyclic" else "sequential", lambda: rows)
    elif name == MF.CUSTOM_DATASET:
        rows = MF.dataset_rows(ds_spec, 600, token)
        fam = MF.Family("dataset", "continuous" if all("value" in r for r in rows) else "sequential", lambda: rows)
    else:
        fam = MF.FAMILIES[name]
        rows = fam.rows()
    if not rows:
        raise gr.Error("No prompts: give values (one per line) with templates containing {x}, or `label: prompt` lines.")
    return fam, rows


def _status(extra: str = "") -> str:
    b = ENGINE.current
    lines = [f"Model: {b.repo_id} · {locate(b.model).n_layers} layers" if b is not None and getattr(b, "model", None) is not None
             else "Model: none loaded"]
    M = CUR.get("M")
    if M is not None:
        lines.append(f"Manifold: {M['family']} · {M['site']}.{M['layer']} · {len(M['labels'])} labels · {M['n_prompts']} prompts")
    sae = LAB.sae
    if sae is not None:
        lines.append(f"SAE: {sae.cfg.architecture} {sae.cfg.d_sae} @ {sae.cfg.hook_site}.{sae.cfg.hook_layer}")
    lines.append(STEER.describe())
    if extra:
        lines.append(extra)
    return "\n".join(lines)


def _fmt(x, nd=3):
    return "—" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


# ── 3-D views ────────────────────────────────────────────────────────────────

def _show3(M, X):
    Y = (X - M["show_mu"]) @ M["show"]
    return torch.nn.functional.pad(Y, (0, max(0, 3 - Y.shape[1])))


def _g(j, L):
    return int(round(j * 9 / max(1, L - 1))) if L > 10 else j % 10


def _pca_payload(M):
    lab, labels, L = M["lab_idx"], M["labels"], len(M["labels"])
    Z = _show3(M, M["Z"])
    pts = [{"i": j, "xyz": [round(float(v), 4) for v in Z[j]], "g": _g(int(lab[j]), L), "n": 0.45, "r": 2.2,
            "t": labels[int(lab[j])], "info": M["prompts"][j][-140:]} for j in range(Z.shape[0])]
    C = _show3(M, M["C"])
    pts += [{"i": -1 - j, "xyz": [round(float(v), 4) for v in C[j]], "g": _g(j, L), "n": 1.0, "r": 5.0,
             "lab": l if L <= 30 or j % max(1, L // 24) == 0 else "", "t": f"centroid · {l}",
             "info": f"mean of {int((lab == j).sum())} prompts"} for j, l in enumerate(labels)]
    pay = {"key": "mf", "title": "ACTIVATION MANIFOLD", "unit": "prompts", "target": PICK_ID, "labels": True, "fit": "nodes",
           "points": pts, "axes": ["c1", "c2", "c3"],
           "legend": [{"t": l, "g": _g(j, L)} for j, l in enumerate(labels)][:24]}
    if M["topology"] == "grid2d":
        S = M["surface"]
        n1, n2, k = S.shape
        Sx = _show3(M, S.reshape(-1, k))
        pay.update(nodes=[{"k": q, "xyz": [round(float(v), 4) for v in Sx[q]]} for q in range(n1 * n2)], rows=n1, cols=n2,
                   subtitle=f"{M['site']}.{M['layer']} · PCA {M['k']} · thin-plate surface",
                   hint="Small points: prompts; large: centroids; lattice: the thin-plate spline surface.")
    else:
        cur = _show3(M, M["curve"])
        step = max(1, cur.shape[0] // 96)
        nodes = [{"k": q, "xyz": [round(float(v), 4) for v in cur[a]]} for q, a in enumerate(range(0, cur.shape[0], step))]
        if M["cyclic"]:
            nodes.append({"k": len(nodes), "xyz": nodes[0]["xyz"]})
        pay.update(nodes=nodes, subtitle=f"{M['site']}.{M['layer']} · PCA {M['k']} ({M['var_k']:.0%} var.) · "
                                         f"{'periodic' if M['cyclic'] else 'natural'} cubic spline",
                   hint="Small points: prompts (last token); large: centroids; gold path: the spline through them.")
    return pay


def _mds_payload(M, Y3, title, sub_):
    L = len(M["labels"])
    pts = [{"i": -1 - j, "xyz": [round(float(v), 4) for v in Y3[j]], "g": _g(j, L), "n": 1.0, "r": 5.0,
            "lab": l if L <= 30 or j % max(1, L // 24) == 0 else "", "t": l, "info": ""} for j, l in enumerate(M["labels"])]
    order = list(range(L)) + ([0] if M["cyclic"] else [])
    nodes = [{"k": q, "xyz": [round(float(v), 4) for v in Y3[j]]} for q, j in enumerate(order)] if M["topology"] != "grid2d" else []
    return {"key": "mds", "title": title, "subtitle": sub_, "points": pts, "nodes": nodes, "labels": True, "unit": "centroids",
            "axes": ["m1", "m2", "m3"], "hint": "Classical MDS of the geodesic distance matrix between centroids."}


def _rf_payload(M, R):
    if not R or not R["support"]:
        raise gr.Error("Read the manifold with an SAE first (SAE Reading).")
    Z = _show3(M, M["Z"])
    feats = sorted(set(R["argmax"]))
    pts = [{"i": j, "xyz": [round(float(v), 4) for v in Z[j]], "col": PAL_HEX[feats.index(f) % 10], "n": 0.7, "r": 3.0,
            "t": f"argmax #{f}", "info": f"{M['labels'][int(M['lab_idx'][j])]} · {M['prompts'][j][-100:]}"}
           for j, f in enumerate(R["argmax"])]
    return {"key": "rf", "title": "RECEPTIVE FIELDS", "subtitle": f"{len(feats)} atoms win somewhere · colour = strongest support atom",
            "points": pts, "unit": "prompts", "axes": ["c1", "c2", "c3"],
            "legend": [{"t": f"#{f}", "col": PAL_HEX[i % 10]} for i, f in enumerate(feats[:20])],
            "hint": "Each prompt coloured by the support atom with the largest code (Bhalla et al., receptive-field plots)."}


def _group_payload(G, feats, corpus):
    pts = []
    for q, r in enumerate(G["rows"].tolist()):
        d, p = int(corpus.doc[r]), int(corpus.pos[r])
        toks = corpus.doc_tokens[d]
        ctx = "".join(toks[max(0, p - 10):p]) + "[" + toks[p] + "]"
        f = feats[int(G["argmax"][q])]
        pts.append({"i": q, "xyz": [round(float(v), 4) for v in G["xyz"][q]], "col": PAL_HEX[int(G["argmax"][q]) % 10],
                    "n": 0.6, "r": 2.4, "t": f"#{f} · {toks[p]!r}", "info": ctx[-120:]})
    return {"key": "grp", "title": "DISCOVERED GROUP", "points": pts, "unit": "tokens", "axes": ["g1", "g2", "g3"],
            "subtitle": f"{len(feats)} atoms · tokens where any fires, projected on their decoder span · "
                        f"top-3 PCs {sum(G['ev'][:3]):.0%}",
            "legend": [{"t": f"#{f}", "col": PAL_HEX[i % 10]} for i, f in enumerate(feats[:20])],
            "hint": "Hover a token for its context; colour = the group atom with the largest code."}


# ── cards ────────────────────────────────────────────────────────────────────

def _fit_card(M) -> str:
    kv = [("labels", str(len(M["labels"]))), ("prompts", str(M["n_prompts"])), ("hook", f"{M['site']}.{M['layer']}"),
          ("PCA dims", f"{M['k']} · {M['var_k']:.0%}"), ("centroid dims (90 %)", str(M["dim90"])),
          ("participation ratio", f"{M['pr']:.2f}"), ("linear readout R²", _fmt(M["decode_r2"]))]
    if M.get("order_agreement") is not None:
        kv.append(("angular order agreement", f"{M['order_agreement']:.0%}"))
    ev = " · ".join(f"{e:.0%}" for e in M["centroid_ev"][:5])
    html = [f'<div class="nx-card"><h4>MANIFOLD · {_html.escape(M["family"])}</h4>{_metric_grid(kv)}',
            f'<div class="nx-kv"><span>centroid variance by direction: <b>{ev}</b></span>'
            f'<span>{"answer-token reading (suffix appended)" if M.get("use_suffix") else "concept-token reading"}</span></div>']
    order = " → ".join(M["label_order"][:40]) + (" → ↺" if M["cyclic"] else "")
    html.append(f'<div class="nx-kv"><span>path: <b>{_html.escape(order)}</b></span></div></div>')
    return "".join(html)


def _beh_card(Y) -> str:
    kv = [("isometry r · geodesic", _fmt(Y["r_geo"])), ("r · chords", _fmt(Y["r_lin"])),
          ("mass outside concepts", f"{Y['other']:.0%}"), ("distribution", "conditional on concepts" if Y["conditional"] else "full (+ other)")]
    if Y["acc"] is not None:
        kv.append(("centroid top concept = label", f"{Y['acc']:.0%}"))
    tg = Y["targets"] + ([] if Y["conditional"] else ["other"])
    B = Y["B"]
    rows = [[float(x) for x in B[j]] for j in range(B.shape[0])]
    note = f'<div class="nx-kv"><span>{_html.escape(Y["note"])}</span></div>' if Y["note"] else ""
    return (f'<div class="nx-card"><h4>BEHAVIOUR MANIFOLD · ISOMETRY</h4>{_metric_grid(kv)}{note}'
            + heat_svg(rows, CUR["M"]["labels"], tg, title="MEAN OUTPUT DISTRIBUTION PER LABEL (rows) OVER CONCEPT TOKENS")
            + "</div>")


def _paths_card(P, Y, a, b) -> str:
    M = CUR["M"]
    tg = Y["targets"]
    kv = [("E_BC · manifold", _fmt(P["manifold"]["E"])), ("E_BC · linear", _fmt(P["linear"]["E"])),
          ("linear / manifold", _fmt(P["ratio"], 2)), ("waypoints", str(len(P["ts"]))), ("base prompts", str(len(P["base"])))]
    html = [f'<div class="nx-card"><h4>STEERING GEOMETRY · {_html.escape(M["labels"][a])} → {_html.escape(M["labels"][b])}</h4>',
            _metric_grid(kv)]
    # outputs that barely move along either path mean the layer does not carry the computed concept (Wurgaft §4)
    move = max(float(MF.bhattacharyya(P[k]["P"], P[k]["P"][:1]).max()) for k in ("manifold", "linear"))
    if move < 0.01:
        acc, chance = Y.get("acc"), 1 / max(1, len(M["labels"]))
        why = f"readout R² {M['decode_r2']:.2f}" + (f"; centroid top concept = label {acc:.0%} vs chance {chance:.0%}"
                                                    if isinstance(acc, float) else "")
        html.append(f'<div class="nx-advice">Outputs barely move along either path (max D_BC from t = 0: {move:.4f}), so '
                    f'this layer does not drive the answer ({_html.escape(why)}). Steering only works where the model '
                    'computes the concept: try a later layer (Layer Scan), or a family the model solves.</div>')
    for kind in ("manifold", "linear"):
        T = P[kind]["P"]
        rows = [[float(T[i, j]) for i in range(T.shape[0])] for j in range(T.shape[1])]
        labs = tg + ([] if Y["conditional"] else ["other"])
        html.append(heat_svg(rows, labs, [f"{t:.2f}" for t in P["ts"]], title=f"{kind.upper()} PATH · OUTPUT MASS (rows) ALONG t"))
    html.append(line_svg([("D_BC manifold", P["manifold"]["dbc"].tolist(), "#3ecfe0"),
                          ("D_BC linear", P["linear"]["dbc"].tolist(), "#ff6b5e"),
                          ("other · manifold", P["manifold"]["other"].tolist(), "#3fd07f"),
                          ("other · linear", P["linear"]["other"].tolist(), "#c9a227")],
                         title="DISTANCE TO THE BEHAVIOUR MANIFOLD AND MASS OUTSIDE CONCEPTS ALONG t", width=540, height=150,
                         xlabel="t = 0 … 1"))
    html.append("</div>")
    return "".join(html)


def _sae_card(R) -> str:
    rr = R["rr"]
    K = len(rr["geo"])
    kv = [("regime", R["regime"]), ("support atoms", str(len(R["support"]))), ("template atoms (≥ 90 %)", str(len(R["shared"]))),
          ("k_M (centroid dims)", str(R["kM"])), ("signed cohesion ρ", _fmt(R["rho"])),
          ("receptive-field spread", _fmt(R["spread"], 2)), ("elbow (atoms)", str(rr["elbow"])),
          ("readout R² · support subspace", _fmt(R["proj_r2"]))]
    html = [f'<div class="nx-card"><h4>SAE READING · CAPTURE · SHATTERING · DILUTION</h4>{_metric_grid(kv)}',
            line_svg([("SAE geometric", rr["geo"], "#c9a227"), ("SAE statistical", rr["stat"], "#ff9f43"),
                      ("PCA", rr["pca"], "#3ecfe0"), ("random orth.", rr["rand_orth"], "#94917f"),
                      ("random overc.", rr["rand_over"], "#6fa8ff")],
                     title="RESTRICTED R² · MANIFOLD VARIANCE CAPTURED BY k DIRECTIONS", width=540, height=160,
                     xlabel=f"k = 1 … {K}", ylim=(0.0, 1.0))]
    if R["tuning_f"]:
        M = CUR["M"]
        rows = [[float(x) for x in r] for r in R["tuning"]]
        html.append(heat_svg(rows, [f"#{f}" for f in R["tuning_f"]], M["labels"],
                             title=f"TUNING CURVES · TOP ATOMS (statistical greedy) · σ = {R['sigma']:g} · sorted by peak",
                             col=(62, 207, 224)))
        chips = "".join(f'<span class="nx-chip">#{f}</span>' for f in R["tuning_f"])
        html.append(f'<div class="nx-chips">{chips}</div>')
    html.append("</div>")
    return "".join(html)


def _disc_card(D, corpus) -> str:
    html = [f'<div class="nx-card"><h4>DISCOVERED ATOM GROUPS · {_html.escape(D["metric"])}</h4>',
            _metric_grid([("candidate atoms", str(D["n_feats"])), ("groups", str(len(D["groups"]))),
                          ("modularity", _fmt(D["modularity"]))]),
            '<table class="nx-table"><tr><th>#</th><th>atoms</th><th>tokens</th><th>dims (90 %)</th><th>gap λ₁/λ₂</th>'
            '<th>cohesion</th><th>top tokens</th></tr>']
    sae = LAB.sae
    for gi, g in enumerate(D["groups"]):
        top = ""
        if corpus is not None and sae is not None:
            z = CUR["codes"][:, g["features"]].sum(1)
            idx = z.topk(min(6, int((z > 0).sum()) or 1)).indices.tolist()
            top = " · ".join(_html.escape(corpus.doc_tokens[int(corpus.doc[r])][int(corpus.pos[r])].strip() or "␣") for r in idx)
        send = f'data-nx-target="{PICK_ID}" data-nx-send=\'{{"kind":"group","index":{gi}}}\''
        html.append(f'<tr class="nx-click" {send}><td class="num">{gi}</td><td class="num">{len(g["features"])}</td>'
                    f'<td class="num">{g["tokens"]}</td><td class="num">{g["dim"]}</td><td class="num">{g["gap"]:.2f}</td>'
                    f'<td class="num">{g["cohesion"]:.3f}</td><td>{top}</td></tr>')
    html.append('</table><div class="nx-kv"><span>click a row to map that group</span></div></div>')
    return "".join(html)


def _scan_card(S) -> str:
    ser = [("readout R²", S["decode"], "#3ecfe0"), ("centroid var. in 3 dims", S["planar"], "#c9a227")]
    if S["iso"]:
        ser.append(("isometry r", S["iso"], "#3fd07f"))
    best = S["layers"][max(range(len(S["decode"])), key=lambda i: S["decode"][i] if math.isfinite(S["decode"][i]) else -9)]
    return (f'<div class="nx-card"><h4>LAYER SCAN · {len(S["layers"])} LAYERS</h4>'
            + _metric_grid([("best readout layer", str(best)), ("layers", f"{S['layers'][0]}…{S['layers'][-1]}")])
            + line_svg(ser, title="CONCEPT GEOMETRY BY LAYER", width=540, height=160,
                       xlabel=f"layer {S['layers'][0]} … {S['layers'][-1]}", ylim=(0.0, 1.0)) + "</div>")


def _layers_spec(spec: str, n: int) -> list[int]:
    """`all` (≤ 17 evenly spaced layers), `4,8,12`, `0-23`, `0-23:2`."""
    spec = (spec or "").strip().lower()
    if spec in ("", "all"):
        out = list(range(0, n, max(1, n // 16)))
        return out + ([n - 1] if out[-1] != n - 1 else [])
    out = []
    for part in spec.replace(" ", "").split(","):
        if not part:
            continue
        rng, _, st = part.partition(":")
        if "-" in rng:
            a, b = rng.split("-", 1)
            out += list(range(int(a or 0), int(b or n - 1) + 1, max(1, int(st or 1))))
        else:
            out.append(int(rng))
    return sorted({max(0, min(n - 1, x)) for x in out})


# ── tab ──────────────────────────────────────────────────────────────────────

def build_manifold_tab(telem_html_comp: gr.HTML, bw: SimpleNamespace) -> SimpleNamespace:
    S = SimpleNamespace()
    with gr.Tab("◉ MANIFOLDS · ⁿd 𝛭⨀n∂℮"):
        S.adv_mode, S.adv_box = AD.bar()
        with split():
            with ctl():
                sub("concept family & model")
                with gr.Row():
                    S.base = gr.Textbox(label="Model Repo (Manifolds Tab)", placeholder="blank = the model loaded in BISTRO",
                                        lines=1, scale=3)
                    S.load_btn = gr.Button("Load Model", variant="secondary", scale=1, min_width=90)
                S.family = gr.Dropdown(FAMILY_CHOICES, value=FAMILY_CHOICES[0], label="Concept Family")
                with gr.Accordion("Custom Concepts", open=False):
                    S.values = gr.Textbox(label="Concept Values", lines=4,
                                          placeholder="one value per line (or `label: prompt` lines without templates)")
                    S.templates = gr.Textbox(label="Prompt Templates", lines=2,
                                             placeholder="one per line, {x} marks the value (\\n = newline)")
                    S.topology = gr.Dropdown(["cyclic", "sequential"], value="sequential", label="Custom Topology")
                    S.ds_spec = gr.Textbox(label="Dataset Spec", lines=1,
                                           placeholder="repo:text_column:value_column (value #tokens = sentence length)")
                with gr.Row():
                    S.layer = gr.Number(value=-1, precision=0, label="Manifold Layer")
                    S.site = gr.Dropdown(list(SITES[:4]), value="resid_post", label="Manifold Site")
                with gr.Row():
                    S.k_pca = gr.Slider(3, 64, value=64, step=1, label="PCA Dimensions")
                    S.bins = gr.Slider(5, 20, value=10, step=1, label="Value Bins")
                with gr.Row():
                    S.suffix = gr.Checkbox(value=True, label="Answer-Token Reading")
                    S.max_rows = gr.Slider(48, 900, value=420, step=12, label="Max Prompts")
                S.fit_btn = gr.Button("Fit Manifold", variant="primary")
                S.status = gr.Textbox(label="Model · Manifold · Steering", value=_status(), lines=4, interactive=False,
                                      elem_classes=["nx-status"])

                with gr.Accordion("Behaviour Manifold & Isometry", open=True):
                    S.dist_mode = gr.Dropdown(["auto", "full softmax (+ other)", "conditional on concepts"], value="auto",
                                              label="Output Distribution")
                    S.beh_btn = gr.Button("Fit Behaviour Manifold", variant="secondary")

                with gr.Accordion("Steer Along the Manifold", open=True):
                    with gr.Row():
                        S.from_l = gr.Dropdown([], label="From Label", allow_custom_value=True)
                        S.to_l = gr.Dropdown([], label="To Label", allow_custom_value=True)
                    with gr.Row():
                        S.n_way = gr.Slider(5, 50, value=11, step=1, label="Waypoints")
                        S.n_base = gr.Slider(1, 16, value=6, step=1, label="Base Prompts")
                    S.cmp_btn = gr.Button("Compare Manifold vs Linear Paths", variant="primary")
                    with gr.Row():
                        S.kind = gr.Dropdown(["manifold", "linear"], value="manifold", label="Steering Path")
                        S.t = gr.Slider(0.0, 1.0, value=0.5, step=0.01, label="Path Position t")
                    with gr.Row():
                        S.alpha = gr.Slider(0.0, 2.0, value=1.0, step=0.05, label="Path Strength α")
                        S.pos = gr.Dropdown(["last", "all", "generated", "prompt"], value="last", label="Path Positions")
                    S.prompt = gr.Textbox(label="Preview Prompt", lines=1, placeholder="blank = a prompt of the family")
                    with gr.Row():
                        S.steps = gr.Slider(3, 15, value=7, step=1, label="Preview Steps")
                        S.ntok = gr.Slider(1, 48, value=6, step=1, label="Preview Tokens")
                    with gr.Row():
                        S.prev_btn = gr.Button("Preview Along Path", variant="secondary")
                        S.steer_btn = gr.Button("Steer Chat Along Path", variant="primary")
                    S.detach_btn = gr.Button("Detach All Steering", variant="secondary")

                with gr.Accordion("SAE Reading", open=False):
                    with gr.Row():
                        S.n_tune = gr.Slider(4, 48, value=16, step=1, label="Tuning Atoms")
                        S.max_k = gr.Slider(8, 64, value=32, step=1, label="Max Directions k")
                    S.sae_btn = gr.Button("Read Manifold with Loaded SAE", variant="secondary")

                with gr.Accordion("Discover Manifolds in SAE Atoms", open=False):
                    with gr.Row():
                        S.n_feats = gr.Slider(48, 512, value=192, step=16, label="Candidate Atoms")
                        S.metric = gr.Dropdown(["co-activation", "Ising PLM"], value="co-activation", label="Grouping Metric")
                    S.disc_btn = gr.Button("Discover Groups", variant="secondary")

                with gr.Accordion("Layer Scan", open=False):
                    S.layers = gr.Textbox(label="Layers", value="all", lines=1, placeholder="all · 4,8,12 · 0-23:2")
                    S.scan_btn = gr.Button("Scan Layers", variant="secondary")

            with out():
                S.view_sel = gr.Dropdown(VIEWS, value=VIEWS[0], label="Map View")
                S.view = html_block(empty_html("CONCEPT MANIFOLD", "Pick a concept family and fit; the manifold renders here."))
                S.card = html_block("")
                S.aux = html_block("")
                S.pick_box = gr.Textbox(elem_id=PICK_ID, elem_classes=["nx-hidden"], show_label=False, container=False)

        bw_load = [bw.model_choice, bw.dtype_choice, bw.quant_choice, bw.load_mode, bw.attn_impl,
                   bw.rope_mode, bw.rope_factor, bw.trust_remote, bw.hf_token, bw.auto_prune]

        @guard
        def on_load(base, mc, dt, qt, lm, ai, rm, rf, trc, btok, prune):
            base = (base or "").strip()
            if not base:
                raise gr.Error("Give a model repo (or load one in BISTRO).")
            b = ENGINE.load(model_choice=mc, custom_repo=base, dtype_choice=dt, quant_choice=qt, load_mode=lm, attn_impl=ai,
                            rope_mode=rm, rope_factor=rf, trust_remote_code=trc, gguf_file="", hf_token=btok,
                            auto_prune_disk=prune)
            _bundle()
            return _status(), b.summary(), _telem("Ready (manifolds)")

        def _view(sel):
            M = CUR.get("M")
            if sel == VIEWS[1] and M is not None:
                return map_html(_mds_payload(M, MF._mds3(M["Dg"]), "ACTIVATION MANIFOLD · GEODESIC MDS",
                                             "classical MDS of geodesic distances on M_h"), search=False)
            if sel == VIEWS[2]:
                Y = CUR.get("Y")
                if Y is None:
                    raise gr.Error("Fit the behaviour manifold first.")
                return map_html(_mds_payload(M, Y["mds"], "BEHAVIOUR MANIFOLD · MDS",
                                             "Hellinger geodesics on M_y (output distributions)"), search=False)
            if sel == VIEWS[3]:
                return map_html(_rf_payload(M, CUR.get("R")), search=False)
            if sel == VIEWS[4]:
                G = CUR.get("G")
                if G is None:
                    raise gr.Error("Discover groups and click one first.")
                return map_html(_group_payload(G, CUR["G_feats"], LAB.corpus), search=True)
            if M is None:
                return empty_html("CONCEPT MANIFOLD", "Fit a manifold first.")
            return map_html(_pca_payload(M), search=False)

        @guard
        def on_view(sel):
            return _view(sel)

        @guard
        def on_fit(name, values, templates, topology, ds_spec, layer, site, k_pca, bins, suffix, max_rows, btok):
            b = _bundle()
            fam, rows = _family(name, values, templates, topology, ds_spec, btok)
            sites = locate(b.model)
            n = sites.n_layers
            sae = LAB.sae
            if layer is not None and int(layer) >= 0:
                L = int(layer)
            elif sae is not None and sae.cfg.d_in == sites.d_model:      # −1: the loaded SAE's hook, so it can read it
                L, site = sae.cfg.hook_layer, sae.cfg.hook_site if sae.cfg.hook_site in SITES[:4] else site
            else:
                L = int(round(0.7 * (n - 1)))
            L = max(0, min(L, n - 1))

            def render(msg):
                return [_status(msg)] + [gr.update()] * 6

            M = yield from _pump(lambda pr: MF.fit(b.model, b.tokenizer, fam, rows, L, site, int(k_pca), int(bins),
                                                   bool(suffix), int(max_rows), progress=pr), render)
            CUR.update(fam=fam, rows=rows, M=M, Y=None, R=None, P=None)
            LAB.manifold = M
            labs = M["labels"]
            log_space("MANIFOLD", f"fit {fam.label} · {site}.{L} · {len(labs)} labels · readout R² {M['decode_r2']:.3f}")
            yield [_status(), map_html(_pca_payload(M), search=False), _fit_card(M), "",
                   gr.update(choices=labs, value=labs[0]), gr.update(choices=labs, value=labs[len(labs) // 2]),
                   gr.update(value=VIEWS[0])]

        def _dist_mode(mode):
            return None if mode == "auto" else mode.startswith("conditional")

        @guard
        def on_beh(mode):
            b, M = _bundle(), _need_M()

            def render(msg):
                return [_status(msg), gr.update()]

            Y = yield from _pump(lambda pr: MF.behaviour(b.model, b.tokenizer, M, CUR["fam"], _dist_mode(mode), progress=pr),
                                 render)
            CUR["Y"] = Y
            log_space("MANIFOLD", f"behaviour · isometry r {Y['r_geo']:.3f} (chords {Y['r_lin']:.3f})")
            yield [_status(f"isometry r = {Y['r_geo']:.3f} geodesic vs {Y['r_lin']:.3f} chords"), _beh_card(Y)]

        def _ab(fl, tl):
            M = _need_M()
            if fl not in M["labels"] or tl not in M["labels"]:
                raise gr.Error("Pick From / To labels of the fitted manifold.")
            a, c = M["labels"].index(fl), M["labels"].index(tl)
            if a == c:
                raise gr.Error("From and To labels must differ.")
            return a, c

        @guard
        def on_compare(fl, tl, n_way, n_base, mode):
            b, M = _bundle(), _need_M()
            a, c = _ab(fl, tl)

            def render(msg):
                return [_status(msg), gr.update()]

            if CUR.get("Y") is None:
                CUR["Y"] = yield from _pump(lambda pr: MF.behaviour(b.model, b.tokenizer, M, CUR["fam"], _dist_mode(mode),
                                                                    progress=pr), render)
            Y = CUR["Y"]
            P = yield from _pump(lambda pr: MF.compare_paths(b.model, b.tokenizer, M, Y, a, c, int(n_way), int(n_base),
                                                             progress=pr), render)
            CUR["P"] = P
            log_space("MANIFOLD", f"paths {fl}→{tl} · E_BC manifold {P['manifold']['E']:.3f} vs linear {P['linear']['E']:.3f}")
            yield [_status(f"E_BC linear / manifold = {P['ratio']:.2f}"), _paths_card(P, Y, a, c)]

        def _item(kind, fl, tl, t, alpha, pos):
            M = _need_M()
            a, c = _ab(fl, tl)
            if kind == "linear":
                H, lab = M["H"], M["lab_idx"]
                return Intervention(kind="linear_path", layer=M["layer"], site=M["site"],
                                    path=torch.stack([H[lab == a].mean(0), H[lab == c].mean(0)]), alpha=float(alpha),
                                    t=float(t), positions=pos, label=f"linear {fl}→{tl}")
            path = torch.stack([MF.manifold_point(M, a, c, float(s)) for s in torch.linspace(0, 1, 64).tolist()])
            return Intervention(kind="manifold", layer=M["layer"], site=M["site"], path=path, basis=M["V"], mu=M["mu"],
                                alpha=float(alpha), t=float(t), positions=pos, label=f"manifold {fl}→{tl}")

        @guard
        def on_preview(kind, fl, tl, alpha, pos, prompt, steps, ntok):
            b, M = _bundle(), _need_M()
            item = _item(kind, fl, tl, 0.0, alpha, pos)
            p = (prompt or "").replace("\\n", "\n") or M["prompts"][len(M["prompts"]) // 2]
            rows = t_sweep(b.model, b.tokenizer, p, item, torch.linspace(0, 1, int(steps)).tolist(), int(ntok))
            html = [f'<div class="nx-card"><h4>PATH PREVIEW · {_html.escape(item.label)} · α={float(alpha):g}</h4>',
                    f'<div class="nx-kv"><span>prompt: <b>{_html.escape(p[-160:])}</b></span></div>',
                    '<table class="nx-table"><tr><th>t</th><th>next-token top-5</th><th>greedy continuation</th></tr>']
            for r in rows:
                nxt = ", ".join(f"{_html.escape(repr(tk))} {q:.2f}" for tk, q in r["top"])
                html.append(f'<tr><td class="num">{r["t"]:.2f}</td><td>{nxt}</td><td>{_html.escape(r["text"])}</td></tr>')
            html.append(f'</table><div class="nx-kv"><span>unsteered: <b>{_html.escape(rows[0]["base"])}</b></span></div></div>')
            return "".join(html)

        @guard
        def on_steer(kind, fl, tl, t, alpha, pos):
            b = _bundle()
            item = _item(kind, fl, tl, t, alpha, pos)
            STEER.items = [it for it in STEER.items if it.kind not in ("manifold", "linear_path")] + [item]
            return _status(STEER.attach(b.model))

        @guard
        def on_detach():
            return _status(STEER.clear())

        @guard
        def on_sae(n_tune, max_k):
            _bundle()
            M = _need_M()
            sae = LAB.sae
            if sae is None:
                raise gr.Error("Load or train an SAE in the SAE tab first.")
            if sae.cfg.hook_site != M["site"] or sae.cfg.hook_layer != M["layer"] or sae.cfg.d_in != M["H"].shape[1]:
                raise gr.Error(f"The SAE reads {sae.cfg.hook_site}.{sae.cfg.hook_layer}; refit the manifold there "
                               f"(Manifold Layer {sae.cfg.hook_layer}, Site {sae.cfg.hook_site}).")
            cc = None
            if LAB.corpus is not None and LAB.corpus.site == M["site"] and LAB.corpus.layer == M["layer"]:
                cc = sae.encode(LAB.corpus.acts[:2048])
            R = MF.sae_reading(sae, M, int(n_tune), int(max_k), corpus_codes=cc)
            CUR["R"] = R
            log_space("MANIFOLD", f"SAE reading · {R['regime']} · support {len(R['support'])} · ρ {R['rho']}")
            return _status(f"regime: {R['regime']}"), _sae_card(R)

        @guard
        def on_discover(n_feats, metric):
            _bundle()
            sae = LAB.sae
            c = LAB.corpus
            if sae is None or c is None:
                raise gr.Error("Load an SAE and Collect Activations in the SAE tab first (discovery runs on that corpus).")
            codes = sae.encode(c.acts)
            CUR["codes"] = codes
            D = MF.discover(codes, int(n_feats), metric)
            CUR["D"] = D
            log_space("MANIFOLD", f"discovery · {len(D['groups'])} groups ({metric})")
            return _status(f"{len(D['groups'])} groups"), _disc_card(D, c)

        @guard
        def on_pick(raw):
            try:
                ev = json.loads(raw or "{}")
            except Exception:
                return gr.update(), gr.update()
            if ev.get("kind") == "group" and CUR.get("D") is not None and LAB.sae is not None and LAB.corpus is not None:
                gi = int(ev.get("index", 0))
                feats = CUR["D"]["groups"][gi]["features"]
                CUR["G"] = MF.group_projection(LAB.sae, LAB.corpus.acts, feats)
                CUR["G_feats"] = feats
                return map_html(_group_payload(CUR["G"], feats, LAB.corpus), search=True), gr.update(value=VIEWS[4])
            return gr.update(), gr.update()

        @guard
        def on_scan(spec, site, k_pca, bins, suffix, max_rows):
            b = _bundle()
            fam, rows = CUR.get("fam"), CUR.get("rows")
            if fam is None:
                raise gr.Error("Fit a manifold first (the scan reuses its family).")
            layers = _layers_spec(spec, locate(b.model).n_layers)

            def render(msg):
                return [_status(msg), gr.update()]

            Y = CUR.get("Y")
            Sx = yield from _pump(lambda pr: MF.layer_scan(b.model, b.tokenizer, fam, rows, site, int(bins), bool(suffix),
                                                           min(int(max_rows), 300), int(k_pca), layers, Y, progress=pr), render)
            CUR["scan"] = Sx
            yield [_status(f"scanned {len(layers)} layers"), _scan_card(Sx)]

        S.load_btn.click(on_load, [S.base] + bw_load, [S.status, bw.model_status, telem_html_comp])
        S.view_sel.change(on_view, S.view_sel, S.view)
        S.fit_btn.click(on_fit, [S.family, S.values, S.templates, S.topology, S.ds_spec, S.layer, S.site, S.k_pca, S.bins,
                                 S.suffix, S.max_rows, bw.hf_token],
                        [S.status, S.view, S.card, S.aux, S.from_l, S.to_l, S.view_sel])
        S.beh_btn.click(on_beh, [S.dist_mode], [S.status, S.aux])
        S.cmp_btn.click(on_compare, [S.from_l, S.to_l, S.n_way, S.n_base, S.dist_mode], [S.status, S.aux])
        S.prev_btn.click(on_preview, [S.kind, S.from_l, S.to_l, S.alpha, S.pos, S.prompt, S.steps, S.ntok], S.aux)
        S.steer_btn.click(on_steer, [S.kind, S.from_l, S.to_l, S.t, S.alpha, S.pos], S.status)
        S.detach_btn.click(on_detach, [], S.status)
        S.sae_btn.click(on_sae, [S.n_tune, S.max_k], [S.status, S.aux])
        S.disc_btn.click(on_discover, [S.n_feats, S.metric], [S.status, S.aux])
        S.pick_box.change(on_pick, S.pick_box, [S.view, S.view_sel])
        S.scan_btn.click(on_scan, [S.layers, S.site, S.k_pca, S.bins, S.suffix, S.max_rows], [S.status, S.aux])

        adv = AD.Advisor("manifolds")
        adv.watch(**{k: getattr(S, k) for k in ("family", "layer", "k_pca", "bins", "suffix", "max_rows", "dist_mode",
                                                 "n_way", "n_base")})
        AD.manifold_rules(adv)
        adv.wire(S.adv_mode, S.adv_box)
    return S
