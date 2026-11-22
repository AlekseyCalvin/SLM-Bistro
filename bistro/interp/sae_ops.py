"""SAE analysis on the live model.

- Corpus activations at the SAE's hook site (early-exit capture), feature statistics, explained variance.
  Position 0 (the attention sink, whose norm can be ~100× the median and dominate all variance) and norm outliers
  (> 8× the median) are excluded from statistics, training and splicing, as reference pipelines drop BOS tokens.
- Splice evaluation with SAELens `evals.py` definitions: special tokens are left unspliced (SAELens
  `exclude_special_tokens=True`), the zero-ablation baseline zeroes every position, and
      CE loss recovered = (CE_zero − CE_sae) / (CE_zero − CE_orig),   KL score = (KL_zero − KL_sae) / KL_zero.
- Feature cards in the sae_vis layout: activation density, max-activating contexts, decoder logit effects
  W_dec[i] · W_Uᵀ (final-norm gain folded in), and nearest decoder directions.
- Feature atlas: 3-D spectral embedding of the cosine k-NN graph of decoder rows (or of feature co-activation).
- Concept manifolds (Wurgaft et al. 2026, "Manifold steering", App. A.3): PCA to ≤ 64 dims, concept centroids,
  a natural (sequential) or periodic (cyclic, θ = atan2(PC2, PC1)) cubic spline through them; and SAE subspace
  capture by greedy decoder-atom selection (Bhalla et al. 2026, "Do SAEs capture concept manifolds?")."""
from __future__ import annotations

import html as _html
import math
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import torch.nn.functional as F

from .hooks import HookSet, add_edit_hook, capture, forward_quiet, locate, model_inputs, unembed_matrix, unwrap
from .sae import SAE

# ── corpus ───────────────────────────────────────────────────────────────────

CORPORA = {
    "wikitext": ("Salesforce/wikitext", "wikitext-103-raw-v1"),
    "tinystories": ("roneneldan/TinyStories", None),
    "fineweb": ("HuggingFaceFW/fineweb", "sample-10BT"),
    "fineweb-edu": ("HuggingFaceFW/fineweb-edu", "sample-10BT"),
    "pile-uncopyrighted": ("monology/pile-uncopyrighted", None),
}


def _row_text(row: dict[str, Any]) -> str:
    for k in ("text", "content", "story", "document", "body"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            return v
    msgs = row.get("messages") or row.get("conversations")
    if isinstance(msgs, list):
        return "\n".join(str(m.get("content") or m.get("value") or "") for m in msgs if isinstance(m, dict))
    return next((v for v in row.values() if isinstance(v, str) and len(v) > 20), "")


def corpus_texts(source: str = "wikitext", n_docs: int = 64, token: str | None = None, min_chars: int = 200) -> list[str]:
    """Documents from a named corpus, any Hub text dataset (streamed, nothing stored), or pasted text
    (blank-line separated)."""
    src = (source or "wikitext").strip()
    if "\n" in src or " " in src or len(src) > 120:
        docs = [d.strip() for d in src.split("\n\n") if d.strip()]
        return docs[: max(1, n_docs)] if docs else [src]
    from datasets import load_dataset

    name, cfg = CORPORA.get(src.lower(), (src, None))
    it = load_dataset(name, cfg, split="train", streaming=True, token=token) if cfg else \
        load_dataset(name, split="train", streaming=True, token=token)
    out: list[str] = []
    buf = ""
    for row in it:
        t = _row_text(row)
        if not t.strip():
            continue
        buf = f"{buf}\n{t}" if buf else t
        if len(buf) >= min_chars:      # WikiText rows are lines; merge them into paragraphs
            out.append(buf.strip())
            buf = ""
        if len(out) >= n_docs:
            break
    return out


def _tok_str(tok, i: int) -> str:
    s = tok.decode([int(i)])
    if "\ufffd" in s:  # a byte fragment of a multi-byte character: show the raw token instead
        try:
            s = str(tok.convert_ids_to_tokens(int(i)))
        except Exception:
            pass
    return s.replace("\n", "↵") if s else "∅"


@dataclass
class Corpus:
    acts: torch.Tensor                       # [N, d] float32, non-special tokens only
    doc: torch.Tensor                        # [N] document index
    pos: torch.Tensor                        # [N] position inside the document
    ids: torch.Tensor                        # [N] token id
    doc_tokens: list[list[str]]              # every position of every document (for context windows)
    doc_ids: list[list[int]]
    site: str
    layer: int
    texts: list[str] = field(default_factory=list)
    excluded: int = 0
    norm_cap: float = float("inf")


@torch.no_grad()
def collect_corpus(model, tok, site: str, layer: int, texts: list[str], max_len: int = 128, batch: int = 8,
                   max_tokens: int = 8192, progress: Callable[[str], None] | None = None, skip_first: bool = True,
                   outlier: float = 8.0) -> Corpus:
    special = set(int(i) for i in (getattr(tok, "all_special_ids", None) or []))
    A, D, P, I = [], [], [], []
    doc_tokens: list[list[str]] = []
    doc_ids: list[list[int]] = []
    n = 0
    L = max(0, min(int(layer), locate(model).n_layers - 1))
    for b0 in range(0, len(texts), batch):
        chunk = texts[b0: b0 + batch]
        got, ids, mask = capture(model, tok, chunk, [(site, L)], max_len=max_len)
        h = got[(site, L)].cpu()
        ids, mask = ids.cpu(), mask.cpu().bool()
        for j in range(ids.shape[0]):
            m = mask[j]
            row = ids[j][m].tolist()
            di = len(doc_ids)
            doc_ids.append(row)
            doc_tokens.append([_tok_str(tok, t) for t in row])
            keep = [p for p, t in enumerate(row) if t not in special and not (skip_first and p == 0)]
            if not keep:
                continue
            kp = torch.tensor(keep)
            A.append(h[j][m][kp])
            D.append(torch.full((len(keep),), di))
            P.append(kp)
            I.append(torch.tensor([row[p] for p in keep]))
            n += len(keep)
        if progress:
            progress(f"activations: {n:,} tokens from {len(doc_ids)} documents")
        if n >= max_tokens:
            break
    if not A:
        raise ValueError("No tokens collected (empty corpus?)")
    acts, dd, pp, ii = torch.cat(A), torch.cat(D), torch.cat(P), torch.cat(I)
    nrm = acts.norm(dim=-1)
    cap = float(nrm.median()) * float(outlier) if outlier and outlier > 0 else float("inf")
    ok = nrm <= cap
    excluded = int((~ok).sum()) + (len(doc_ids) if skip_first else 0)
    acts, dd, pp, ii = acts[ok][:max_tokens], dd[ok][:max_tokens], pp[ok][:max_tokens], ii[ok][:max_tokens]
    return Corpus(acts, dd, pp, ii, doc_tokens, doc_ids, site, L, texts, excluded=excluded, norm_cap=cap)


# ── statistics and metrics ───────────────────────────────────────────────────

@torch.no_grad()
def feature_stats(sae: SAE, acts: torch.Tensor, chunk: int = 1024, topk: int = 16) -> dict[str, Any]:
    """Density, max / mean activation per feature, per-token top codes, and reconstruction metrics over the corpus.
    FVE uses the dataset mean (SAELens `ExplainedVarianceCalculator`): 1 − Σ‖x − x̂‖² / Σ‖x − x̄‖²;
    `fve_centred` subtracts the mean error first (dictionary_learning `frac_variance_explained`):
    1 − Σ‖r − r̄‖² / Σ‖x − x̄‖², r = x − x̂."""
    m = sae.cfg.d_sae
    dens = torch.zeros(m)
    mx = torch.zeros(m)
    sm = torch.zeros(m)
    ti, tv = [], []
    xbar = acts.mean(0, keepdim=True)
    err = var = 0.0
    rsum = torch.zeros(acts.shape[1], dtype=torch.float64)
    l0 = 0.0
    cos = 0.0
    for a in range(0, acts.shape[0], chunk):
        x = acts[a: a + chunk].float()
        f = sae.encode(x)
        xh = sae.decode(f).float()
        on = f > 0
        dens += on.sum(0).float()
        mx = torch.maximum(mx, f.max(0).values)
        sm += f.sum(0)
        k = min(topk, m)
        v, i = f.topk(k, dim=-1)
        ti.append(i)
        tv.append(v)
        err += float((x - xh).pow(2).sum())
        rsum += (x - xh).sum(0).double()
        var += float((x - xbar).pow(2).sum())
        l0 += float(on.sum())
        cos += float(F.cosine_similarity(x, xh, dim=-1).sum())
    N = acts.shape[0]
    return {
        "density": dens / N, "max": mx, "mean_active": sm / dens.clamp_min(1), "top_idx": torch.cat(ti), "top_val": torch.cat(tv),
        "fve": 1.0 - err / max(var, 1e-12), "fve_centred": 1.0 - (err - float(rsum.pow(2).sum()) / N) / max(var, 1e-12),
        "mse": err / (N * acts.shape[1]), "l0": l0 / N, "cos": cos / N,
        "dead": float((dens == 0).float().mean()), "n_tokens": N,
    }


def _splice_fn(sae: SAE, mask_ref: dict[str, Any]):
    def fn(h):
        new = sae.decode(sae.encode(h.float())).to(h.dtype)
        m = mask_ref.get("m")
        if m is not None and m.shape == h.shape[:2]:
            m = m.to(h.device)
            cap = mask_ref.get("cap", float("inf"))
            if math.isfinite(cap):
                m = m & (h.float().norm(dim=-1) <= cap)
            new = torch.where(m.unsqueeze(-1), new, h)
        return new
    return fn


@torch.no_grad()
def splice_eval(model, tok, sae: SAE, texts: list[str], max_len: int = 128, batch: int = 4,
                progress: Callable[[str], None] | None = None, skip_first: bool = True,
                norm_cap: float = float("inf")) -> dict[str, float]:
    """Downstream fidelity of the SAE when its reconstruction replaces the activation in the forward pass."""
    special = [int(i) for i in (getattr(tok, "all_special_ids", None) or [])]
    tot = {"ce_orig": 0.0, "ce_sae": 0.0, "ce_zero": 0.0, "kl_sae": 0.0, "kl_zero": 0.0}
    n = 0
    site, L = sae.cfg.hook_site, sae.cfg.hook_layer
    for b0 in range(0, len(texts), batch):
        inp = model_inputs(model, tok, texts[b0: b0 + batch], max_len=max_len)
        ids = inp["input_ids"]
        am = inp.get("attention_mask", torch.ones_like(ids)).bool()
        keep = am.clone()
        for s in special:
            keep &= ids != s
        if skip_first:
            keep[:, 0] = False
        valid = am[:, 1:] & am[:, :-1]

        def run():
            out = forward_quiet(model, inp)
            return (out.logits if hasattr(out, "logits") else out[0])[:, :-1].float()

        def ce(lg):
            return F.cross_entropy(lg.reshape(-1, lg.shape[-1]), ids[:, 1:].reshape(-1), reduction="none").view_as(valid)

        lo = run()
        ref = {"m": keep, "cap": norm_cap}
        with HookSet() as hs:
            add_edit_hook(model, L, site, _splice_fn(sae, ref), hs)
            ls = run()
        with HookSet() as hs:
            add_edit_hook(model, L, site, lambda h: torch.zeros_like(h), hs)
            lz = run()
        lp = F.log_softmax(lo, -1)
        p = lp.exp()

        def kl(lg):
            return (p * (lp - F.log_softmax(lg, -1))).sum(-1)

        v = valid.float()
        nv = float(v.sum())
        tot["ce_orig"] += float((ce(lo) * v).sum())
        tot["ce_sae"] += float((ce(ls) * v).sum())
        tot["ce_zero"] += float((ce(lz) * v).sum())
        tot["kl_sae"] += float((kl(ls) * v).sum())
        tot["kl_zero"] += float((kl(lz) * v).sum())
        n += nv
        if progress:
            progress(f"splice evaluation: {int(n):,} next-token predictions")
    r = {k: v / max(1.0, n) for k, v in tot.items()}
    r["ce_recovered"] = (r["ce_zero"] - r["ce_sae"]) / max(1e-9, r["ce_zero"] - r["ce_orig"])
    r["kl_score"] = (r["kl_zero"] - r["kl_sae"]) / max(1e-9, r["kl_zero"])
    r["n_pred"] = n
    return r


# ── per-text probe ───────────────────────────────────────────────────────────

@torch.no_grad()
def probe_text(model, tok, sae: SAE, text: str, max_len: int = 256) -> dict[str, Any]:
    site, L = sae.cfg.hook_site, sae.cfg.hook_layer
    got, ids, mask = capture(model, tok, [text], [(site, L)], max_len=max_len)
    h = got[(site, max(0, min(L, locate(model).n_layers - 1)))][0]
    m = mask[0].bool()
    h = h[m.to(h.device)].cpu().float()
    row = ids[0][m].tolist()
    f = sae.encode(h)
    xh = sae.decode(f)
    err = (h - xh).pow(2).sum(-1)
    fve_tok = 1 - err / (h - h.mean(0, keepdim=True)).pow(2).sum(-1).clamp_min(1e-9)
    return {"tokens": [_tok_str(tok, t) for t in row], "ids": row, "f": f, "fve_tok": fve_tok,
            "cos_tok": F.cosine_similarity(h, xh, dim=-1), "norm": h.norm(dim=-1)}


# ── feature cards ────────────────────────────────────────────────────────────

@torch.no_grad()
def logit_effects(model, tok, sae: SAE, feat: int, k: int = 10) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    """Direct effect of a unit of feature `feat` on the logits through the unembedding (sae_vis `top_logits`).
    Only meaningful for residual-stream SAEs; MLP-neuron SAEs pass through the down projection first."""
    W_U = unembed_matrix(model)
    if W_U is None:
        return [], []
    d = sae.W_dec[feat].float()
    if d.shape[0] != W_U.shape[1]:
        down = _down_proj(model, sae.cfg.hook_layer) if sae.cfg.hook_site == "mlp_post" else None
        if down is None or down.weight.shape[1] != d.shape[0]:
            return [], []
        d = down.weight.detach().float() @ d
    eff = W_U @ d
    top = eff.topk(k)
    bot = (-eff).topk(k)
    return ([(_tok_str(tok, i), float(v)) for v, i in zip(top.values, top.indices)],
            [(_tok_str(tok, i), -float(v)) for v, i in zip(bot.values, bot.indices)])


def _down_proj(model, layer):
    from .hooks import DOWN_NAMES, MLP_NAMES, _child

    blk = locate(model).blocks[max(0, min(int(layer), locate(model).n_layers - 1))]
    m = _child(blk, MLP_NAMES)
    return _child(m, DOWN_NAMES) if m is not None else None


@torch.no_grad()
def feature_column(sae: SAE, acts: torch.Tensor, feat: int, chunk: int = 2048) -> torch.Tensor:
    """Activation of one feature on every corpus token (full encode: TopK / BatchTopK depend on all latents)."""
    out = []
    for a in range(0, acts.shape[0], chunk):
        out.append(sae.encode(acts[a: a + chunk].float())[:, feat])
    return torch.cat(out)


def top_contexts(corpus: Corpus, col: torch.Tensor, n: int = 10, width: int = 10) -> list[dict[str, Any]]:
    """Max-activating tokens with ±`width` context, at most two per document."""
    order = torch.argsort(col, descending=True)
    seen: dict[int, int] = {}
    out = []
    for i in order.tolist():
        v = float(col[i])
        if v <= 0 or len(out) >= n:
            break
        d, p = int(corpus.doc[i]), int(corpus.pos[i])
        if seen.get(d, 0) >= 2:
            continue
        seen[d] = seen.get(d, 0) + 1
        lo, hi = max(0, p - width), min(len(corpus.doc_tokens[d]), p + 4)
        idx = (corpus.doc == d)
        vals = {int(pp): float(col[j]) for j, pp in zip(torch.nonzero(idx).flatten().tolist(), corpus.pos[idx].tolist())}
        out.append({"doc": d, "pos": p, "act": v, "tokens": corpus.doc_tokens[d][lo:hi],
                    "values": [vals.get(q, 0.0) for q in range(lo, hi)], "focus": p - lo})
    return out


@torch.no_grad()
def decoder_neighbours(sae: SAE, feat: int, k: int = 8) -> list[tuple[int, float]]:
    U = sae.decoder_unit()
    s = U @ U[feat]
    s[feat] = -2
    v, i = s.topk(k)
    return [(int(a), float(b)) for a, b in zip(i, v)]


# ── feature atlas ────────────────────────────────────────────────────────────

@torch.no_grad()
def spectral_embed(S: torch.Tensor, knn: int = 10, dims: int = 3) -> torch.Tensor:
    """Laplacian eigenmap of a symmetric k-NN similarity graph (normalised Laplacian, smallest non-trivial)."""
    n = S.shape[0]
    S = S.clone().float()
    S.fill_diagonal_(-1e9)
    k = max(1, min(knn, n - 1))
    v, i = S.topk(k, dim=1)
    W = torch.zeros(n, n)
    W.scatter_(1, i, v.clamp_min(0) + 1e-6)
    W = torch.maximum(W, W.T)
    deg = W.sum(1).clamp_min(1e-9)
    Dm = deg.rsqrt()
    Lsym = torch.eye(n) - Dm[:, None] * W * Dm[None, :]
    evals, evecs = torch.linalg.eigh(Lsym)
    Y = evecs[:, 1: 1 + dims] * Dm[:, None]
    return Y / Y.std(0, keepdim=True).clamp_min(1e-9)


def kmeans(X: torch.Tensor, k: int, iters: int = 30, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    C = X[torch.randperm(X.shape[0], generator=g)[:k]].clone()
    lab = torch.zeros(X.shape[0], dtype=torch.long)
    for _ in range(iters):
        lab = torch.cdist(X, C).argmin(1)
        for j in range(k):
            sel = lab == j
            if sel.any():
                C[j] = X[sel].mean(0)
    return lab


# ── concept manifolds ────────────────────────────────────────────────────────

def parse_concepts(spec: str, template: str = "") -> list[tuple[str, str]]:
    """`label: prompt` lines (repeat a label for several prompts), or values listed one per line / comma-separated
    and substituted into `template` at `{x}`."""
    rows: list[tuple[str, str]] = []
    lines = [ln.strip() for ln in (spec or "").splitlines() if ln.strip()]
    tpl = (template or "").replace("\\n", "\n")
    if tpl and "{x}" in tpl:
        vals = lines if len(lines) > 1 else [v.strip() for v in (spec or "").split(",") if v.strip()]
        return [(v, tpl.replace("{x}", v)) for v in vals]
    for ln in lines:
        if ":" in ln:
            a, b = ln.split(":", 1)
            rows.append((a.strip(), b.strip().replace("\\n", "\n")))
    return rows


@torch.no_grad()
def fit_manifold(model, tok, pairs: list[tuple[str, str]], layer: int, site: str = "resid_post",
                 cyclic: bool = False, k_pca: int = 64, n_curve: int = 240) -> dict[str, Any]:
    """Last-token activations → PCA → concept centroids → cubic spline through them (App. A.3 of Wurgaft et al.).
    For cyclic concepts the intrinsic coordinate is θ = atan2 of the centroids' top-2 principal coordinates."""
    from scipy.interpolate import CubicSpline

    labels = list(dict.fromkeys(a for a, _ in pairs))
    if len(labels) < 3:
        raise ValueError("Give at least three concept values (e.g. weekdays, months, ages).")
    prompts = [b for _, b in pairs]
    H = []
    for b0 in range(0, len(prompts), 8):
        got, ids, mask = capture(model, tok, prompts[b0: b0 + 8], [(site, layer)], max_len=128)
        h = got[(site, max(0, min(layer, locate(model).n_layers - 1)))].cpu()
        last = mask.cpu().sum(1) - 1
        H.append(h[torch.arange(h.shape[0]), last])
    H = torch.cat(H).float()
    mu = H.mean(0)
    k = int(max(3, min(k_pca, H.shape[0] - 1, H.shape[1])))
    U, S, Vh = torch.linalg.svd(H - mu, full_matrices=False)
    V = Vh[:k].T                                        # [d, k]
    Z = (H - mu) @ V                                    # [n, k]
    lab_idx = torch.tensor([labels.index(a) for a, _ in pairs])
    C = torch.stack([Z[lab_idx == j].mean(0) for j in range(len(labels))])
    # principal directions of the centroids inside the PCA subspace: equal to the top PCs when the concept dominates the
    # prompt variance (the paper's synthetic tasks), and robust to nuisance factors (templates) when it does not
    _, _, Vc = torch.linalg.svd(C - C.mean(0), full_matrices=False)
    show = Vc[: min(3, Vc.shape[0])].T                   # [k, ≤3]
    Cp = (C - C.mean(0)) @ show
    if cyclic:
        theta = torch.atan2(Cp[:, 1], Cp[:, 0])
        order = torch.argsort(theta)
        th = theta[order].numpy()
        Cs = C[order].numpy()
        t_ctrl = list(th) + [th[0] + 2 * math.pi]
        spl = CubicSpline(t_ctrl, list(Cs) + [Cs[0]], bc_type="periodic")
        grid = torch.linspace(float(th[0]), float(th[0]) + 2 * math.pi, n_curve + 1)[:-1]
        ctrl_t = torch.tensor(th)
        label_order = [labels[int(i)] for i in order]
    else:
        t_ctrl = list(range(len(labels)))
        spl = CubicSpline(t_ctrl, C.numpy(), bc_type="natural")
        grid = torch.linspace(0, len(labels) - 1, n_curve)
        ctrl_t = torch.arange(len(labels)).float()
        label_order = labels
    curve = torch.tensor(spl(grid.numpy()), dtype=torch.float32)  # [n_curve, k]
    var_k = float((S[:k] ** 2).sum() / (S ** 2).sum().clamp_min(1e-12))
    return {"labels": labels, "label_order": label_order, "H": H, "mu": mu, "V": V, "Z": Z, "C": C, "lab_idx": lab_idx,
            "show": show, "show_mu": C.mean(0),
            "curve": curve, "grid": grid, "ctrl_t": ctrl_t, "cyclic": bool(cyclic), "k": k, "var_k": var_k,
            "layer": int(layer), "site": site, "n_prompts": len(prompts)}


@torch.no_grad()
def subspace_capture(sae: SAE, X: torch.Tensor, max_k: int = 24, target: float = 0.95) -> dict[str, Any]:
    """Geometric greedy support search (sae-manifold `find_support_greedy`): repeatedly add the decoder atom d_i
    maximising ‖R d_i‖² / ‖d_i‖², with R the part of the centred points not yet in the span of chosen atoms;
    report variance captured against a PCA baseline with the same number of directions."""
    Xc = (X - X.mean(0, keepdim=True)).float()
    tot = float(Xc.pow(2).sum()) or 1e-12
    D = sae.W_dec.detach().float()
    Dn = F.normalize(D, dim=-1)
    chosen: list[int] = []
    Q = torch.zeros(D.shape[1], 0)
    curve, pca_curve = [], []
    S = torch.linalg.svdvals(Xc) ** 2
    R = Xc
    for step in range(int(max_k)):
        score = (R @ Dn.T).pow(2).sum(0)
        if chosen:
            score[torch.tensor(chosen)] = -1
        i = int(score.argmax())
        chosen.append(i)
        q = Dn[i] - Q @ (Q.T @ Dn[i])
        q = q / q.norm().clamp_min(1e-12)
        Q = torch.cat([Q, q[:, None]], 1)
        R = Xc - (Xc @ Q) @ Q.T
        curve.append(1 - float(R.pow(2).sum()) / tot)
        pca_curve.append(float(S[: step + 1].sum()) / tot)
        if curve[-1] >= target:
            break
    return {"features": chosen, "captured": curve, "pca": pca_curve}


def esc(s: str) -> str:
    return _html.escape(str(s))


def weekday_task() -> str:
    """The weekday-arithmetic set of Wurgaft et al. 2026 (Table 1): every (entity, increment) pair, labelled by result."""
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    ks = ["one", "two", "three", "four", "five", "six", "seven"]
    return "\n".join(f"{days[(i + j + 1) % 7]}: Q: What day is {k} days after {d}?\\nA:"
                     for i, d in enumerate(days) for j, k in enumerate(ks))
