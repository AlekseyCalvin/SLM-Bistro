"""Behavioural compositionality of SAE features: SAE Additivity Residuals (Ma, Mei & Sala 2026, arXiv 2610.21261;
estimator ported from OpenSAE/SAE-Behavioral-Compositionality `sar.py`, Apache-2.0, with its numerical conventions).

At one site (the SAE's hook, last token) keep the K largest contributions δᵢ = zᵢ dᵢ or remove them, each with
probability p: h̃(S) = h − Σ_{i∉S} δᵢ (the SAE's reconstruction error and every unselected feature stay in place),
run the frozen upper layers and read a scalar behaviour g(S) (logit difference). Fit the best first-order and pairwise
models on some coalitions, measure what they miss on held-out ones:
  SAR_r = held-out MSE of the order-r fit / held-out variance;  Δ₂ = SAR₁ − SAR₂;  ρ₂ = Δ₂ / SAR₁.
Controls: a sum-preserving rotation of the K contributions (same span and total, non-SAE coordinates) and an affine
readout ψ(h) = (W_U[target] − W_U[foil])·h of the patched site itself, for which SAR₁ must vanish."""
from __future__ import annotations

import warnings
from itertools import combinations
from typing import Any

import numpy as np
import torch

from .hooks import HookSet, add_edit_hook, unembed_matrix, unwrap

# (A, B, C) name triples of the copying task "A B A" → logit(B) − logit(C) (SAR paper demo; GPT-2 single tokens)
COPY_TRIPLES = [("Alice", "Emma", "Rachel"), ("Peter", "Steven", "Nina"), ("Julia", "Andrew", "Mary"),
                ("Nina", "George", "Anna"), ("Laura", "Helen", "John"), ("John", "Ruth", "Mary"), ("Anna", "Kate", "Oliver"),
                ("Sophie", "Peter", "Robert"), ("Diana", "Andrew", "Lucy"), ("Paul", "Sophie", "Steven"),
                ("Maria", "Michael", "Mark"), ("Claire", "Daniel", "Simon"), ("Martin", "Simon", "James"),
                ("Mark", "Grace", "Diana"), ("Ruth", "Martin", "Anna"), ("Kate", "Oliver", "George"),
                ("David", "Maria", "Simon"), ("Emma", "James", "John"), ("Michael", "George", "Peter"),
                ("Daniel", "Kate", "Sophie"), ("Simon", "Steven", "John"), ("Julia", "Thomas", "Andrew"),
                ("John", "Victor", "Anna"), ("Diana", "Alice", "Victor")]
BEHAVIOURS = {
    "copying · A B A → B vs C (SAR paper)": [(f"{a} {b} {a}", f" {b}", f" {c}") for a, b, c in COPY_TRIPLES],
    "subject–verb agreement": [("The keys to the cabinet", " are", " is"), ("The author of the books", " is", " are"),
                               ("The dogs near the old house", " were", " was"), ("The picture of the kings", " was", " were")],
    "gendered pronoun": [("Mary went to the market because", " she", " he"), ("John fixed the car because", " he", " she"),
                         ("The queen spoke softly because", " she", " he"), ("The king laughed loudly because", " he", " she")],
    "indirect object (IOI)": [("When Mary and John went to the store, John gave a drink to", " Mary", " John"),
                              ("When Tom and Sarah went to the park, Sarah gave a ball to", " Tom", " Sarah"),
                              ("After Lisa and Mark met at the cafe, Mark handed the book to", " Lisa", " Mark")],
}


# ── estimator (sar.py) ──────────────────────────────────────────────────────

def coalitions(K: int = 16, M: int = 384, p: float = 0.5, n_fit: int = 256, seed: int = 0):
    if not (K >= 1 and 0 < n_fit < M and 0 < p < 1):
        raise ValueError("need K ≥ 1, 0 < n_fit < M and 0 < p < 1")
    rng = np.random.default_rng(seed)
    masks = rng.random((M, K)) < p
    order = rng.permutation(M)
    return masks, order[:n_fit], order[n_fit:]


def rotation(K: int, seed: int = 0) -> np.ndarray:
    """Random orthogonal Q with Q·1 = 1 (Haar rotation of the complement of 1/√K)."""
    if K < 2:
        raise ValueError("a rotation needs K ≥ 2")
    e = np.ones(K) / np.sqrt(K)
    U = np.column_stack([e, np.linalg.qr(np.eye(K) - np.outer(e, e))[0][:, : K - 1]])
    R, r = np.linalg.qr(np.random.default_rng(seed).standard_normal((K - 1, K - 1)))
    Q = np.eye(K)
    Q[1:, 1:] = R * np.sign(np.diag(r))
    return U @ Q @ U.T


def design(masks: np.ndarray, order: int) -> np.ndarray:
    s = np.asarray(masks, dtype=np.float64)
    cols = [np.ones((len(s), 1)), s]
    if order == 2:
        cols += [s[:, [i]] * s[:, [j]] for i, j in combinations(range(s.shape[1]), 2)]
    return np.hstack(cols)


def _spearman(a, b) -> float:
    def rank(x):
        r = np.argsort(np.argsort(x, kind="stable")).astype(np.float64)
        _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
        return (np.bincount(inv, weights=r) / cnt)[inv]
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def sar(g, masks, fit, held, g_full=None, eps: float = 1e-8) -> dict[str, Any]:
    """SAR₁, SAR₂, Δ₂, ρ₂ and, for r = 1, 2: rank fidelity, ordering error E, selection regret, sign error."""
    g, masks = np.asarray(g, dtype=np.float64), np.asarray(masks, dtype=bool)
    gh = g[held]
    V = float(np.mean((gh - gh.mean()) ** 2))
    out: dict[str, Any] = {"var": V}
    for r in (1, 2):
        X = design(masks, r)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            theta, *_ = np.linalg.lstsq(X[fit], g[fit], rcond=None)
        a = X[held] @ theta
        dg, da = gh[:, None] - gh[None, :], a[:, None] - a[None, :]
        out[f"sar{r}"] = float(np.mean((gh - a) ** 2)) / (V + eps)
        out[f"rank{r}"] = _spearman(a, gh)
        out[f"E{r}"] = float(np.mean(dg ** 2 * (dg * da <= 0))) / (2 * V + 1e-12)
        out[f"regret{r}"] = float((gh.max() - gh[np.argmax(a)]) / (gh.max() - gh.min() + 1e-8))
        if g_full is not None:
            a_full = design(np.ones((1, masks.shape[1]), bool), r) @ theta
            out[f"sign{r}"] = float(np.mean(np.sign(gh - g_full) != np.sign(a - a_full)))
        out[f"theta{r}"] = theta
    out["delta2"] = out["sar1"] - out["sar2"]
    out["rho2"] = out["delta2"] / out["sar1"] if out["sar1"] > 1e-4 else float("nan")
    return out


# ── replay on the live model ────────────────────────────────────────────────

def _ids(tok, text: str, bos: bool) -> list[int]:
    ids = tok.encode(text, add_special_tokens=False)
    b = getattr(tok, "bos_token_id", None)
    if b is None:
        b = getattr(tok, "eos_token_id", None)       # GPT-2 / TransformerLens prepend <|endoftext|>
    return ([int(b)] if bos and b is not None else []) + ids


def _single(tok, s: str) -> int:
    t = tok.encode(s, add_special_tokens=False)
    if len(t) != 1:
        raise ValueError(f"{s!r} is {len(t)} tokens for this tokenizer; target and foil must be single tokens.")
    return int(t[0])


@torch.no_grad()
def run(model, tok, sae, prompt: str, target: str, foil: str, K: int = 8, M: int = 144, n_fit: int = 104,
        p: float = 0.5, seed: int = 7, bos: bool = True, rotate: bool = True, batch: int = 16) -> dict[str, Any]:
    """One prompt: capture h, pick the K largest |zᵢ|, replay M coalitions, estimate SAR and the controls."""
    from .steering import feature_direction

    m = unwrap(model)
    dev = next(m.parameters()).device
    layer, site = int(sae.cfg.hook_layer), sae.cfg.hook_site
    ids = _ids(tok, prompt, bos)
    t_id, f_id = _single(tok, target), _single(tok, foil)
    x = torch.tensor([ids], device=dev)
    pos = len(ids) - 1
    got: dict[str, torch.Tensor] = {}

    def grab(h):
        got["h"] = h[0, pos].detach().float().cpu()
        return h

    with HookSet() as hs:
        add_edit_hook(model, layer, site, grab, hs)
        lg = m(input_ids=x, use_cache=False).logits[0, pos].float()
    clean = float(lg[t_id] - lg[f_id])
    h = got["h"]
    z = sae.encode(h[None].to(sae.W_enc.dtype)).float()[0]
    feats = torch.argsort(-z.abs(), stable=True)[: int(K)]
    if int((z[feats] != 0).sum()) < int(K):
        raise ValueError(f"Only {int((z != 0).sum())} SAE features are active here; lower K.")
    D = torch.stack([float(z[i]) * feature_direction(sae, int(i)).cpu() for i in feats]).double().numpy()   # [K, d]
    hn = h.double().numpy()
    masks, fit, held = coalitions(int(K), int(M), float(p), int(n_fit), int(seed))

    def score(P: np.ndarray) -> np.ndarray:
        outs = []
        for b0 in range(0, len(P), batch):
            Pb = torch.tensor(P[b0: b0 + batch], dtype=torch.float32, device=dev)
            xb = x.expand(Pb.shape[0], -1)

            def put(hh, Pb=Pb):
                o = hh.clone()
                o[:, pos] = Pb.to(hh.dtype)
                return o
            with HookSet() as hs:
                add_edit_hook(model, layer, site, put, hs)
                L = m(input_ids=xb, use_cache=False).logits[:, pos].float()
            outs.append((L[:, t_id] - L[:, f_id]).cpu().numpy())
        return np.concatenate(outs).astype(np.float64)

    g_full = float(score(hn[None])[0])
    if not np.isclose(g_full, clean, rtol=5e-4, atol=5e-3):
        raise ValueError(f"The replayed full coalition ({g_full:.4f}) disagrees with the clean pass ({clean:.4f}): "
                         "wrong hook site for this SAE?")
    patches = hn[None, :] - (~masks).astype(np.float64) @ D
    g = score(patches)
    met = sar(g, masks, fit, held, g_full=g_full)
    out = {"metrics": met, "features": feats.tolist(), "z": z[feats].tolist(), "norms": np.linalg.norm(D, axis=1).tolist(),
           "g": g, "masks": masks, "clean": clean, "g_full": g_full, "prompt": prompt, "target": target, "foil": foil,
           "layer": layer, "site": site}
    th = met["theta2"][1 + int(K):]
    pairs = list(combinations(range(int(K)), 2))
    Th = np.zeros((int(K), int(K)))
    for (i, j), v in zip(pairs, th):
        Th[i, j] = Th[j, i] = v
    out["interactions"] = Th
    ij = int(np.argmax(np.abs(th))) if len(th) else 0
    out["strongest"] = (out["features"][pairs[ij][0]], out["features"][pairs[ij][1]], float(th[ij])) if len(th) else None
    W = unembed_matrix(model)
    if W is not None:   # affine control: ψ(h) = (W_U[t] − W_U[f]) · h at the site; additive by construction
        w = (W[t_id] - W[f_id]).double().cpu().numpy()
        ga = patches @ w
        out["affine_sar1"] = sar(ga, masks, fit, held)["sar1"] if np.ptp(ga) > 0 else float("nan")
    if rotate and int(K) >= 2:
        Q = rotation(int(K), int(seed))
        gr = score(hn[None, :] - (~masks).astype(np.float64) @ (Q @ D))
        out["rot_sar1"] = sar(gr, masks, fit, held)["sar1"]
    return out


def summary(runs: list[dict[str, Any]]) -> dict[str, float]:
    keys = ("sar1", "sar2", "delta2", "rho2", "rank1", "rank2", "sign1", "sign2", "regret1", "regret2", "E1", "E2")
    out = {}
    for k in keys:
        v = np.array([r["metrics"].get(k, np.nan) for r in runs], dtype=np.float64)
        out[k] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
        out[k + "_sd"] = float(np.nanstd(v)) if np.isfinite(v).sum() > 1 else 0.0
    for k in ("rot_sar1", "affine_sar1"):
        v = np.array([r.get(k, np.nan) for r in runs], dtype=np.float64)
        out[k] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
    return out
