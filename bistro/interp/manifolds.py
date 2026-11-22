"""Concept manifolds of the live model: datasets, fitting, behaviour geometry, steering comparisons, SAE readings and
unsupervised discovery.

Sources
- Bhalla, Fel, … Geiger & Lubana 2026, "Do Sparse Autoencoders Capture Concept Manifolds?" (arXiv 2604.28119;
  goodfire-ai/sae-manifold): additive mixture of manifolds, subspace capture, capture / shattering / dilution regimes,
  restricted-R² curves (geometric and statistical greedy vs PCA and random baselines), tuning curves, support size
  and receptive-field spread, Ising couplings and signed cohesion, unsupervised grouping, the manifold datasets
  (colors, temperature, age, geography, days × times, years, formality, sentence length) and their steering suffixes.
- Wurgaft, Rager, Kowal, … Fel, Geiger & Lubana 2026, "Manifold Steering Reveals the Shared Geometry of Neural
  Network Representation and Behavior" (arXiv 2605.05115; goodfire-ai/causalab, branch manifold_steering):
  activation manifold M_h (64-d PCA, splines through centroids), behaviour manifold M_y (Hellinger embedding of the
  output distribution over concept tokens + "other", spline in the tangent plane), isometry score (Pearson r of
  geodesic distances), manifold vs linear steering and naturalness energy E_BC, thin-plate splines for 2-D concepts,
  the weekday / month / letter / age arithmetic tasks."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import torch.nn.functional as F

from .hooks import HookSet, add_edit_hook, capture, locate, model_inputs, unwrap

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
NUM_WORDS = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
TIMES = ["the crack of dawn", "early morning", "late morning", "noon", "afternoon", "evening", "night", "midnight"]
LETTERS = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
# (city, latitude, longitude, country) — a land sample for the geography template
CITIES = [
    ("Reykjavik", 64.1, -21.9, "Iceland"), ("Oslo", 59.9, 10.8, "Norway"), ("Stockholm", 59.3, 18.1, "Sweden"),
    ("Helsinki", 60.2, 24.9, "Finland"), ("Moscow", 55.8, 37.6, "Russia"), ("Novosibirsk", 55.0, 82.9, "Russia"),
    ("London", 51.5, -0.1, "England"), ("Dublin", 53.3, -6.3, "Ireland"), ("Paris", 48.9, 2.4, "France"),
    ("Berlin", 52.5, 13.4, "Germany"), ("Warsaw", 52.2, 21.0, "Poland"), ("Kyiv", 50.5, 30.5, "Ukraine"),
    ("Madrid", 40.4, -3.7, "Spain"), ("Lisbon", 38.7, -9.1, "Portugal"), ("Rome", 41.9, 12.5, "Italy"),
    ("Athens", 38.0, 23.7, "Greece"), ("Istanbul", 41.0, 29.0, "Turkey"), ("Cairo", 30.0, 31.2, "Egypt"),
    ("Tehran", 35.7, 51.4, "Iran"), ("Riyadh", 24.7, 46.7, "Saudi Arabia"), ("Karachi", 24.9, 67.0, "Pakistan"),
    ("Delhi", 28.6, 77.2, "India"), ("Mumbai", 19.1, 72.9, "India"), ("Dhaka", 23.8, 90.4, "Bangladesh"),
    ("Bangkok", 13.8, 100.5, "Thailand"), ("Hanoi", 21.0, 105.8, "Vietnam"), ("Beijing", 39.9, 116.4, "China"),
    ("Shanghai", 31.2, 121.5, "China"), ("Seoul", 37.6, 127.0, "Korea"), ("Tokyo", 35.7, 139.7, "Japan"),
    ("Manila", 14.6, 121.0, "Philippines"), ("Jakarta", -6.2, 106.8, "Indonesia"), ("Perth", -31.9, 115.9, "Australia"),
    ("Sydney", -33.9, 151.2, "Australia"), ("Auckland", -36.8, 174.8, "New Zealand"), ("Lagos", 6.5, 3.4, "Nigeria"),
    ("Nairobi", -1.3, 36.8, "Kenya"), ("Kinshasa", -4.3, 15.3, "Congo"), ("Johannesburg", -26.2, 28.0, "South Africa"),
    ("Casablanca", 33.6, -7.6, "Morocco"), ("Dakar", 14.7, -17.4, "Senegal"), ("Addis Ababa", 9.0, 38.7, "Ethiopia"),
    ("Anchorage", 61.2, -149.9, "United States"), ("Vancouver", 49.3, -123.1, "Canada"), ("Toronto", 43.7, -79.4, "Canada"),
    ("New York", 40.7, -74.0, "United States"), ("Chicago", 41.9, -87.6, "United States"),
    ("Los Angeles", 34.1, -118.2, "United States"), ("Houston", 29.8, -95.4, "United States"),
    ("Mexico City", 19.4, -99.1, "Mexico"), ("Havana", 23.1, -82.4, "Cuba"), ("Bogota", 4.7, -74.1, "Colombia"),
    ("Lima", -12.0, -77.0, "Peru"), ("Santiago", -33.4, -70.7, "Chile"), ("Buenos Aires", -34.6, -58.4, "Argentina"),
    ("Sao Paulo", -23.6, -46.6, "Brazil"), ("Manaus", -3.1, -60.0, "Brazil"), ("Caracas", 10.5, -66.9, "Venezuela"),
]
CUSTOM_VALUES = "custom · values × templates"
CUSTOM_DATASET = "custom · Hub dataset (repo:text_column:value_column)"


@dataclass
class Family:
    label: str
    topology: str                                   # cyclic | sequential | grid2d | continuous
    rows: Callable[[], list[dict[str, Any]]]        # {prompt, label, value, coord?}
    targets: list[tuple[str, list[str]]] = field(default_factory=list)   # concept tokens of the behaviour manifold
    suffix: str = ""                                # appended for the answer-token reading (Bhalla Table 2)
    cyclic_value: bool = False                      # continuous values on a circle (hue)
    period2: float = 0.0                            # grid2d: period of the first coordinate (0 = not periodic)
    note: str = ""


def _spell(words: list[str]) -> list[tuple[str, list[str]]]:
    return [(w, [" " + w, w, " " + w.lower()]) for w in words]


def _weekdays():
    return [{"prompt": f"Q: What day is {k} days after {d}?\nA:", "label": DAYS[(i + j + 1) % 7], "value": float((i + j + 1) % 7)}
            for i, d in enumerate(DAYS) for j, k in enumerate(NUM_WORDS[:7])]


def _months():
    return [{"prompt": f"Q: What month is {k} months after {m}?\nA:", "label": MONTHS[(i + j + 1) % 12],
             "value": float((i + j + 1) % 12)} for i, m in enumerate(MONTHS) for j, k in enumerate(NUM_WORDS[:7])]


def _letters():
    return [{"prompt": f"Consider letters in the alphabet. Starting at letter {LETTERS[i]}, we increment by {k}. "
                       f"The result is letter", "label": LETTERS[i + j + 1], "value": float(i + j + 1)}
            for i in range(24) for j, k in enumerate(NUM_WORDS[:2])]


def _ages():
    out = []
    for a in range(1, 100):
        for k in range(1, 11):
            r = a + k
            if 10 <= r <= 100:
                out.append({"prompt": f"Alice is {a} years old. Bob is {k} years older than Alice. Q: How old is Bob?\nA: Bob is",
                            "label": str(r), "value": float(r)})
    return out


def _days_times():
    return [{"prompt": f"It's {t} on {d}", "label": f"{d[:3]} · {t}", "value": float(i), "coord": (float(i), float(j))}
            for i, d in enumerate(DAYS) for j, t in enumerate(TIMES)]


def _temperature():
    return [{"prompt": f"Today it's {f} degrees Fahrenheit outside", "value": float(f)} for f in range(-30, 120)]


def _age():
    return [{"prompt": f"They are {a} years old. ", "value": float(a)} for a in range(1, 100)]


def _years():
    return [{"prompt": f"The date is {y}", "value": float(y)} for y in range(1800, 1999)]


def _hsl_hex(h: float, s: float, l: float) -> str:
    import colorsys

    r, g, b = colorsys.hls_to_rgb(h / 360.0, l, s)
    return "#{:02x}{:02x}{:02x}".format(int(round(r * 255)), int(round(g * 255)), int(round(b * 255)))


def _colors():
    return [{"prompt": f"The hex code {_hsl_hex(h, s, l)} is for the color", "value": float(h)}
            for h in range(0, 360, 10) for s, l in ((0.65, 0.45), (0.5, 0.6), (0.8, 0.35))]


def _geography():
    return [{"prompt": f"The geographical coordinates latitude {la:.1f} and longitude {lo:.1f} are in the country of",
             "label": c, "value": la, "coord": (lo, la)} for c, la, lo, _ in CITIES]


FAMILIES: dict[str, Family] = {
    "Weekdays · day arithmetic (Wurgaft)": Family("weekdays", "cyclic", _weekdays, _spell(DAYS),
                                                 note="Q: What day is {k} days after {entity}?  49 prompts, centroid = result"),
    "Months · month arithmetic (Wurgaft)": Family("months", "cyclic", _months, _spell(MONTHS),
                                                 note="Q: What month is {k} months after {entity}?  84 prompts"),
    "Letters · alphabet increments (Wurgaft)": Family("letters", "sequential", _letters,
                                                     [(c, [" " + c, c]) for c in LETTERS[1:]],
                                                     note="Starting at letter {entity}, we increment by {k}.  48 prompts"),
    "Ages · age arithmetic (Wurgaft)": Family("ages", "sequential", _ages,
                                             [(str(r), [" " + str(r), str(r)]) for r in range(10, 101)],
                                             note="Bob is {k} years older than Alice (results 10–100); numbers must be "
                                                  "single tokens for the behaviour manifold"),
    "Days × times · 7 × 8 grid (Bhalla)": Family("days_times", "grid2d", _days_times, _spell(DAYS),
                                                suffix=". What day is it?", period2=7.0,
                                                note="It's {time} on {day}: a 2-D (cylindrical) concept"),
    "Temperature °F (Bhalla)": Family("temperature", "continuous", _temperature,
                                     _spell(["freezing", "cold", "chilly", "nice", "warm", "hot", "burning"]),
                                     suffix=", which is", note="−30 … 119 °F"),
    "Age in years (Bhalla)": Family("age", "continuous", _age, _spell(["young", "middle", "old", "elderly"]),
                                   suffix=" They are", note="1 … 99"),
    "Years 1800–1998 · helix (Bhalla)": Family("years", "continuous", _years,
                                              [(c, [c, " " + c]) for c in ("17", "18", "19", "20", "21")],
                                              suffix="-01-01, which year is it?", note="decades and ones-digit cycles"),
    "Colors · hex hue ring (Bhalla)": Family("colors", "continuous", _colors,
                                            _spell(["red", "orange", "yellow", "green", "blue", "indigo", "purple"]),
                                            cyclic_value=True, note="HSL hues every 10°, three tones"),
    "Geography · latitude & longitude (Bhalla)": Family("geography", "grid2d", _geography,
                                                       _spell(sorted({c[3] for c in CITIES})),
                                                       note="coordinates of 58 cities → country"),
    "Formality (Bhalla · pavlick-formality-scores)": Family(
        "formality", "continuous", lambda: dataset_rows("osyvokon/pavlick-formality-scores:sentence:avg_score", 600),
        note="Hub dataset, first rows"),
    "Sentence length (Bhalla · wikitext)": Family(
        "sent_length", "continuous", lambda: dataset_rows("Salesforce/wikitext:text:#tokens", 600, config="wikitext-103-raw-v1"),
        note="sentences of 3–80 tokens"),
}


def dataset_rows(spec: str, n: int = 600, token: str | None = None, config: str | None = None) -> list[dict[str, Any]]:
    """`repo:text_column:value_column` (value `#tokens` = word count; a non-numeric column becomes categories)."""
    from datasets import load_dataset

    parts = [p.strip() for p in (spec or "").split(":")]
    if len(parts) < 3 or not all(parts[:3]):
        raise ValueError("Dataset spec: repo:text_column:value_column (value `#tokens` for sentence length).")
    repo, tcol, vcol = parts[:3]
    cfg = config or (parts[3] if len(parts) > 3 and parts[3] else None)
    ds = load_dataset(repo, cfg, split="train", streaming=True, token=token or None)
    rows: list[dict[str, Any]] = []
    for r in ds:
        t = str(r.get(tcol) or "").strip()
        if vcol == "#tokens":
            for sent in re.split(r"(?<=[.!?])\s+", t):
                w = len(sent.split())
                if 3 <= w <= 80 and not sent.startswith("="):
                    rows.append({"prompt": sent, "value": float(w)})
        elif t:
            v = r.get(vcol)
            try:
                rows.append({"prompt": t[:400], "value": float(v)})
            except (TypeError, ValueError):
                rows.append({"prompt": t[:400], "label": str(v)})
        if len(rows) >= n:
            break
    if not rows:
        raise ValueError(f"No usable rows in {repo} ({tcol}, {vcol}).")
    return rows[:n]


def custom_rows(values: str, templates: str) -> list[dict[str, Any]]:
    """Values one per line (or comma-separated) × templates with {x}; or `label: prompt` lines."""
    lines = [ln.strip() for ln in (values or "").splitlines() if ln.strip()]
    tl = [t.strip().replace("\\n", "\n") for t in (templates or "").splitlines() if "{x}" in t]
    rows = []
    if tl:
        vals = lines if len(lines) > 1 else [v.strip() for v in (values or "").split(",") if v.strip()]
        for t in tl:
            rows += [{"prompt": t.replace("{x}", v), "label": v, "value": float(i)} for i, v in enumerate(vals)]
    else:
        order: list[str] = []
        for ln in lines:
            if ":" in ln:
                a, b = ln.split(":", 1)
                a = a.strip()
                if a not in order:
                    order.append(a)
                rows.append({"prompt": b.strip().replace("\\n", "\n"), "label": a, "value": float(order.index(a))})
    return rows


def _bins(values: list[float], n_bins: int, cyclic: bool, lo: float | None = None, hi: float | None = None):
    """Equal-width bins (App. B.1: 5–10); returns (bin index per row, labels in order, bin centres)."""
    lo = min(values) if lo is None else lo
    hi = max(values) if hi is None else hi
    if cyclic:
        lo, hi = 0.0, 360.0
    w = (hi - lo) / n_bins if hi > lo else 1.0
    idx = [min(n_bins - 1, int((v - lo) / w)) if w > 0 else 0 for v in values]
    cent = [lo + (j + 0.5) * w for j in range(n_bins)]
    fmt = (lambda c: f"{c:.0f}°") if cyclic else (lambda c: f"{c:.3g}")
    labs = [f"{fmt(lo + j * w)}–{fmt(lo + (j + 1) * w)}" for j in range(n_bins)]
    return idx, labs, cent


# ── activations ─────────────────────────────────────────────────────────────

def _last_index(mask: torch.Tensor) -> torch.Tensor:
    ar = torch.arange(mask.shape[1], device=mask.device)
    return (mask.long() * ar).argmax(1)


@torch.no_grad()
def last_token_acts(model, tok, prompts: list[str], specs: list[tuple[str, int]], batch: int = 8, max_len: int = 160,
                    progress=None) -> dict[tuple[str, int], torch.Tensor]:
    out: dict[tuple[str, int], list[torch.Tensor]] = {}
    n_layers = locate(model).n_layers
    specs = [(s, max(0, min(int(l), n_layers - 1))) for s, l in specs]
    for b0 in range(0, len(prompts), batch):
        got, ids, mask = capture(model, tok, prompts[b0: b0 + batch], specs, max_len=max_len)
        li = _last_index(mask.cpu())
        for key in specs:
            h = got[key].cpu()
            out.setdefault(key, []).append(h[torch.arange(h.shape[0]), li])
        if progress and (b0 // batch) % 4 == 0:
            progress(f"activations {min(len(prompts), b0 + batch)}/{len(prompts)}")
    return {k: torch.cat(v).float() for k, v in out.items()}


# ── splines ─────────────────────────────────────────────────────────────────

def _curve_1d(C: torch.Tensor, cyclic: bool, n_curve: int, ctrl: torch.Tensor | None = None):
    """Spline through centroids C [L, k] in label order: periodic cubic over θ (cyclic) or natural cubic over the
    ordinal index (sequential). Returns (curve [n, k], grid of intrinsic coordinates, centroid coordinates, fn)."""
    from scipy.interpolate import CubicSpline

    L = C.shape[0]
    Cn = C.numpy()
    if cyclic:
        t = (torch.arange(L).float() * 2 * math.pi / L) if ctrl is None else ctrl
        tt = list(t.tolist()) + [float(t[0]) + 2 * math.pi]
        spl = CubicSpline(tt, list(Cn) + [Cn[0]], bc_type="periodic")
        grid = torch.linspace(float(t[0]), float(t[0]) + 2 * math.pi, n_curve + 1)[:-1]
        return torch.tensor(spl(grid.numpy()), dtype=torch.float32), grid, t, spl
    t = torch.arange(L).float() if ctrl is None else ctrl
    spl = CubicSpline(t.numpy(), Cn, bc_type="natural")
    grid = torch.linspace(float(t[0]), float(t[-1]), n_curve)
    return torch.tensor(spl(grid.numpy()), dtype=torch.float32), grid, t, spl


def _surface(coords: torch.Tensor, C: torch.Tensor, n: int = 24, period: float = 0.0):
    """Thin-plate spline r² log r through C at 2-D coordinates (ghost copies ± one period for a cylinder)."""
    from scipy.interpolate import RBFInterpolator

    P, Y = coords.numpy(), C.numpy()
    if period > 0:
        import numpy as np

        P = np.concatenate([P, P + [period, 0], P - [period, 0]])
        Y = np.concatenate([Y, Y, Y])
    f = RBFInterpolator(P, Y, kernel="thin_plate_spline", smoothing=0.0)
    lo, hi = coords.min(0).values, coords.max(0).values
    if period > 0:
        lo[0], hi[0] = float(coords[:, 0].min()), float(coords[:, 0].min()) + period
    u = torch.linspace(float(lo[0]), float(hi[0]), n)
    v = torch.linspace(float(lo[1]), float(hi[1]), n)
    U, Vv = torch.meshgrid(u, v, indexing="ij")
    S = torch.tensor(f(torch.stack([U.reshape(-1), Vv.reshape(-1)], 1).numpy()), dtype=torch.float32)
    return S.reshape(n, n, -1), (u, v), f


def _arc(curve: torch.Tensor, cyclic: bool) -> torch.Tensor:
    seg = (curve[1:] - curve[:-1]).norm(dim=-1)
    if cyclic:
        seg = torch.cat([seg, (curve[0] - curve[-1]).norm().reshape(1)])
    return torch.cat([torch.zeros(1), seg.cumsum(0)])


def _geodesic_1d(curve: torch.Tensor, grid: torch.Tensor, ctrl: torch.Tensor, cyclic: bool) -> torch.Tensor:
    """Pairwise geodesic distances between centroids along a densely sampled curve."""
    s = _arc(curve, cyclic)
    total = float(s[-1])
    idx = [int((grid - c).abs().argmin()) if not cyclic else int(((grid - c + math.pi) % (2 * math.pi) - math.pi).abs().argmin())
           for c in ctrl.tolist()]
    pos = s[idx]
    D = (pos[:, None] - pos[None, :]).abs()
    if cyclic:
        D = torch.minimum(D, total - D)
    return D


def _geodesic_grid(S: torch.Tensor, pts_idx: list[tuple[int, int]], periodic: bool) -> torch.Tensor:
    """Shortest paths over the 8-connected surface grid between the given grid nodes."""
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import shortest_path

    n1, n2, _ = S.shape
    Sf = S.reshape(n1 * n2, -1)
    rows, cols, w = [], [], []
    for i in range(n1):
        for j in range(n2):
            for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1)):
                a, b = i + di, j + dj
                if periodic:
                    a %= n1
                if not (0 <= a < n1 and 0 <= b < n2):
                    continue
                p, q = i * n2 + j, a * n2 + b
                rows.append(p)
                cols.append(q)
                w.append(float((Sf[p] - Sf[q]).norm()))
    G = coo_matrix((w, (rows, cols)), shape=(n1 * n2, n1 * n2))
    src = [i * n2 + j for i, j in pts_idx]
    D = shortest_path(G, directed=False, indices=src)
    return torch.tensor(np.asarray(D)[:, src], dtype=torch.float32)


def _mds3(D: torch.Tensor) -> torch.Tensor:
    """Classical MDS to 3-D."""
    n = D.shape[0]
    J = torch.eye(n) - 1.0 / n
    B = -0.5 * J @ (D ** 2) @ J
    w, V = torch.linalg.eigh(B)
    w, V = w.flip(0)[:3].clamp_min(0), V.flip(1)[:, :3]
    Y = V * w.sqrt()
    return F.pad(Y, (0, max(0, 3 - Y.shape[1])))


def _pearson(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-12))


def _ridge_r2(X: torch.Tensor, Y: torch.Tensor, folds: int = 5) -> float:
    """Cross-validated R² of a ridge readout X → Y (Y [n] or [n, q]); the penalty is the best of a small grid."""
    n = X.shape[0]
    if n < folds * 2:
        return float("nan")
    Y = Y.reshape(n, -1).float()
    X = X.float()
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(0))
    scale = float(X.var(0).sum()) or 1.0
    best = -float("inf")
    for lam in (1e-3, 1e-2, 1e-1, 1.0, 10.0):
        pred = torch.zeros_like(Y)
        for f in range(folds):
            te = perm[f::folds]
            m = torch.ones(n, dtype=torch.bool)
            m[te] = False
            Xm, Ym = X[m].mean(0), Y[m].mean(0)
            A = X[m] - Xm
            W = torch.linalg.solve(A.T @ A + lam * scale * torch.eye(A.shape[1]), A.T @ (Y[m] - Ym))
            pred[te] = (X[te] - Xm) @ W + Ym
        best = max(best, float(1 - (Y - pred).pow(2).sum() / (Y - Y.mean(0)).pow(2).sum().clamp_min(1e-12)))
    return best


# ── fitting ─────────────────────────────────────────────────────────────────

def prepare(fam: Family, rows: list[dict[str, Any]], n_bins: int = 10, use_suffix: bool = True, max_rows: int = 600):
    """Rows → (prompts, label index per row, label names in order, values, coords or None)."""
    if len(rows) > max_rows:   # even subsample, keeps every label
        step = len(rows) / max_rows
        rows = [rows[int(i * step)] for i in range(max_rows)]
    prompts = [r["prompt"] + (fam.suffix if use_suffix and fam.suffix else "") for r in rows]
    if fam.topology == "continuous" and all("label" not in r for r in rows):
        vals = [float(r["value"]) for r in rows]
        idx, labs, cent = _bins(vals, int(n_bins), fam.cyclic_value)
        keep = sorted(set(idx))
        remap = {j: q for q, j in enumerate(keep)}
        return prompts, [remap[i] for i in idx], [labs[j] for j in keep], vals, None
    names: list[str] = []
    for r in sorted(rows, key=lambda r: r.get("value", 0.0)) if fam.topology == "sequential" else rows:
        if r["label"] not in names:
            names.append(r["label"])
    if fam.topology == "cyclic" and fam.targets:
        order = [t for t, _ in fam.targets if t in names]
        names = order + [n for n in names if n not in order]
    li = [names.index(r["label"]) for r in rows]
    coords = None
    if fam.topology == "grid2d":
        cmap = {}
        for r, j in zip(rows, li):
            cmap.setdefault(j, r["coord"])
        coords = torch.tensor([cmap[j] for j in range(len(names))], dtype=torch.float32)
    return prompts, li, names, [float(r.get("value", 0.0)) for r in rows], coords


@torch.no_grad()
def fit(model, tok, fam: Family, rows: list[dict[str, Any]], layer: int, site: str = "resid_post", k_pca: int = 64,
        n_bins: int = 10, use_suffix: bool = True, max_rows: int = 600, n_curve: int = 240, progress=None,
        H: torch.Tensor | None = None) -> dict[str, Any]:
    """Activation manifold M_h: last-token activations → norm-outlier filter (mean + 3σ) → PCA (≤ k dims) →
    centroids per label → spline (periodic / natural cubic) or thin-plate surface (2-D)."""
    prompts, li, names, vals, coords = prepare(fam, rows, n_bins, use_suffix, max_rows)
    if len(names) < 3:
        raise ValueError("A manifold needs at least three distinct labels (or bins).")
    if H is None:
        H = last_token_acts(model, tok, prompts, [(site, layer)], progress=progress)[(site, layer)]
    nrm = H.norm(dim=-1)
    ok = nrm <= nrm.mean() + 3 * nrm.std()
    lab = torch.tensor(li)
    if int(ok.sum()) >= 3 * len(names):
        H, lab, prompts = H[ok], lab[ok], [p for p, o in zip(prompts, ok.tolist()) if o]
        vals = [v for v, o in zip(vals, ok.tolist()) if o]
    present = sorted(set(lab.tolist()))
    if len(present) < len(names):    # a label lost every prompt to the outlier filter
        remap = {j: q for q, j in enumerate(present)}
        names = [names[j] for j in present]
        coords = coords[present] if coords is not None else None
        lab = torch.tensor([remap[int(j)] for j in lab])
    mu = H.mean(0)
    k = int(max(3, min(int(k_pca), H.shape[0] - 1, H.shape[1])))
    U, S, Vh = torch.linalg.svd(H - mu, full_matrices=False)
    V = Vh[:k].T
    Z = (H - mu) @ V
    C = torch.stack([Z[lab == j].mean(0) for j in range(len(names))])
    _, Sc, Vc = torch.linalg.svd(C - C.mean(0), full_matrices=False)
    ev = Sc ** 2 / (Sc ** 2).sum().clamp_min(1e-12)
    show = Vc[: min(3, Vc.shape[0])].T
    cyclic = fam.topology == "cyclic" or (fam.topology == "continuous" and fam.cyclic_value)
    M: dict[str, Any] = {"family": fam.label, "topology": fam.topology, "labels": names, "prompts": prompts,
                         "H": H, "mu": mu, "V": V, "Z": Z, "C": C, "lab_idx": lab, "values": vals, "show": show,
                         "show_mu": C.mean(0), "k": k, "var_k": float((S[:k] ** 2).sum() / (S ** 2).sum().clamp_min(1e-12)),
                         "layer": int(layer), "site": site, "n_prompts": len(prompts), "cyclic": cyclic,
                         "centroid_ev": ev[:6].tolist(), "use_suffix": bool(use_suffix and fam.suffix)}
    M["pr"] = float(1.0 / (ev ** 2).sum())                                  # participation ratio of the centroids
    M["dim90"] = int((ev.cumsum(0) < 0.9).sum()) + 1
    if fam.topology == "grid2d":
        surf, (u, v), _ = _surface(coords, C, n=24, period=fam.period2)
        M.update(surface=surf, uv=(u, v), coords=coords, curve=surf.reshape(-1, k), period2=fam.period2)
        near = [(int((u - c[0]).abs().argmin()), int((v - c[1]).abs().argmin())) for c in coords.tolist()]
        M["Dg"] = _geodesic_grid(surf, near, fam.period2 > 0)
        M["label_order"] = names
    else:
        ctrl = None
        if cyclic:   # unsupervised intrinsic coordinate (App. A): θ = atan2 of the centroids' top-2 PCs
            Cp = (C - C.mean(0)) @ show
            th = torch.atan2(Cp[:, 1], Cp[:, 0])
            order = torch.argsort(th)
            M["order_agreement"] = _cyclic_order_agreement(order.tolist(), len(names))
            # orientation: the known order should run counter-clockwise; flip the plane if it runs clockwise
            if float(((th.roll(-1) - th + math.pi) % (2 * math.pi) - math.pi).sum()) < 0:
                th = -th
            # keep the known label order, place each centroid at its own angle (unwrapped to increase)
            th_u = th.clone()
            for j in range(1, len(names)):
                while th_u[j] <= th_u[j - 1]:
                    th_u[j] += 2 * math.pi
            if float(th_u[-1] - th_u[0]) >= 2 * math.pi or M["order_agreement"] < 0.75:
                th_u = torch.arange(len(names)).float() * 2 * math.pi / len(names)   # angles do not wind once
            ctrl = th_u
        curve, grid, ctrl_t, _ = _curve_1d(C, cyclic, n_curve, ctrl)
        M.update(curve=curve, grid=grid, ctrl_t=ctrl_t, label_order=names)
        M["Dg"] = _geodesic_1d(curve, grid, ctrl_t, cyclic)
    M["Dc"] = torch.cdist(C, C)
    # linear readout of the concept from the PCA coordinates (cross-validated ridge)
    if cyclic:
        ang = torch.tensor([2 * math.pi * float(j) / len(names) for j in lab.tolist()]) if fam.topology == "cyclic" \
            else torch.tensor(vals) * math.pi / 180.0
        M["decode_r2"] = _ridge_r2(Z, torch.stack([ang.cos(), ang.sin()], 1))
    elif fam.topology == "grid2d":
        M["decode_r2"] = _ridge_r2(Z, coords[lab])
    else:
        M["decode_r2"] = _ridge_r2(Z, torch.tensor(vals) if fam.topology == "continuous" else lab.float())
    return M


def _cyclic_order_agreement(order: list[int], n: int) -> float:
    """Share of consecutive pairs in the angular order that are neighbours in the known cyclic order (either way)."""
    best = 0.0
    for o in (order, order[::-1]):
        hits = sum(1 for a, b in zip(o, o[1:] + o[:1]) if (b - a) % n == 1)
        best = max(best, hits / n)
    return best


# ── behaviour manifold (Wurgaft et al. App. A) ──────────────────────────────

def target_ids(tok, fam: Family) -> tuple[list[list[int]], str]:
    """First-token ids of every spelling of each concept; ids shared by two concepts are dropped."""
    ids = []
    for _, sp in fam.targets:
        s = set()
        for w in sp:
            t = tok.encode(w, add_special_tokens=False)
            if t:
                s.add(int(t[0]))
        ids.append(s)
    seen: dict[int, int] = {}
    for s in ids:
        for t in s:
            seen[t] = seen.get(t, 0) + 1
    out = [sorted(t for t in s if seen[t] == 1) for s in ids]
    lost = [fam.targets[i][0] for i, s in enumerate(out) if not s]
    note = "" if not lost else f"{len(lost)} concept(s) share their first token with another ({', '.join(lost[:6])}…)"
    return out, note


def _bucket(probs: torch.Tensor, ids: list[list[int]]) -> torch.Tensor:
    """[n, V] → [n, T + 1]: mass on each concept's spellings, the rest in "other"."""
    cols = [probs[:, s].sum(-1) if s else torch.zeros(probs.shape[0]) for s in ids]
    P = torch.stack(cols, 1)
    return torch.cat([P, (1 - P.sum(1, keepdim=True)).clamp_min(0)], 1)


@torch.no_grad()
def next_token_dists(model, tok, prompts: list[str], ids: list[list[int]], batch: int = 8, edit=None,
                     layer: int = 0, site: str = "resid_post", progress=None) -> torch.Tensor:
    """Bucketed next-token distributions at each prompt's last token, optionally with edit(h_last [B, d], b0)
    applied at (layer, site) on the last position of every row."""
    m = unwrap(model)
    out = []
    for b0 in range(0, len(prompts), batch):
        enc = model_inputs(model, tok, prompts[b0: b0 + batch], max_len=192)
        li = _last_index(enc.get("attention_mask", torch.ones_like(enc["input_ids"])))
        hs = HookSet()
        if edit is not None:
            def fn(h, li=li, b0=b0):
                if h.dim() != 3 or h.shape[1] <= int(li.max()):
                    return h
                o = h.clone()
                r = torch.arange(h.shape[0], device=h.device)
                o[r, li] = edit(h[r, li].float(), b0).to(h.dtype)
                return o
            add_edit_hook(model, layer, site, fn, hs)
        try:
            lg = m(**enc, use_cache=False).logits
        finally:
            hs.remove()
        p = lg[torch.arange(lg.shape[0]), li.to(lg.device)].float().softmax(-1).cpu()
        out.append(_bucket(p, ids))
        if progress and (b0 // batch) % 4 == 0:
            progress(f"output distributions {min(len(prompts), b0 + batch)}/{len(prompts)}")
    return torch.cat(out)


def _sphere_log(x: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    c = (x @ b).clamp(-1, 1)
    th = torch.acos(c)
    u = x - c[:, None] * b
    return u * (th / u.norm(dim=-1).clamp_min(1e-12))[:, None]


def _sphere_exp(v: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    n = v.norm(dim=-1, keepdim=True)
    return torch.cos(n) * b + torch.sin(n) * v / n.clamp_min(1e-12)


def hellinger(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    return (p.clamp_min(0).sqrt() - q.clamp_min(0).sqrt()).norm(dim=-1) / math.sqrt(2)


def bhattacharyya(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """D_BC(p, q) = −log Σ √(p q) (rows of p against rows of q → [n_p, n_q])."""
    bc = p.clamp_min(0).sqrt() @ q.clamp_min(0).sqrt().T
    return -bc.clamp_min(1e-12).log()


def _cond(P: torch.Tensor) -> torch.Tensor:
    """Drop the "other" bucket and renormalise over the concept tokens."""
    Q = P[:, :-1]
    return Q / Q.sum(-1, keepdim=True).clamp_min(1e-12)


@torch.no_grad()
def behaviour(model, tok, M: dict[str, Any], fam: Family, conditional: bool | None = None, progress=None) -> dict[str, Any]:
    """Behaviour manifold M_y and the isometry score (Pearson r between geodesic distances on M_h and M_y).
    `conditional` renormalises over the concept tokens (no "other" bucket); None = automatic when the model puts
    more than 30 % of its mass outside the concepts (small models often emit a bare space or "The" first)."""
    ids, note = target_ids(tok, fam)
    if sum(1 for s in ids if s) < 3:
        raise ValueError(f"The concept tokens are not separable for this tokenizer ({note or 'too few single tokens'}).")
    P = next_token_dists(model, tok, M["prompts"], ids, progress=progress)
    other_raw = float(P[:, -1].mean())
    if conditional is None:
        conditional = other_raw > 0.3
    if conditional:
        P = _cond(P)
    lab = M["lab_idx"]
    L = len(M["labels"])
    B = torch.stack([P[lab == j].mean(0) for j in range(L)])
    R = B.sqrt()
    R = R / R.norm(dim=-1, keepdim=True)
    b = F.normalize(R.mean(0), dim=0)
    T = _sphere_log(R, b)                                  # tangent-plane coordinates of the centroids
    if M["topology"] == "grid2d":
        surf, _, _ = _surface(M["coords"], T, n=24, period=M.get("period2", 0.0))
        Yd = _sphere_exp(surf.reshape(-1, T.shape[1]), b).pow(2)
        u, v = M["uv"]
        near = [(int((u - c[0]).abs().argmin()), int((v - c[1]).abs().argmin())) for c in M["coords"].tolist()]
        Dy = _geodesic_grid(_sphere_exp(surf.reshape(-1, T.shape[1]), b).reshape(surf.shape) / math.sqrt(2), near,
                            M.get("period2", 0.0) > 0)
    else:
        curve, grid, ctrl, _ = _curve_1d(T, M["cyclic"], 300, M["ctrl_t"])
        Sy = _sphere_exp(curve, b)
        Yd = Sy.pow(2)                                     # dense behaviour curve as distributions
        Dy = _geodesic_1d(Sy / math.sqrt(2), grid, ctrl, M["cyclic"])   # Hellinger arc length
    iu = torch.triu_indices(L, L, 1)
    Dh = M["Dg"]
    r_geo = _pearson(Dh[iu[0], iu[1]], Dy[iu[0], iu[1]])
    r_lin = _pearson(M["Dc"][iu[0], iu[1]], hellinger(B[iu[0]], B[iu[1]]))
    Bc = B if conditional else B[:, :-1]
    acc = float((Bc.argmax(1) == torch.arange(L)).float().mean()) if len(fam.targets) == L else None
    return {"P": P, "B": B, "dense": Yd / Yd.sum(-1, keepdim=True), "Dy": Dy, "r_geo": r_geo, "r_lin": r_lin,
            "other": other_raw, "conditional": bool(conditional), "mds": _mds3(Dy), "mds_h": _mds3(Dh), "note": note,
            "ids": ids, "acc": acc, "targets": [t for t, _ in fam.targets]}


# ── steering comparison (Wurgaft et al. §4, App. A) ─────────────────────────

def manifold_point(M: dict[str, Any], a: int, b: int, t: float) -> torch.Tensor:
    """Point on M_h at intrinsic interpolation (1 − t) u_a + t u_b, in PCA coordinates (shortest arc if cyclic)."""
    if M["topology"] == "grid2d":
        u, v = M["uv"]
        ca, cb = M["coords"][a], M["coords"][b]
        c = (1 - t) * ca + t * cb
        if M.get("period2", 0) > 0:
            p = M["period2"]
            d = (cb[0] - ca[0] + p / 2) % p - p / 2
            c[0] = (ca[0] + t * d - float(u[0])) % p + float(u[0])
        S = M["surface"]
        x = (c[0] - u[0]) / (u[-1] - u[0]) * (S.shape[0] - 1)
        y = (c[1] - v[0]) / (v[-1] - v[0]) * (S.shape[1] - 1)
        x0, y0 = int(x.clamp(0, S.shape[0] - 1)), int(y.clamp(0, S.shape[1] - 1))
        x1, y1 = min(x0 + 1, S.shape[0] - 1), min(y0 + 1, S.shape[1] - 1)
        fx, fy = float(x) - x0, float(y) - y0
        return (S[x0, y0] * (1 - fx) * (1 - fy) + S[x1, y0] * fx * (1 - fy) + S[x0, y1] * (1 - fx) * fy
                + S[x1, y1] * fx * fy)
    grid, ctrl, curve = M["grid"], M["ctrl_t"], M["curve"]
    ua, ub = float(ctrl[a]), float(ctrl[b])
    if M["cyclic"]:
        d = (ub - ua + math.pi) % (2 * math.pi) - math.pi
        u = ua + t * d
        g0 = float(grid[0])
        u = (u - g0) % (2 * math.pi) + g0
    else:
        u = ua + t * (ub - ua)
    x = (u - float(grid[0])) / (float(grid[-1]) - float(grid[0])) * (curve.shape[0] - (0 if M["cyclic"] else 1))
    i0 = int(math.floor(x)) % curve.shape[0]
    i1 = (i0 + 1) % curve.shape[0] if M["cyclic"] else min(i0 + 1, curve.shape[0] - 1)
    fr = x - math.floor(x)
    return curve[i0] * (1 - fr) + curve[i1] * fr


@torch.no_grad()
def compare_paths(model, tok, M: dict[str, Any], Y: dict[str, Any], a: int, b: int, n_way: int = 11,
                  n_base: int = 6, seed: int = 0, progress=None) -> dict[str, Any]:
    """Steer base prompts along M_h (top-k PCA coordinates moved onto the curve, off-subspace residual kept) and along
    the linear chord between raw centroids (whole activation replaced); naturalness E_BC of each output trajectory
    = Σ_t D_BC(p_t, nearest point of M_y)."""
    g = torch.Generator().manual_seed(int(seed))
    n = len(M["prompts"])
    base = [M["prompts"][int(i)] for i in torch.randperm(n, generator=g)[: int(n_base)]]
    V, mu, lab, H = M["V"], M["mu"], M["lab_idx"], M["H"]
    ca, cb = H[lab == a].mean(0), H[lab == b].mean(0)
    ts = torch.linspace(0, 1, int(n_way)).tolist()
    out = {"ts": ts, "base": base}
    for kind in ("manifold", "linear"):
        traj = []
        for q, t in enumerate(ts):
            if kind == "manifold":
                tgt = manifold_point(M, a, b, t)

                def edit(h, b0, tgt=tgt):
                    z = (h - mu) @ V
                    return h + (tgt - z) @ V.T
            else:
                pt = (1 - t) * ca + t * cb

                def edit(h, b0, pt=pt):
                    return pt.expand_as(h).clone()
            P = next_token_dists(model, tok, base, Y["ids"], edit=edit, layer=M["layer"], site=M["site"])
            raw_other = float(P[:, -1].mean())
            traj.append(torch.cat([(_cond(P) if Y.get("conditional") else P).mean(0), torch.tensor([raw_other])]))
            if progress:
                progress(f"{kind} path · waypoint {q + 1}/{len(ts)}")
        T = torch.stack(traj)
        Pt, oth = T[:, :-1], T[:, -1]
        dist = bhattacharyya(Pt, Y["dense"]).min(1).values
        out[kind] = {"P": Pt, "dbc": dist, "E": float(dist.sum()), "other": oth}
    out["ratio"] = out["linear"]["E"] / max(out["manifold"]["E"], 1e-9)
    return out


# ── SAE readings (Bhalla et al.) ────────────────────────────────────────────

@torch.no_grad()
def restricted_r2(sae, X: torch.Tensor, max_k: int = 32, seeds: int = 3) -> dict[str, Any]:
    """Variance of the manifold points captured by k directions: geometric greedy over decoder atoms, statistical
    greedy over code contributions (z_i − ⟨z_i⟩) d_i, PCA (optimal), random orthogonal and random overcomplete
    dictionaries (mean of `seeds`); elbow = point farthest from the chord of the geometric curve."""
    Xc = (X - X.mean(0)).float()
    tot = float(Xc.pow(2).sum()) or 1e-12
    D = F.normalize(sae.W_dec.detach().float(), dim=-1)
    S2 = torch.linalg.svdvals(Xc) ** 2
    K = int(min(max_k, D.shape[0], Xc.shape[1]))

    def greedy_dirs(Dn: torch.Tensor) -> tuple[list[int], list[float]]:
        # R Dᵀ = X Dᵀ − (X Q)(Qᵀ Dᵀ): one big product up front, then rank-1 updates per chosen atom
        XD = Xc @ Dn.T
        XQ = torch.zeros(Xc.shape[0], 0)
        QD = torch.zeros(0, Dn.shape[0])
        Q = torch.zeros(Xc.shape[1], 0)
        ch, cur = [], []
        for _ in range(K):
            sc = (XD - XQ @ QD).pow(2).sum(0)
            if ch:
                sc[torch.tensor(ch)] = -1
            i = int(sc.argmax())
            ch.append(i)
            q = Dn[i] - Q @ (Q.T @ Dn[i])
            q = q / q.norm().clamp_min(1e-12)
            Q = torch.cat([Q, q[:, None]], 1)
            XQ = torch.cat([XQ, (Xc @ q)[:, None]], 1)
            QD = torch.cat([QD, (Dn @ q)[None]], 0)
            cur.append(float(XQ.pow(2).sum()) / tot)
        return ch, cur

    geo_f, geo = greedy_dirs(D)
    z = sae.encode(X.to(sae.W_enc.dtype)).float()
    act = (z > 0).any(0).nonzero().flatten()
    stat_f, stat = [], []
    if act.numel():
        Zc = z[:, act] - z[:, act].mean(0)
        Da = sae.W_dec.detach().float()[act] / max(1e-12, float(sae.cfg.input_scale))
        R = Xc.clone()
        used = torch.zeros(act.numel(), dtype=torch.bool)
        dn2 = Da.pow(2).sum(-1)
        for _ in range(min(K, act.numel())):
            gain = 2 * (Zc * (R @ Da.T)).sum(0) - Zc.pow(2).sum(0) * dn2
            gain[used] = -float("inf")
            j = int(gain.argmax())
            used[j] = True
            R = R - Zc[:, j: j + 1] * Da[j]
            stat_f.append(int(act[j]))
            stat.append(1 - float(R.pow(2).sum()) / tot)
    pca = [float(S2[: i + 1].sum()) / tot for i in range(K)]
    g = torch.Generator().manual_seed(0)
    ro, rc = torch.zeros(K), torch.zeros(K)
    for _s in range(int(seeds)):
        Qr, _ = torch.linalg.qr(torch.randn(Xc.shape[1], K, generator=g))
        ro += ((Xc @ Qr).pow(2).sum(0).cumsum(0) / tot)
        Dr = F.normalize(torch.randn(min(D.shape[0], 4 * Xc.shape[1]), Xc.shape[1], generator=g), dim=-1)
        rc += torch.tensor(greedy_dirs(Dr)[1])
    y = torch.tensor(geo)
    x = torch.arange(1, K + 1).float()
    p0, p1 = torch.tensor([1.0, float(y[0])]), torch.tensor([float(K), float(y[-1])])
    dvec = (p1 - p0) / (p1 - p0).norm().clamp_min(1e-12)
    pts = torch.stack([x, y], 1) - p0
    dist = (pts - (pts @ dvec)[:, None] * dvec).norm(dim=-1)
    return {"geo": geo, "geo_f": geo_f, "stat": stat, "stat_f": stat_f, "pca": pca, "rand_orth": (ro / seeds).tolist(),
            "rand_over": (rc / seeds).tolist(), "elbow": int(dist.argmax()) + 1}


def _smooth(y: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0 or y.shape[-1] < 3:
        return y
    r = int(3 * sigma)
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1).float() / sigma) ** 2)
    k = (k / k.sum()).reshape(1, 1, -1)
    return F.conv1d(F.pad(y.reshape(-1, 1, y.shape[-1]), (r, r), mode="replicate"), k).reshape(y.shape)


@torch.no_grad()
def sae_reading(sae, M: dict[str, Any], n_tuning: int = 16, max_k: int = 32, corpus_codes: torch.Tensor | None = None,
                tau: float = 0.2) -> dict[str, Any]:
    """Restricted R², tuning curves (mean code per label, Gaussian-smoothed, normalised, sorted by peak), support size
    (atoms firing on ≥ 10 % of points after a per-atom 10th-percentile magnitude filter), receptive-field spread,
    Ising couplings of the support and its signed cohesion ρ, and the resulting regime."""
    H, lab = M["H"], M["lab_idx"]
    L = len(M["labels"])
    rr = restricted_r2(sae, H, max_k=max_k)
    z = sae.encode(H.to(sae.W_enc.dtype)).float()
    feats = (rr["stat_f"] or rr["geo_f"])[: int(n_tuning)]
    tun = torch.stack([z[lab == j][:, feats].mean(0) for j in range(L)], 1) if feats else torch.zeros(0, L)
    sig = 3.0 if L >= 20 else (1.0 if L >= 8 else 0.0)
    tun = _smooth(tun, sig) if feats else tun
    tun = tun / tun.max(1, keepdim=True).values.clamp_min(1e-12) if feats else tun
    order = torch.argsort(tun.argmax(1)) if feats else torch.zeros(0, dtype=torch.long)
    # support: atoms that fire (above their own 10th-percentile magnitude) on ≥ 10 % of the manifold points; atoms
    # firing on ≥ 90 % of them encode what every prompt shares (the template), not the concept, and are set aside
    n = H.shape[0]
    fire = z > 0
    sup, shared = [], []
    for i in fire.sum(0).nonzero().flatten().tolist():
        v = z[fire[:, i], i]
        if v.numel() < min(30, max(3, n // 10)):
            continue
        thr = torch.quantile(v, 0.1)
        c = int((z[:, i] > thr).sum())
        if int(fire[:, i].sum()) >= 0.9 * n:
            shared.append(i)
        elif c >= 0.1 * n:
            sup.append(i)
    Zp = M["Z"]
    dmean = float(torch.pdist(Zp).mean()) if n > 1 else 1.0
    spreads = []
    for i in sup:
        pts = Zp[fire[:, i]]
        if pts.shape[0] > 1:
            spreads.append(float(torch.pdist(pts).mean()) / max(dmean, 1e-12))
    spread = float(torch.tensor(spreads).median()) if spreads else float("nan")
    J = rho = None
    if len(sup) >= 2:
        S = (z[:, sup] > 0).float()
        if corpus_codes is not None and corpus_codes.shape[1] == z.shape[1]:
            S = torch.cat([S, (corpus_codes[:, sup] > 0).float()])
        J = ising_plm(S)
        iu = torch.triu_indices(len(sup), len(sup), 1)
        jv = J[iu[0], iu[1]]
        nz = jv.abs() > 0.005
        rho = float(torch.sign(jv[nz]).mean()) if int(nz.sum()) else 0.0
    kM = int(M["dim90"])
    regime = "—"
    if rho is not None:
        if len(sup) <= 2 * kM and rho >= tau:
            regime = "capture"
        elif len(sup) > 2 * kM and rho <= -tau:
            regime = "shattering"
        elif len(sup) > 2 * kM:
            regime = "dilution"
        else:
            regime = "compact (mixed couplings)"
    # reading geometry from the group: activations projected on the span of the support's decoder rows
    proj_r2 = None
    if sup:
        Dg = F.normalize(sae.W_dec.detach().float()[sup], dim=-1)
        Qg, _ = torch.linalg.qr(Dg.T)
        P = (H - M["mu"]) @ Qg
        tgt = torch.tensor(M["values"]) if M["topology"] == "continuous" else lab.float()
        if M["cyclic"]:
            ang = (tgt * math.pi / 180.0) if M["topology"] == "continuous" else tgt * 2 * math.pi / L
            tgt = torch.stack([ang.cos(), ang.sin()], 1)
        elif M["topology"] == "grid2d":
            tgt = M["coords"][lab]
        proj_r2 = _ridge_r2(P, tgt)
    arg = z[:, sup].argmax(1) if sup else torch.zeros(n, dtype=torch.long)
    return {"rr": rr, "tuning": tun[order] if feats else tun, "tuning_f": [feats[int(i)] for i in order] if feats else [],
            "support": sup, "shared": shared, "spread": spread, "J": J, "rho": rho, "regime": regime, "kM": kM, "proj_r2": proj_r2,
            "argmax": [sup[int(i)] for i in arg] if sup else [], "sigma": sig}


def ising_plm(S: torch.Tensor, alpha: float = 0.01, iters: int = 200, max_rows: int = 4096) -> torch.Tensor:
    """Pseudo-likelihood Ising fit on binary codes S [n, m] (sae-manifold: L1 logistic regression of each atom on the
    others, α = 0.01 on the summed loss): logit_i = a_i + Σ_j b_ij s_j; J = (B + Bᵀ)/8 in ±1 spins (J_ij = b_ij/4,
    symmetrised). Proximal gradient (ISTA, step 1/L) on all atoms at once."""
    S = S.float()
    if S.shape[0] > max_rows:
        S = S[torch.randperm(S.shape[0], generator=torch.Generator().manual_seed(0))[: int(max_rows)]]
    n, m = S.shape
    off = 1.0 - torch.eye(m)
    Lc = 0.25 * float(torch.linalg.matrix_norm(S, 2)) ** 2 / n + 1e-6
    step, thr = 1.0 / Lc, float(alpha) / n / Lc
    Bm = torch.zeros(m, m)
    a = torch.logit(S.mean(0).clamp(1e-3, 1 - 1e-3))
    for _ in range(int(iters)):
        r = torch.sigmoid(a + S @ Bm.T) - S          # [n, m]
        gB = (r.T @ S) / n * off
        a = a - step * r.mean(0)
        Bm = Bm - step * gB
        Bm = torch.sign(Bm) * (Bm.abs() - thr).clamp_min(0)
    return (Bm + Bm.T) / 8.0


# ── unsupervised discovery (Bhalla et al. §6, App. E) ───────────────────────

@torch.no_grad()
def discover(codes: torch.Tensor, n_feats: int = 192, metric: str = "co-activation", min_count: int = 20,
             max_groups: int = 24, max_density: float = 0.05, seed: int = 0) -> dict[str, Any]:
    """Group SAE atoms by functional similarity (conditional co-activation, or Ising couplings; decoder cosine is
    the paper's failing baseline) with spectral clustering, the number of groups maximising modularity; each group's
    code covariance spectrum reports its dimensionality and spectral gap. Candidates: atoms firing on ≥ min_count
    tokens and at most max_density of them (very frequent atoms track generic tokens)."""
    from .sae_ops import kmeans

    Zb = codes > 0
    cnt = Zb.sum(0)
    dens = cnt.float() / codes.shape[0]
    cand = ((cnt >= min_count) & (dens <= float(max_density))).nonzero().flatten()
    if cand.numel() < 6:
        raise ValueError("Too few atoms fire often enough on this corpus (collect more activation tokens).")
    cand = cand[torch.argsort(cnt[cand], descending=True)][: int(n_feats)]
    S = Zb[:, cand].float()
    if metric.startswith("Ising"):
        A = ising_plm(S).clamp_min(0)
    else:
        co = S.T @ S
        c = S.sum(0).clamp_min(1)
        A = 0.5 * (co / c[:, None] + co / c[None, :])
        A.fill_diagonal_(0)
    A = A.clamp_min(0)
    if A.shape[0] > 24:      # keep each atom's strongest partners (k-NN graph), so communities stay local
        kk = 8
        idx = A.topk(kk, dim=1).indices
        Mk = torch.zeros_like(A).scatter_(1, idx, 1.0)
        A = A * ((Mk + Mk.T) > 0).float()
    d = A.sum(1).clamp_min(1e-9)
    Ln = torch.eye(A.shape[0]) - A / torch.sqrt(d[:, None] * d[None, :])
    w, Vv = torch.linalg.eigh(Ln)
    kmax = int(max(3, min(max_groups, A.shape[0] // 4)))
    best = (-2.0, 2, None)
    two_m = float(A.sum()) or 1.0
    deg = A.sum(1)
    for k in range(3, kmax + 1):          # spectral clustering; k maximises the modularity of the partition on A
        E = F.normalize(Vv[:, :k], dim=1)
        lb = kmeans(E, k, seed=seed)
        same = (lb[:, None] == lb[None, :]).float()
        q = float(((A - deg[:, None] * deg[None, :] / two_m) * same).sum() / two_m)
        if q > best[0]:
            best = (q, k, lb)
    _, k, labs = best
    groups = []
    for g in range(k):
        mem = cand[labs == g]
        if mem.numel() < 3:
            continue
        sub = codes[:, mem]
        rows = (sub > 0).any(1)
        if int(rows.sum()) < 10:
            continue
        X = sub[rows] - sub[rows].mean(0)
        ev = torch.linalg.svdvals(X) ** 2
        ev = ev / ev.sum().clamp_min(1e-12)
        within = float(A[labs == g][:, labs == g].mean())
        groups.append({"features": mem.tolist(), "tokens": int(rows.sum()), "ev": ev[:6].tolist(),
                       "dim": int((ev.cumsum(0) < 0.9).sum()) + 1,
                       "gap": float(ev[0] / ev[1]) if ev.numel() > 1 else float("inf"), "cohesion": within})
    groups.sort(key=lambda g: -g["cohesion"])
    return {"groups": groups, "k": k, "n_feats": int(cand.numel()), "metric": metric, "modularity": best[0]}


@torch.no_grad()
def group_projection(sae, acts: torch.Tensor, feats: list[int], max_pts: int = 1500) -> dict[str, Any]:
    """Tokens where any atom of the group fires, projected on the span of the group's decoder rows (the paper's
    best reading of geometry from a feature group), then onto its top-3 principal directions."""
    z = sae.encode(acts.to(sae.W_enc.dtype)).float()[:, feats]
    rows = (z > 0).any(1).nonzero().flatten()[: int(max_pts)]
    Dg = F.normalize(sae.W_dec.detach().float()[feats], dim=-1)
    Qg, _ = torch.linalg.qr(Dg.T)
    P = (acts[rows].float() - acts[rows].float().mean(0)) @ Qg
    U, S, Vh = torch.linalg.svd(P - P.mean(0), full_matrices=False)
    Y = (P - P.mean(0)) @ Vh[:3].T
    return {"rows": rows, "xyz": F.pad(Y, (0, max(0, 3 - Y.shape[1]))), "argmax": z[rows].argmax(1),
            "ev": (S ** 2 / (S ** 2).sum().clamp_min(1e-12))[:6].tolist()}


# ── layer scan ──────────────────────────────────────────────────────────────

@torch.no_grad()
def layer_scan(model, tok, fam: Family, rows, site: str = "resid_post", n_bins: int = 10, use_suffix: bool = True,
               max_rows: int = 240, k_pca: int = 64, layers: list[int] | None = None, Y: dict | None = None,
               progress=None) -> dict[str, Any]:
    """Per layer: linear readout R² of the concept, the share of centroid variance in 3 dimensions, and (with a
    behaviour manifold) the isometry score."""
    n_layers = locate(model).n_layers
    layers = layers or list(range(n_layers))
    prompts, *_ = prepare(fam, rows, n_bins, use_suffix, max_rows)
    acts = last_token_acts(model, tok, prompts, [(site, l) for l in layers], progress=progress)
    out = {"layers": layers, "decode": [], "planar": [], "iso": []}
    iu = None
    for l in layers:
        M = fit(model, tok, fam, rows, l, site, k_pca, n_bins, use_suffix, max_rows, H=acts[(site, l)])
        out["decode"].append(M["decode_r2"])
        out["planar"].append(float(sum(M["centroid_ev"][:3])))
        if Y is not None and Y["Dy"].shape[0] == len(M["labels"]):
            Lb = len(M["labels"])
            iu = torch.triu_indices(Lb, Lb, 1)
            out["iso"].append(_pearson(M["Dg"][iu[0], iu[1]], Y["Dy"][iu[0], iu[1]]))
    return out
