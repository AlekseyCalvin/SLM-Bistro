"""Published SAE training recipes (values as given by each source; `lr = 0` means the trainer's source default,
`auto_lr`). Each recipe fills the Train SAE controls; the tuning advisor reads the same table.

Sources: SAELens `docs/training_saes.md` and `tutorials/training_a_sparse_autoencoder.ipynb` (decoderesearch);
dictionary_learning trainers (saprmarks) and `dictionary_learning_demo/demo_config.py` (Karvonen); Anthropic
"Circuits Updates" April 2024 and January 2025; Gemma Scope 2 technical paper."""
from __future__ import annotations

from collections import OrderedDict
from typing import Any

# controls a recipe may set → defaults (what "none" restores)
FIELDS: dict[str, Any] = dict(arch="batchtopk", expansion=0, k=32, lam=1.0, lr=0.0, normalize="expected_average_only_in",
                              jump_mode="step", bandwidth=0.05, theta0=0.0, pre_act=0.0, ste_in=False, warmup=0.01,
                              decay=0.2, s_warmup=0.05, k_anneal=0.01, beta1=0.9, batch=1024)

SAE_RECIPES: "OrderedDict[str, dict[str, Any]]" = OrderedDict([
    ("SAELens tutorial · standard L1 (TinyStories-1L mlp_out)", dict(
        arch="relu", expansion=16, lam=5.0, lr=5e-5, normalize="expected_average_only_in", warmup=0.0, decay=0.2,
        s_warmup=0.05, batch=4096,
        model="roneneldan/TinyStories-1Layer-21M", site="mlp_out", layer=0, corpus="tinystories", ctx=512,
        src="SAELens tutorial: blocks.0.hook_mlp_out, d_sae = 16·1024, l1 5, lr 5e-5, l1 warm-up 5 %, lr decay 20 %, "
            "4096-token batches → ≈ 86 % CE recovered at L0 ≈ 85 after 30k steps")),
    ("SAELens · BatchTopK (SOTA, easy)", dict(
        arch="batchtopk", expansion=16, k=100, lr=0.0, normalize="expected_average_only_in", warmup=0.01, decay=0.2,
        src="SAELens BatchTopKTrainingSAEConfig: k = 100 by default; saved as JumpReLU (θ = EMA of the smallest kept "
            "activation)")),
    ("dictionary_learning · BatchTopK (demo default)", dict(
        arch="batchtopk", expansion=16, k=80, lr=0.0, normalize="unit_mean_squared_norm", warmup=0.004, decay=0.2,
        k_anneal=0.01,
        src="dictionary_learning_demo: target L0 ∈ {80, 160}, 1000 warm-up steps, decay from 80 %, k annealed over the "
            "first 1 %, b_dec at the geometric median, AuxK α = 1/32; trainer lr = 2e-4/√(d_sae/2¹⁴) (the demo "
            "fixes 5e-5 for 244k steps)")),
    ("dictionary_learning · TopK (Gao et al.)", dict(
        arch="topk", expansion=16, k=80, lr=0.0, normalize="unit_mean_squared_norm", warmup=0.004, decay=0.2,
        k_anneal=0.01,
        src="Gao et al. 2024 via dictionary_learning: unit-norm decoder, W_enc = W_decᵀ, AuxK (k_aux = d/2, α = 1/32)")),
    ("dictionary_learning · Matryoshka BatchTopK", dict(
        arch="matryoshka", expansion=16, k=80, lr=0.0, normalize="unit_mean_squared_norm", warmup=0.004, decay=0.2,
        k_anneal=0.01,
        src="Bussmann et al. 2025: group fractions 1/32, 1/16, 1/8, 1/4, 1/2+1/32, equal weights; narrow inner levels "
            "can cause feature hedging (arXiv 2505.11756)")),
    ("Anthropic Jan-2025 · JumpReLU tanh (SAELens)", dict(
        arch="jumprelu", expansion=16, lam=5.0, lr=0.0, normalize="expected_average_only_in", jump_mode="tanh",
        bandwidth=2.0, theta0=0.1, pre_act=3e-6, ste_in=True, s_warmup=1.0, decay=0.2, warmup=0.01,
        src="SAELens docs: l0_coefficient 5, tanh scale 4, bandwidth 2, θ₀ 0.1, pre-act loss 3e-6, L0 warm-up over all "
            "steps, lr decay over the last 20 %, expected_average_only_in")),
    ("DeepMind · JumpReLU step (SAELens)", dict(
        arch="jumprelu", expansion=16, lam=5.0, lr=0.0, normalize="expected_average_only_in", jump_mode="step",
        bandwidth=0.01, theta0=0.01, s_warmup=0.05, decay=0.2,
        src="SAELens docs: l0_coefficient 5, bandwidth 0.01, θ₀ 0.01; needs ≳ 2B tokens — raise bandwidth and θ₀ if L0 "
            "does not fall")),
    ("Gemma Scope 2 · JumpReLU quadratic L0 (SAELens)", dict(
        arch="jumprelu", expansion=16, k=30, lam=5.0, lr=0.0, normalize="expected_average_only_in",
        jump_mode="quadratic", bandwidth=0.01, theta0=0.01, s_warmup=0.05, decay=0.2,
        src="SAELens docs: target_l0 30, l0_coefficient 5 (pull toward the target), bandwidth 0.01, θ₀ 0.01")),
    ("dictionary_learning · JumpReLU (target L0)", dict(
        arch="jumprelu", expansion=16, k=80, lam=1.0, lr=7e-5, normalize="unit_mean_squared_norm", jump_mode="target",
        bandwidth=0.001, theta0=0.001, beta1=0.0, s_warmup=0.02, warmup=0.004, decay=0.2,
        src="dictionary_learning JumpReluTrainer: λ((L0/target) − 1)², bandwidth 0.001, θ₀ 0.001, Adam β = (0, 0.999), "
            "lr 7e-5, unit-norm decoder")),
    ("Anthropic Apr-2024 · standard L1 (dictionary_learning)", dict(
        arch="relu", expansion=16, lam=0.03, lr=5e-5, normalize="unit_mean_squared_norm", warmup=0.004, decay=0.2,
        s_warmup=0.02,
        src="StandardTrainerAprilUpdate: decoder rows at norm 0.1, unconstrained, L1 weighted by ‖dᵢ‖; demo sweeps "
            "λ ∈ {0.012 … 0.06} under E‖x‖² = 1")),
    ("Rajamanoharan 2024 · gated (dictionary_learning)", dict(
        arch="gated", expansion=16, lam=0.024, lr=5e-5, normalize="unit_mean_squared_norm", warmup=0.004, decay=0.2,
        s_warmup=0.02,
        src="Gated SAE: gate/magnitude paths sharing W_gate, auxiliary reconstruction through ReLU(π_gate) with a frozen "
            "decoder; demo sweeps λ ∈ {0.012 … 0.08} under E‖x‖² = 1")),
])
NONE = "none (keep current settings)"


def recipe_values(label: str, d_in: int = 0) -> dict[str, Any] | None:
    """Field values of a recipe (d_sae resolved from its expansion factor when d_in is known)."""
    r = SAE_RECIPES.get(label)
    if r is None:
        return None
    out = {k: r.get(k, v) for k, v in FIELDS.items()}
    out["d_sae"] = int(r["expansion"]) * int(d_in) if d_in and r.get("expansion") else 0
    for k in ("model", "site", "layer", "corpus", "ctx", "src"):
        if k in r:
            out[k] = r[k]
    return out
