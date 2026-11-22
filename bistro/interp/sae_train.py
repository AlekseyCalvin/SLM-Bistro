"""CPU SAE training on activations of the live model, following SAELens (`training_saes.md`, the
`training_a_sparse_autoencoder` tutorial) and dictionary_learning (saprmarks; Karvonen's `dictionary_learning_demo`).

Activations are rescaled for training and the scale is folded into the weights afterwards:
`expected_average_only_in` (SAELens, Anthropic): E‖x‖ = √d; `unit_mean_squared_norm` (dictionary_learning,
arXiv 2408.05147 §3.1): E‖x‖² = 1; or none. Penalties are only comparable under the same normalization
(an L1 λ under √d scaling ≈ √d × the λ under unit scaling).

Objectives
- standard (SAELens `standard`, Anthropic April-2024 update): ReLU, decoder rows initialised at norm 0.1 and left
  unconstrained, W_enc = W_decᵀ;  L = ‖x − x̂‖² + λ Σᵢ fᵢ‖dᵢ‖
- gated (Rajamanoharan et al. 2024): f = 1[π_gate > 0] ⊙ ReLU(π_mag), W_mag = W_gate ⊙ exp(r_mag);
  L = ‖x − x̂‖² + λ Σᵢ ReLU(π_gate,ᵢ)‖dᵢ‖ + ‖x − (ReLU(π_gate) W_dec,frozen + b_dec,frozen)‖²
- TopK + AuxK (Gao et al. 2024): unit-norm decoder (gradient parallel to rows removed), k annealed from d to k
  over the first steps; AuxK: the k_aux = d/2 largest dead latents decode e = x − x̂, weighted α = 1/32 and
  min(n_dead / k_aux, 1), normalised by the residual variance (dictionary_learning)
- BatchTopK (Bussmann, Leask & Nanda 2024): the B·k largest activations of the batch; at inference a JumpReLU
  with θ = EMA of the smallest kept activation (SAELens, rate 0.01)
- Matryoshka BatchTopK (Bussmann et al. 2025): nested prefixes with dictionary_learning's group fractions
  1/32, 1/16, 1/8, 1/4, 1/2 + 1/32;  L = mean over prefixes ‖x − x̂_{1:m}‖² (+ AuxK)
- JumpReLU (Rajamanoharan et al. 2024): f = z·H(z − θ), θ trained directly (SAELens #494) and kept ≥ 0,
  rectangle-kernel straight-through gradients of bandwidth ε. Sparsity terms:
  step (DeepMind) λ‖f‖₀ · tanh (Anthropic, Jan 2025) λ Σ tanh(c fᵢ‖dᵢ‖), c = 4, optional pre-activation loss
  on dead latents · quadratic (Gemma Scope 2) λ · 2/k · (‖f‖₀ − k)² per token · target (dictionary_learning)
  λ (E‖f‖₀ / k − 1)², unit-norm decoder
- Relaxed Archetypal (RA-SAE, Fel et al. 2025, Fig. 5): TopK encoder, dictionary D = W C + Λ with C fixed K-Means
  centroids, W row-stochastic and ‖Λᵢ‖ ≤ δ
Schedule (both libraries): linear warm-up → constant → linear decay to 0 over the last 20 %; sparsity coefficients
warmed up linearly. b_dec starts at the geometric median of a sample (Weiszfeld). Training can start from the
loaded SAE (SAELens `from_pretrained_path`).
Data ("recursive" options): model activations; residuals x − SAE(x) of the loaded SAE (residual stack); or the loaded
SAE's decoder directions (Meta-SAE, Bussmann et al. 2024)."""
from __future__ import annotations

import json
import math
import os
import shutil
import threading
import time
from typing import Any, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

from .sae import SAE, SAEConfig

STOP = threading.Event()
TRAIN_ARCHS = ("relu", "gated", "topk", "batchtopk", "matryoshka", "jumprelu", "archetypal")
ARCH_LABELS = [("standard · ReLU + L1·‖d‖ (SAELens; Anthropic Apr-2024)", "relu"),
               ("gated (Rajamanoharan et al. 2024)", "gated"),
               ("TopK + AuxK (Gao et al. 2024)", "topk"),
               ("BatchTopK (Bussmann et al. 2024)", "batchtopk"),
               ("Matryoshka BatchTopK (Bussmann et al. 2025)", "matryoshka"),
               ("JumpReLU (Rajamanoharan et al. 2024)", "jumprelu"),
               ("Relaxed Archetypal (Fel et al. 2025)", "archetypal")]
TOPK_FAMILY = ("topk", "batchtopk", "matryoshka", "archetypal")
L1_FAMILY = ("relu", "gated")
JUMP_MODES = [("step · L0 (DeepMind)", "step"), ("tanh (Anthropic, Jan 2025)", "tanh"),
              ("quadratic · target L0 k (Gemma Scope 2)", "quadratic"),
              ("target · (L0/k − 1)² (dictionary_learning)", "target")]
NORMS = [("E‖x‖ = √d (SAELens, Anthropic)", "expected_average_only_in"),
         ("E‖x‖² = 1 (dictionary_learning)", "unit_mean_squared_norm"), ("none", "none")]
SAE_SCHEDULE = "sae · warm-up → constant → linear decay"
MATRYOSHKA_FRACTIONS = (1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2 + 1 / 32)


def rectangle(x: torch.Tensor) -> torch.Tensor:
    return ((x > -0.5) & (x < 0.5)).to(x)


class _Step(torch.autograd.Function):
    """H(z − θ); ∂/∂θ = −(1/ε)K((z − θ)/ε); ∂/∂z = −∂/∂θ only with ste_to_input (Anthropic), else 0 (DeepMind)."""

    @staticmethod
    def forward(ctx, z, theta, eps, ste_in):
        ctx.save_for_backward(z, theta)
        ctx.eps, ctx.ste_in = eps, ste_in
        return (z > theta).to(z.dtype)

    @staticmethod
    def backward(ctx, g):
        z, theta = ctx.saved_tensors
        ste = rectangle((z - theta) / ctx.eps) * g / ctx.eps
        return (ste if ctx.ste_in else None), -ste.sum(0), None, None


class _JumpReLU(torch.autograd.Function):
    """z·H(z − θ); ∂/∂z = H(z − θ) (+ STE term with ste_to_input); ∂/∂θ = −(θ/ε)K((z − θ)/ε)."""

    @staticmethod
    def forward(ctx, z, theta, eps, ste_in):
        ctx.save_for_backward(z, theta)
        ctx.eps, ctx.ste_in = eps, ste_in
        return z * (z > theta).to(z.dtype)

    @staticmethod
    def backward(ctx, g):
        z, theta = ctx.saved_tensors
        ste = (theta / ctx.eps) * rectangle((z - theta) / ctx.eps) * g
        gz = (z > theta).to(z.dtype) * g
        return (gz + ste if ctx.ste_in else gz), -ste.sum(0), None, None


def matryoshka_sizes(m: int) -> list[int]:
    """Cumulative prefix sizes from dictionary_learning's group fractions (last = m)."""
    out, acc = [], 0.0
    for f in MATRYOSHKA_FRACTIONS[:-1]:
        acc += f
        out.append(max(1, int(round(acc * m))))
    return sorted(set(out + [m]))


def auto_lr(arch: str, d_sae: int, jump_mode: str = "step") -> float:
    """Source learning rates: TopK family 2e-4/√(d_sae/2¹⁴) (dictionary_learning, Gao et al.); JumpReLU 7e-5
    (dictionary_learning); standard / gated 5e-5 (SAELens tutorial, dictionary_learning_demo)."""
    if arch in TOPK_FAMILY:
        return 2e-4 / math.sqrt(max(1, int(d_sae)) / 2 ** 14)
    if arch == "jumprelu":
        return 7e-5
    return 5e-5


def _unit_rows_(W: torch.Tensor):
    with torch.no_grad():
        W.div_(W.norm(dim=-1, keepdim=True).clamp_min(1e-8))


def _remove_parallel_grad(W: nn.Parameter):
    if W.grad is not None:
        Wn = F.normalize(W.detach(), dim=-1)
        W.grad -= (W.grad * Wn).sum(-1, keepdim=True) * Wn


@torch.no_grad()
def geometric_median(X: torch.Tensor, iters: int = 100, tol: float = 1e-6) -> torch.Tensor:
    """Weiszfeld iterations (dictionary_learning `geometric_median`, ≤ 100 steps)."""
    y = X.mean(0)
    for _ in range(int(iters)):
        w = 1.0 / (X - y).norm(dim=-1).clamp_min(1e-8)
        y2 = (w[:, None] * X).sum(0) / w.sum()
        if float((y2 - y).norm()) <= tol * (float(y.norm()) + 1e-12):
            return y2
        y = y2
    return y


@torch.no_grad()
def kmeans_centroids(X: torch.Tensor, k: int, iters: int = 8, chunk: int = 4096, seed: int = 0) -> torch.Tensor:
    """Lloyd K-Means (chunked assignments, empty clusters re-seeded from random points)."""
    g = torch.Generator().manual_seed(seed)
    N = X.shape[0]
    if N <= k:
        return X[torch.randint(0, N, (k,), generator=g)].clone()
    C = X[torch.randperm(N, generator=g)[:k]].clone()
    for _ in range(int(iters)):
        cn = C.pow(2).sum(-1)
        lab = torch.cat([(cn - 2 * X[a: a + chunk] @ C.T).argmin(1) for a in range(0, N, chunk)])
        S = torch.zeros_like(C).index_add_(0, lab, X)
        cnt = torch.bincount(lab, minlength=k).float()
        empty = cnt == 0
        C = S / cnt.clamp_min(1)[:, None]
        if empty.any():
            C[empty] = X[torch.randint(0, N, (int(empty.sum()),), generator=g)]
    return C


def _norm_scale(X: torch.Tensor, mode: str) -> float:
    d = X.shape[-1]
    if mode == "expected_average_only_in":
        return math.sqrt(d) / float(X.norm(dim=-1).mean().clamp_min(1e-9))
    if mode == "unit_mean_squared_norm":
        return 1.0 / math.sqrt(float(X.pow(2).sum(-1).mean().clamp_min(1e-18)))
    return 1.0


@torch.no_grad()
def _warm_start(sae: SAE, src: SAE, scale: float, log_theta=None):
    """Copy a loaded SAE into training coordinates x·scale (its own input scale and b_dec convention unfolded)."""
    if src.cfg.d_in != sae.cfg.d_in or src.cfg.d_sae != sae.cfg.d_sae:
        raise ValueError(f"The loaded SAE is {src.cfg.d_in}→{src.cfg.d_sae}; training asks for {sae.cfg.d_in}→{sae.cfg.d_sae}.")
    if getattr(src.cfg, "rescale_acts_by_decoder_norm", False):
        raise ValueError("Warm start from a TopK SAE with decoder-norm-rescaled activations is not supported.")
    r = scale / max(1e-12, float(src.cfg.input_scale))
    W = src.W_enc.detach().float() / r
    b = src.b_dec.detach().float() * r
    sae.W_enc.copy_(W)
    sae.W_dec.copy_(src.W_dec.detach().float() * r)
    sae.b_dec.copy_(b)
    be = src.b_enc.detach().float()
    sae.b_enc.copy_(be if src.cfg.apply_b_dec_to_input else be + b @ W)
    if src.cfg.architecture in ("jumprelu", "batchtopk", "matryoshka") and float(src.threshold.max()) > 0:
        sae.threshold.copy_(src.threshold.detach().float())
    for nm in ("b_gate", "r_mag", "b_mag"):
        if hasattr(src, nm) and hasattr(sae, nm):
            getattr(sae, nm).copy_(getattr(src, nm).detach().float())


def train_sae(X: torch.Tensor, arch: str = "batchtopk", d_sae: int = 4096, k: int = 32, sparsity: float = 1.0,
              lr: float = 0.0, batch_tokens: int = 1024, epochs: float = 4.0, optimizer: str = "adam",
              scheduler: str = SAE_SCHEDULE, warmup: float = 0.01, seed: int = 0, meta: dict[str, Any] | None = None,
              log_every: int = 10, delta: float = 1.0, jump_mode: str = "step", bandwidth: float = 0.05,
              theta0: float = 0.0, decay: float = 0.2, sparsity_warmup: float = 0.05, k_anneal: float = 0.01,
              normalize: str = "expected_average_only_in", beta1: float = 0.9, pre_act: float = 0.0,
              ste_to_input: bool = False, aux_alpha: float = 1 / 32, init_from: SAE | None = None
              ) -> Iterator[dict[str, Any]]:
    """Generator: yields progress dicts {step, steps, fvu, l0, dead, lr, aux, done, sae} and finally the SAE.
    lr ≤ 0 selects the source default (`auto_lr`); theta0 ≤ 0 starts each JumpReLU θ at the (1 − k/M) quantile of
    its initial pre-activations (a CPU-budget start near L0 = k)."""
    from ..optimizers import build_custom_optimizer_and_scheduler

    STOP.clear()
    torch.manual_seed(seed)
    arch = arch if arch in TRAIN_ARCHS else "batchtopk"
    X = X.float()
    N, d = X.shape
    scale = _norm_scale(X, normalize)
    Xs = X * scale
    meta = dict(meta or {})
    cfg = SAEConfig(d_in=d, d_sae=int(d_sae), architecture=("topk" if arch == "archetypal" else arch), k=int(k),
                    hook_site=meta.get("site", "resid_post"), hook_layer=int(meta.get("layer", 0)),
                    hook_name=meta.get("hook_name", ""), model_name=meta.get("model_name", ""),
                    apply_b_dec_to_input=True, input_scale=1.0, source="bistro-trained",
                    dataset=meta.get("dataset", ""), context_size=int(meta.get("context_size", 0)),
                    group_sizes=matryoshka_sizes(int(d_sae)) if arch == "matryoshka" else [])
    sae = SAE(cfg)
    unit_dec = arch in ("topk", "batchtopk", "matryoshka") or (arch == "jumprelu" and jump_mode == "target")
    with torch.no_grad():
        W = torch.empty(cfg.d_sae, d)
        nn.init.kaiming_uniform_(W)
        W = F.normalize(W, dim=-1) * (1.0 if unit_dec or arch == "archetypal" else 0.1)   # SAELens decoder_init_norm
        sae.W_dec.copy_(W)
        sae.W_enc.copy_(W.T.clone())
        samp = Xs[torch.randperm(N, generator=torch.Generator().manual_seed(seed))[: min(N, 4096)]]
        sae.b_dec.copy_(geometric_median(samp))
        sae.threshold.fill_(0.0)
        if arch == "gated":
            sae.b_enc.zero_()
    if init_from is not None:
        _warm_start(sae, init_from, scale)
    theta = None
    if arch == "jumprelu":
        with torch.no_grad():
            if init_from is not None and float(sae.threshold.max()) > 0:
                th0 = sae.threshold.clone()
            elif float(theta0) > 0:
                th0 = torch.full((cfg.d_sae,), float(theta0))
            else:
                pre0 = (samp - sae.b_dec) @ sae.W_enc + sae.b_enc
                q = 1.0 - min(0.5, max(1, int(k or 32)) / cfg.d_sae)
                th0 = torch.quantile(pre0, q, dim=0).clamp_min(1e-3)
        theta = nn.Parameter(th0.float())
        sae.register_parameter("threshold_train", theta)
    for p in sae.parameters():
        p.requires_grad_(True)
    if arch == "gated":
        sae.b_enc.requires_grad_(False)
    arch_W = arch_L = C_arch = None
    if arch == "archetypal":
        # archetypes live where the decoder works: in x − b_dec
        C_arch = kmeans_centroids(Xs - sae.b_dec.detach(), cfg.d_sae, seed=seed)
        arch_W = nn.Parameter(torch.eye(cfg.d_sae, C_arch.shape[0]))
        arch_L = nn.Parameter(torch.zeros(cfg.d_sae, d))
        sae.register_parameter("archetypal_W", arch_W)
        sae.register_parameter("archetypal_relax", arch_L)
        sae.W_dec.requires_grad_(False)
        with torch.no_grad():
            sae.W_dec.copy_(C_arch)
            sae.W_enc.copy_((C_arch / C_arch.pow(2).sum(-1, keepdim=True).clamp_min(1e-9)).T)
            xs = samp - sae.b_dec
            pre = xs @ sae.W_enc
            v, i = torch.topk(pre, min(int(k or 32), cfg.d_sae), dim=-1)
            xh0 = torch.zeros_like(pre).scatter(-1, i, F.relu(v)) @ C_arch
            sae.W_enc.mul_(float((xs * xh0).sum() / xh0.pow(2).sum().clamp_min(1e-12)))
    bs = max(64, min(int(batch_tokens), N))
    steps = max(1, int(math.ceil(N / bs) * float(epochs)))
    lr = float(lr) if lr and float(lr) > 0 else auto_lr(arch, cfg.d_sae, jump_mode)
    params = [p for p in sae.parameters() if p.requires_grad]
    opt_key = (optimizer or "adam").split()[0].lower()
    sch = None
    if opt_key == "adam":
        opt = torch.optim.Adam(params, lr=lr, betas=(float(beta1), 0.999))
        opt_desc = f"Adam(β=({float(beta1):g}, 0.999), lr={lr:.2e})"
    else:
        opt, sch, opt_desc = build_custom_optimizer_and_scheduler(
            sae, optimizer, lr, weight_decay=0.0, total_steps=steps, warmup_ratio=warmup,
            scheduler_name=scheduler if scheduler != SAE_SCHEDULE else "constant")
        if opt is None:
            opt = torch.optim.Adam(params, lr=lr, betas=(float(beta1), 0.999))
            opt_desc = f"Adam(lr={lr:.2e})"
        if scheduler == SAE_SCHEDULE:
            sch = None
    if scheduler == SAE_SCHEDULE:
        w_steps = max(1, int(round(float(warmup) * steps)))
        d_start = int(round((1.0 - float(decay)) * steps)) if float(decay) > 0 else steps
        d_start = max(d_start, w_steps)

        def _lam(s: int) -> float:
            f = min(1.0, (s + 1) / w_steps)
            if s >= d_start:
                f *= max(0.0, (steps - s) / max(1, steps - d_start))
            return f
        sch = torch.optim.lr_scheduler.LambdaLR(opt, _lam)
        opt_desc += f" · warm-up {w_steps} · decay from {d_start}"
    elif sch is None and opt_key == "adam":
        from transformers import get_scheduler

        hf = scheduler.split()[0] if scheduler.split()[0] in ("linear", "cosine", "constant", "constant_with_warmup") else "constant"
        sch = get_scheduler(hf, optimizer=opt, num_warmup_steps=max(1, int(float(warmup) * steps)), num_training_steps=steps)
        opt_desc += f" · {hf}"
    since_fired = torch.zeros(cfg.d_sae)
    dead_window = max(4 * bs, min(N // 2, 100_000))
    k_aux = max(1, d // 2)
    k_end = max(1, int(round(float(k_anneal) * steps)))
    k0 = min(d, cfg.d_sae)
    theta_ema = None
    sw = max(1, int(round(float(sparsity_warmup) * steps)))
    gs = cfg.group_sizes or [cfg.d_sae]
    t0 = time.time()
    perm = torch.randperm(N)
    pi = 0
    hist: dict[str, list[float]] = {"fvu": [], "l0": [], "dead": []}
    step = 0
    for step in range(1, steps + 1):
        if STOP.is_set():
            break
        if pi + bs > N:
            perm = torch.randperm(N)
            pi = 0
        x = Xs[perm[pi: pi + bs]]
        pi += bs
        dead = since_fired > dead_window
        xc = x - sae.b_dec
        pre = xc @ sae.W_enc + sae.b_enc
        aux = torch.zeros(())
        lam = float(sparsity) * min(1.0, step / sw)
        if arch == "archetypal":
            with torch.no_grad():   # projections of Fig. 5: W ∈ Ω (row-stochastic), ‖Λᵢ‖ ≤ δ
                Wp = F.relu(arch_W)
                arch_W.data = Wp / (Wp.sum(-1, keepdim=True) + 1e-8)
                arch_L.data *= torch.clamp(float(delta) / arch_L.norm(dim=-1, keepdim=True).clamp_min(1e-12), max=1.0)
            Wd = arch_W @ C_arch + arch_L
        else:
            Wd = sae.W_dec
        kt = cfg.k
        if arch in ("topk", "batchtopk", "matryoshka") and step <= k_end and k_end > 1:
            kt = max(cfg.k, int(round(k0 - (k0 - cfg.k) * (step - 1) / (k_end - 1))))
        pi_gate = None
        if arch == "relu":
            f = F.relu(pre)
        elif arch == "gated":
            pi_gate = pre + sae.b_gate
            mag = F.relu(pre * torch.exp(sae.r_mag) + sae.b_mag)
            f = (pi_gate > 0).to(mag.dtype) * mag
        elif arch in ("topk", "archetypal"):
            v, i = torch.topk(pre, min(kt, cfg.d_sae), dim=-1)
            f = torch.zeros_like(pre).scatter(-1, i, F.relu(v))
        elif arch in ("batchtopk", "matryoshka"):
            r = F.relu(pre)
            flat = r.reshape(-1)
            v, i = torch.topk(flat, min(kt * r.shape[0], flat.numel()))
            f = torch.zeros_like(flat).scatter(0, i, v).view_as(r)
            if step > k_end:
                with torch.no_grad():
                    pos = f[f > 0]
                    if pos.numel():
                        mn = float(pos.min())
                        theta_ema = mn if theta_ema is None else 0.99 * theta_ema + 0.01 * mn
        else:
            f = _JumpReLU.apply(pre, theta, float(bandwidth), bool(ste_to_input))
        if arch == "matryoshka":
            rec = 0.0
            xh = None
            for m_j in gs:
                xh = f[:, :m_j] @ Wd[:m_j] + sae.b_dec
                rec = rec + (xh - x).pow(2).sum(-1).mean()
            rec = rec / len(gs)
        else:
            xh = f @ Wd + sae.b_dec
            rec = (xh - x).pow(2).sum(-1).mean()
        loss = rec
        dn = Wd.norm(dim=-1)
        if arch == "relu":
            loss = loss + lam * (f * dn).sum(-1).mean()
        elif arch == "gated":
            loss = loss + lam * (F.relu(pi_gate) * dn).sum(-1).mean()
            xg = F.relu(pi_gate) @ Wd.detach() + sae.b_dec.detach()
            aux = (xg - x).pow(2).sum(-1).mean()
            loss = loss + aux
        elif arch == "jumprelu":
            if jump_mode == "tanh":
                sp = torch.tanh(4.0 * f * dn).sum(-1).mean()
            else:
                l0t = _Step.apply(pre, theta, float(bandwidth), bool(ste_to_input)).sum(-1)
                tk = float(max(1, cfg.k))
                if jump_mode == "quadratic":
                    sp = (2.0 / tk * (l0t - tk).pow(2)).mean()
                elif jump_mode == "target":
                    sp = (l0t.mean() / tk - 1.0).pow(2)
                else:
                    sp = l0t.mean()
            loss = loss + lam * sp
            if float(pre_act) > 0 and bool(dead.any()):
                loss = loss + float(pre_act) * ((theta - pre).relu() * dead.to(pre.dtype) * dn).sum(-1).mean()
        if arch in TOPK_FAMILY and int(dead.sum()) > 0:
            e = (x - xh).detach()
            pa = F.relu(pre)[:, dead]
            ka = min(k_aux, pa.shape[1])
            v, i = torch.topk(pa, ka, dim=-1)
            eh = torch.zeros_like(pa).scatter(-1, i, v) @ Wd[dead]
            aux = (eh - e).pow(2).sum(-1).mean() / (e - e.mean(0)).pow(2).sum(-1).mean().clamp_min(1e-9)
            aux = aux * min(1.0, float(dead.sum()) / k_aux)
            loss = loss + float(aux_alpha) * aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if unit_dec:
            _remove_parallel_grad(sae.W_dec)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if sch is not None:
            try:
                sch.step()
            except Exception:
                pass
        with torch.no_grad():
            if unit_dec:
                _unit_rows_(sae.W_dec.data)
            if theta is not None:
                theta.data.clamp_(min=0.0)
            fired = (f > 0).any(0)
            since_fired += bs
            since_fired[fired] = 0
        if step % log_every == 0 or step == steps or step == 1:
            with torch.no_grad():
                fvu = float((x - xh).pow(2).sum() / (x - x.mean(0)).pow(2).sum().clamp_min(1e-9))
                l0v = float((f > 0).float().sum(-1).mean())
                dfrac = float((since_fired > dead_window).float().mean())
            hist["fvu"].append(fvu)
            hist["l0"].append(l0v)
            hist["dead"].append(dfrac)
            yield {"step": step, "steps": steps, "fvu": fvu, "l0": l0v, "dead": dfrac, "aux": float(aux.detach()),
                   "lr": float(opt.param_groups[0]["lr"]), "elapsed": time.time() - t0, "hist": hist, "opt": opt_desc,
                   "done": False}
    # ── finalise: fold the input scale, set inference thresholds, freeze ──
    with torch.no_grad():
        if arch == "archetypal":
            Wp = F.relu(arch_W)
            Wp = Wp / (Wp.sum(-1, keepdim=True) + 1e-8)
            Lc = arch_L * torch.clamp(float(delta) / arch_L.norm(dim=-1, keepdim=True).clamp_min(1e-12), max=1.0)
            sae.W_dec.copy_(Wp @ C_arch + Lc)       # the dictionary is stored materialised; inference is TopK
            del sae.archetypal_W, sae.archetypal_relax
            sae.cfg.notes = f"RA-SAE dictionary D = W C + Λ (δ = {float(delta):g}, {C_arch.shape[0]} K-Means centroids)"
        if arch in ("batchtopk", "matryoshka"):
            sae.threshold.fill_(float(theta_ema) if theta_ema is not None else 0.0)
        if arch == "jumprelu":
            sae.threshold.copy_(theta.detach())
            del sae.threshold_train
            sae.cfg.notes = f"JumpReLU · {jump_mode} sparsity · bandwidth {float(bandwidth):g}"
        # Fold the activation scale into the weights (SAELens `fold_activation_norm_scaling_factor`):
        # (x·s − b) W_enc = (x − b/s)(s·W_enc),  (f W_dec + b)/s = f (W_dec/s) + b/s
        sae.W_enc.mul_(scale)
        sae.W_dec.div_(scale)
        sae.b_dec.div_(scale)
        sae.cfg.input_scale = 1.0
        sae.cfg.normalize_activations = "none"
        sae.cfg.architecture = "topk" if arch == "archetypal" else arch
    for p in sae.parameters():
        p.requires_grad_(False)
    sae.eval()
    yield {"step": step, "steps": steps, "done": True, "sae": sae, "hist": hist, "opt": opt_desc,
           "elapsed": time.time() - t0, "scale": scale, "theta": theta_ema, "stopped": STOP.is_set(), "lr": lr}


def save_trained(sae: SAE, out_dir: str, density: torch.Tensor | None = None, card: str = "") -> str:
    """SAELens layout (+ `sparsity.safetensors` with log₁₀ feature density, as SAELens training writes)."""
    from safetensors.torch import save_file

    shutil.rmtree(out_dir, ignore_errors=True)
    sae.save(out_dir)
    if density is not None:
        save_file({"sparsity": torch.log10(density.float().clamp_min(1e-10))}, os.path.join(out_dir, "sparsity.safetensors"))
    if card:
        with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as f:
            f.write(card)
    return out_dir


def model_card(sae: SAE, base: str, metrics: dict[str, float], data_note: str) -> str:
    c = sae.cfg
    met = "\n".join(f"| {k} | {v:.4f} |" for k, v in metrics.items() if isinstance(v, (int, float)))
    return f"""---
library_name: saelens
tags:
- sparse-autoencoder
- small-lm-bistro
- {c.architecture}
base_model: {base}
---

# {c.architecture} SAE · `{base}` · {c.hook_site}.{c.hook_layer} · {c.d_sae} latents

Trained on CPU in **Small LM Bistro** (SAE · COANALYSIS). Files follow the SAELens layout:
`cfg.json`, `sae_weights.safetensors` (`W_enc [d_in, d_sae]`, `W_dec [d_sae, d_in]`, `b_enc`, `b_dec`, `threshold`),
`sparsity.safetensors` (log₁₀ feature density) and `bistro_sae.json`.

- d_in = {c.d_in}, d_sae = {c.d_sae}, k = {c.k}; the training-time activation scale is folded into the weights
- data: {data_note}

| metric | value |
|---|---|
{met}
"""


def push_folder(folder: str, repo: str, token: str, private: bool = True, message: str = "Upload SAE") -> str:
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    if "/" not in repo:
        repo = f"{api.whoami().get('name', 'user')}/{repo}"
    api.create_repo(repo_id=repo, repo_type="model", private=bool(private), exist_ok=True)
    api.upload_folder(repo_id=repo, folder_path=folder, repo_type="model", commit_message=message)
    return f"https://huggingface.co/{repo}"
