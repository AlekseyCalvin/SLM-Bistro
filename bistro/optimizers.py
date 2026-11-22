"""Comprehensive Optimizer, LR Scheduler, Meta-Wrapper, and Empirical Landscape Arena powered by pytorch-optimizer.

Provides:
- Access to all 127+ optimizers in `pytorch-optimizer` (Muon, AdaMuon, NorMuon, AdamMini, GaLore, Fira, Conda,
  ALICE, APOLLO, CAME, GrokFastAdamW, StableSPAM, Lion, Tiger, AdEMAMix, ADOPT, EmoNavi, Ranger21, Ranger25,
  Gravity, AdamWSN/SNSM, SpectralSphere/SSO, SOAP, Shampoo, ScalableShampoo, Kron, Prodigy, ScheduleFreeAdamW, etc.)
- Pure-CPU Quantized & Sparse-State Optimizers (`adamw_8bit_cpu`, `adamw_4bit_cpu`, `microadam`, `cosmos`, `sophiag`)
- ALSO (`also`): Adam with negative momentum plus distributionally robust per-row loss weights
- Meta-Optimizer Wrappers (`Lookahead`, `OrthoGrad`, `TRAC`) and Gradient Centralization (`use_gc`)
- 16 Learning Rate Schedulers (`rex`, `warmup_stable_decay`, `chebyshev`, `one_cycle`, `cosine_annealing_with_warm_restart`, etc.)
- Interactive 2D Empirical Optimizer Trajectory & Convergence Visualizer (Rosenbrock, Rastrigin, Beale, Saddle-Valley)
"""
import html
import inspect
import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Optimizer

try:
    import pytorch_optimizer as po
    HAS_PYTORCH_OPTIMIZER = True
except Exception:
    po = None  # type: ignore
    HAS_PYTORCH_OPTIMIZER = False


# ── Pure-CPU Custom Memory-Saving & Experimental Optimizers ───────────────────

def _stochastic_round_to_bf16(x: torch.Tensor) -> torch.Tensor:
    """Round fp32 -> bf16 stochastically so small updates to bf16 weights are not silently rounded away."""
    noise = torch.randint_like(x, 0, 1 << 16, dtype=torch.int32)
    bits = (x.contiguous().view(torch.int32) + noise) & -65536
    return bits.view(torch.float32).to(torch.bfloat16)


class CPUBlockwiseQuantizedAdamW(Optimizer):
    """Pure-CPU 8-bit or 4-bit blockwise quantized state AdamW (requires zero CUDA / bitsandbytes).

    Each block of `block_size` values gets its own absmax scale. Values are coded with a square-root companding map
    (decode: x = absmax · (q/qmax)²), like the dynamic maps of 8-bit optimizers, so small moments keep precision.
    The second moment is stored as √v (same dynamic range as m) and a nonzero √v never rounds to 0, which would blow
    up `m / √v`. 4-bit states are packed two per byte. bf16 weights are updated with stochastic rounding.
    """

    _GAMMA = 2.0

    def __init__(
        self,
        params,
        lr: float = 2e-4,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        bits: int = 8,
        block_size: int | None = None,
    ):
        if bits not in (4, 8):
            raise ValueError("bits must be 4 or 8")
        block_size = int(block_size or (256 if bits == 8 else 128))
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, bits=bits, block_size=block_size)
        super().__init__(params, defaults)

    @classmethod
    def _quantize(cls, t: torch.Tensor, bits: int, block: int, signed: bool) -> tuple[torch.Tensor, torch.Tensor]:
        flat = t.detach().to(torch.float32).flatten()
        pad = (-flat.numel()) % block
        if pad:
            flat = torch.nn.functional.pad(flat, (0, pad))
        blk = flat.view(-1, block)
        absmax = blk.abs().amax(dim=1, keepdim=True).clamp(min=1e-30)
        qmax = float(2 ** (bits - 1) - 1) if signed else float(2 ** bits - 1)
        q = ((blk.abs() / absmax).pow(1.0 / cls._GAMMA) * qmax).round_()
        if signed:
            q = q * blk.sign()
            q = (q + (8 if bits == 4 else 0)).to(torch.uint8 if bits == 4 else torch.int8)
        else:
            q = torch.where(blk > 0, q.clamp(min=1.0), q).to(torch.uint8)
        q = q.flatten()
        if bits == 4:
            q = q[0::2] | (q[1::2] << 4)
        return q, absmax.flatten()

    @classmethod
    def _dequantize(cls, q: torch.Tensor, absmax: torch.Tensor, bits: int, block: int, signed: bool, like: torch.Tensor) -> torch.Tensor:
        # `Optimizer.load_state_dict` casts state to the param's float dtype on resume; integer codes survive exactly
        q = q.to(torch.int8 if (signed and bits == 8) else torch.uint8)
        absmax = absmax.to(torch.float32)
        if bits == 4:
            q = torch.stack((q & 0x0F, q >> 4), dim=1).flatten()
        y = q.to(torch.float32)
        if signed and bits == 4:
            y = y - 8.0
        qmax = float(2 ** (bits - 1) - 1) if signed else float(2 ** bits - 1)
        y = (y / qmax).view(-1, block)
        x = y.abs().pow(cls._GAMMA) * absmax.view(-1, 1)
        if signed:
            x = x * y.sign()
        return x.flatten()[: like.numel()].view_as(like)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            bits = group["bits"]
            block = group["block_size"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.detach().to(torch.float32)
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    m = torch.zeros_like(grad)
                    r = torch.zeros_like(grad)
                else:
                    m = self._dequantize(state["m_q"], state["m_s"], bits, block, True, grad)
                    r = self._dequantize(state["v_q"], state["v_s"], bits, block, False, grad)

                state["step"] += 1
                t = state["step"]
                v = r.square_()
                m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                r = v.sqrt_()

                bc1 = 1.0 - beta1 ** t
                bc2_sqrt = math.sqrt(1.0 - beta2 ** t)
                update = (m / bc1) / (r / bc2_sqrt + eps)

                if p.dtype == torch.bfloat16:
                    w = p.detach().to(torch.float32)
                    if wd != 0.0:
                        w.mul_(1.0 - lr * wd)
                    w.add_(update, alpha=-lr)
                    p.copy_(_stochastic_round_to_bf16(w))
                else:
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(update.to(p.dtype), alpha=-lr)

                state["m_q"], state["m_s"] = self._quantize(m, bits, block, True)
                state["v_q"], state["v_s"] = self._quantize(r, bits, block, False)
        return loss


class CPUMicroAdam(Optimizer):
    """MicroAdam: Sparse Top-k% gradient selection with error-feedback residual & quantized INT8 moments on CPU."""

    def __init__(
        self,
        params,
        lr: float = 2e-4,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        density: float = 0.10,
    ):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, density=density)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            density = group["density"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.detach().to(torch.float32)
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["err_q"] = torch.zeros_like(grad, dtype=torch.int8)
                    state["err_s"] = torch.tensor(1e-6, dtype=torch.float32)
                    state["m"] = torch.zeros_like(grad, dtype=torch.bfloat16)
                    state["v"] = torch.zeros_like(grad, dtype=torch.bfloat16)

                state["step"] += 1
                t = state["step"]
                # Add error feedback residual
                acc = grad + state["err_q"].to(torch.float32) * state["err_s"]
                flat = acc.flatten()
                k = max(1, int(flat.numel() * density))
                if k < flat.numel():
                    _, idx = torch.topk(flat.abs(), k, sorted=False)
                    sparse_g = torch.zeros_like(flat)
                    sparse_g.scatter_(0, idx, flat.gather(0, idx))
                    sparse_g = sparse_g.view_as(grad)
                else:
                    sparse_g = acc

                # Update quantized error residual
                rem = acc - sparse_g
                r_scale = rem.abs().max().clamp(min=1e-12) / 127.0
                state["err_q"] = torch.clamp(torch.round(rem / r_scale), -127, 127).to(torch.int8)
                state["err_s"] = r_scale

                m = state["m"].to(torch.float32).mul_(beta1).add_(sparse_g, alpha=1.0 - beta1)
                v = state["v"].to(torch.float32).mul_(beta2).addcmul_(sparse_g, sparse_g, value=1.0 - beta2)
                state["m"] = m.to(torch.bfloat16)
                state["v"] = v.to(torch.bfloat16)

                if wd != 0.0:
                    p.data.mul_(1.0 - lr * wd)
                m_hat = m / (1.0 - beta1 ** t)
                v_hat = v / (1.0 - beta2 ** t)
                p.data.add_((m_hat / (v_hat.sqrt().add_(eps))).to(p.dtype), alpha=-lr)
        return loss


class CPUSophiaG(Optimizer):
    """SophiaG: First-order compatible Gauss-Newton-Bartlett diagonal Hessian clipped optimizer."""

    def __init__(
        self,
        params,
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.965, 0.99),
        rho: float = 0.04,
        weight_decay: float = 0.01,
        eps: float = 1e-12,
    ):
        defaults = dict(lr=lr, betas=betas, rho=rho, weight_decay=weight_decay, eps=eps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            rho = group["rho"]
            wd = group["weight_decay"]
            eps = group["eps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.detach().to(torch.float32)
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["m"] = torch.zeros_like(g)
                    state["h"] = torch.zeros_like(g)
                state["step"] += 1
                m, h = state["m"], state["h"]
                m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                # GNB diagonal curvature estimate from empirical Fisher
                h.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                if wd != 0.0:
                    p.data.mul_(1.0 - lr * wd)
                ratio = (m / torch.clamp(rho * h, min=eps)).clamp(-1.0, 1.0)
                p.data.add_(ratio.to(p.dtype), alpha=-lr)
        return loss


class CPUCOSMOS(Optimizer):
    """COSMOS: Hybrid Low-Rank Eigen-Subspace SOAP + Newton-Schulz Orthogonalized Muon Momentum."""

    def __init__(
        self,
        params,
        lr: float = 5e-4,
        betas: tuple[float, float] = (0.9, 0.98),
        ns_steps: int = 4,
        weight_decay: float = 0.01,
        eps: float = 1e-8,
    ):
        defaults = dict(lr=lr, betas=betas, ns_steps=ns_steps, weight_decay=weight_decay, eps=eps)
        super().__init__(params, defaults)

    @staticmethod
    def _newton_schulz_orthogonalize(G: torch.Tensor, steps: int = 4) -> torch.Tensor:
        a, b, c = (3.4445, -4.7750, 2.0315)
        X = G.to(torch.float32)
        norm = X.norm().clamp(min=1e-7)
        X = X / norm
        transposed = X.size(0) > X.size(1)
        if transposed:
            X = X.T
        for _ in range(steps):
            A = X @ X.T
            B = b * A + c * (A @ A)
            X = a * X + B @ X
        if transposed:
            X = X.T
        return X

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            ns_steps = group["ns_steps"]
            wd = group["weight_decay"]
            eps = group["eps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.detach().to(torch.float32)
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["m"] = torch.zeros_like(g)
                    state["v"] = torch.zeros_like(g)
                state["step"] += 1
                t = state["step"]
                m, v = state["m"], state["v"]
                m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                if wd != 0.0:
                    p.data.mul_(1.0 - lr * wd)
                if g.ndim == 2 and min(g.shape) >= 4:
                    ortho = self._newton_schulz_orthogonalize(m, steps=ns_steps)
                    rms_scale = math.sqrt(max(g.size(0), g.size(1))) * 0.2
                    adaptive = (m / (1.0 - beta1 ** t)) / ((v / (1.0 - beta2 ** t)).sqrt().add_(eps))
                    update = 0.5 * (ortho * rms_scale) + 0.5 * adaptive
                else:
                    update = (m / (1.0 - beta1 ** t)) / ((v / (1.0 - beta2 ** t)).sqrt().add_(eps))
                p.data.add_(update.to(p.dtype), alpha=-lr)
        return loss


class CPUALSO(Optimizer):
    """ALSO, Adaptive Loss Scaling Optimizer (Feoktistov et al. 2025, Algorithm 5): an Adam step on the negative-momentum
    gradient ĝ = (1+α)·g_t − α·g_{t−1} + τθ, plus mirror ascent on one weight π_i per training row (KL-pulled toward
    uniform), so rows that keep a high loss gain weight (distributionally robust training).

    The trainer scales each row's loss by c·π_i (`weights`) and reports the row losses (`observe`). Until `attach` is
    called (DPO, packed rows, the optimizer arena) π stays uniform and this is Adam with negative momentum.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-3,
        alpha: float = 1.0,
        pi_lr: float = 0.1,
        pi_decay: float = 0.01,
    ):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, alpha=alpha)
        super().__init__(params, defaults)
        self.alpha, self.pi_lr, self.pi_decay = float(alpha), float(pi_lr), float(pi_decay)
        self.pi: torch.Tensor | None = None
        self._p_prev: torch.Tensor | None = None
        self._seen: list[tuple[torch.Tensor, torch.Tensor]] = []

    def attach(self, n_rows: int) -> None:
        n = max(1, int(n_rows))
        self.pi = torch.full((n,), 1.0 / n)
        self._p_prev = torch.zeros(n)

    def weights(self, idx: torch.Tensor) -> torch.Tensor:
        # c·π_i: exactly 1 for every row while π is uniform
        return self.pi[idx.detach().cpu().long()] * self.pi.numel()

    def observe(self, idx: torch.Tensor, row_losses: torch.Tensor) -> None:
        self._seen.append((idx.detach().cpu().long().flatten(), row_losses.detach().float().cpu().flatten()))

    def _step_pi(self) -> None:
        if self.pi is None or not self._seen:
            return
        p = torch.zeros_like(self.pi)
        for idx, loss in self._seen:
            p.index_add_(0, idx, loss)
        self._seen.clear()
        p_hat = p * (1.0 + self.alpha) - self._p_prev * self.alpha
        self._p_prev = p
        # KL-prox ascent step toward π̂ = uniform, in closed form (reference `ALSO._update_pi`); log π̂ is a constant
        # that the softmax ignores, so the pull toward uniform is the division by 1 + γπ·λ
        eta, lam = self.pi_lr, self.pi_decay
        self.pi = torch.softmax((self.pi.clamp_min(1e-30).log() + eta * p_hat) / (1.0 + eta * lam), dim=0)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps, wd, a = group["eps"], group["weight_decay"], group["alpha"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.detach().to(torch.float32).clone()
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["g_prev"] = torch.zeros_like(g)
                    state["m"] = torch.zeros_like(g)
                    state["v"] = torch.zeros_like(g)
                w = p.detach().to(torch.float32)
                g_hat = g.mul(1.0 + a).sub_(state["g_prev"], alpha=a)
                if wd != 0.0:
                    g_hat.add_(w, alpha=wd)  # τθ inside the adaptive step, as in the paper (L2, not decoupled)
                state["g_prev"] = g
                state["step"] += 1
                t = state["step"]
                m, v = state["m"], state["v"]
                m.mul_(beta1).add_(g_hat, alpha=1.0 - beta1)
                v.mul_(beta2).addcmul_(g_hat, g_hat, value=1.0 - beta2)
                update = (m / (1.0 - beta1 ** t)) / ((v / (1.0 - beta2 ** t)).sqrt_().add_(eps))
                if p.dtype == torch.bfloat16:
                    p.copy_(_stochastic_round_to_bf16(w.add_(update, alpha=-lr)))
                else:
                    p.add_(update.to(p.dtype), alpha=-lr)
        self._step_pi()
        return loss

    def state_dict(self) -> dict[str, Any]:
        sd = super().state_dict()
        if self.pi is not None:
            sd["also_pi"] = {"pi": self.pi.clone(), "p_prev": self._p_prev.clone()}
        return sd

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        state_dict = dict(state_dict)
        extra = state_dict.pop("also_pi", None)
        super().load_state_dict(state_dict)
        # restored only onto the same row set (a resumed run on a different dataset starts from uniform)
        if extra is not None and self.pi is not None and extra["pi"].numel() == self.pi.numel():
            self.pi, self._p_prev = extra["pi"].float(), extra["p_prev"].float()


# ── Curated + Full Optimizer & Scheduler Lists ────────────────────────────────

FEATURED_OPTIMIZERS = [
    # Memory Savers & Quantized States
    "adafactor",
    "adamw_8bit_cpu",
    "adamw_4bit_cpu",
    "microadam",
    "adammini",
    "galore",
    "fira",
    "conda",
    "alice",
    "apollo",
    "apollodqn",
    "came",
    "adalomo",
    "lomo",
    "sm3",
    "lorarite",
    "adalite",
    # Muon, Orthogonal, Spectral & Second-Order
    "muon",
    "adamuon",
    "normuon",
    "cosmos",
    "spectralsphere",
    "soap",
    "shampoo",
    "scalableshampoo",
    "kron",
    "sophiag",
    "splus",
    "scion",
    "scionlight",
    # Grokking, Momentum & Modern LLM
    "grokfastadamw",
    "stablespam",
    "spam",
    "stableadamw",
    "ademamix",
    "simplifiedademamix",
    "adopt",
    "lion",
    "tiger",
    "mars",
    "also",
    "grams",
    "focus",
    "adan",
    "signsgd",
    # Experimental & Auto-LR
    "emonavi",
    "emolynx",
    "emofact",
    "ranger21",
    "ranger25",
    "ranger",
    "gravity",
    "adamwsn",
    "prodigy",
    "dadaptadam",
    "dadaptlion",
    "schedulefreeadamw",
    "schedulefreeradam",
    "adamw",
    "radam",
    "lamb",
    "madgrad",
    "novograd",
    "yogi",
    "sgd",
]


def get_all_optimizer_choices() -> list[str]:
    out = list(FEATURED_OPTIMIZERS)
    if HAS_PYTORCH_OPTIMIZER:
        try:
            for o in po.get_supported_optimizers():
                name = o if isinstance(o, str) else getattr(o, "__name__", str(o))
                if name not in out:
                    out.append(name)
        except Exception:
            pass
    return out


OPTIMIZER_CHOICES = get_all_optimizer_choices()

SCHEDULER_CHOICES = [
    "cosine",
    "linear",
    "rex (Reflected Exponential)",
    "warmup_stable_decay (WSD)",
    "chebyshev",
    "cosine_annealing_with_warmup",
    "cosine_annealing_with_warm_restart",
    "one_cycle",
    "poly",
    "proportion",
    "cyclic",
    "constant",
    "constant_with_warmup",
]

META_WRAPPER_CHOICES = [
    "none",
    "Lookahead (k=5, α=0.5)",
    "OrthoGrad (Orthogonal Gradients)",
    "TRAC (Parameter-Free Meta-Tuner)",
]


def _apply_gradient_centralization(model: nn.Module):
    """Attach a lightweight hook to centralize 2D+ gradients (zero-mean per output channel)."""
    def _gc_hook(grad: torch.Tensor):
        if grad is not None and grad.ndim >= 2:
            return grad - grad.mean(dim=tuple(range(1, grad.ndim)), keepdim=True)
        return grad

    for p in model.parameters():
        if p.requires_grad and p.ndim >= 2:
            p.register_hook(_gc_hook)


def build_custom_optimizer_and_scheduler(
    model: nn.Module,
    optimizer_name: str,
    learning_rate: float,
    weight_decay: float = 0.01,
    total_steps: int = 20,
    warmup_ratio: float = 0.1,
    scheduler_name: str = "cosine",
    meta_wrapper: str = "none",
    use_gc: bool = False,
    embedding_learning_rate: float = 0.0,
    also_pi_lr: float = 0.1,
    also_pi_kl: float = 0.01,
    optimizer_params: dict | None = None,
) -> tuple[Optimizer | None, Any | None, str]:
    """Instantiate any of the 130+ optimizers, meta-wrappers, and schedulers for SFT/CPT/DPO/Decision trainers.
    Supports differential `embedding_learning_rate` for Continued Pretraining (CPT) on `embed_tokens` & `lm_head`.
    """
    opt_key = (optimizer_name or "adafactor").split()[0].lower().strip()
    lr = float(learning_rate)
    emb_lr = float(embedding_learning_rate) if (embedding_learning_rate and float(embedding_learning_rate) > 0.0) else 0.0
    wd = float(weight_decay)
    tot_steps = max(1, int(total_steps or 20))
    warmup_steps = max(0, int(tot_steps * float(warmup_ratio)))

    if use_gc:
        _apply_gradient_centralization(model)

    trainable_named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    trainable = [p for _, p in trainable_named]
    if not trainable:
        return None, None, "none"

    # Partition body vs embedding/lm_head parameters when `embedding_learning_rate > 0` (CPT)
    emb_params = [p for n, p in trainable_named if any(k in n for k in ("embed_tokens", "lm_head", "wte", "wpe"))]
    body_params = [p for n, p in trainable_named if not any(k in n for k in ("embed_tokens", "lm_head", "wte", "wpe"))]
    if emb_lr > 0.0 and emb_params and body_params:
        param_input: Any = [
            {"params": body_params, "lr": lr, "weight_decay": wd},
            {"params": emb_params, "lr": emb_lr, "weight_decay": 0.0},
        ]
    else:
        param_input = trainable

    opt: Optimizer | None = None

    def construct(cls, *args, **defaults):
        if optimizer_params is None:
            return cls(*args, **defaults)
        supplied = dict(optimizer_params)
        signature = inspect.signature(cls).parameters
        unknown = set(supplied) - (set(signature) - {'params', 'model', 'optimizer', 'lr'})
        if unknown:
            raise ValueError(f"{cls.__name__} has no setting {', '.join(sorted(unknown))}.")
        defaults.update(supplied)
        return cls(*args, **defaults)

    # 1. Built-in Pure-CPU Quantized / Sparse / Custom Optimizers
    if opt_key == "adamw_8bit_cpu":
        opt = construct(CPUBlockwiseQuantizedAdamW, param_input, lr=lr, weight_decay=wd, bits=8)
    elif opt_key == "adamw_4bit_cpu":
        opt = construct(CPUBlockwiseQuantizedAdamW, param_input, lr=lr, weight_decay=wd, bits=4)
    elif opt_key == "microadam":
        opt = construct(CPUMicroAdam, param_input, lr=lr, weight_decay=wd, density=0.10)
    elif opt_key == "sophiag":
        opt = construct(CPUSophiaG, param_input, lr=lr, weight_decay=wd)
    elif opt_key == "cosmos":
        opt = construct(CPUCOSMOS, param_input, lr=lr, weight_decay=wd)
    elif opt_key == "also":
        opt = construct(CPUALSO, param_input, lr=lr, weight_decay=wd, pi_lr=float(also_pi_lr), pi_decay=float(also_pi_kl))
    elif opt_key in ("adamw_torch", "adamw") and not HAS_PYTORCH_OPTIMIZER:
        opt = construct(torch.optim.AdamW, param_input, lr=lr, weight_decay=wd)

    if opt is None and opt_key.startswith('torch_'):
        cls = next((getattr(torch.optim, n) for n in dir(torch.optim) if n.lower() == opt_key[6:]), None)
        if cls is None:
            raise ValueError(f'Unknown PyTorch optimizer {opt_key}')
        args = {'lr': lr}
        if 'weight_decay' in inspect.signature(cls).parameters:
            args['weight_decay'] = wd
        opt = construct(cls, param_input, **args)

    # 2. Load from `pytorch-optimizer`
    if opt is None and HAS_PYTORCH_OPTIMIZER:
        try:
            lookup = "adamw" if opt_key == "adamw_torch" else opt_key
            opt_cls = po.load_optimizer(lookup)
            sig = inspect.signature(opt_cls.__init__).parameters

            if lookup in ("muon", "adamuon", "normuon", "distributedmuon"):
                p_2d = [p for p in trainable if p.ndim >= 2]
                p_1d = [p for p in trainable if p.ndim < 2]
                groups = []
                if p_2d:
                    groups.append({"params": p_2d, "use_muon": True})
                if p_1d:
                    groups.append({"params": p_1d, "use_muon": False})
                opt = construct(opt_cls, groups, lr=lr, weight_decay=wd)
            elif lookup in ("galore", "fira", "conda"):
                p_2d = [p for p in trainable if p.ndim == 2]
                p_other = [p for p in trainable if p.ndim != 2]
                groups = []
                if p_2d:
                    groups.append({
                        "params": p_2d,
                        "rank": min(16, max(2, min(p_2d[0].shape) // 2)),
                        "update_proj_gap": max(5, tot_steps // 4),
                        "scale": 0.25,
                        "projection_type": "std",
                    })
                if p_other:
                    groups.append({"params": p_other})
                opt = construct(opt_cls, groups, lr=lr, weight_decay=wd)
            elif lookup == "alice":
                p_2d = [p for p in trainable if p.ndim == 2]
                p_other = [p for p in trainable if p.ndim != 2]
                r_val = min(16, max(2, min(p_2d[0].shape) // 2)) if p_2d else 8
                groups = []
                if p_2d:
                    groups.append({"params": p_2d, "rank": r_val, "leading_basis": max(1, r_val // 2), "update_interval": 10})
                if p_other:
                    groups.append({"params": p_other})
                opt = construct(opt_cls, groups, lr=lr, weight_decay=wd)
            elif lookup == "spectralsphere":
                p_2d = [p for p in trainable if p.ndim == 2]
                opt = construct(opt_cls, p_2d if p_2d else trainable, lr=lr, weight_decay=wd)
            elif lookup == "adammini":
                cfg = getattr(model, "config", None)
                n_emb = getattr(cfg, "hidden_size", 1024)
                n_hd = getattr(cfg, "num_attention_heads", 16)
                opt = construct(opt_cls, model, lr=lr, weight_decay=wd, num_embeds=n_emb, num_heads=n_hd)
            elif lookup in ("adalomo", "lomo"):
                opt = construct(opt_cls, model, lr=lr)
            elif lookup == "ranger21":
                opt = construct(opt_cls, trainable, num_iterations=tot_steps, lr=lr, weight_decay=wd)
            elif lookup == "bsam":
                opt = construct(opt_cls, param_input, num_data=tot_steps * 4, lr=lr, weight_decay=wd)
            else:
                kw: dict[str, Any] = {"lr": lr}
                if "weight_decay" in sig:
                    kw["weight_decay"] = wd
                opt = construct(opt_cls, param_input, **kw)
        except Exception:
            if optimizer_params is not None:
                raise
            opt = None

    if opt is None and optimizer_params is not None:
        raise ValueError(f'Optimizer {opt_key!r} could not be constructed; no substitute was used.')
    if opt is None:
        # Fallback to PyTorch AdamW
        opt = construct(torch.optim.AdamW, param_input, lr=lr, weight_decay=wd)

    # 3. Apply Meta-Optimizer Wrapper (Lookahead / OrthoGrad / TRAC) if requested
    base_tag = type(opt).__name__
    mw = (meta_wrapper or "none").lower()
    wrapper_tag = ""
    if HAS_PYTORCH_OPTIMIZER and mw != "none":
        try:
            if "lookahead" in mw:
                from pytorch_optimizer.optimizer.lookahead import Lookahead
                opt = Lookahead(opt, k=5, alpha=0.5)
                wrapper_tag = "+Lookahead"
            elif "orthograd" in mw:
                from pytorch_optimizer.optimizer.orthograd import OrthoGrad
                opt = OrthoGrad(opt)
                wrapper_tag = "+OrthoGrad"
            elif "trac" in mw:
                from pytorch_optimizer.optimizer.trac import TRAC
                opt = TRAC(opt)
                wrapper_tag = "+TRAC"
        except Exception:
            pass

    if hasattr(opt, "train") and callable(getattr(opt, "train")):
        try:
            opt.train()
        except Exception:
            pass

    # 4. One constructor is shared by real runs and schedule previews.
    sched_raw = (scheduler_name or "cosine").split()[0].lower().strip()
    sched = build_lr_scheduler(opt, sched_raw, lr, tot_steps, warmup_ratio)

    gc_tag = "+GC" if use_gc else ""
    emb_tag = f", emb_lr={emb_lr:.1e}" if (emb_lr > 0.0 and emb_params) else ""
    summary = f"{base_tag}{wrapper_tag}{gc_tag} (lr={lr:.2e}{emb_tag}, sched={sched_raw})"
    return opt, sched, summary


def build_lr_scheduler(opt, name, lr, steps, warmup_ratio=0.0):
    """Installed schedulers, with their current constructor names; never silently substitute a curve."""
    name = (name or 'cosine').split()[0].lower()
    steps = max(1, int(steps))
    warm = max(0, min(steps - 1, int(steps * float(warmup_ratio))))
    from transformers import get_scheduler
    if name in ('cosine', 'linear', 'constant', 'constant_with_warmup'):
        return get_scheduler(name, optimizer=opt, num_warmup_steps=warm, num_training_steps=steps)
    if name == 'cyclic':
        return torch.optim.lr_scheduler.CyclicLR(opt, base_lr=lr * .01, max_lr=lr,
            step_size_up=max(1, steps // 4), step_size_down=max(1, steps // 4), cycle_momentum=False)
    if name == 'one_cycle':
        return torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, cycle_momentum=False)
    if name == 'cosine_annealing_with_warm_restart':
        return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=max(1, steps // 2), eta_min=lr * .01)
    if name == 'proportion':
        raise ValueError('Proportion maps a learning rate to another value; it is not a learning-rate scheduler.')
    if not HAS_PYTORCH_OPTIMIZER:
        raise ValueError(f'{name} needs pytorch-optimizer.')
    cls = po.load_lr_scheduler(name)
    if name == 'rex':
        return cls(opt, total_steps=steps, max_lr=lr, min_lr=lr * .01)
    if name == 'warmup_stable_decay':
        decay = max(1, steps // 4)
        return cls(opt, num_warmup_steps=warm, num_stable_steps=max(0, steps - warm - decay),
                   num_decay_steps=decay, min_lr_ratio=.05)
    if name == 'chebyshev':
        return cls(opt, num_epochs=steps)
    if name == 'cosine_annealing_with_warmup':
        return cls(opt, first_cycle_steps=steps, max_lr=lr, min_lr=lr * .01, warmup_steps=warm)
    if name == 'poly':
        return cls(opt, t_max=steps, max_lr=lr, min_lr=lr * .01, warmup_steps=warm)
    raise ValueError(f'Unknown learning-rate schedule {name!r}.')


# ── Empirical 2D Optimizer Landscape & Trajectory Arena (SVG) ─────────────────

def _eval_surface(surface: str, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    s = (surface or "rosenbrock").lower()
    if "rastrigin" in s:
        return 20.0 + (x ** 2 - 10.0 * torch.cos(2.0 * math.pi * x)) + (y ** 2 - 10.0 * torch.cos(2.0 * math.pi * y))
    if "beale" in s:
        return (1.5 - x + x * y) ** 2 + (2.25 - x + x * (y ** 2)) ** 2 + (2.625 - x + x * (y ** 3)) ** 2
    if "saddle" in s:
        return 0.4 * ((x - 1.0) ** 2) - 0.35 * (y ** 2) + 0.15 * ((x - 1.0) ** 4 + y ** 4) + 1.0
    # Default: Rosenbrock banana valley
    return (1.0 - x) ** 2 + 50.0 * ((y - x ** 2) ** 2)


def _surface_domain(surface: str) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Return (x_range, y_range, start_xy, goal_xy)."""
    s = (surface or "rosenbrock").lower()
    if "rastrigin" in s:
        return (-2.2, 2.2), (-2.2, 2.2), (-1.75, 1.65), (0.0, 0.0)
    if "beale" in s:
        return (-1.5, 4.0), (-1.5, 2.0), (-1.0, 1.5), (3.0, 0.5)
    if "saddle" in s:
        return (-1.5, 2.5), (-2.0, 2.0), (1.0, 0.02), (1.0, 1.08)
    return (-1.8, 1.8), (-0.8, 2.2), (-1.4, 1.6), (1.0, 1.0)


def run_optimizer_arena_svg(
    opt_list: list[str],
    surface_name: str = "Rosenbrock Banana Valley",
    lr: float = 0.015,
    steps: int = 90,
) -> tuple[str, str]:
    """Run an empirical 2D optimization benchmark across selected optimizers and render dual SVG charts + summary."""
    chosen_opts = [o.strip() for o in (opt_list or ["adamw", "muon", "grokfastadamw", "emonavi"]) if o.strip()][:5]
    if not chosen_opts:
        chosen_opts = ["adamw", "muon", "lion"]

    steps = max(15, min(250, int(steps or 90)))
    lr = max(1e-5, float(lr or 0.015))
    (xmin, xmax), (ymin, ymax), (x0, y0), (gx, gy) = _surface_domain(surface_name)

    palette = ["#c1272d", "#3ecfe0", "#d4af37", "#7ee081", "#ff8552"]
    trajectories: dict[str, list[tuple[float, float, float]]] = {}
    timings_ms: dict[str, float] = {}

    for opt_name in chosen_opts:
        # Use a tiny 2x2 matrix parameter whose [0,0] and [0,1] represent (x, y) so 2D matrix optimizers like Muon/SSO work too!
        W = nn.Parameter(torch.tensor([[x0, y0], [0.0, 0.0]], dtype=torch.float32))
        dummy_mod = nn.Module()
        dummy_mod.register_parameter("W", W)
        opt, _, _ = build_custom_optimizer_and_scheduler(
            dummy_mod,
            optimizer_name=opt_name,
            learning_rate=lr,
            weight_decay=0.0,
            total_steps=steps,
            scheduler_name="constant",
        )
        pts: list[tuple[float, float, float]] = []
        t0 = time.perf_counter()
        for _ in range(steps):
            if opt is not None:
                opt.zero_grad()
            cx, cy = W[0, 0], W[0, 1]
            loss = _eval_surface(surface_name, cx, cy)
            pts.append((float(cx.detach()), float(cy.detach()), max(1e-9, float(loss.detach()))))
            loss.backward()
            if W.grad is not None:
                W.grad.data.clamp_(-25.0, 25.0)
            if opt is not None:
                opt.step()
            with torch.no_grad():
                W[0, 0].clamp_(xmin, xmax)
                W[0, 1].clamp_(ymin, ymax)
        timings_ms[opt_name] = (time.perf_counter() - t0) * 1000.0
        trajectories[opt_name] = pts

    # Render dual-panel SVG: Left = 2D Landscape Heatmap/Grid + Trajectories, Right = Log10(Loss) Convergence
    W_svg, H_svg = 680, 240
    l_x, l_y, l_w, l_h = 36, 28, 280, 184
    r_x, r_y, r_w, r_h = 364, 28, 292, 184

    def _map_xy(xv: float, yv: float) -> tuple[float, float]:
        px = l_x + ((xv - xmin) / max(1e-6, xmax - xmin)) * l_w
        py = l_y + l_h - ((yv - ymin) / max(1e-6, ymax - ymin)) * l_h
        return px, py

    # Sample background contour grid cells (16x12)
    grid_cells = []
    nx, ny = 18, 14
    cw, ch = l_w / nx, l_h / ny
    for ix in range(nx):
        for iy in range(ny):
            xv = xmin + (ix + 0.5) / nx * (xmax - xmin)
            yv = ymin + (iy + 0.5) / ny * (ymax - ymin)
            val = float(_eval_surface(surface_name, torch.tensor(xv), torch.tensor(yv)))
            norm_v = min(1.0, max(0.0, math.log10(max(1e-3, val) + 1.0) / 3.5))
            alpha = round(0.06 + 0.24 * (1.0 - norm_v), 2)
            gx_p = l_x + ix * cw
            gy_p = l_y + l_h - (iy + 1) * ch
            grid_cells.append(
                f'<rect x="{gx_p:.1f}" y="{gy_p:.1f}" width="{cw + 0.4:.1f}" height="{ch + 0.4:.1f}" fill="#6e6236" fill-opacity="{alpha}"/>'
            )

    sx_p, sy_p = _map_xy(x0, y0)
    gx_p, gy_p = _map_xy(gx, gy)

    # Compute global log10 loss range for right panel
    all_log_l = [math.log10(max(1e-8, p[2])) for pts in trajectories.values() for p in pts]
    min_ll = min(all_log_l) if all_log_l else -4.0
    max_ll = max(max(all_log_l) if all_log_l else 2.0, min_ll + 0.5)

    traj_polys = []
    conv_polys = []
    legend_items = []
    summary_lines = [f"=== OPTIMIZER ARENA · {surface_name.upper()} ({steps} steps, lr={lr}) ==="]

    for idx, (opt_name, pts) in enumerate(trajectories.items()):
        col = palette[idx % len(palette)]
        # Left trajectory polyline
        t_coords = []
        for xv, yv, _ in pts:
            px, py = _map_xy(xv, yv)
            t_coords.append(f"{px:.1f},{py:.1f}")
        end_x, end_y = _map_xy(pts[-1][0], pts[-1][1])
        traj_polys.append(
            f'<polyline fill="none" stroke="{col}" stroke-width="2.2" stroke-opacity="0.92" points="{" ".join(t_coords)}"/>'
            f'<circle cx="{end_x:.1f}" cy="{end_y:.1f}" r="3.5" fill="{col}" stroke="#131013" stroke-width="1"/>'
        )
        # Right convergence polyline
        c_coords = []
        for s_i, (_, _, lv) in enumerate(pts):
            ll = math.log10(max(1e-8, lv))
            cx_p = r_x + (s_i / max(1, len(pts) - 1)) * r_w
            cy_p = r_y + r_h - ((ll - min_ll) / max(1e-5, max_ll - min_ll)) * r_h
            c_coords.append(f"{cx_p:.1f},{cy_p:.1f}")
        conv_polys.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.0" points="{" ".join(c_coords)}"/>')

        lx = 36 + idx * 130
        legend_items.append(
            f'<rect x="{lx}" y="222" width="10" height="10" fill="{col}"/>'
            f'<text x="{lx + 14}" y="231" fill="#ebe0c6" font-family="IBM Plex Mono, monospace" font-size="10">{html.escape(opt_name[:14])}</text>'
        )
        summary_lines.append(
            f"• {opt_name:18s} | init_loss={pts[0][2]:8.4f} → final_loss={pts[-1][2]:8.5f} | end=({pts[-1][0]:+.2f}, {pts[-1][1]:+.2f}) | {timings_ms[opt_name]:.1f}ms"
        )

    svg = f"""
<div class="nx-svg-chart">
  <svg viewBox="0 0 {W_svg} {H_svg}" width="100%" height="240" xmlns="http://www.w3.org/2000/svg">
    <rect x="0" y="0" width="{W_svg}" height="{H_svg}" fill="#131013" stroke="#36373c" stroke-width="1"/>
    <text x="{l_x}" y="19" fill="#ebe0c6" font-family="Bebas Neue, sans-serif" font-size="13" letter-spacing="1.8">2D TRAJECTORY · {html.escape(surface_name.upper())}</text>
    <text x="{r_x}" y="19" fill="#ebe0c6" font-family="Bebas Neue, sans-serif" font-size="13" letter-spacing="1.8">LOG₁₀(LOSS) CONVERGENCE ({steps} STEPS)</text>

    <!-- Left 2D Surface Box -->
    <rect x="{l_x}" y="{l_y}" width="{l_w}" height="{l_h}" fill="#0d0b0e" stroke="#6e6236" stroke-width="1"/>
    {''.join(grid_cells)}
    {''.join(traj_polys)}
    <circle cx="{sx_p:.1f}" cy="{sy_p:.1f}" r="4.5" fill="#ebe0c6" stroke="#131013" stroke-width="1.2"/>
    <polygon points="{gx_p:.1f},{gy_p-6:.1f} {gx_p+5:.1f},{gy_p+4:.1f} {gx_p-5:.1f},{gy_p+4:.1f}" fill="#ffd700" stroke="#131013" stroke-width="1"/>

    <!-- Right Convergence Box -->
    <rect x="{r_x}" y="{r_y}" width="{r_w}" height="{r_h}" fill="#0d0b0e" stroke="#6e6236" stroke-width="1"/>
    <line x1="{r_x}" y1="{r_y + r_h/2:.1f}" x2="{r_x + r_w}" y2="{r_y + r_h/2:.1f}" stroke="#26272b" stroke-dasharray="4 4"/>
    <text x="{r_x - 28}" y="{r_y + 10}" fill="#94917f" font-family="IBM Plex Mono, monospace" font-size="9">10^{max_ll:.1f}</text>
    <text x="{r_x - 28}" y="{r_y + r_h}" fill="#94917f" font-family="IBM Plex Mono, monospace" font-size="9">10^{min_ll:.1f}</text>
    {''.join(conv_polys)}

    <!-- Legend -->
    {''.join(legend_items)}
  </svg>
</div>
"""
    return svg, "\n".join(summary_lines)
