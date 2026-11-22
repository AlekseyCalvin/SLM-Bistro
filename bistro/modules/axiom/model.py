"""Axiom-0 model: a bank of Law Cells behind a sparse linear router, combined as a mixture.

Shapes: B batch, d d_model, K k_max slots, k top_k, h d_cell, o d_out.
Topology lives in boolean buffers (active, dormant), so parameter shapes never change.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

LOG2PI = math.log(2 * math.pi)
MASKED = -1e4  # logit for inactive slots; finite so softmax never sees all -inf


def _var(raw):
    return F.softplus(raw) + 1e-4


class LawCellBank(nn.Module):
    """K Law Cells f_i: h -> (mu_i, var_i), stored as stacked slot tensors."""

    def __init__(self, K, d, h, o):
        super().__init__()
        self.W1 = nn.Parameter(torch.randn(K, d, h) / math.sqrt(d))
        self.b1 = nn.Parameter(torch.zeros(K, h))
        self.W2 = nn.Parameter(torch.randn(K, h, 2 * o) * (0.1 / math.sqrt(h)))
        self.b2 = nn.Parameter(torch.zeros(K, 2 * o))

    def forward(self, h, idx):  # h [B,d], idx [B,k] -> mu, logvar [B,k,o], hidden a [B,k,h]
        # ponytail: per-token weight gather (B*k copies of a cell). Fine to ~1e5 cell-params;
        # past that, sort tokens by cell and use grouped GEMM (see DESIGN.md §4.3).
        a = F.gelu(torch.einsum("bd,bkdh->bkh", h, self.W1[idx]) + self.b1[idx])
        mu, raw = (torch.einsum("bkh,bkho->bko", a, self.W2[idx]) + self.b2[idx]).chunk(2, -1)
        return mu, _var(raw).log(), a


class AxiomModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        m = cfg["model"]
        K, d = m["k_max"], m["d_model"]
        self.cfg = cfg
        self.top_k = m["top_k"]
        self.enc = nn.Linear(m["d_in"], d)
        self.router_w = nn.Parameter(torch.randn(K, d) * 0.01)  # applicability g_i(h) = h.r_i + b_i
        self.router_b = nn.Parameter(torch.zeros(K))
        self.cells = LawCellBank(K, d, m["d_cell"], m["d_out"])
        # Split gates (HME-style): fission adds gate g; children get logit += logsigmoid(+-(h.u_g + c_g)), so their
        # routing mass sums to the parent's exactly. Slot i's path lists (gate, sign) pairs; sign 0 = unused entry.
        self.gate_w = nn.Parameter(torch.zeros(K, d))
        self.gate_b = nn.Parameter(torch.zeros(K))
        self.register_buffer("path_gate", torch.zeros(K, K - 1, dtype=torch.long))
        self.register_buffer("path_sign", torch.zeros(K, K - 1))
        self.register_buffer("active", torch.arange(K) < m["n_init"])
        self.register_buffer("dormant", torch.zeros(K, dtype=torch.bool))
        self.register_buffer("evidence", torch.zeros(K))  # routed probability mass (in samples) since creation
        self.register_buffer("uid", torch.arange(K))  # stable cell identity across slot reuse
        self.register_buffer("next_uid", torch.tensor(K))

    def slot_params(self):
        return [self.router_w, self.router_b, *self.cells.parameters()]

    def forward(self, x):
        h = self.enc(x)
        g = (h @ self.gate_w.T + self.gate_b)[:, self.path_gate]  # [B, K, depth]
        split = (F.logsigmoid(self.path_sign * g) * self.path_sign.abs()).sum(-1)
        logits = (h @ self.router_w.T + self.router_b + split).masked_fill(~self.active, MASKED)
        top, idx = logits.topk(self.top_k, -1)
        mu, logvar, a = self.cells(h, idx)
        return dict(h=h, logits=logits, idx=idx, logw=top.log_softmax(-1), mu=mu, logvar=logvar, a=a)

    def topology_params(self):
        """Parameters of the live topology (inactive reserved slots excluded)."""
        per_slot = sum(p[0].numel() for p in self.slot_params())
        shared = sum(p.numel() for p in self.enc.parameters())
        return shared + per_slot * int(self.active.sum()) + (self.gate_w.shape[1] + 1) * len(self.live_gates())

    def live_gates(self):
        used = self.path_sign[self.active] != 0
        return self.path_gate[self.active][used].unique().tolist()

    def active_params_per_sample(self):
        cell = sum(p[0].numel() for p in self.cells.parameters())
        router = self.router_w[0].numel() + 1
        gates = (self.gate_w.shape[1] + 1) * len(self.live_gates())
        return sum(p.numel() for p in self.enc.parameters()) + router * int(self.active.sum()) + gates + cell * self.top_k


class MLPBaseline(nn.Module):
    """Dense 2-hidden-layer Gaussian regressor; exposes the same output dict with k=1."""

    def __init__(self, cfg):
        super().__init__()
        m = cfg["model"]
        w = m["mlp_width"]
        self.cfg = cfg
        self.net = nn.Sequential(nn.Linear(m["d_in"], w), nn.GELU(), nn.Linear(w, w), nn.GELU(), nn.Linear(w, 2 * m["d_out"]))

    def forward(self, x):
        mu, raw = self.net(x).chunk(2, -1)
        return dict(mu=mu[:, None], logvar=_var(raw).log()[:, None], logw=x.new_zeros(len(x), 1))

    def topology_params(self):
        return sum(p.numel() for p in self.parameters())

    active_params_per_sample = topology_params


def mlp_width_for(params, d_in, d_out):
    """Width w with P(w) = w^2 + (d_in + 3 + 2o) w + 2o closest to `params`."""
    b = d_in + 3 + 2 * d_out
    return max(1, round((-b + math.sqrt(b * b + 4 * (params - 2 * d_out))) / 2))


def build_model(cfg):
    return MLPBaseline(cfg) if cfg["model"].get("type", "axiom") == "mlp" else AxiomModel(cfg)


def nll(out, y, combine="mixture"):
    """Per-sample negative log-likelihood [B] of y under the routed predictive distribution."""
    mu, logvar, logw = out["mu"].float(), out["logvar"].float(), out["logw"].float()
    if combine == "moment":  # ablation: collapse the alternatives into one moment-matched Gaussian
        w = logw.exp()[..., None]
        m = (w * mu).sum(1)
        v = ((w * (logvar.exp() + mu**2)).sum(1) - m**2).clamp_min(1e-4)
        return 0.5 * (LOG2PI + v.log() + (y - m) ** 2 / v).sum(-1)
    logp = -0.5 * (LOG2PI + logvar + (y[:, None] - mu) ** 2 / logvar.exp()).sum(-1)  # [B,k]
    return -(logw + logp).logsumexp(-1)


def routed_mass(out, K):
    """Mixture weight each cell received, summed over the batch [K]. scatter_add: no CUDA sync, unlike bincount."""
    w = out["logw"].detach().float().exp()
    return torch.zeros(K, device=w.device).scatter_add_(0, out["idx"].flatten(), w.flatten())


def balance_loss(out, active):
    """Switch-style load balance: n_active * sum_i frac_i * P_i (=1 when perfectly uniform)."""
    p = out["logits"].float().softmax(-1).mean(0)
    f = routed_mass(out, p.numel()) / len(out["idx"])
    return active.sum() * (f * p).sum()


def contradiction(out):
    """kappa [B]: both top-2 laws applicable (w1*w2) AND disagreeing beyond their stated uncertainty."""
    if out["mu"].shape[1] < 2:
        return out["mu"].new_zeros(len(out["mu"]))
    w = out["logw"].exp()
    var = out["logvar"].exp()
    d2 = ((out["mu"][:, 0] - out["mu"][:, 1]) ** 2 / (var[:, 0] + var[:, 1])).sum(-1)
    return w[:, 0] * w[:, 1] * d2


def predictive(out):
    """Mixture mean and variance per output dim."""
    w = out["logw"].exp()[..., None]
    mean = (w * out["mu"]).sum(1)
    var = (w * (out["logvar"].exp() + out["mu"] ** 2)).sum(1) - mean**2
    return mean, var.clamp_min(1e-8)


def pit(out, y, combine="mixture"):
    """Probability integral transform F(y) per output dim; uniform iff calibrated."""
    if combine == "moment":
        m, v = predictive(out)
        return 0.5 * (1 + torch.erf((y - m) / (2 * v).sqrt()))
    w = out["logw"].exp()[..., None]
    z = (y[:, None] - out["mu"]) / (2 * out["logvar"].exp()).sqrt()
    return (w * 0.5 * (1 + torch.erf(z))).sum(1)
