"""Axiom-1 language models: AXIOM law layers, plus the Transformer baseline it is compared against.

AXIOM block (no attention):
    token mixer (working memory):  s_t = a_t * s_{t-1} + (1 - a_t) * u_t,  a_t = exp(-softplus(z_t))   per channel
                                   y = W_o (s * silu(g))
    channel mixer (Law Cells):     y = sum_{i in top-k} pi_i(x) f_i(x),  f_i: d -> d_c -> d,  router with HME split gates
The fixed-MoE baseline is the same model with structural learning switched off.
Shapes: B batch, T time, d model width, N = B*T tokens, K slots per layer, k top-k.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(x.dtype) * self.w


def chunked_scan(log_a, u, C=64):
    """s_t = a_t s_{t-1} + (1 - a_t) u_t along time (s_0 = 0), with a scalar decay per head.

    log_a [B, T, H], u [B, T, H, P] -> s [B, T, H, P]. Inside a chunk the recurrence is a lower-triangular matrix
    W[i, j] = exp(A_i - A_j) (1 - a_j) (A = within-chunk cumsum of log a; every entry <= 1, so it is stable), applied
    with a batched matmul; chunk-final states are carried across the T/C chunks sequentially.
    """
    B, T, H, P = u.shape
    pad = (-T) % C
    if pad:
        log_a, u = F.pad(log_a, (0, 0, 0, pad)), F.pad(u, (0, 0, 0, 0, 0, pad))
    n = (T + pad) // C
    la, uu = log_a.view(B, n, C, H), u.view(B, n, C, H, P)
    A = la.cumsum(2)
    tri = torch.ones(C, C, dtype=torch.bool, device=u.device).tril()
    diff = (A[:, :, :, None] - A[:, :, None]).masked_fill(~tri[:, :, None], -math.inf)  # [B, n, C_i, C_j, H]
    W = diff.exp() * -torch.expm1(la)[:, :, None]
    s = torch.einsum("bnijh,bnjhp->bnihp", W, uu)
    carry, S = [], u.new_zeros(B, H, P)
    for k in range(n):
        carry.append(S)
        S = A[:, k, -1, :, None].exp() * S + s[:, k, -1]
    s = s + A.exp()[..., None] * torch.stack(carry, 1)[:, :, None]
    return s.reshape(B, n * C, H, P)[:, :T]


class Recurrence(nn.Module):
    """Gated linear recurrence with one decay per head: O(1) state per layer at inference, chunked scan in training."""

    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.inp = nn.Linear(d, 2 * d + heads, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        # decay timescales spread from ~1 to ~1000 tokens across heads
        self.decay_bias = nn.Parameter(torch.linspace(math.log(math.expm1(1.0)), math.log(math.expm1(1e-3)), heads))

    def forward(self, x, state=None):
        B, T, d = x.shape
        u, g, z = self.inp(x).split([d, d, self.h], -1)
        with torch.autocast(x.device.type, enabled=False):
            log_a = -F.softplus(z.float() + self.decay_bias)  # [B, T, H]
            u = u.float().view(B, T, self.h, d // self.h)
            if state is None:
                s = chunked_scan(log_a, u)
            else:  # incremental decoding, T = 1
                a = log_a.exp()[..., None]
                s = a * state[:, None] + (1 - a) * u
        return self.out(s.reshape(B, T, d).to(x.dtype) * F.silu(g)), s[:, -1]


class LawFFN(nn.Module):
    """K Law-Cell slots behind a top-k router. Attribute names match axiom.model.AxiomModel, so the slot ops in
    axiom.structure (split, copy_slot, prune, merge) work on it unchanged."""

    def __init__(self, d, d_c, K, k, n_init, mem_heads=0):
        super().__init__()
        self.k = k
        self.router_w = nn.Parameter(torch.randn(K, d) * 0.02)
        self.router_b = nn.Parameter(torch.zeros(K))
        self.gate_w = nn.Parameter(torch.zeros(K, d))
        self.gate_b = nn.Parameter(torch.zeros(K))
        self.cells = nn.ParameterDict(dict(
            W1=nn.Parameter(torch.randn(K, d, d_c) / math.sqrt(d)), b1=nn.Parameter(torch.zeros(K, d_c)),
            W2=nn.Parameter(torch.randn(K, d_c, d) / math.sqrt(d_c)), b2=nn.Parameter(torch.zeros(K, d))))
        if mem_heads:  # each cell's memory law: per-head decay logits z = h.Q_i + c_i (timescales ~1 to ~1000 tokens)
            self.cells["Q"] = nn.Parameter(torch.zeros(K, d, mem_heads))
            self.cells["c"] = nn.Parameter(torch.linspace(math.log(math.expm1(1.0)), math.log(math.expm1(1e-3)), mem_heads).repeat(K, 1))
        self.register_buffer("path_gate", torch.zeros(K, K - 1, dtype=torch.long))
        self.register_buffer("path_sign", torch.zeros(K, K - 1))
        self.register_buffer("active", torch.arange(K) < n_init)
        self.register_buffer("dormant", torch.zeros(K, dtype=torch.bool))
        self.register_buffer("evidence", torch.zeros(K))
        self.register_buffer("uid", torch.arange(K))
        self.register_buffer("next_uid", torch.tensor(K))
        self.probe = None  # set to {} to capture router inputs and per-assignment output grads (fission evidence)

    def slot_params(self):
        return [self.router_w, self.router_b, *self.cells.values()]

    def live_gates(self):
        used = self.path_sign[self.active] != 0
        return self.path_gate[self.active][used].unique().tolist()

    def route(self, h):
        g = (h @ self.gate_w.T + self.gate_b)[:, self.path_gate]
        split = (F.logsigmoid(self.path_sign * g.float()) * self.path_sign.abs()).sum(-1)
        logits = (h @ self.router_w.T + self.router_b).float() + split
        logits = logits.masked_fill(~self.active, -1e4)
        top, idx = logits.topk(self.k, -1)
        return logits, idx, top.softmax(-1)

    def forward(self, h):  # h [N, d] -> y [N, d], balance loss, mixed memory-decay logits [N, H] (or None)
        logits, idx, w = self.route(h)
        K, N = self.active.numel(), len(h)
        flat = idx.flatten()
        order = flat.argsort()
        tok = order // self.k
        counts = torch.bincount(flat, minlength=K).tolist()  # one host sync per layer; buys exact-size grouped GEMMs
        outs, zs, start = [], [], 0
        mem = "Q" in self.cells
        dt = torch.get_autocast_dtype(h.device.type) if torch.is_autocast_enabled(h.device.type) else h.dtype
        # one cast + unbind per bank: per-slot indexing would make each backward zero-fill the whole [K, ...] bank
        W1, b1, W2, b2 = (self.cells[n].to(dt).unbind(0) for n in ("W1", "b1", "W2", "b2"))
        if mem:
            Q, c = self.cells["Q"].to(dt).unbind(0), self.cells["c"].unbind(0)
        h = h.to(dt)
        for i, n in enumerate(counts):
            if n:
                hs = h[tok[start:start + n]]
                outs.append(F.gelu(hs @ W1[i] + b1[i]) @ W2[i] + b2[i])
                if mem:
                    zs.append((hs @ Q[i]).float() + c[i])
            start += n
        ys = torch.cat(outs)
        if self.probe is not None:
            ys.retain_grad()
            self.probe.update(h=h.detach(), idx=idx, order=order, ys=ys)
        wo = w.flatten()[order, None]
        y = ys.new_zeros(h.shape).index_add_(0, tok, ys * wo.to(ys.dtype))
        z = torch.zeros(N, zs[0].shape[1], device=h.device).index_add_(0, tok, torch.cat(zs) * wo) if mem else None
        with torch.no_grad():
            self.evidence += torch.zeros(K, device=h.device).index_add_(0, flat, w.flatten())
        frac = torch.tensor(counts, device=h.device, dtype=torch.float) / (N * self.k)
        balance = self.active.sum() * (frac * logits.softmax(-1).mean(0)).sum()
        return y, balance, z


class AxiomBlock(nn.Module):
    """memory = "recurrence": shared working-memory mixer, then Law Cells.
    memory = "cells": Law Cells only. The routed cells' outputs are both the layer's computation and what it remembers,
    and each cell's own decay law sets how long: s_t = a_t s_{t-1} + (1 - a_t) f_t,  a_t = exp(-softplus(sum pi_i z_i))."""

    def __init__(self, c):
        super().__init__()
        d = c["d_model"]
        self.h = c["heads"]
        self.cell_memory = c.get("memory", "recurrence") == "cells"
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        if not self.cell_memory:
            self.mix = Recurrence(d, c["heads"])
        self.ffn = LawFFN(d, c["d_cell"], c["k_max"], c["top_k"], c["n_init"], c["heads"] if self.cell_memory else 0)

    def forward(self, x, state=None):
        B, T, d = x.shape
        if not self.cell_memory:
            y, s = self.mix(self.n1(x), state)
            x = x + y
            f, bal, _ = self.ffn(self.n2(x).reshape(B * T, d))
            return x + f.view(B, T, d), bal, s
        f, bal, z = self.ffn(self.n1(x).reshape(B * T, d))
        with torch.autocast(x.device.type, enabled=False):
            log_a = -F.softplus(z.view(B, T, self.h))
            u = f.float().view(B, T, self.h, d // self.h)
            if state is None:
                s = chunked_scan(log_a, u)
            else:
                a = log_a.exp()[..., None]
                s = a * state[:, None] + (1 - a) * u
        return x + (u + s).reshape(B, T, d).to(x.dtype), bal, s[:, -1]


class Attention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        q, k = rope(q), rope(k)
        return self.out(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, d))


def rope(x):
    T, hd = x.shape[-2], x.shape[-1]
    freq = 10000 ** (-torch.arange(0, hd, 2, device=x.device, dtype=torch.float) / hd)
    ang = torch.arange(T, device=x.device, dtype=torch.float)[:, None] * freq
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)


class TransformerBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c["d_model"]
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.attn = Attention(d, c["heads"])
        self.ffn = nn.Sequential(nn.Linear(d, c["d_ff"]), nn.GELU(), nn.Linear(c["d_ff"], d))

    def forward(self, x, state=None):
        x = x + self.attn(self.n1(x))
        return x + self.ffn(self.n2(x)), x.new_zeros(()), None


class LM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        c = cfg["model"]
        self.cfg = cfg
        self.emb = nn.Embedding(c["vocab"], c["d_model"])
        nn.init.normal_(self.emb.weight, std=0.02)
        Block = AxiomBlock if c["type"] == "axiom" else TransformerBlock
        self.blocks = nn.ModuleList(Block(c) for _ in range(c["layers"]))
        self.norm = RMSNorm(c["d_model"])
        self.ckpt = cfg["train"].get("activation_checkpointing", False)

    def forward(self, ids, states=None):
        """ids [B, T] -> logits [B, T, V], mean balance loss, new recurrent states (AXIOM only)."""
        x, bal, new = self.emb(ids), 0.0, []
        for i, blk in enumerate(self.blocks):
            st = None if states is None else states[i]
            if self.ckpt and self.training and st is None:
                x, b, s = checkpoint(blk, x, use_reentrant=False)
            else:
                x, b, s = blk(x, st)
            bal, new = bal + b, new + [s]
        return self.norm(x) @ self.emb.weight.T, bal / len(self.blocks), new

    def law_layers(self):
        return [b.ffn for b in self.blocks if isinstance(b, AxiomBlock)]

    def param_counts(self):
        """total stored, live topology, and active-per-token parameter counts."""
        total = sum(p.numel() for p in self.parameters())
        live = active = total
        for f in self.law_layers():
            per_slot = sum(p[0].numel() for p in f.slot_params())
            dead = (f.active.numel() - int(f.active.sum())) * per_slot + (f.gate_b.numel() - len(f.live_gates())) * (f.gate_w.shape[1] + 1)
            live -= dead
            cell = sum(p[0].numel() for p in f.cells.values())
            active -= dead + (int(f.active.sum()) - f.k) * cell
        return dict(total=total, live=live, active_per_token=active)


@torch.no_grad()
def generate(model, ids, max_new, temperature=0.8, top_p=0.9, stop=(), max_ctx=1024):
    """Yield new token ids one at a time (streaming). AXIOM decodes in O(1) per token from its recurrent state;
    the Transformer recomputes over its context (no KV cache: fine at this size)."""
    model.eval()
    axiom = bool(model.law_layers())
    states = None
    x = ids
    for _ in range(max_new):
        if axiom:
            if states is None:
                logits, _, states = model(x)
            else:
                logits, _, states = model(x[:, -1:], states)
        else:
            logits, _, _ = model(x[:, -max_ctx:])
        p = (logits[0, -1].float() / max(temperature, 1e-5)).softmax(-1)
        sp, si = p.sort(descending=True)
        sp[(sp.cumsum(0) - sp) > top_p] = 0
        nxt = si[torch.multinomial(sp, 1)]
        x = torch.cat([x, nxt[None]], 1)
        yield int(nxt)
        if int(nxt) in stop:
            return
