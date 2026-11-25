"""Executable eager references and inputs for the K1 Metal checks."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F


def rand(*shape, dtype=torch.float16):
    return torch.randn(*shape, dtype=dtype, device="mps")


def rms(x, scale, eps):
    return F.rms_norm(x, (x.shape[-1],), scale, eps)


def gated_rms(x, gate, scale, eps):
    v = x.float()
    normalized = v * torch.rsqrt(v.square().mean(-1, keepdim=True) + eps)
    weighted = (scale * normalized.to(x.dtype)).float()
    return (weighted * F.silu(gate.float())).to(x.dtype)


def helion_cases(op):
    from bistro_local.kernels import helion_metal as metal

    tuned = op == "rms_norm_quick"
    for rows in ((256,) if tuned else (1, 256)):
        if op == "matmul":
            args = (rand(rows, 896), rand(896, 4864))
            ref = torch.mm
            output_bytes = rows * 4864 * 2
        else:
            width = 128 if op == "gated_rms_norm" else 4096 if op == "softmax" else 2048
            x, scale = rand(rows, width), rand(width) * .1 + 1
            output_bytes = x.nbytes
            if op == "softmax":
                args, ref = (x,), lambda v: torch.softmax(v, -1)
            elif op in ("rms_norm", "rms_norm_quick"):
                args, ref = (x, scale, 1e-6), rms
            elif op == "gated_rms_norm":
                args, ref = (x, rand(rows, width), scale, 1e-6), gated_rms
            else:
                args = (x, scale, rand(width) * .1, 1e-5)
                ref = lambda x, w, b, e: F.layer_norm(x, (x.shape[-1],), w, b, e)
        candidates = {"helion-metal": getattr(metal, op), "torch.compile": torch.compile(ref, dynamic=False)}
        if op == "rms_norm":
            candidates["helion-aot-no-heuristic"] = metal.rms_norm_aot
        if tuned:
            candidates["helion-default"] = metal.rms_norm
        yield (str(rows), ref, candidates, args, sum(v.nbytes for v in args if isinstance(v, torch.Tensor)) + output_bytes)


def sequential_delta(query, key, value, log_decay, beta, initial):
    """Independent recurrence with FP32 state, including the grouped-head mapping."""
    group = value.shape[2] // key.shape[2]
    q, k = query.float(), key.float()
    q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6) * query.shape[-1] ** -.5
    k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    q, k = (t.repeat_interleave(group, dim=2) for t in (q, k))
    state = initial.clone()
    outputs = []
    for t in range(value.shape[1]):
        qt, kt = q[:, t], k[:, t]
        state = state * log_decay[:, t].float().exp()[..., None, None]
        delta = (value[:, t].float() - (state * kt[..., None]).sum(-2)) * beta[:, t].float()[..., None]
        state = state + kt[..., None] * delta[..., None, :]
        outputs.append((state * qt[..., None]).sum(-2))
    return torch.stack(outputs, dim=1), state


def delta_inputs(tokens):
    q, k, v = rand(1, tokens, 2, 128), rand(1, tokens, 2, 128), rand(1, tokens, 4, 128)
    decay, beta = -rand(1, tokens, 4, dtype=torch.float32).abs(), rand(1, tokens, 4).sigmoid()
    initial = rand(1, 4, 128, 128, dtype=torch.float32) * .01
    return q, k, v, decay, beta, initial


def qsa_case(kernel, length):
    q, k, v = rand(1, 8, 1, 128), rand(1, 2, length, 128), rand(1, 2, length, 128)
    ratio, tail = 32, length - 64
    blocks = torch.tensor([1, 6, 12], dtype=torch.int64, device=q.device)
    selected = torch.cat(((blocks[:, None] * ratio + torch.arange(ratio, device=q.device)).flatten(),
                          torch.arange(tail, length, device=q.device)))
    scale = q.shape[-1] ** -.5

    def oracle():
        keys, vals = (t.index_select(2, selected).repeat_interleave(4, dim=1).float() for t in (k, v))
        scores = (q.float() @ keys.transpose(-1, -2)) * scale
        return (scores.softmax(-1) @ vals).to(q.dtype)

    return oracle, lambda: kernel.attention(q, k, v, blocks, ratio, tail, scale), +        q.nbytes * 2 + selected.numel() * k.shape[1] * k.shape[-1] * k.element_size() * 2


def gguf_case(kernel, rows):
    # q2_0 blocks store a little-endian fp16 scale and 16 two-bit code bytes.
    experts, out_width, in_width = 4, 512, 512
    rng = np.random.default_rng(932)
    codes = rng.integers(0, 256, (experts, out_width, in_width // 64, 16), dtype=np.uint8)
    scales = np.full((*codes.shape[:-1], 1), .015625, dtype="<f2")
    blob = np.concatenate((scales.view(np.uint8), codes), axis=-1).reshape(experts, out_width, -1)
    dense_codes = np.stack([(codes >> shift) & 3 for shift in (0, 2, 4, 6)], axis=-1)
    dense = ((dense_codes.astype(np.float32) - 1).reshape(experts, out_width, in_width) * .015625)
    bank = torch.from_numpy(blob).to("mps")
    weight = torch.from_numpy(dense).to("mps")
    x = rand(rows * experts, in_width, dtype=torch.float32)
    counts = torch.full((experts,), rows, device=x.device, dtype=torch.int64)
    tiles = kernel.tiles_for(counts, torch.arange(experts, device=x.device))

    def oracle():
        # The published MPP variant stages F32 activations and decoded
        # weights through FP16 tiles before accumulating in F32.
        tiles_x = x.half().float().view(experts, rows, in_width)
        return torch.bmm(tiles_x, weight.transpose(-1, -2)).reshape(-1, out_width)

    return oracle, lambda: kernel.mm_tiles(bank, 42, x, tiles), bank.nbytes + x.nbytes + x.shape[0] * out_width * 4


def hybrid_decode_case(kernel):
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet

    cfg = Qwen3_5TextConfig(hidden_size=896, num_hidden_layers=1, layer_types=["linear_attention"],
                           linear_key_head_dim=128, linear_value_head_dim=128,
                           linear_num_key_heads=4, linear_num_value_heads=8)
    torch.manual_seed(15)
    module = Qwen3_5GatedDeltaNet(cfg, 0).eval().to(device="mps", dtype=torch.float16)
    first, token = rand(1, 32, cfg.hidden_size), rand(1, 1, cfg.hidden_size)
    initial = DynamicCache(config=cfg)
    module(first, cache_params=initial)
    if not kernel.supports(module, token, initial, None):
        raise ValueError("Hub supports() rejects the prefilled Transformers Gated DeltaNet state")

    def run(call):
        cache = deepcopy(initial)
        output = call(token, cache)
        return output, cache.get_conv_state(0, state_idx=0), cache.get_recurrent_state(0, state_idx=0)

    lower_bound = sum(p.nbytes for p in module.parameters()) + token.nbytes * 2 + +        2 * (initial.get_conv_state(0, state_idx=0).nbytes + initial.get_recurrent_state(0, state_idx=0).nbytes)
    return lambda: run(module), lambda: run(lambda x, c: kernel.gated_delta_net_step(module, x, c)), lower_bound


def hyper_case(kernel, rows):
    streams, width, rank = 4, 896, 32
    x, weight = rand(rows, streams * width), rand(streams, width) * .1
    epsilon = 1e-6
    module = SimpleNamespace(
        hc_count=streams, hidden_size=width, hc_norm=SimpleNamespace(group_size=width, weight=weight, eps=epsilon),
        input_mix_weight_down=torch.nn.Linear(streams * width, rank, device="mps", dtype=x.dtype),
        block_inject_weight=torch.nn.Linear(streams * width, streams, device="mps", dtype=x.dtype),
        input_mix_weight_up=torch.nn.Linear(rank, streams * width, device="mps", dtype=x.dtype),
    )

    def oracle():
        inputs = x.view(rows, streams, width).float()
        normalized = inputs * torch.rsqrt(inputs.square().mean(-1, keepdim=True) + epsilon)
        hidden = (normalized * (1 + weight.float())).to(x.dtype).view_as(x)
        low_rank = F.silu(module.input_mix_weight_down(hidden) / streams)
        gates = module.input_mix_weight_up(low_rank).sigmoid().view(rows, streams, width)
        mixed = (gates * hidden.view_as(gates)).float().mean(dim=1).to(x.dtype)
        injection = (module.block_inject_weight(hidden) / streams).sigmoid() * 2
        return mixed, x, injection

    layers = (module.input_mix_weight_down, module.block_inject_weight, module.input_mix_weight_up)
    lower_bound = x.nbytes + weight.nbytes + sum(p.nbytes for m in layers for p in m.parameters()) + rows * (width + streams) * 2
    return oracle, lambda: kernel.gated_residual_step(module, x), lower_bound


def moe_case(kernel):
    """Dense dequantized routed SwiGLU oracle on the same signed int32 bit patterns."""
    experts, width, inter, group, routes = 8, 896, 896, 64, 4
    # H and I must be divisible by the binding's decode tiles and group_size.
    rng = np.random.default_rng(21)

    def bank(rows, cols):
        codes = rng.integers(0, 16, (experts, rows, cols // 8, 8), dtype=np.uint32)
        packed = (codes << np.arange(0, 32, 4, dtype=np.uint32)).sum(-1, dtype=np.uint32).view(np.int32)
        scales, bias = (torch.full((experts, rows, cols // group), v, device="mps", dtype=torch.float16)
                        for v in (.0078125, -.0625))
        dense = torch.from_numpy((codes.astype(np.float32).reshape(experts, rows, cols) - 8) / 128).to("mps")
        return torch.from_numpy(packed).to("mps"), scales, bias, dense

    gu, gs, gb, gu_float = bank(2 * inter, width)
    down, ds, db, down_float = bank(width, inter)
    x = rand(1, width)
    ids = torch.tensor([0, 2, 4, 7], dtype=torch.int32, device=x.device)
    weights = torch.full((routes,), 1 / routes, dtype=torch.float32, device=x.device)
    cu, cd = (t.index_select(0, ids) for t in (gu_float, down_float))

    def oracle():
        gate, up = (cu @ x.float().T).chunk(2, dim=1)
        projected = (cd @ (F.silu(gate) * up)).squeeze(-1)
        return (projected * weights[:, None]).sum(0, keepdim=True).to(x.dtype)

    lower_bound = (gu.nbytes + gs.nbytes + gb.nbytes + down.nbytes + ds.nbytes + db.nbytes) * routes // experts + 2 * x.nbytes
    return oracle, lambda: kernel.experts_decode(x, gu, gs, gb, down, ds, db, ids, weights, group), lower_bound


def hub_cases(repo, kernel):
    slug = repo.split("/")[-1]
    if slug == "gdn-scan-metal":
        for tokens in (32, 128):
            args = delta_inputs(tokens)

            def candidate(q, k, v, g, beta, initial):
                state = initial.clone()
                qn, kn, kq = kernel.prep_qk(q, k)
                return kernel.scan(qn, kn, kq, v, g, beta, state), state

            yield str(tokens), sequential_delta, {"hub": candidate}, args, sum(x.nbytes for x in args) + args[-1].nbytes
    elif slug == "gated-rms-norm-metal":
        for rows in (8, 256):
            x, gate, weight = rand(rows, 128), rand(rows, 128), rand(128) * .1 + 1
            mod = SimpleNamespace(weight=weight, activation="silu", variance_epsilon=1e-6)
            yield (str(rows), lambda: gated_rms(x, gate, weight, mod.variance_epsilon),
                   {"hub": lambda: kernel.gated_rms_norm(mod, x, gate)}, (), 3 * x.nbytes + weight.nbytes)
    elif slug == "einops":
        x = rand(1, 512, 896)
        yield ("attention-layout", lambda: x.reshape(1, 512, 14, 64).transpose(1, 2),
               {"hub": lambda: kernel.rearrange(x, "b t (h d) -> b h t d", h=14)}, (), 0)
    elif slug in ("qsa-decode-metal", "gguf-mm-metal", "hyper-connection-metal"):
        factory, sizes = {"qsa-decode-metal": (qsa_case, (1024, 4096)),
                          "gguf-mm-metal": (gguf_case, (16, 32)),
                          "hyper-connection-metal": (hyper_case, (1, 128))}[slug]
        for size in sizes:
            ref, fn, byte_count = factory(kernel, size)
            yield str(size), ref, {"hub": fn}, (), byte_count
    elif slug in ("gated-delta-net-decode-metal", "metal-moe-decode"):
        ref, fn, byte_count = (hybrid_decode_case if slug.startswith("gated") else moe_case)(kernel)
        yield "one-token", ref, {"hub": fn}, (), byte_count
    elif slug == "maxsim":
        q, docs = rand(2, 24, 128), rand(2, 32, 96, 128)
        ql = torch.tensor([21, 24], device=q.device, dtype=torch.int32)
        dl = torch.full((2, 32), 90, device=q.device, dtype=torch.int32)

        def reference():
            dots = torch.einsum("bqd,bktd->bkqt", q.float(), docs.float())
            best = dots.masked_fill(torch.arange(96, device=q.device) >= dl[..., None, None], -torch.inf).amax(-1)
            return best.masked_fill(torch.arange(24, device=q.device) >= ql[:, None, None], 0).sum(-1)

        yield "poetry-rerank", reference, {"hub": lambda: kernel.score_candidates_padded(q, docs, ql, dl)}, (), q.nbytes + docs.nbytes
