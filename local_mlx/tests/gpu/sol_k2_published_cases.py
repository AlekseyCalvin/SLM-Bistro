"""Oracles for the published Apple kernel ABI fixtures."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class Probe:
    name: str
    oracle: object
    builtin: object
    published: object
    bytes: int
    exact: bool = False
    diagnostic: object = None


def _attention(kernel, device, slug):
    for rows, length, width in ((1, 1024, 64), (128, 128, 128), (256, 256, 64)):
        q = torch.randn(1, 8, rows, width, device=device, dtype=torch.float16) / 4
        k = torch.randn(1, 2, length, width, device=device, dtype=q.dtype) / 4
        v = torch.randn_like(k) / 4
        mk = torch.arange(length, device=device)
        mq = torch.arange(length - rows, length, device=device)
        visible = (mk[None, :] <= mq[:, None])[None, None]
        times = length == rows

        def oracle():
            kf, vf = (x.float().repeat_interleave(4, dim=1) for x in (k, v))
            prob = ((q.float() @ kf.transpose(-1, -2)) * width ** -.5).masked_fill(~visible, -torch.inf).softmax(-1)
            return (prob @ vf).transpose(1, 2).to(q.dtype)

        def builtin():
            kf, vf = (x.repeat_interleave(4, dim=1) for x in (k, v))
            return F.scaled_dot_product_attention(q, kf, vf, is_causal=times).transpose(1, 2)

        if slug == "ggml-attn":
            mask = torch.zeros_like(visible, dtype=q.dtype).masked_fill(~visible, -torch.inf).contiguous() if times else None

            def published():
                if not kernel.supports_flash_attn(rows, width, width):
                    raise NotImplementedError("Published GGML attention declines this vector or tiled head size")
                return kernel.flash_attn(q, k, v, mask=mask).to(q.dtype)
        else:
            offsets_q = torch.tensor([0, rows], device=device, dtype=torch.int32)
            offsets_k = torch.tensor([0, length], device=device, dtype=torch.int32)
            qp, kp, vp = (item[0].transpose(0, 1).contiguous() for item in (q, k, v))

            def published():
                return kernel.flash_attn_varlen_func(qp, kp, vp, offsets_q, offsets_k, rows, length,
                                                     causal=times)[None]

        yield Probe(f"q{rows}-kv{length}-gqa4-d{width}", oracle, builtin, published,
                    2 * q.nbytes + k.nbytes + v.nbytes)


def _paged(kernel, device):
    page, heads = 16, 2
    for length, width in ((1024, 64), (4096, 128)):
        blocks = length // page
        q = torch.randn(1, 8, width, device=device, dtype=torch.float16) / 4
        keys = torch.randn(blocks, heads, page, width, device=device, dtype=q.dtype) / 4
        vals = torch.randn_like(keys) / 4
        tables = torch.arange(blocks - 1, -1, -1, device=device, dtype=torch.int32)[None]
        lengths = torch.tensor([length], device=device, dtype=torch.int32)
        unit_scale = torch.ones(1, device=device, dtype=torch.float32)
        pack = 16 // q.element_size()
        kc = keys.reshape(blocks, heads, page, width // pack, pack).permute(0, 1, 3, 2, 4).contiguous()
        vc = vals.transpose(-1, -2).contiguous()

        def gather():
            return [t[tables[0].long()].transpose(0, 1).reshape(1, heads, length, width)
                    for t in (keys, vals)]

        def builtin():
            k, v = gather()
            return F.scaled_dot_product_attention(q[:, :, None], k.repeat_interleave(4, dim=1),
                                                  v.repeat_interleave(4, dim=1)).squeeze(-2)

        def oracle():
            k, v = (x.float().repeat_interleave(4, dim=1) for x in gather())
            score = (q[:, :, None].float() @ k.transpose(-1, -2)) * width ** -.5
            return (score.softmax(-1) @ v).squeeze(-2).to(q.dtype)

        def published():
            out = torch.empty_like(q)
            kernel.paged_attention_v1(out, q, kc, vc, heads, width ** -.5, tables, lengths,
                                      page, length, None, "auto", unit_scale, unit_scale)
            return out

        yield Probe(f"paged-decode-{length}-d{width}", oracle, builtin, published,
                    2 * q.nbytes + kc.nbytes + vc.nbytes)


def _ggml_delta(kernel, device):
    for rows in (1, 32):
        shape = (1, rows, 4, 128)
        q, k = (F.normalize(torch.randn(shape, device=device), dim=-1).contiguous() for _ in range(2))
        v = torch.randn(shape, device=device) / 4
        log_decay, beta = -torch.rand(shape[:-1], device=device), torch.rand(shape[:-1], device=device)
        initial = torch.randn((1, 4, 128, 128), device=device) / 128

        def reference():
            state = initial.transpose(-1, -2)
            out = []
            for i in range(rows):
                key, val = k[:, i], v[:, i]
                state = state * log_decay[:, i].exp()[..., None, None]
                prediction = (state * key[..., None]).sum(-2)
                change = (val - prediction) * beta[:, i, :, None]
                state = state + key[..., None] * change[..., None, :]
                out.append((state * q[:, i, :, :, None]).sum(-2) * 128 ** -.5)
            return torch.stack(out, 1), state.transpose(-1, -2).contiguous()

        def published():
            return kernel.gated_delta_net(q, k, v, log_decay, beta, initial)

        yield Probe(f"ggml-delta-rows{rows}", reference, reference, published,
                    q.nbytes + k.nbytes + 2 * v.nbytes + log_decay.nbytes + beta.nbytes + 2 * initial.nbytes)


def _ggml_quant(kernel, device):
    rng = np.random.default_rng(306)
    for gtype, n, k in ((2, 896, 896), (8, 1536, 1024)):
        shape = (n, k // 32, 32)
        scales = np.full((*shape[:-1], 1), .03125, dtype="<f2")
        if gtype == 2:
            codes = rng.integers(0, 16, shape, dtype=np.uint8)
            packed = codes[..., :16] | (codes[..., 16:] << 4)
            weight = (codes.astype(np.float32) - 8) / 32
        else:
            packed = rng.integers(-120, 120, shape, dtype=np.int8).view(np.uint8)
            weight = packed.view(np.int8).astype(np.float32) / 32
        blocks = torch.from_numpy(np.concatenate((scales.view(np.uint8), packed), -1).reshape(n, -1)).to(device)
        dense = torch.from_numpy(weight.reshape(n, k)).to(device)
        for rows in (1, 8):
            x = torch.randn(rows, k, device=device)

            def reference():
                return F.linear(x, dense)

            def double_precision(candidate, builtin):
                with torch.inference_mode():
                    fp64 = F.linear(x.cpu().double(), dense.cpu().double())
                    return {name: float((value.cpu().double() - fp64).square().mean().sqrt())
                            for name, value in (("candidate_rmse", candidate), ("builtin_rmse", builtin))}

            yield Probe(f"ggml-type{gtype}-{rows}x{k}x{n}", reference, reference,
                        lambda: kernel.mul_mat_vec(blocks, x, gtype, n),
                        blocks.nbytes + x.nbytes + rows * n * 4,
                        diagnostic=double_precision if gtype == 2 else None)


def _activations(kernel, device, slug):
    for rows, width in ((1, 896), (128, 2048), (32, 4864)):
        x = torch.randn(rows, width * (2 if slug == "activation" else 1), device=device, dtype=torch.float16)
        w = torch.linspace(.75, 1.25, width, dtype=x.dtype, device=device)
        if slug == "relu":
            builtin = lambda: x.relu()
            yield Probe(f"relu-{rows}x{width}", builtin, builtin, lambda: kernel.relu(x), 2 * x.nbytes, True)
        elif slug == "mlx-rmsnorm":
            builtin = lambda: F.rms_norm(x, (width,), w, 1e-5)

            def oracle():
                values = x.float()
                return (values * torch.rsqrt(values.square().mean(-1, keepdim=True) + 1e-5) * w.float()).to(x.dtype)

            yield Probe(f"rmsnorm-{rows}x{width}", oracle, builtin, lambda: kernel.rmsnorm_forward(x, w, 1e-5),
                        2 * x.nbytes + w.nbytes)
        else:
            a, b = x.chunk(2, -1)
            for label, invoke, activation in (("silu", "silu_and_mul", F.silu),
                                              ("gelu", "gelu_and_mul", F.gelu)):
                yield Probe(f"{label}-gate-{rows}x{width}",
                            lambda: (activation(a.float()) * b.float()).to(x.dtype),
                            lambda: activation(a) * b,
                            lambda: getattr(kernel, invoke)(torch.empty_like(a), x),
                            x.nbytes + a.nbytes)


_NF4 = (-1, -.6961928, -.52507305, -.39491749, -.28444138, -.18477343, -.09105004, 0.,
        .0795803, .1609302, .2461123, .33791524, .44070983, .562617, .72295684, 1.)
_FP4 = (0., 1 / 192, 2 / 3, 1., 1 / 3, .5, 1 / 6, .25)
_FP4 = (*_FP4, *(-x for x in _FP4))


def _quantized(kernel, device, slug):
    rng = np.random.default_rng(72)
    group = 64
    spec = ((1, 896, 896), (128, 1024, 1536))
    for rows, k, n in spec:
        x = torch.randn(rows, k, device=device, dtype=torch.float16) / 4
        codes = rng.integers(0, 16, (n, k), dtype=np.uint8)
        if slug == "bitsandbytes-mps":
            packed = torch.from_numpy((codes[:, ::2] << 4) | codes[:, 1::2]).to(device)
            scales = torch.full((n, k // group), .125, device=device, dtype=torch.float32)
            for fmt, values in ((1, _FP4), (2, _NF4)):
                dense = torch.from_numpy(np.asarray(values, dtype=np.float32)[codes] / 8).to(device)
                stored_dense = dense.to(x.dtype)

                def reference():
                    return F.linear(x.float(), dense).to(x.dtype)

                def builtin():
                    return F.linear(x, stored_dense)

                def published():
                    call = kernel.gemv_4bit if rows == 1 else kernel.gemm_4bit
                    return call(x, packed, scales, n, group, fmt)

                yield Probe(f"bnb-{'nf4' if fmt == 2 else 'fp4'}-{rows}x{k}x{n}", reference, builtin, published,
                            x.nbytes + packed.nbytes + scales.nbytes + rows * n * 2)
        else:
            shifted = codes.reshape(n, k // 8, 8).astype(np.uint32) << np.arange(0, 32, 4, dtype=np.uint32)
            packed = torch.from_numpy(shifted.sum(-1, dtype=np.uint32)).to(device)
            scales = torch.full((n, k // group), .03125, device=device, dtype=x.dtype)
            biases = torch.full_like(scales, -.25)
            dense = torch.from_numpy((codes.astype(np.float32) - 8) / 32).to(device)
            stored_dense = dense.to(x.dtype)

            def reference():
                return F.linear(x.float(), dense).to(x.dtype)

            def builtin():
                return F.linear(x, stored_dense)

            def published():
                if rows == 1:
                    return kernel.affine_qmv(x, packed, scales, biases, n, group, 4)
                return kernel.affine_qmm_t(x, packed, scales, biases, group, 4)

            yield Probe(f"affine-q4-g64-{rows}x{k}x{n}", reference, builtin, published,
                        x.nbytes + packed.nbytes + scales.nbytes + biases.nbytes + rows * n * 2)


def _topk(kernel, device):
    for rows, n, k in ((1, 256, 8), (32, 64, 4), (128, 128, 8)):
        logits = torch.randn(rows, n, device=device)
        # Integer ranks yield widely separated values. Tied routes have no
        # shared order contract between the two kernels.
        logits = logits.argsort(dim=-1, stable=True).float() / n

        def reference():
            scores, index = logits.topk(k, dim=-1)
            return scores.softmax(-1), index.to(torch.int32)

        yield Probe(f"router-{rows}x{n}-k{k}", reference, reference, lambda: tuple(kernel.top_k(logits, k, True)),
                    logits.nbytes + rows * k * 8)


def _maxsim(kernel, device):
    for docs, qlen, dlen, dim in ((32, 24, 96, 128), (96, 32, 128, 128)):
        q = torch.randn(2, qlen, dim, device=device, dtype=torch.float16) / 4
        d = torch.randn(2, docs, dlen, dim, device=device, dtype=q.dtype) / 4
        ql = torch.tensor([qlen - 3, qlen], device=device, dtype=torch.int32)
        dl = torch.full((2, docs), dlen - 6, device=device, dtype=torch.int32)
        positions = torch.arange(dlen, device=device)
        qmask = torch.arange(qlen, device=device) >= ql[:, None]

        def reference():
            dots = torch.einsum("bqd,bktd->bkqt", q.float(), d.float())
            best = dots.masked_fill(positions >= dl[..., None, None], -torch.inf).amax(-1)
            return best.masked_fill(qmask[:, None, :], 0).sum(-1)

        yield Probe(f"maxsim-{docs}docs-{qlen}q-{dlen}d", reference, reference,
                    lambda: kernel.score_candidates_padded(q, d, ql, dl), q.nbytes + d.nbytes + 2 * docs * 4)


def event_oracle(kernel):
    import ctypes
    import threading

    slot = torch.full((1,), -1, device="mps", dtype=torch.int32)
    torch.mps.synchronize()
    address = kernel.cpu_address(slot)
    if not address:
        raise NotImplementedError("The published package does not expose shared storage for this MPS tensor")
    handle = kernel.event_new()
    armed = threading.Event()
    errors = []

    def signal():
        try:
            if not armed.wait(1.0):
                raise TimeoutError("Consumer did not queue on the shared event")
            ctypes.c_int32.from_address(address).value = 24
        except Exception as exc:
            errors.append(str(exc))
        finally:
            kernel.cpu_signal(handle, 1)

    producer = threading.Thread(target=signal, daemon=True)
    producer.start()
    try:
        kernel.gpu_wait(handle, 1, True)
        out = slot + 5
    finally:
        armed.set()
        producer.join(2.0)
    if producer.is_alive() or errors:
        raise RuntimeError(f"Shared-event producer did not complete: {errors}")
    torch.mps.synchronize()
    return {"expected": 29, "actual": int(out.item()), "signal": int(kernel.signaled(handle))}


def probes(repo, kernel, device):
    slug = repo.split("/")[-1]
    if slug in ("ggml-attn", "metal-flash-sdpa"):
        yield from _attention(kernel, device, slug)
    elif slug == "paged-attention":
        yield from _paged(kernel, device)
    elif slug == "ggml-gated-delta-net":
        yield from _ggml_delta(kernel, device)
    elif slug == "ggml-quantization":
        yield from _ggml_quant(kernel, device)
    elif slug in ("activation", "relu", "mlx-rmsnorm"):
        yield from _activations(kernel, device, slug)
    elif slug in ("bitsandbytes-mps", "mlx-quantization-metal-kernels"):
        yield from _quantized(kernel, device, slug)
    elif slug == "topk":
        yield from _topk(kernel, device)
    elif slug == "maxsim":
        yield from _maxsim(kernel, device)
    elif slug != "mps-events":
        if device != "mps":
            raise NotImplementedError("The original K1 reference fixture is MPS-specific")
        from sol_k1_cases import hub_cases

        for name, reference, arms, args, byte_count in hub_cases(repo, kernel):
            def builtin():
                return reference(*args)

            yield Probe(name, builtin, builtin, lambda: arms["hub"](*args), byte_count, slug == "einops")
