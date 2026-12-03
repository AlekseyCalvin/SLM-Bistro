"""Packed 800h storage and split-K Metal decode for the LFM3-1.7B layout.

The layout follows riceharvest/lfm3-kv800. Four growing layers store 200
bytes per aged token apiece, including E4M3 metadata. Two other layers
keep four sink tokens and a 256-token recent window.
"""
from __future__ import annotations

import math
from functools import lru_cache

import mlx.core as mx
from mlx_vlm.models.cache import RotatingKVCache, _BaseCache

from .kernels.mlx_kv import LN2, _grow_buf, _splitk_reduce_exp2_kernel
from .kv800_mlx import BLK, LAG, NSINK, QUANT_LAYERS, WIN, WINDOW_LAYERS


def _pack(codes, bits):
    width = 32 // bits
    return (codes.reshape(*codes.shape[:-1], -1, width).astype(mx.uint32)
            << (mx.arange(width, dtype=mx.uint32) * bits)).sum(-1)


def _unpack(words, bits):
    width = 32 // bits
    return ((words[..., None] >> (mx.arange(width, dtype=mx.uint32) * bits)) & ((1 << bits) - 1)).flatten(-2)


def _params(x, axis, levels):
    lo = x.min(axis=axis, keepdims=True)
    hi = x.max(axis=axis, keepdims=True)
    low = mx.to_fp8(lo)
    scale = mx.to_fp8((hi - lo) / levels)
    codes = mx.clip(mx.round((x - mx.from_fp8(low, mx.float32)) /
                             mx.maximum(mx.from_fp8(scale, mx.float32), 1e-8)), 0, levels)
    return codes, low.squeeze(axis), scale.squeeze(axis)


def _rotate(x):
    return mx.hadamard_transform(x, scale=128 ** -0.5)


@lru_cache(maxsize=1)
def _decode():
    return mx.fast.metal_kernel(
        name="bistro_kv800_decode",
        input_names=["Q", "K", "KL", "KS", "V", "VL", "VS", "KT", "VT", "freqs", "params", "qscale"],
        output_names=["partial_out", "partial_max", "partial_sum"],
        header=r"""
        METAL_FUNC float e4m3(uint b) {
            const uint e = (b >> 3) & 15, m = b & 7;
            if (e == 0) return (b & 128 ? -1.0f : 1.0f) * float(m) * 0.001953125f;
            return as_type<float>(((b & 128) << 24) | ((e + 120) << 23) | (m << 20));
        }
        """,
        source=r"""
        const uint lane = thread_index_in_simdgroup;
        const uint simd = simdgroup_index_in_threadgroup;
        const uint part = threadgroup_position_in_grid.x;
        const uint head = threadgroup_position_in_grid.y;
        const uint batch = threadgroup_position_in_grid.z;
        const uint kv = batch * 4 + head / 4;
        const uint pair = batch * 2 + head / 8;
        const uint packed = params[0], count = params[1], parts = params[2], span = params[3];
        const uint kstride = params[4], vstride = params[5], groupstride = params[6], tstride = params[7];
        const uint begin = part * span + simd;
        const uint end = metal::min((part + 1) * span, count);
        const uint which = (batch * 16 + head) * parts + part;
        float4 q = float4(Q[(batch * 16 + head) * 128 + lane * 4],
                          Q[(batch * 16 + head) * 128 + lane * 4 + 1],
                          Q[(batch * 16 + head) * 128 + lane * 4 + 2],
                          Q[(batch * 16 + head) * 128 + lane * 4 + 3]) * qscale[0];
        float4 accum = float4(0);
        float maximum = -INFINITY, denom = 0;
        for (uint t = begin; t < end; t += 4) {
            float4 k, v;
            if (t < packed) {
                const uint row = kv * kstride + t;
                const uint vrow = kv * vstride + t;
                const uint metadata = (kv * groupstride + t / 256) * 128;
                const uint packed_k = K[row * 8 + lane / 4];
                const uint packed_other = K[row * 8 + (lane ^ 16) / 4];
                const uint packed_v = V[vrow * 4 + lane / 8];
                const uint vm = pair * vstride + t;
                const float vl = e4m3(VL[vm]), vs = e4m3(VS[vm]);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i) {
                    const uint d = lane * 4 + i, d2 = d ^ 64;
                    const uint code = (packed_k >> ((d % 16) * 2)) & 3;
                    k[i] = metal::fma(float(code), e4m3(KS[metadata + d]), e4m3(KL[metadata + d]));
                    const float freq = freqs[d % 64];
                    if (freq != 0.0f) {
                        const uint code2 = (packed_other >> ((d % 16) * 2)) & 3;
                        const float other = metal::fma(float(code2), e4m3(KS[metadata + d2]), e4m3(KL[metadata + d2]));
                        float c;
                        const float s = metal::sincos(float(t) * freq, c);
                        k[i] = k[i] * c + (d < 64 ? -other : other) * s;
                    }
                    v[i] = metal::fma(float((packed_v >> (d % 32)) & 1), vs, vl);
                }
            } else {
                const uint row = (kv * tstride + t - packed) * 128 + lane * 4;
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i) {
                    k[i] = float(KT[row + i]);
                    v[i] = VT[row + i];
                }
            }
            const float score = metal::simd_sum(metal::dot(q, k));
            const float next = metal::max(maximum, score);
            const float a = denom > 0 ? metal::fast::exp2(maximum - next) : 0;
            const float b = metal::fast::exp2(score - next);
            accum = accum * a + v * b;
            denom = denom * a + b;
            maximum = next;
        }
        threadgroup float mxs[4], sums[4];
        threadgroup float4 vecs[128];
        if (lane == 0) { mxs[simd] = maximum; sums[simd] = denom; }
        vecs[simd * 32 + lane] = accum;
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (simd == 0) {
            const float m = metal::max(metal::max(mxs[0], mxs[1]), metal::max(mxs[2], mxs[3]));
            float4 out = float4(0);
            float sum = 0;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) {
                const float w = sums[i] > 0 ? metal::fast::exp2(mxs[i] - m) : 0;
                out += w * vecs[i * 32 + lane];
                sum += w * sums[i];
            }
            if (lane == 0) { partial_max[which] = m; partial_sum[which] = sum; }
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) partial_out[which * 128 + lane * 4 + i] = out[i];
        }
        """,
    )


class KV800Cache(_BaseCache):
    def __init__(self, rope):
        self.rope = rope
        self.freqs = mx.pad(rope.base ** (-mx.arange(rope.angles, dtype=mx.float32) / 64),
                            [(0, 64 - rope.angles)])
        self.offset = self.packed = self.pending = 0
        self.k = self.kl = self.ks = self.v = self.vl = self.vs = None
        self.kt = self.vt = None

    def _flush(self):
        end = (max(0, self.offset - LAG) // BLK) * BLK
        n = end - self.packed
        if not n:
            return
        b = self.kt.shape[0]
        t = mx.arange(self.packed, end)
        pre = self.rope(self.kt[..., :n, :].astype(mx.float32), position_ids=-t)
        pre = pre.reshape(b, 4, n // BLK, BLK, 128)
        codes, kl, ks = _params(pre, 3, 3)
        self.k = _grow_buf(self.k, _pack(codes.reshape(b, 4, n, 128), 2), self.packed)
        self.kl = _grow_buf(self.kl, kl, self.packed // BLK, 1)
        self.ks = _grow_buf(self.ks, ks, self.packed // BLK, 1)
        rotated = _rotate(self.vt[..., :n, :].astype(mx.float32))
        pairs = rotated.reshape(b, 2, 2, n, 128).transpose(0, 1, 3, 2, 4).reshape(b, 2, n, 256)
        bits, vl, vs = _params(pairs, 3, 1)
        bits = bits.reshape(b, 2, n, 2, 128).transpose(0, 1, 3, 2, 4).reshape(b, 4, n, 128)
        self.v = _grow_buf(self.v, _pack(bits, 1), self.packed)
        self.vl = _grow_buf(self.vl, vl[..., None], self.packed)
        self.vs = _grow_buf(self.vs, vs[..., None], self.packed)
        self.kt = mx.contiguous(self.kt[..., n:self.pending, :])
        self.vt = mx.contiguous(self.vt[..., n:self.pending, :])
        self.pending -= n
        self.packed = end

    def update_and_fetch(self, keys, values):
        size = keys.shape[-2]
        # A prefill chunk sees its own keys exact. Single-token decode ages
        # blocks before it attends, as in the upstream decode scheduler.
        if size > 1:
            self._flush()
        self.kt = _grow_buf(self.kt, keys, self.pending)
        self.vt = _grow_buf(self.vt, values, self.pending)
        self.offset += size
        self.pending += size
        if size == 1:
            self._flush()
        return None, None

    def make_mask(self, n, window_size=None, return_array=False):
        if window_size:
            raise ValueError("The KV800 growing layers require full causal attention.")
        if return_array:
            return mx.arange(self.offset + n)[None, :] <= mx.arange(self.offset, self.offset + n)[:, None]
        return "causal" if n > 1 else None

    def _dense(self, dtype):
        kt = self.kt[..., :self.pending, :].astype(dtype)
        vt = self.vt[..., :self.pending, :].astype(dtype)
        if not self.packed:
            return kt, vt
        b, m = kt.shape[0], self.packed
        codes = _unpack(self.k[..., :m, :], 2).reshape(b, 4, m // BLK, BLK, 128)
        kl, ks = (mx.from_fp8(x[..., :m // BLK, None, :], mx.float32) for x in (self.kl, self.ks))
        k = self.rope((codes * ks + kl).reshape(b, 4, m, 128), position_ids=mx.arange(m))
        vl, vs = (mx.repeat(mx.from_fp8(x[..., :m, :], mx.float32), 2, axis=1) for x in (self.vl, self.vs))
        v = _rotate(_unpack(self.v[..., :m, :], 1) * vs + vl)
        return mx.concatenate([k.astype(dtype), kt], axis=2), mx.concatenate([v.astype(dtype), vt], axis=2)

    def attend(self, queries, keys, values, *, scale, mask=None, sinks=None):
        if self.packed == 0 or queries.shape[-2] != 1 or mask is not None or sinks is not None:
            k, v = self._dense(queries.dtype)
            return mx.fast.scaled_dot_product_attention(queries, k, v, scale=scale, mask=mask, sinks=sinks)
        b = queries.shape[0]
        parts = min(64, math.ceil(self.offset / 256))
        span = math.ceil(self.offset / parts)
        params = mx.array([self.packed, self.offset, parts, span, self.k.shape[2], self.v.shape[2],
                           self.kl.shape[2], self.kt.shape[2]], mx.uint32)
        rotated_tail = _rotate(self.vt.astype(mx.float32))
        shape = (b, 16, 1, parts)
        partials = _decode()(
            inputs=[queries, self.k, self.kl, self.ks, self.v, self.vl, self.vs, self.kt, rotated_tail,
                    self.freqs, params, mx.array([scale / LN2], mx.float32)],
            grid=(parts * 128, 16, b), threadgroup=(128, 1, 1),
            output_shapes=[(*shape, 128), shape, shape], output_dtypes=[mx.float32] * 3,
        )
        (out,) = _splitk_reduce_exp2_kernel(128)(
            inputs=[*partials, mx.array([16, 1, parts], mx.int32)],
            grid=(16 * 32, b, 1), threadgroup=(32, 1, 1),
            output_shapes=[queries.shape], output_dtypes=[mx.float32],
        )
        return _rotate(out).astype(queries.dtype)

    @property
    def state(self):
        return tuple(a for a in (self.k, self.kl, self.ks, self.v, self.vl, self.vs, self.kt, self.vt) if a is not None)

    @property
    def nbytes(self):
        return sum(a.nbytes for a in self.state)

    def size(self):
        return self.offset

    def empty(self):
        return not self.offset

    def is_trimmable(self):
        # Quantizing an old block discards its exact values.
        return False


def build(model, caches):
    from .kernels.mlx_kv import patch_mlx_attention

    layers = model.layers
    full = [i for i, layer in enumerate(layers) if getattr(layer, "layer_type", "") == "full_attention"]
    if full != sorted(QUANT_LAYERS + WINDOW_LAYERS):
        raise ValueError("KV800 requires the LFM3-1.7B text model's six full-attention layers.")
    if any((layers[i].self_attn.n_heads, layers[i].self_attn.n_kv_heads, layers[i].self_attn.head_dim) != (16, 4, 128)
           for i in full):
        raise ValueError("KV800 requires 16 query heads, 4 key/value heads and 128 channels per head.")
    if not patch_mlx_attention(model):
        raise RuntimeError("The LFM3 attention dispatch could not be attached.")
    caches = list(caches)
    for i in WINDOW_LAYERS:
        caches[i] = RotatingKVCache(max_size=NSINK + WIN, keep=NSINK)
    for i in QUANT_LAYERS:
        caches[i] = KV800Cache(layers[i].self_attn.rope)
    return caches
