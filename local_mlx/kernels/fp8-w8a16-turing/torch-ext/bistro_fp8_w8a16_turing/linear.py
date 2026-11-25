"""The checkpoint stays in [N,K] byte layout. Outputs and bias use FP16."""
import torch
import triton
import triton.language as tl


@triton.jit
def _e4m3_div256(byte):
    magnitude = byte.to(tl.uint16) & 0x7F
    sign = (byte.to(tl.uint16) & 0x80) << 8
    bits = tl.where(magnitude == 0x7F, 0x7E00, magnitude << 7) | sign
    return bits.to(tl.uint16).to(tl.float16, bitcast=True)


@triton.jit
def _epilogue(acc, S, B, cols, N, BIAS: tl.constexpr):
    scale = tl.load(S + cols, cols < N, 0).to(tl.float32) * 256.0
    scaled = acc * scale
    if BIAS:
        scaled += tl.load(B + cols, cols < N, 0).to(tl.float32)
    return scaled


@triton.jit
def _mv(X, W, P, K: tl.constexpr, N: tl.constexpr, BN: tl.constexpr, CHUNK: tl.constexpr):
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    part = tl.program_id(1)
    k = part * CHUNK + tl.arange(0, CHUNK)
    x = tl.load(X + k, k < K, 0).to(tl.float32)
    w = tl.load(W + cols[:, None] * K + k[None, :], (cols[:, None] < N) & (k[None, :] < K), 0)
    acc = tl.sum(_e4m3_div256(w).to(tl.float32) * x[None, :], axis=1)
    tl.store(P + part * N + cols, acc, cols < N)


@triton.jit
def _mv_rows(X, W, P, M: tl.constexpr, K: tl.constexpr, N: tl.constexpr, BN: tl.constexpr, CHUNK: tl.constexpr):
    """Split-K GEMV for up to 8 rows: each FP8 weight tile is read and decoded once for every row."""
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    part = tl.program_id(1)
    k = part * CHUNK + tl.arange(0, CHUNK)
    w = tl.load(W + cols[:, None] * K + k[None, :], (cols[:, None] < N) & (k[None, :] < K), 0)
    w = _e4m3_div256(w).to(tl.float32)
    for row in tl.static_range(M):
        x = tl.load(X + row * K + k, k < K, 0).to(tl.float32)
        tl.store(P + (part * M + row) * N + cols, tl.sum(w * x[None, :], axis=1), cols < N)


@triton.jit
def _dequant(W, S, D, N: tl.constexpr, K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """FP8 bytes [N,K] times the channel scale, written as fp16 [N,K] for cuBLAS."""
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    k = tl.program_id(1) * BK + tl.arange(0, BK)
    mask = (rows[:, None] < N) & (k[None, :] < K)
    w = _e4m3_div256(tl.load(W + rows[:, None] * K + k[None, :], mask, 0)).to(tl.float32)
    scale = tl.load(S + rows, rows < N, 0).to(tl.float32) * 256.0
    tl.store(D + rows[:, None] * K + k[None, :], (w * scale[:, None]).to(tl.float16), mask)


@triton.jit
def _reduce(P, S, B, Y, M, N: tl.constexpr, PARTS: tl.constexpr,
            SP: tl.constexpr, BN: tl.constexpr, BIAS: tl.constexpr):
    row = tl.program_id(1)
    col = tl.program_id(0) * BN + tl.arange(0, BN)
    part = tl.arange(0, SP)
    acc = tl.load(P + (part[:, None] * M + row) * N + col[None, :],
                  (part[:, None] < PARTS) & (col[None, :] < N), 0)
    out = _epilogue(tl.sum(acc, axis=0), S, B, col, N, BIAS)
    tl.store(Y + row * N + col, out, col < N)


def linear(x, weight, scale, bias=None):
    """Multiply fp16 x by channel-scaled e4m3fn (or the equivalent uint8 bytes).

    The final dimension of x is K and weight is contiguous [N, K].
    Each scale is the checkpoint's multiplier, before folding the 256 factor.
    """
    if x.ndim < 1 or weight.ndim != 2 or x.shape[-1] != weight.shape[1]:
        raise ValueError("expected x[..., K] and weight[N, K]")
    n, k = weight.shape
    if n == 0 or k == 0:
        raise ValueError("N and K must be positive")
    if not x.is_cuda or x.dtype != torch.float16:
        raise TypeError("x must be CUDA float16")
    if weight.device != x.device or weight.dtype not in (torch.float8_e4m3fn, torch.uint8):
        raise TypeError("weight must be e4m3fn/uint8 on x.device")
    if not weight.is_contiguous():
        raise ValueError("weight must be contiguous [N, K]")
    if scale.device != x.device or not scale.is_floating_point() or scale.shape not in ((n,), (n, 1)):
        raise ValueError("scale must be floating point [N] or [N,1] on x.device")
    if bias is not None and (bias.device != x.device or bias.shape != (n,) or bias.dtype != x.dtype):
        raise ValueError("bias must be fp16 [N] on x.device")

    x_rows = x.reshape(-1, k).contiguous()
    m = x_rows.shape[0]
    dst = x.new_empty((*x.shape[:-1], n))
    if m == 0:
        return dst

    weight_bytes = weight.view(torch.uint8)
    scales = scale.contiguous()
    biases = scales if bias is None else bias.contiguous()
    if m <= 8:
        # Decode and speculative verification: bandwidth-bound, so read the FP8 bytes once per group of
        # up to four rows (eight unrolled rows spill registers on sm75 and run slower than two passes).
        chunk = 1024
        parts = triton.cdiv(k, chunk)
        out_rows = dst.view(-1, n)
        for first in range(0, m, 4):
            rows = x_rows[first:first + 4]
            group = rows.shape[0]
            partial = torch.empty((parts, group, n), device=x.device, dtype=torch.float32)
            if group == 1:
                _mv[(triton.cdiv(n, 8), parts)](rows, weight_bytes, partial, k, n, 8, chunk, num_warps=4)
            else:
                _mv_rows[(triton.cdiv(n, 8), parts)](rows, weight_bytes, partial, group, k, n, 8, chunk,
                                                     num_warps=4)
            _reduce[(triton.cdiv(n, 64), group)](
                partial, scales, biases, out_rows[first:first + group], group, n, parts,
                triton.next_power_of_2(parts), 64, bias is not None, num_warps=4,
            )
    else:
        # Prefill: compute-bound. Triton has no MMA on sm75, so dequantize once and use cuBLAS tensor cores.
        dense = torch.empty((n, k), device=x.device, dtype=torch.float16)
        _dequant[(triton.cdiv(n, 32), triton.cdiv(k, 256))](weight_bytes, scales, dense, n, k, 32, 256, num_warps=4)
        out = torch.nn.functional.linear(x_rows, dense, bias)
        dst.view(-1, n).copy_(out)
    return dst
