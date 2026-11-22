"""CPU Linear replacements built on PyTorch's native int8/int4 matmul kernels (no extra packages).

- `Int8WeightOnlyLinear` (`int8_weight_only`): per-channel symmetric int8 weights, float activations,
  `torch._weight_int8pack_mm`. Halves weight traffic of bf16, quarters fp32.
- `Int4WeightOnlyLinear` (`int4_weight_only`): group-wise asymmetric uint4 weights (tinygemm layout, group 128 →
  64 → 32), float activations, `torch._weight_int4pack_mm_for_cpu`.
- `Int8DynamicLinear`: per-token int8 activations × per-channel int8 weights through `torch._int_mm`, the integer
  GEMM meant to replace the deprecated `torch.ao` quantized Linear. Only the startup probe uses it: on the Space's
  Ice Lake Xeon it runs 5x slower than fbgemm's dynamic int8 at decode shape.

Both weight-only kernels take bfloat16 activations: their float32 path is scalar (Space Xeon, 2048→8192 at M=1:
int4 0.9 ms with bf16 vs 29 ms with fp32 activations; fp32 dense 4.9 ms)."""
from __future__ import annotations

import gc

import torch
import torch.nn as nn


class _QLinear(nn.Module):
    LABEL = "q"

    def __init__(self, in_features: int, out_features: int, bias: torch.Tensor | None, act_dtype: torch.dtype | None):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.register_buffer("bias", None if bias is None else bias.detach().float().clone(), persistent=True)
        self.act_dtype = act_dtype

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}, act={self.act_dtype}"

    def _mm(self, x2: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape, dt = x.shape, x.dtype
        x2 = x.reshape(-1, self.in_features)
        y = self._mm(x2.to(self.act_dtype))
        if self.bias is not None:
            y = y + self.bias.to(y.dtype)
        return y.to(dt).reshape(*shape[:-1], self.out_features)


class Int8WeightOnlyLinear(_QLinear):
    LABEL = "int8_weight_only"

    def __init__(self, w: torch.Tensor, bias, act_dtype=None):
        super().__init__(w.shape[1], w.shape[0], bias, act_dtype or torch.bfloat16)
        w = w.detach().float()
        scale = w.abs().amax(dim=1).clamp_min(1e-8) / 127.0
        self.register_buffer("qweight", torch.round(w / scale[:, None]).clamp_(-127, 127).to(torch.int8).contiguous())
        # scales live in the activation dtype the kernel needs (no per-call cast or cache: torch.compile guards on both)
        self.register_buffer("scale", scale.to(self.act_dtype).contiguous())

    @classmethod
    def from_linear(cls, lin: nn.Linear, act_dtype=None):
        return cls(lin.weight, lin.bias, act_dtype)

    @classmethod
    def from_codes(cls, qweight: torch.Tensor, scale: torch.Tensor, bias, act_dtype=None):
        """Rebuild from saved int8 codes [N, K] and per-row scales (no float weight needed)."""
        new = cls.__new__(cls)
        _QLinear.__init__(new, qweight.shape[1], qweight.shape[0], bias, act_dtype or torch.bfloat16)
        new.register_buffer("qweight", qweight.to(torch.int8).contiguous())
        new.register_buffer("scale", scale.to(new.act_dtype).contiguous())
        return new

    def _mm(self, x2):
        return torch._weight_int8pack_mm(x2.contiguous(), self.qweight, self.scale)


class Int4WeightOnlyLinear(_QLinear):
    LABEL = "int4_weight_only"

    def __init__(self, w: torch.Tensor, bias, act_dtype=None, group: int = 128):
        N, K = w.shape
        super().__init__(K, N, bias, act_dtype or torch.bfloat16)
        g = next((c for c in (group, 64, 32) if K % c == 0), None)
        if g is None or K % 2:
            raise ValueError(f"in_features={K} has no int4 group size")
        self.group = g
        w = w.detach().float().reshape(N, K // g, g)
        lo, hi = w.amin(-1), w.amax(-1)
        scale = ((hi - lo) / 15.0).clamp_min(1e-8)
        q = torch.round((w - lo[..., None]) / scale[..., None]).clamp_(0, 15).to(torch.int32).reshape(N, K)
        zero = lo + scale * 8.0  # tinygemm: w ≈ (q − 8)·scale + zero
        self.register_buffer("qweight", torch._convert_weight_to_int4pack_for_cpu(q.contiguous(), 1))
        self.register_buffer("scales_zeros", torch.stack([scale, zero], dim=-1).transpose(0, 1).to(self.act_dtype).contiguous())  # [K/g, N, 2]

    @classmethod
    def from_linear(cls, lin: nn.Linear, act_dtype=None, group: int = 128):
        return cls(lin.weight, lin.bias, act_dtype, group)

    @classmethod
    def from_codes(cls, q: torch.Tensor, scales_zeros: torch.Tensor, group: int, bias, act_dtype=None):
        """Rebuild from saved uint4 codes [N, K] (int32) and [K/g, N, 2] scales/zeros; packs for this CPU's kernel."""
        new = cls.__new__(cls)
        _QLinear.__init__(new, q.shape[1], q.shape[0], bias, act_dtype or torch.bfloat16)
        new.group = group
        new.register_buffer("qweight", torch._convert_weight_to_int4pack_for_cpu(q.contiguous(), 1))
        new.register_buffer("scales_zeros", scales_zeros.to(new.act_dtype).contiguous())
        return new

    def _mm(self, x2):
        return torch._weight_int4pack_mm_for_cpu(x2.contiguous(), self.qweight, self.group, self.scales_zeros)


class Int8DynamicLinear(_QLinear):
    LABEL = "int8 dynamic (_int_mm)"

    def __init__(self, w: torch.Tensor, bias, act_dtype=None):
        super().__init__(w.shape[1], w.shape[0], bias, act_dtype)
        w = w.detach().float()
        scale = w.abs().amax(dim=1).clamp_min(1e-8) / 127.0
        self.register_buffer("qweight_t", torch.round(w / scale[:, None]).clamp_(-127, 127).to(torch.int8).t().contiguous())
        self.register_buffer("scale", scale.contiguous())

    @classmethod
    def from_linear(cls, lin: nn.Linear, act_dtype=None):
        return cls(lin.weight, lin.bias, act_dtype or torch.float32)

    @classmethod
    def from_codes(cls, qweight: torch.Tensor, scale: torch.Tensor, bias, act_dtype=None):
        new = cls.__new__(cls)
        _QLinear.__init__(new, qweight.shape[1], qweight.shape[0], bias, act_dtype or torch.float32)
        new.register_buffer("qweight_t", qweight.to(torch.int8).t().contiguous())
        new.register_buffer("scale", scale.float().contiguous())
        return new

    def _mm(self, x2):
        xf = x2.float()
        sx = xf.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
        xq = torch.round(xf / sx).clamp_(-127, 127).to(torch.int8)
        return torch._int_mm(xq, self.qweight_t).float() * sx * self.scale


SCHEMES = {
    "int8_weight_only": Int8WeightOnlyLinear,
    "int4_weight_only": Int4WeightOnlyLinear,
}


def quantize_linears(model: nn.Module, scheme: str, skip_lm_head: bool | None = None, log=None) -> tuple[int, int]:
    """Swap every nn.Linear for the scheme's module in place; returns (replaced, kept). int4 keeps `lm_head` float."""
    cls = SCHEMES[scheme]
    if skip_lm_head is None:
        skip_lm_head = cls is Int4WeightOnlyLinear
    try:
        head = model.get_output_embeddings()
    except Exception:
        head = None
    targets = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear) and not (skip_lm_head and m is head)]
    done = kept = 0
    for name, lin in targets:
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        try:
            new = cls.from_linear(lin)
        except (ValueError, RuntimeError) as e:
            kept += 1
            if log and kept <= 3:
                log(f"kept `{name}` float ({e})")
            continue
        setattr(parent, child, new)
        done += 1
        if done % 32 == 0:
            gc.collect()
    gc.collect()
    return done, kept


def dynamic_int8_inplace(model: nn.Module, per_channel: bool = False) -> int:
    """`torch.ao.quantization.quantize_dynamic` over nn.Linear without its full-model deepcopy or a whole float32 copy:
    each Linear is upcast to float32 and swapped for fbgemm's dynamic int8 Linear in turn, then the remaining float
    tensors (embeddings, norms) go to float32, the activation dtype those kernels take. Returns the number swapped.
    fbgemm quantizes activations with one scale per call (per tensor), so outlier tokens coarsen every row of a batch."""
    from torch.ao.quantization import default_dynamic_qconfig, per_channel_dynamic_qconfig
    return _dynamic_inplace(model, per_channel_dynamic_qconfig if per_channel else default_dynamic_qconfig)


def dynamic_fp16_inplace(model: nn.Module) -> int:
    """fbgemm's float16-weight Linear: half the weight bytes of float32, float32 activations and accumulation. Rows are
    computed independently (no activation quantization), so a k-token verification pass matches k single-token steps."""
    from torch.ao.quantization import float16_dynamic_qconfig
    return _dynamic_inplace(model, float16_dynamic_qconfig)


def _dynamic_inplace(model: nn.Module, qc) -> int:
    from torch.ao.nn.quantized.dynamic import Linear as DynLinear
    targets = [n for n, m in model.named_modules() if type(m) is nn.Linear]
    for i, name in enumerate(targets):
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        lin = getattr(parent, child)
        lin.float()
        lin.qconfig = qc
        setattr(parent, child, DynLinear.from_float(lin))
        if i % 32 == 31:
            gc.collect()
    model.float()
    gc.collect()
    return len(targets)


def dyn_quant_4bit_pack(w: torch.Tensor, group: int) -> torch.Tensor:
    """Pack [N, K] float weights for `torch._dyn_quant_matmul_4bit` (symmetric int4 + 8, two per byte)."""
    N, K = w.shape
    tq = w.float().reshape(-1, group)
    scales = tq.abs().amax(dim=1, keepdim=True).clamp_min(torch.finfo(torch.float32).eps) / 7.0
    q = tq.div(scales).add(8.5).to(torch.int8).clamp(max=15).reshape(N, K)
    packed = (q[:, 1::2] << 4 | q[:, ::2]).to(torch.uint8)
    return torch._dyn_quant_pack_4bit_weight(packed, scales.squeeze().contiguous(), None, group, K, N)


def dyn_linear(lin: nn.Linear, scheme: str) -> nn.Module:
    """One nn.Linear → fbgemm's dynamic Linear (`dynamic_int8`, `dynamic_int8_channel` or `dynamic_fp16`)."""
    from torch.ao.nn.quantized.dynamic import Linear as DynLinear
    from torch.ao.quantization import default_dynamic_qconfig, float16_dynamic_qconfig, per_channel_dynamic_qconfig
    lin.float()
    lin.qconfig = (float16_dynamic_qconfig if scheme == "dynamic_fp16" else
                   per_channel_dynamic_qconfig if "channel" in scheme else default_dynamic_qconfig)
    return DynLinear.from_float(lin)


def have_da8w4() -> bool:
    """torchao's x86 int8-activation × int4-weight kernel is present only in source builds with USE_CPU_KERNELS=1."""
    try:
        import torchao  # noqa: F401
        return "CPU" in torch._C._dispatch_dump("torchao::da8w4_linear_cpu")
    except Exception:
        return False


class QEmbedding(nn.Module):
    """Embedding table stored compactly: `int8 rows` (symmetric int8, one scale per row: a quarter of fp32), or `fp16` /
    `bf16`. Lookups gather the stored rows and convert only those to the output dtype, so the cost per token is a few
    rows. Matters for checkpoints whose embeddings dominate the bytes, like Gemma 3n/4 per-layer embeddings."""

    def __init__(self, num: int, dim: int, fmt: str, out_dtype: torch.dtype, padding_idx=None):
        super().__init__()
        self.num_embeddings, self.embedding_dim, self.fmt, self.out_dtype = num, dim, fmt, out_dtype
        self.padding_idx = padding_idx
        store = {"int8 rows": torch.int8, "fp16": torch.float16, "bf16": torch.bfloat16}[fmt]
        self.register_buffer("qweight", torch.empty(num, dim, dtype=store))
        self.register_buffer("scale", torch.ones(num, 1, dtype=torch.float32) if fmt == "int8 rows" else None)

    @classmethod
    def from_embedding(cls, emb: nn.Embedding, fmt: str, out_dtype: torch.dtype | None = None):
        w = emb.weight.detach()
        new = cls(w.shape[0], w.shape[1], fmt, out_dtype or w.dtype, emb.padding_idx)
        if fmt == "int8 rows":
            wf = w.float()
            scale = wf.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
            new.qweight = torch.round(wf / scale).clamp_(-127, 127).to(torch.int8)
            new.scale = scale
        else:
            new.qweight = w.to(new.qweight.dtype).contiguous()
        # keep the module's own scaling hooks (e.g. Gemma's sqrt(d) embed scale lives in the parent, not here)
        if hasattr(emb, "embed_scale"):
            new.embed_scale = emb.embed_scale
        return new

    @property
    def weight(self) -> torch.Tensor:
        """Dequantized table, for code that reads `.weight` directly (tied heads, unembedding, steering)."""
        w = self.qweight.to(self.out_dtype)
        return w * self.scale.to(self.out_dtype) if self.scale is not None else w

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        rows = self.qweight[ids].to(self.out_dtype)
        if self.scale is not None:
            rows = rows * self.scale[ids].to(self.out_dtype)
        if hasattr(self, "embed_scale"):
            rows = rows * self.embed_scale.to(self.out_dtype)
        return rows

    def extra_repr(self) -> str:
        return f"{self.num_embeddings}, {self.embedding_dim}, fmt={self.fmt}, out={self.out_dtype}"
