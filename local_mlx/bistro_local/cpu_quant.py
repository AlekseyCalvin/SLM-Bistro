"""Torch-CPU quantization on Arm: the `dynamic_int4` scheme, and the quantized engine `dynamic_int8` needs.

`dynamic_int4` (8da4w) stores Linear weights as int4 in groups of 32 with bf16 scales and quantizes activations to
int8 per row on every call, through PyTorch's KleidiAI kernels (`torch._dyn_quant_matmul_4bit`). PyTorch has a fast
kernel for this only on Arm CPUs with the dot-product extension, and only for bf16 group scales. Everywhere else the op
runs a scalar reference that also stores the weights as float32, so the scheme is offered only where `available()`.
The output head goes to int8 weight-only: on Qwen2.5-1.5B a 4-bit head raised perplexity 12.97 → 14.63 for 10% speed.

Nothing here changes `bistro/`: the scheme is added to `bistro.cpu_kernels.SCHEMES` at startup, so the engine's
existing `apply_cpu_quantization` path picks it up."""
from __future__ import annotations

import platform

import torch
from torch import nn

from bistro import cpu_kernels as CK

NAME = "dynamic_int4"
GROUP = 32


def available() -> bool:
    kai = getattr(torch.backends, "kleidiai", None)
    return platform.machine().lower() in ("arm64", "aarch64") and kai is not None and bool(kai.is_available())


ROWS = 4096   # rows quantized per step: float32 temporaries stay near ROWS*K*16 bytes, which macOS does not hand back


def pack(w: torch.Tensor, group: int = GROUP) -> torch.Tensor:
    """[N, K] float weights to KleidiAI's packed layout (symmetric int4, offset 8, two per byte)."""
    N, K = w.shape
    nib = torch.empty(N, K // 2, dtype=torch.uint8)
    scales = torch.empty(N, K // group, dtype=torch.bfloat16)
    for r in range(0, N, ROWS):
        t = w[r:r + ROWS].detach().float().reshape(-1, group)
        s = (t.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 7.0).to(torch.bfloat16)
        q = torch.round(t / s.float()).clamp_(-8, 7).add_(8).to(torch.uint8).reshape(-1, K)
        nib[r:r + ROWS] = q[:, 1::2] << 4 | q[:, ::2]
        scales[r:r + ROWS] = s.reshape(-1, K // group)
    packed = torch._dyn_quant_pack_4bit_weight(nib, scales, None, group, K, N)
    if packed.dtype != torch.uint8:   # float32 scales or an odd shape: PyTorch packed for its reference kernel
        raise ValueError(f"[{N}x{K}] did not take the KleidiAI kernel")
    return packed


def int8_linear(lin: nn.Linear) -> CK.Int8WeightOnlyLinear:
    """`Int8WeightOnlyLinear` built in row chunks (per-row scales, rounded to bf16 before quantizing)."""
    N, K = lin.weight.shape
    m = CK.Int8WeightOnlyLinear.__new__(CK.Int8WeightOnlyLinear)
    CK._QLinear.__init__(m, K, N, lin.bias, torch.bfloat16)
    q, sc = torch.empty(N, K, dtype=torch.int8), torch.empty(N, dtype=torch.bfloat16)
    for r in range(0, N, ROWS):
        t = lin.weight[r:r + ROWS].detach().float()
        s = (t.abs().amax(dim=1).clamp_min(1e-8) / 127.0).to(torch.bfloat16)
        q[r:r + ROWS] = torch.round(t / s.float()[:, None]).clamp_(-127, 127).to(torch.int8)
        sc[r:r + ROWS] = s
    m.register_buffer("qweight", q)
    m.register_buffer("scale", sc)
    return m


class Int4DynamicLinear(CK._QLinear):
    LABEL = NAME

    def __init__(self, w: torch.Tensor, bias, act_dtype=None, group: int = GROUP):
        N, K = w.shape
        super().__init__(K, N, bias, torch.float32)   # the groupwise kernels take float32 activations
        if K % group:
            raise ValueError(f"in_features={K} is not a multiple of {group}")
        self.group = group
        self.register_buffer("qweight", pack(w, group))

    @classmethod
    def from_linear(cls, lin: nn.Linear, act_dtype=None, group: int = GROUP):
        return cls(lin.weight, lin.bias, act_dtype, group)

    def _mm(self, x2):
        return torch._dyn_quant_matmul_4bit(x2.contiguous(), self.qweight, self.group, self.in_features, self.out_features)


HEAD = "int8"   # output head: "int8" (weight-only), "int4" (dynamic, like the body) or "keep"


def _quantize_head(model: nn.Module, how: str = "") -> str:
    how = how or HEAD
    try:
        head = model.get_output_embeddings()
    except Exception:
        return ""
    name = next((n for n, m in model.named_modules() if m is head), None) if isinstance(head, nn.Linear) else None
    if not name or how == "keep":
        return ""
    parent_name, _, child = name.rpartition(".")
    new = int8_linear(head) if how == "int8" else Int4DynamicLinear.from_linear(head)
    setattr(model.get_submodule(parent_name) if parent_name else model, child, new)
    return f"{name} → {new.LABEL}"


def install() -> list[str]:
    """Register what this CPU supports; returns the quant choices to add to the BISTRO dropdown."""
    qe = torch.backends.quantized
    if qe.engine == "none" and "qnnpack" in qe.supported_engines:
        qe.engine = "qnnpack"   # macOS wheels start with no engine, and `dynamic_int8` fails with NoQEngine
    if platform.system() == "Darwin":   # macOS kept 2.8 GB of a whole-matrix int8 head's float32 temporaries
        orig_i8 = CK.Int8WeightOnlyLinear.from_linear.__func__
        CK.Int8WeightOnlyLinear.from_linear = classmethod(
            lambda cls, lin, act_dtype=None: int8_linear(lin) if act_dtype in (None, torch.bfloat16) else orig_i8(cls, lin, act_dtype))
    if not available():
        return []
    CK.SCHEMES[NAME] = Int4DynamicLinear
    from bistro import engine as E

    orig = E.quantize_linears

    def quantize_linears(model, scheme, skip_lm_head=None, log=None):
        if scheme != NAME:
            return orig(model, scheme, skip_lm_head=skip_lm_head, log=log)
        done, kept = orig(model, NAME, skip_lm_head=True, log=log)
        head = _quantize_head(model)
        if head and log:
            log(head)
        return done, kept

    E.quantize_linears = quantize_linears
    return [NAME]
