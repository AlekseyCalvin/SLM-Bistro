"""Optional torch quantizers that are not part of PyTorch itself.

`torchao` and `hqq` are offered only when their packages import; the catalogue checks for them before drawing a
row. They run in the same place as the CPU quantizers (before the model is placed), and they are converted at load
rather than saved as a portable folder. A missing package is an import error, never a silent float model.
"""
from __future__ import annotations

import torch
from torch import nn

SCHEMES = {"torchao_int4", "torchao_int8", "hqq_int4", "hqq_int8"}


def _torchao(model, scheme: str):
    from torchao.quantization import quantize_

    if scheme.endswith("int4"):
        try:
            from torchao.quantization import Int4WeightOnlyConfig

            config = Int4WeightOnlyConfig(group_size=128)
        except (ImportError, TypeError):
            from torchao.quantization import int4_weight_only

            config = int4_weight_only(group_size=128)
    else:
        try:
            from torchao.quantization import Int8WeightOnlyConfig

            config = Int8WeightOnlyConfig()
        except (ImportError, TypeError):
            from torchao.quantization import int8_weight_only

            config = int8_weight_only()
    quantize_(model, config)
    return model, scheme


def _hqq(model, scheme: str):
    from hqq.core.quantize import BaseQuantizeConfig, HQQLinear

    bits = 4 if scheme.endswith("int4") else 8
    config = BaseQuantizeConfig(nbits=bits, group_size=64)
    dtype = next(model.parameters()).dtype
    device = next(model.parameters()).device

    for module in list(model.modules()):
        for child, sub in list(module.named_children()):
            if isinstance(sub, nn.Linear) and child != "lm_head":
                setattr(module, child, HQQLinear(sub, config, compute_dtype=dtype, device=device))
    return model, scheme


def apply(model, scheme: str):
    if scheme.startswith("torchao"):
        return _torchao(model, scheme)
    if scheme.startswith("hqq"):
        return _hqq(model, scheme)
    raise ValueError(f"Unknown optional torch quantizer: {scheme}")
