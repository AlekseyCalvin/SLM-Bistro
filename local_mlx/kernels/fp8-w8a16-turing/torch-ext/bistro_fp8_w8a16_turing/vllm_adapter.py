"""Opt-in compressed-tensors scheme at vLLM 59d58fd."""

import torch
import vllm.envs as envs
from compressed_tensors.quantization import QuantizationStrategy
from vllm.model_executor.kernels.linear import init_wfp8_a16_linear_kernel
from vllm.model_executor.kernels.linear.scaled_mm.ScaledMMLinearKernel import FP8ScaledMMLinearKernel
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsW8A16Fp8,
)
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    create_fp8_scale_parameter,
    create_fp8_weight_parameter,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kFp8StaticChannelSym
from vllm.model_executor.parameter import ChannelQuantScaleParameter
from vllm.platforms import current_platform

from . import linear


class TuringW8A16Kernel(FP8ScaledMMLinearKernel):
    @classmethod
    def is_supported(cls, compute_capability=None):
        if not current_platform.is_cuda():
            return False, "requires CUDA"
        if envs.VLLM_BATCH_INVARIANT:
            return False, "requires ordinary (non-batch-invariant) execution"
        if compute_capability is None:
            cap = current_platform.get_device_capability()
            compute_capability = cap.to_int() if cap is not None else None
        return (True, None) if compute_capability == 75 else (False, "requires SM75")

    @classmethod
    def can_implement(cls, config):
        if config.weight_quant_key != kFp8StaticChannelSym:
            return False, "requires symmetric per-channel FP8"
        if config.input_dtype != torch.float16 or config.out_dtype != torch.float16:
            return False, "requires fp16 activations and output"
        return True, None

    def apply_weights(self, layer, x, bias=None):
        weight, scale, _, _ = self._get_layer_params(layer)
        # CT post-load exposes [K,N] as a transpose of the original [N,K].
        return linear(x, weight.t(), scale, bias)

    def apply_scaled_mm(self, **kwargs):
        raise NotImplementedError("SM75 weight-only linear consumes fp16 activations")


class TuringScheme(CompressedTensorsW8A16Fp8):
    def create_weights(self, layer, input_size_per_partition, output_partition_sizes,
                       input_size, output_size, params_dtype, weight_loader, **kwargs):
        n = sum(output_partition_sizes)
        k = input_size_per_partition
        layer.logical_widths = output_partition_sizes
        layer.input_size_per_partition = k
        layer.output_size_per_partition = n
        layer.orig_dtype = params_dtype
        layer.weight_block_size = None
        layer.register_parameter("weight", create_fp8_weight_parameter(n, k, weight_loader))
        layer.register_parameter("weight_scale", create_fp8_scale_parameter(
            ChannelQuantScaleParameter, output_partition_sizes, k, None, weight_loader,
        ))
        self.linear_kernel = init_wfp8_a16_linear_kernel(
            weight_quant_key=self.weight_quant_key,
            activation_quant_key=self.activation_quant_key,
            weight_shape=layer.weight.shape,
            input_dtype=self.input_dtype,
            out_dtype=self.out_dtype,
            force_kernel=TuringW8A16Kernel,
            module_name="Bistro Turing channel FP8 W8A16",
        )


class TuringCompressedTensorsConfig(CompressedTensorsConfig):
    def _get_scheme_from_parts(self, weight_quant, input_quant, output_quant=None,
                               format=None, layer_name=None):
        selected = super()._get_scheme_from_parts(
            weight_quant, input_quant, output_quant, format, layer_name,
        )
        if (
            isinstance(selected, CompressedTensorsW8A16Fp8)
            and selected.strategy == QuantizationStrategy.CHANNEL
            and not selected.is_static_input_scheme
            and selected.input_dtype == selected.out_dtype == torch.float16
            and TuringW8A16Kernel.is_supported()[0]
        ):
            return TuringScheme(weight_quant, is_static_input_scheme=False)
        return selected


def register():
    """Call before loading model config in each vLLM GPU worker."""
    register_quantization_config("compressed-tensors")(TuringCompressedTensorsConfig)
