"""Optional vLLM 59d58fd backend for fresh D256 prefill."""

from dataclasses import dataclass

import torch
import vllm.envs as envs
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionBackend,
    TritonAttentionImpl,
    TritonAttentionMetadata,
    TritonAttentionMetadataBuilder,
)

from . import supports_d256, wheel
from .prefill import is_fresh_prefill

_BASE_HEAD_DIMS = frozenset((32, 64, 96, 128))


@dataclass
class FATuringMetadata(TritonAttentionMetadata):
    fat_prefill: bool = False


class FATuringBuilder(TritonAttentionMetadataBuilder):
    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build)
        return FATuringMetadata(
            **vars(metadata),
            fat_prefill=not fast_build and common_prefix_len == 0 and is_fresh_prefill(common_attn_metadata),
        )

    def build_for_cudagraph_capture(self, common_attn_metadata):
        metadata = super().build_for_cudagraph_capture(common_attn_metadata)
        metadata.fat_prefill = False
        return metadata


class FATuringImpl(TritonAttentionImpl):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._fat_varlen = wheel().flash_attn_varlen_func
        self._fat_head_ok = self.head_size in _BASE_HEAD_DIMS or (self.head_size == 256 and supports_d256())

    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output,
                output_scale=None, output_block_scale=None):
        if (
            attn_metadata is not None and getattr(attn_metadata, "fat_prefill", False)
            and self._fat_head_ok and self.attn_type == AttentionType.DECODER
            and self.kv_cache_dtype in ("auto", "float16")
            and self.sliding_window == (-1, -1) and self.sinks is None
            and self.alibi_slopes is None and not self.logits_soft_cap
            and self.kv_sharing_target_layer_name is None and self.chunk_lookback < 0
            and self.dcp_world_size == self.pcp_world_size == 1
            and not envs.VLLM_BATCH_INVARIANT
            and output_scale is None and output_block_scale is None
            and key is not None and value is not None
            and query.dtype == key.dtype == value.dtype == torch.float16
            and not torch.cuda.is_current_stream_capturing()
        ):
            tokens = attn_metadata.num_actual_tokens
            offsets = attn_metadata.query_start_loc
            length = attn_metadata.max_query_len
            # KV was already written by the inherited separate cache-update op.
            result = self._fat_varlen(
                query[:tokens], key[:tokens], value[:tokens], offsets, offsets, length, length,
                softmax_scale=self.scale, causal=True,
            )
            output[:tokens].view_as(result).copy_(result)
            return output

        return super().forward(
            layer, query, key, value, kv_cache, attn_metadata, output, output_scale, output_block_scale
        )


class FATuringBackend(TritonAttentionBackend):
    supported_dtypes = [torch.float16]

    @classmethod
    def supports_compute_capability(cls, capability):
        return capability.to_int() == 75

    @staticmethod
    def get_name():
        return "CUSTOM"

    @staticmethod
    def get_impl_cls():
        return FATuringImpl

    @staticmethod
    def get_builder_cls():
        return FATuringBuilder
