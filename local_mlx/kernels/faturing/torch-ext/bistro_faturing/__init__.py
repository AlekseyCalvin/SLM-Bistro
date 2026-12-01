"""Adapters for the separate FATuring sm75 extension wheel."""

from functools import lru_cache
from importlib import import_module


@lru_cache(maxsize=1)
def supports_d256():
    extension = import_module("flash_attn_turing")
    return bool(getattr(extension, "supports_d256", False))


@lru_cache(maxsize=1)
def wheel():
    import_module("flash_attn_turing")
    return import_module("flash_attention_interface")


def register_transformers():
    from transformers import AttentionInterface
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS

    from .transformers_adapter import attention

    wheel()
    AttentionInterface.register("fa_turing", attention)
    ALL_MASK_ATTENTION_FUNCTIONS.register("fa_turing", ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])
    return "fa_turing"


def register_vllm():
    from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend

    wheel()
    slot = AttentionBackendEnum.CUSTOM
    path = "bistro_faturing.vllm_adapter.FATuringBackend"
    if slot.is_overridden() and slot.get_path() != path:
        raise RuntimeError("vLLM CUSTOM attention is already registered")
    register_backend(slot, path)
    return slot.name
