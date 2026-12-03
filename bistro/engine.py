"""Universal adaptive model & pipeline engine for CPU Small Language & Multimodal Models.

Handles:
- Standard Causal LMs, Hybrid/SSM/Mamba/RWKV/Recurrent/Looped/MoE models, custom remote-code prototypes
- Vision-Language Models (VLMs: ImageTextToText, Vision2Seq, custom Moondream/Florence/Qwen-VL/SmolVLM)
- Audio/Speech-to-Text & Seq2Seq models
- Dynamic weights format resolution (safetensors, pytorch_model.bin, sharded checkpoints, GGUF files)
- On-the-fly CPU quantization (optimum-quanto int8/int4/float8, PyTorch dynamic int8, bfloat16/float16)
- Dynamic reasoning/thinking trace capability & parameter discovery
- Context window RoPE scaling overrides & single-model RAM hygiene
"""
from contextlib import nullcontext
import functools
import gc
import json
import inspect
import os
import re
import sys
import time
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import transformers
from huggingface_hub import HfApi
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
)


def _get_tf_cls(name: str) -> Any:
    """Safely retrieve optional Auto* classes across Transformers v4 and v5."""
    try:
        return getattr(transformers, name, None)
    except Exception:
        return None


from .config import (
    CHATML_FALLBACK_TEMPLATE,
    BF16_DECODE_SLOWER,
    CPU_THREADS,
    DEVICE,
    FASTEST_CPU_DTYPE,
    OFFLOAD_DIR,
    resolve_repo_id,
)
from . import arch_bridge  # noqa: F401  (installs the transformers-4 remote-code shims before any load)
from .cpu_kernels import SCHEMES as CPU_SCHEMES
from .cpu_kernels import dynamic_fp16_inplace, dynamic_int8_inplace, quantize_linears
from .muse2_compat import patch_muse2_tokenizer, register_muse2
from .telemetry import clear_hf_disk_cache, log_space, ram_telemetry, release_process_ram
from .model_metadata import (ReasoningCapability, _detect_is_base_model, _detect_max_context, detect_reasoning_support)

# Muse-research/Muse2-* ships no modeling code (`muse` package is unpublished): register a native implementation.
register_muse2()


def _tokenizer_from_file(repo_id: str, token: str | None) -> Any:
    """Build a fast tokenizer from a bare `tokenizer.json` (repos that ship no tokenizer_config.json)."""
    try:
        from huggingface_hub import hf_hub_download
        from transformers import PreTrainedTokenizerFast

        path = os.path.join(repo_id, "tokenizer.json") if os.path.isdir(repo_id) else hf_hub_download(repo_id, "tokenizer.json", token=token)
        return PreTrainedTokenizerFast(tokenizer_file=path)
    except Exception:
        return None


def _tensor_bytes(t: Any) -> int:
    if getattr(t, "is_meta", False) or getattr(getattr(t, "device", None), "type", "") == "meta":
        return 0
    data = getattr(t, "_data", None)
    if data is not None:
        inner = _tensor_bytes(data)
        scale = getattr(t, "_scale", None)
        s_bytes = _tensor_bytes(scale) if scale is not None else 0
        return inner + s_bytes
    if hasattr(t, "numel") and hasattr(t, "element_size"):
        return int(t.numel() * t.element_size())
    return 0


def _model_mb(model: nn.Module) -> float:
    total = 0
    for p in model.parameters():
        total += _tensor_bytes(p)
    for b in model.buffers():
        total += _tensor_bytes(b)
    return round(total / (1024 ** 2), 1)




def materialize_and_fix_model(
    model: nn.Module,
    target_device: str | torch.device = "cpu",
    target_dtype: torch.dtype | None = None,
) -> nn.Module:
    """Eliminate any leftover `meta` parameters/buffers, tie input/output embeddings safely,
    and patch custom remote-code CPU attention kernels (e.g. Pragya FlexAttention -> CPU SDPA).
    """
    if model is None:
        raise RuntimeError("Model failed to load (loader returned None); check the repo ID / architecture support.")
    dev = torch.device(target_device)

    # 0. MoE/Hybrid configs: several `transformers` code paths read `config.num_experts`, which e.g.
    #    `GraniteMoeHybridConfig` (dense variants with num_local_experts=0) does not define.
    for _cfg in {id(c): c for c in (getattr(model, "config", None), getattr(getattr(model, "base_model", None), "config", None)) if c is not None}.values():
        try:
            if not hasattr(_cfg, "num_experts"):
                _cfg.num_experts = int(
                    getattr(_cfg, "num_local_experts", None) or getattr(_cfg, "n_routed_experts", None) or 0
                )
            if int(getattr(_cfg, "num_experts", 0) or 0) == 0 and getattr(_cfg, "output_router_logits", False):
                _cfg.output_router_logits = False
        except Exception:
            pass

    # Muse2 chat turns end with <|im_end|> (id 4) in addition to <|eos|> (id 7)
    if type(model).__name__ == "Muse2ForCausalLM" and getattr(model, "generation_config", None) is not None:
        model.generation_config.eos_token_id = [4, 7]

    # CircuitGPT models: bridge attribute names and disable KV cache (cache implementation differs from HF standard)
    if "circuitgpt" in type(model).__name__.lower():
        _cfg = getattr(model, "config", None)
        if _cfg is not None:
            if hasattr(_cfg, "n_layer") and not hasattr(_cfg, "num_hidden_layers"):
                _cfg.num_hidden_layers = _cfg.n_layer
            if hasattr(_cfg, "d_model") and not hasattr(_cfg, "hidden_size"):
                _cfg.hidden_size = _cfg.d_model
            if hasattr(_cfg, "n_head") and not hasattr(_cfg, "num_attention_heads"):
                _cfg.num_attention_heads = _cfg.n_head
            _cfg.use_cache = False
        model._validate_model_kwargs = lambda model_kwargs: None

    # 1. Patch custom remote-code modules (e.g., Pragya-EXP2 `kernel.py` which defaults to CUDA FlexAttention)
    if dev.type == "cpu":
        for mname, mod in list(sys.modules.items()):
            if "transformers_modules" in mname and mod is not None:
                mdict = getattr(mod, "__dict__", {})
                if "_USE_XFORMERS" in mdict and "_XFORMERS_OK" in mdict and "fused_attention" in mdict:
                    mod._USE_XFORMERS = True
                    mod._XFORMERS_OK = False

    if "pragya" in type(model).__name__.lower() and hasattr(model, "forward") and not getattr(model, "_bistro_pragya_patched", False):
        _orig_fwd = model.forward

        @functools.wraps(_orig_fwd)
        def _pragya_safe_forward(
            input_ids=None,
            attention_mask=None,
            labels=None,
            logits_to_keep=0,
            past_key_values=None,
            use_cache=None,
            **kwargs,
        ):
            if labels is not None and isinstance(labels, torch.Tensor):
                labels = torch.where(labels == -100, torch.full_like(labels, -1), labels)
            out = _orig_fwd(
                input_ids=input_ids,
                attention_mask=None,
                labels=labels,
                logits_to_keep=logits_to_keep,
                past_key_values=past_key_values,
                use_cache=use_cache,
                **kwargs,
            )
            if (
                labels is not None
                and getattr(out, "logits", None) is not None
                and input_ids is not None
                and out.logits.size(1) == input_ids.size(1) - 1
            ):
                out.logits = torch.cat([out.logits, out.logits[:, -1:, :]], dim=1)
            return out

        model.forward = _pragya_safe_forward
        model._bistro_pragya_patched = True

    # 2. Tie input & output embeddings before checking meta tensors
    try:
        if hasattr(model, "tie_weights"):
            model.tie_weights()
    except Exception:
        pass

    try:
        in_emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
        out_emb = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
        if in_emb is not None and out_emb is not None and hasattr(in_emb, "weight") and hasattr(out_emb, "weight"):
            iw, ow = in_emb.weight, out_emb.weight
            iw_meta = getattr(iw, "is_meta", False) or iw.device.type == "meta"
            ow_meta = getattr(ow, "is_meta", False) or ow.device.type == "meta"
            if ow_meta and not iw_meta:
                out_emb.weight = in_emb.weight
            elif iw_meta and not ow_meta:
                in_emb.weight = out_emb.weight
            elif getattr(getattr(model, "config", None), "tie_word_embeddings", False) and iw.shape == ow.shape:
                out_emb.weight = in_emb.weight
    except Exception:
        pass

    # 3. Materialize any remaining meta parameters or buffers in-place (avoids `Cannot copy out of meta tensor`)
    for _, sub in model.named_modules():
        for pname, p in list(sub._parameters.items()):
            if p is not None and (getattr(p, "is_meta", False) or p.device.type == "meta"):
                dt = target_dtype if (target_dtype is not None and p.is_floating_point()) else (p.dtype if p.is_floating_point() else torch.float32)
                new_p = nn.Parameter(torch.zeros(p.shape, dtype=dt, device=dev), requires_grad=p.requires_grad)
                nn.init.normal_(new_p, mean=0.0, std=0.02)
                sub._parameters[pname] = new_p
        for bname, b in list(sub._buffers.items()):
            if b is not None and (getattr(b, "is_meta", False) or b.device.type == "meta"):
                if bname == "inv_freq" and b.ndim == 1:
                    dim = b.numel() * 2
                    base = float(getattr(sub, "base", getattr(getattr(model, "config", None), "rope_theta", 10000.0)) or 10000.0)
                    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=dev) / float(dim)))
                    sub._buffers[bname] = inv_freq
                else:
                    dt = target_dtype if (target_dtype is not None and b.is_floating_point()) else b.dtype
                    sub._buffers[bname] = torch.zeros(b.shape, dtype=dt, device=dev)

    # 4. Move to target device and target floating-point dtype safely
    try:
        if target_dtype is not None:
            first_p = next(model.parameters(), None)
            if first_p is not None and first_p.is_floating_point() and (first_p.dtype != target_dtype or first_p.device != dev):
                model = model.to(device=dev, dtype=target_dtype)
            else:
                model = model.to(device=dev)
        else:
            model = model.to(device=dev)
    except NotImplementedError:
        model = model.to_empty(device=dev)
        if hasattr(model, "tie_weights"):
            try:
                model.tie_weights()
            except Exception:
                pass
    except Exception:
        pass

    return model




@dataclass
class LoadedBundle:
    repo_id: str
    model: nn.Module
    tokenizer: Any = None
    processor: Any = None
    image_processor: Any = None
    feature_extractor: Any = None
    pipe: Any = None
    config: Any = None
    task: str = "text-generation"
    arch_class: str = ""
    model_type: str = ""
    modality: str = "text"           # "text", "vision-text", "audio-text", "multimodal"
    dtype_str: str = "float32"
    quant_mode: str = "none"
    load_mode: str = "in RAM"
    n_params: int = 0
    max_context_length: int = 2048
    template_source: str = "native"
    is_base_model: bool = False
    reasoning: ReasoningCapability = field(default_factory=ReasoningCapability)
    active_adapters: list[str] = field(default_factory=list)
    gguf_file: str = ""

    def summary(self) -> str:
        ram = ram_telemetry()
        p_str = f"{self.n_params / 1e6:.2f}M" if self.n_params < 1e9 else f"{self.n_params / 1e9:.2f}B"
        q_str = f" · quant={self.quant_mode}" if self.quant_mode not in ("none", "") else ""
        if "float8" in self.quant_mode and DEVICE == "cpu":
            q_str += " (⚠ no CPU float8 kernel: slow decode)"
        peft_str = f" · PEFT={','.join(self.active_adapters)}" if self.active_adapters else ""
        r_str = f" · thinking={self.reasoning.mechanism}" if self.reasoning.supported else ""
        return (
            f"{self.repo_id} [{self.arch_class} / {self.model_type}] · {p_str} params · {self.dtype_str}{q_str} · "
            f"task={self.task} ({self.modality}) · ctx={self.max_context_length} · template={self.template_source}"
            f"{r_str}{peft_str} · RAM {ram['rss_gb']:.2f}G rss / {ram['avail_gb']:.2f}G free"
        )


def _detect_gguf_file(repo_id: str, explicit_gguf: str = "", token: str | None = None) -> str:
    """Detect if user specified a GGUF file or if the repo only holds GGUF weights."""
    if explicit_gguf and explicit_gguf.strip():
        return explicit_gguf.strip()
    if os.path.isdir(repo_id):
        files = os.listdir(repo_id)
    else:
        try:
            files = HfApi(token=token or None).list_repo_files(repo_id)
        except Exception:
            return ""
    has_std = any(f.endswith((".safetensors", ".bin", ".pt", ".pth", ".h5", ".msgpack")) for f in files)
    ggufs = [f for f in files if f.endswith(".gguf")]
    if not has_std and ggufs:
        for pref in ("Q4_K_M", "Q8_0", "Q5_K_M", "Q4_0", "F16", "BF16"):
            for g in ggufs:
                if pref.lower() in g.lower():
                    return g
        return ggufs[0]
    return ""






def _apply_rope_scaling(cfg: Any, rope_mode: str, rope_factor: float) -> bool:
    """Apply dynamic RoPE scaling override to config to widen maximum context length on CPU."""
    if not rope_mode or rope_mode == "none" or rope_factor <= 1.0:
        return False
    scaling_dict = {"type": rope_mode, "rope_type": rope_mode, "factor": float(rope_factor)}
    modified = False
    for target in (cfg, getattr(cfg, "text_config", None), getattr(cfg, "llm_config", None)):
        if target is not None and hasattr(target, "rope_scaling"):
            try:
                target.rope_scaling = scaling_dict
                modified = True
            except Exception:
                pass
            for max_attr in ("max_position_embeddings", "n_positions", "seq_length"):
                cur = getattr(target, max_attr, None)
                if isinstance(cur, int) and cur > 0:
                    try:
                        setattr(target, max_attr, int(cur * rope_factor))
                    except Exception:
                        pass
    return modified


def _resolve_task_and_loader(cfg: Any, repo_id: str) -> tuple[str, str, list[Any]]:
    """Determine task, modality ('text', 'vision-text', 'audio-text'), and ordered AutoModel classes to try."""
    archs = [a.lower() for a in (getattr(cfg, "architectures", None) or [])]
    mtype = str(getattr(cfg, "model_type", "") or "").lower()
    repo_l = repo_id.lower()

    def _valid_classes(*names_or_cls) -> list[Any]:
        out = []
        for item in names_or_cls:
            c = _get_tf_cls(item) if isinstance(item, str) else item
            if c is not None and c not in out:
                out.append(c)
        return out

    # Check Audio / Speech models
    if (
        any("speech" in a or "whisper" in a or "audio" in a or "wav2vec" in a for a in archs)
        or mtype in ("whisper", "speech_to_text", "wav2vec2", "qwen2_audio", "ultravox")
        or "whisper" in repo_l
    ):
        if "audio" in mtype and "text" in mtype:
            return (
                "audio-text-to-text",
                "audio-text",
                _valid_classes("AutoModelForAudioTextToText", "AutoModelForSpeechSeq2Seq", AutoModelForCausalLM, AutoModel),
            )
        return (
            "automatic-speech-recognition",
            "audio-text",
            _valid_classes("AutoModelForSpeechSeq2Seq", "AutoModelForAudioTextToText", AutoModel),
        )

    # Check Vision-Language / Multimodal models
    has_vision = (
        hasattr(cfg, "vision_config")
        or any(
            k in a
            for a in archs
            for k in ("vision", "vl", "llava", "idefics", "paligemma", "florence", "moondream", "qwen2vl", "smolvlm", "internvl", "blip", "git", "pix2struct")
        )
        or any(k in mtype for k in ("vlm", "vl", "llava", "idefics", "paligemma", "florence", "moondream", "blip", "git", "pix2struct", "qwen2_vl", "qwen2_5_vl"))
        or any(k in repo_l for k in ("vlm", "-vl", "moondream", "florence", "llava", "paligemma"))
    )
    if has_vision:
        return (
            "image-text-to-text",
            "vision-text",
            _valid_classes("AutoModelForImageTextToText", "AutoModelForVision2Seq", AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoModel),
        )

    # Check Encoder-Decoder Seq2Seq models (T5, BART, Marian, etc.)
    if getattr(cfg, "is_encoder_decoder", False) or any("seq2seq" in a or "conditionalgeneration" in a for a in archs):
        if mtype in ("t5", "mt5", "bart", "mbart", "Marian", "pegasus", "blenderbot", "led", "longt5", "switch_transformers"):
            return "text2text-generation", "text", _valid_classes(AutoModelForSeq2SeqLM, AutoModelForCausalLM, AutoModel)

    # Default Causal / Hybrid / SSM / Recurrent LM
    return (
        "text-generation",
        "text",
        _valid_classes(AutoModelForCausalLM, AutoModelForSeq2SeqLM, "AutoModelForImageTextToText", AutoModel),
    )


def _fp32_fits(repo_id: str, token: str | None) -> bool:
    """True when the repo's float32 weights (counted from safetensors headers, no download) fit in a third of RAM."""
    try:
        from huggingface_hub import get_safetensors_metadata

        n = sum(get_safetensors_metadata(repo_id, token=token).parameter_count.values())
    except Exception:
        return False
    return 0 < n * 4 / 1024 ** 3 <= ram_telemetry()["total_gb"] / 3


def apply_cpu_quantization(model: nn.Module, quant_mode: str, repo_id: str = "") -> tuple[nn.Module, str]:
    """Apply in-RAM CPU weight quantization (optimum-quanto or torch dynamic quantization) with Space logging."""
    q = (quant_mode or "none").lower().strip()
    if q in ("none", "", "auto"):
        return model, "none"

    t0 = time.perf_counter()
    before_mb = _model_mb(model)
    log_space("QUANT", f"Starting on-load CPU quantization `{q}` for `{repo_id}` (before={before_mb:.1f} MB)...")

    if q.startswith("plan:"):
        from .quant_plan import apply_plan, plan_label
        plan = json.loads(quant_mode.strip()[5:])
        done = apply_plan(model, plan, log=lambda m: log_space("QUANT", m))
        label = plan_label(plan)
        log_space("QUANT", f"Completed plan `{label}` in {time.perf_counter() - t0:.2f}s · "
                           + " · ".join(f"{g}: " + ", ".join(f"{k}×{n}" for k, n in d.items()) for g, d in done.items())
                           + f" · {before_mb:.1f} MB -> {_model_mb(model):.1f} MB")
        return model, label

    if "torch dynamic" in q or q.startswith("dynamic_int8"):
        # per-channel weight scales cut error on outlier rows; fbgemm's per-channel kernel is ~15% slower (startup probe)
        label = "dynamic_int8_channel" if "channel" in q else "dynamic_int8"
        dynamic_int8_inplace(model, per_channel="channel" in q)
        after_mb = _model_mb(model)
        log_space("QUANT", f"Completed `{label}` in {time.perf_counter() - t0:.2f}s · {before_mb:.1f} MB -> {after_mb:.1f} MB")
        return model, label

    if q.startswith("dynamic_fp16"):
        n = dynamic_fp16_inplace(model)
        log_space("QUANT", f"Completed `dynamic_fp16` in {time.perf_counter() - t0:.2f}s · {n} Linear · "
                           f"{before_mb:.1f} MB -> {_model_mb(model):.1f} MB")
        return model, "dynamic_fp16"

    if q in CPU_SCHEMES:
        done, kept = quantize_linears(model, q, log=lambda m: log_space("QUANT", m))
        after_mb = _model_mb(model)
        log_space("QUANT", f"Completed `{q}` in {time.perf_counter() - t0:.2f}s · {done} Linear swapped, {kept} kept float · "
                           f"{before_mb:.1f} MB -> {after_mb:.1f} MB")
        return model, q

    if "quanto" in q or q in ("int8", "int4", "float8"):
        try:
            from optimum.quanto import freeze, qfloat8, qint4, qint8, quantize
            # quanto's CPU int8/int4 kernels take bfloat16 activations; on float32 every weight is dequantized each token
            first_dt = next(model.parameters()).dtype
            if first_dt != torch.bfloat16 and ("int4" in q or "int8" in q):
                log_space("QUANT", f"Casting {str(first_dt).replace('torch.', '')} -> bfloat16 for quanto's CPU kernels")
                model = model.to(dtype=torch.bfloat16)
            target_q = qint4 if "int4" in q else (qfloat8 if "float8" in q else qint8)
            label = "quanto_int4" if target_q == qint4 else ("quanto_float8" if target_q == qfloat8 else "quanto_int8")
            try:
                quantize(model, weights=target_q, exclude=["lm_head"])
            except TypeError:
                quantize(model, weights=target_q)
            freeze(model)
            gc.collect()
            after_mb = _model_mb(model)
            log_space("QUANT", f"Completed `{label}` in {time.perf_counter() - t0:.2f}s · {before_mb:.1f} MB -> {after_mb:.1f} MB")
            if target_q == qfloat8 and DEVICE == "cpu":
                log_space("QUANT", "⚠ quanto has no CPU float8 matmul: each token converts every weight back to "
                                   f"{str(first_dt).replace('torch.', '')} (~10x slower than quanto_int8 at the same size)")
            return model, label
        except Exception as e:
            log_space("QUANT", f"Optimum-quanto `{q}` failed ({type(e).__name__}: {e}), falling back to `dynamic_int8`...")
            if "int8" in q:
                dynamic_int8_inplace(model)
                return model, f"dynamic_int8 (fallback: {type(e).__name__})"
            raise
    return model, q


# Optional local lifecycle instrumentation. The hosted Space leaves this empty.
LOAD_EVENTS = []


def _load_event(stage, **counts):
    for callback in tuple(LOAD_EVENTS):
        callback(stage, **counts)


class BistroEngine:
    """Manages loaded models, tokenizers, processors, pipelines, and single-model RAM hygiene on CPU."""

    def __init__(self):
        self.cache: dict[str, LoadedBundle] = {}
        self.current_key: str = ""

    @property
    def current(self) -> LoadedBundle | None:
        return self.cache.get(self.current_key)

    @staticmethod
    def _drop(bundle: LoadedBundle) -> None:
        """Release what other modules keep pointing at a model (compiled forward, block drafters) before eviction."""
        from . import speculative
        from .accel import release_compiled
        try:
            release_compiled(getattr(bundle, "model", None))
            speculative.release()
        except Exception as e:
            log_space("RAM", f"release of compiled/drafter state failed: {type(e).__name__}: {e}")

    def unload_all(self, prune_disk: bool = False) -> str:
        n_prev = len(self.cache)
        for b in self.cache.values():
            self._drop(b)
        self.cache.clear()
        self.current_key = ""
        release_process_ram()
        msg = f"Unloaded {n_prev} model(s) from RAM."
        log_space("UNLOAD", msg)
        if prune_disk:
            msg += " · " + clear_hf_disk_cache()
        return msg

    def _evict_other_models(self, keep_key: str = ""):
        """Keep at most one active model in RAM on CPU to prevent memory bloat & swap pressure."""
        evicted = [k.split("|")[0] for k in list(self.cache.keys()) if k != keep_key]
        for k in list(self.cache.keys()):
            if k != keep_key:
                self._drop(self.cache[k])
                del self.cache[k]
        if evicted:
            release_process_ram()
            log_space("RAM", f"Evicted previous cached model(s) {evicted} to keep RAM clean.")

    def load(
        self,
        model_choice: str,
        custom_repo: str = "",
        dtype_choice: str = "auto",
        quant_choice: str = "none",
        load_mode: str = "in RAM",
        attn_impl: str = "auto",
        rope_mode: str = "none",
        rope_factor: float = 1.0,
        trust_remote_code: bool = True,
        gguf_file: str = "",
        hf_token: str = "",
        auto_prune_disk: bool = False,
        force_reload: bool = False,
    ) -> LoadedBundle:
        # Ensure PyTorch CPU thread count stays locked to container cgroup cores
        try:
            if torch.get_num_threads() != CPU_THREADS:
                torch.set_num_threads(CPU_THREADS)
        except Exception:
            pass

        repo_id = resolve_repo_id(model_choice, custom_repo)
        if not repo_id:
            raise ValueError("Please select a model from the menu or enter a Hugging Face Hub repo ID.")

        cache_key = f"{repo_id}|{dtype_choice}|{quant_choice}|{load_mode}|{attn_impl}|{rope_mode}:{rope_factor}|{gguf_file}"
        if not force_reload and cache_key in self.cache:
            self.current_key = cache_key
            return self.cache[cache_key]
        if not force_reload and dtype_choice == "auto":
            # "auto" accepts a copy of the same model already in RAM in any dtype (e.g. float32 loaded by the SAE tab
            # for batched analysis), instead of evicting it to reload the decode-optimal dtype
            tail = cache_key.split("|", 2)[2]
            for k in list(self.cache):
                parts = k.split("|", 2)
                if len(parts) == 3 and parts[0] == repo_id and parts[2] == tail:
                    self.current_key = k
                    return self.cache[k]

        # Evict any previously loaded model BEFORE loading the new one so RAM never piles up
        self._evict_other_models()

        t_load_start = time.perf_counter()
        token = (hf_token or os.environ.get("HF_TOKEN") or "").strip() or None

        # 1. Detect GGUF if applicable
        resolved_gguf = _detect_gguf_file(repo_id, gguf_file, token=token)

        _load_event("config")
        # 2. Load Config (with fallback if custom checkpoint lacks standard config)
        cfg = None
        arch_err: Exception | None = None
        rope_modified = False
        try:
            cfg_kw = {"trust_remote_code": trust_remote_code, "token": token}
            if resolved_gguf:
                cfg_kw["gguf_file"] = resolved_gguf
            from .arch_bridge import load_config_with_fallbacks

            _kw = {k: v for k, v in cfg_kw.items() if k not in ("trust_remote_code", "token")}
            cfg, trust_remote_code = load_config_with_fallbacks(
                repo_id, token, trust_remote_code=trust_remote_code, **_kw
            )
            rope_modified = _apply_rope_scaling(cfg, rope_mode, float(rope_factor or 1.0))
        except Exception as e:
            cfg = None
            if type(e).__name__ == "UnsupportedArchitecture":
                arch_err = e

        task, modality, loader_classes = _resolve_task_and_loader(cfg, repo_id) if cfg else (
            "text-generation",
            "text",
            [AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoModel],
        )

        # 3. Resolve target torch_dtype for CPU / GPU
        q_lower = (quant_choice or "none").lower().strip()
        if dtype_choice == "bfloat16":
            torch_dtype = torch.bfloat16
        elif dtype_choice == "float16":
            torch_dtype = torch.float16
        elif dtype_choice == "float32":
            torch_dtype = torch.float32
        else:
            # "auto": respect explicit float32 config on small/micro CPU checkpoints (e.g. Pragya, Supra2, cagliostro, GPT2)
            cfg_dt = str(getattr(cfg, "torch_dtype", None) or getattr(cfg, "dtype", None) or "").lower()
            h_size = int(getattr(cfg, "hidden_size", getattr(cfg, "n_embd", 2048)) or 2048) if cfg is not None else 2048
            # the native int8/int4 kernels keep the load dtype for activations, so they choose it like unquantized loads
            q_plain = q_lower in ("none", "", "auto") or q_lower in CPU_SCHEMES or q_lower.startswith("plan:")
            qc = getattr(cfg, "quantization_config", None)
            ckpt_quant = str(qc.get("quant_method", "") if isinstance(qc, dict) else getattr(qc, "quant_method", "") or "").lower()
            if DEVICE == "cpu" and q_plain and ("float32" in cfg_dt or h_size <= 768):
                torch_dtype = torch.float32
            elif DEVICE == "cpu" and q_plain and BF16_DECODE_SLOWER and _fp32_fits(repo_id, token):
                # this CPU decodes bf16 slower than fp32 (startup GEMV test): spend the RAM on float32 when it fits
                torch_dtype = torch.float32
            elif DEVICE == "cpu" and "compressed" in ckpt_quant:
                # compressed-tensors checkpoints decompress their int weights on CPU; in bf16 that has overflowed (Spark-X INT8)
                torch_dtype = torch.float32
            else:
                torch_dtype = torch.float16 if DEVICE == "cuda" else FASTEST_CPU_DTYPE

        # fbgemm's dynamic Linears run float32 activations: load float32 when it fits a third of RAM, else bfloat16 and
        # let the in-place swap upcast one Linear at a time (a whole float32 copy of a 2B model would not fit)
        if "dynamic_int8" in q_lower or "dynamic_fp16" in q_lower:
            torch_dtype = torch.float32 if _fp32_fits(repo_id, token) else torch.bfloat16
        elif q_lower.startswith("plan:") and dtype_choice == "auto":
            from .quant_plan import needs_fp32
            if needs_fp32(json.loads(quant_choice.strip()[5:])):
                torch_dtype = torch.float32 if _fp32_fits(repo_id, token) else torch.bfloat16

        log_space(
            "LOAD",
            f"Loading `{repo_id}` · task={task} ({modality}) · target_dtype={str(torch_dtype).replace('torch.', '')} · "
            f"quant={quant_choice} · mode={load_mode} · threads={torch.get_num_threads()}",
        )

        # 4. Load Tokenizer / Processor / ImageProcessor / FeatureExtractor dynamically
        tok, proc, img_proc, feat_ext = None, None, None, None
        tok_kw = {"trust_remote_code": trust_remote_code, "token": token}
        if resolved_gguf:
            tok_kw["gguf_file"] = resolved_gguf

        if modality in ("vision-text", "audio-text", "multimodal"):
            proc_cls = _get_tf_cls("AutoProcessor")
            img_cls = _get_tf_cls("AutoImageProcessor")
            feat_cls = _get_tf_cls("AutoFeatureExtractor")
            if proc_cls is not None:
                try:
                    proc = proc_cls.from_pretrained(repo_id, trust_remote_code=trust_remote_code, token=token)
                except Exception:
                    proc = None
            if img_cls is not None:
                try:
                    img_proc = img_cls.from_pretrained(repo_id, trust_remote_code=trust_remote_code, token=token)
                except Exception:
                    img_proc = getattr(proc, "image_processor", None)
            if feat_cls is not None:
                try:
                    feat_ext = feat_cls.from_pretrained(repo_id, trust_remote_code=trust_remote_code, token=token)
                except Exception:
                    feat_ext = getattr(proc, "feature_extractor", None)

        try:
            tok = AutoTokenizer.from_pretrained(repo_id, **tok_kw)
        except Exception:
            tok = getattr(proc, "tokenizer", None)
            if tok is None:
                try:
                    tok = AutoTokenizer.from_pretrained(repo_id, use_fast=False, **tok_kw)
                except Exception:
                    tok = _tokenizer_from_file(repo_id, token) or AutoTokenizer.from_pretrained("gpt2")

        patch_muse2_tokenizer(tok, cfg)

        # Ensure eos_token, pad_token, chat_template, and base-model detection are set
        had_native_template = bool(
            (tok is not None and getattr(tok, "chat_template", None))
            or (proc is not None and getattr(proc, "chat_template", None))
        )
        is_base = _detect_is_base_model(repo_id, model_choice, had_native_template, cfg)

        template_source = "native"
        if tok is not None:
            if getattr(tok, "eos_token", None) is None and hasattr(tok, "get_vocab"):
                try:
                    vocab = tok.get_vocab()
                    for cand_eos in ("<|endoftext|>", "</s>", "<eos>", "<|eos|>", "<|im_end|>"):
                        if cand_eos in vocab:
                            tok.eos_token = cand_eos
                            break
                except Exception:
                    pass
            if getattr(tok, "pad_token", None) is None and getattr(tok, "eos_token", None) is not None:
                try:
                    tok.pad_token = tok.eos_token
                except Exception:
                    pass
            if getattr(tok, "chat_template", None) is None:
                proc_tpl = getattr(proc, "chat_template", None) if proc is not None else None
                if proc_tpl:
                    tok.chat_template = proc_tpl
                    template_source = "processor-native"
                else:
                    tok.chat_template = CHATML_FALLBACK_TEMPLATE
                    template_source = "base-completion (auto)" if is_base else "ChatML (auto-assigned)"
            elif is_base:
                template_source = "base-completion (auto)"

        _load_event("build")
        # 5. Prepare Model Loading kwargs
        use_offload = "offload" in load_mode.lower() or "stream" in load_mode.lower()
        model_kw: dict[str, Any] = {
            "trust_remote_code": trust_remote_code,
            "token": token,
            "low_cpu_mem_usage": bool(use_offload),
        }
        if cfg is not None:
            try:
                cfg.torch_dtype = torch_dtype
                cfg.dtype = torch_dtype
            except Exception:
                pass
            model_kw["config"] = cfg
        if resolved_gguf:
            model_kw["gguf_file"] = resolved_gguf
        if attn_impl and attn_impl != "auto":
            model_kw["attn_implementation"] = attn_impl
        elif cfg is not None and trust_remote_code:
            from .arch_bridge import needs_eager_attention

            if needs_eager_attention(repo_id, cfg, token):
                model_kw["attn_implementation"] = "eager"
                log_space("LOAD", f"`{repo_id}` remote code runs eager attention only: loading with attn_implementation=eager")

        # Check if user requested BitsAndBytes quantization at load time
        if "bitsandbytes" in q_lower or "nf4" in q_lower:
            try:
                from transformers import BitsAndBytesConfig
                if "4bit" in q_lower or "nf4" in q_lower:
                    model_kw["quantization_config"] = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_compute_dtype=torch_dtype,
                    )
                else:
                    model_kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            except Exception as e:
                log_space("QUANT", f"BitsAndBytes config unavailable ({e}), will fall back to Quanto.")

        # Disk offload / layer streaming mode for larger models
        if use_offload:
            ram_avail = max(2.0, ram_telemetry()["avail_gb"] - 2.5)
            model_kw["device_map"] = "auto"
            model_kw["max_memory"] = {"cpu": f"{int(ram_avail)}GiB"}
            model_kw["offload_folder"] = OFFLOAD_DIR
            model_kw["offload_state_dict"] = True

        if resolved_gguf:
            log_space("GGUF", f"Resolved GGUF checkpoint `{resolved_gguf}` in `{repo_id}` for native Transformers loading.")

        # 6. Try loading across candidate AutoModel classes with resilient fallbacks
        model = None
        last_err = None
        bnb_loaded = False
        prequant_label = ""
        pq_err: Exception | None = None

        # 6a. Bistro pre-quantized checkpoints (safetensors + `bistro_quant.json`, or legacy .pt/.bin) load via their own path
        if not resolved_gguf:
            try:
                from .prequant import load_prequantized

                _pq = load_prequantized(repo_id, token)
                if _pq is not None:
                    model, prequant_label = _pq
                    bnb_loaded = True  # skip dtype casting / extra quantization (weights already quantized)
                    loader_classes = []
                    log_space("QUANT", f"Loaded pre-quantized checkpoint `{repo_id}` ({prequant_label}).")
            except Exception as e:
                last_err = e
                pq_err = e
                model = None
                log_space("QUANT", f"Pre-quantized load of `{repo_id}` failed ({type(e).__name__}: {e}); trying standard loaders...")

        # 6b. Auto-convert custom non-safetensors weights (.pt, .bin) to safetensors if model.safetensors is absent
        if not resolved_gguf and model is None:
            try:
                from huggingface_hub import HfApi, hf_hub_download
                from .universal_model import convert_weights_to_safetensors

                api = HfApi(token=token)
                repo_files = api.list_repo_files(repo_id)
                has_std_w = any(f in ("model.safetensors", "pytorch_model.bin", "model.safetensors.index.json") for f in repo_files)
                if not has_std_w:
                    pt_files = [f for f in repo_files if f.endswith((".pt", ".bin", ".pth"))]
                    if pt_files:
                        dl = hf_hub_download(repo_id, pt_files[0], token=token)
                        target_sf = os.path.join(os.path.dirname(dl), "model.safetensors")
                        convert_weights_to_safetensors(dl, target_sf)
                        log_space("CONVERT", f"Auto-converted `{pt_files[0]}` -> `model.safetensors`.")
            except Exception:
                pass

        # 6c. Universal Causal LM synthesized path for synthetic configs
        if model is None and (type(cfg).__name__ == "UniversalConfig" or getattr(cfg, "model_type", None) == "universal_causal_lm"):
            try:
                from .universal_model import load_synthesized_model

                model = load_synthesized_model(repo_id, config=cfg, token=token, dtype=torch_dtype)
                loader_classes = []
                log_space("SYNTH", f"Synthesized universal model instance for `{repo_id}`.")
            except Exception as e:
                log_space("SYNTH", f"Universal synthesis for `{repo_id}` failed ({e}); falling back to auto-classes...")

        # Ensure non-safetensors weights (.pt, .bin, .pth) are converted to safetensors in local cache
        if model is None:
            try:
                from .arch_bridge import _repo_files
                from .universal_model import convert_weights_to_safetensors

                rfiles = _repo_files(repo_id, token)
                if not any(f.endswith(".safetensors") for f in rfiles):
                    pt_files = [f for f in rfiles if f.endswith((".pt", ".bin", ".pth")) and not f.startswith(".")]
                    if pt_files:
                        convert_weights_to_safetensors(repo_id, token=token)
            except Exception:
                pass

        for cls in loader_classes:
            for attempt in range(3):
                try_kw = dict(model_kw)
                if attempt == 0:
                    try_kw["dtype"] = torch_dtype
                elif attempt == 1:
                    try_kw.pop("attn_implementation", None)
                    try_kw.pop("config", None)
                    try_kw["torch_dtype"] = torch_dtype
                elif attempt == 2:
                    try_kw.pop("attn_implementation", None)
                    try_kw.pop("config", None)
                    # If BitsAndBytes quantization_config failed on CPU/custom arch, drop it and fall back to Quanto
                    try_kw.pop("quantization_config", None)
                    try_kw["low_cpu_mem_usage"] = False
                    try_kw["torch_dtype"] = torch_dtype
                try:
                    from .arch_bridge import BUILTIN_CONFIG_CONTEXT
                    if "quantization_config" in try_kw:
                        _load_event("quantize", detail=f"{quant_choice} while loading weights")
                    with (BUILTIN_CONFIG_CONTEXT() if not trust_remote_code else nullcontext()):
                        model = cls.from_pretrained(repo_id, **try_kw)
                    bnb_loaded = "quantization_config" in try_kw
                    break
                except Exception as e:
                    last_err = e
                    if attempt in (0, 2):
                        log_space("LOAD", f"{getattr(cls, '__name__', cls)} attempt {attempt + 1}/3 failed: "
                                          f"{type(e).__name__}: {str(e).splitlines()[0][:220] if str(e) else ''}")
                    if attempt == 2:
                        try:
                            from .universal_model import convert_weights_to_safetensors
                            from safetensors.torch import load_file

                            sf_p = convert_weights_to_safetensors(repo_id, token=token)
                            inst = cls(cfg)
                            inst.load_state_dict(load_file(sf_p), strict=False)
                            model = inst
                            break
                        except Exception:
                            pass
            if model is not None:
                break

        if model is None and trust_remote_code and cfg is not None and loader_classes:
            # The repo's own modeling code failed (DeepSeek's modeling_deepseek.py imports names Transformers 5
            # removed) while Transformers ships the architecture: load its classes from the repo's config, once.
            from transformers import AutoConfig
            from transformers.models.auto.configuration_auto import CONFIG_MAPPING

            model_type = getattr(cfg, "model_type", None)
            if model_type in CONFIG_MAPPING:
                try:
                    native_cfg = AutoConfig.from_pretrained(repo_id, trust_remote_code=False, token=token)
                    native_cfg.dtype = torch_dtype
                    native_kw = {k: v for k, v in model_kw.items() if k not in ("config", "trust_remote_code")}
                    if not (attn_impl and attn_impl != "auto"):
                        native_kw.pop("attn_implementation", None)   # an eager choice made for the remote code
                    for cls in loader_classes:
                        try:
                            model = cls.from_pretrained(repo_id, config=native_cfg, trust_remote_code=False,
                                                        dtype=torch_dtype, **native_kw)
                        except Exception as e:
                            last_err = e
                            continue
                        log_space("LOAD", f"`{repo_id}`: its own modeling code failed "
                                          f"({type(last_err).__name__}: {str(last_err).splitlines()[0][:160]}); "
                                          f"loaded Transformers' {model_type} classes instead")
                        cfg, trust_remote_code = native_cfg, False
                        bnb_loaded = "quantization_config" in native_kw
                        break
                except Exception as e:
                    last_err = e

        if model is None:
            # Fallback to programmatic weight synthesis and mapping
            try:
                from .universal_model import load_synthesized_model

                model = load_synthesized_model(repo_id, config=cfg, token=token, dtype=torch_dtype)
                log_space("SYNTH", f"Fell back to universal synthesized model for `{repo_id}`.")
            except Exception:
                pass

        if model is None:
            log_space("ERROR", f"Failed to load `{repo_id}`: {last_err}")
            if arch_err is not None and pq_err is None:
                raise RuntimeError(str(arch_err))
            if pq_err is not None:
                raise RuntimeError(f"Could not load pre-quantized checkpoint `{repo_id}`: {type(pq_err).__name__}: {pq_err}")
            raise RuntimeError(f"Could not load `{repo_id}` with any AutoModel class. Last error: {last_err}")

        if model is not None and cfg is not None:
            from .arch_bridge import verify_discovered_weights

            try:
                verify_discovered_weights(model, repo_id, token)
            except Exception as e:
                if type(e).__name__ == "UnsupportedArchitecture":
                    raise RuntimeError(str(e)) from e

        # Ensure model is on target DEVICE, materialize any meta tensors/buffers, tie embeddings, and patch custom CPU kernels
        if "device_map" not in model_kw and not getattr(model, "hf_device_map", None):
            model = materialize_and_fix_model(
                model,
                target_device=DEVICE,
                target_dtype=(torch_dtype if not bnb_loaded else None),
            )

        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        n_params_float = sum(p.numel() for p in model.parameters())  # quantized modules keep codes in buffers
        # 7. Apply on-the-fly CPU quantization if requested (Quanto int8/int4/float8 or PyTorch Dynamic int8)
        applied_quant = f"gguf:{resolved_gguf}" if resolved_gguf else "none"
        if q_lower not in ("none", "", "auto") and not bnb_loaded:
            if "nf4" in q_lower or "bitsandbytes" in q_lower:
                model, applied_quant = apply_cpu_quantization(model, "quanto_int4", repo_id=repo_id)
            else:
                model, applied_quant = apply_cpu_quantization(model, quant_choice, repo_id=repo_id)
        elif bnb_loaded:
            applied_quant = prequant_label or quant_choice
        elif getattr(getattr(model, "config", None), "quantization_config", None):
            qc = model.config.quantization_config
            applied_quant = getattr(qc, "quant_method", str(type(qc).__name__))

        # 8. Build optional native HF pipeline wrapper when requested or for audio/vision convenience
        pipe_obj = None
        if "pipeline" in load_mode.lower():
            try:
                pipe_fn = _get_tf_cls("pipeline")
                if pipe_fn is not None:
                    pipe_kw = {"model": model, "trust_remote_code": trust_remote_code}
                    if tok is not None:
                        pipe_kw["tokenizer"] = tok
                    if img_proc is not None:
                        pipe_kw["image_processor"] = img_proc
                    if feat_ext is not None:
                        pipe_kw["feature_extractor"] = feat_ext
                    pipe_obj = pipe_fn(task, **pipe_kw)
            except Exception:
                pipe_obj = None

        n_params = max(n_params_float, sum(p.numel() for p in model.parameters()))
        first_param = next(model.parameters(), None)
        actual_dtype = str(first_param.dtype).replace("torch.", "") if first_param is not None else str(torch_dtype).replace("torch.", "")
        m_cfg = getattr(model, "config", cfg)
        max_ctx = _detect_max_context(m_cfg, tok)
        reasoning_cap = detect_reasoning_support(model, tok, proc, m_cfg, repo_id)
        mb_used = _model_mb(model)

        bundle = LoadedBundle(
            repo_id=repo_id,
            model=model,
            tokenizer=tok,
            processor=proc,
            image_processor=img_proc,
            feature_extractor=feat_ext,
            pipe=pipe_obj,
            config=m_cfg,
            task=task,
            arch_class=type(model).__name__,
            model_type=str(getattr(m_cfg, "model_type", "custom")),
            modality=modality,
            dtype_str=actual_dtype,
            quant_mode=applied_quant,
            load_mode=load_mode,
            n_params=n_params,
            max_context_length=max_ctx,
            template_source=template_source,
            is_base_model=is_base,
            reasoning=reasoning_cap,
            gguf_file=resolved_gguf,
        )

        self.cache[cache_key] = bundle
        self.current_key = cache_key

        if auto_prune_disk:
            try:
                clear_hf_disk_cache(keep_repo_id=repo_id)
            except Exception:
                pass

        dt_load = time.perf_counter() - t_load_start
        log_space(
            "READY",
            f"Loaded `{repo_id}` [{bundle.arch_class}] in {dt_load:.2f}s · "
            f"{n_params / 1e6:.1f}M params · dtype={actual_dtype} · quant={applied_quant} · "
            f"footprint={mb_used:.1f} MB · reasoning={reasoning_cap.mechanism}",
        )
        return bundle


ENGINE = BistroEngine()
