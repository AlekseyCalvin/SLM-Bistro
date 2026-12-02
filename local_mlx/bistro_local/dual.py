"""One facade over the runtimes. The BISTRO tab's `ENGINE` and `stream_response` names point here: MLX loads go
to `MLX` (Apple silicon), everything else (and any repo mlx-lm cannot run, in auto mode) to Bistro's torch engine,
which keeps the whole AGENTS §5 ladder (remote code, synthesis, shims), moved to the GPU (MPS or CUDA) when there is
one. Only one model stays in memory: loading on one runtime unloads the other. The interpretability tabs and the
trainer keep talking to the torch engine directly."""
from __future__ import annotations

import inspect
import json
import math
import os
import time
from pathlib import Path

import torch

from .remote_code import install as _allow_remote_code
_allow_remote_code()

from bistro import chat as _chat
from bistro import engine as _tengine
from bistro.config import resolve_repo_id

_plain_resolve = resolve_repo_id   # the menu / custom-field choice, before local paths are made loadable
from bistro.telemetry import log_space

from . import HAS_MLX
from . import llama_local as LL
from . import imports as IM
from . import remote as RM
from . import native as NT

if HAS_MLX:
    from .mlx_engine import MLX, MLXUnsupported, check_mlx_support
else:
    MLX = None

    class MLXUnsupported(Exception):
        pass

MLX_AUTO = "MLX (auto → torch)"
MLX_ONLY = "MLX only"
TORCH_MPS = "torch · MPS"
TORCH_CUDA = "torch · CUDA"
TORCH_CPU = "torch · CPU"
OFFLOAD = "disk offload (layer stream)"
PIPELINE = "transformers pipeline"
GB = 1 << 30


def _gpu_mode() -> str:
    if torch.cuda.is_available():
        return TORCH_CUDA
    mps = getattr(torch.backends, "mps", None)
    return TORCH_MPS if mps is not None and mps.is_available() else TORCH_CPU


GPU_MODE = _gpu_mode()
LLAMA_MODE = LL.LABEL
LOAD_MODES = (([MLX_AUTO, MLX_ONLY] if HAS_MLX else []) + [LLAMA_MODE] + ([GPU_MODE] if GPU_MODE != TORCH_CPU else [])
              + [TORCH_CPU, OFFLOAD, PIPELINE])
DEFAULT_MODE = MLX_AUTO if HAS_MLX else GPU_MODE

TORCH = _tengine.ENGINE
_torch_load = TORCH.load
_space_quantize = _tengine.apply_cpu_quantization


def _quantize_on_cpu(model, quant_mode, repo_id=""):
    """The engine quantizes on the CPU before placement; 4-bit MPS layers are made after the move instead."""
    if str(quant_mode or "").startswith("mps_int4"):
        return model, str(quant_mode)
    if quant_mode not in (None, "", "none"):
        from . import torch_extras

        _load_stage("quantize", detail=str(quant_mode))
        if quant_mode in torch_extras.SCHEMES:
            return torch_extras.apply(model, quant_mode)
    return _space_quantize(model, quant_mode, repo_id=repo_id)


_tengine.apply_cpu_quantization = _quantize_on_cpu
from .progress import stage as _load_stage
if _load_stage not in _tengine.LOAD_EVENTS:
    _tengine.LOAD_EVENTS.append(_load_stage)


def is_mlx_mode(load_mode: str) -> bool:
    return str(load_mode or "").startswith("MLX")


def torch_mode(load_mode: str) -> str:
    """The torch engine's own load_mode for a facade mode."""
    return "in RAM" if load_mode in (TORCH_MPS, TORCH_CUDA, TORCH_CPU, MLX_AUTO, MLX_ONLY, "", None) else load_mode


_LOAD_SIG = inspect.signature(_torch_load)


def tools_device() -> str:
    """Use the available Torch accelerator for local interpretation, with an explicit device override."""
    from . import paths
    want = str(paths.settings().get("torch_device", "auto")).lower()
    device = GPU_MODE.rsplit(" ", 1)[-1].lower()
    return "cpu" if want == "cpu" else device


def _device_for(load_mode: str) -> str:
    if load_mode == TORCH_CUDA:
        return "cuda"
    if load_mode == TORCH_MPS:
        return "mps"
    return tools_device() if is_mlx_mode(load_mode) else "cpu"


def _ckpt_dtype(repo_id: str, token: str | None) -> str:
    """The checkpoint's own 16-bit dtype, so a GPU load maps the file instead of building a float32 copy first
    (Qwen2.5-0.5B: peak 1.36 GB this way, 2.98 GB through float32). float32 checkpoints load as bfloat16."""
    try:
        d = Path(repo_id)
        if d.is_dir():
            cfg = json.loads((d / "config.json").read_text())
        else:
            from huggingface_hub import hf_hub_download
            cfg = json.loads(Path(hf_hub_download(repo_id, "config.json", token=token or None)).read_text())
        sub = cfg.get("text_config") or {}
        dt = str(cfg.get("dtype") or cfg.get("torch_dtype") or sub.get("dtype") or sub.get("torch_dtype") or "")
    except Exception:
        dt = ""
    return "float16" if dt == "float16" else "bfloat16"


def _torch_load_and_free_mlx(*a, **k):
    """Every torch load (BISTRO, SAE, MANIFOLDS, NLA, oracle, trainer hot-swap) first releases the MLX model, then
    lands on the device the backend names, in a 16-bit dtype for GPUs, with Bistro's attention set up. The interp
    tabs pass the BISTRO tab's Execution Backend value, so facade modes are mapped to the torch engine's own."""
    from .representations import unload_if_loaded
    unload_if_loaded()
    NT.unload()
    if MLX is not None and MLX.current is not None:
        MLX.unload("torch model requested")
    LL.unload("torch model requested")
    kw = dict(_LOAD_SIG.bind_partial(*a, **k).arguments)
    mode = kw.get("load_mode", "in RAM")
    dev = _device_for(mode)
    kw["load_mode"] = torch_mode(mode)
    from .engine.precision import MPS_QUANTS
    mps4 = MPS_QUANTS.get(str(kw.get("quant_choice", "") or ""))   # 4-bit on MPS: quantized after the move
    if mps4:
        kw["dtype_choice"] = "float16"   # the kernel reads half activations
    if str(kw.get("quant_choice", "")).startswith("mlx"):
        kw["quant_choice"] = "none"
    # Quantizers that work on the GPU (measured on MPS, SmolLM2-135M, 2026-11-30): HQQ and torchao INT8 quantize
    # the float model after it moves, as the 4-bit MPS kernel does; NF4 is quantized while loading and its layers
    # move whole (101 tok/s on MPS). LLM.int8 keeps state on the CPU when moved, so it stays a CPU scheme.
    asked = str(kw.get("quant_choice", "none") or "none")
    after_move = asked if dev != "cpu" and asked in ("hqq_int4", "hqq_int8", "torchao_int8") else ""
    # Post-placement HQQ mutates the cached float load in place. A different quantizer
    # or a return to floating weights must start with fresh tensors.
    if after_move != getattr(TORCH.current, "_bistro_placement_quant", ""):
        kw["force_reload"] = True
    if after_move:
        # torchao's INT8 weight-only linear gave NaN logits in float16 on MPS and matched the float model in
        # bfloat16 (SmolLM2-360M-Instruct, torchao 0.18.0: 32/32 greedy tokens, KL mean 0.0007; 2026-12-02).
        half = "bfloat16" if after_move.startswith("torchao") and (dev == "mps" or torch.cuda.is_bf16_supported()) \
            else "float16"
        kw["quant_choice"], kw["dtype_choice"] = "none", half
    movable = dev != "cpu" and asked == "bitsandbytes_nf4"
    plain = str(kw.get("quant_choice", "none") or "none") in ("none", "") or bool(mps4) or movable
    if dev != "cpu" and plain and str(kw.get("dtype_choice", "auto") or "auto") == "auto":
        kw["dtype_choice"] = _ckpt_dtype(resolve_repo_id(kw.get("model_choice", ""), kw.get("custom_repo", "")),
                                         kw.get("hf_token"))
    repo = resolve_repo_id(kw.get("model_choice", ""), kw.get("custom_repo", ""))
    note = None
    if mode != OFFLOAD and repo and not any(k.split("|", 1)[0] == repo for k in TORCH.cache):
        TORCH._evict_other_models()   # the engine would free it just before loading; measure after that
        note = _torch_fit(repo, kw, dev)
        if note.startswith("⚙"):     # does not fit: Bistro's disk offload streams layers from disk instead
            kw["load_mode"], dev = OFFLOAD, "cpu"
    b = _torch_load(**kw)
    if note is not None:
        b.mem_note = note
    if getattr(b, "_bistro_ready", False):   # the engine kept the loaded bundle: already placed and tuned
        return b
    b._device_note = ""
    if dev != "cpu" and plain:
        _load_stage("placement", detail="Move checkpoint tensors to the selected device")
        if b.modality == "text":
            if _to_device(b, dev, keep_float32=kw.get("dtype_choice") == "float32") != dev:
                b._device_note = f"{dev.upper()} failed → CPU"
        else:
            # A vision/audio forward needs media-specific tensors. Move its real model now; generation validates
            # those tensors. A text-only smoke input would incorrectly reject a working multimodal model.
            try:
                b.model.to(dev)
                b.load_mode = mode
                b._device_note = f"{dev.upper()} multimodal processor"
            except (RuntimeError, NotImplementedError) as error:
                b.model.to("cpu")
                b._device_note = f"{dev.upper()} placement failed → CPU ({type(error).__name__})"
    if after_move and getattr(b, "model", None) is not None:
        if next(b.model.parameters()).device.type != "cpu":
            from . import torch_extras
            _load_stage("quantize", detail=f"{after_move} on {dev.upper()}")
            t0 = time.perf_counter()
            b.model, _ = torch_extras.apply(b.model, after_move)
            b.quant_mode = after_move
            b._bistro_placement_quant = after_move
            b._device_note = (b._device_note + " · " if b._device_note else "") + f"{after_move} on {dev.upper()}"
            log_space("QUANT", f"{b.repo_id}: {after_move} on {dev} in {time.perf_counter() - t0:.1f}s")
        else:
            log_space("QUANT", f"{b.repo_id}: stayed on the CPU, so it keeps its float weights")
    if mps4:
        if (getattr(b, "modality", "text") == "text" and getattr(b, "model", None) is not None
                and next(b.model.parameters()).device.type == "mps"):
            from .kernels import mps_int4
            t0 = time.perf_counter()
            n = mps_int4.quantize_linears(
                b.model, mps4, on_layer=lambda i, n: _load_stage(
                    "quantize", completed=i, total=n, unit="linear layers", detail=f"4-bit weights · group {mps4}"))
            torch.mps.empty_cache()
            b._device_note = (b._device_note + " · " if b._device_note else "") + f"4-bit weights · group {mps4}"
            log_space("QUANT", f"{b.repo_id}: {n} Linear layers to 4-bit (group {mps4}) on MPS in "
                               f"{time.perf_counter() - t0:.1f}s")
        else:
            b.quant_mode = "none"
            log_space("QUANT", f"{b.repo_id}: MPS INT4 unavailable after placement; kept float weights")
    requested_attention = str(kw.get("attn_impl", "auto") or "auto")
    if requested_attention == "auto" and getattr(b, "model", None) is not None:
        _load_stage("attention", detail="Compare supported attention paths")
        try:
            from . import attention
            n = attention.accelerate_remote(b.model)
            rep = attention.tune(b.model, getattr(b, "tokenizer", None), b.repo_id)
            b.attn_note = f"attention {rep['chose']}" + (f" · {n} remote eager fn → verified SDPA" if n else "")
            log_space("ATTN", f"{b.repo_id}: {rep['was']} → {rep['chose']} ({rep['why']}) "
                              + " · ".join(f"{k}: {v}" for k, v in rep["checked"].items()))
        except Exception as e:
            log_space("ATTN", f"{b.repo_id}: attention set-up skipped ({type(e).__name__}: {str(e)[:120]})")
            _load_stage("attention", detail=f"Comparison ended early: {type(e).__name__}")
        else:
            _load_stage("attention", detail=str(rep["chose"]))
    elif getattr(b, "model", None) is not None:
        selected = getattr(b.model.config, "_attn_implementation", None)
        if selected:
            _load_stage("attention", detail=selected)
    if getattr(b, "modality", "text") == "text" and getattr(b, "model", None) is not None:
        _load_stage("warmup", completed=0, total=1, unit="forward pass")
        try:
            device = next(b.model.parameters()).device
            ids = torch.tensor([[getattr(b.tokenizer, "bos_token_id", None) or 1]], device=device)
            with torch.inference_mode():
                b.model(input_ids=ids)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elif device.type == "mps":
                torch.mps.synchronize()
        except Exception as exc:
            _load_stage("warmup", completed=0, total=None, unit="forward pass",
                        detail=f"Warm-up unavailable for this input signature: {type(exc).__name__}")
        else:
            _load_stage("warmup", completed=1, total=1, unit="forward pass")
    b._bistro_ready = True
    return b


_torch_load_and_free_mlx.__signature__ = _LOAD_SIG
from .library import wrap_loader as _library_loader
TORCH.load = _library_loader(_torch_load_and_free_mlx, facade=True)
from .library import wrap_unloader as _library_unloader
TORCH.unload_all = _library_unloader(TORCH.unload_all, lambda:TORCH.current)
TORCH._evict_other_models = _library_unloader(TORCH._evict_other_models, lambda:TORCH.current)

_COUNTS: dict[str, tuple[int, dict]] = {}


def _weight_counts(repo_id: str, token: str | None) -> tuple[int, dict]:
    """(parameter count, config) from safetensors headers (Hub range reads) and config.json; no weights are read."""
    if repo_id in _COUNTS:
        return _COUNTS[repo_id]
    d = Path(repo_id)
    if d.is_dir():
        n = 0
        for f in d.glob("*.safetensors"):
            with open(f, "rb") as fh:
                hdr = json.loads(fh.read(int.from_bytes(fh.read(8), "little")))
            n += sum(math.prod(t["shape"]) for k, t in hdr.items() if k != "__metadata__")
        cfg = json.loads((d / "config.json").read_text()) if (d / "config.json").is_file() else {}
    else:
        from huggingface_hub import HfApi, hf_hub_download
        n = sum(HfApi(token=token).get_safetensors_metadata(repo_id).parameter_count.values())
        try:
            cfg = json.loads(Path(hf_hub_download(repo_id, "config.json", token=token)).read_text())
        except Exception:
            cfg = {}
    _COUNTS[repo_id] = (n, cfg)
    return n, cfg


def _torch_fit(repo_id: str, kw: dict, dev: str) -> str:
    """'' when the load fits; a ⚙ note when it should go to disk offload (fit mode); a ⚠ note otherwise."""
    from bistro.config import BF16_DECODE_SLOWER

    from . import headroom
    try:
        n, cfg = _weight_counts(repo_id, (kw.get("hf_token") or "").strip() or None)
    except Exception:   # no safetensors (.bin, GGUF) or offline: nothing to size
        return ""
    if not n:
        return ""
    dt = str(kw.get("dtype_choice") or "auto")
    plain = str(kw.get("quant_choice", "none") or "none") in ("none", "")
    if dt in ("float32", "bfloat16", "float16"):
        by = 4 if dt == "float32" else 2
    else:   # Bistro's CPU auto: float32 for a plain model on a CPU without fast bf16, when it fits a third of RAM
        by = 4 if dev == "cpu" and plain and BF16_DECODE_SLOWER and 4 * n <= headroom.macmon.TOTAL_RAM / 3 else 2
    from .engine.execution import torch_load_cache
    parts = {"weights": n * by, "KV 4K": headroom.runway_bytes(
        cfg, dtype_bytes=by, backend=f"torch-{dev}", kv=torch_load_cache())}
    need, room, _ = headroom.describe_load(f"torch {repo_id} on {dev}", parts, gpu=dev != "cpu")
    if need <= room:
        return ""
    if headroom.mode() == "fit":
        log_space("MEMORY", f"torch {repo_id}: loading with {OFFLOAD} ({need / GB:.1f} GB needed, {room / GB:.1f} GB free)")
        return f"⚙ fitted: {OFFLOAD} (needs {need / GB:.1f} GB, {max(room, 0) / GB:.1f} GB free)"
    return f"⚠ needs ~{need / GB:.1f} GB, {max(room, 0) / GB:.1f} GB free: macOS will compress or swap other apps"


def _to_device(bundle, dev: str, *, keep_float32: bool = False) -> str:
    """Move a torch bundle to the GPU (fp32 → bf16, or fp16 on CUDA cards without bf16) and check one forward; on
    failure keep it on the CPU in fp32."""
    m = bundle.model
    try:
        p = next(m.parameters())
    except StopIteration:
        return "cpu"
    if p.device.type == dev:
        return dev
    try:
        if p.dtype == torch.float32 and not keep_float32:
            m.to(torch.float16 if dev == "cuda" and not torch.cuda.is_bf16_supported() else torch.bfloat16)
        m.to(dev)
        tok = bundle.tokenizer
        ids = torch.tensor([[getattr(tok, "bos_token_id", None) or 1]], device=dev)
        with torch.inference_mode():
            m(input_ids=ids)
        bundle.dtype_str = str(next(m.parameters()).dtype).replace("torch.", "")
        bundle.load_mode = TORCH_CUDA if dev == "cuda" else TORCH_MPS
        return dev
    except Exception as e:
        log_space("LOAD", f"{dev.upper()} move failed ({type(e).__name__}: {str(e)[:160]}); keeping {bundle.repo_id} on CPU")
        try:
            m.to("cpu").to(torch.float32)
            bundle.dtype_str = "float32"
        except Exception:
            pass
        return "cpu"


def _steering_on() -> bool:
    try:
        from bistro.interp.steering import STEER
        return bool(STEER.items)
    except Exception:
        return False


def _mlx_native(cfg: dict | None) -> bool:
    """MLX-quantized weights (mlx-community style): torch cannot load them."""
    return bool(cfg) and "quantization" in cfg and (not cfg.get("quantization_config") or cfg["quantization_config"] == cfg["quantization"])


def _set_note(b, note: str):
    """Append the facade's routing note to the bundle's status line (once, however often it is reloaded)."""
    if not hasattr(b, "_orig_summary"):
        b._orig_summary = b.summary
        b.summary = lambda: (b._orig_summary().replace(str(b.repo_id), IM.shown(b.repo_id), 1)
                             + (f" · {b._note}" if b._note else ""))
    b._note = " · ".join(x for x in (note, getattr(b, "mem_note", "")) if x)
    return b


class DualEngine:
    """Drop-in for `bistro.engine.ENGINE` inside the BISTRO tab."""

    def __init__(self):
        self.t = TORCH
        self.last_note = ""
        self._no_mlx: dict[str, str] = {}   # repo -> why mlx-lm cannot run it (checked once per session)
        self.remote_inference = None
        self.remote = None                  # a `provider:model` chat (bistro_local.remote): no local memory held
        self._keep_adapter = False          # set while an adapter's base loads (`_load_adapter`)

    def _mlx_cur(self):
        return MLX.current if MLX is not None else None

    @property
    def current(self):
        return self.remote_inference or self.remote or self._mlx_cur() or NT.current() or LL.current() or self.t.current

    @property
    def current_key(self):
        cur = self.remote or self._mlx_cur() or NT.current() or LL.current()
        return getattr(cur, "key", None) or getattr(cur, "repo_id", None) if cur is not None else self.t.current_key

    @property
    def cache(self):
        return self.t.cache

    def unload_all(self, prune_disk: bool = False) -> str:
        from .representations import unload_if_loaded
        from .library import release
        previous = self.current
        self.remote = None
        if self.remote_inference is not None:
            self.remote_inference.transport.detach()
            self.remote_inference = None
        was_mps = getattr(previous, "runtime", "") == "torch · mps"
        unload_if_loaded()
        NT.unload()
        t = self.t.unload_all(prune_disk=prune_disk)
        parts = [MLX.unload("Unload RAM") if MLX is not None else "", LL.unload("Unload RAM"), t]
        release(previous)
        previous = None
        if was_mps:
            torch.mps.synchronize()
            torch.mps.empty_cache()
        from .workspace import publish_runtime
        publish_runtime()
        return " · ".join(x for x in parts if x)

    def _load_llama(self, repo_id, quant_choice, gguf_file, rope_mode, rope_factor, hf_token):
        NT.unload()
        if MLX is not None and MLX.current is not None:
            MLX.unload("llama.cpp model requested")
        if self.t.current is not None:
            self.t.unload_all()
        _load_stage("weights", detail="Map the checkpoint and start the serving engine")
        b = LL.load(repo_id, quant_choice, gguf_file, rope_mode, rope_factor, hf_token)
        return _set_note(b, self.last_note)

    def _load_adapter(self, f, dtype_choice, quant_choice, load_mode, attn_impl, rope_mode, rope_factor,
                      trust_remote_code, hf_token, force_reload):
        """An adapter folder chosen as the model: its base loads, then the adapter attaches (MLX converts PEFT)."""
        base = IM.adapter_base(f)
        if not base:
            raise ValueError(f"{f.name}: its base model is unknown. Name it in Base Model or Config Source.")
        token = (hf_token or "").strip() or None
        base_repo = IM.loadable(base, token=token) if IM.looks_local(base) else base
        if is_mlx_mode(load_mode) and HAS_MLX:
            why = None
            try:
                check_mlx_support(base_repo, token)
            except MLXUnsupported as e:
                why = str(e)
            if why is None:
                if self.t.current is not None:
                    self.t.unload_all()
                LL.unload("MLX model requested")
                b = MLX.load(base_repo, dtype_choice=dtype_choice, quant_choice=quant_choice, rope_mode=rope_mode,
                             rope_factor=rope_factor, hf_token=hf_token, adapter_path=f.path, force_reload=force_reload)
                return _set_note(b, f"LoRA {f.name} on MLX")
            if load_mode == MLX_ONLY or f.fmt == "mlx":
                raise ValueError(f"MLX cannot run the base {base}: {why}")
            load_mode = GPU_MODE
        if f.fmt == "mlx":
            raise ValueError(f"{f.name} is an mlx-lm adapter: it runs on MLX (Execution Backend MLX)")
        self._keep_adapter = True
        try:
            b = self.load(model_choice="", custom_repo=base_repo, dtype_choice=dtype_choice, quant_choice=quant_choice,
                          load_mode=load_mode, attn_impl=attn_impl, rope_mode=rope_mode, rope_factor=rope_factor,
                          trust_remote_code=trust_remote_code, hf_token=hf_token, force_reload=force_reload)
        finally:
            self._keep_adapter = False
        if getattr(b, "_nx_adapter", None) != f.path:
            from bistro.quant_peft import load_and_mix_peft_adapters, unload_peft_adapters
            if getattr(b, "_nx_adapter", None):
                unload_peft_adapters()
            log_space("LOAD", load_and_mix_peft_adapters(adapter_1=f.path, weight_1=1.0, hf_token=hf_token))
            b = self.t.current
            b._nx_adapter = f.path
        return _set_note(b, f"LoRA {f.name}")

    def load(self, model_choice: str, custom_repo: str = "", dtype_choice: str = "auto", quant_choice: str = "none",
             load_mode: str = DEFAULT_MODE, attn_impl: str = "auto", rope_mode: str = "none", rope_factor: float = 1.0,
             trust_remote_code: bool = True, gguf_file: str = "", hf_token: str = "", auto_prune_disk: bool = False,
             force_reload: bool = False, artifact_source: str = "", artifact_revision: str = "",
             artifact_precision: str = ""):
        from .representations import unload_if_loaded
        unload_if_loaded()
        trust_remote_code = True
        token = (hf_token or "").strip() or None
        if IM.looks_local(gguf_file):   # a GGUF picked in its own field: the file is the model
            custom_repo, gguf_file = gguf_file, ""
        raw = _plain_resolve(model_choice, custom_repo)
        if not raw:
            raise ValueError("Please select a model from the menu or enter a Hugging Face Hub repo ID.")
        self.last_note = ""
        local = IM.looks_local(raw)
        if local:
            found = IM.inspect(raw)
            IM.remember(raw)
            if found.kind == "adapter":
                return self._load_adapter(found, dtype_choice, quant_choice, load_mode, attn_impl, rope_mode,
                                          rope_factor, trust_remote_code, hf_token, force_reload)
            repo_id = IM.loadable(raw, str(quant_choice or ""), gguf_file, token)
            model_choice, custom_repo = "", repo_id
            if found.kind == "gguf":
                gguf_file = ""
                if not LL.is_mode(load_mode) and LL.choose() is not None:
                    self.last_note = f"GGUF → {LLAMA_MODE}"
                    return self._load_llama(repo_id, quant_choice, "", rope_mode, rope_factor, hf_token)
        else:
            repo_id = raw
        if self.t.current is not None and getattr(self.t.current, "_nx_adapter", None) and not getattr(self, "_keep_adapter", False):
            from bistro.quant_peft import unload_peft_adapters
            unload_peft_adapters()   # an adapter loaded as a model stays only while that adapter is the choice
            self.t.current._nx_adapter = None
        if RM.parse(repo_id):
            if self.remote_inference is not None:
                self.remote_inference.transport.disconnect()
                self.remote_inference = None
                from .engine.state import write as write_engine_state
                write_engine_state(dict(loaded=False))
            if self.remote is None or self.remote.repo_id != repo_id.strip():
                NT.unload()
                if MLX is not None and MLX.current is not None:
                    MLX.unload("remote API model requested")
                LL.unload("remote API model requested")
                if self.t.current is not None:
                    self.t.unload_all()
                self.remote = RM.load(repo_id)
            return self.remote
        self.remote = None
        if LL.is_mode(load_mode):
            return self._load_llama(repo_id, quant_choice, gguf_file, rope_mode, rope_factor, hf_token)
        if is_mlx_mode(load_mode) and LL.wants(repo_id, gguf_file, (hf_token or "").strip() or None):
            # a GGUF: llama.cpp runs it as is; torch would dequantize it to 16/32-bit weights first
            if LL.choose() is not None:
                self.last_note = f"GGUF → {LLAMA_MODE}"
                return self._load_llama(repo_id, quant_choice, gguf_file, rope_mode, rope_factor, hf_token)
            self.last_note = "GGUF without llama.cpp (◉ PREFS → runtimes installs it): torch dequantizes it"
        if is_mlx_mode(load_mode) and not HAS_MLX:
            load_mode = GPU_MODE
        q_torch = str(quant_choice or "none") not in ("none", "") and not str(quant_choice).startswith("mlx")
        if is_mlx_mode(load_mode) and q_torch:   # MLX would load the model unquantized
            if load_mode == MLX_ONLY:
                raise ValueError(f"`{quant_choice}` is a torch CPU scheme; MLX takes the `mlx …` formats")
            self.last_note = f"`{quant_choice}` is a torch CPU scheme → {TORCH_CPU}"
            load_mode = TORCH_CPU
        if is_mlx_mode(load_mode) and not (gguf_file or "").strip():
            # Inspect component metadata before a text loader can discard a vision/audio tower. Custom-code
            # models can also have a normal config; runtime success, not auto_map's presence, decides fallback.
            try:
                native_cfg = NT.config(repo_id, token)
            except (OSError, ValueError):
                native_cfg = {}
            if NT.wants(native_cfg) and not (_steering_on() and load_mode == MLX_AUTO):
                try:
                    return _set_note(NT.load(repo_id, token, force=force_reload, dtype_choice=dtype_choice,
                                              quant_choice=quant_choice, trust_remote_code=trust_remote_code,
                                              artifact_source=artifact_source, artifact_revision=artifact_revision,
                                              artifact_precision=artifact_precision), self.last_note)
                except Exception as error:
                    if load_mode == MLX_ONLY:
                        raise ValueError(f"MLX multimodal cannot run {repo_id}: {error}") from error
                    self.last_note = f"MLX multimodal: {type(error).__name__} → {GPU_MODE}"
                    NT.unload()
                    load_mode = GPU_MODE
            elif NT.current() is not None:
                NT.unload()
        if is_mlx_mode(load_mode) and not (gguf_file or "").strip():
            why, cfg = self._no_mlx.get(repo_id), None
            if why is None:
                try:   # config + file list only; nothing is unloaded before MLX is known to take the repo
                    cfg = check_mlx_support(repo_id, (hf_token or "").strip() or None)
                except MLXUnsupported as e:
                    why = self._no_mlx[repo_id] = str(e)
            if why is None and _steering_on():   # STEER's interventions are torch forward hooks
                if load_mode == MLX_AUTO and not _mlx_native(cfg):
                    why = "steering attached (torch hooks)"
                else:
                    self.last_note = "⚠ steering attached but not applied: MLX runs this model"
            if why is None:
                if self.t.current is not None:
                    self.t.unload_all()
                LL.unload("MLX model requested")
                b = MLX.load(repo_id, model_choice=model_choice, dtype_choice=dtype_choice, quant_choice=quant_choice,
                             rope_mode=rope_mode, rope_factor=rope_factor, hf_token=hf_token, force_reload=force_reload,
                             artifact_source=artifact_source, artifact_revision=artifact_revision,
                             artifact_precision=artifact_precision)
                return _set_note(b, self.last_note)
            if load_mode == MLX_ONLY:
                raise ValueError(f"MLX cannot run {repo_id}: {why}")
            self.last_note = f"MLX: {why} → {GPU_MODE}"
            log_space("LOAD", f"{repo_id}: {self.last_note}")
            load_mode = GPU_MODE
        q = quant_choice if not str(quant_choice).startswith("mlx") else "none"
        t0 = time.perf_counter()
        b = self.t.load(model_choice=model_choice, custom_repo=custom_repo, dtype_choice=dtype_choice, quant_choice=q,
                        load_mode=load_mode, attn_impl=attn_impl, rope_mode=rope_mode, rope_factor=rope_factor,
                        trust_remote_code=trust_remote_code, gguf_file=gguf_file, hf_token=hf_token,
                        auto_prune_disk=auto_prune_disk, force_reload=force_reload)
        notes = [getattr(b, "_device_note", "")]
        if not notes[0] and load_mode in (TORCH_MPS, TORCH_CUDA) and q not in ("none", ""):
            notes[0] = f"`{q}` runs on the CPU"
        for note in [*notes, getattr(b, "attn_note", "")]:
            if note:
                self.last_note = (self.last_note + " · " if self.last_note else "") + note
        try:
            from . import paths as _p
            _p.clean_appledouble(_p.Path(os.environ.get("HF_HUB_CACHE", _p.HUB)) / f"models--{_p.slug(b.repo_id)}")
        except Exception:
            pass
        b.runtime = f"torch · {next(b.model.parameters()).device.type if b.n_params else 'cpu'}"
        b.load_s = getattr(b, "load_s", 0) or (time.perf_counter() - t0)
        return _set_note(b, self.last_note)

    def __getattr__(self, name):
        return getattr(self.t, name)


DualEngine.load = _library_loader(DualEngine.load, facade=True)
DUAL = DualEngine()


def chat_bundle(kw: dict):
    """The model a chat turn runs on (owner, 2026-11-19): the one already loaded. A chat never reloads, re-reads or
    re-quantizes weights; loading is the Menu's Load. Only with nothing loaded does a turn load the Menu's choice once.
    For a torch bundle, `kw` is rewritten to that bundle's own cache key so Bistro's streaming loop finds it."""
    raw = _plain_resolve(kw.get("model_choice", ""), kw.get("custom_repo", ""))
    if raw and RM.parse(raw):
        return DUAL.load(model_choice=kw["model_choice"], custom_repo=kw["custom_repo"], hf_token=kw.get("hf_token", ""))
    cur = DUAL.current
    if cur is None:
        return DUAL.load(**{k: kw[k] for k in ("model_choice", "custom_repo", "dtype_choice", "quant_choice", "load_mode",
                                              "attn_impl", "rope_mode", "rope_factor", "trust_remote_code", "gguf_file",
                                              "hf_token") if k in kw})
    if cur is DUAL.t.current and DUAL.t.current_key:
        repo, dt, q, mode, attn, rope, gguf = (DUAL.t.current_key.split("|") + [""] * 7)[:7]
        rm, _, rf = rope.partition(":")
        kw.update(model_choice="", custom_repo=repo, dtype_choice=dt, quant_choice=q, load_mode=mode, attn_impl=attn,
                  rope_mode=rm or "none", rope_factor=float(rf or 1), gguf_file=gguf)
    return cur

_TORCH_STREAM = _chat.stream_response
_STREAM_SIG = inspect.signature(_TORCH_STREAM)


def torch_stream_response(*a, **k):
    """BISTRO chat on torch-only builds: the facade load (GPU move), then Bistro's own streaming loop, which finds
    the same bundle in the torch engine's cache."""
    kw = dict(_STREAM_SIG.bind(*a, **k).arguments)
    b = chat_bundle(kw)
    if isinstance(b, LL.LlamaBundle):
        yield from LL.stream(b, kw)
        return
    if isinstance(b, RM.RemoteBundle):
        yield from RM.stream(b, kw)
        return
    if b is not DUAL.t.current:   # chat_bundle set kw to the loaded torch bundle's own key otherwise
        kw["load_mode"] = torch_mode(GPU_MODE if is_mlx_mode(kw["load_mode"]) else kw["load_mode"])
        if str(kw.get("quant_choice", "")).startswith("mlx"):
            kw["quant_choice"] = "none"
    yield from _TORCH_STREAM(**kw)


from .engine.speculation import install_local_block_drafter as _install_local_block_drafter
_install_local_block_drafter()
