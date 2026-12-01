"""MLX inference engine for the local edition: one model at a time on one MLX thread, loaded lazily, with options that
trade speed for RAM (wired / cache / memory limits, quantized or rotating KV, idle and memory-pressure unload), loads
larger than free memory fitted by `offload` (layer streaming, expert cache, drafting from resident layers) and a
two-tier prompt cache (`kv_tiers`). The bundle it returns quacks like Bistro's
`LoadedBundle`, so the BISTRO tab, the prompt builder and the status lines work unchanged."""
from __future__ import annotations

import concurrent.futures as cf
import copy
import gc
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten

from . import headroom, macmon, offload, paths
from .kv_tiers import KV, signature

GB = 1 << 30
MB = 1 << 20


class MLXUnsupported(Exception):
    """mlx-lm cannot run this repo; the caller falls back to torch."""


# ── settings (set from the MLX panel; one user, so module state like Bistro's ACCEL) ─────────────────────────────

@dataclass
class MLXSettings:
    wired: str = "off"                # off · model · recommended  (wired buffers cannot be compressed or swapped)
    cache_limit_mb: int = 512         # MLX buffer pool kept after frees; low = RAM back to macOS sooner
    memory_limit_gb: float = 0.0      # 0 = MLX default; a soft ceiling MLX waits on before allocating more
    resident_blocks: int = -1         # -1 = auto (all, unless the model does not fit); N streams the blocks past N
    expert_slots: int = 0             # 0 = auto (all, unless the model does not fit); N caches N experts per MoE layer
    prefetch: int = 1                 # streamed blocks read ahead of the GPU (0 = read on demand)
    offload_draft: str = "auto"       # auto: with streamed blocks, draft from prompt lookup, then the resident layers
    prefill_step: int = 512           # prompt tokens per prefill chunk (peak activation memory vs TTFT)
    kv_bits: int = 0                  # 0 = full-precision KV; 4 / 8 = quantized KV after kv_start tokens
    kv_group: int = 64
    kv_start: int = 0
    kv_scheme: str = "uniform"        # uniform (mx.quantize) · turboquant (mlx-vlm runtime: rotated codebooks, fused decode)
    kv_key_bits: float = 0            # 0 = kv_bits; mlx-vlm runtime only (asymmetric K/V, e.g. K 8 · V 4)
    kv_value_bits: float = 0
    max_kv: int = 0                   # 0 = unbounded; N = rotating KV of N tokens (keeps the first 4)
    kv_tiers: bool = True
    hot_mb: int = 256
    cold_gb: float = 2.0
    kv_compression: str = "off"
    idle_unload_min: float = 0.0      # 0 = never
    pressure_unload: bool = True      # on macOS "warn" pressure, drop hot KV and the MLX pool; unload if idle > 60 s
    draft_repo: str = ""
    num_draft: int = 2
    warmup: bool = True
    bw_gbs: float = float(paths._read().get("bw_gbs", 0) or 0) or 100.0   # read bandwidth for ceilings (bench sets it)

    def describe(self) -> str:
        st = "auto" if self.resident_blocks < 0 else f"{self.resident_blocks} resident · rest streamed"
        if self.expert_slots > 0:
            st += f" · {self.expert_slots} expert slots"
        kv = f"KV q{self.kv_bits}" if self.kv_bits else "KV fp"
        if self.kv_bits and (self.kv_scheme != "uniform" or self.kv_key_bits or self.kv_value_bits):
            kv += f" {self.kv_scheme} K{self.kv_key_bits or self.kv_bits}/V{self.kv_value_bits or self.kv_bits}"
        if self.max_kv:
            kv += f" · rotating {self.max_kv}"
        return (f"wired={self.wired} · pool {self.cache_limit_mb} MB · "
                f"mem limit {self.memory_limit_gb or 'default'} · blocks {st} · read-ahead {self.prefetch} · "
                f"offload drafts {self.offload_draft} · prefill {self.prefill_step} · {kv} · tiers {'on' if self.kv_tiers else 'off'}")


MS = MLXSettings()


def apply_memory_limits(model_bytes: int = 0) -> None:
    mx.set_cache_limit(int(MS.cache_limit_mb) * MB)
    if MS.memory_limit_gb > 0:
        mx.set_memory_limit(int(MS.memory_limit_gb * GB))
    rec = mx.device_info().get("max_recommended_working_set_size", 0)
    wired = {"off": 0, "model": min(model_bytes, rec), "recommended": rec}.get(MS.wired, 0)
    try:
        mx.set_wired_limit(int(wired))
    except Exception:
        pass


# ── one MLX thread: loads, prefills, decodes and KV saves are serialized on it ─────────────────────────────────────

EXEC = cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="bistro-mlx")


def on_mlx(fn: Callable, *a, **k):
    return EXEC.submit(fn, *a, **k).result()


# ── locating weights without downloading them ──────────────────────────────────────────────────────────────────

ALLOW = ["*.json", "model*.safetensors", "*.py", "tokenizer.model", "*.tiktoken", "tiktoken.model", "*.txt", "*.jsonl",
         "*.jinja"]
_UNSUPPORTED_QUANT = ("gptq", "awq", "fp8", "compressed-tensors", "bitsandbytes", "hqq", "eetq", "aqlm", "quanto")


def _weights_complete(snap: Path) -> bool:
    idx = snap / "model.safetensors.index.json"
    if idx.exists():
        try:
            shards = set(json.loads(idx.read_text())["weight_map"].values())
            return all((snap / s).exists() for s in shards)
        except Exception:
            return False
    return any(not p.name.startswith("._") for p in snap.glob("model*.safetensors"))


def local_snapshot(repo_id: str) -> Path | None:
    """A complete local copy of `repo_id` in any known Hub cache (active, internal default) or a folder path."""
    p = Path(os.path.expanduser(repo_id))
    if p.is_dir():
        return p if (p / "config.json").exists() else None
    from .library import locate
    kept = locate(repo_id)
    if kept is not None and (kept/"config.json").is_file() and _weights_complete(kept):
        return kept
    for cache in paths.hub_caches():
        d = cache / f"models--{paths.slug(repo_id)}"
        if not d.exists():
            continue
        ref = d / "refs" / "main"
        snaps = [d / "snapshots" / ref.read_text().strip()] if ref.exists() else sorted((d / "snapshots").glob("*"))
        for s in snaps:
            if (s / "config.json").exists() and _weights_complete(s):
                return s
    return None


def check_mlx_support(repo_id: str, token: str | None) -> dict:
    """Read config.json (a few KB) and the file list from the Hub; raise MLXUnsupported before any weight download."""
    from huggingface_hub import HfApi, hf_hub_download
    from mlx_lm.utils import _get_classes

    snap = local_snapshot(repo_id)
    if snap is not None:
        cfg = json.loads((snap / "config.json").read_text())
        files = [f.name for f in snap.iterdir()]
    else:
        try:
            cfg = json.loads(Path(hf_hub_download(repo_id, "config.json", token=token)).read_text())
            files = [s.rfilename for s in HfApi(token=token).model_info(repo_id, files_metadata=False).siblings]
        except Exception as e:
            raise MLXUnsupported(f"no config.json readable ({type(e).__name__})") from e
    if not any(f.endswith(".safetensors") and f.startswith("model") for f in files):
        raise MLXUnsupported("no model*.safetensors (GGUF / .bin / .pt checkpoints run on torch)")
    qm = str((cfg.get("quantization_config") or {}).get("quant_method", "")).lower()
    if qm and qm in _UNSUPPORTED_QUANT:
        raise MLXUnsupported(f"{qm} checkpoint format")
    if "model_type" not in cfg:
        raise MLXUnsupported("config.json has no model_type")
    from . import mlx_models
    mlx_models.install(cfg)
    # `mlx_fast` fork: a checkpoint whose model_type is the MTP export of a
    # trunk family (`qwen3_5_mtp`) loads through a sys.modules alias of the
    # trunk module; its `mtp.*` tensors are bound by `mlx_fast.mtp.attach`.
    from . import mlx_fast
    try:
        mlx_fast.mtp.install_trunk_shim(cfg)
    except Exception:
        pass
    try:
        if not cfg.get("model_file"):
            _get_classes(cfg)
    except Exception as e:
        raise MLXUnsupported(f"model_type `{cfg.get('model_type')}` not in mlx-lm") from e
    return cfg


def repo_download_bytes(repo_id: str, token, patterns=None) -> int:
    """Bytes a snapshot download would fetch (Hub file metadata, nothing downloaded), with exFAT-style cluster
    rounding to 128 KB per file so budgets count real allocation."""
    import fnmatch

    from huggingface_hub import HfApi

    try:
        info = HfApi(token=token).model_info(repo_id, files_metadata=True)
    except Exception:
        return 0
    pats = patterns or ALLOW
    total = 0
    for s in info.siblings or []:
        if any(fnmatch.fnmatch(s.rfilename, p) for p in pats):
            total += ((int(s.size or 0) + (128 << 10) - 1) // (128 << 10)) * (128 << 10)
    return total


# ── transformer blocks ─────────────────────────────────────────────────────────────────────────────────────────

def _layers(model) -> list:
    for path in ("model.layers", "layers", "model.model.layers", "backbone.layers", "transformer.h",
                 "language_model.model.layers", "language_model.layers"):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            if isinstance(obj, list) and obj:
                return obj
        except AttributeError:
            continue
    return []


# ── the bundle ─────────────────────────────────────────────────────────────────────────────────────────────────

@dataclass
class MLXBundle:
    repo_id: str
    model: Any
    tokenizer: Any                  # the HF tokenizer (chat templates, decode)
    wrapper: Any = None             # mlx-lm TokenizerWrapper (eos ids)
    config: Any = None
    path: str = ""
    runtime: str = "mlx"
    processor: Any = None
    image_processor: Any = None
    feature_extractor: Any = None
    pipe: Any = None
    task: str = "text-generation"
    arch_class: str = ""
    model_type: str = ""
    modality: str = "text"
    dtype_str: str = ""
    quant_mode: str = "none"
    load_mode: str = "MLX"
    n_params: int = 0
    max_context_length: int = 4096
    template_source: str = "native"
    is_base_model: bool = False
    reasoning: Any = None
    active_adapters: list[str] = field(default_factory=list)
    gguf_file: str = ""
    weight_bytes: int = 0
    bytes_per_token: int = 0
    n_layers: int = 0
    streamed: int = 0
    stream_bytes: int = 0
    stream_src: str = ""
    offload: Any = None             # offload.Offload when blocks stream or experts are cached
    mem_note: str = ""
    sig: str = ""
    load_s: float = 0.0
    key: str = ""
    draft: Any = None
    last_used: float = field(default_factory=time.time)

    def summary(self) -> str:
        m = macmon.memory()
        x = macmon.mlx_memory() or {}
        p_str = f"{self.n_params / 1e6:.0f}M" if self.n_params < 1e9 else f"{self.n_params / 1e9:.2f}B"
        st = f" · {self.offload.summary()}" if self.offload is not None and self.offload.summary() else ""
        ad = f" · adapter={','.join(self.active_adapters)}" if self.active_adapters else ""
        dr = f" · draft={self.draft.repo_id}" if self.draft is not None else ""
        th = f" · thinking={self.reasoning.mechanism}" if getattr(self.reasoning, "supported", False) else ""
        return (f"{self.repo_id} [MLX · {self.model_type}] · {p_str} params · {self.dtype_str} · quant={self.quant_mode} · "
                f"weights {self.weight_bytes / GB:.2f} GB · ctx={self.max_context_length}{st}{ad}{dr}{th} · "
                f"loaded in {self.load_s:.1f}s · MLX {x.get('active_gb', 0):.2f}G active · "
                f"macOS {m['used_gb']:.1f}/{m['total_gb']:.0f}G used · swap {m['swap_used_gb']:.1f}G · {m['pressure']}")


def _dtype_name(model) -> str:
    kinds = {}
    for _, v in tree_flatten(model.parameters()):
        if v.dtype in (mx.uint32, mx.uint8, mx.int8):   # packed quantized weights: report the float dtype
            continue
        kinds[str(v.dtype).replace("mlx.core.", "")] = kinds.get(str(v.dtype).replace("mlx.core.", ""), 0) + v.size
    return max(kinds, key=kinds.get) if kinds else "?"


def _param_count(model, cfg: dict) -> int:
    q = cfg.get("quantization") or cfg.get("quantization_config") or {}
    bits = int(q.get("bits", 0) or 0)
    n = 0
    for k, v in tree_flatten(model.parameters()):
        if k.endswith((".scales", ".biases")):
            continue
        n += v.size * (32 // bits) if (bits and v.dtype == mx.uint32) else v.size
    return n


MLX_QUANTS = ["mlx q8", "mlx q6", "mlx q5", "mlx q4", "mlx q3", "mlx q2", "mlx mxfp4", "mlx mxfp8", "mlx nvfp4",
              "mlx mixed_4_6", "mlx mixed_3_6", "mlx mixed_3_4", "mlx mixed_2_6", "mlx dyn6", "mlx dyn4",
              "mlx gptq4", "mlx awq4", "mlx dwq4", "mlx turbo4", "mlx turbo3", "mlx turbo2"]


def _materialize(model):
    """Read lazily loaded weights in bounded pieces (each block, then the rest). A first forward pass, cast or
    quantization over a whole lazy model keeps a GPU command buffer waiting on the disk reads; from a 39 MB/s drive
    a 1 GB model trips the macOS GPU watchdog (kIOGPUCommandBufferCallbackErrorTimeout), which poisons the process."""
    from .progress import stage
    blocks = _layers(model)
    stage("weights",completed=0,total=len(blocks),unit="blocks")
    for i, blk in enumerate(blocks,1):
        _eval_bounded([v for _, v in tree_flatten(blk.parameters())])
        stage("weights",completed=i,total=len(blocks),unit="blocks")
    # The rest (embeddings, vision tower, projector, head) in bounded groups too: together they can be ~1 GB.
    _eval_bounded([v for _, v in tree_flatten(model.parameters())])


def _eval_bounded(arrays, limit: int = 128 << 20):
    """Evaluate arrays in groups of at most `limit` bytes (an array larger than that goes alone). Arrays already
    evaluated cost nothing, so callers may pass everything."""
    group, size = [], 0
    for v in arrays:
        n = int(getattr(v, "nbytes", 0))
        if group and size + n > limit:
            mx.eval(group)
            group, size = [], 0
        group.append(v)
        size += n
    if group:
        mx.eval(group)


def _quantize(model, scheme: str, group: int = 64, tokenizer=None, config=None):
    """On-load quantization of float weights (skips layers whose input dim does not divide the group). `mixed_a_b`:
    mlx-lm's per-layer recipes after llama.cpp's Q4_K_M (sensitive layers and projections at b bits, the rest at a).
    `dyn6` / `dyn4`: widths chosen per block from measured KL (`dyn_quant.py`); needs the tokenizer. `gptq*`,
    `awq*`, `dwq*`: calibrated quantizers (`quant_calibrated.py`). `turbo*`: rotated codebook storage, rebuilt as
    float (`turbo_weight.py`). Returns the plan's summary, else None."""
    from .engine.precision import mlx_format, mlx_part, plan_value
    from .registration import _group

    name = scheme.removeprefix("mlx ")
    from .progress import stage as progress_stage
    total=sum(1 for _,m in model.named_modules() if hasattr(m,'to_quantized'))
    count=[0]
    def report():
        count[0]+=1
        progress_stage('quantize',completed=count[0],total=total,unit='modules',detail=scheme,destination=str(paths.folder('quantized')))
    from . import dyn_quant
    plan = plan_value(name)
    if plan is not None:
        def setting(path, module):
            config = mlx_part(plan.get(_group(path)))
            weight = getattr(module, "weight", None)
            return config if (config and hasattr(module, "to_quantized") and weight is not None
                              and weight.shape[-1] % config["group_size"] == 0) else None

        selected = {path: config for path, module in model.named_modules() if (config := setting(path, module))}
        total = len(selected)

        def select(path, module):
            if path in selected:
                report()
                return selected[path]
            return False

        nn.quantize(model, class_predicate=select)
        return
    if dyn_quant.parse(name):
        if tokenizer is None:
            raise ValueError(f"`{scheme}` measures each block on calibration text and needs the tokenizer")
        _materialize(model)
        return dyn_quant.quantize(model, name, tokenizer, report=report, progress=lambda i, n: progress_stage(
            'measure', completed=i, total=n, unit='blocks', detail=f'{scheme}: KL per block at the low width'))
    if name.startswith("turbo"):
        from . import turbo_weight

        return turbo_weight.quantize(model, int(name[-1]), report=report)
    if name.startswith(("gptq", "awq", "dwq")):
        if tokenizer is None or config is None:
            raise ValueError(f"`{scheme}` calibrates on text and needs the tokenizer")
        from . import quant_calibrated

        _materialize(model)
        model, summary = quant_calibrated.run(model, name, tokenizer, config, report=report)
        summary["_model"] = model
        return summary
    if name.startswith("mixed_"):
        from mlx_lm.convert import mixed_quant_predicate_builder
        recipe = mixed_quant_predicate_builder(name, model, group)

        def mixed(path, m):
            if hasattr(m,'to_quantized'):report()
            if not (hasattr(m, "to_quantized") and getattr(m, "weight", None) is not None and m.weight.shape[-1] % group == 0):
                return False
            return recipe(path, m)
        nn.quantize(model, group_size=group, bits=4, class_predicate=mixed)
        return
    config = mlx_format(name)
    if config is None:
        raise ValueError(f"Unknown MLX weight format: {name}")
    gs = config["group_size"]

    def pred(path, m):
        if hasattr(m,'to_quantized'):report()
        return hasattr(m, "to_quantized") and getattr(m, "weight", None) is not None and m.weight.shape[-1] % gs == 0

    nn.quantize(model, class_predicate=pred, **config)


# ── engine ────────────────────────────────────────────────────────────────────────────────────────────────────

def _fit_note(p: offload.Plan, n_layers: int) -> str:
    if p.kind == "layers":
        return (f"⚙ fitted: {p.n_resident}/{n_layers} blocks resident, the rest streamed (needs {p.need / GB:.1f} GB, "
                f"{p.room / GB:.1f} GB free)")
    if p.kind == "experts":
        return f"⚙ fitted: {p.capacity} expert slots per layer (needs {p.need / GB:.1f} GB, {p.room / GB:.1f} GB free)"
    if p.need > p.room:
        return f"⚠ needs ~{p.need / GB:.1f} GB, {max(p.room, 0) / GB:.1f} GB free: macOS will compress or swap other apps"
    return ""


class MLXEngine:
    def __init__(self):
        self.current: MLXBundle | None = None
        self.lock = threading.RLock()
        self.busy = False
        self._watch = None
        self._adapted = 0.0
        self.adapters: dict[str, str] = {}   # repo_id -> adapter folder hot-swapped from ATELIER

    def unload(self, reason: str = "") -> str:
        with self.lock:
            b = self.current
            self.current = None
        if b is None:
            return "no MLX model loaded"

        def _free():
            if b.offload is not None:
                b.offload.close()
            # Bundle references can outlive the active model during UI and watchdog bookkeeping.
            b.offload = b.model = b.draft = None
            KV.drop_hot()
            gc.collect()
            try:
                mx.synchronize()
                mx.clear_cache()
            except RuntimeError as exc:
                from .progress import activity
                activity("unload.warning", str(exc), level="error", done=True)
        on_mlx(_free)
        from .library import release
        release(b)
        from .headroom import log_space
        log_space("UNLOAD", f"MLX {b.repo_id} unloaded{(' (' + reason + ')') if reason else ''}")
        if reason.startswith(("idle ", "macOS ", "available memory ")):
            from .workspace import publish_runtime
            publish_runtime()
        return f"Unloaded {b.repo_id} from MLX{(' · ' + reason) if reason else ''}"

    def load(self, repo_id: str, model_choice: str = "", dtype_choice: str = "auto", quant_choice: str = "none",
             rope_mode: str = "none", rope_factor: float = 1.0, hf_token: str = "", adapter_path: str = "",
             force_reload: bool = False, artifact_source="", artifact_revision="", artifact_precision="") -> MLXBundle:
        from .native import unload as unload_native
        unload_native()
        q = quant_choice if str(quant_choice).startswith("mlx") else "none"
        adapter_path = adapter_path or self.adapters.get(repo_id, "")
        key = json.dumps([repo_id, dtype_choice, q, rope_mode, float(rope_factor or 1), adapter_path,
                          MS.resident_blocks, MS.expert_slots, MS.prefetch, MS.draft_repo, MS.num_draft,
                          headroom.mode()])
        if not force_reload and self.current is not None and self.current.key == key:
            self.current.last_used = time.time()
            return self.current
        with self.lock:
            return on_mlx(self._load, repo_id, model_choice, dtype_choice, q, rope_mode, rope_factor, hf_token, adapter_path, key,
                          artifact_source, artifact_revision, artifact_precision)

    def _load(self, repo_id, model_choice, dtype_choice, q, rope_mode, rope_factor, hf_token, adapter_path, key,
              artifact_source="", artifact_revision="", artifact_precision=""):
        from .kv_growth import install as _kv_growth
        _kv_growth()   # long answers: KV growth without dead buffers
        from huggingface_hub import snapshot_download
        from mlx_lm.utils import load_model, load_tokenizer

        from bistro.model_metadata import _detect_is_base_model, _detect_max_context, detect_reasoning_support
        from .headroom import log_space

        token = (hf_token or "").strip() or None
        t0 = time.perf_counter()
        cfg = check_mlx_support(repo_id, token)
        # one model at a time: free the old one before reading the new one
        if self.current is not None:
            if self.current.offload is not None:
                self.current.offload.close()
            # Retain only the lease identity, never a second model while its replacement builds.
            from .library import retire_after_load
            retire_after_load(self.current)
            self.current = None
            KV.drop_hot()
            gc.collect()
            mx.clear_cache()
        from . import quant_store as QS
        stored = QS.find(repo_id, q) if q != "none" and not adapter_path else None
        snap = stored or local_snapshot(repo_id)
        fresh = snap is None
        if snap is None:
            need = repo_download_bytes(repo_id, token)
            why = paths.check_budget("root", need)
            if why and Path(os.environ.get("HF_HUB_CACHE", "")).resolve().is_relative_to(paths.ROOT.resolve()):
                raise ValueError(f"Not downloading {repo_id} ({need / GB:.2f} GB): {why}. Free space in ◉ STORED.")
            log_space("LOAD", f"MLX: downloading {repo_id} ({need / GB:.2f} GB) into {os.environ.get('HF_HUB_CACHE')}")
            snap = Path(snapshot_download(repo_id, allow_patterns=ALLOW, token=token))
            paths.clean_appledouble(snap.parent.parent)
        model_config: dict[str, Any] = {}
        if rope_mode and rope_mode != "none" and float(rope_factor or 1) > 1:
            model_config["rope_scaling"] = {"type": rope_mode, "rope_type": rope_mode, "factor": float(rope_factor),
                                            "original_max_position_embeddings": cfg.get("max_position_embeddings", 4096)}
        from .progress import stage
        from . import mlx_compat
        from . import turbo_weight as TW
        stage("build")
        mlx_compat.install(cfg)
        turbo_stored = TW.is_artifact(snap)
        if turbo_stored:
            model, config = TW.load(snap, model_config=model_config)
        else:
            model, config = load_model(snap, lazy=True, model_config=model_config, trust_remote_code=True)
        # opt-in fast forks (verify-shape quantized matmul, packed GQA) plus the
        # checkpoint MTP head, bound before the weights are materialized
        from . import mlx_fast
        mtp_receipt = mlx_fast.install(model, config, snap).get("mtp")
        if isinstance(mtp_receipt, dict) and mtp_receipt.get("attached"):
            log_space("SPEC", f"MLX MTP head bound from `{repo_id}`: {mtp_receipt.get('tensors')} tensors"
                              + (", quantized" if mtp_receipt.get("quantized") else ""))
        elif isinstance(mtp_receipt, str):
            log_space("SPEC", f"MLX MTP head not bound: {mtp_receipt}")
        if adapter_path:
            if adapter_path.startswith("mix:"):
                rows = json.loads(adapter_path.removeprefix("mix:"))
            else:
                rows = [adapter_path]
            from . import adapters
            model, _ = adapters.attach(model, "mlx", rows, token=(hf_token or "").strip() or None)
        stored_q = bool(config.get("quantization")) or turbo_stored
        try:
            stored_scheme = json.loads((Path(snap) / "bistro_complete.json").read_text()).get("scheme", "") if stored_q else ""
        except (OSError, ValueError, TypeError):
            stored_scheme = ""
        if turbo_stored:
            quant_mode = TW.scheme_of(snap)
        elif stored_q and stored_scheme:
            quant_mode = f"stored {stored_scheme}"
        else:
            quant_mode = f"stored {config['quantization'].get('mode', 'affine')} {config['quantization'].get('bits')}-bit g{config['quantization'].get('group_size')}" if stored_q else "none"
        dt = {"bfloat16": mx.bfloat16, "float16": mx.float16, "float32": mx.float32}.get(dtype_choice)
        if dt is not None:   # lazy: each block is cast as it is read, never the whole model at once
            model.set_dtype(dt)
        tok = load_tokenizer(snap, tokenizer_config_extra={"trust_remote_code": True}, eos_token_ids=config.get("eos_token_id"))
        hf_tok = getattr(tok, "_tokenizer", tok)
        plan_q = None
        if q != "none" and not stored_q:
            plan_q = _quantize(model, q, tokenizer=hf_tok, config=config)
            if plan_q and plan_q.get("_model") is not None:
                model = plan_q.pop("_model")
            if plan_q and "bpw" in plan_q:
                quant_mode = q + f" ({plan_q['bpw']} bpw"
                quant_mode += (f", {len(plan_q['raised'])} units at {plan_q['high_bits']}-bit)" if plan_q.get("raised") is not None
                               else ")")
            else:
                quant_mode = q + (f" ({plan_q.get('matrices')} matrices, {plan_q.get('bits')}-bit codes)" if plan_q and plan_q.get("matrices") else "")
        elif q != "none" and q != stored_scheme:
            quant_mode += f" ({q} ignored: already quantized)"
        if (q != "none" or artifact_precision) and not stored_q and not adapter_path:
            from .quantized_artifacts import mlx_save
            source_snap = snap
            from .quant_store import destination
            from .quantized_artifacts import source_stamp
            out = paths.quantized_destination(destination(artifact_source or repo_id, artifact_precision or q,
                                                         artifact_revision or str(source_stamp(snap))))
            if (artifact_precision or q).startswith("mlx turbo"):
                saved = TW.save(model, config, hf_tok, snap, artifact_source or repo_id, artifact_precision or q,
                                out, revision=artifact_revision, plan=plan_q, offer_delete=not artifact_source)
            else:
                saved = mlx_save(model, config, hf_tok, snap, artifact_source or repo_id, artifact_precision or q, out=out,
                                 revision=artifact_revision, offer_delete=not artifact_source)
            if saved is not None:
                snap=saved
                if not artifact_source:
                    plan_meta = ({k: v for k, v in plan_q.items() if k != "turbo"}
                                 if isinstance(plan_q, dict) else None)
                    QS.record(repo_id, q, Path(saved), QS.revision_of(source_snap), plan_meta)
                if fresh and not artifact_source:
                    from . import statefiles as _sf
                    _sf.write(paths.SETTINGS_DIR / "quantization-deletion.json", {"status": "superseded"})
                    for line in QS.drop_hub_source(repo_id, source_snap):
                        log_space("LOAD", f"quantized copy kept: {line}")
        sig = signature(path=str(snap), dtype=dtype_choice, q=quant_mode, adapter=adapter_path, rope=[rope_mode, rope_factor],
                        kv=[MS.kv_scheme, MS.kv_bits, MS.kv_group, MS.kv_start, MS.max_kv, MS.kv_compression])
        n_layers = len(_layers(model))
        plan = offload.plan(model, config, MS.prefill_step, MS.kv_bits, MS.resident_blocks, MS.expert_slots, MS.prefetch)
        if turbo_stored and plan.kind in ("layers", "experts"):
            raise ValueError("A TurboQuant copy is decoded into RAM and cannot stream from disk; choose an affine "
                             "format or free memory before loading it.")
        off = None
        if plan.kind == "layers":
            off = offload.Offload(model, "layers")
            off.install_layers(snap, paths.tier_dir("stream") / sig, plan.n_resident, MS.prefetch, tokenizer=hf_tok)
        elif plan.kind == "experts":
            off = offload.Offload(model, "experts")
            off.install_experts(snap, paths.tier_dir("stream") / sig, plan.capacity, predict=MS.prefetch > 0,
                                depth=MS.prefetch, slots_fixed=MS.expert_slots > 0)
        _materialize(model)   # resident weights, block by block (streamed blocks are parked, expert slots evaluated)
        st = off.streamer.stats() if off is not None and off.streamer is not None else {}
        streamed, s_bytes, s_src = st.get("streamed", 0), st.get("stream_bytes", 0), off.src if off else ""
        weight_bytes = sum(v.nbytes for _, v in tree_flatten(model.parameters())) + s_bytes
        # per-token reads: every weight except embedding rows (a tied embedding is read in full as the lm_head)
        emb = 0
        for k, v in tree_flatten(model.parameters()):
            if "embed_tokens" in k or k.endswith("wte.weight"):
                emb += v.nbytes
        tied = bool(config.get("tie_word_embeddings", True)) and not any("lm_head" in k for k, _ in tree_flatten(model.parameters()))
        bpt = weight_bytes - (0 if tied else emb)
        apply_memory_limits(weight_bytes - s_bytes)
        cfg_ns = SimpleNamespace(**{k: v for k, v in config.items() if isinstance(k, str)})
        b = MLXBundle(repo_id=repo_id, model=model, tokenizer=hf_tok, wrapper=tok, config=cfg_ns, path=str(snap),
                      arch_class=type(model).__module__.split(".")[-1], model_type=str(config.get("model_type", "")),
                      quant_mode=quant_mode, n_layers=n_layers, streamed=streamed, stream_bytes=s_bytes, sig=sig,
                      weight_bytes=weight_bytes, bytes_per_token=bpt, key=key, stream_src=s_src, offload=off,
                      active_adapters=[adapter_path] if adapter_path else [])
        b.n_params = _param_count(model, config)
        b.dtype_str = _dtype_name(model)
        b.mem_note = _fit_note(plan, n_layers)
        if off is not None and off.kind == "experts":
            b._engine_kernel_choice = off.choice_receipt()
        has_tpl = bool(getattr(hf_tok, "chat_template", None))
        b.template_source = "native" if has_tpl else "fallback"
        try:
            b.max_context_length = int(_detect_max_context(cfg_ns, hf_tok))
        except Exception:
            pass
        b.is_base_model = _detect_is_base_model(repo_id, model_choice or "", has_tpl, cfg_ns)
        b.reasoning = detect_reasoning_support(model, hf_tok, None, cfg_ns, repo_id)
        if MS.draft_repo.strip():
            try:
                b.draft = self._load_draft(MS.draft_repo.strip(), token)
            except Exception as e:
                log_space("SPEC", f"MLX draft {MS.draft_repo} not loaded: {type(e).__name__}: {e}")
        if MS.warmup:
            stage("warmup",completed=0,total=1,unit="forward")
            ids = mx.array(hf_tok.encode("Hello") or [0])[None]
            c = _make_cache(model)
            mx.eval(model(ids, cache=c))
            del c
            stage("warmup",completed=1,total=1,unit="forward")
        mx.clear_cache()
        b.load_s = time.perf_counter() - t0
        self.current = b
        KV.hot_cap, KV.cold_cap, KV.enabled = int(MS.hot_mb * MB), int(MS.cold_gb * GB), MS.kv_tiers
        KV.codec = MS.kv_compression
        KV.drop_hot(keep_sig=sig)
        log_space("LOAD", f"✓ MLX {repo_id} in {b.load_s:.1f}s · {weight_bytes / GB:.2f} GB weights · {quant_mode} · "
                          f"{(off.summary() + ' · ') if off is not None else ''}{MS.describe()}")
        self._ensure_watch()
        return b

    def _load_draft(self, repo_id: str, token):
        from huggingface_hub import snapshot_download
        from mlx_lm.utils import load_model

        check_mlx_support(repo_id, token)
        snap = local_snapshot(repo_id) or Path(snapshot_download(repo_id, allow_patterns=ALLOW, token=token))
        dm, _ = load_model(snap, lazy=True, trust_remote_code=True)
        _materialize(dm)
        return SimpleNamespace(repo_id=repo_id, model=dm, bytes=sum(v.nbytes for _, v in tree_flatten(dm.parameters())))

    def adapt(self, b: MLXBundle, short: bool = False) -> bool:
        """Fit mode, between generations: stream more blocks / cache fewer experts when memory runs short, and take
        them back when it returns. A model loaded fully resident gets a controller on its first shortage (weights
        unchanged from the checkpoint only). True when something moved."""
        if headroom.mode() != "fit" or MS.resident_blocks >= 0 or MS.expert_slots > 0:
            return False
        if time.time() - self._adapted < 20:
            return False
        room = headroom.room(gpu=True)
        off = b.offload
        if off is None:
            if not short and room >= headroom.WARN_MARGIN:
                return False
            off = on_mlx(offload.standby, b.model, Path(b.path), MS.prefetch)
            if off is None:
                return False
            b.offload = off
        self._adapted = time.time()
        msg = on_mlx(off.rebalance, room, headroom.WARN_MARGIN)
        if msg:
            st = off.streamer.stats() if off.streamer is not None else {}
            b.streamed, b.stream_bytes, b.stream_src = st.get("streamed", 0), st.get("stream_bytes", 0), off.src
            from .headroom import log_space
            log_space("MEMORY", f"MLX {b.repo_id}: {msg} ({room / GB:.1f} GB was free beside it)")
        return bool(msg)

    # ── idle / pressure watchdog (oMLX's enforcer, reduced to one model) ──
    def _ensure_watch(self):
        if self._watch is not None:
            return

        seen = [False]   # the watchdog's own view, so a shortage is logged once even if the KV tier noticed it first

        def sample(b):
            idle = time.time() - b.last_used
            try:
                h = headroom.host()
            except Exception:
                h = None
            lvl = h["pressure"] if h else 1
            short = h is not None and headroom.constrained(h)
            was_short, seen[0] = seen[0], short
            if MS.idle_unload_min > 0 and idle > MS.idle_unload_min * 60:
                self.unload(f"idle {idle / 60:.0f} min")
            elif MS.pressure_unload and h is not None and headroom.below_floor(h):   # critical, or under the floor
                on_mlx(KV.drop_hot)
                if idle > 20 and self.adapt(b, short=True):   # fit mode: stream blocks instead of unloading
                    return
                if idle > 60:
                    self.unload("macOS memory pressure critical" if lvl >= 4 else
                                f"available memory {h['available'] / GB:.1f} GB, under the {h['floor'] / GB:.1f} GB floor")
            elif MS.pressure_unload and (short or lvl >= 2):   # 2 = warn (routine on a busy 16 GB Mac)
                if short and not was_short:
                    from .headroom import log_space
                    log_space("MEMORY", f"spare memory short ({headroom.describe(h)}): hot KV and the MLX pool go back")
                if short or idle > 600:
                    on_mlx(KV.drop_hot)
                if short and idle > 20 and self.adapt(b, short=True):
                    return
                if lvl >= 2 and idle > 600 and b.offload is None:
                    self.unload("macOS memory pressure warn, idle 10 min")
                else:
                    on_mlx(lambda: (mx.synchronize(), mx.clear_cache()))
            elif b.offload is not None and idle > 5:   # memory came back: take streamed blocks / slots back
                self.adapt(b)
        def loop():
            while True:
                time.sleep(5)
                with self.lock:
                    if self.current is None:
                        self._watch = None
                        return
                    if not self.busy:
                        sample(self.current)

        self._watch = threading.Thread(target=loop, daemon=True, name="bistro-mlx-watch")
        self._watch.start()


from .library import wrap_loader as _library_loader
MLXEngine.load = _library_loader(MLXEngine.load,repo_arg="repo_id")
MLX = MLXEngine()


def _make_cache(model, max_kv: int = 0):
    from mlx_lm.models.cache import KVCache, RotatingKVCache, make_prompt_cache

    caches = make_prompt_cache(model)
    settings = getattr(model, "_bistro_kv_settings", None)
    if settings is not None:
        from .engine.mlx_cache import build
        return build(model, caches, dict(settings, window=max_kv))
    if not max_kv:
        return caches
    for i, cache in enumerate(caches):
        if type(cache) is KVCache:
            caches[i] = RotatingKVCache(max_size=max_kv, keep=min(4, max_kv - 1))
        elif type(cache) is RotatingKVCache and cache.max_size > max_kv:
            caches[i] = RotatingKVCache(max_size=max_kv, keep=min(cache.keep, max_kv - 1))
    return caches


# ── logits processors for controls mlx-lm lacks ────────────────────────────────────────────────────────────────

def min_tokens_processor(eos_ids: list[int], n_min: int):
    state = {"n": 0}
    ids = mx.array(sorted(set(int(i) for i in eos_ids)))

    def proc(tokens, logits):
        if state["n"] < n_min and ids.size:
            logits[:, ids] = -float("inf")
        state["n"] += 1
        return logits
    return proc


def typical_processor(mass: float):
    """Locally typical sampling (Meister et al. 2023): keep the tokens whose surprisal is closest to the entropy until
    their mass reaches `mass`."""
    def proc(tokens, logits):
        logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        p = mx.exp(logp)
        ent = -(p * mx.where(mx.isfinite(logp), logp, 0)).sum(axis=-1, keepdims=True)
        dev = mx.abs(-logp - ent)
        order = mx.argsort(dev, axis=-1)
        sp = mx.take_along_axis(p, order, axis=-1)
        keep_sorted = (mx.cumsum(sp, axis=-1) - sp) < mass
        keep = mx.put_along_axis(mx.zeros_like(keep_sorted), order, keep_sorted, axis=-1)
        return mx.where(keep, logits, -float("inf"))
    return proc


def no_repeat_ngram_processor(n: int):
    state = {"hist": None, "seen": {}}

    def proc(tokens, logits):
        if state["hist"] is None:
            state["hist"] = tokens.tolist()
            h = state["hist"]
            for i in range(len(h) - n + 1):
                state["seen"].setdefault(tuple(h[i:i + n - 1]), set()).add(h[i + n - 1])
        else:
            state["hist"].append(int(tokens[-1].item()))
            h = state["hist"]
            if len(h) >= n:
                state["seen"].setdefault(tuple(h[-n:-1]), set()).add(h[-1])
        h = state["hist"]
        if len(h) >= n - 1:
            banned = state["seen"].get(tuple(h[len(h) - (n - 1):]), ())
            if banned:
                logits[:, mx.array(sorted(banned))] = -float("inf")
        return logits
    return proc


def cfg_processor(model, neg_ids: list[int], scale: float, max_kv: int = 0):
    """Classifier-free guidance (Sanchez et al. 2023), as Transformers' unbatched CFG processor: a second cache runs the
    negative / unconditional context plus every sampled token; logits = u + γ(c − u) on log-softmaxed scores."""
    state = {"cache": None}

    def proc(tokens, logits):
        if state["cache"] is None:
            state["cache"] = _make_cache(model, max_kv)
            ctx = mx.array(neg_ids or [int(tokens[-1].item())])[None]
        else:
            ctx = tokens[-1:][None]
        u = model(ctx, cache=state["cache"])[:, -1, :]
        u = u - mx.logsumexp(u, axis=-1, keepdims=True)
        c = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        return u + scale * (c - u)
    return proc


# ── prompt lookup decoding (Saxena 2023) as a lossless draft-and-verify loop ─────────────────────────────────────

def _iter_cache_leaves(entry):
    if hasattr(entry, "caches") and isinstance(entry.caches, (list, tuple)):
        for sub in entry.caches:
            yield from _iter_cache_leaves(sub)
    else:
        yield entry


def _is_rotating_kv(c) -> bool:
    return type(c).__name__ == "RotatingKVCache"


def _is_packed_mlx(c) -> bool:
    return type(c).__name__ == "PackedMLXCache"


def _can_rollback_entry(c) -> bool:
    if c is None:
        return True
    if type(c).__name__.startswith("Batch"):
        # Speculation runs one stream; per-row offsets in batched caches have no verified rollback.
        return False
    if hasattr(c, "caches"):
        caches = getattr(c, "caches", None)
        return isinstance(caches, (list, tuple)) and all(_can_rollback_entry(sub) for sub in caches)
    if _is_rotating_kv(c):
        max_size = getattr(c, "max_size", None)
        keep = getattr(c, "keep", None)
        offset = getattr(c, "offset", None)
        idx = getattr(c, "_idx", None)
        if not (type(max_size) is int and max_size > 0 and type(keep) is int and 0 <= keep < max_size):
            return False
        if not (type(offset) is int and offset >= 0 and type(idx) is int and idx >= 0):
            return False
        keys, vals = getattr(c, "keys", None), getattr(c, "values", None)
        if keys is not None:
            if vals is None or getattr(keys, "ndim", 0) != 4 or getattr(vals, "ndim", 0) != 4:
                return False
            if idx > keys.shape[2]:
                return False
        return True
    if _is_packed_mlx(c):
        if getattr(c, "spilled", None):
            return False
        win = getattr(c, "window", 0)
        keep = int(getattr(c, "keep", 0) or 0)
        offset = getattr(c, "offset", None)
        if type(offset) is not int or offset < 0:
            return False
        return win == 0 or (type(win) is int and win > 0 and 0 <= keep < win)
    if hasattr(c, "cache") and not hasattr(c, "trim"):
        return False
    return hasattr(c, "trim") and (not hasattr(c, "is_trimmable") or bool(c.is_trimmable()))


def can_rollback_cache(cache) -> bool:
    """True when `cache` can rewind rejected draft tokens (trimmable, valid `RotatingKVCache`, or unspilled `PackedMLXCache`)."""
    if not isinstance(cache, (list, tuple)) or not cache:
        return False
    return all(_can_rollback_entry(c) for c in cache)


def _snapshot_verify_entry(c, copy_slot: bool = False):
    if c is None:
        return ("none", None)
    if hasattr(c, "caches") and isinstance(c.caches, (list, tuple)):
        return ("list", [_snapshot_verify_entry(sub, copy_slot=copy_slot) for sub in c.caches])
    if _is_rotating_kv(c):
        if not _can_rollback_entry(c):
            raise ValueError("RotatingKVCache is in an unsound state for rollback")
        state = tuple(c.state)
        slot_backup = None
        if copy_slot and c.keys is not None:
            # S==1 updates mutate a single ring slot in place; back up only that slice when needed.
            slot = c.keep if c._idx == c.max_size else c._idx
            if 0 <= slot < c.keys.shape[2]:
                slot_backup = (
                    slot,
                    mx.concatenate([c.keys[..., slot:slot + 1, :]], axis=2),
                    mx.concatenate([c.values[..., slot:slot + 1, :]], axis=2),
                )
        return ("rotating", (state, slot_backup))
    if _is_packed_mlx(c):
        if not _can_rollback_entry(c):
            raise ValueError("PackedMLXCache is in an unsound state for rollback")
        return ("packed", (tuple(c.state), bool(c.converted)))
    if not _can_rollback_entry(c):
        raise ValueError(f"{type(c).__name__} does not support lossless speculative rollback")
    return ("trim", None)


def snapshot_cache_rollback(cache: list[Any], copy_slot: bool = False) -> list[tuple[str, Any]]:
    """Capture bounded pre-verify rollback handles for rolling/packed layers (`copy_slot=True` guards S==1)."""
    if not can_rollback_cache(cache):
        raise ValueError("Cache contains a layer state that does not support speculative rollback")
    return [_snapshot_verify_entry(c, copy_slot=copy_slot) for c in cache]


def _rollback_verify_entry(c, snap: tuple[str, Any], n_fed: int, n_keep: int) -> None:
    kind, val = snap
    if n_keep >= n_fed or kind == "none" or c is None:
        return
    if kind == "list":
        for sub, ss in zip(c.caches, val):
            _rollback_verify_entry(sub, ss, n_fed, n_keep)
        return
    if kind == "trim":
        c.trim(n_fed - n_keep)
        return
    if kind == "rotating":
        pre_state, slot_backup = val
        k0 = pre_state[0]
        acc = None
        if n_keep > 0:
            if c.keys is None or c.keys.shape[2] < n_fed:
                raise ValueError("RotatingKVCache post-verify buffer missing fed tokens")
            acc = (
                mx.contiguous(c.keys[..., -n_fed : -n_fed + n_keep, :]),
                mx.contiguous(c.values[..., -n_fed : -n_fed + n_keep, :]),
            )
        if k0 is None:
            c.keys = c.values = None
            c.offset = 0
            c._idx = 0
        else:
            c.state = pre_state
            if slot_backup is not None and c.keys is k0:
                slot, sk, sv = slot_backup
                c.keys[..., slot:slot + 1, :] = sk
                c.values[..., slot:slot + 1, :] = sv
        if acc is not None:
            c.update_and_fetch(*acc)
            excess = c.keys.shape[2] - c.max_size
            if excess > 0:
                c.keys = c._trim(excess, c.keys)
                c.values = c._trim(excess, c.values)
                c._idx = c.keys.shape[2]
        return
    if kind == "packed":
        if getattr(c, "spilled", None):
            raise ValueError("PackedMLXCache spilled during verify step; rollback refused")
        pre_state, pre_conv = val
        if not c.window and bool(c.converted) == pre_conv:
            c.trim(n_fed - n_keep)
            return
        if n_keep == 0:
            c.state = pre_state
            return
        if c.keys is None or c.keys[0].shape[-2] < n_fed:
            raise ValueError("PackedMLXCache buffer shorter than verified step")
        acc_pk = c._cut(c.keys, -n_fed, -n_fed + n_keep)
        acc_pv = c._cut(c.values, -n_fed, -n_fed + n_keep)
        if bool(c.converted) != pre_conv:
            acc_k = c._decode(acc_pk, c.kbits, c.widths[0])
            acc_v = c._decode(acc_pv, c.vbits, c.widths[1], c.codec == "turbo")
            c.state = pre_state
            c.update_and_fetch(acc_k, acc_v)
            return
        post_widths = tuple(c.widths)
        c.state = pre_state
        if not c.widths or not c.widths[0]:
            c.widths = post_widths
        c.offset += n_keep
        if c.keys is None:
            c.keys, c.values = acc_pk, acc_pv
        else:
            joined_k = c._join(c.keys, acc_pk)
            joined_v = c._join(c.values, acc_pv)
            if c.window:
                c.keys = c._tail(joined_k, c.window - c.keep)
                c.values = c._tail(joined_v, c.window - c.keep)
            else:
                c.keys, c.values = joined_k, joined_v
        return
    raise ValueError(f"Unknown rollback snapshot kind: {kind!r}")


def rollback_cache(cache: list[Any], snaps: list[tuple[str, Any]], n_fed: int, n_keep: int) -> None:
    if n_keep >= n_fed:
        return
    for c, sn in zip(cache, snaps):
        _rollback_verify_entry(c, sn, n_fed, n_keep)


def _lookup(hist: list[int], k: int, max_ngram: int = 3) -> list[int]:
    for n in range(max_ngram, 0, -1):
        if len(hist) <= n:
            continue
        tail = hist[-n:]
        for i in range(len(hist) - n - 1, -1, -1):
            if hist[i:i + n] == tail:
                return hist[i + n:i + n + k]
    return []


def verify_pick(logp, draft: int, sampler=None):
    """One target row's accept-or-resample decision for a deterministic draft.

    The draw is from the processed target distribution p. Emitting it only when it equals the draft,
    and otherwise emitting the draw, is exactly sampling from p: the draft token is never counted twice,
    and every other token keeps its own probability. Greedy is argmax (temperature 0's plain rule)."""
    t = int(sampler(logp).item()) if sampler is not None else int(mx.argmax(logp, axis=-1).item())
    return t, t == int(draft)


def spec_generate(model, cache, prompt: list[int], k: int, sampler, processors, max_tokens: int,
                  stop: Callable[[], bool], drafter: Callable | None = None, stats_out: dict | None = None):
    """Yield (token, came_from_the_draft) pairs. `drafter(hist, last, k)` proposes tokens (default: prompt lookup).
    Each check feeds [last, d1..dk] in one pass; greedy targets accept the longest agreeing prefix, sampled targets
    accept a draft token d with probability p(d) and otherwise resample from p with d removed (accept-or-resample for
    a deterministic draft, Leviathan et al. 2023). Rejects are rolled back cleanly (via trim on unbounded caches or
    bounded state snapshots on `RotatingKVCache` / unspilled `PackedMLXCache`), so the output equals plain decoding."""
    if not can_rollback_cache(cache):
        raise ValueError("Speculative decoding requires a trimmable or rollback-capable KV cache")
    packed_cap = min(
        (c.window - int(getattr(c, "keep", 0) or 0)
         for entry in cache for c in _iter_cache_leaves(entry)
         if _is_packed_mlx(c) and c.window > 0),
        default=None,
    )
    if packed_cap is not None and packed_cap < 1:
        raise ValueError("PackedMLXCache window must exceed keep count for speculative decoding")

    propose = drafter or (lambda hist, y, n: _lookup(hist, n))
    feedback = getattr(drafter, "feedback", None)
    hist = list(prompt)
    y = hist[-1]
    produced = 0
    rounds = drafted = accepted_total = 0
    if stats_out is not None:
        stats_out.update(rounds=0, drafted=0, accepted=0, acceptance=0.0)
    while produced < max_tokens and not stop():
        draft = propose(hist, y, k)
        if packed_cap is not None and len(draft) >= packed_cap:
            draft = draft[: packed_cap - 1]
        rounds += 1
        drafted += len(draft)
        if stats_out is not None:
            stats_out.update(rounds=rounds, drafted=drafted,
                             acceptance=(accepted_total / drafted) if drafted else 0.0)
        n_fed = 1 + len(draft)
        # n_fed >= 2 uses _update_concat on RotatingKVCache so pre-verify arrays are never mutated in place.
        snaps = snapshot_cache_rollback(cache, copy_slot=False) if draft else None
        inp = mx.array([y] + draft)[None]
        logits = model(inp, cache=cache)[0]           # [1 + len(draft), V]
        accepted, out = 0, []
        for j in range(len(draft) + 1):
            lj = logits[j:j + 1]
            ctx = mx.array(hist + out)
            for pr in processors:
                lj = pr(ctx, lj)
            # Match `mlx_lm.generate.generate_step` exactly: plain decoding
            # subtracts the row logsumexp in the model dtype and its greedy
            # sampler argmaxes that. A "more precise" fp32 log-softmax would
            # pick the raw-logit argmax at a near-tie and break token identity
            # with plain decoding (the spec path's lossless contract).
            logp = lj - mx.logsumexp(lj, axis=-1, keepdims=True)
            if j < len(draft):
                d = draft[j]
                t, same = verify_pick(logp, d, sampler)
                if same:
                    out.append(d)
                    accepted += 1
                    continue
                out.append(t)
                break
            out.append(int(sampler(logp).item()) if sampler is not None else int(mx.argmax(logp, axis=-1).item()))
        if feedback is not None:
            feedback(len(draft), accepted)
        accepted_total += accepted
        if stats_out is not None:
            stats_out.update(accepted=accepted_total,
                             acceptance=(accepted_total / drafted) if drafted else 0.0)
        n_keep = len(out)          # y plus the accepted drafts are now cached; the bonus token is fed next round
        if snaps is not None and n_keep < n_fed:
            rollback_cache(cache, snaps, n_fed, n_keep)
        for i, t in enumerate(out):
            hist.append(t)
            produced += 1
            yield t, i < accepted
            if produced >= max_tokens or stop():
                break
        y = out[-1]
        if stats_out is not None:
            stats_out.update(rounds=rounds, drafted=drafted, accepted=accepted_total,
                             acceptance=(accepted_total / drafted) if drafted else 0.0)


def pld_generate(model, cache, prompt: list[int], k: int, sampler, processors, max_tokens: int, stop: Callable[[], bool]):
    """Prompt lookup decoding (Saxena 2023) through `spec_generate`."""
    return spec_generate(model, cache, prompt, k, sampler, processors, max_tokens, stop)
