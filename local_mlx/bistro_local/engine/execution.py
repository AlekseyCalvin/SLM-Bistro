"""Translate execution settings to a kernel's load and generation controls."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from contextvars import ContextVar
import json
from pathlib import Path

from .. import kv_formats, progress


_LOAD_CACHE = ContextVar("bistro_load_cache", default=None)


def torch_load_cache():
    return _LOAD_CACHE.get()


@dataclass
class KVSettings:
    scheme: str = "full"
    bits: int = 0
    group: int = 64
    start: int = 5000
    window: int = 0
    reuse: bool = True
    hot_mb: int = 256
    cold_gb: float = 0
    compression: str = "off"
    device_format: str = "f16"
    device_format_k: str = ""
    device_format_v: str = ""
    format: str = ""
    boundary_layers: int | None = None
    resident_mb: int = 0
    disk: bool = True
    host_offload: bool = False
    resident_tokens: int | None = None
    k_bits: int = 16
    v_bits: int = 16
    auto_start: bool = False   # the automatic format with no chosen start: the plan picks the conversion point
    cache_verdict: dict | None = None  # measured speed/alignment row behind the automatic choice (deck readout)

    @classmethod
    def from_dict(cls, values):
        values = dict(values or {})
        explicit_start = any(k in values and values[k] is not None for k in ("start", "start_token"))
        aliases = {"group_size": "group", "start_token": "start", "rotating_window": "window",
                   "prefix_reuse": "reuse", "cold_tier_gb": "cold_gb"}
        for key, target in aliases.items():
            if key in values:
                values[target] = values[key]
        if not any(key in values for key in ("format", "bits", "device_format", "device_format_k", "device_format_v")):
            values["format"] = "auto"
        if values.get("format"):
            values.setdefault("start", 0)
            values.setdefault("cold_gb", 2.)
        raw = cls(**{k: v for k, v in values.items() if k in cls.__dataclass_fields__ and k != "auto_start"})
        raw.auto_start = str(values.get("format") or "") == "auto" and not explicit_start
        raw.bits = int(raw.bits or 0)
        raw.group = int(raw.group or 64)
        raw.start = max(0, int(raw.start or 0))
        raw.window = max(0, int(raw.window or 0))
        raw.hot_mb = max(0, int(raw.hot_mb or 0))
        raw.cold_gb = max(0., float(raw.cold_gb or 0))
        raw.resident_mb = max(0, int(raw.resident_mb or 0))
        if raw.boundary_layers is not None:
            raw.boundary_layers = max(0, int(raw.boundary_layers))
        if raw.group not in (32, 64, 128):
            raw.group = 64
        from .. import paths
        raw.reuse = bool(raw.reuse and paths.settings().get("kv_prefix_reuse", True))
        if "cold_gb" not in values or (not values.get("format") and values.get("cold_gb") == 0):
            raw.cold_gb = max(0., float(paths.settings().get("kv_cold_gb", 2.)))
        return raw

    def describe(self):
        return dict(asdict(self), fidelity={
            "format": "lossy" if self.k_bits < 16 or self.v_bits < 16 else "as computed",
            "window": "lossy" if self.window else "as computed",
            "reuse": "lossless" if self.reuse else "off",
            "compression": "lossless" if self.compression == "gzip" else "off",
        })


def _prefix_identity(kv):
    return {key: getattr(kv, key) for key in ("format", "group", "start", "boundary_layers", "window",
                                              "device_format_k", "device_format_v")}


def _spec_facts(request):
    """Capabilities the automatic resolver reads from the checkpoint itself (no weights are downloaded)."""
    try:
        from .host import facts
        row = facts(request.repo, getattr(request, "revision", "") or None)
    except Exception:
        return {}
    if not isinstance(row, dict):
        return {}
    return {key: row.get(key) for key in ("mtp", "recurrent_loop_spec", "family", "vocab", "max_context")}


def configure(request, backend):
    """Set kernel controls before loading. The live receipt later records those the route applied."""
    from .. import dual

    kv = KVSettings.from_dict(request.kv)
    spec = request.speculative or {}
    mode = spec.get("mode") or "auto"
    repo = str(spec.get("repo") or spec.get("draft_repo") or "")
    draft_tokens = max(1, min(16, int(spec.get("tokens") or 4)))
    auto = mode == "auto"
    why = {}
    if backend == "remote":
        if mode not in ("off", "auto"):
            why["speculative"] = "The provider owns decoding; local draft policies do not apply."
        if request.adapters:
            why["adapters"] = "Remote API models do not load local adapters."
        if request.compile:
            why["compile"] = "Remote API models do not use local compilation."
        if any(v not in (None, "", "auto", "full", 0, False) for k, v in request.kv.items()
               if k not in ("reuse", "disk", "host_offload")):
            why["kv"] = "The provider owns its attention cache."
        kv.format, kv.scheme, kv.bits = "full", "remote", 0
        kv.k_bits = kv.v_bits = 16
        kv.reuse = kv.disk = kv.host_offload = False
        _LOAD_CACHE.set(kv)
        return kv, dict(mode="off", repo="", tokens=draft_tokens, skip=.5), why
    original_id = kv.format
    fmt = kv_formats.resolve(backend, kv)
    if backend == "torch-cuda" and kv.host_offload:
        fmt = kv_formats.FULL
        kv.disk = False
    if original_id not in ("", "auto", "full", fmt.id):
        why["kv.format"] = f"Using {fmt.label} on this route. Choose an installed cache format in Setup."
    kv.boundary_layers = kv_formats.boundary_count(kv)
    kv.format, kv.k_bits, kv.v_bits = fmt.id, fmt.k_bits, fmt.v_bits
    kv.bits = 0 if fmt.exact or fmt.server_types else fmt.v_bits
    kv.scheme = fmt.codec
    if fmt.codec == "extension":
        kv.group = fmt.group
    if kv.window:
        kv.window = max(8, kv.window)
    if backend == "mlx":
        from ..mlx_engine import MS

        if auto:
            from . import spec_auto
            plan = spec_auto.resolve("mlx", request.repo, getattr(request, "revision", ""), _spec_facts(request),
                                     tokens=draft_tokens, requested_repo=repo)
            mode, repo = plan["mode"], plan["repo"]
            spec = dict(plan)
        # Text caches are built per layer. The VLM worker receives this setting separately.
        MS.kv_bits, MS.kv_group, MS.kv_start = 0, kv.group, kv.start
        MS.max_kv, MS.kv_scheme = kv.window, "uniform"
        MS.kv_key_bits = MS.kv_value_bits = 0
        MS.kv_tiers, MS.hot_mb, MS.cold_gb = kv.reuse, kv.hot_mb, kv.cold_gb
        MS.kv_compression = kv.compression if kv.compression == "gzip" else "off"
        MS.resident_blocks = int(request.offload.get("resident_blocks", -1))
        MS.expert_slots = max(0, int(request.offload.get("expert_slots", 0)))
        MS.prefetch = max(0, min(8, int(request.offload.get("prefetch", 1))))
        MS.draft_repo = repo if mode == "draft model" else ""
        MS.num_draft = draft_tokens
        if not auto and mode not in ("off", "prompt lookup", "draft model", "self · early exit", "mtp"):
            why["speculative"] = "This MLX route supports prompt lookup, a draft model, checkpoint MTP and Dory loop-0 self-speculation."
            mode = "off"
    elif backend in kv_formats.GGUF:
        from bistro.accel import ACCEL

        k, v = fmt.server_types
        kv.device_format, kv.device_format_k, kv.device_format_v = k, k, v
        dual.LL.L.LSET.kv_type = k
        dual.LL.KV_OPTIONS.update(k=k, v=v, reuse=kv.reuse, hot_mb=kv.hot_mb, cold_gb=kv.cold_gb, format=fmt.id,
                                  device=backend.rsplit("-", 1)[-1])
        dual.LL.GPU["layers"] = (0 if backend == "llama.cpp-cpu" else
                                  max(-1, int(request.offload.get("gpu_layers", -1))) if backend == "llama.cpp-cuda" else -1)
        build = dual.LL.choose()
        flags = build["flags"] if build else {}
        if auto:
            from . import spec_auto
            plan = spec_auto.resolve("llama.cpp", request.repo, getattr(request, "revision", ""), _spec_facts(request),
                                     tokens=draft_tokens, build=flags)
            mode, repo = plan["mode"], ""
            spec = dict(plan)
        elif mode == "prompt lookup" and not flags.get("ngram"):
            why["speculative"] = "This llama.cpp build has no n-gram speculative mode."
            mode = "off"
        elif mode == "mtp" and not flags.get("mtp"):
            why["speculative"] = "This llama.cpp build has no checkpoint-MTP speculative mode."
            mode = "off"
        ACCEL.spec_mode = "draft model" if mode == "draft model" and repo else "off"
        ACCEL.spec_repo = repo if ACCEL.spec_mode != "off" else ""
        ACCEL.spec_tokens = draft_tokens if ACCEL.spec_repo else 0
        dual.LL.KV_OPTIONS["mtp"] = draft_tokens if mode == "mtp" else 0
        dual.LL.KV_OPTIONS["ngram"] = ("ngram-simple" if mode == "prompt lookup" else "")
        dual.LL.KV_OPTIONS["spec_tokens"] = draft_tokens if mode == "prompt lookup" else 0
        # adapters are a launch flag on llama.cpp (--lora-scaled), so they are prepared before the server starts
        dual.LL.LORAS[:] = []
        for row in _adapter_rows(request.adapters)[0]:
            try:
                dual.LL.LORAS.append((dual.LL.lora_gguf(row["path"]), row["w"]))
            except Exception as exc:
                why["adapters"] = str(exc)[:300]
        if not auto and mode not in ("off", "draft model", "mtp", "prompt lookup"):
            why["speculative"] = "Choose a compatible GGUF drafter, checkpoint MTP or n-gram mode."
            mode = "off"
        kv.bits, kv.window, kv.disk = 0, 0, False
    else:
        if auto:
            from . import spec_auto
            plan = spec_auto.resolve("torch", request.repo, getattr(request, "revision", ""), _spec_facts(request),
                                     tokens=draft_tokens, requested_repo=repo)
            mode, repo = plan["mode"], plan["repo"]
            spec = dict(plan)
        if not auto and mode not in ("off", "prompt lookup", "draft model", "self · early exit", "self · layer skip", "block drafter", "mtp"):
            why["speculative"] = "This Torch route does not implement that proposal mode."
            mode = "off"
    _LOAD_CACHE.set(kv)
    if request.compile and backend not in ("torch-cpu", "torch-cuda"):
        why["compile"] = "This kernel has no verified whole-model compile route."
    resolved = dict(mode=mode, repo=repo, tokens=draft_tokens, skip=spec.get("skip", .5))
    for key in ("auto", "rung", "best", "candidates", "reason", "guard", "pending", "repo_kind",
                "dflash_repo", "dflash_state"):
        if key in spec:
            resolved[key] = spec[key]
    resolved["auto"] = bool(resolved.get("auto", auto))
    return kv, resolved, why


def _adapter_identity(bundle):
    """Use the applied adapter state, including weights merged into the base."""
    details = getattr(bundle, "_engine_adapter_details", {})
    rows = details.get("rows", [])
    file_stamps = []
    for row in rows:
        root = Path(row["path"]).expanduser()
        if root.is_dir():
            file_stamps.extend((str(f), f.stat().st_mtime_ns, f.stat().st_size)
                               for f in sorted(root.glob("*.safetensors")))
            config = root / "adapter_config.json"
            if config.is_file():
                file_stamps.append((str(config), config.stat().st_mtime_ns, config.stat().st_size))
    return dict(rows=rows, merged=details.get("merged"), method=details.get("method"),
                stamps=file_stamps, legacy=getattr(bundle, "active_adapters", []))


def release_kernel_choice(bundle):
    undo = getattr(bundle, "_engine_kernel_undo", None)
    if undo is not None:
        bundle._engine_kernel_undo = None
        try:
            undo()
        except Exception as exc:
            from ..kernel_chooser import _RestoreFailure

            raise _RestoreFailure("The selected kernel could not be removed") from exc


def _attach_kernel_choice(bundle, kind, kv, speculative, request, cancelled):
    old = getattr(bundle, "_engine_kernel_choice", {})
    release_kernel_choice(bundle)
    policy = getattr(request, "kernel_policy", "builtin")
    choice = {"winner": "builtin", "label": "Built-in", "version": "", "cached": False, "rows": []}
    progress.stage("kernel", detail="Check compatible candidates" if policy == "auto" else "Built-in")
    if policy == "auto":
        if kind != "torch" or getattr(bundle, "runtime", None) != "torch · mps":
            choice["reason"] = "No measured candidates for this local backend."
        elif (speculative["mode"] != "off" or getattr(bundle, "_engine_adapter_paths", [])
              or kv.scheme not in ("full", "affine")
              or kv.window or kv.resident_tokens is not None):
            choice["reason"] = "This setup uses the built-in kernels for its model, cache or generation settings."
        else:
            from ..kernels import metal_candidates
            from ..kernel_chooser import _RestoreFailure

            try:
                measured, undo = metal_candidates.measure(
                    bundle, request, cache=kv.describe(), context=getattr(bundle, "_engine_context", 0) or 0,
                    cancelled=cancelled,
                )
            except _RestoreFailure:
                raise
            except InterruptedError:
                choice["reason"] = "Kernel measurement was cancelled."
            except Exception as exc:
                choice["reason"] = f"Measurement could not run ({type(exc).__name__})."
            else:
                if measured is None:
                    choice["reason"] = "No compatible candidate for the loaded model and precision."
                else:
                    choice = measured
                    bundle._engine_kernel_undo = undo
    bundle._engine_kernel_choice = choice
    progress.stage("kernel", detail=" · ".join(filter(None, (choice["label"], choice.get("reason")))))
    previous = (old.get("winner", "builtin"), old.get("version", ""))
    current = (choice["winner"], choice["version"])
    if previous != current:
        bundle._engine_prefix = None
    if current[0] != "builtin" and getattr(bundle, "_engine_cache_sig", None):
        from ..kv_tiers import signature
        bundle._engine_cache_sig = signature(base=bundle._engine_cache_sig, kernel=current)


def attach(bundle, backend, kv, speculative, why, request, *, cancelled=None):
    from .. import dual, serve

    kind = serve._kind(bundle)
    release_kernel_choice(bundle)
    if kind == "remote":
        kv.scheme, kv.reuse, kv.disk = "remote", False, False
        bundle._engine_kv = kv.describe()
        bundle._engine_speculation = {"mode": "off"}
        bundle._engine_limitations = {}
        bundle._engine_adapter_paths = []
        bundle._engine_adapter_details = {}
        bundle._engine_kernel_choice = {"winner": "builtin", "label": "Remote API", "version": "", "cached": False, "rows": []}
        progress.stage("kernel", detail="Selected by the serving provider")
        return
    _adapters(bundle, kind, request.adapters, why)
    if kind == "mlx":
        from ..kv_tiers import signature
        from ..mlx_engine import KV, MS

        p = Path(bundle.path)
        if kv.auto_start:
            try:
                config = json.loads((p / "config.json").read_text())
            except (OSError, ValueError):
                config = {}
            _adapt_start(kv, config, "mlx", 4 if bundle.dtype_str == "float32" else 2, bundle, request, gpu=True)
        if kv.scheme in ("age", "turbo-fused"):
            kv.reuse, kv.disk = False, False
            why["kv.reuse"] = "This cache format uses transient prompt state."
        if kv.disk:
            from .kv_geometry import layout, model_from_config
            from .kv_store import supports_live_tier
            from .launch_plan import _tokens_that_fit
            from .. import headroom

            try:
                config = json.loads((p / "config.json").read_text())
            except (OSError, ValueError):
                config = {}
            geometry = layout(model_from_config(config), "mlx", 4 if bundle.dtype_str == "float32" else 2, kv)
            if supports_live_tier("mlx", geometry):
                from ..mlx_engine import on_mlx
                from .mlx_cache import install_live_attention
                if on_mlx(install_live_attention, bundle.model):
                    budget = max(0, headroom.room() - 192 * (1 << 20))
                    if kv.resident_mb:
                        budget = min(budget, kv.resident_mb << 20)
                    kv.resident_tokens = _tokens_that_fit(geometry, budget, getattr(bundle, "_engine_context", 0) or 4096)
            kv.disk = kv.resident_tokens is not None
        bundle.model._bistro_kv_settings = kv.describe()
        tensors = sorted((x.name, x.stat().st_mtime_ns, x.stat().st_size) for x in p.glob("*.safetensors"))
        bundle._engine_base_sig = getattr(bundle, "_engine_base_sig", bundle.sig)
        bundle.sig = signature(base=bundle._engine_base_sig, files=tensors,
                               kv=_prefix_identity(kv), adapters=_adapter_identity(bundle))
        KV.codec = kv.compression
        KV.resident_tokens = kv.resident_tokens
        KV.enabled, KV.hot_cap, KV.cold_cap = kv.reuse, kv.hot_mb << 20, int(kv.cold_gb * (1 << 30))
        MS.kv_tiers = kv.reuse
        if speculative["mode"] == "draft model" and kv.bits:
            why["speculative.cache"] = "The separate MLX draft loop uses its own cache."
        from . import spec_auto
        if speculative["mode"] == "dflash":
            from ..mlx_engine import on_mlx

            draft_repo = speculative["dflash_repo"]
            if on_mlx(spec_auto.ensure_dflash, bundle, speculative):
                detail = f"Loaded DFlash draft {draft_repo}"
            elif speculative.get("dflash_error"):
                detail = f"DFlash draft {draft_repo}: {speculative['dflash_error']}"
                why["speculative.dflash"] = detail
            else:
                detail = f"Fetching DFlash draft {draft_repo}"
            progress.stage("draft", detail=detail)
        spec_auto.finalize("mlx", bundle, speculative, why, kv=kv.describe())
        if speculative["mode"] == "draft model" and getattr(bundle, "draft", None) is None:
            # the drafter was not on disk at load; the next turn loads it on the MLX thread and switches then
            speculative["pending"] = speculative.get("repo") or ""
        if speculative["mode"] == "self · early exit" and kv.bits:
            why["speculative.cache"] = "Quantized MLX KV caches run plain decoding without loop-0 speculation."
            speculative["mode"] = "off"
    elif kind == "mlx-vlm":
        # A request for MLX may resolve to the media worker after loading
        # checkpoint metadata. Use its format registry now that the route is known.
        if not kv.auto_start:
            requested = KVSettings.from_dict(request.kv)
            fmt = kv_formats.resolve("mlx-vlm", requested)
            _set_cache_format(kv, fmt, requested.start)
            if requested.format == fmt.id:
                why.pop("kv.format", None)
            elif requested.format not in ("", "auto"):
                why["kv.format"] = f"Using {fmt.label} on this route."
        if speculative["mode"] not in ("off", ""):
            if not speculative.get("auto"):
                why["speculative"] = "This multimodal route does not use the selected draft policy."
            speculative["mode"] = "off"
            speculative["rung"] = "off"
            speculative["reason"] = "Automatic: this multimodal route runs plain decoding."
        if kv.reuse:
            why["kv.reuse"] = "The image and audio prefix store still needs media-aware keys."
        kv.reuse, kv.disk = False, False
        if kv.auto_start or kv.scheme == "kv800":
            source = Path(str(getattr(bundle, "path", "") or bundle.repo_id)) / "config.json"
            if not source.is_file():
                from huggingface_hub import try_to_load_from_cache
                cached = try_to_load_from_cache(bundle.repo_id, "config.json")
                source = Path(cached) if isinstance(cached, str) else source
            try:
                config = json.loads(source.read_text())
            except (OSError, ValueError, TypeError):
                config = {}
            config = config.get("text_config") or config
            if kv.auto_start:
                _adapt_start(kv, config, "mlx-vlm", 2, bundle, request, gpu=True)
            elif kv.window or not kv_formats.kv800_supported(_cache_model(config)):
                _set_cache_format(kv, kv_formats.FULL, 0)
                why["kv.format"] = "KV800 requires the LFM3-1.7B text layout and its own attention windows."
    elif kind == "llama":
        kv.scheme = "server"
    else:
        from .speculation import prepare_torch
        config = getattr(bundle, "config", None) or bundle.model.config
        runtime = getattr(bundle, "runtime", "torch · cpu").replace(" · ", "-").lower()
        if backend == "mlx":
            choice = kv_formats.resolve(runtime, KVSettings.from_dict(request.kv))
            kv.format, kv.scheme, kv.bits = choice.id, choice.codec, 0 if choice.exact else choice.v_bits
            kv.k_bits, kv.v_bits = choice.k_bits, choice.v_bits
        if kv.auto_start and not getattr(config, "is_encoder_decoder", False):
            decoder = config.get_text_config(decoder=True) if hasattr(config, "get_text_config") else config
            _adapt_start(kv, decoder.to_dict(), runtime, next(bundle.model.parameters()).element_size(), bundle,
                         request, gpu=runtime != "torch-cpu")
        if getattr(config, "is_encoder_decoder", False):
            kv.reuse, kv.disk = False, False
            kv.format, kv.scheme, kv.bits = "full", "full", 0
            kv.k_bits = kv.v_bits = 16
        elif kv.disk:
            from .kv_geometry import layout, model_from_config
            from .launch_plan import _tokens_that_fit
            from .. import headroom

            decoder = config.get_text_config(decoder=True) if hasattr(config, "get_text_config") else config
            dtype = next(bundle.model.parameters()).element_size()
            geometry = layout(model_from_config(decoder.to_dict()), runtime, dtype, kv)
            budget = max(0, headroom.room(gpu=runtime != "torch-cpu") - 192 * (1 << 20))
            if kv.resident_mb:
                budget = min(budget, kv.resident_mb << 20)
            from .kv_store import supports_live_tier
            if supports_live_tier(runtime, geometry):
                kv.resident_tokens = _tokens_that_fit(geometry, budget, getattr(bundle, "_engine_context", 0) or 4096)
            else:
                kv.disk = False
        if kv.reuse:
            from ..kv_tiers import signature
            p = Path(str(getattr(bundle, "_library_path", "") or getattr(bundle, "path", "") or ""))
            tensors = sorted((x.name, x.stat().st_mtime_ns, x.stat().st_size) for x in p.glob("*.safetensors")) if p.is_absolute() else []
            bundle._engine_cache_sig = signature(version=1, path=str(p), repo=bundle.repo_id,
                                                revision=request.revision, tensors=tensors, precision=request.precision,
                                                adapters=_adapter_identity(bundle), kv=_prefix_identity(kv))
        if getattr(bundle, "runtime", None) in ("torch · cpu", "torch · cuda"):
            from bistro.accel import ACCEL, ensure_compiled
            ACCEL.compile_mode = "inductor" if request.compile else "off"
            try:
                ensure_compiled(bundle.model)
            except Exception as exc:
                why["compile"] = f"Compile could not be prepared: {type(exc).__name__}."
            finally:
                ACCEL.compile_mode = "off"
        from . import spec_auto as _sa
        _sa.finalize("torch", bundle, speculative, why, kv=kv.describe())
        if speculative["mode"] in ("draft model", "block drafter"):
            prepare_torch(bundle, speculative, why)
            if speculative["mode"] == "off" and speculative.get("auto"):
                reason = why.pop("speculative", "The draft checkpoint could not load.")
                _sa.demote("torch", bundle, speculative, why, reason=reason, kv=kv.describe())
                if speculative["mode"] in ("draft model", "block drafter"):
                    prepare_torch(bundle, speculative, why)
        _sa.apply_torch(speculative)
    if kv.resident_tokens is not None:
        from .kv_store import PAGE_TOKENS
        kv.resident_tokens = max(PAGE_TOKENS, kv.resident_tokens // PAGE_TOKENS * PAGE_TOKENS)
    _attach_kernel_choice(bundle, kind, kv, speculative, request, cancelled)
    bundle._engine_kv = kv.describe()
    if kind == "mlx":
        KV.resident_tokens = kv.resident_tokens
        bundle.model._bistro_kv_settings = bundle._engine_kv
    bundle._engine_speculation = speculative
    bundle._engine_limitations = why
    if why:
        progress.activity("warning", "Adjusted execution settings for this route", settings=why)


def _cache_model(config):
    from .kv_geometry import model_from_config
    return model_from_config(config)


def _set_cache_format(kv, fmt, start):
    kv.format, kv.scheme = fmt.id, fmt.codec
    kv.k_bits, kv.v_bits = fmt.k_bits, fmt.v_bits
    kv.group = fmt.group or kv.group
    kv.bits = 0 if fmt.exact else fmt.v_bits
    kv.start = start
    kv.boundary_layers = kv_formats.boundary_count(kv)


def _adapt_start(kv, config, runtime, dtype, bundle, request, gpu):
    from .launch_plan import adaptive_start, auto_cache
    from .. import headroom

    # room() reports capacity beside this already-resident model.
    budget = max(0, headroom.room(gpu=gpu) - 192 * (1 << 20))
    if kv.resident_mb:
        budget = min(budget, kv.resident_mb << 20)
    context = getattr(bundle, "_engine_context", 0) or 4096
    model = _cache_model(config)
    measured_repo = "" if _adapter_rows(request.adapters)[0] else getattr(bundle, "repo_id", "")
    choice = auto_cache(model, runtime, dtype, kv, budget, context,
                        repo=measured_repo, revision=request.revision, precision=request.precision)
    if choice is not None:
        fmt, start, verdict = choice
        _set_cache_format(kv, fmt, start)
        kv.cache_verdict = dict(verdict, format=fmt.id, start=start if not fmt.exact else None)
    else:
        kv.start = adaptive_start(model, runtime, dtype, kv, budget, context)


def _adapter_rows(requested):
    """(rows of {path, w}, method, merge) from the load request's adapters field."""
    method = "linear"
    if isinstance(requested, dict):
        merge = bool(requested.get("merge"))
        method = str(requested.get("method") or method)
        requested = ([requested] if "path" in requested or "repo" in requested else
                     [requested[k] for k in sorted(requested) if isinstance(requested[k], dict)])
    else:
        merge = any(isinstance(item, dict) and item.get("merge") for item in requested or [])
    rows = [item if isinstance(item, dict) else {"path": item} for item in requested or []]
    rows = [dict(path=str(item.get("path") or item.get("repo") or "").strip(),
                 w=float(item.get("weight", item.get("w", 1)))) for item in rows]
    return [row for row in rows if row["path"]], method, merge


def _adapters(bundle, kind, requested, why):
    bundle._engine_adapter_paths = []
    bundle._engine_adapter_details = {}
    if kind == "llama":
        from .. import llama_local
        if llama_local.LORAS:
            bundle._engine_adapter_paths = [p for p, _ in llama_local.LORAS]
            bundle._engine_adapter_details = dict(merged=False, method="llama.cpp --lora-scaled",
                                                  rows=[dict(path=p, w=w) for p, w in llama_local.LORAS])
            progress.activity("adapters", f"Applied {len(llama_local.LORAS)} LoRA adapter(s) in llama.cpp", done=True)
        return
    method = "linear"
    if isinstance(requested, dict):
        merge = bool(requested.get("merge"))
        method = str(requested.get("method") or method)
        requested = ([requested] if "path" in requested or "repo" in requested else
                     [requested[k] for k in sorted(requested) if isinstance(requested[k], dict)])
    else:
        merge = any(isinstance(item, dict) and item.get("merge") for item in requested)
    rows = [item if isinstance(item, dict) else {"path": item} for item in requested]
    rows = [dict(path=str(item.get("path") or item.get("repo") or "").strip(),
                 w=float(item.get("weight", item.get("w", 1)))) for item in rows]
    rows = [row for row in rows if row["path"]]
    if not rows:
        return
    if kind == "mlx" and bundle.offload is not None:
        why["adapters"] = "Load the MLX weights in memory before attaching an adapter."
        return
    if kind not in ("mlx", "torch"):
        why["adapters"] = "Choose a Torch or MLX text model for these adapters."
        return

    from .. import adapters, imports, library

    leases = []
    try:
        for row in rows:
            if not imports.looks_local(row["path"]) and "::" not in row["path"]:
                lease = library.Lease(row["path"], kind="adapter")
                leases.append((lease, row))
                row["path"] = str(lease.prepare())
        if kind == "mlx":
            from ..mlx_engine import on_mlx
            model, receipt = on_mlx(adapters.attach, bundle.model, "mlx", rows, method=method, merge=merge)
        else:
            model, receipt = adapters.attach(bundle.model, bundle.runtime, rows, method=method, merge=merge)
        bundle.model = model
        for lease, row in leases:
            row["path"] = str(lease.success())
        attached = [row["path"] for row in rows]
        if kind == "mlx":
            bundle.active_adapters = attached
        bundle._engine_adapter_paths = [] if receipt["merged"] else attached
        bundle._engine_adapter_details = dict(receipt, rows=rows)
        progress.activity("adapters", f"Applied {len(rows)} adapter(s)", done=True)
    except Exception:
        for lease, _ in leases:
            lease.fail()
        raise
