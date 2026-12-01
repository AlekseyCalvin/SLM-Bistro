"""Engine functions the page calls through bistro_local.rpc (worker side)."""
from __future__ import annotations

import fcntl
import os
import time

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .. import progress
from ..rpc import RpcError, rpc


@rpc("engine.ping")
def ping(echo: str = "", count: int = 0, ctx=None):
    """Round-trip check: yields `count` ticks, then returns the worker's pid and what is loaded."""
    for i in range(int(count or 0)):
        if ctx is not None and ctx.cancelled.is_set():
            break
        yield {"tick": i}
        time.sleep(0.05)
    from ..dual import DUAL
    cur = DUAL.current
    return {"pid": os.getpid(), "echo": echo, "loaded": getattr(cur, "repo_id", "") if cur is not None else ""}


@dataclass
class LoadSpec:
    repo: str
    backend: str = "auto"
    precision: str | dict = "keep"
    context: int | None = None
    kv: dict = field(default_factory=dict)
    attention: str = "auto"
    compile: bool = False
    speculative: dict = field(default_factory=dict)
    adapters: list = field(default_factory=list)
    offload: dict = field(default_factory=dict)
    trust_remote_code: bool = True
    revision: str = ""
    gguf_file: str = ""
    kernel_policy: str = "builtin"
    cuda_graphs: str = "auto"
    max_batch: int = 8


@contextmanager
def _load_lock():
    # flock belongs to the file descriptor, including when a load raises.
    path = Path("/tmp/bistro-gpu.lock")
    if path.is_dir():   # an older build's training lease at this path; it is freed when that job ends
        progress.stage("wait", detail="The accelerator is held by a training or merge job; the load starts when it ends")
        while path.is_dir():
            time.sleep(2)
    with open(path, "a", encoding="utf-8") as fd:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            progress.stage("wait", detail="The accelerator is busy with another job (training, merging or a GPU test); the load starts when it ends")
            fcntl.flock(fd, fcntl.LOCK_EX)
        yield


def _receipt(bundle, spec):
    from .. import serve, workspace
    from .generate import context_window
    from .host import facts, short_name

    kind = serve._kind(bundle)
    backend = workspace.runtime_label(bundle).replace(" · ", "-").lower() if kind == "torch" else kind
    if kind == "llama":
        backend = "llama.cpp"
    artifact = getattr(bundle, "_engine_artifact", "")
    dtype = getattr(bundle, "dtype_str", "") or ""
    quantization = getattr(bundle, "quant_mode", "") or "none"
    if kind == "llama":
        quantization = serve.LL.LLAMA.quant or "none"
    precision = quantization if quantization != "none" else dtype
    source = artifact or str(getattr(bundle, "path", "") or getattr(bundle, "_library_path", "") or bundle.repo_id)
    metadata = facts(source) if Path(source).exists() else {}
    quant = metadata.get("quantized")
    if artifact and quantization != "none":
        from .precision import canonical
        precision = canonical(spec.precision)
    name = Path(artifact).name if artifact else short_name(spec.repo, quant)
    weight_bytes = (getattr(bundle, "weight_bytes", None) or getattr(bundle, "info", {}).get("weight_bytes")
                    or sum(p["bytes"] for p in metadata.get("parts", [])) or None)
    execution = dict(device=workspace.runtime_label(bundle) or backend, attention=getattr(getattr(bundle, "config", None), "_attn_implementation", None),
                     compile=getattr(getattr(bundle, "model", None), "_bistro_compiled", "off"),
                     kernel_choice=getattr(bundle, "_engine_kernel_choice", {}),
                     attention_measurement=getattr(getattr(bundle, "model", None), "_bistro_attention_perf", None),
                     speculative=getattr(bundle, "_engine_speculation", {}),
                     adapters=getattr(bundle, "_engine_adapter_paths", []),
                     adapter_details=getattr(bundle, "_engine_adapter_details", {}),
                     unavailable=getattr(bundle, "_engine_limitations", {}))
    effective = dict(asdict(spec), backend=backend, precision=precision, dtype=dtype, quantization=quantization, context=context_window() or None,
                     kv=getattr(bundle, "_engine_kv", {}), attention=execution["attention"],
                     compile=execution["compile"], speculative=execution["speculative"],
                     adapters=execution["adapters"])
    kernel_bytes = int(execution["kernel_choice"].get("resident_bytes") or 0)
    return dict(loaded=True, effective=effective, repo=spec.repo, name=name, backend=backend, path=source,
                precision=precision, dtype=dtype, quantization=quantization, context=context_window() or None, kv=getattr(bundle, "_engine_kv", {}),
                memory={"weight_bytes": weight_bytes, "kernel_resident_bytes": kernel_bytes},
                spec=asdict(spec), execution=execution)


def _load_model(settings, cancelled=None):
    from .. import dual, kv_formats, library, serve
    from . import history, state
    from .execution import _LOAD_CACHE, attach, configure
    from .precision import TORCH_QUANTS, canonical, normalize_precision

    if settings.kernel_policy not in ("builtin", "auto"):
        raise RpcError("Unknown kernel policy", "Choose Built-in or Measure kernels in Setup.")
    if settings.backend.startswith("remote:"):
        from . import remote_runtime
        # Remote GPU loads do not touch the local Mac Metal GPU; only serve.LOCK is needed.
        with serve.LOCK:
            progress.stage("setup", detail="Connect to the selected compute session")
            current = dual.DUAL.remote_inference
            if current and current.receipt["spec"] == asdict(settings):
                return state.read()
            if current and current.receipt["backend"] == settings.backend:
                # Reuse the worker and its leased machine for a model change.
                try:
                    bundle = remote_runtime.load(settings, cancelled, transport=current.transport)
                except BaseException:
                    dual.DUAL.remote_inference = None
                    state.write(dict(loaded=False))
                    raise
            else:
                dual.DUAL.unload_all()
                state.write(dict(loaded=False))
                bundle = remote_runtime.load(settings, cancelled)
            dual.DUAL.remote_inference = bundle
            return state.write(bundle.receipt)
    if dual.DUAL.remote_inference is not None:
        with serve.LOCK:
            dual.DUAL.unload_all()
            state.write(dict(loaded=False))
    from .. import openrouter_free
    remote_api = openrouter_free.parse_remote(settings.repo) is not None
    if settings.backend == "remote" and not remote_api:
        raise RpcError("Provider API is only available for remote model ids", "Choose an OpenRouter, OpenAI, Anthropic or Ollama model.")
    modes = {"auto": dual.DEFAULT_MODE, "mlx": dual.MLX_ONLY, "torch-mps": dual.TORCH_MPS,
             "torch-cuda": dual.TORCH_CUDA, "torch-cpu": dual.TORCH_CPU,
             **dict.fromkeys(kv_formats.GGUF, dual.LLAMA_MODE)}
    if not remote_api and settings.backend not in modes:
        raise RpcError("Unknown execution backend", "Choose a backend from Model.")
    if settings.backend in ("torch-mps", "torch-cuda") and modes[settings.backend] != dual.GPU_MODE:
        raise RpcError(f"{settings.backend} is not installed here", "Choose an installed backend.")
    if settings.backend == "mlx" and not dual.HAS_MLX:
        raise RpcError("MLX is not installed here", "Choose an installed backend.")
    if not settings.repo.strip():
        raise RpcError("Choose a model before loading", "Select a model from the Menu.")
    precision = canonical(settings.precision)
    effective = "remote" if remote_api else settings.backend
    mode = modes[effective] if not remote_api else dual.DEFAULT_MODE
    if effective == "auto":
        if settings.gguf_file or settings.repo.lower().endswith(".gguf") or (
                precision not in TORCH_QUANTS and dual.LL.choose() and dual.LL.wants(settings.repo, "", None)):
            effective, mode = "llama.cpp", modes["llama.cpp"]
        elif precision in TORCH_QUANTS:
            effective, mode = "torch-cpu", modes["torch-cpu"]
        else:
            effective = "mlx" if dual.HAS_MLX else dual.GPU_MODE.replace(" · ", "-").lower()
    dtype, quant, unavailable = normalize_precision(precision, "llama.cpp" if effective in kv_formats.GGUF else effective)
    attention = settings.attention if effective.startswith("torch") and settings.attention in (
        "auto", "sdpa", "eager", "bistro", "flash_attention_2", "flash_attention_3") else "auto"
    pending = {}
    if not settings.trust_remote_code:
        raise RpcError("The legacy loader requires repository code access", "Choose a trusted checkpoint or enable repository code.")
    if unavailable:
        pending["precision"] = unavailable
    if attention != settings.attention:
        pending["attention"] = "This backend selects its own attention kernel."
    if pending:
        progress.activity("warning", "Some load settings are unavailable", settings=pending)
    with serve.LOCK, _load_lock():
        old_bundle = id(dual.DUAL.current)
        live = state.read()
        if getattr(dual.DUAL.current, "_engine_spec", None) == asdict(settings) and live["loaded"]:
            history.remember(settings.repo, asdict(settings), live["path"])
            return live
        load_cache = _LOAD_CACHE.set(None)
        try:
            progress.stage("resolve", detail=settings.repo)
            kv, speculative, limitations = configure(settings, effective)
            limitations.update(pending)
            launch = None
            if effective in kv_formats.GGUF:
                from .launch_plan import plan
                launch = plan(settings.repo, asdict(settings) | {"backend": effective})
                dual.LL.L.LSET.ctx = launch["kv"]["policy"]["startup_tokens"]
                chosen = kv_formats.get(launch["kv"]["policy"].get("format") or "")
                if (chosen and chosen.server_types and chosen.id != kv.format
                        and str((settings.kv or {}).get("format") or "auto") == "auto"):
                    # Automatic on llama.cpp: the plan picked the cache type from the room beside the weights.
                    k, v = chosen.server_types
                    kv.format, kv.k_bits, kv.v_bits = chosen.id, chosen.k_bits, chosen.v_bits
                    kv.device_format, kv.device_format_k, kv.device_format_v = k, k, v
                    dual.LL.L.LSET.kv_type = k
                    dual.LL.KV_OPTIONS.update(k=k, v=v, format=chosen.id)
            with library.inference_request(settings):
                old = getattr(dual.DUAL.current, "_engine_spec", {}) or {}
                def has_adapters(entries):
                    if isinstance(entries, dict):
                        entries = [entry for entry in entries.values() if isinstance(entry, dict)]
                    return any(entry.get("path") or entry.get("repo") if isinstance(entry, dict) else entry
                               for entry in entries or [])

                bundle = dual.DUAL.load(model_choice="", custom_repo=settings.repo, dtype_choice=dtype,
                                        quant_choice=quant, load_mode=mode, attn_impl=attention,
                                        trust_remote_code=settings.trust_remote_code, gguf_file=settings.gguf_file,
                                        force_reload=has_adapters(settings.adapters) or has_adapters(old.get("adapters")))
            from .settings import model_context
            model_limit = model_context(getattr(bundle, "config", None)) or getattr(bundle, "max_context_length", None)
            if launch:
                bundle._engine_context = launch["context"]
                bundle._engine_server_context = max(dual.LL.L.LSET.ctx, launch["memory_safe_context"] or 0)
            elif model_limit:
                bundle._engine_context = min(model_limit, max(1, int(settings.context))) if settings.context else model_limit
            progress.stage("execution", detail="Apply cache, adapter and decoding settings")
            attach(bundle, effective, kv, speculative, limitations, settings, cancelled=cancelled)
            bundle._engine_spec = asdict(settings)
            receipt = state.write(_receipt(bundle, settings))
            history.remember(settings.repo, asdict(settings), receipt["path"])
            return receipt
        except Exception as exc:
            from ..kernel_chooser import _RestoreFailure

            if isinstance(exc, _RestoreFailure):
                dual.DUAL.unload_all()
                state.write(dict(loaded=False))
            elif dual.DUAL.current is None or id(dual.DUAL.current) != old_bundle:
                state.write(dict(loaded=False))
            raise
        finally:
            _LOAD_CACHE.reset(load_cache)


@rpc("engine.load", exclusive=True)
def load(spec, ctx=None):
    """Load one model and return the observed runtime state."""
    spec = dict(spec)
    parts = spec.pop("precision_plan", {})
    if spec.get("precision") == "custom":
        spec["precision"] = parts
    settings = LoadSpec(**spec)
    yield {"stage": "resolve", "repo": settings.repo}
    try:
        with progress.model_load(settings.repo, settings.backend):
            result = _load_model(settings, ctx.cancelled if ctx is not None else None)
            quant = result.get("quantization")
            ex = result.get("execution") or {}
            extra = []
            if result.get("remote"):
                if ex.get("engine") == "vllm":
                    extra.append("vLLM")
                if ex.get("attention") and ex["attention"] != "auto":
                    extra.append(ex["attention"])
                if ex.get("kv_cache_dtype") and ex["kv_cache_dtype"] != "auto":
                    extra.append(f"KV {ex['kv_cache_dtype']}")
                sp = ex.get("speculative") or {}
                if sp.get("method"):
                    extra.append(f"spec {sp['method']}({sp.get('tokens', '')})")
                if ex.get("cuda_graph") and ex["cuda_graph"] != "NONE":
                    extra.append(f"graphs {ex['cuda_graph']}")
                elif ex.get("cuda_graph") == "NONE":
                    extra.append("eager")
            summary = " · ".join(filter(None, (
                result.get("name") or result["repo"],
                (result.get("remote") or {}).get("label") or result.get("backend"),
                result.get("dtype"), quant if quant and quant != "none" else "", *extra)))
            progress.stage("ready", detail=summary, runtime=result.get("backend") or settings.backend, status="done")
            progress.flush()
    except RpcError:
        raise
    except Exception as exc:
        detail = progress.current().get("error") or {}
        raise RpcError(str(exc) or type(exc).__name__, detail.get("action", "")) from exc
    yield {"stage": "ready", "repo": result["repo"]}
    return result


@rpc("engine.unload", exclusive=True)
def unload(ctx=None):
    """Release the live model, its caches and any inference subprocess."""
    from .. import dual, serve
    from . import state
    from .execution import release_kernel_choice

    yield {"stage": "unload"}
    with serve.LOCK:
        try:
            release_kernel_choice(dual.DUAL.current)
        finally:
            dual.DUAL.unload_all()
            state.write(dict(loaded=False))
    progress.activity("unload", "Model unloaded", done=True)
    return state.read()


@rpc("engine.publish")
def publish(path, repo_id, private=True, ctx=None):
    """Upload a local checkpoint folder to the requested Hub repository."""
    from huggingface_hub import CommitOperationAdd, HfApi
    from huggingface_hub.utils import validate_repo_id

    from .. import library
    from . import state

    live = state.read()
    if live["loaded"] and path == live["repo"]:
        path = live["path"]
    folder = Path(path).expanduser()
    if not folder.exists():
        folder = library.locate(path) or folder
    folder = folder.resolve()
    if not folder.is_dir() or not (folder / "config.json").is_file():
        raise RpcError("Choose a local checkpoint folder", "Select a saved model from the library.")
    files = sorted(p for p in folder.rglob("*") if p.is_file() and
                   not any(part.startswith(".") for part in p.relative_to(folder).parts))
    if not any(p.suffix in (".safetensors", ".gguf") for p in files):
        raise RpcError("No saved model weights found", "Choose a complete checkpoint.")
    api = HfApi()
    if not api.token:
        from huggingface_hub import get_token
        if not get_token():
            raise RpcError("Sign in to Hugging Face to publish", "Sign in from the masthead.")
    if "/" not in repo_id:
        repo_id = f"{api.whoami()['name']}/{repo_id}"
    validate_repo_id(repo_id)
    byte_total = sum(p.stat().st_size for p in files)
    yield progress.activity("publish.start", "Preparing upload", repo=repo_id, total=byte_total, completed=0)
    api.create_repo(repo_id, private=private, exist_ok=True)
    operations = [CommitOperationAdd(path_in_repo=p.relative_to(folder).as_posix(), path_or_fileobj=p) for p in files]
    staged_bytes = 0
    for op in operations:
        if ctx is not None and ctx.cancelled.is_set():
            return
        yield progress.activity("publish.upload", f"Staging {op.path_in_repo}", repo=repo_id,
                                file=op.path_in_repo, completed=staged_bytes, total=byte_total, unit="bytes")
        api.preupload_lfs_files(repo_id, [op])
        if op._is_uploaded:
            staged_bytes += op.upload_info.size
    yield progress.activity("publish.commit", "Committing checkpoint", repo=repo_id,
                            completed=staged_bytes, total=byte_total, unit="bytes")
    commit = api.create_commit(repo_id, operations=operations, commit_message="Publish Bistro checkpoint")
    yield progress.activity("publish.done", "Checkpoint published", repo=repo_id, completed=byte_total,
                            total=byte_total, unit="bytes", done=True)
    return {"repo_id": repo_id, "url": commit.commit_url}


@rpc("engine.remote_disconnect")
def remote_disconnect(session_id):
    """Stop the exact Compute allocation, including a generation in progress."""
    from .. import compute_remote, dual
    from . import state

    live = dual.DUAL.remote_inference
    if live is not None and live.transport.sid == session_id:
        live.transport.disconnect()
        if dual.DUAL.remote_inference is live:
            dual.DUAL.remote_inference = None
            state.write(dict(loaded=False))
        return compute_remote.snapshot()
    return compute_remote.stop(session_id)
