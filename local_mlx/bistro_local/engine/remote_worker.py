"""Single-model engine worker for a provisioned Compute session.

Request and event files keep a turn alive across network disconnects.
A cancellation marker reaches the worker.
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import json
import os
import sys
import tarfile
import threading
import time
import traceback


_CHOOSER_UNDO = None
_CACHE_ENV = None
_VLLM = None
_LOADED_REPO = ""


def _close_vllm():
    global _VLLM, _LOADED_REPO
    if _VLLM is not None:
        process, _VLLM = _VLLM, None
        process.close()
    _LOADED_REPO = ""


def _load_vllm(spec, study, out, cancel):
    global _VLLM
    from .. import dual, paths
    from . import vllm_remote

    kv800 = spec.kv.get("format") == vllm_remote.KV800_FORMAT
    if not vllm_remote.eligible(spec):
        if kv800:
            raise ValueError("LFM3 KV800 runs through vLLM, and this load routes to Transformers "
                             "(vLLM takes at most one positive-weight adapter, no offload, built-in kernels)")
        return None, None
    dual.DUAL.unload_all()
    process = vllm_remote.Process(paths.SETTINGS_DIR.parent)
    try:
        for event, value in process.request("load", {"spec": asdict(spec), "study": study}, cancel):
            if event == "end":
                process.cache_key = value["execution"]["vllm"]["triton_cache"]["key"]
                _VLLM = process
                return value, None
            _write(out, event, value)
    except vllm_remote.Unsupported as exc:
        if study or kv800:
            raise
        _write(out, "activity", {"text": str(exc) + ". Using Transformers.", "stage": "setup"})
        return None, str(exc)
    finally:
        if _VLLM is not process:
            process.close()
    raise RuntimeError("The vLLM frontend closed without a load receipt")


def _write(file, event, value):
    file.write(json.dumps({"event": event, "value": value}, ensure_ascii=False) + "\n")
    file.flush()


def _release_chooser():
    global _CHOOSER_UNDO
    if _CHOOSER_UNDO is not None:
        try:
            _CHOOSER_UNDO()
        except Exception:
            pass
        _CHOOSER_UNDO = None


def _run_cuda_chooser(spec, receipt, install_seconds, emit, *, repeats=3, max_new_tokens=20):
    global _CHOOSER_UNDO
    import torch
    from .. import dual, paths
    from ..cuda_candidates import activate, build_cuda_candidates, build_cuda_model_key, build_plain_case, choose, cuda_environment
    from ..perf import machine as perf_machine, workload as perf_workload
    from ..perf.measurement import Measurement

    bundle = dual.DUAL.current
    model = getattr(bundle, "model", None) if bundle is not None else None
    if model is None or getattr(bundle, "offload", None) is not None:
        return None
    env = cuda_environment(model)
    if not env["device"].startswith("cuda"):
        return None
    tok = getattr(bundle, "tokenizer", None)
    prompt = "Explain why the sky is blue in three sentences."
    if tok is not None and hasattr(tok, "encode"):
        try:
            if getattr(tok, "chat_template", None):
                text = tok.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                ids = tok(text, return_tensors="pt").input_ids
            else:
                ids = tok(prompt, return_tensors="pt").input_ids
        except Exception:
            ids = None
    else:
        ids = None
    if ids is None or ids.numel() == 0:
        ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)

    emit("Tuning CUDA kernels for checkpoint benchmarks")
    dtype_name = getattr(bundle, "dtype_str", None) or "bfloat16"
    setup_timings = {"hub_kernels": (("install", round(install_seconds, 4)),),
                     "hub_activation_silu_mul": (("install", round(install_seconds, 4)),),
                     "helion_triton": (("install", round(install_seconds, 4)),)} if install_seconds > 0 else None
    key = build_cuda_model_key(
        model,
        repo=spec.repo,
        revision=str(receipt.get("revision") or ""),
        dtype=dtype_name,
        cache_mode="dynamic",
    )
    arms = build_cuda_candidates(
        model,
        cache_len=max(1024, int(receipt.get("context") or 1024)),
        include_compile=False,
        include_helion=False,
        setup_timings=setup_timings,
    )
    if not arms:
        return {"winner": "builtin", "label": "Built-in", "version": "", "cached": False, "rows": [], "env": env}
    facts = (
        perf_machine.probe("cuda", paths.SETTINGS_DIR, cache_dir=paths.SETTINGS_DIR / "machine-facts")
        if torch.cuda.is_available()
        else perf_machine.load("cuda", paths.SETTINGS_DIR, paths.SETTINGS_DIR / "machine-facts")
    )
    work = None
    try:
        model_stats = perf_workload.torch_checkpoint(model, receipt.get("effective") or {}, "cuda", dtype_name)
        n_prompt = int(ids.shape[-1])
        work = [
            perf_workload.checkpoint(*model_stats, phase="prefill", tokens=n_prompt, context=0,
                                     precision=dtype_name, output_rows=1, syncs=1, sync_kind="device_fence"),
            perf_workload.checkpoint(*model_stats, phase="decode", tokens=max(1, int(max_new_tokens) - 1), context=n_prompt,
                                     precision=dtype_name, syncs=1, sync_kind="device_fence"),
        ]
    except Exception:
        work = None
    case = build_plain_case(ids, max_new_tokens=max_new_tokens, workload=work)
    choice = choose(
        model,
        key,
        arms,
        [case],
        cache_dir=paths.SETTINGS_DIR / "kernel-chooser",
        repeats=repeats,
        machine=facts,
        measurement=Measurement(budget_s=120.0),
    )
    _CHOOSER_UNDO = activate(model, choice, arms)
    return {**choice, "install_seconds": round(install_seconds, 4), "env": env}


def _configure_compile_cache(spec, transfer_key):
    from .. import paths
    from . import compile_cache as cache

    global _CACHE_ENV
    if _CACHE_ENV is None:
        _CACHE_ENV = {name: os.environ.get(name) for name in cache.ENV.values()}
    for name, value in _CACHE_ENV.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
    if not getattr(spec, "compile", False) or spec.backend != "torch-cuda":
        return None
    key = cache.chat_key(spec.repo, spec.revision, spec.precision, spec.attention)
    if key is None:
        return None
    root = cache.worker_root(paths.SETTINGS_DIR) / key
    source = paths.SETTINGS_DIR.parent / f"compile-in-{key}.tgz"
    carried = False
    if transfer_key == key and source.is_file():
        try:
            if not root.exists():
                carried = cache.restore(source, root, key)
        except (OSError, ValueError, tarfile.TarError):
            # A failed optional import leaves the worker free to compile normally.
            pass
        finally:
            source.unlink(missing_ok=True)
    for part, name in cache.ENV.items():
        os.environ[name] = str(root / part)
    return {"key": key, "carried": carried}


def _arm_chat_compile(bundle, spec, receipt, cache_info):
    from .. import paths
    from . import chat_compile, compile_cache

    execution = receipt["execution"]
    existing = getattr(bundle, "_chat_compile", None)
    if existing is not None and cache_info and existing.key == cache_info["key"]:
        return existing.snapshot()
    if not cache_info or not chat_compile.eligible(bundle, receipt.get("kv") or {}, execution):
        # Keep the compiled forward: the first chat compiles before its first token, as before.
        return {"status": "foreground",
                "reason": "Background Compile covers dense text models with a full resident cache."}
    key = cache_info["key"]
    root = compile_cache.worker_root(paths.SETTINGS_DIR) / key
    verdict = compile_cache.read_verdict(root, key)
    dtype = str(next(bundle.model.parameters()).dtype).removeprefix("torch.")
    effective = {"dtype": dtype, "attention": execution.get("attention")}
    if verdict and verdict.get("effective") != effective:
        verdict = None
    if verdict is None and compile_cache.measured_chat(spec.repo, spec.revision, **effective):
        verdict = compile_cache.write_verdict(root, key, {"profile": "alignment", "aligned": True,
                                                        "source": "K3 L4 chat layout and K4 alignment receipts",
                                                        "effective": effective})
    bundle._chat_compile = job = chat_compile.ChatCompile(bundle, key, root, verdict, effective)
    return job.snapshot()


def _measure_cuda_compile(receipt, cache_info, emit, cancel):
    from .. import dual, paths
    from ..cuda_candidates import measure_loaded_compile
    from . import compile_cache as cache
    from .prompt import render

    bundle = dual.DUAL.current
    model, tok = bundle.model, bundle.tokenizer
    kv = receipt.get("kv") or {}
    speculative = receipt["execution"].get("speculative") or {}
    unavailable = {"status": "unavailable", "reason": "Compile timing uses ordinary decode with a full resident cache."}
    if (tok is None or getattr(bundle, "offload", None) is not None or kv.get("scheme") != "full"
            or kv.get("window") or kv.get("host_offload") or kv.get("resident_tokens") is not None
            or speculative.get("mode", "off") != "off" or getattr(bundle.config, "is_encoder_decoder", False)):
        return unavailable
    prompt, _, _ = render(tok, [{"role": "user", "content": "Explain why the sky is blue in three sentences."}],
                          template_kwargs={"enable_thinking": False})
    ids = tok(prompt, return_tensors="pt").input_ids
    context = receipt.get("context")
    tokens = min(128, context - ids.shape[-1]) if context else 128
    if tokens < 2:
        return {"status": "unavailable", "reason": "The context is too short for a prefill and a decode measurement."}
    last = getattr(bundle, "_engine_compile_measurement", None)
    if last is not None and last[0] is model.forward and last[1]["new_tokens"] == tokens:
        return last[1]

    emit("Measuring the first compiled request and steady decode")
    # The profile and subsequent generation share the same real file caches
    # and lazy compiler state. No reset is needed.
    root = cache.worker_root(paths.SETTINGS_DIR) / cache_info["key"] if cache_info else None
    initial = cache.allocated_bytes(root) if root is not None else None
    measured = measure_loaded_compile(model, ids, max_new_tokens=tokens, cancelled=cancel.is_set)
    measured.update(first_request_kind=("unknown" if initial is None else "warm" if initial else "cold"),
                    cache_allocated_bytes=initial)
    if root is not None:
        measured.update(cache_key=cache_info["key"], cache_carried=cache_info["carried"],
                        cache_result_allocated_bytes=cache.allocated_bytes(root))
    bundle._engine_compile_measurement = (model.forward, measured)
    return measured


def _request(row, out, cancel):
    global _LOADED_REPO
    name, payload = row["name"], row["payload"]
    if name == "load":
        from ..remote_env import inference_requirements, install
        from .rpc import LoadSpec, _load_model
        from .. import dual, progress

        prev_repo = _LOADED_REPO or getattr(dual.DUAL.current, "repo_id", "")
        if prev_repo:
            _write(out, "activity", {"text": f"Replacing previously loaded model {prev_repo} on this Compute machine"})
        _release_chooser()
        _close_vllm()
        scheme = payload.pop("_checkpoint_scheme", "")
        override = payload.pop("_cuda_chooser", None)
        policy = str(payload.get("kernel_policy") or "builtin").strip().lower()
        run_chooser = (policy == "auto") if override is None else bool(override)
        chooser_repeats = int(payload.pop("_cuda_chooser_repeats", 3))
        chooser_tokens = int(payload.pop("_cuda_chooser_tokens", 20))
        compile_import = payload.pop("_compile_cache_import", None)
        study = payload.pop("_vllm_study", None)
        req_payload = {**payload, **({"_cuda_chooser": True} if override else {})}
        spec = LoadSpec(**payload)
        vllm_fallback = None
        if not run_chooser and not (study or {}).get("transformers"):
            receipt, vllm_fallback = _load_vllm(spec, study, out, cancel)
            if receipt is not None:
                _LOADED_REPO = spec.repo
                _write(out, "end", receipt)
                return
        t_setup = time.perf_counter()
        install(inference_requirements(req_payload, scheme), report=lambda text: _write(
            out, "activity", {"text": text, "stage": "setup"}))
        install_seconds = time.perf_counter() - t_setup
        if payload["backend"].startswith("llama.cpp"):
            _ensure_llama(payload["backend"] == "llama.cpp-cuda")
        _write(out, "stage", {"stage": "load"})
        previous = dual.DUAL.current
        if (old := getattr(previous, "_chat_compile", None)) is not None and getattr(previous, "_engine_spec", None) != asdict(spec):
            old.close()
            del previous._chat_compile
        cache_info = _configure_compile_cache(spec, compile_import)
        last_stage, last_update = None, 0.0

        def send_progress(snapshot):
            nonlocal last_stage, last_update
            key = snapshot.get("stage"), snapshot.get("status")
            now = time.monotonic()
            if key != last_stage or now - last_update >= .2 or (
                snapshot.get("total") and snapshot["total"] == snapshot.get("completed")
            ):
                _write(out, "load_progress", snapshot)
                last_stage, last_update = key, now

        with progress.model_load(spec.repo, spec.backend, observer=send_progress):
            receipt = _load_model(spec, cancel)
            if vllm_fallback and receipt and receipt.get("loaded"):
                receipt["execution"]["vllm_fallback"] = vllm_fallback
            if isinstance(receipt, dict) and receipt.get("loaded") and spec.backend == "torch-cuda":
                if run_chooser:
                    progress.stage("kernel", detail="Compare compatible kernels")
                    from ..kernel_chooser import _RestoreFailure

                    try:
                        chooser = _run_cuda_chooser(
                            spec,
                            receipt,
                            install_seconds,
                            lambda text: _write(out, "activity", {"text": text, "stage": "chooser"}),
                            repeats=chooser_repeats,
                            max_new_tokens=chooser_tokens,
                        )
                    except _RestoreFailure as exc:
                        from .. import dual
                        from . import state

                        dual.DUAL.unload_all()
                        state.write(dict(loaded=False))
                        raise RuntimeError(
                            f"Kernel measurement could not restore the original model cleanly ({exc}); unloaded the model."
                        ) from exc
                    except Exception as exc:
                        chooser = {"winner": "builtin", "label": "Built-in", "version": "", "cached": False,
                                   "rows": [], "error": f"{type(exc).__name__}: {exc}"}
                else:
                    chooser = {"winner": "builtin", "label": "Built-in", "version": "", "cached": False,
                               "rows": [], "policy": "builtin"}
                if chooser is not None:
                    progress.stage("kernel", detail=chooser.get("label") or "Built-in")
                    receipt["chooser"] = chooser
                    receipt.setdefault("execution", {})["cuda_kernel"] = {
                        "winner": chooser.get("winner"),
                        "label": chooser.get("label"),
                        "version": chooser.get("version"),
                        "cached": chooser.get("cached"),
                    }
                execution = receipt.setdefault("execution", {})
                if cache_info and execution.get("compile") == "inductor":
                    execution["compile_cache"] = cache_info
                if getattr(spec, "compile", False) and not run_chooser and execution.get("compile") == "inductor":
                    from . import state

                    execution["compile_measurement"] = _arm_chat_compile(dual.DUAL.current, spec, receipt, cache_info)
                    state.write(receipt)
            if isinstance(receipt, dict) and receipt.get("loaded"):
                _LOADED_REPO = spec.repo
            progress.ready(receipt.get("name") or spec.repo)
        _write(out, "end", receipt)
    elif name == "unload":
        from .. import dual
        _LOADED_REPO = ""
        _release_chooser()
        _close_vllm()
        previous = dual.DUAL.current
        if (old := getattr(previous, "_chat_compile", None)) is not None:
            old.close()
            del previous._chat_compile
        dual.DUAL.unload_all()
        try:
            import gc
            import torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        _write(out, "end", {"unloaded": True})
    elif name == "compile_key":
        from .compile_cache import chat_key, worker_key

        if payload.get("chat"):
            from ..remote_env import inference_requirements, install

            install(inference_requirements({"backend": "torch-cuda"}))
            result = chat_key(payload["repo"], payload["revision"], payload.get("precision"), payload.get("attention"))
        else:
            result = worker_key(payload["repo"], payload["revision"], "inductor")
        _write(out, "end", result)
    elif name == "compile_pack":
        from .. import dual, paths
        from . import compile_cache as cache

        key = payload["key"]
        if not cache.is_key(key):
            raise ValueError("Invalid compile cache key")
        job = getattr(dual.DUAL.current, "_chat_compile", None)
        if job is not None and job.key == key and job.snapshot()["status"] == "warming":
            _write(out, "end", None)
            return
        root = cache.worker_root(paths.SETTINGS_DIR) / key
        archive = paths.SETTINGS_DIR.parent / f"compile-out-{key}.tgz"
        _write(out, "end", cache.pack(root, archive, key))
    elif name == "vllm_cache_export":
        from .. import paths
        from . import compile_cache as cache

        key = payload["key"]
        if not cache.is_key(key) or _VLLM is None or _VLLM.cache_key != key:
            _write(out, "end", None)
            return
        _close_vllm()
        parent = paths.SETTINGS_DIR.parent
        root = parent / "s1-triton" / key
        _write(out, "end", cache.pack(root, parent / "vllm-triton-out.tgz", key))
    elif _VLLM is not None and name in ("tokens", "generate", "vllm_measure", "vllm_parity", "vllm_env_export"):
        for event, value in _VLLM.request(name, payload, cancel):
            _write(out, event, value)
    elif name == "tokens":
        from .generate import count_tokens

        _write(out, "end", count_tokens(payload["value"]))
    elif name == "generate":
        from .. import dual
        from . import state
        from .generate import stream
        from .settings import GenSettings

        for kind, value in stream(payload["messages"], GenSettings(**payload["settings"]),
                                  tools=payload.get("tools"), cancel=cancel):
            if kind == "stats" and (job := getattr(dual.DUAL.current, "_chat_compile", None)) is not None:
                runtime = value.setdefault("runtime", {})
                job.observe(runtime.get("compile_route"), value["tps"])
                runtime["compile_measurement"] = job.snapshot()
                live = state.read()
                if live["loaded"]:
                    live["execution"]["compile_measurement"] = runtime["compile_measurement"]
                    state.write(live)
            _write(out, kind, asdict(value) if kind == "done" else value)
        _write(out, "end", None)
    else:
        raise ValueError("Unknown inference request")


def _ensure_llama(cuda):
    """Install an attested upstream build in the throwaway inference worker's store."""
    from hashlib import sha256
    import tarfile
    from tempfile import TemporaryDirectory
    from urllib.request import urlopen
    import shutil
    from .. import paths

    root = paths.SETTINGS_DIR / "llamacpp" / "b12064"
    if next(root.rglob("llama-server"), None):
        return
    assets = [("llama-b12064-bin-ubuntu-x64.tar.gz",
               "9032dd278610d0f21fca50ba9e5037b6e4892d1854027572cb3a0aeba2104af3")]
    if cuda:
        assets = [
            ("llama-b12064-bin-ubuntu-cuda-12.8-x64.tar.gz",
             "4e4660d37312bdc802a3ffa335b36387c0950f283ec780723b9226ff47c33d04"),
            ("cudart-llama-b12064-bin-ubuntu-cuda-12.8-x64.tar.gz",
             "8c1d266a37de0415f1fc8df0c28690156aaf5b428fedf7a425832d8cbeef6f94"),
        ]
    with TemporaryDirectory(dir=paths.SETTINGS_DIR, prefix=".llama-") as temp:
        staged = Path(temp) / "build"
        staged.mkdir()
        for name, digest in assets:
            file = Path(temp) / name
            source = f"https://github.com/ggml-org/llama.cpp/releases/download/b12064/{name}"
            checksum = sha256()
            with urlopen(source, timeout=60) as inp, file.open("wb") as out:
                while block := inp.read(1 << 20):
                    out.write(block)
                    checksum.update(block)
            if checksum.hexdigest() != digest:
                raise ValueError("The downloaded llama.cpp release did not match its published checksum")
            with tarfile.open(file) as archive:
                archive.extractall(staged, filter="data")
        server = next(staged.rglob("llama-server"))
        for lib in staged.rglob("*.so*"):
            if lib.parent != server.parent and not (server.parent / lib.name).exists():
                shutil.copy2(lib, server.parent / lib.name)
        root.parent.mkdir(parents=True, exist_ok=True)
        staged.replace(root)


def main(root, deadline):
    root = Path(root)
    (root / "ready").touch()
    while time.time() < deadline:
        requests = sorted(root.glob("*/request.json"))
        if not requests:
            time.sleep(.25)
            continue
        for request in requests:
            if time.time() >= deadline:
                break
            directory = request.parent
            active = request.with_name("running.json")
            request.replace(active)
            with active.open(encoding="utf-8") as src, (directory / "events.jsonl").open("a", encoding="utf-8") as out:
                cancel = threading.Event()
                finished = threading.Event()

                def monitor():
                    while not finished.wait(.25):
                        if (directory / "cancel").exists() or time.time() >= deadline:
                            cancel.set()
                            return

                watcher = threading.Thread(target=monitor, daemon=True)
                watcher.start()
                try:
                    if (directory / "cancel").exists():
                        cancel.set()
                    row = json.load(src)
                    if cancel.is_set():
                        _write(out, "end", None)
                    else:
                        _request(row, out, cancel)
                except Exception as exc:
                    traceback.print_exc()
                    _write(out, "error", f"{type(exc).__name__}: {exc}")
                finally:
                    finished.set()
                    watcher.join()
                    (directory / "finished").touch()
    from ..dual import DUAL
    _close_vllm()
    if (job := getattr(DUAL.current, "_chat_compile", None)) is not None:
        job.close()
    DUAL.unload_all()


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]))
