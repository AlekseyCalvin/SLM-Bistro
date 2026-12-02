"""Run a pinned vLLM engine inside the leased CUDA worker."""
from __future__ import annotations

import asyncio
from contextlib import aclosing
from dataclasses import asdict, replace
import hashlib
import io
import json
import os
from pathlib import Path
import platform
from queue import Empty, Queue
import re
from shutil import copyfile
import signal
import subprocess
import sys
import tarfile
import tempfile
from threading import Thread
import time
from uuid import uuid4

BASE = "59d58fd261b1e0726bcc9030b756c1e923183583"
LOOP = "4dca4bd60fd6d72ebf927438f7af38c187b1e46f"
WHEEL = (f"https://wheels.vllm.ai/{BASE}/"
         "vllm-0.33.0rc1.dev404%2Bg59d58fd26-cp38-abi3-manylinux_2_28_x86_64.whl")
LOOP_FILES = (
    "model_executor/kernels/mhc/sensenova_loop.py",
    "model_executor/layers/sensenova_loop_mhc.py",
    "model_executor/models/config.py",
    "model_executor/models/registry.py",
    "model_executor/models/sensenova_loop.py",
    "transformers_utils/config.py",
    "transformers_utils/configs/__init__.py",
    "transformers_utils/configs/sensenova_loop.py",
)
_LOOP_ARCH = "SenseNovaLoopForConditionalGeneration"
_VISION_IGNORE = ["*.visual.*", "visual.*", "*.vision_tower.*", "vision_tower.*",
                  "*.vision_model.*", "vision_model.*", "*.multi_modal_projector.*", "multi_modal_projector.*"]
_VLLM_SPEC_MODES = frozenset(("", "off", "auto", "prompt lookup", "ngram", "suffix", "custom_class", "mtp", "eagle", "draft model", "dflash"))
_ADAPTIVE_PROPOSER = "bistro_local.engine.vllm_spec.AdaptiveNgramProposer"
FATURING_WHEELS = {
    (3, 12): ("https://github.com/AlekseyCalvin/FATuring_v2_bistro/releases/download/"
              "Flash_attn_turing_V2.3.2_linux_cu130_torch2.14/"
              "flash_attn_turing-2.3.2%2Btorch214.cu130-cp312-cp312-linux_x86_64.whl"),
    (3, 13): ("https://github.com/AlekseyCalvin/FATuring_v2_bistro/releases/download/"
              "Flash_attn_turing_V2.3.2_linux_cu130_torch2.14/"
              "flash_attn_turing-2.3.2%2Btorch214.cu130-cp313-cp313-linux_x86_64.whl"),
}


class Unsupported(ValueError):
    """An explicit mismatch between the request and vLLM's load contract."""


def _parse_adapters(raw):
    """Return (rows, merge) for remote/vLLM adapter specs without importing torch."""
    if not raw:
        return [], False
    if isinstance(raw, dict):
        merge = bool(raw.get("merge"))
        items = ([raw] if "path" in raw or "repo" in raw else
                 [raw[k] for k in sorted(raw) if isinstance(raw[k], dict)])
    else:
        merge = any(isinstance(item, dict) and item.get("merge") for item in raw)
        items = list(raw)
    rows = []
    for item in items:
        row = item if isinstance(item, dict) else {"path": item}
        path = str(row.get("path") or row.get("repo") or "").strip()
        if path:
            rows.append(dict(path=path, w=float(row.get("weight", row.get("w", 1.0))),
                             label=str(row.get("label") or path)))
    return rows, merge


def eligible(spec):
    kv = spec.kv
    spec_mode = str((spec.speculative or {}).get("mode") or "off").strip().lower()
    adapters, merge = _parse_adapters(spec.adapters)
    # vLLM natively runs a single positive-weight LoRA adapter (with exact alpha scaling);
    # multi-adapter mixing, negative weights, and weight merging route cleanly to Transformers PEFT.
    adapters_ok = (len(adapters) == 0) or (len(adapters) == 1 and not merge and adapters[0]["w"] > 0)
    return (spec.backend == "torch-cuda"
            and spec.precision in ("keep", "auto", "bf16", "fp16", "float16", "bfloat16", "fp8")
            and not spec.compile and adapters_ok and not spec.gguf_file and spec.kernel_policy == "builtin"
            and spec.attention in ("auto", "sdpa", "faturing", "triton", "flash_attention_2", "flash_attention_3")
            and spec_mode in _VLLM_SPEC_MODES
            and not any(spec.offload.get(k) for k in ("enabled", "expert", "resident_layers"))
            and kv.get("format", "full") in ("full", "auto", "fp8", "torch-fp8", KV800_FORMAT)
            and not any(kv.get(k) for k in ("window", "host_offload", "resident_tokens", "disk")))


def _mtp_layers(config):
    return int(config.get("num_nextn_predict_layers")
               or (config.get("text_config") or {}).get("num_nextn_predict_layers") or 0)


def _resolve_speculative(spec, config, loop, study):
    if loop:
        return None
    if study.get("speculative"):
        return dict(study["speculative"])
    raw = spec.speculative or {}
    mode = str(raw.get("mode") or "off").strip().lower()
    if mode in ("", "off"):
        return None
    repo = str(raw.get("repo") or "").strip()
    tokens = max(1, min(8, int(raw.get("tokens") or 4)))
    mtp_n = _mtp_layers(config)
    if mode == "auto":
        resolved = str(raw.get("resolved_mode") or "").strip().lower()
        if resolved == "off":
            return None
        if resolved == "suffix":
            return {"method": "suffix", "num_speculative_tokens": max(1, min(32, int(raw.get("tokens") or 16)))}
        if resolved == "dflash" and repo:
            return {"method": "dflash", "model": repo, "num_speculative_tokens": max(1, min(15, int(raw.get("tokens") or 15)))}
        if mtp_n > 0 and resolved != "prompt lookup":
            return {"method": "mtp", "num_speculative_tokens": min(tokens, mtp_n)}
        # vLLM's own n-gram proposer with a 3-gram floor (4 once guarded). On a Colab L4 with
        # Qwen3-8B-AWQ (2026-12-02) it ran 117.4 tok/s on a repeat-edit prompt against 47.5 plain and
        # 43.7 against 45.4 on a 1.8K-token prompt; the custom_class AdaptiveNgramProposer ran 64.3 and
        # 19.8 there, so it stays an explicit choice (mode "custom_class") until that cost is understood.
        min_n = max(2, int(raw.get("min_n") or 3))
        return {"method": "ngram", "num_speculative_tokens": min(tokens, 4),
                "prompt_lookup_min": min_n, "prompt_lookup_max": max(min_n, int(raw.get("max_n") or 5))}
    if mode in ("prompt lookup", "ngram"):
        min_n = max(2, int(raw.get("min_n") or 3))
        max_n = max(min_n, int(raw.get("max_n") or 5))
        return {"method": "ngram", "num_speculative_tokens": tokens,
                "prompt_lookup_min": min_n, "prompt_lookup_max": max_n}
    if mode == "suffix":
        # A ceiling, not a fixed width: suffix decoding drafts as many tokens as its tree predicts, often none.
        # vLLM's docs suggest 16-32 (https://docs.vllm.ai/en/stable/features/speculative_decoding/suffix/).
        out = {"method": "suffix", "num_speculative_tokens": max(1, min(32, int(raw.get("tokens") or 16)))}
        if raw.get("corpus") is False:
            # Match only within each request: no corpus of earlier responses (which replays repeated prompts).
            out["suffix_decoding_max_cached_requests"] = 0
        return out
    if mode == "custom_class":
        return {"method": "custom_class", "model": repo or _ADAPTIVE_PROPOSER, "num_speculative_tokens": tokens}
    if mode == "mtp":
        out = {"method": "mtp", "num_speculative_tokens": min(tokens, mtp_n or 2)}
        if repo:
            out["model"] = repo
        return out
    if mode == "eagle":
        if not repo:
            return {"method": "ngram", "num_speculative_tokens": min(tokens, 4), "prompt_lookup_min": 3,
                    "prompt_lookup_max": 5}
        method = "eagle3" if "eagle3" in repo.lower() else "eagle"
        return {"method": method, "model": repo, "num_speculative_tokens": tokens}
    if mode == "dflash" and repo:
        # A block drafter proposes its whole block at once (b16 -> up to 15 tokens; the z-lab cards pass 15 to vLLM).
        return {"method": "dflash", "model": repo, "num_speculative_tokens": max(1, min(15, int(raw.get("tokens") or 15)))}
    if mode == "draft model" and repo:
        low = repo.lower()
        method = "eagle3" if "eagle3" in low else "eagle" if "eagle" in low else "dflash" if "dflash" in low else "draft_model"
        width = max(1, min(15, int(raw.get("tokens") or 15))) if method == "dflash" else tokens
        return {"method": method, "model": repo, "num_speculative_tokens": width}
    return None


def _batch_sizes(max_batch):
    sizes = [n for n in (1, 2, 4, 8, 16, 32) if n <= max_batch]
    if max_batch not in sizes:
        sizes.append(max_batch)
    return sorted(sizes)


def engine_options(spec, config, capability, *, study=None):
    """Resolve the effective GPU path from architecture, deck settings and serialized weight format."""
    study = study or {}
    arch = config.get("architectures") or []
    loop = _LOOP_ARCH in arch
    if loop and capability < (8, 9):
        raise Unsupported("SenseNova-Loop FP8 requires an SM89 or newer GPU")
    checkpoint = config.get("quantization_config") or {}
    cmethod = checkpoint.get("quant_method")
    explicit_fp8 = spec.precision == "fp8"
    if explicit_fp8 and capability < (8, 9):
        raise Unsupported("FP8 weights require an L4 / SM89 or newer GPU")
    dtype = {"bf16": "bfloat16", "fp16": "float16", "fp8": "bfloat16"}.get(spec.precision, spec.precision)
    if dtype in ("keep", "auto"):
        dtype = "float16" if capability < (8, 0) else "bfloat16"
    if capability < (8, 0) and dtype == "bfloat16":
        raise Unsupported("This GPU does not support BF16")
    max_batch = max(1, min(32, int(getattr(spec, "max_batch", 8) or 8)))
    batches = _batch_sizes(max_batch)
    cuda_graphs = str(getattr(spec, "cuda_graphs", "auto") or "auto").strip().lower()
    graph_mode = "FULL_AND_PIECEWISE" if cuda_graphs == "full" else "FULL_DECODE_ONLY"
    options = dict(model=spec.repo, revision=spec.revision or None, trust_remote_code=spec.trust_remote_code,
                   dtype=dtype, load_format="safetensors", safetensors_load_strategy="lazy",
                   max_model_len=-1, gpu_memory_utilization=.90,
                   enable_chunked_prefill=True, enable_prefix_caching=bool(spec.kv.get("reuse", True)),
                   max_num_seqs=max_batch, max_num_batched_tokens=max(2048, max_batch * 256),
                   compilation_config={"mode": 0, "cudagraph_mode": graph_mode,
                                       "cudagraph_capture_sizes": list(batches)},
                   generation_config="vllm", disable_log_stats=True)
    want_fp8_kv = bool(study.get("kv_fp8") or spec.kv.get("format") in ("fp8", "torch-fp8"))
    if want_fp8_kv:
        if capability < (8, 9):
            raise Unsupported("FP8 KV cache requires an L4 / SM89 or newer GPU")
        options.update(kv_cache_dtype="fp8_e4m3", attention_backend="TRITON_ATTN")
    if loop or capability < (8, 0):
        options["attention_backend"] = "TRITON_ATTN"
    if study.get("triton_attention") or spec.attention == "triton":
        options["attention_backend"] = "TRITON_ATTN"
    if arch == ["Qwen3_5ForConditionalGeneration"] or loop:
        options["language_model_only"] = True
    if loop:
        options["kernel_config"] = {"linear_backend_per_quant": {"fp8_block_w8a8": "triton"}}
    elif cmethod == "compressed-tensors" and capability < (8, 0):
        options["kernel_config"] = {"linear_backend_per_quant": {"w8a16_fp8": "marlin"}}
    elif cmethod == "compressed-tensors" and capability == (8, 9):
        options["kernel_config"] = {"linear_backend_per_quant": {"fp8_w8a8": "cutlass"}}
    want_online_fp8 = (not checkpoint and capability >= (8, 9) and not study.get("reference")
                       and (explicit_fp8 or spec.precision in ("keep", "auto")))
    if want_online_fp8:
        # Per-channel weight scales with dynamic per-token activations (llm-compressor's FP8_DYNAMIC):
        # closer to BF16 than one scale per tensor, on the same CUTLASS sm89 GEMM.
        options["quantization"] = "fp8_per_channel"
        options["quantization_config"] = {"ignore": _VISION_IGNORE}
        options["kernel_config"] = {"linear_backend_per_quant": {"fp8_w8a8": "cutlass"}}
    if study.get("reference"):
        # The control must come from a genuinely unquantized checkpoint.
        if checkpoint:
            raise ValueError("The BF16 or FP16 reference requires unquantized weights")
        options.pop("quantization", None)
        options.pop("quantization_config", None)
        options.pop("kernel_config", None)
    if study.get("parity"):
        options["max_logprobs"] = -1
    if study.get("trace"):
        options["enable_trace_replay"] = True
    spec_cfg = _resolve_speculative(spec, config, loop, study)
    if KV800_ARCH in arch:
        # The pinned vLLM has no LFM3 model, so the lfm3-kv800 plugin's own serves it. Its short-convolution layers
        # keep state only with mamba_cache_mode "none", which means no prefix caching, and it runs no speculative
        # decoding (lfm3_kv800/vllm_model.py, Lfm3ShortConv); prefix caching gave "got 'align'" on a T4 (2026-12-02).
        options["enable_prefix_caching"] = False
        spec_cfg = None
    if spec_cfg and spec_cfg.get("method") == "suffix":
        global _SUFFIX_ORIGIN
        _SUFFIX_ORIGIN = _ensure_suffix_decoding()
    if (spec_cfg and spec_cfg.get("method") == "dflash" and capability >= (8, 0)
            and "attention_backend" not in options):
        # The DFlash drafter attends over its block non-causally; z-lab's vLLM recipe names flash_attn.
        options["attention_backend"] = "FLASH_ATTN"
    if spec_cfg and spec_cfg.get("model") and spec_cfg.get("method") in ("eagle", "eagle3", "draft_model", "dflash"):
        # A draft inherits the target's safetensors-only loader unless told otherwise, and some published drafts
        # ship only PyTorch .bin weights (AngelSlim/Qwen3-8B_eagle3 failed "Cannot find any model weights" on an
        # L4, 2026-12-02). "auto" takes safetensors when present and .bin otherwise.
        spec_cfg.setdefault("draft_load_config", {"load_format": "auto"})
    if spec_cfg:
        options["speculative_config"] = spec_cfg
        # An engine-level switch (ObservabilityConfig); vLLM ignores it on SamplingParams. It fills
        # CompletionOutput.spec_decode_metrics on finish for each single-sequence request.
        options["per_request_spec_decode_metrics"] = "summary"
    variable_spec = bool(spec_cfg and spec_cfg.get("method") in ("custom_class", "ngram", "suffix"))
    if (variable_spec and cuda_graphs == "auto" and capability >= (8, 0) and "attention_backend" not in options
            and spec.attention in ("auto", "triton")):
        # FLASH_ATTN replays full decode graphs only for uniform steps of 1+K tokens, so a step where a variable-length
        # proposer drafts nothing runs eager. Triton attention captures FULL graphs at every shape. On a Colab L4
        # (Qwen3-8B-AWQ, 2026-12-02) suffix decoding went from 26.8 / 84.5 / 24.0 to 48.1 / 163.0 / 43.7 tok/s,
        # and plain decoding ran level (48.1 / 47.8 / 45.9 on Triton, 47.5 / 47.4 / 45.5 on FLASH_ATTN).
        options["attention_backend"] = "TRITON_ATTN"
    if study.get("minimal_graphs"):
        _decode_graph_sizes(options, (1, options["max_num_seqs"]), variable=variable_spec)
    elif spec_cfg and cuda_graphs != "off" and not study.get("eager"):
        # Variable-length proposers emit 0..K tokens per step. Under FULL_DECODE_ONLY, a 0-draft step
        # (num_tokens=1 != 1+K) misses all decode graphs and runs eager (~2.7x slower). Backends with
        # AttentionCGSupport.ALWAYS (FATuring / TRITON_ATTN) run FULL CUDA graphs for every size 1..width.
        if (variable_spec and cuda_graphs == "auto"
                and (capability < (8, 0) or options.get("attention_backend") == "TRITON_ATTN")):
            options["compilation_config"]["cudagraph_mode"] = "FULL"
        _decode_graph_sizes(options, batches, variable=variable_spec)
    if study.get("eager") or cuda_graphs == "off":
        options["enforce_eager"] = True
        options["compilation_config"] = {"mode": 0, "cudagraph_mode": "NONE"}
    if spec.kv.get("format") == KV800_FORMAT:
        if KV800_ARCH not in arch:
            raise Unsupported("LFM3 KV800 is laid out for LiquidAI LFM3-1.7B and its fine-tunes")
        # The 800h paged cache runs eager, uncompiled and without prefix caching (the plugin's own config hook
        # forces the same); it trades per-step graphs for a cache about 15x smaller, so many more sequences fit.
        options.update(enforce_eager=True, enable_prefix_caching=False)
        options["compilation_config"] = {"mode": 0, "cudagraph_mode": "NONE"}
    return options


def _decode_graph_sizes(options, batches, *, variable=False):
    width = 1 + options.get("speculative_config", {}).get("num_speculative_tokens", 0)
    sizes = [n * width for n in batches]
    if variable and width > 1:
        sizes = sorted({*sizes, *batches, *range(1, width + 1)})
    options["compilation_config"]["cudagraph_capture_sizes"] = sizes


def _uv():
    from shutil import which
    return which("uv")


def _pip(*args):
    env = {**os.environ, "PIP_BREAK_SYSTEM_PACKAGES": "1", "PIP_ROOT_USER_ACTION": "ignore"}
    uv = _uv()
    if uv and args and args[0] == "install" and "--report" not in args:
        uv_args = [uv, "pip", "install", "--python", sys.executable, "--break-system-packages"]
        i = 1
        while i < len(args):
            tok = args[i]
            if tok == "--only-binary=:all:":
                uv_args.extend(["--only-binary", ":all:"])
            elif tok == "-q":
                uv_args.append("--quiet")
            else:
                uv_args.append(tok)
            i += 1
        try:
            subprocess.run(uv_args, stdin=subprocess.DEVNULL, check=True, env=env)
            return
        except subprocess.CalledProcessError:
            pass
    subprocess.run([sys.executable, "-m", "pip", "--disable-pip-version-check", *args],
                   stdin=subprocess.DEVNULL, check=True, env=env)


def _wheel_dependencies(package_dir):
    """Resolve missing wheels around the image's held numerical libraries."""
    from importlib import invalidate_caches, metadata
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
    from ..remote_env import CORE, package_version

    hold = {canonicalize_name(n): v for n in (*CORE, "triton") if (v := package_version(n))}
    dist = next(d for d in metadata.distributions(path=[str(package_dir)]) if d.name == "vllm")
    missing = []
    for raw in dist.requires or ():
        req = Requirement(raw)
        if req.marker and not req.marker.evaluate({"extra": ""}):
            continue
        name = canonicalize_name(req.name)
        if name in hold:
            continue
        version = package_version(req.name)
        if not version or not req.specifier.contains(version, prereleases=True):
            req.marker = None
            missing.append(str(req))
    installed = []
    if missing:
        before = {canonicalize_name(d.metadata["Name"]): d.metadata["Name"]
                  for d in metadata.distributions() if d.metadata and d.metadata.get("Name")}
        with tempfile.TemporaryDirectory(prefix="bistro-vllm-deps-") as directory:
            constraints = Path(directory) / "hold.txt"
            constraints.write_text("".join(f"{k}=={v}\n" for k, v in hold.items()))
            if _uv():
                _pip("install", "-q", "--only-binary=:all:", "-c", str(constraints), *missing)
                invalidate_caches()
                after = {canonicalize_name(d.metadata["Name"]): d.metadata["Name"]
                         for d in metadata.distributions() if d.metadata and d.metadata.get("Name")}
                installed = sorted(after[k] for k in after if k not in before)
            else:
                report = Path(directory) / "installed.json"
                _pip("install", "-q", "--only-binary=:all:", "-c", str(constraints), "--report", str(report), *missing)
                installed = [row["metadata"]["name"] for row in json.loads(report.read_text())["install"]]
    # Packages such as nvidia-cutlass-dsl become importable through .pth files, which Python reads only at
    # start-up. Process them now so this worker and the engine processes it forks can import them.
    import site
    for directory in site.getsitepackages():
        site.addsitedir(directory)
    return installed


_ENV_MANIFEST = "bistro-vllm-environment.json"
_ENV_DEPS = ".bistro-dependencies.json"
PUBLISHED_ENV_REVISION = None


def _environment_key(runtime, mtp_fused):
    from ..remote_env import BASE as packages, CORE, package_version

    versions = {name: package_version(name) for name in (*CORE, *packages, "triton", "hf-xet",
                                                          "nvidia-cuda-runtime-cu13")}
    fields = [1, runtime, WHEEL, mtp_fused, sys.version.split()[0], platform.machine(),
              platform.libc_ver(), versions]
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def _restore_environment(source, dest, key):
    with tarfile.open(source, "r:gz") as archive:
        header = archive.next()
        if not header or header.name != _ENV_MANIFEST or not header.isfile() or header.size > 4096:
            raise ValueError("Invalid vLLM environment manifest")
        if json.load(archive.extractfile(header)) != {"key": key}:
            return False
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp) / "site"
            stage.mkdir()
            # Use next() to start just after the header. Do not allow symlinks, links or devices.
            while item := archive.next():
                path = Path(item.name)
                if not item.isfile() or not path.parts or path.is_absolute() or ".." in path.parts:
                    raise ValueError("Invalid file in vLLM environment")
                archive.extract(item, stage, filter="data")
            if not (stage / "vllm" / "__init__.py").is_file():
                raise ValueError("The environment does not contain vLLM")
            (stage / ".bistro-prebuilt").touch()
            stage.rename(dest)
    return True


def _pack_environment(dest, source, key):
    from importlib import metadata

    files = {p.relative_to(source): p for p in source.rglob("*")
             if p.is_file() and "__pycache__" not in p.parts and p.name != _ENV_DEPS}
    for name in json.loads((source / _ENV_DEPS).read_text())["packages"]:
        dist = metadata.distribution(name)
        for item in dist.files or ():
            path = dist.locate_file(item)
            if item.parts and not item.is_absolute() and ".." not in item.parts and "__pycache__" not in item.parts:
                if path.is_file():
                    files.setdefault(Path(item), path)
    with tarfile.open(dest, "w:gz", compresslevel=1, dereference=True) as archive:
        raw = json.dumps({"key": key}).encode()
        header = tarfile.TarInfo(_ENV_MANIFEST)
        header.size = len(raw)
        archive.addfile(header, io.BytesIO(raw))
        for name, source_path in sorted(files.items()):
            archive.add(source_path, arcname=name.as_posix(), recursive=False)
    with dest.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(key=key, archive_bytes=dest.stat().st_size, sha256=digest)


# Suffix decoding (Snowflake's Arctic Inference, https://arxiv.org/abs/2411.04975) is a vLLM speculation method whose
# suffix tree lives in the arctic-inference package. That package ships only an sdist since 0.0.6; its suffix-tree
# extension is plain C++20 with nanobind (no CUDA, no torch), so one wheel per CPython ABI serves every GPU. Wheels
# built once on Colab sit beside the Triton cache, so nothing compiles when a person picks the method.
KV800_FORMAT = "lfm3-kv800"  # kv_formats.KV800_ID
KV800_ARCH = "Lfm3ForCausalLM"
KV800_WHEEL = "wheels/lfm3_kv800-0.1.1-py3-none-any.whl"
KV800_REVISION = "88e8b63ed3fc90b831fe5ac4f9b9d54065cbccda"  # AlekseyCalvin/bistro-vllm-triton (2026-12-02)
ARCTIC_VERSION = "0.3.0"
ARCTIC_REVISION = "364d870b5d9ffa6a849e397abd4d29c5f69e625f"  # AlekseyCalvin/bistro-vllm-triton, wheels/ (2026-12-02)


_SUFFIX_ORIGIN = ""   # how this process got Arctic Inference's suffix tree: present, published wheel or source build


def _ensure_suffix_decoding():
    """Make `arctic_inference.suffix_decoding` importable: the published wheel for this Python, else a source build."""
    from importlib import invalidate_caches
    try:
        import arctic_inference.suffix_decoding  # noqa: F401
        return "present"
    except ImportError:
        pass
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    name = f"wheels/arctic_inference-{ARCTIC_VERSION}-{tag}-{tag}-linux_{platform.machine()}.whl"
    wheel = _published_file(name, ARCTIC_REVISION) if ARCTIC_REVISION else None
    if wheel is not None:
        # --no-deps: its extras pin old vLLM releases; the suffix tree needs nothing beyond numpy.
        _pip("install", "-q", "--no-deps", str(wheel))
        origin = "published wheel"
    else:
        print(f"[bistro] no published arctic-inference wheel for {tag}; building its suffix tree from source", flush=True)
        _pip("install", "-q", "--only-binary=:all:", "nanobind==2.9.2", "ninja", "grpcio-tools")
        _pip("install", "-q", "--no-deps", "--no-build-isolation", f"arctic-inference=={ARCTIC_VERSION}")
        origin = "source build"
    invalidate_caches()
    import arctic_inference.suffix_decoding  # noqa: F401  (raises if the install did not take)
    return origin


def _ensure_kv800():
    """Make the lfm3-kv800 vLLM plugin importable (riceharvest/lfm3-kv800 0.1.1, Apache-2.0), from the published wheel.

    --no-deps keeps the image's CUDA torch and the pinned vLLM. The wheel's `vllm.general_plugins` entry point
    registers its LFM3 model with the 800h cache in every process vLLM starts when LFM3_KV800=1.
    """
    from importlib import invalidate_caches
    try:
        import lfm3_kv800.plugin  # noqa: F401
        return "present"
    except ImportError:
        pass
    wheel = _published_file(KV800_WHEEL, KV800_REVISION)
    if wheel is None:
        raise Unsupported("The LFM3 KV800 plugin could not be fetched from the published wheels")
    _pip("install", "-q", "--no-deps", str(wheel))
    invalidate_caches()
    import lfm3_kv800.plugin  # noqa: F401  (raises if the install did not take)
    return "published wheel"


def _published_file(name, revision):
    # A cold lookup can precede installation of vLLM's dependencies. Keep the
    # image's Hub modules out of this process in case the wheel replaces them.
    output = subprocess.check_output([
        sys.executable, "-B", "-c",
        "import json, sys\n"
        "from huggingface_hub import hf_hub_download\n"
        "from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError\n"
        "try:\n"
        "    path = hf_hub_download(sys.argv[1], sys.argv[2], revision=sys.argv[3])\n"
        "except (HfHubHTTPError, LocalEntryNotFoundError):\n"
        "    path = None\n"
        "print(json.dumps(path))",
        PUBLISHED_TRITON[0], name, revision,
    ])
    path = json.loads(output)
    return Path(path) if path is not None else None


def _registered_environment(root, dest, key, published):
    name = f"environment-{key}.tgz"
    sources = (("carried", root.parent / f"in-{name}"), ("published", None))
    for origin, source in sources:
        if source is None:
            if not (published and PUBLISHED_ENV_REVISION):
                continue
            source = _published_file(name, PUBLISHED_ENV_REVISION)
        if source is not None and source.is_file():
            try:
                if _restore_environment(source, dest, key):
                    return origin
            except (OSError, ValueError, tarfile.TarError):
                continue
    return None


def _prepare(root, loop, mtp_fused=False, *, prebuilt=False):
    from importlib import invalidate_caches
    import site
    from urllib.request import urlopen

    runtime = LOOP if loop else BASE
    key = _environment_key(runtime, mtp_fused)
    suffix = "-mtp-fused" if mtp_fused else ""
    dest = root / (runtime + suffix)
    origin = "session"
    if not dest.is_dir():
        root.mkdir(parents=True, exist_ok=True)
        origin = _registered_environment(root, dest, key, prebuilt) or "wheels"
    if not dest.is_dir():
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            stage = Path(tmp) / "site"
            _pip("install", "-q", "--no-deps", "--only-binary=:all:", "--target", str(stage), WHEEL)
            if loop:
                for name in LOOP_FILES:
                    path = stage / "vllm" / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    uri = f"https://raw.githubusercontent.com/LeTechLead/vllm/{LOOP}/vllm/{name}"
                    with urlopen(uri, timeout=30) as source:
                        path.write_bytes(source.read())
            if mtp_fused:
                target = stage / "vllm/model_executor/models/qwen3_5_mtp.py"
                original = target.read_text()
                pattern = ("            inputs_embeds = self.pre_fc_norm_embedding(inputs_embeds)\n"
                           "            hidden_states = self.pre_fc_norm_hidden(hidden_states)\n"
                           "            hidden_states = torch.cat([inputs_embeds, hidden_states], dim=-1)")
                if original.count(pattern) != 1:
                    raise ValueError("The pinned Qwen3.5 MTP projection site changed")
                target.write_text(original.replace(pattern,
                    "            from bistro_mtp_input import vllm_predictor_input\n"
                    "            hidden_states = vllm_predictor_input(self, inputs_embeds, hidden_states)"))
            stage.rename(dest)
    if not (dest / ".bistro-prebuilt").exists():
        deps = dest / _ENV_DEPS
        installed = _wheel_dependencies(dest)
        if deps.is_file():
            manifest = json.loads(deps.read_text())
            key = manifest["key"]
            installed = sorted(set(manifest["packages"]) | set(installed))
        deps.write_text(json.dumps(dict(key=key, packages=installed)))
    layer_paths = [str(dest)]
    if not (dest / ".bistro-prebuilt").exists():
        origin = origin if origin != "session" else "session-wheels"
    else:
        origin = origin if origin != "session" else "session-prebuilt"
        before = set(sys.path)
        site.addsitedir(str(dest))
        layer_paths.extend(p for p in sys.path if p not in before and p != str(dest))
    sys.path[:0] = layer_paths
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (*layer_paths, os.environ.get("PYTHONPATH"))))
    invalidate_caches()
    return runtime, dict(key=key, origin=origin, directory=dest.name)


_PLUGIN_FLAGS = (
    "BISTRO_VLLM_TURING_QUANT", "BISTRO_VLLM_FATURING", "BISTRO_VLLM_C_NORM",
    "BISTRO_VLLM_MTP_SHARED_VOCAB", "BISTRO_VLLM_LOOP_SHARED_WEIGHTS",
)
_TRITON_AUDIT = "BISTRO_VLLM_TRITON_AUDIT"
_NGRAM_CACHE = "BISTRO_VLLM_NGRAM_CACHE"
# FlashInfer publishes prebuilt JIT modules for these GPUs only (flashinfer-jit-cache 0.7.2.post1's
# _provider_requirements.txt: sm80, sm89, sm90a, sm100a, sm103a, sm120f).
_FLASHINFER_ARCH = {(8, 0): "sm80", (8, 9): "sm89", (9, 0): "sm90a"}


def _vllm_c_norm():
    """Run Qwen3.5's Gemma RMSNorm on vLLM's prebuilt kernels.

    The pinned model calls FlashInfer's norm unconditionally, and with no prebuilt FlashInfer module
    for the GPU that norm compiles from source in the engine's first forward: 525 s on a free T4.
    """
    import torch
    from vllm.models.qwen3_5.nvidia.model import Qwen3_5RMSNorm

    def forward(self, x, residual=None):
        key = (self.weight.data_ptr(), x.dtype)
        cached = self.__dict__.get("_bistro_gemma_weight")
        if cached is None or cached[0] != key:
            # Gemma scales by (1 + w); vLLM's kernel takes the weight in the activation dtype.
            cached = self.__dict__["_bistro_gemma_weight"] = (key, (self.weight.float() + 1).to(x.dtype))
        weight = cached[1]
        if residual is None:
            out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
            torch.ops._C.rms_norm(out, x, weight, self.variance_epsilon)
            return out
        torch.ops._C.fused_add_rms_norm(x, residual, weight, self.variance_epsilon)
        return x, residual

    Qwen3_5RMSNorm.forward = forward


def _mtp_shared_vocab():
    """Build Qwen3.5 MTP's embedding and LM head on the meta device.

    The pinned loader constructs the draft with its own 248K-row embedding and head (2 GB each in fp16) and only
    then replaces them with the trunk's (`load_eagle_model`: `maybe_share_target_embed`, `get_target_lm_head`;
    `Qwen3_5MTP` declares no `has_own_*`). On a 15 GB T4 that transient 4 GB doesn't fit. Meta parameters hold
    no memory; if sharing ever failed they would raise at the first use instead of computing anything.
    """
    import torch
    from vllm.models.qwen3_5.nvidia import mtp

    def on_meta(cls):
        class Shared(cls):
            def __init__(self, *args, **kwargs):
                with torch.device("meta"):
                    super().__init__(*args, **kwargs)

        Shared.__name__, Shared.__qualname__ = cls.__name__, cls.__qualname__
        return Shared

    if not getattr(mtp, "_bistro_shared_vocab", False):
        mtp.VocabParallelEmbedding = on_meta(mtp.VocabParallelEmbedding)
        mtp.ParallelLMHead = on_meta(mtp.ParallelLMHead)
        mtp._bistro_shared_vocab = True


def _loop_shared_weights():
    """Avoid allocating duplicate GPU copies of looped SenseNova-Loop layers during init.

    SenseNova-Loop-9B unrolls 32 physical layers into 56 virtual execution layers (24 repeated).
    Upstream `SenseNovaLoopModel.__init__` allocates all 56 layers in GPU memory before
    `process_weights_after_loading` aliases them, which spikes ~28 GiB in BF16 and OOMs an L4
    (22.03 GiB) inside `initialize_model` (`/private/tmp/bistro-C-l4-loop.json`).
    We construct only the first execution of each physical layer on the target device, place
    repeated executions on the `meta` device with their `quant_method` deferred, load weights
    once per physical layer (while reporting repeated names for strict weight tracking), and
    alias parameters, buffers and post-processed quant state in `share_loop_parameters()`.
    """
    import itertools
    import torch
    from vllm.model_executor.models import sensenova_loop as sl

    if getattr(sl, "_bistro_loop_shared_weights", False):
        return

    orig_init = sl.SenseNovaLoopModel.__init__
    orig_load = sl.SenseNovaLoopForConditionalGeneration.load_weights

    def patched_init(self, *, vllm_config, prefix: str = "") -> None:
        orig_layer_cls = sl.SenseNovaLoopDecoderLayer
        physical_indices = list(vllm_config.model_config.hf_text_config.loop_physical_indices)
        seen: set[int] = set()
        cursor = [0]

        def build_layer(vc, layer_type, layer_prefix):
            idx = cursor[0]
            cursor[0] += 1
            physical = physical_indices[idx]
            if physical not in seen:
                seen.add(physical)
                return orig_layer_cls(vc, layer_type, layer_prefix)
            with torch.device("meta"):
                layer = orig_layer_cls(vc, layer_type, layer_prefix)
            for sub in layer.modules():
                qm = getattr(sub, "quant_method", None)
                if qm is not None:
                    sub._bistro_loop_quant_method = qm
                    sub.quant_method = None
            return layer

        sl.SenseNovaLoopDecoderLayer = build_layer
        try:
            orig_init(self, vllm_config=vllm_config, prefix=prefix)
        finally:
            sl.SenseNovaLoopDecoderLayer = orig_layer_cls

    def patched_share(self) -> None:
        first: dict[int, torch.nn.Module] = {}
        for physical, layer in zip(self.config.loop_physical_indices, self.layers):
            if physical not in first:
                first[physical] = layer
                continue
            src_root = first[physical]
            for sub_name, src_sub in src_root.named_modules():
                dst_sub = layer.get_submodule(sub_name) if sub_name else layer
                if hasattr(dst_sub, "_bistro_loop_quant_method"):
                    dst_sub.quant_method = getattr(src_sub, "quant_method", dst_sub._bistro_loop_quant_method)
                    delattr(dst_sub, "_bistro_loop_quant_method")
                for pname, param in list(src_sub._parameters.items()):
                    dst_sub._parameters[pname] = param
                for bname, buf in list(src_sub._buffers.items()):
                    dst_sub._buffers[bname] = buf
                for attr, val in list(src_sub.__dict__.items()):
                    if attr.startswith("_"):
                        continue
                    cur = dst_sub.__dict__.get(attr)
                    if isinstance(cur, torch.Tensor) and cur.is_meta:
                        dst_sub.__dict__[attr] = val
                    elif attr not in dst_sub.__dict__ and isinstance(val, torch.Tensor):
                        dst_sub.__dict__[attr] = val
        leftover = [n for n, t in itertools.chain(self.layers.named_parameters(), self.layers.named_buffers())
                    if getattr(t, "is_meta", False)]
        if leftover:
            raise RuntimeError(f"SenseNova-Loop share_loop_parameters left meta tensors: {leftover[:6]}")

    def patched_load_weights(self, weights):
        destinations: dict[int, list[int]] = {}
        for execution, physical in enumerate(self.config.loop_physical_indices):
            destinations.setdefault(physical, []).append(execution)
        first_to_dups = {execs[0]: execs[1:] for execs in destinations.values() if len(execs) > 1}

        def primary_weights():
            for name, weight in weights:
                name = name.replace("model.language_model.", "model.", 1)
                if name == "model.loop_gate.logits":
                    continue
                if name.startswith(("model.visual.", "visual.", "mtp.")):
                    continue
                if name.startswith("model.layers."):
                    _, _, index, suffix = name.split(".", 3)
                    yield f"model.layers.{destinations[int(index)][0]}.{suffix}", weight
                else:
                    yield name, weight

        loaded = sl.AutoWeightsLoader(self).load_weights(primary_weights())
        if loaded is not None:
            extras = set()
            for item in loaded:
                if item.startswith("model.layers."):
                    parts = item.split(".", 3)
                    if len(parts) == 4 and parts[2].isdigit():
                        for dup in first_to_dups.get(int(parts[2]), ()):
                            extras.add(f"model.layers.{dup}.{parts[3]}")
            loaded.update(extras)
        return loaded

    sl.SenseNovaLoopModel.__init__ = patched_init
    sl.SenseNovaLoopModel.share_loop_parameters = patched_share
    sl.SenseNovaLoopForConditionalGeneration.load_weights = patched_load_weights
    sl._bistro_loop_shared_weights = True
    sl._bistro_orig_load_weights = orig_load


def _flashinfer_cache(capability, torch):
    """Install FlashInfer's prebuilt modules for this GPU; False where FlashInfer publishes none."""
    from ..remote_env import package_version

    arch, version = _FLASHINFER_ARCH.get(tuple(capability)), package_version("flashinfer-python")
    if not arch or not version or not torch.version.cuda:
        return False
    tag = "cu" + torch.version.cuda.replace(".", "")
    try:
        _pip("install", "-q", "--no-deps", "--only-binary=:all:",
             "--extra-index-url", f"https://flashinfer.ai/whl/{tag}",
             f"flashinfer-jit-cache=={version}+{tag}", f"flashinfer-jit-cache-{arch}=={version}+{tag}")
    except subprocess.CalledProcessError:
        return False
    return True


class WorkerFacts:
    """vLLM worker extension: measurements read the worker's facts and live spec state by method name.

    vLLM serializes RPCs with msgspec, so a function can't be sent to the worker.
    """

    def bistro_worker_facts(self):
        return _worker_facts(self)

    def bistro_spec_state(self, update=None):
        drafter = getattr(getattr(self, "model_runner", None), "drafter", None)
        if drafter is None:
            return None
        if update is not None and hasattr(drafter, "update_state"):
            return drafter.update_state(update)
        return drafter.snapshot() if hasattr(drafter, "snapshot") else None


def _plugin_entry(root):
    dist = root / "bistro_vllm_plugins-1.dist-info"
    dist.mkdir(exist_ok=True)
    (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: bistro-vllm-plugins\nVersion: 1\n")
    (dist / "entry_points.txt").write_text(
        "[vllm.general_plugins]\nbistro_cuda = bistro_local.engine.vllm_remote:_load_plugins\n")


def _load_plugins():
    """Entry point for the frontend, registry subprocess and GPU worker."""
    if os.environ.get(_TRITON_AUDIT):
        _audit_triton(Path(os.environ[_TRITON_AUDIT]))
    if os.environ.get(_NGRAM_CACHE):
        from vllm.v1.spec_decode import ngram_proposer

        _cache_ngram(ngram_proposer.batch_propose_numba,
                     ngram_proposer._find_longest_matched_ngram_and_propose_tokens)
    if os.environ.get("BISTRO_VLLM_C_NORM"):
        _vllm_c_norm()
    if os.environ.get("BISTRO_VLLM_MTP_SHARED_VOCAB"):
        _mtp_shared_vocab()
    if os.environ.get("BISTRO_VLLM_LOOP_SHARED_WEIGHTS"):
        _loop_shared_weights()
    if os.environ.get("BISTRO_VLLM_TURING_QUANT"):
        from bistro_fp8_w8a16_turing.vllm_adapter import register

        register()
    if os.environ.get("BISTRO_VLLM_FATURING"):
        from bistro_faturing import register_vllm

        register_vllm()


def _enable_turing_plugins(root, spec, study, options, out=None):
    import importlib.util

    explicit_wheel = study.get("faturing")
    want_default = (not explicit_wheel and spec.attention in ("auto", "faturing")
                    and not study.get("triton_attention") and not study.get("reference"))
    wheel = explicit_wheel or (FATURING_WHEELS.get(sys.version_info[:2]) if want_default else None)
    faturing_active = False
    if wheel:
        if not wheel.startswith("https://github.com/AlekseyCalvin/FATuring_v2_bistro/releases/download/") or not wheel.endswith(".whl"):
            raise ValueError("Use the prebuilt FATuring release wheel")
        try:
            if explicit_wheel or importlib.util.find_spec("flash_attn_turing") is None:
                if out is not None:
                    _write(out, "activity", {"text": "Installing prebuilt FATuring FlashAttention wheel for T4", "stage": "setup"})
                _pip("install", "-q", "--no-deps", "--only-binary=:all:", wheel)
            os.environ["BISTRO_VLLM_FATURING"] = "1"
            from bistro_faturing import register_vllm

            options["attention_backend"] = register_vllm()
            faturing_active = True
        except Exception as exc:
            os.environ.pop("BISTRO_VLLM_FATURING", None)
            if explicit_wheel or spec.attention == "faturing":
                raise
            if out is not None:
                _write(out, "activity", {"text": f"FATuring unavailable ({type(exc).__name__}); using Triton attention", "stage": "setup"})
    else:
        os.environ.pop("BISTRO_VLLM_FATURING", None)
    if study.get("turing_w8a16"):
        os.environ["BISTRO_VLLM_TURING_QUANT"] = "1"
        options.pop("kernel_config", None)  # The compressed-tensors scheme forces its kernel.
    else:
        os.environ.pop("BISTRO_VLLM_TURING_QUANT", None)
    return faturing_active


def _ornith_mtp(root):
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from safetensors.torch import save_file

    repo, rev = "ornith-ai/Ornith-1.5-9B", "489cb97981b8654bcfcf30ce1f94ed1b62e07b53"
    folder = root / f"ornith-mtp-{rev}"
    if folder.is_dir():
        return str(folder)
    index = hf_hub_download(repo, "model.safetensors.index.json", revision=rev)
    mtp = {k: v for k, v in json.loads(Path(index).read_text())["weight_map"].items() if k.startswith("mtp.")}
    if len(mtp) != 15:
        raise ValueError("Ornith MTP weight layout changed")
    tensors = {}
    for shard in sorted(set(mtp.values())):
        path = hf_hub_download(repo, shard, revision=rev)
        with safe_open(path, framework="pt", device="cpu") as weights:
            tensors.update({k: weights.get_tensor(k) for k, source in mtp.items() if source == shard})
    cfg = hf_hub_download(repo, "config.json", revision=rev)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / "draft"
        stage.mkdir()
        (stage / "config.json").write_bytes(Path(cfg).read_bytes())
        save_file(tensors, stage / "model.safetensors")
        stage.rename(folder)
    return str(folder)


# Prebuilt Triton caches for the loads we publish, so a person's first session skips the JIT.
# One archive per cache key, built by a plain app-equivalent load (`tests/remote/s1_vllm.py --save-triton`).
PUBLISHED_TRITON = ("AlekseyCalvin/bistro-vllm-triton", "b6e1b4907761cbacdd200feab45d6b4871f22c0e")


def _prepare_vllm_lora(root, rows, out=None):
    """Resolve a single Hub or uploaded local LoRA adapter for vLLM, applying exact alpha scaling if weight != 1."""
    row = rows[0]
    source, weight, label = row["path"], float(row["w"]), row["label"]
    local_dir = Path(source)
    if not local_dir.is_dir():
        if out is not None:
            _write(out, "activity", {"text": f"Downloading LoRA adapter {label} on the Compute machine", "stage": "download"})
        from huggingface_hub import snapshot_download
        local_dir = Path(snapshot_download(
            source, allow_patterns=["*.json", "*.safetensors", "*.bin", "*.txt", "*.model"]))
    cfg_path = local_dir / "adapter_config.json"
    if not cfg_path.is_file():
        raise Unsupported(f"Adapter {label} has no adapter_config.json")
    acfg = json.loads(cfg_path.read_text())
    peft_type = str(acfg.get("peft_type") or "LORA").upper()
    if peft_type != "LORA" or acfg.get("use_dora"):
        raise Unsupported(f"Adapter type {peft_type} uses the Transformers route")
    rank = int(acfg.get("r") or 16)
    max_rank = next((k for k in (8, 16, 32, 64, 128, 256) if k >= rank), 256)
    lora_dir = local_dir
    if abs(weight - 1.0) > 1e-4:
        key = hashlib.sha256(f"{local_dir}:{weight:.6f}".encode()).hexdigest()[:16]
        scaled_dir = root / "lora-scaled" / key
        scaled_dir.mkdir(parents=True, exist_ok=True)
        for item in local_dir.iterdir():
            if item.name == "adapter_config.json":
                continue
            dst = scaled_dir / item.name
            if not dst.exists():
                dst.symlink_to(item.resolve())
        scaled_cfg = dict(acfg)
        base_alpha = float(acfg.get("lora_alpha", rank))
        scaled_cfg["lora_alpha"] = base_alpha * weight
        (scaled_dir / "adapter_config.json").write_text(json.dumps(scaled_cfg, indent=2))
        lora_dir = scaled_dir
    return dict(dir=str(lora_dir), rank=rank, max_rank=max_rank, weight=weight, label=label)


def _triton_group_paths(group):
    children = json.loads(group.read_text())["child_paths"]
    if not isinstance(children, dict) or not children:
        raise ValueError("Empty Triton group")
    paths = {}
    for name, old in children.items():
        if (not isinstance(old, str) or not name or name in (".", "..")
                or Path(name).name != name or Path(old).name != name or name.startswith("__grp__")):
            raise ValueError("Invalid Triton group child")
        local = group.parent / name
        if local.is_symlink() or not local.is_file():
            raise ValueError("Missing Triton group child")
        paths[name] = str(local.absolute())
    return children, paths


def _relocate_triton_groups(directory):
    """Triton v3.8 stores absolute file paths in its group manifests."""
    rebased = discarded = 0
    for group in directory.glob("*/__grp__*.json"):
        try:
            children, paths = _triton_group_paths(group)
        except (KeyError, TypeError, ValueError):
            group.unlink()
            discarded += 1
            continue
        if paths != children:
            with tempfile.NamedTemporaryFile(mode="w", dir=group.parent, delete=False) as writer:
                json.dump({"child_paths": paths}, writer)
            os.replace(writer.name, group)
            rebased += 1
    return dict(rebased_groups=rebased, discarded_groups=discarded)


def _seed_triton_groups(source, directory):
    """Share compiler hash groups from the stock engine in the same lease."""
    if not source.is_dir():
        raise ValueError("Stock Triton cache is missing from this assignment")
    directory.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with tempfile.TemporaryDirectory(dir=directory.parent) as folder:
        stage = Path(folder) / "cache"
        (stage / "triton").mkdir(parents=True)
        for manifest in source.glob("*/__grp__*.json"):
            key = manifest.parent.name
            if not re.fullmatch(r"[A-Z2-7]{52}", key) or manifest.parent.is_symlink() or manifest.is_symlink():
                continue
            try:
                _, children = _triton_group_paths(manifest)
            except (KeyError, TypeError, ValueError):
                continue
            target = stage / "triton" / key
            target.mkdir(exist_ok=True)
            for name, path in children.items():
                copyfile(path, target / name)
            copyfile(manifest, target / manifest.name)
            count += 1
        stage.rename(directory)
    return count


def _audit_triton(path):
    from triton import knobs

    def record(*, src, metadata, metadata_group, times, cache_hit):
        reading = dict(name=metadata.get("name") or str(getattr(src, "name", "")),
                       hash=metadata.get("hash"), hit=cache_hit, pid=os.getpid(),
                       at=time.monotonic(), times=asdict(times))
        with path.open("a") as stream:
            stream.write(json.dumps(reading) + "\n")

    knobs.compilation.listener = record


def _cache_ngram(*dispatchers):
    from numba.core import caching

    class Locator(caching.UserProvidedCacheLocator):
        @classmethod
        def get_suitable_cache_subpath(cls, py_file):
            return "vllm-ngram"

        def get_source_stamp(self):
            # The source must be identical across launches. Its VM path and mtime can differ.
            return hashlib.sha256(Path(self._py_file).read_bytes()).hexdigest()

    class CacheImpl(caching.CompileResultCacheImpl):
        _locator_classes = [Locator]

    class FunctionCache(caching.FunctionCache):
        _impl_class = CacheImpl

    for dispatcher in dispatchers:
        dispatcher._cache = FunctionCache(dispatcher.py_func)


def _triton_cache(root, runtime, capability, torch, options, repo, revision, *, replay=False, seed=None):
    from . import compile_cache
    from ..remote_env import package_version

    # The cache holds generated Triton code and launchers. Its key is everything that decides which kernels compile:
    # interpreter, CUDA runtime, GPU, Triton, the engine options and the plugin switches. Session paths are left out.
    plugins = {flag: os.environ.get(flag, "") for flag in _PLUGIN_FLAGS[:3]}
    plugins.update({flag: os.environ[flag] for flag in _PLUGIN_FLAGS[3:] if os.environ.get(flag)})
    if options.get("speculative_config", {}).get("method") == "ngram":
        plugins[_NGRAM_CACHE] = [1, package_version("numba"), package_version("llvmlite")]
    engine = json.loads(json.dumps(options, sort_keys=True, default=str).replace(str(root), "<root>"))
    identity = [2, runtime, repo, revision, capability, str(torch.__version__), torch.version.cuda,
                torch.cuda.get_device_name(), platform.machine(), platform.libc_ver(),
                sys.implementation.cache_tag, package_version("triton"), engine, plugins]
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    directory = root / ("s1-triton-replay" if replay else "s1-triton") / key
    origin = None
    relocated = dict(rebased_groups=0, discarded_groups=0)

    def restore(source):
        try:
            return compile_cache.restore(source, directory, key)
        except (OSError, ValueError, tarfile.TarError):
            return False

    if not directory.exists():
        inputs = (root / "vllm-triton-out.tgz",) if replay else (
            root / f"vllm-triton-in-{key}.tgz", root / "vllm-triton-in.tgz")
        for source in inputs:
            if source.is_file() and restore(source):
                origin = "replay" if replay else "carried"
                break
    if replay and origin != "replay":
        raise ValueError("Artifact replay requires a fresh cache root and a matching export")
    if not directory.exists() and PUBLISHED_TRITON[1]:
        source = _published_file(f"{key}.tgz", PUBLISHED_TRITON[1])
        if source is not None and restore(source):
            origin = "published"
    seeded = 0
    if seed is not None and not replay and not directory.exists():
        if not compile_cache.is_key(seed):
            raise ValueError("Invalid stock Triton cache key")
        seeded = _seed_triton_groups(root / "s1-triton" / seed / "triton", directory)
    if directory.is_dir():
        relocated = _relocate_triton_groups(directory / "triton")
    os.environ["TRITON_CACHE_DIR"] = str(directory / "triton")
    if capability == (7, 5):
        os.environ.update(VLLM_CACHE_ROOT=str(directory / "triton" / "vllm-state"), VLLM_ENABLE_STARTUP_PLAN="1")
    if _NGRAM_CACHE in plugins:
        os.environ[_NGRAM_CACHE] = "1"
        os.environ["NUMBA_CACHE_DIR"] = str(directory / "triton" / "numba")
    plans = sorted(p.name for p in (directory / "triton" / "vllm-state" / "startup_plan").glob("*.json"))
    return dict(key=key, carried=origin is not None, origin=origin,
                allocated_bytes=compile_cache.allocated_bytes(directory), startup_plans=plans,
                seeded_groups=seeded, **relocated)


def sampling_kwargs(settings, max_new, tokenizer):
    kwargs = {name: getattr(settings, name) for name in
              ("temperature", "top_p", "top_k", "min_p", "repetition_penalty", "presence_penalty",
               "frequency_penalty", "ignore_eos")}
    kwargs.update(max_tokens=max_new, min_tokens=min(settings.min_new_tokens, max_new),
                  stop=list(settings.stop or ()), seed=settings.seed if settings.seed >= 0 else None)
    if kwargs["top_p"] <= 0:
        kwargs.update(temperature=0., top_p=1.)
    kwargs["temperature"] = min(2., kwargs["temperature"])
    if settings.logit_bias:
        from .samplers import bias_tokens

        kwargs["logit_bias"], _ = bias_tokens(settings.logit_bias,
                                               lambda s: tokenizer.encode(s, add_special_tokens=False),
                                               len(tokenizer))
    if settings.banned_strings:
        kwargs["bad_words"] = list(settings.banned_strings)
    return kwargs


def _prompt(tokenizer, messages, settings=None, tools=None, *, multimodal=False):
    from .prompt import render
    from ..media import has_media, load_image, parts

    opts = dict(settings.template_kwargs or {}) if settings else {}
    if settings and settings.reasoning in ("on", "off"):
        opts["enable_thinking"] = settings.reasoning == "on"
    if has_media(messages):
        if not multimodal:
            raise Unsupported("This GPU route serves text chat. Select a vision-capable model or the Transformers route for media.")
        normalized, media_map = parts(messages)
        if media_map.get("audio") or media_map.get("video"):
            raise Unsupported("Audio and video inputs use the Transformers worker.")
        images = [load_image(src) for src in media_map.get("image") or ()]
        prompt = tokenizer.apply_chat_template(normalized, tokenize=False, add_generation_prompt=True, **opts)
        bos = getattr(tokenizer, "bos_token", None)
        ids = tokenizer.encode(prompt, add_special_tokens=bos is None or not prompt.startswith(bos))
        return ids, None, "", {"prompt": prompt, "multi_modal_data": {"image": images}}
    prompt, fmt, prefill = render(tokenizer, messages, tools, template_kwargs=opts)
    bos = getattr(tokenizer, "bos_token", None)
    ids = tokenizer.encode(prompt, add_special_tokens=bos is None or not prompt.startswith(bos))
    return ids, fmt, prefill, None


def _write(out, event, value):
    out.write(json.dumps({"event": event, "value": value}, ensure_ascii=False, allow_nan=False) + "\n")
    out.flush()


class Process:
    """Bridge the worker's request events to an isolated vLLM frontend."""

    def __init__(self, root):
        self._scratch = tempfile.TemporaryDirectory(prefix="vllm-", dir=root)
        self.directory = Path(self._scratch.name)
        env = dict(os.environ, VLLM_WORKER_MULTIPROC_METHOD="spawn",
                   VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS="1", VLLM_NO_USAGE_STATS="1")
        env.setdefault("TRITON_CACHE_DIR", str(root / "s1-triton"))
        try:
            self.proc = subprocess.Popen(
                [sys.executable, "-B", "-m", "bistro_local.engine.vllm_remote", str(root)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8",
                env=env, start_new_session=True)
        except BaseException:
            self._scratch.cleanup()
            raise
        self.events = Queue()
        self.reader = Thread(target=self._read, daemon=True, name="bistro-vllm-events")
        self.reader.start()

    def _read(self):
        try:
            for line in self.proc.stdout:
                self.events.put(json.loads(line))
        finally:
            self.events.put(None)

    def request(self, name, data, cancel):
        marker = self.directory / uuid4().hex
        request = dict(name=name, data=data, cancel=str(marker))
        self.proc.stdin.write(json.dumps(request) + "\n")
        self.proc.stdin.flush()
        try:
            while True:
                if cancel.is_set():
                    if name == "load":
                        raise InterruptedError("vLLM load cancelled")
                    marker.touch(exist_ok=True)
                try:
                    row = self.events.get(timeout=.15)
                except Empty:
                    continue
                if row is None:
                    raise RuntimeError(f"vLLM exited while handling {name} ({self.proc.poll()}); see worker log")
                event, value = row["event"], row["value"]
                if event == "unsupported":
                    raise Unsupported(value)
                if event == "error":
                    raise RuntimeError(value)
                yield event, value
                if event == "end":
                    return
        finally:
            marker.unlink(missing_ok=True)

    def close(self):
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.proc.wait()
        finally:
            self.reader.join(timeout=1)
            self.proc.stdout.close()
            self._scratch.cleanup()


async def _load(row, study, root, out):
    import torch
    from .compile_cache import checkpoint_commit
    from .rpc import LoadSpec

    spec = LoadSpec(**row)
    study = study or {}
    started = time.monotonic()
    if study.get("artifact_replay"):
        _audit_mark(root, "replay_start")
        print("[BISTRO] vLLM artifact replay started", flush=True)
    if (sys.platform != "linux" or platform.machine() != "x86_64" or torch.version.cuda != "13.0"
            or torch.__version__.partition("+")[0] not in ("2.14.0", "2.14.1")):
        raise Unsupported("The pinned vLLM wheel needs Linux x86-64 with Torch 2.14 and CUDA 13.0")
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    cfg, revision = json.loads(subprocess.check_output([
        sys.executable, "-B", "-c",
        "from huggingface_hub import hf_hub_download; from pathlib import Path; import json, sys; "
        "p=Path(hf_hub_download(sys.argv[1], 'config.json', revision=sys.argv[2] or None)); "
        "print(json.dumps([json.loads(p.read_text()), p.parent.name]))",
        spec.repo, spec.revision,
    ]))
    if checkpoint_commit(revision):
        spec = replace(spec, revision=revision)
    capability = torch.cuda.get_device_capability()
    if capability < (7, 5):
        raise Unsupported("vLLM's CUDA inference route requires SM75 or newer")
    loop = _LOOP_ARCH in (cfg.get("architectures") or [])
    options = engine_options(spec, cfg, capability, study=study)
    if (cfg.get("vision_config") or cfg.get("audio_config")) and not options.get("language_model_only"):
        raise Unsupported("This checkpoint's multimodal inputs use the Transformers worker")
    # The weights download while the wheels install: on a fresh VM the Hub transfer is most of the load.
    config_fetch_s = time.monotonic() - started
    marks = root / "s1-weight-download.json"
    marks.unlink(missing_ok=True)
    download = subprocess.Popen([
        sys.executable, "-B", "-c",
        "import json, sys, time; from pathlib import Path; "
        "from huggingface_hub import snapshot_download; start=time.monotonic(); "
        "snapshot_download(sys.argv[1], revision=sys.argv[2] or None, "
        "allow_patterns=['*.json', '*.safetensors', '*.jinja', '*.txt', '*.model', '*.tiktoken']); "
        "Path(sys.argv[3]).write_text(json.dumps(dict(start=start,end=time.monotonic())))",
        spec.repo, spec.revision, str(marks)], stdin=subprocess.DEVNULL)
    try:
        return await _load_engine(spec, row, study, root, out, cfg, capability, torch, options, loop,
                                  started, config_fetch_s, download, marks)
    finally:
        if download.poll() is None:
            download.terminate()
            try:
                await asyncio.to_thread(download.wait, 4)
            except subprocess.TimeoutExpired:
                download.kill()
                await asyncio.to_thread(download.wait)


async def _load_engine(spec, row, study, root, out, cfg, capability, torch, options, loop, started,
                       config_fetch_s, download, marks):
    _write(out, "activity", {"text": "Preparing the vLLM runtime on the Compute machine", "stage": "setup"})
    setup_started = time.monotonic()
    try:
        runtime, environment = _prepare(root / "s1-vllm", loop, mtp_fused=bool(study.get("mtp_fused")),
                                        prebuilt=capability == (7, 5))
    except (OSError, ImportError, subprocess.CalledProcessError) as exc:
        raise Unsupported(f"The pinned vLLM runtime could not be prepared ({type(exc).__name__})") from exc
    environment_s = time.monotonic() - setup_started
    faturing_active = False
    if capability == (7, 5):
        faturing_active = _enable_turing_plugins(root, spec, study, options, out)
    if not _flashinfer_cache(capability, torch):
        os.environ["BISTRO_VLLM_C_NORM"] = "1"
    if study.get("mtp") or (options.get("speculative_config", {}).get("method") == "mtp" and capability < (8, 0)):
        os.environ["BISTRO_VLLM_MTP_SHARED_VOCAB"] = "1"
    else:
        os.environ.pop("BISTRO_VLLM_MTP_SHARED_VOCAB", None)
    if loop:
        os.environ["BISTRO_VLLM_LOOP_SHARED_WEIGHTS"] = "1"
    else:
        os.environ.pop("BISTRO_VLLM_LOOP_SHARED_WEIGHTS", None)
    if _SUFFIX_ORIGIN and options.get("speculative_config", {}).get("method") == "suffix":
        _write(out, "activity", {"text": f"Suffix decoding ready ({_SUFFIX_ORIGIN})", "stage": "setup"})
    kv800 = spec.kv.get("format") == KV800_FORMAT
    if kv800 or KV800_ARCH in (cfg.get("architectures") or ()):
        # The lfm3-kv800 wheel also carries a vLLM LFM3 model, which its plugin registers whenever the pinned
        # vLLM has none (0.33rc1 does not): with the full cache it serves stock attention, with KV800 the 800h cache.
        kv800_origin = _ensure_kv800()
        if kv800:
            os.environ["LFM3_KV800"] = "1"
        else:
            os.environ.pop("LFM3_KV800", None)
        from lfm3_kv800.plugin import register
        register()  # this process too, so the frontend resolves the architecture
        _write(out, "activity", {"text": f"LFM3 vLLM model from the lfm3-kv800 plugin ({kv800_origin})"
                                         + (" with the KV800 cache" if kv800 else "")
                                         + "; it runs without prefix caching or speculative decoding",
                                 "stage": "setup"})
    else:
        os.environ.pop("LFM3_KV800", None)
    if study.get("audit"):
        audit = root / "s1-triton-events.jsonl"
        os.environ[_TRITON_AUDIT] = str(audit)
    options["worker_extension_cls"] = "bistro_local.engine.vllm_remote.WorkerFacts"
    if study.get("mtp") or (options.get("speculative_config", {}).get("method") == "mtp"
                            and not options["speculative_config"].get("model")
                            and spec.repo == "Sohailhosseini/Ornith-1.5-9B-FP8"):
        if study.get("mtp") and spec.repo != "Sohailhosseini/Ornith-1.5-9B-FP8":
            raise Unsupported("The pinned MTP draft was loaded from Ornith's matching base model")
        options["speculative_config"] = {"method": "mtp", "model": _ornith_mtp(root), "num_speculative_tokens": 2}
        # The artifact contains every MTP tensor. vLLM aliases the missing
        # embedding and head from the trunk after loading the predictor.
        options["speculative_config"]["draft_load_config"] = {
            "load_format": "safetensors", "model_loader_extra_config": {"enable_weights_track": False}}
    if (options.get("speculative_config", {}).get("method") in ("mtp", "ngram", "suffix", "custom_class", "eagle", "eagle3", "draft_model", "dflash")
            and not options.get("enforce_eager")):
        max_b = options.get("max_num_seqs", 8)
        variable_spec = options.get("speculative_config", {}).get("method") in ("custom_class", "ngram", "suffix")
        _decode_graph_sizes(options, (1, max_b) if study.get("minimal_graphs") else _batch_sizes(max_b),
                            variable=variable_spec)
    if options.get("speculative_config", {}).get("method") == "custom_class":
        raw_spec = spec.speculative or {}
        spec_state = {
            "adaptive": bool(raw_spec.get("adaptive", True)),
            "guard": bool(raw_spec.get("guard", False)),
            "min_n": int(raw_spec.get("min_n") or (4 if raw_spec.get("guard") else 3)),
            "max_n": int(raw_spec.get("max_n") or 5),
            "tokens": int(options["speculative_config"].get("num_speculative_tokens") or 4),
        }
        os.environ["BISTRO_VLLM_SPEC_STATE"] = json.dumps(spec_state)
    else:
        os.environ.pop("BISTRO_VLLM_SPEC_STATE", None)
    cache_started = time.monotonic()
    cache = _triton_cache(root, runtime, capability, torch, options, spec.repo, spec.revision,
                          replay=bool(study.get("artifact_replay")), seed=study.get("triton_seed"))
    cache_s = time.monotonic() - cache_started
    model_plugin_s = cache_started - setup_started - environment_s
    if os.environ.get(_NGRAM_CACHE) and study.get("audit"):
        os.environ["NUMBA_DEBUG_CACHE"] = "1"
    if any(os.environ.get(flag) for flag in (*_PLUGIN_FLAGS, _TRITON_AUDIT, _NGRAM_CACHE)):
        _plugin_entry(root)
    lora_info = None
    adapter_rows, _ = _parse_adapters(spec.adapters)
    if adapter_rows:
        lora_info = _prepare_vllm_lora(root, adapter_rows, out)
        options["enable_lora"] = True
        options["max_loras"] = 1
        options["max_lora_rank"] = lora_info["max_rank"]
    frontend_started = time.monotonic()
    try:
        from vllm import ModelRegistry
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM
    except (OSError, ImportError) as exc:
        raise Unsupported(f"vLLM's prebuilt extensions could not load: {exc}") from exc

    if not set(cfg.get("architectures") or ()) & set(ModelRegistry.get_supported_archs()):
        raise Unsupported("vLLM does not register this checkpoint architecture")
    try:
        args = AsyncEngineArgs(**options)
        config = args.create_engine_config()
    except ValueError as exc:
        if lora_info and options.get("speculative_config"):
            _write(out, "activity", {"text": f"Disabling speculative decoding with LoRA ({exc})", "stage": "setup"})
            options.pop("speculative_config", None)
            if not options.get("enforce_eager"):
                options["compilation_config"]["cudagraph_capture_sizes"] = _batch_sizes(options.get("max_num_seqs", 8))
            args = AsyncEngineArgs(**options)
            config = args.create_engine_config()
        else:
            raise
    if config.model_config.runner_type != "generate":
        raise Unsupported("This vLLM model does not implement text generation")
    frontend_s = time.monotonic() - frontend_started
    if download.poll() is None:
        _write(out, "activity", {"text": "Downloading the weights on the Compute machine", "stage": "download"})
    wait_started = time.monotonic()
    if await asyncio.to_thread(download.wait):
        raise RuntimeError("The checkpoint download failed on the Compute machine")
    download_wait_s = time.monotonic() - wait_started
    transfer = json.loads(marks.read_text())
    download_s = transfer["end"] - transfer["start"]
    setup_s = time.monotonic() - started
    attn_label = "FATuring" if faturing_active else options.get("attention_backend", "auto")
    spec_opt = options.get("speculative_config") or {}
    spec_method_raw = spec_opt.get("method", "")
    spec_label_name = "adaptive lookup" if spec_method_raw == "custom_class" else spec_method_raw
    spec_label = (f"{spec_label_name}({spec_opt.get('num_speculative_tokens', '')})" if spec_opt else "off")
    quant_planned = options.get("quantization") or (cfg.get("quantization_config") or {}).get("quant_method") or "none"
    graph_label = options["compilation_config"]["cudagraph_mode"]
    kv_planned = options.get("kv_cache_dtype", "auto")
    gpu_name = torch.cuda.get_device_name()
    route_desc = (f"vLLM on {gpu_name}: {options['dtype']}"
                  + (f" · {quant_planned}" if quant_planned != "none" else "")
                  + f" · {attn_label} · KV {kv_planned} · graphs {graph_label} · batch {options['max_num_seqs']} · spec {spec_label}")
    _write(out, "stage", {"stage": "load", "detail": route_desc})
    ready = time.perf_counter()
    if study.get("audit"):
        _audit_mark(root, "engine_start")
    engine = AsyncLLM.from_vllm_config(config, disable_log_stats=args.disable_log_stats)
    if study.get("audit"):
        _audit_mark(root, "engine_ready")
    activation = config.model_config.dtype
    limit = config.model_config.max_model_len
    tokenizer = engine.get_tokenizer()
    kv_scheme = config.cache_config.cache_dtype
    kv = dict(format=kv_scheme, scheme=kv_scheme, reuse=config.cache_config.enable_prefix_caching)
    context = min(limit, spec.context or limit)
    kernel_routes = options.get("kernel_config", {}).get("linear_backend_per_quant", {})
    quant = options.get("quantization") or config.model_config.quantization or "none"
    spec_method = spec_opt.get("method", "")
    spec_rung = {"mtp": "mtp", "ngram": "lookup", "suffix": "suffix", "custom_class": "lookup",
                 "eagle": "drafter", "eagle3": "drafter", "draft_model": "drafter", "dflash": "dflash"}.get(spec_method, "off")
    raw_spec = spec.speculative or {}
    spec_auto_on = str(raw_spec.get("mode") or "").strip().lower() == "auto"
    spec_reported = (dict(spec_opt,
                          mode=("suffix decoding" if spec_method == "suffix" else "prompt lookup"
                                if spec_method in ("ngram", "custom_class") else spec_method),
                          rung=spec_rung,
                          tokens=spec_opt.get("num_speculative_tokens"),
                          auto=spec_auto_on,
                          adaptive=spec_method == "custom_class",
                          guard=bool(raw_spec.get("guard", False)),
                          learned=bool(raw_spec.get("learned", False)),
                          reason=str(raw_spec.get("reason") or ""))
                     if spec_opt else {"mode": "off", "rung": "off", "auto": spec_auto_on,
                                       "reason": str(raw_spec.get("reason") or "")})
    lora_request = None
    if lora_info:
        from vllm.lora.request import LoRARequest
        lora_request = LoRARequest("bistro-lora", 1, lora_info["dir"])
    adapters_list = [lora_info["label"]] if lora_info else []
    adapter_details = (dict(merged=False, method="vllm enable_lora",
                            rows=[dict(path=lora_info["label"], w=lora_info["weight"], rank=lora_info["rank"])])
                       if lora_info else {})
    execution = dict(engine="vllm", compile="off", attention=attn_label,
                     cuda_graph=graph_label, max_batch=options["max_num_seqs"],
                     quantization=quant, kv_cache_dtype=kv_scheme, prefix_cache=kv["reuse"],
                     speculative=spec_reported,
                     adapters=adapters_list, adapter_details=adapter_details,
                     unavailable=({"media": "This route loads the text decoder for chat."}
                                  if options.get("language_model_only") else {}),
                     vllm=dict(revision=runtime, quantization=quant, download_done_s=transfer["end"] - started,
                               linear_backend_per_quant=kernel_routes, faturing=faturing_active,
                               setup_s=setup_s, engine_start_s=time.perf_counter() - ready,
                               startup=dict(config_fetch_s=config_fetch_s, environment_s=environment_s,
                                            model_plugin_s=model_plugin_s, cache_restore_s=cache_s, frontend_s=frontend_s,
                                            weights_transfer_s=download_s, weights_wait_s=download_wait_s),
                               profiled_context=limit, capability=list(capability),
                               torch=str(torch.__version__), python=sys.version.split()[0], cuda=torch.version.cuda,
                               prefix_cache=kv["reuse"], chunked_prefill=True, triton_cache=cache,
                               environment=environment))
    dtype = str(activation).removeprefix("torch.")
    return engine, tokenizer, lora_request, dict(
        loaded=True, backend="vllm-cuda", name=spec.repo.split("/")[-1],
        repo=spec.repo, path=spec.repo, precision=dtype, dtype=dtype, quantization=quant,
        context=context, kv=kv, memory={}, spec=row, execution=execution,
        effective=dict(row, backend="vllm-cuda", context=context, precision=dtype,
                       dtype=dtype, quantization=quant, kv=kv, compile=False,
                       attention=attn_label, cuda_graphs=graph_label,
                       max_batch=options["max_num_seqs"], speculative=spec_reported,
                       adapters=adapters_list))


def _settings_skipped(settings):
    from .settings import GenSettings

    supported = {"max_new_tokens", "min_new_tokens", "temperature", "top_p", "top_k", "min_p",
                 "repetition_penalty", "presence_penalty", "frequency_penalty", "ignore_eos", "seed",
                 "stop", "logit_bias", "banned_strings", "reasoning", "template_kwargs", "constraint"}
    return {name: "This setting is unavailable on vLLM" for name, prior in asdict(GenSettings()).items()
            if name not in supported and getattr(settings, name) != prior}


def _structured_outputs(constraint):
    if not constraint:
        return None
    try:
        from vllm.sampling_params import StructuredOutputsParams
        from ..structured import Spec
        parsed = Spec.parse(constraint)
        if parsed is None:
            return None
        if parsed.kind == "json_schema" and parsed.value is not None:
            return StructuredOutputsParams(json=parsed.value)
        if parsed.kind in ("json_object", "json"):
            return StructuredOutputsParams(json={"type": "object"})
        if parsed.kind == "regex" and parsed.value:
            return StructuredOutputsParams(regex=str(parsed.value))
        if parsed.kind == "grammar" and parsed.value:
            return StructuredOutputsParams(grammar=str(parsed.value))
    except Exception:
        return None
    return None


def _summarize_spec_metrics(spec_metrics, spec_cfg):
    k = int(getattr(spec_cfg, "num_speculative_tokens", 0) or 0)
    method = str(getattr(spec_cfg, "method", "") or "")
    if spec_metrics is None:
        return {"method": method, "drafts": 0, "drafted": 0, "accepted": 0, "acceptance": None, "histogram": []}
    hist = list(getattr(spec_metrics, "histogram", None) or ())
    drafts = int(getattr(spec_metrics, "num_drafts", None) or sum(hist))
    num_acc = getattr(spec_metrics, "num_accepted_tokens", None)
    accepted = int(num_acc if num_acc is not None else sum(i * visits for i, visits in enumerate(hist)))
    num_draft = getattr(spec_metrics, "num_draft_tokens", None)
    drafted = int(num_draft if num_draft is not None else drafts * k)
    acceptance = (accepted / drafted) if drafted > 0 else None
    return {
        "method": method,
        "drafts": drafts,
        "drafted": drafted,
        "accepted": accepted,
        "acceptance": None if acceptance is None else round(acceptance, 4),
        "accepted_per_draft": round(accepted / drafts, 3) if drafts > 0 else None,
        "histogram": hist,
    }


async def _generate(engine, tokenizer, context, data, cancel, out, lora_request=None):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from .settings import GenSettings, normalize
    from ..tools import Splitter

    start = time.perf_counter()
    requested = GenSettings(**data["settings"])
    settings = normalize(requested, context, len(tokenizer))
    multimodal = bool(getattr(getattr(engine, "model_config", None), "is_multimodal_model", False))
    prompt_out = _prompt(tokenizer, data["messages"], settings, data.get("tools"), multimodal=multimodal)
    if len(prompt_out) == 4:
        ids, fmt, prefill, mm_input = prompt_out
    else:
        ids, fmt, prefill, mm_input = (*prompt_out, None)
    max_new = min(context - len(ids), settings.max_new_tokens)
    if max_new <= 0:
        raise ValueError(f"The prompt has {len(ids)} tokens and the context is {context}")
    split = Splitter(fmt, data.get("tools"), prefill)
    _write(out, "prefill", {"tokens": len(ids)})
    kwargs = sampling_kwargs(settings, max_new, tokenizer)
    constraint_skipped = None
    if settings.constraint:
        so = _structured_outputs(settings.constraint)
        if so is not None:
            kwargs["structured_outputs"] = so
        else:
            constraint_skipped = "This constraint type is unavailable on vLLM"
    params = SamplingParams(**kwargs, output_kind=RequestOutputKind.DELTA)
    spec_cfg = getattr(getattr(engine, "vllm_config", None), "speculative_config", None)
    request_id = uuid4().hex
    finished, finish, ttft, count = False, "stop", 0., 0
    stop_sequence = None
    spec_metrics = None
    gen_kwargs = {"lora_request": lora_request} if lora_request is not None else {}
    engine_input = mm_input if mm_input is not None else {"prompt_token_ids": ids}
    async with aclosing(engine.generate(engine_input, params, request_id, **gen_kwargs)) as stream:
        next_output = asyncio.create_task(anext(stream, None))
        try:
            while not finished and not cancel.exists():
                done, _ = await asyncio.wait((next_output,), timeout=.10)
                if not done:
                    continue
                row = next_output.result()
                if row is None:
                    break
                for completion in row.outputs:
                    if completion.token_ids and not ttft:
                        ttft = time.perf_counter() - start
                    count += len(completion.token_ids)
                    if getattr(completion, "spec_decode_metrics", None) is not None:
                        spec_metrics = completion.spec_decode_metrics
                    for kind, value in split.feed(completion.text):
                        if kind != "tool":
                            _write(out, kind, value)
                    finish = completion.finish_reason or finish
                    if isinstance(completion.stop_reason, str):
                        stop_sequence = completion.stop_reason
                finished = row.finished
                if not finished:
                    next_output = asyncio.create_task(anext(stream, None))
        finally:
            if not finished:
                next_output.cancel()
                await asyncio.gather(next_output, return_exceptions=True)
                await engine.abort(request_id)
    for kind, value in split.finish():
        if kind != "tool":
            _write(out, kind, value)
    elapsed = time.perf_counter() - start
    finish = "cancelled" if cancel.exists() else "tool_calls" if split.calls else finish
    skipped = _settings_skipped(settings)
    if constraint_skipped:
        skipped["constraint"] = constraint_skipped
    effective = dict(asdict(settings), max_new_tokens=max_new)
    effective.update(temperature=kwargs["temperature"], top_p=kwargs["top_p"])
    effective.update(dict.fromkeys(skipped))
    spec_stats = _summarize_spec_metrics(spec_metrics, spec_cfg) if spec_cfg is not None else None
    _write(out, "stats", dict(prompt_tokens=len(ids), completion_tokens=count, finish=finish, total_s=elapsed,
                              ttft=ttft, tps=(count-1)/(elapsed-ttft) if count > 1 and elapsed > ttft else 0.,
                              speculative=spec_stats,
                              unavailable=skipped, requested=asdict(requested), effective=effective))
    _write(out, "done", dict(text=split.text, reasoning=split.reasoning, calls=split.calls, finish=finish,
                             prompt_tokens=len(ids), completion_tokens=count, ttft=ttft, total_s=elapsed,
                             stop_sequence=stop_sequence, model=engine.model_config.model, runtime="vllm"))


def _worker_facts(worker):
    from collections import Counter
    import torch

    kernels = Counter()
    for layer in worker.model_runner.model.modules():
        method = getattr(layer, "quant_method", None)
        if method is not None:
            scheme = getattr(layer, "scheme", method)
            kernel = (getattr(scheme, "linear_kernel", None) or getattr(scheme, "fp8_linear", None)
                      or getattr(scheme, "fp8_linear_kernel", None))
            kernels[type(kernel if kernel is not None else scheme).__name__] += 1
    return dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(), linear_kernels=dict(kernels))


async def _measure(engine, tokenizer, context, data, cancel):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    if cancel.exists():
        raise InterruptedError("Measurement cancelled")
    ids = tokenizer.encode(data["prompt"], add_special_tokens=False)
    filler = tokenizer.encode(" Pack my box with five dozen liquor jugs.", add_special_tokens=False)

    async def run(prompt, n, started):
        params = SamplingParams(temperature=0, max_tokens=n, ignore_eos=True, detokenize=False,
                                output_kind=RequestOutputKind.DELTA)
        rid, first, count, cached = uuid4().hex, None, 0, 0
        spec = None
        async with aclosing(engine.generate({"prompt_token_ids": prompt}, params, rid)) as stream:
            async for step in stream:
                if cancel.exists():
                    await engine.abort(rid)
                    raise InterruptedError("Measurement cancelled")
                cached = max(cached, step.num_cached_tokens or 0)
                spec = next((c.spec_decode_metrics for c in step.outputs if c.spec_decode_metrics is not None), spec)
                added = sum(len(c.token_ids) for c in step.outputs)
                if added and first is None:
                    first = time.perf_counter()
                count += added
        end = time.perf_counter()
        if count != n or first is None:
            raise ValueError(f"vLLM returned {count} of {n} tokens")
        accepted = (sum(i * visits for i, visits in enumerate(spec.histogram)) / sum(spec.histogram)
                    if spec and sum(spec.histogram) else None)
        return dict(tokens=count, prompt_tokens=len(prompt), cached_tokens=cached, ttft_s=first - started,
                    wall_s=end - started, decode_tok_s=(n - 1) / (end - first) if n > 1 else None,
                    accepted_draft_tokens_per_step=accepted, speculative=asdict(spec) if spec is not None else None)

    async def batch(size, n):
        started = time.perf_counter()
        rows = await asyncio.gather(*(run([*ids, *tokenizer.encode(f" ({i})", add_special_tokens=False)], n,
                                          started) for i in range(size)))
        return dict(requests=rows, decode_tok_s=sum(r["tokens"] - 1 for r in rows)
                    / (max(r["wall_s"] for r in rows) - min(r["ttft_s"] for r in rows)))

    decode = {str(size): await batch(size, data["tokens"]) for size in (1, 8)}
    prefill = {}
    contexts = () if data.get("decode_only") else (1024, 16384, *data.get("context_probe", ()))
    for n in dict.fromkeys(contexts):
        if context <= n:
            prefill[str(n)] = dict(status="does_not_fit")
            continue
        await engine.reset_prefix_cache()
        tokens = (filler * ((n + len(filler) - 1) // len(filler)))[:n]
        row = await run(tokens, 1, time.perf_counter())
        row["prefill_to_first_token_tok_s"] = (n - row["cached_tokens"]) / row["ttft_s"]
        prefill[str(n)] = row
    return dict(decode=decode, prefill=prefill, gpu=await engine.collective_rpc("bistro_worker_facts", timeout=15))


def _greedy_result(reference, actual):
    first = next((i for i, (a, b) in enumerate(zip(reference, actual)) if a != b),
                 min(len(reference), len(actual)) if len(reference) != len(actual) else None)
    departure = (None if first is None else
                 dict(index=first, reference=reference[first] if first < len(reference) else None,
                      candidate=actual[first] if first < len(actual) else None))
    return dict(greedy_exact=departure is None, first_departure=departure,
                reference_tokens=len(reference), candidate_tokens=len(actual))


async def _greedy(engine, tokenizer, data, cancel):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from .settings import GenSettings

    settings = GenSettings(temperature=0, reasoning="off")
    messages = [{"role": "user", "content": data["prompt"]}]
    ids = _prompt(tokenizer, messages, settings)[0]
    params = SamplingParams(temperature=0, max_tokens=data["tokens"], ignore_eos=True, detokenize=False,
                            output_kind=RequestOutputKind.FINAL_ONLY)
    rid = uuid4().hex
    async with aclosing(engine.generate({"prompt_token_ids": ids}, params, rid)) as stream:
        async for row in stream:
            if cancel.exists():
                await engine.abort(rid)
                raise InterruptedError("Greedy run cancelled")
            if row.finished:
                output, = row.outputs
                tokens = list(output.token_ids)
                if len(tokens) != data["tokens"]:
                    raise ValueError("Incomplete greedy stream")
                metrics = output.spec_decode_metrics
                return dict(prompt=ids, tokens=tokens, speculative=asdict(metrics) if metrics else None)
    raise ValueError("Missing greedy stream")


async def _parity(engine, tokenizer, root, data, cancel):
    import numpy as np
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from ..tuner import alignment_receipt, compare_alignment

    prefix_tokens = data.get("prefix_tokens", 0)
    archive = root / f"s1-reference-{int(prefix_tokens)}.npz"
    prompt = tokenizer.encode(data["prompt"], add_special_tokens=False)
    if prefix_tokens:
        filler = tokenizer.encode(" Pack my box with five dozen liquor jugs.", add_special_tokens=False)
        prompt = (filler * ((prefix_tokens + len(filler) - 1) // len(filler)))[:prefix_tokens] + prompt
    reference = None
    if data["role"] == "candidate":
        with np.load(archive) as material:
            if prompt != material["prompt"].tolist():
                raise ValueError("Candidate and reference tokenize differently")
            forced, reference = material["tokens"].tolist(), material["logprobs"]
    else:
        forced = None
    exact = bool(data.get("exact"))
    params = SamplingParams(temperature=0., max_tokens=len(forced) if forced else 16, ignore_eos=True,
                            logprobs=-1, flat_logprobs=True, detokenize=False,
                            trace_decode_token_ids=None if exact else forced,
                            output_kind=RequestOutputKind.FINAL_ONLY)
    rid, reading = uuid4().hex, None
    async with aclosing(engine.generate({"prompt_token_ids": prompt}, params, rid)) as stream:
        async for row in stream:
            if cancel.exists():
                await engine.abort(rid)
                raise InterruptedError("Parity run cancelled")
            if row.finished:
                (reading,) = row.outputs
    if reading is None:
        raise ValueError("Missing teacher-forced probabilities")
    if exact and list(reading.token_ids) != forced:
        return dict(passes_speed_study_oracle=False, greedy_exact=False, reference_tokens=len(forced))
    logprobs = reading.logprobs
    vocab = engine.model_config.get_vocab_size()
    rows = np.full((len(logprobs), vocab), -np.inf, dtype=np.float32)
    for index, (start, stop) in enumerate(zip(logprobs.start_indices, logprobs.end_indices, strict=True)):
        tokens = logprobs.token_ids[start:stop]
        rows[index, tokens] = logprobs.logprobs[start:stop]
    if reference is None:
        np.savez_compressed(archive, prompt=prompt, tokens=list(reading.token_ids), logprobs=rows)
        return dict(status="reference", rows=len(rows))
    if list(reading.token_ids) != forced or reference.shape != rows.shape:
        raise ValueError("Trace replay did not preserve the reference history and tensor shape")
    # Remove model-padding tokens which have zero probability throughout both runs.
    keep = ~(np.isneginf(rows).all(0) & np.isneginf(reference).all(0))
    verdict = alignment_receipt(compare_alignment(reference[:, keep], rows[:, keep]))
    verdict["top1_floor"] = .80 if prefix_tokens >= 16384 else .90
    verdict["passes_speed_study_oracle"] = verdict["aligned"] and (verdict["top1_agree"] or 0.) >= verdict["top1_floor"]
    if exact:
        verdict["greedy_exact"] = True
    verdict["rows"] = len(rows)
    return verdict


def _audit_mark(root, phase):
    with (root / "s1-triton-events.jsonl").open("a") as stream:
        stream.write(json.dumps(dict(phase=phase, at=time.monotonic())) + "\n")


def main(root):
    # The engine and its GPU children log to stdout. Keep JSON IPC on the original fd.
    import traceback

    with os.fdopen(os.dup(1), "w", encoding="utf-8") as out, asyncio.Runner() as runner:
        os.dup2(2, 1)
        engine = tokenizer = lora_request = receipt = study = None
        try:
            for line in sys.stdin:
                row = json.loads(line)
                action, data, cancel = row["name"], row["data"], Path(row["cancel"])
                try:
                    result = None
                    if action == "load":
                        study = data.get("study")
                        engine, tokenizer, lora_request, receipt = runner.run(_load(data["spec"], study, root, out))
                        result = receipt
                    elif action == "tokens":
                        value = data["value"]
                        result = (len(tokenizer.encode(value, add_special_tokens=False)) if isinstance(value, str)
                                  else len(_prompt(tokenizer, value)[0]))
                    elif action == "generate":
                        if study and study.get("audit"):
                            _audit_mark(root, "chat_start")
                        runner.run(_generate(engine, tokenizer, receipt["context"], data, cancel, out, lora_request=lora_request))
                        if study and study.get("audit"):
                            _audit_mark(root, "chat_end")
                    elif action == "vllm_measure" and study:
                        if study.get("audit"):
                            _audit_mark(root, "bench_start")
                        result = runner.run(_measure(engine, tokenizer, receipt["context"], data, cancel))
                        if study.get("audit"):
                            _audit_mark(root, "bench_end")
                    elif action == "vllm_env_export" and study and study.get("save_environment"):
                        env = receipt["execution"]["vllm"]["environment"]
                        source = root / "s1-vllm" / env["directory"]
                        result = _pack_environment(root / "vllm-env-out.tgz", source, env["key"])
                    elif action == "vllm_parity" and study and study.get("parity"):
                        result = runner.run(_parity(engine, tokenizer, root, data, cancel))
                    elif action == "vllm_parity" and study and study.get("greedy"):
                        if study.get("audit"):
                            _audit_mark(root, "greedy_start")
                        result = runner.run(_greedy(engine, tokenizer, data, cancel))
                        if study.get("audit"):
                            _audit_mark(root, "greedy_end")
                    else:
                        raise ValueError(f"Unknown vLLM request {action}")
                    _write(out, "end", result)
                except Unsupported as exc:
                    _write(out, "unsupported", str(exc))
                except Exception as exc:
                    traceback.print_exc()
                    _write(out, "error", f"{type(exc).__name__}: {exc}")
        finally:
            if engine is not None:
                engine.shutdown()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
