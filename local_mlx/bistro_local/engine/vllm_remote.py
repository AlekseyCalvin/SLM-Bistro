"""Run a pinned vLLM engine inside the leased CUDA worker."""
from __future__ import annotations

import asyncio
from contextlib import aclosing
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import platform
from queue import Empty, Queue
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


class Unsupported(ValueError):
    """An explicit mismatch between the request and vLLM's load contract."""


def eligible(spec):
    kv = spec.kv
    return (spec.backend == "torch-cuda" and spec.precision in ("keep", "auto", "bf16", "fp16", "float16", "bfloat16")
            and not spec.compile and not spec.adapters and not spec.gguf_file and spec.kernel_policy == "builtin"
            and spec.attention in ("auto", "sdpa")
            and (spec.speculative or {}).get("mode", "off") == "off"
            and not any(spec.offload.get(k) for k in ("enabled", "expert", "resident_layers"))
            and kv.get("format", "full") in ("full", "auto", "fp8")
            and not any(kv.get(k) for k in ("window", "host_offload", "resident_tokens", "disk")))


def engine_options(spec, config, capability, *, study=None):
    """Resolve the effective GPU path from architecture and serialized weight format."""
    study = study or {}
    arch = config.get("architectures") or []
    loop = _LOOP_ARCH in arch
    if loop and capability < (8, 9):
        raise Unsupported("SenseNova-Loop FP8 requires an SM89 or newer GPU")
    checkpoint = config.get("quantization_config") or {}
    cmethod = checkpoint.get("quant_method")
    dtype = {"bf16": "bfloat16", "fp16": "float16"}.get(spec.precision, spec.precision)
    if dtype in ("keep", "auto"):
        dtype = "float16" if capability < (8, 0) else "bfloat16"
    if capability < (8, 0) and dtype == "bfloat16":
        raise Unsupported("This GPU does not support BF16")
    options = dict(model=spec.repo, revision=spec.revision or None, trust_remote_code=spec.trust_remote_code,
                   dtype=dtype, load_format="safetensors", safetensors_load_strategy="lazy",
                   max_model_len=-1, gpu_memory_utilization=.90,
                   enable_chunked_prefill=True, enable_prefix_caching=bool(spec.kv.get("reuse", True)),
                   max_num_seqs=8, max_num_batched_tokens=2048,
                   compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY",
                                       "cudagraph_capture_sizes": [1, 2, 4, 8]},
                   generation_config="vllm", disable_log_stats=True)
    # A new FP8 KV format is a separate candidate with its own decode oracle.
    # The study override is accessible only to the VM-side test driver.
    if study.get("kv_fp8"):
        if capability < (8, 9):
            raise Unsupported("The FP8 KV trial requires SM89 or newer")
        options.update(kv_cache_dtype="fp8_e4m3", attention_backend="TRITON_ATTN")
    elif spec.kv.get("format") == "fp8":
        raise Unsupported("FP8 KV has no approved alignment receipt for this load")
    if loop or capability < (8, 0):
        options["attention_backend"] = "TRITON_ATTN"
    if study.get("triton_attention"):
        options["attention_backend"] = "TRITON_ATTN"
    if arch == ["Qwen3_5ForConditionalGeneration"] or loop:
        options["language_model_only"] = True
    if loop:
        options["kernel_config"] = {"linear_backend_per_quant": {"fp8_block_w8a8": "triton"}}
    elif cmethod == "compressed-tensors" and capability < (8, 0):
        options["kernel_config"] = {"linear_backend_per_quant": {"w8a16_fp8": "marlin"}}
    elif cmethod == "compressed-tensors" and capability == (8, 9):
        options["kernel_config"] = {"linear_backend_per_quant": {"fp8_w8a8": "cutlass"}}
    if not checkpoint and capability >= (8, 9) and dtype in ("float16", "bfloat16"):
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
    if study.get("speculative") and not loop:
        options["speculative_config"] = study["speculative"]
    if study.get("eager"):
        options["enforce_eager"] = True
        options["compilation_config"] = {"mode": 0, "cudagraph_mode": "NONE"}
    return options


def _pip(*args):
    subprocess.run([sys.executable, "-m", "pip", "--disable-pip-version-check", *args],
                   stdin=subprocess.DEVNULL, check=True,
                   env={**os.environ, "PIP_BREAK_SYSTEM_PACKAGES": "1", "PIP_ROOT_USER_ACTION": "ignore"})


def _wheel_dependencies(package_dir):
    """Resolve missing wheels around the image's held numerical libraries."""
    from importlib import metadata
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
    if missing:
        with tempfile.TemporaryDirectory(prefix="bistro-vllm-deps-") as directory:
            constraints = Path(directory) / "hold.txt"
            constraints.write_text("".join(f"{k}=={v}\n" for k, v in hold.items()))
            _pip("install", "-q", "--only-binary=:all:", "-c", str(constraints), *missing)
    # Packages such as nvidia-cutlass-dsl become importable through .pth files, which Python reads only at
    # start-up. Process them now so this worker and the engine processes it forks can import them.
    import site
    for directory in site.getsitepackages():
        site.addsitedir(directory)


def _prepare(root, loop, mtp_fused=False):
    from importlib import invalidate_caches
    from urllib.request import urlopen

    suffix = "-mtp-fused" if mtp_fused else ""
    dest = root / ((LOOP if loop else BASE) + suffix)
    if not dest.is_dir():
        root.mkdir(parents=True, exist_ok=True)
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
    _wheel_dependencies(dest)
    sys.path.insert(0, str(dest))
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (str(dest), os.environ.get("PYTHONPATH"))))
    invalidate_caches()
    return LOOP if loop else BASE


_PLUGIN_FLAGS = ("BISTRO_VLLM_TURING_QUANT", "BISTRO_VLLM_FATURING", "BISTRO_VLLM_C_NORM", "BISTRO_VLLM_MTP_SHARED_VOCAB")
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
    """vLLM worker extension: measurements read the worker's facts by method name.

    vLLM serializes RPCs with msgspec, so a function can't be sent to the worker.
    """

    def bistro_worker_facts(self):
        return _worker_facts(self)


def _plugin_entry(root):
    dist = root / "bistro_vllm_plugins-1.dist-info"
    dist.mkdir(exist_ok=True)
    (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: bistro-vllm-plugins\nVersion: 1\n")
    (dist / "entry_points.txt").write_text(
        "[vllm.general_plugins]\nbistro_cuda = bistro_local.engine.vllm_remote:_load_plugins\n")


def _load_plugins():
    """Entry point for the frontend, registry subprocess and GPU worker."""
    if os.environ.get("BISTRO_VLLM_C_NORM"):
        _vllm_c_norm()
    if os.environ.get("BISTRO_VLLM_MTP_SHARED_VOCAB"):
        _mtp_shared_vocab()
    if os.environ.get("BISTRO_VLLM_TURING_QUANT"):
        from bistro_fp8_w8a16_turing.vllm_adapter import register

        register()
    if os.environ.get("BISTRO_VLLM_FATURING"):
        from bistro_faturing import register_vllm

        register_vllm()


def _enable_turing_plugins(root, study, options):
    wheel = study.get("faturing")
    if wheel:
        if not wheel.startswith("https://github.com/AlekseyCalvin/FATuring_v2_bistro/releases/download/") or not wheel.endswith(".whl"):
            raise ValueError("Use the prebuilt FATuring release wheel")
        _pip("install", "-q", "--no-deps", "--only-binary=:all:", wheel)
        os.environ["BISTRO_VLLM_FATURING"] = "1"
        from bistro_faturing import register_vllm

        options["attention_backend"] = register_vllm()
    if study.get("turing_w8a16"):
        os.environ["BISTRO_VLLM_TURING_QUANT"] = "1"
        options.pop("kernel_config", None)  # The compressed-tensors scheme forces its kernel.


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
PUBLISHED_TRITON = ("AlekseyCalvin/bistro-vllm-triton", "fea7b13dab107ac36bb883b900d06b019895718b")


def _triton_cache(root, runtime, capability, torch, options, repo, revision):
    from . import compile_cache
    from ..remote_env import package_version

    # The cache holds generated Triton code and launchers. Its key is everything that decides which kernels compile:
    # interpreter, CUDA runtime, GPU, Triton, the engine options and the plugin switches. Session paths are left out.
    plugins = {flag: os.environ.get(flag, "") for flag in _PLUGIN_FLAGS}
    engine = json.loads(json.dumps(options, sort_keys=True, default=str).replace(str(root), "<root>"))
    identity = [2, runtime, repo, revision, capability, str(torch.__version__), torch.version.cuda,
                torch.cuda.get_device_name(), platform.machine(), platform.libc_ver(),
                sys.implementation.cache_tag, package_version("triton"), engine, plugins]
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    directory = root / "s1-triton" / key
    source, origin = root / "vllm-triton-in.tgz", None
    if not directory.exists() and not source.is_file() and PUBLISHED_TRITON[1]:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError

        try:
            source = Path(hf_hub_download(PUBLISHED_TRITON[0], f"{key}.tgz", revision=PUBLISHED_TRITON[1]))
            origin = "published"
        except EntryNotFoundError:
            pass
    if not directory.exists() and source.is_file():
        try:
            if compile_cache.restore(source, directory, key):
                origin = origin or "carried"
        except (OSError, ValueError, tarfile.TarError):
            origin = None
    os.environ["TRITON_CACHE_DIR"] = str(directory / "triton")
    return dict(key=key, carried=origin is not None, origin=origin,
                allocated_bytes=compile_cache.allocated_bytes(directory))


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


def _prompt(tokenizer, messages, settings=None, tools=None):
    from .prompt import render
    from ..media import has_media

    if has_media(messages):
        raise Unsupported("This GPU route serves text chat. Select the Transformers route for media.")
    opts = dict(settings.template_kwargs or {}) if settings else {}
    if settings and settings.reasoning in ("on", "off"):
        opts["enable_thinking"] = settings.reasoning == "on"
    prompt, fmt, prefill = render(tokenizer, messages, tools, template_kwargs=opts)
    bos = getattr(tokenizer, "bos_token", None)
    ids = tokenizer.encode(prompt, add_special_tokens=bos is None or not prompt.startswith(bos))
    return ids, fmt, prefill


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
    from .rpc import LoadSpec

    spec = LoadSpec(**row)
    study = study or {}
    started = time.perf_counter()
    if (sys.platform != "linux" or platform.machine() != "x86_64" or torch.version.cuda != "13.0"
            or torch.__version__.partition("+")[0] not in ("2.14.0", "2.14.1")):
        raise Unsupported("The pinned vLLM wheel needs Linux x86-64 with Torch 2.14 and CUDA 13.0")
    cfg = json.loads(subprocess.check_output([
        sys.executable, "-B", "-c",
        "from huggingface_hub import hf_hub_download; import sys; "
        "print(open(hf_hub_download(sys.argv[1], 'config.json', revision=sys.argv[2] or None)).read())",
        spec.repo, spec.revision,
    ]))
    capability = torch.cuda.get_device_capability()
    if capability < (7, 5):
        raise Unsupported("vLLM's CUDA inference route requires SM75 or newer")
    loop = _LOOP_ARCH in (cfg.get("architectures") or [])
    options = engine_options(spec, cfg, capability, study=study)
    if (cfg.get("vision_config") or cfg.get("audio_config")) and not options.get("language_model_only"):
        raise Unsupported("This checkpoint's multimodal inputs use the Transformers worker")
    # The weights download while the wheels install: on a fresh VM the Hub transfer is most of the load.
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    download = subprocess.Popen([
        sys.executable, "-B", "-c",
        "from huggingface_hub import snapshot_download; import sys; "
        "snapshot_download(sys.argv[1], revision=sys.argv[2] or None, "
        "allow_patterns=['*.json', '*.safetensors', '*.jinja', '*.txt', '*.model', '*.tiktoken'])",
        spec.repo, spec.revision], stdin=subprocess.DEVNULL)
    _write(out, "activity", {"text": "Preparing vLLM wheels on the Compute machine", "stage": "setup"})
    try:
        runtime = _prepare(root / "s1-vllm", loop, mtp_fused=bool(study.get("mtp_fused")))
    except (OSError, ImportError, subprocess.CalledProcessError) as exc:
        download.kill()
        raise Unsupported(f"The pinned vLLM runtime could not be prepared ({type(exc).__name__})") from exc
    _write(out, "activity", {"text": "Downloading the weights on the Compute machine", "stage": "download"})
    if await asyncio.to_thread(download.wait):
        raise RuntimeError("The checkpoint download failed on the Compute machine")
    download_s = time.perf_counter() - started
    if capability == (7, 5):
        _enable_turing_plugins(root, study, options)
    if not _flashinfer_cache(capability, torch):
        os.environ["BISTRO_VLLM_C_NORM"] = "1"
    if study.get("mtp"):
        os.environ["BISTRO_VLLM_MTP_SHARED_VOCAB"] = "1"
    if any(os.environ.get(flag) for flag in _PLUGIN_FLAGS):
        _plugin_entry(root)
    options["worker_extension_cls"] = "bistro_local.engine.vllm_remote.WorkerFacts"
    if study.get("mtp"):
        if spec.repo != "Sohailhosseini/Ornith-1.5-9B-FP8":
            raise Unsupported("The pinned MTP draft was loaded from Ornith's matching base model")
        options["speculative_config"] = {"method": "mtp", "model": _ornith_mtp(root), "num_speculative_tokens": 2}
        # The artifact contains every MTP tensor. vLLM aliases the missing
        # embedding and head from the trunk after loading the predictor.
        options["speculative_config"]["draft_load_config"] = {
            "load_format": "safetensors", "model_loader_extra_config": {"enable_weights_track": False}}
    cache = _triton_cache(root, runtime, capability, torch, options, spec.repo, spec.revision)
    setup_s = time.perf_counter() - started
    try:
        from vllm import ModelRegistry
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM
    except (OSError, ImportError) as exc:
        raise Unsupported(f"vLLM's prebuilt extensions could not load: {exc}") from exc

    if not set(cfg.get("architectures") or ()) & set(ModelRegistry.get_supported_archs()):
        raise Unsupported("vLLM does not register this checkpoint architecture")
    args = AsyncEngineArgs(**options)
    config = args.create_engine_config()
    if config.model_config.runner_type != "generate":
        raise Unsupported("This vLLM model does not implement text generation")
    _write(out, "stage", {"stage": "load"})
    ready = time.perf_counter()
    engine = AsyncLLM.from_vllm_config(config, disable_log_stats=args.disable_log_stats)
    activation = config.model_config.dtype
    limit = config.model_config.max_model_len
    tokenizer = engine.get_tokenizer()
    kv = dict(scheme=config.cache_config.cache_dtype, reuse=config.cache_config.enable_prefix_caching)
    context = min(limit, spec.context or limit)
    kernel_routes = options.get("kernel_config", {}).get("linear_backend_per_quant", {})
    quant = options.get("quantization") or config.model_config.quantization or "none"
    execution = dict(compile="off", attention=options.get("attention_backend", "auto"),
                     cuda_graph=options["compilation_config"]["cudagraph_mode"],
                     speculative=options.get("speculative_config", {}),
                     adapters=[], unavailable=({"media": "This route loads the text decoder for chat."}
                                               if options.get("language_model_only") else {}),
                     vllm=dict(revision=runtime, quantization=quant, download_done_s=download_s, linear_backend_per_quant=kernel_routes,
                               setup_s=setup_s, engine_start_s=time.perf_counter() - ready,
                               profiled_context=limit, capability=list(capability),
                               torch=str(torch.__version__), python=sys.version.split()[0], cuda=torch.version.cuda,
                               prefix_cache=kv["reuse"], chunked_prefill=True, triton_cache=cache))
    dtype = str(activation).removeprefix("torch.")
    return engine, tokenizer, dict(loaded=True, backend="vllm-cuda", name=spec.repo.split("/")[-1],
                                   repo=spec.repo, path=spec.repo, precision=dtype, context=context, kv=kv,
                                   memory={}, spec=row, execution=execution,
                                   effective=dict(row, backend="vllm-cuda", context=context, precision=dtype,
                                                  kv=kv, compile=False, attention=execution["attention"]))


def _settings_skipped(settings):
    from .settings import GenSettings

    supported = {"max_new_tokens", "min_new_tokens", "temperature", "top_p", "top_k", "min_p",
                 "repetition_penalty", "presence_penalty", "frequency_penalty", "ignore_eos", "seed",
                 "stop", "logit_bias", "banned_strings", "reasoning", "template_kwargs"}
    return {name: "This setting is unavailable on vLLM" for name, prior in asdict(GenSettings()).items()
            if name not in supported and getattr(settings, name) != prior}


async def _generate(engine, tokenizer, context, data, cancel, out):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from .settings import GenSettings, normalize
    from ..tools import Splitter

    start = time.perf_counter()
    requested = GenSettings(**data["settings"])
    settings = normalize(requested, context, len(tokenizer))
    ids, fmt, prefill = _prompt(tokenizer, data["messages"], settings, data.get("tools"))
    max_new = min(context - len(ids), settings.max_new_tokens)
    if max_new <= 0:
        raise ValueError(f"The prompt has {len(ids)} tokens and the context is {context}")
    split = Splitter(fmt, data.get("tools"), prefill)
    _write(out, "prefill", {"tokens": len(ids)})
    kwargs = sampling_kwargs(settings, max_new, tokenizer)
    params = SamplingParams(**kwargs, output_kind=RequestOutputKind.DELTA)
    request_id = uuid4().hex
    finished, finish, ttft, count = False, "stop", 0., 0
    stop_sequence = None
    async with aclosing(engine.generate({"prompt_token_ids": ids}, params, request_id)) as stream:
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
    effective = dict(asdict(settings), max_new_tokens=max_new)
    effective.update(temperature=kwargs["temperature"], top_p=kwargs["top_p"])
    effective.update(dict.fromkeys(skipped))
    _write(out, "stats", dict(prompt_tokens=len(ids), completion_tokens=count, finish=finish, total_s=elapsed,
                              ttft=ttft, tps=(count-1)/(elapsed-ttft) if count > 1 and elapsed > ttft else 0.,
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
        if engine.vllm_config.speculative_config is not None:
            params.per_request_spec_decode_metrics = "summary"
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
    for n in tuple(dict.fromkeys((1024, 16384, *(data.get("context_probe", ()) or ())))):
        if context <= n:
            prefill[str(n)] = dict(status="does_not_fit")
            continue
        await engine.reset_prefix_cache()
        tokens = (filler * ((n + len(filler) - 1) // len(filler)))[:n]
        row = await run(tokens, 1, time.perf_counter())
        row["prefill_to_first_token_tok_s"] = (n - row["cached_tokens"]) / row["ttft_s"]
        prefill[str(n)] = row
    return dict(decode=decode, prefill=prefill, gpu=await engine.collective_rpc("bistro_worker_facts", timeout=15))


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


def main(root):
    # The engine and its GPU children log to stdout. Keep JSON IPC on the original fd.
    import traceback

    with os.fdopen(os.dup(1), "w", encoding="utf-8") as out, asyncio.Runner() as runner:
        os.dup2(2, 1)
        engine = tokenizer = receipt = study = None
        try:
            for line in sys.stdin:
                row = json.loads(line)
                action, data, cancel = row["name"], row["data"], Path(row["cancel"])
                try:
                    result = None
                    if action == "load":
                        study = data.get("study")
                        engine, tokenizer, receipt = runner.run(_load(data["spec"], study, root, out))
                        result = receipt
                    elif action == "tokens":
                        value = data["value"]
                        result = (len(tokenizer.encode(value, add_special_tokens=False)) if isinstance(value, str)
                                  else len(_prompt(tokenizer, value)[0]))
                    elif action == "generate":
                        runner.run(_generate(engine, tokenizer, receipt["context"], data, cancel, out))
                    elif action == "vllm_measure" and study:
                        result = runner.run(_measure(engine, tokenizer, receipt["context"], data, cancel))
                    elif action == "vllm_parity" and study and study.get("parity"):
                        result = runner.run(_parity(engine, tokenizer, root, data, cancel))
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
