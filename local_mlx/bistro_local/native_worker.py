"""Private NDJSON worker for the independently locked native MLX application layer.

Only the stdin reader is concurrent; model loads, Metal operations and decoding stay on the main worker thread.
Diagnostics use stderr, never the protocol pipe. Closing stdin or cancelling a request releases its generator.
"""
from __future__ import annotations

import base64
import contextlib
import dataclasses
import gc
import importlib.metadata
import json
import queue
import sys
import tempfile
import threading
import time
from pathlib import Path

from . import media

MODEL = PROCESSOR = None
OFFLOAD = None
CONFIG = {}
MEMORY = {}
STOP = threading.Event()
WIRED_BYTES = 0


@contextlib.contextmanager
def respecting_wired_limit(model, streams=None):
    """mlx-vlm normally raises the wired cap to the whole GPU working set. Keep Bistro's explicit choice."""
    global WIRED_BYTES
    import mlx.core as mx
    if not mx.metal.is_available():
        yield
        return
    recommended = mx.device_info().get("max_recommended_working_set_size", 0)
    WIRED_BYTES = {"off": 0, "model": min(mx.get_active_memory(), recommended),
                   "recommended": recommended}.get(MEMORY.get("wired", "off"), 0)
    previous = mx.set_wired_limit(int(WIRED_BYTES))
    try:
        yield
    finally:
        for stream in streams or [None]:
            mx.synchronize(stream) if stream is not None else mx.synchronize()
        mx.set_wired_limit(previous)


class ImageBoundary:
    """Old composite processors forward text kwargs to their image component. Respect its declared image API."""
    TEXT_KEYS = {"padding", "padding_side", "truncation", "max_length", "add_special_tokens"}

    def __init__(self, processor):
        self.processor = processor

    def __getattr__(self, name):
        return getattr(self.processor, name)

    def __call__(self, *args, **kwargs):
        valid = getattr(self.processor, "valid_kwargs", None)
        if valid is not None:
            names = set(getattr(valid, "__annotations__", {}))
            if dataclasses.is_dataclass(valid):
                names.update(f.name for f in dataclasses.fields(valid))
            if names:
                kwargs = {k: v for k, v in kwargs.items() if k not in self.TEXT_KEYS or k in names}
        return self.processor(*args, **kwargs)


def versions():
    return {name: importlib.metadata.version(name) for name in ("mlx", "mlx-lm", "mlx-vlm", "transformers",
                                                               "pydantic", "starlette", "fastapi")}


def materialize(module):
    import mlx.core as mx
    from .progress import stage
    # Bound individual evals, including vision/audio towers, before one final evaluation of aliases/rest.
    def visit(m):
        children = list(m.children().values())
        if not children:
            mx.eval(m.parameters())
        else:
            def descend(value):
                if hasattr(value, "children"):
                    visit(value)
                elif isinstance(value, (list, tuple)):
                    for item in value:
                        descend(item)
                elif isinstance(value, dict):
                    for item in value.values():
                        descend(item)
            for value in children:
                descend(value)
    stage("weights",total=None,unit="modules")
    visit(module)
    mx.eval(module.parameters())


def patch_lfm3_head():
    """An untied LFM3 head is sometimes saved as `model.lm_head.weight` (inside the backbone's namespace) rather than
    `lm_head.weight`; mlx-vlm's sanitize then files it under `language_model.model.lm_head` and the load fails with
    a parameter not in the model. Move it to the top-level name when the config says the head is untied."""
    try:
        from mlx_vlm.models.lfm3 import lfm3 as L
    except Exception:
        return
    cls = getattr(L, "Model", None)
    if cls is None or getattr(cls, "_bistro_head", False):
        return
    orig = cls.sanitize

    def sanitize(self, weights):
        if not getattr(self.config, "tie_word_embeddings", True):
            weights = {("lm_head.weight" if k == "model.lm_head.weight" else k): v for k, v in weights.items()}
        return orig(self, weights)

    cls.sanitize = sanitize
    cls._bistro_head = True


def patch_layer_aliases():
    """Some LFM3 conversions name the short-convolution layers `linear_attention` (text and vision configs), where
    mlx-vlm expects `conv`; the weights are the same (`conv.in_proj`, `conv.conv`, `conv.out_proj`, checked against
    LiquidAI/LFM3-VL-2B). Map the alias before mlx-vlm validates the list. A layer that is really something else
    still fails at weight loading."""
    import importlib
    aliases = {"linear_attention": "conv"}
    for mod_name, cls_name in (("mlx_vlm.models.lfm3.config", "ModelConfig"), ("mlx_vlm.models.lfm3_vl.config", "VisionConfig"),
                               ("mlx_vlm.models.lfm3_audio.config", "ModelConfig")):
        try:
            cls = getattr(importlib.import_module(mod_name), cls_name)
        except Exception:
            continue
        if getattr(cls, "_bistro_aliases", False) or not hasattr(cls, "__post_init__"):
            continue
        orig = cls.__post_init__

        def post_init(self, _orig=orig):
            lt = getattr(self, "layer_types", None)
            if isinstance(lt, list):
                self.layer_types = [aliases.get(t, t) for t in lt]
            _orig(self)

        cls.__post_init__ = post_init
        cls._bistro_aliases = True


def patch_kv_quantization():
    """mlx-vlm's uniform KV quantization calls to_quantized on every layer cache; a windowed RotatingKVCache (LFM3's
    sliding layers, Gemma's local layers) raises NotImplementedError there. Those caches hold at most a window of
    tokens, so they stay in full precision and the full-attention caches are quantized."""
    from mlx_vlm.generate import common
    if getattr(common.maybe_quantize_kv_cache, "_bistro", False):
        return
    original = common.maybe_quantize_kv_cache
    from mlx_vlm.models import cache as C

    def patched(prompt_cache, quantized_kv_start, kv_group_size, kv_bits, kv_quant_scheme=common.DEFAULT_KV_QUANT_SCHEME,
                kv_key_bits=None, kv_value_bits=None, *a, **k):
        if kv_bits is not None and kv_quant_scheme == "uniform" and kv_key_bits in (None, kv_bits) \
                and kv_value_bits in (None, kv_bits):
            for i, c in enumerate(prompt_cache):
                if isinstance(c, C.RotatingKVCache) or not hasattr(c, "to_quantized"):
                    continue
                if c.offset >= quantized_kv_start:
                    prompt_cache[i] = c.to_quantized(group_size=kv_group_size, bits=int(kv_bits))
            return
        return original(prompt_cache, quantized_kv_start, kv_group_size, kv_bits, kv_quant_scheme, kv_key_bits,
                        kv_value_bits, *a, **k)
    patched._bistro = True
    for name, module in list(sys.modules.items()):
        if name.startswith("mlx_vlm.generate") and getattr(module, "maybe_quantize_kv_cache", None) is original:
            module.maybe_quantize_kv_cache = patched


def load(request):
    global MODEL, PROCESSOR, CONFIG, OFFLOAD, MEMORY
    unload()
    from .remote_code import install
    install()
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_vlm import load as load_vlm
    from mlx_vlm.utils import load_config
    # Config and weight shims must be in place before mlx-vlm builds the model.
    patch_kv_quantization()
    patch_layer_aliases()
    patch_lfm3_head()
    from .kv_growth import install as _kv_growth
    _kv_growth()
    repo = request["source"]
    from . import progress as P
    with P._LOCK:
        P._VALUE.clear();P._VALUE.update(request.get("progress_context") or {})
    P.stage("config")
    CONFIG = load_config(repo)
    trust_code = True
    mx.set_cache_limit(int(request.get("cache_mb", 256)) << 20)
    if mx.metal.is_available():
        mx.set_wired_limit(0)   # bounded materialization must not pin the rest of the unified-memory pool
    # Lazy construction plus bounded materialization avoids one giant disk-dependent GPU command buffer.
    P.stage("build")
    if CONFIG.get("decision_types") and not any(CONFIG.get(k) for k in ("vision_config", "audio_config", "vision_tower")):
        # A text scoring head has no image processor. The generic VLM convenience loader would still try to
        # construct one when the custom model reuses a registered text model_type such as llama.
        from mlx_vlm.utils import load_model
        from transformers import AutoTokenizer
        MODEL = load_model(Path(repo), lazy=True, trust_remote_code=True)
        PROCESSOR = AutoTokenizer.from_pretrained(repo, trust_remote_code=trust_code)
    else:
        MODEL, PROCESSOR = load_vlm(repo, lazy=True, adapter_path=request.get("adapter") or None,
                                   trust_remote_code=trust_code)
    if getattr(PROCESSOR, "image_processor", None) is not None:
        PROCESSOR.image_processor = ImageBoundary(PROCESSOR.image_processor)
    dtype = {"float32": mx.float32, "float16": mx.float16, "bfloat16": mx.bfloat16}.get(request.get("dtype"))
    if dtype is None and request.get("dtype", "auto") == "auto":
        # A checkpoint saved in float32 whose config declares a 16-bit dtype runs (and quantizes) at the declared one.
        declared = str((CONFIG.get("text_config") or {}).get("dtype") or CONFIG.get("dtype") or CONFIG.get("torch_dtype") or "")
        params = [v for _, v in tree_flatten(MODEL.parameters())]
        f32 = sum(v.size for v in params if v.dtype == mx.float32)
        if declared in ("bfloat16", "float16") and f32 > 0.5 * sum(v.size for v in params):
            dtype = {"bfloat16": mx.bfloat16, "float16": mx.float16}[declared]
    if dtype is not None:
        MODEL.set_dtype(dtype)
    quant = request.get("quant") or "none"
    quant_plan, saved = None, None
    if quant.startswith("mlx ") and not CONFIG.get("quantization"):
        from .mlx_engine import _quantize
        quant_plan = _quantize(MODEL, quant, tokenizer=getattr(PROCESSOR, "tokenizer", PROCESSOR))
    if request.get("save_to") and not CONFIG.get("quantization"):
        saved = save_quantized(Path(request["save_to"]), Path(repo), request.get("artifact_precision") or quant)
    weight_bytes = sum(int(v.nbytes) for _, v in tree_flatten(MODEL.parameters()))
    from . import offload, paths
    options = request.get("memory") or {}
    MEMORY = options
    if float(options.get("memory_limit_gb", 0)) > 0:
        mx.set_memory_limit(int(float(options["memory_limit_gb"]) * 2**30))
    from mlx_vlm.generate import common
    original_wired = common.wired_limit
    for name, module in list(sys.modules.items()):
        if name.startswith("mlx_vlm.generate") and getattr(module, "wired_limit", None) is original_wired:
            module.wired_limit = respecting_wired_limit
    plan = offload.plan(MODEL, CONFIG, int(options.get("prefill", 512)), int(options.get("kv_bits", 0)),
                        int(options.get("resident_blocks", -1)), int(options.get("expert_slots", 0)),
                        int(options.get("prefetch", 1)))
    if plan.kind in ("layers", "experts"):
        import hashlib
        OFFLOAD = offload.Offload(MODEL, plan.kind)
        copies = paths.tier_dir("stream") / ("native-" + hashlib.sha256(repo.encode()).hexdigest()[:16])
        if plan.kind == "layers":
            OFFLOAD.install_layers(Path(saved or repo), copies, plan.n_resident, int(options.get("prefetch", 1)),
                                   getattr(PROCESSOR, "tokenizer", PROCESSOR))
        else:
            OFFLOAD.install_experts(Path(saved or repo), copies, plan.capacity, depth=int(options.get("prefetch", 1)))
    materialize(MODEL)
    tok = getattr(PROCESSOR, "tokenizer", PROCESSOR)
    return {"versions": versions(), "model_type": CONFIG.get("model_type"), "config": CONFIG,
            "decision_types": list(getattr(MODEL, "decision_types", ())),
            "context": CONFIG.get("max_position_embeddings") or CONFIG.get("text_config", {}).get("max_position_embeddings", 0),
            "vocab_size": getattr(tok, "vocab_size", 0),
            "weight_bytes": weight_bytes, "quant_plan": quant_plan, "saved": saved,
            "offload": OFFLOAD.summary() if OFFLOAD else "resident"}


def save_quantized(out: Path, source: Path, scheme: str) -> str | None:
    from .quantized_artifacts import mlx_save

    tok = getattr(PROCESSOR, "tokenizer", PROCESSOR)
    saved = mlx_save(MODEL, CONFIG, tok, source, str(source), scheme, out=out,
                     offer_delete=False, processor=PROCESSOR)
    return str(saved) if saved else None


def unload():
    global MODEL, PROCESSOR, CONFIG, OFFLOAD
    if OFFLOAD is not None:
        OFFLOAD.close()
        OFFLOAD = None
    MODEL = PROCESSOR = None
    CONFIG = {}
    gc.collect()
    if "mlx.core" in sys.modules:
        import mlx.core as mx
        mx.synchronize()
        mx.clear_cache()
    return {}


class Template:
    def __init__(self, records, assets):
        self.records, self.assets = records, assets

    def __getattr__(self, name):
        return getattr(getattr(PROCESSOR, "tokenizer", PROCESSOR), name)

    def apply_chat_template(self, messages, **kwargs):
        from mlx_vlm.prompt_utils import apply_chat_template
        kwargs.pop("tokenize", None)
        return apply_chat_template(PROCESSOR, CONFIG, media.restore(messages, self.records),
                                   num_images=len(self.assets["image"]), num_audios=len(self.assets["audio"]),
                                   video=self.assets["video"] or None, **kwargs)


def assets_local(assets, temp):
    result = {}
    for kind, values in assets.items():
        result[kind] = []
        for i, value in enumerate(values):
            # mlx-vlm reads image data URIs itself. Audio/video decoders need a filename.
            if value.startswith("data:") and kind != "image":
                header, encoded = value.split(",", 1)
                if ";base64" not in header or len(encoded) > 90_000_000:
                    raise ValueError("Media data must be base64 and at most 64 MiB")
                suffix = header.split("/")[-1].split(";")[0]
                if not suffix.isalnum():
                    raise ValueError("Invalid media format")
                dest = Path(temp) / f"{kind}-{i}.{suffix}"
                dest.write_bytes(base64.b64decode(encoded, validate=True))
                value = str(dest)
            result[kind].append(value)
    return result


def generate(request):
    if MODEL is None:
        raise ValueError("Load a native model before generating")
    import mlx.core as mx
    from mlx_vlm import stream_generate
    from . import tools as T
    from .engine.prompt import render
    from .structured import Constraint, Spec, model_vocab
    MEMORY.update(request.get("memory") or {})
    if "cache_mb" in MEMORY:
        mx.set_cache_limit(int(MEMORY["cache_mb"]) << 20)
    if OFFLOAD is not None and int(MEMORY.get("resident_blocks", -1)) < 0 and not MEMORY.get("expert_slots"):
        from . import headroom
        OFFLOAD.rebalance(headroom.room(gpu=True), headroom.WARN_MARGIN)
    messages, assets = media.parts(request.get("messages") or [])
    marked, records = media.mark(messages)
    proxy = Template(records, assets)
    schema = Spec.parse(request.get("response_format"))
    tools, choice = request.get("tools") or [], request.get("tool_choice")
    constrained = schema is not None and (not tools or choice == "none" or schema.kind == "structural_tag")
    tk = dict(request.get("template_kwargs") or {})
    if constrained and schema.kind != "structural_tag":
        tk["enable_thinking"] = False
    if request.get("prompt") is not None:
        prompt, fmt, prefill = request["prompt"], T.detect(proxy), ""
    else:
        prompt, fmt, prefill = render(proxy, marked, tools, choice, tk)
    splitter = T.Splitter(fmt, tools, prefill) if not constrained or schema.kind == "structural_tag" else None
    options = {k: request[k] for k in (
        "max_tokens", "temperature", "top_p", "top_k", "min_p", "repetition_penalty", "presence_penalty",
        "frequency_penalty", "seed", "prefill_step_size", "kv_bits", "kv_group_size", "max_kv_size",
        "kv_quant_scheme", "kv_key_bits", "kv_value_bits", "quantized_kv_start", "repetition_context_size",
        "thinking_budget", "skip_special_tokens") if request.get(k) is not None}
    options.setdefault("prefill_step_size", 512)
    options["enable_thinking"] = tk.get("enable_thinking", True)
    kv = request.get("kv")
    if kv:
        # The same cache formats as the text path: an explicit cache list built by engine.mlx_cache replaces
        # mlx-vlm's own equal-width quantization, so asymmetric K/V and protected edge layers apply here too.
        # Prefix pages and the live disk tier stay off until multimodal positions are checked with them.
        from mlx_vlm.models.cache import make_prompt_cache
        from .engine.mlx_cache import build
        lm = getattr(MODEL, "language_model", MODEL)
        window = int(options.get("max_kv_size") or 0)
        caches = make_prompt_cache(lm, max_kv_size=window or None)
        options["prompt_cache"] = build(lm, caches, dict(kv, backend="mlx-vlm", window=window, reuse=False,
                                                         cold_gb=0, resident_tokens=None))
        for k in ("kv_bits", "kv_group_size", "kv_quant_scheme", "kv_key_bits", "kv_value_bits", "quantized_kv_start"):
            options.pop(k, None)
    processors = []
    if constrained:
        tok = getattr(PROCESSOR, "tokenizer", PROCESSOR)
        constraint = Constraint(tok, schema, 0, model_vocab(MODEL))
        # Image/audio token expansion changes prompt length; observe the real history on the first callback.
        def processor(tokens, logits):
            if constraint.prompt_length == 0:
                constraint.prompt_length = int(tokens.size)
            return constraint(tokens, logits)
        processors.append(processor)
    lens = None
    lens_result = None
    if request.get("settings") is not None:
        from .engine.samplers import MlxLens, mlx_pipeline
        from .engine.settings import GenSettings

        gs = GenSettings(**request["settings"])
        tok = getattr(PROCESSOR, "tokenizer", PROCESSOR)
        eos = set()
        for value in (getattr(tok, "eos_token_id", None), getattr(MODEL.config, "eos_token_id", None)):
            eos.update(value if isinstance(value, (list, tuple)) else [value] if isinstance(value, int) else [])
        if gs.sampler_lens:
            lens = MlxLens()
        sampler, extra = mlx_pipeline(gs, tok, sorted(eos), lens=lens)
        options["sampler"] = sampler
        if gs.seed >= 0:
            mx.random.seed(gs.seed)
        for name in ("repetition_penalty", "presence_penalty", "frequency_penalty"):
            options.pop(name, None)
        processors.extend(extra)
    if processors:
        options["logits_processors"] = processors
    stop_filter = T.StopFilter(list(request.get("stop") or []))
    text, first, start, stats, tokens = [], None, time.perf_counter(), {}, []
    loop_guard = bool(request.get("stop_on_loop"))
    raw, looped = [], False
    from .loopguard import looping
    with tempfile.TemporaryDirectory(prefix="bistro-media-") as temp:
        local = assets_local(assets, temp)
        iterator = stream_generate(MODEL, PROCESSOR, prompt, image=local["image"] or None,
                                   audio=local["audio"] or None, video=local["video"] or None, **options)
        try:
            for result in iterator:
                if STOP.is_set():
                    break
                if first is None:
                    first = time.perf_counter()
                    yield "start", {"prompt_tokens": result.prompt_tokens}
                if result.token is not None:
                    tokens.append(int(result.token))
                piece = stop_filter.feed(result.text)
                if splitter is not None:
                    yield from splitter.feed(piece)
                elif piece:
                    text.append(piece)
                    yield "text", piece
                stats = {k: getattr(result, k, None) for k in (
                    "prompt_tokens", "generation_tokens", "peak_memory", "cached_tokens", "finish_reason")}
                if stop_filter.hit is not None:
                    break
                if loop_guard:
                    raw.append(result.text or "")
                    if len(tokens) % 128 == 0 and len(tokens) >= 512 and looping("".join(raw)[-20000:]):
                        looped = True
                        break
        finally:
            iterator.close()
        if lens is not None and tokens:
            lens_result = lens.result(tok, len(tokens) - 1)
    piece = stop_filter.flush()
    if splitter is not None:
        yield from splitter.feed(piece)
        yield from splitter.finish()
        answer, calls, reasoning = splitter.text, splitter.calls, splitter.reasoning
    else:
        text.append(piece)
        if piece:
            yield "text", piece
        answer, calls, reasoning = "".join(text), [], ""
    finish = "tool_calls" if calls else ("loop" if looped else "length" if stats.get("generation_tokens", 0) >= options.get("max_tokens", 2048)
                                         and stop_filter.hit is None else "stop")
    if schema is not None and not calls and finish != "length" and not STOP.is_set():
        schema.validate(answer)
    mx.synchronize()
    yield "done", {"text": answer, "reasoning": reasoning, "calls": calls, "finish": finish,
                   "prompt_tokens": stats.get("prompt_tokens", 0), "completion_tokens": stats.get("generation_tokens", 0),
                   "ttft": (first or time.perf_counter()) - start, "total_s": time.perf_counter() - start,
                   "peak_memory": stats.get("peak_memory", 0), "wired_bytes": WIRED_BYTES,
                   "cancelled": STOP.is_set(), "token_ids": tokens, "sampler_lens": lens_result,
                   "offload": OFFLOAD.streamer.stats() if OFFLOAD is not None and OFFLOAD.streamer is not None else None}


def decide(request):
    if MODEL is None:
        raise ValueError("Load a decision checkpoint first")
    from mlx_vlm.decision import predict
    return predict(MODEL, PROCESSOR, request.get("state"), request["questions"], **request.get("media", {}))


def count_tokens(request):
    from .engine.prompt import render
    from mlx_vlm.utils import prepare_inputs
    if request.get("prompt") is not None:
        tok = getattr(PROCESSOR, "tokenizer", PROCESSOR)
        return {"input_tokens": len(tok.encode(request["prompt"], add_special_tokens=False))}
    messages, assets = media.parts(request.get("messages") or [])
    marked, records = media.mark(messages)
    prompt, _fmt, _prefill = render(Template(records, assets), marked, request.get("tools"),
                                   request.get("tool_choice"), request.get("template_kwargs"))
    with tempfile.TemporaryDirectory(prefix="bistro-media-") as temp:
        local = assets_local(assets, temp)
        inputs = prepare_inputs(PROCESSOR, images=local["image"] or None, audio=local["audio"] or None,
                                videos=local["video"] or None, prompts=prompt,
                                image_token_index=CONFIG.get("image_token_index"))
        return {"input_tokens": int(inputs["input_ids"].size)}


def tokenize(request):
    tok = getattr(PROCESSOR, "tokenizer", PROCESSOR)
    return list(tok.encode(request["text"], add_special_tokens=False))


def main():
    protocol = sys.stdout
    incoming = queue.Queue()
    def reader():
        try:
            for line in sys.stdin:
                try:
                    req = json.loads(line)
                    if req.get("method") == "cancel":
                        STOP.set()
                    else:
                        incoming.put(req)
                except Exception:
                    incoming.put({"id": None, "method": "invalid"})
        finally:
            STOP.set()
            incoming.put(None)
    threading.Thread(target=reader, name="bistro-native-input", daemon=True).start()
    metrics_at = [0.0]
    def emit(id, event, data):
        envelope = {"id": id, "event": event, "data": data}
        now = time.time()
        mx = sys.modules.get("mlx.core")
        if mx is not None and (event in ("done", "result") or now - metrics_at[0] >= 2.0):
            envelope["metrics"] = {"sampled_at": now, "active_gb": mx.get_active_memory() / 2**30,
                "cache_gb": mx.get_cache_memory() / 2**30, "peak_gb": mx.get_peak_memory() / 2**30}
            metrics_at[0] = now
        protocol.write(json.dumps(envelope, ensure_ascii=False,
                                  default=lambda o: dataclasses.asdict(o) if dataclasses.is_dataclass(o) else str(o)) + "\n")
        protocol.flush()
    from . import progress as P
    P.SINK=lambda topic,value:(protocol.write(json.dumps({"event":"topic","topic":topic,"value":value})+"\n"),protocol.flush())
    with contextlib.redirect_stdout(sys.stderr):
        while (req := incoming.get()) is not None:
            STOP.clear()
            id, method = req.get("id"), req.get("method")
            try:
                if method == "generate":
                    for event, data in generate(req.get("params") or {}):
                        emit(id, event, data)
                else:
                    call = {"load": load, "unload": lambda r: unload(), "versions": lambda r: versions(),
                            "decide": decide, "count_tokens": count_tokens, "tokenize": tokenize}[method]
                    emit(id, "result", call(req.get("params") or {}))
            except Exception as error:
                emit(id, "error", {"type": type(error).__name__, "message": str(error)})
            finally:
                emit(id, "end", {})
        unload()


if __name__ == "__main__":
    main()
