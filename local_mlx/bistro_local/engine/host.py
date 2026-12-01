"""Metadata and field registries for the page. Imports no execution frameworks."""
from __future__ import annotations

import importlib.util
import os
import platform
import re
import shutil
from pathlib import Path

from .. import HAS_MLX, paths, registration
from ..inference_metadata import analyze
from ..library import locate
from ..model_facts import components
from ..rpc import rpc
from .precision import MLX_DYNAMIC, MLX_FLOAT, MLX_MIXED, MPS_QUANTS, TORCH_QUANTS, suffix
from .settings import defaults, generation_rows, model_context
from .state import read


def short_name(repo, quant=None):
    name = Path(repo).stem if str(repo).lower().endswith(".gguf") else Path(repo).name
    if not quant:
        return name
    tag = suffix(quant["scheme"], bits=quant.get("bits"))
    if quant["scheme"] in ("mlx", "affine") and quant.get("bits") and name.lower().endswith(f"-{quant['bits']}bit"):
        return name
    return name if name.lower().endswith("-" + tag.lower()) else f"{name}-{tag}"


def _source(repo, revision):
    local = Path(repo).expanduser()
    if local.exists():
        return str(local)
    return str(locate(repo, revision=revision) or repo)


def _aux(path, repo, filename, files, revision):
    if filename not in files:
        return ""
    if path.exists():
        file = (path if path.is_dir() else path.parent) / filename
        if not file.is_file() or file.stat().st_size > 2_000_000:
            return ""
        return file.read_text(errors="replace")
    if filename.endswith(".json"):
        import json
        return json.dumps(registration._small_hub_json(repo, filename, revision, None))
    from huggingface_hub import get_token, hf_hub_url
    from urllib.request import Request
    from ..lean.card import _OPEN

    token = get_token()
    request = Request(hf_hub_url(repo, filename, revision=revision),
                      headers={"Authorization": f"Bearer {token}"} if token else {})
    with _OPEN.open(request, timeout=15) as response:
        return response.read(500_000).decode(errors="replace")


@rpc("engine.facts", where="host")
def facts(repo, revision=None):
    """Read a checkpoint's own configuration, card and tensor headers."""
    return _model_info(repo, revision)


@rpc("engine.adapter_info", where="host")
def adapter_info(path):
    """Type, rank, alpha, targets and base model of one adapter folder or repository."""
    from .. import adapters
    return adapters.inspect(path)


def _model_info(repo, revision=None, *, detail=False):
    import json

    if not repo:
        return dict(name="", short_name="", params=None, layers=None, hidden=None, heads=None, kv_heads=None,
                    head_dim=None, max_context=None, vocab=None, dtype_stored=None, quantized=None, parts=[],
                    files=[], has_gguf=[], vision=False, audio=False, chat_template=False, reasoning=False,
                    tool_format=None, defaults=defaults({}, {}, {}), family="", backend=None)
    from .. import openrouter_free
    parsed = openrouter_free.parse_remote(repo)
    if parsed is not None:
        provider, model_id = parsed
        meta = openrouter_free.lookup_model(model_id) if provider == "openrouter" else None
        ctx = meta.get("context_length") if meta else None
        inputs = meta.get("input_modalities") or ["text"] if meta else ["text"]
        display = meta.get("name") if meta else model_id.split("/")[-1]
        result = dict(
            name=model_id, short_name=display, params=None, layers=None, hidden=None, heads=None, kv_heads=None,
            head_dim=None, max_context=ctx, vocab=None, dtype_stored=None, quantized=None, parts=[], files=[],
            has_gguf=[], vision="image" in inputs, audio="audio" in inputs, mtp=False, sliding_window=None,
            chat_template=True, reasoning=True, tool_format="remote", tools=True,
            defaults=defaults({}, {}, {}, ctx, repo=repo), family=provider, revision="remote",
            trust_code_files=[], moe=False, backend="remote", warnings=[],
        )
        if detail:
            result.update(source_path=repo, template=None, template_source="", special_tokens={},
                          config={"max_position_embeddings": ctx} if ctx else {},
                          raw_config={"max_position_embeddings": ctx} if ctx else {}, gguf={},
                          components={"modules": []})
        return result
    source = _source(repo, revision)
    mc = components(source, revision=revision)
    cfg = mc["raw_config"]
    conf = mc["config"]
    gg = mc["gguf"]
    files = [f["name"] for f in mc["files"]]
    aux = {}
    warnings = list(mc["warnings"])
    for filename in ("generation_config.json", "README.md", "tokenizer_config.json", "chat_template.jinja"):
        try:
            aux[filename] = _aux(Path(source), source, filename, files, mc["revision"])
        except (OSError, ValueError) as exc:
            warnings.append(f"{filename}: {exc}")
    def parse(name):
        try:
            value = json.loads(aux.get(name) or "{}")
            return value if isinstance(value, dict) else {}
        except ValueError:
            warnings.append(f"{name}: invalid JSON")
            return {}

    gen = parse("generation_config.json")
    tok = parse("tokenizer_config.json")
    card = analyze(repo, {"README.md": aux.get("README.md", "")})["recommendations"]
    q = mc["quant"]
    quant = dict(scheme=mc.get("saved_precision") or q["scheme"], bits=q.get("bits"), group=q.get("group_size")) if q else None
    context = model_context(cfg)
    context = context or next((v for k, v in gg.items() if k.endswith(".context_length")), None)
    family = str(conf.get("model_type") or cfg.get("model_type") or gg.get("arch") or "")
    def gg_value(suffix):
        return gg.get(f"{gg.get('arch')}.{suffix}")

    heads = (conf.get("num_attention_heads") or conf.get("n_head") or conf.get("decoder_attention_heads")
             or conf.get("num_heads") or gg_value("attention.head_count"))
    hidden = mc["hidden"] or conf.get("d_model") or gg_value("embedding_length")
    kv_heads = conf.get("num_key_value_heads") or conf.get("n_head_kv") or gg_value("attention.head_count_kv") or heads
    template = tok.get("chat_template") or cfg.get("chat_template") or gg.get("chat_template") or aux.get("chat_template.jinja")
    tp = str(template or "")
    tool_patterns = (("<|tool_call>", "gemma"), ("[TOOL_CALLS]", "mistral"), ("<|python_tag|>", "llama"),
                     ("<function=", "qwen3_xml"), ("<tool_call>", "hermes"))
    tool_format = next((name for marker, name in tool_patterns if marker in tp), None)
    if tool_format is None and re.search(r"\btools\b", tp):
        tool_format = "template"
    reasoning = any(marker in tp for marker in ("enable_thinking", "reasoning_effort", "<think>", "<|thought|>",
                                                 "<|think:start|>", "<longcat_think>", "<|channel|>analysis"))
    parts = {}
    for module in mc["modules"]:
        key = registration._group(module["name"])
        row = parts.setdefault(key, dict(key=key, label=registration.LABELS[key], bytes=0, params=0, dtype=[]))
        row["bytes"] += module["bytes"]
        row["params"] += module["params"]
        dtype = module.get("weight_dtype")
        if dtype and dtype not in row["dtype"]:
            row["dtype"].append(dtype)
    for row in parts.values():
        row["dtype"] = " / ".join(row["dtype"]) or None
    stored = conf.get("dtype") or conf.get("torch_dtype")
    storage_dtypes = {row["dtype"] for row in parts.values() if row["dtype"]}
    if not stored and len(storage_dtypes) == 1:
        stored = next(iter(storage_dtypes))
    result = dict(name=Path(repo).name, short_name=short_name(repo, quant), params=mc["totals"]["params"],
                layers=(conf.get("num_hidden_layers") or conf.get("n_layer") or conf.get("num_decoder_layers")
                        or conf.get("decoder_layers") or conf.get("num_layers") or gg_value("block_count") or mc["layers"] or None),
                hidden=hidden, heads=heads, kv_heads=kv_heads, head_dim=conf.get("head_dim") or conf.get("d_kv") or (
                    hidden // heads if hidden and heads and hidden % heads == 0 else None),
                max_context=context, vocab=conf.get("vocab_size") or gg_value("vocab_size") or gg.get("tokenizer_vocab_size"), dtype_stored=stored, quantized=quant,
                parts=list(parts.values()), files=mc["files"], has_gguf=[f for f in files if f.endswith(".gguf")],
                vision=bool(cfg.get("vision_config") or cfg.get("vision_tower")),
                audio=bool(cfg.get("audio_config") or cfg.get("audio_encoder_config")),
                mtp=bool(conf.get("num_mtp_layers") or conf.get("num_nextn_predict_layers") or
                         conf.get("num_next_token_predict_layers") or conf.get("mtp_num_hidden_layers") or
                         any(".mtp." in m["name"] for m in mc["modules"]) or
                         any(k.endswith(".nextn_predict_layers") and v for k, v in gg.items())),
                sliding_window=conf.get("sliding_window") or gg_value("attention.sliding_window"),
                chat_template=bool(template), reasoning=reasoning, tool_format=tool_format, tools=bool(tool_format),
                defaults=defaults(conf, gen, {k: v["default"] for k, v in card.items()}, context, repo=repo),
                family=family, revision=mc["revision"], trust_code_files=[f for f in files if f.endswith(".py")],
                moe=bool(conf.get("num_experts") or conf.get("num_local_experts") or conf.get("n_routed_experts")
                         or "experts" in parts),
                backend=registration._runtime(cfg, mc["files"], q), warnings=warnings)
    if detail:
        template_source = ("tokenizer_config.json" if tok.get("chat_template") else
                           "config.json" if cfg.get("chat_template") else "GGUF chat template" if gg.get("chat_template")
                           else "chat_template.jinja" if template else "")
        special = {}
        for key, value in tok.items():
            if key.endswith("_token"):
                value = value.get("content") if isinstance(value, dict) else value
                if isinstance(value, str):
                    special[key] = value
        dims = dict(conf)
        for key, attr in (("kv_lora_rank", "attention.kv_lora_rank"), ("qk_rope_head_dim", "rope.dimension_count"),
                          ("key_length", "attention.key_length"), ("value_length", "attention.value_length")):
            if key not in dims and gg_value(attr):
                dims[key] = gg_value(attr)
        result.update(source_path=source, revision=mc["revision"], template=template, template_source=template_source,
                      special_tokens=special, config=dims, raw_config=cfg, gguf=gg, components=mc)
    return result


@rpc("engine.backends", where="host")
def backends():
    """Installed kernels and host device evidence."""
    apple = platform.system() == "Darwin" and platform.machine() == "arm64"
    torch = importlib.util.find_spec("torch") is not None
    cuda = torch and platform.system() == "Linux" and bool(list(Path("/dev").glob("nvidia[0-9]*")))
    pin = paths.settings().get("llamacpp_bin", "")
    candidates = [Path(pin).expanduser()] if pin else []
    candidates += [Path("/opt/homebrew/bin/llama-server"), Path("/usr/local/bin/llama-server")]
    candidates += list((paths.SETTINGS_DIR / "llamacpp").glob("b*/**/llama-server"))
    llama = bool(shutil.which("llama-server") or any(os.access(p / "llama-server" if p.is_dir() else p, os.X_OK)
                                                   and (p.is_file() or (p / "llama-server").is_file()) for p in candidates))
    rows = (
        ("auto", "Auto", HAS_MLX or torch or llama, "No execution kernel is installed.", apple, "auto"),
        ("mlx", "MLX", HAS_MLX, "MLX requires an enabled Apple silicon installation.", True, "gpu"),
        ("torch-mps", "Torch · MPS", torch and apple, "This machine has no MPS device.", True, "mps"),
        ("torch-cuda", "Torch · CUDA", cuda, "CUDA device files were not found.", False, "cuda"),
        ("torch-cpu", "Torch · CPU", torch, "Torch is not installed.", apple, "cpu"),
        ("llama.cpp", "llama.cpp", llama, "Install the GGUF server from Packs.", apple, "metal" if apple else "auto"),
        ("llama.cpp-cpu", "llama.cpp · CPU", llama, "Install the GGUF server from Packs.", apple, "cpu"),
        ("llama.cpp-cuda", "llama.cpp · CUDA", llama and cuda, "Install a CUDA GGUF build on a CUDA device.", False, "cuda"),
    )
    from ..compute_remote import inference_targets
    return [dict(id=k, label=l, available=a, why_not="" if a else why, unified_memory=u, device=d)
            for k, l, a, why, u, d in rows] + inference_targets()


@rpc("engine.status", where="host")
def status():
    """Report the current worker's recorded inference state."""
    return read()


def _row(key, label, group, kind, default, choices=(), low=None, high=None, step=None, why=""):
    return dict(key=key, label=label, group=group, type=kind, choices=list(choices), default=default,
                min=low, max=high, step=step, available=not why, why_not=why, note_id=key)


def choice(value, label, group=None, **details):
    return dict(value=value, label=label, group=group, note="", size_bytes=None, quality=None, speed=None,
                source=None) | details


# tests/gpu/claude_mps_int4.py, 2026-11-22: Qwen2.5-0.5B-Instruct, Apple M3, 96 greedy tokens, clipped ranges.
# KL is per token against the fp16 model along its own continuation; speed is against fp16 in the same run.
MPS_NOTES = {
    "mps_int4": dict(quality="Measured KL 0.17 nats per token against fp16 (max 1.12).",
                     speed="Decode 1.4× fp16 measured; weights 497 MB against 988 MB."),
    "mps_int4-g128": dict(quality="Measured KL 0.20 nats per token against fp16 (max 1.73).",
                          speed="Decode 1.6× fp16 measured; weights 474 MB against 988 MB."),
    "mps_int4-g32": dict(quality="Measured KL 0.10 nats per token against fp16 (max 0.49).",
                         speed="Decode 0.84× fp16 measured: the extra scales cost more than the smaller weights "
                               "save; weights 541 MB against 988 MB."),
}


def _precision_choices(model, backend):
    size = sum(p["bytes"] for p in model["parts"]) or None
    params = model["params"]

    def estimate(value, label, group, bits, *, overhead=0, source="Approximation from checkpoint parameters"):
        return choice(value, label, group, size_bytes=round(params * (bits + overhead) / 8) if params else None,
                      note="Approximate size. Unchanged tensors and padding vary by checkpoint.", source=source)

    rows = [choice("keep", "Keep as stored", "Stored", size_bytes=size)]
    if backend == "llama.cpp":
        seen = set()
        for f in model["files"]:
            if f["name"].endswith(".gguf"):
                value = Path(f["name"]).stem.split("-")[-1].upper()
                if value in seen:
                    continue
                seen.add(value)
                rows.append(choice(value, value, "GGUF", size_bytes=f["bytes"], source="Repository file size"))
        return rows
    if model["quantized"]:
        return rows
    rows += [estimate(key, label, "Float", bits) for key, label, bits in
             (("bf16", "BFloat16", 16), ("fp16", "Float16", 16), ("fp32", "Float32", 32))]
    if str(backend).startswith("mlx"):
        reference = {"mlx q4": "168.8 tok/s", "mlx q6": "124.3 tok/s", "mlx q8": "101.0 tok/s",
                     "mlx mxfp4": "181.6 tok/s"}
        for b in (2, 3, 4, 5, 6, 8):
            for g in (64, 32, 128):
                rows.append(estimate(f"mlx q{b}" + (f"-g{g}" if g != 64 else ""),
                                     f"MLX {b}-bit affine · group {g}", "MLX affine", b, overhead=32 / g))
        rows.extend(choice(f"mlx {name}", f"MLX mixed {name[6:].replace('_', ' / ')}-bit", "MLX mixed",
                           source="mlx-lm mixed quantization recipe") for name in MLX_MIXED)
        rows.extend(estimate(f"mlx {key}", key.upper(), "MLX floating formats", bits, overhead=8 / g)
                    for key, (bits, g) in MLX_FLOAT.items())
        rows.extend(choice(f"mlx {key}", f"MLX {bits}-bit dynamic", "Dynamic",
                           note="Per-block calibration measures which weights need more bits.",
                           source="Bistro KL calibration") for key, bits in MLX_DYNAMIC.items())
        for row in rows:
            if row["value"] in reference:
                row.update(speed=f"{reference[row['value']]} · Qwen3-0.6B",
                           source="Bistro BENCHMARKS.md, Qwen3-0.6B weight formats on M3")
            if row["value"] == "mlx q4" and model["short_name"].lower() == "smollm2-360m-instruct":
                row.update(size_bytes=203_614_080, quality="KLD 0.179 · 8 prompts",
                           source="Bistro BENCHMARKS.md, SmolLM2-360M quantization probe and Qwen3 decode reference")
    elif backend == "torch-cpu":
        for key, label in TORCH_QUANTS.items():
            if key == "dynamic_int4" and not (platform.system() == "Darwin" and platform.machine() == "arm64"):
                continue
            bits = 16 if "fp16" in key else 4 if "int4" in key else 8
            group = "Dynamic" if key.startswith("dynamic") else "Weight-only"
            rows.append(estimate(key, label, group, bits))
    elif backend == "torch-mps":
        for key, g in MPS_QUANTS.items():
            row = estimate(key, f"4-bit weights · group {g}", "Weight-only", 4, overhead=64 / g,
                           source="kernels/mps_int4.py: triton-msl's int4 GEMV, per-group clipping search")
            if model["parts"]:   # attention, MLP and expert matrices go to 4-bit; embeddings and the head stay
                row["size_bytes"] = round(sum(p["params"] * (4 + 64 / g) / 8 if p["key"] in ("attention", "mlp", "experts")
                                              else p["bytes"] for p in model["parts"]))
            row.update(MPS_NOTES.get(key, {}), on_load=True)   # made at each load in seconds; no copy is saved
            rows.append(row)
    if model["parts"] and (backend == "torch-cpu" or str(backend).startswith("mlx")):
        rows.append(choice("custom", "Custom per part…", "Custom"))
    return rows


@rpc("engine.options", where="host")
def options(repo="", backend="auto"):
    """Describe the load controls and the choices supported by the selected kernel."""
    from .. import kv_formats
    model = _model_info(repo, detail=True) if repo else facts(repo)
    kernels = backends()
    engine = next((row for row in kernels if row["id"] == backend), kernels[0])
    effective = (model.get("backend") or ("mlx" if HAS_MLX else "torch-cpu")) if backend == "auto" else backend
    if effective == "mlx" and model.get("backend") == "mlx-vlm":
        effective = "mlx-vlm"
    if effective == "torch":
        effective = next((k["id"] for k in kernels if k["available"] and k["id"] in ("torch-mps", "torch-cuda")), "torch-cpu")
    remote = effective.startswith("remote:")
    if remote:
        effective = "torch-cuda" if engine["device"] == "cuda" else "torch-cpu"
    mlx = str(effective).startswith("mlx")
    llama = effective in kv_formats.GGUF
    mlx_text = effective == "mlx"
    registry = kv_formats.formats(effective, model=model)
    format_rows = [choice(f.id, f.label, note="Preserves cache precision." if f.exact else "Changes cache precision.",
                          source=f.evidence[0].get("source") if f.evidence and isinstance(f.evidence[0], dict) else None,
                          cache_format=f.describe()) for f in registry]
    precisions = _precision_choices(model, "llama.cpp" if llama else effective)
    rows = [
        _row("backend", "Backend", "Backend", "select", "auto",
             [choice(row["id"], row["label"]) for row in kernels if row["available"]]),
        _row("precision", "Precision", "Precision", "select", "keep", precisions),
        _row("context", "Context length", "Context and KV cache", "integer", model["max_context"],
             low=1, high=model["max_context"], step=1, why="" if model["max_context"] else "The checkpoint declares no context length."),
        _row("attention", "Attention kernel", "Speed", "select", "auto",
             [choice("auto", "Auto")] + ([choice("sdpa", "SDPA"), choice("eager", "Eager")] if str(effective).startswith("torch") else [])),
        _row("kv.format", "Cache format", "Context and KV cache", "select", "auto",
             [choice("auto", "Automatic"), *format_rows]),
        _row("kv.boundary_layers", "Protect edge attention layers", "Context and KV cache", "integer", 2,
             low=0, high=max(2, (model.get("layers") or 4) // 2), step=1,
             why="The server applies one pair to all attention layers." if llama else ""),
        _row("kv.start", "Compress from token", "Context and KV cache", "integer", 0,
             low=0, high=model["max_context"], step=1, why="The server allocates its chosen formats at launch." if llama else ""),
        _row("kv.host_offload", "Use host memory for attention cache", "Context and KV cache", "boolean", False,
             why="" if effective == "torch-cuda" else "This setting uses a separate device memory pool."),
        _row("kv.group", "Cache group size", "Context and KV cache", "select", 64,
             [choice(n, str(n)) for n in (32, 64, 128)], why="Server block sizes are fixed by the format." if llama else ""),
        _row("kv.window", "Rotating window", "Context and KV cache", "integer", 0,
             low=0, high=model["max_context"], step=1,
             why="Select a context limit for the GGUF server." if llama else ""),
        _row("compile", "Compile", "Speed", "boolean", False,
             why="" if effective in ("torch-cpu", "torch-cuda") else "Whole-model compilation runs with Torch on the CPU or CUDA."),
        _row("kernel_policy", "Kernels", "Speed", "select", "builtin",
             [choice("builtin", "Built-in"), choice("auto", "Measure kernels")],
             why="" if effective == "torch-mps" or remote and effective == "torch-cuda"
             else "This backend uses its built-in kernels."),
        _row("speculative.mode", "Speculative decoding", "Speed", "select", "off",
             [choice("off", "Off"), *([choice("prompt lookup", "Prompt lookup")] if mlx_text or str(effective).startswith("torch") else []),
              *([choice("draft model", "Draft model")] if mlx_text or llama or str(effective).startswith("torch") else []),
              *([choice("mtp", "Checkpoint MTP")] if model.get("mtp") and (llama or str(effective).startswith("torch")) else []),
              *([choice("self · early exit", "Self · early exit"), choice("self · layer skip", "Self · layer skip"),
                 choice("block drafter", "Block drafter")] if str(effective).startswith("torch") else [])],
             why="The multimodal worker does not use this draft policy." if effective == "mlx-vlm" else ""),
        _row("speculative.repo", "Draft model", "Speed", "text", "",
             why="" if mlx_text or llama or str(effective).startswith("torch") else "This route uses prompt lookup."),
        _row("speculative.tokens", "Draft tokens", "Speed", "integer", 4, low=1, high=16, step=1),
        _row("adapters.0.path", "Adapter", "Adapters", "text", "",
             why="" if mlx_text or llama or str(effective).startswith("torch") else "This route does not attach adapters."),
        _row("adapters.0.weight", "Adapter weight", "Adapters", "number", 1., step=.05,
             why="" if mlx_text or llama or str(effective).startswith("torch") else "This route does not attach adapters."),
        _row("adapters.1.path", "Second adapter", "Adapters", "text", "",
             why="" if mlx_text or llama or str(effective).startswith("torch") else "This route does not mix adapters."),
        _row("adapters.1.weight", "Second weight", "Adapters", "number", .5, step=.05,
             why="" if mlx_text or llama or str(effective).startswith("torch") else "This route does not mix adapters."),
        # llama.cpp applies LoRA at run time (--lora-scaled); merging into GGUF weights is a Torch or MLX job
        _row("adapters.merge", "Merge adapters", "Adapters", "boolean", False,
             why="" if mlx_text or str(effective).startswith("torch") else
             "llama.cpp applies LoRA adapters at run time; merging them into the weights needs a Torch or MLX load." if llama
             else "This route does not merge adapters."),
        _row("offload.resident_blocks", "Resident blocks", "Offload", "integer", -1, low=-1, high=model["layers"], step=1,
             why="" if mlx else "Layer fitting is automatic for this kernel."),
        _row("offload.expert_slots", "Expert slots", "Offload", "integer", 0, low=0, step=1,
             why="" if mlx and any(p["key"] == "experts" for p in model["parts"]) else "This checkpoint has no supported expert cache."),
        _row("offload.gpu_layers", "GPU layers", "Offload", "integer", -1, low=-1, high=model["layers"], step=1,
             why="GPU layer placement requires a runtime with separate GPU memory." if engine["unified_memory"] or backend != "torch-cuda"
             else "Layer placement is automatic."),
        _row("trust_remote_code", "Trust repository code", "Loading", "boolean", True,
             why="The legacy loader enables repository code."),
        _row("revision", "Revision", "Loading", "text", ""),
        _row("gguf_file", "GGUF file", "Loading", "select", "", [choice(f, f) for f in model["has_gguf"]],
             why="" if model["has_gguf"] else "This checkpoint has no GGUF files."),
    ]
    if precisions[-1]["value"] == "custom":
        for part in model["parts"]:
            choices = [choice("keep", "Keep as stored")]
            if mlx:
                choices += [row for row in precisions if row["group"] in ("MLX affine", "MLX floating formats")]
            elif part["key"] in ("embeddings", "per_layer_embeddings"):
                choices += [choice("int8 rows", "INT8 rows"), choice("fp16", "Float16"), choice("bf16", "BFloat16")]
            else:
                choices += [choice("int8", "INT8"), choice("int4", "INT4"), choice("fp16", "Float16")]
            rows.append(_row("precision_plan." + part["key"], part["label"], "Custom precision", "select", "keep", choices))
    rows.extend([
        _row("kv.bits", "KV precision", "Context and KV cache", "select", 0,
             [choice(0, "As computed"), *(choice(b, f"{b}-bit") for b in sorted(
                 {r.v_bits for r in registry if r.k_bits == r.v_bits and r.codec == "affine"}))]),
        _row("kv.device_format", "KV format", "Context and KV cache", "select", "f16",
             [choice(r.server_types[0], r.label) for r in registry if r.server_types and r.server_types[0] == r.server_types[1]]),
    ])
    return rows


@rpc("engine.generation_fields", where="host")
def generation_fields(repo="", backend="auto"):
    """Read generation defaults, ranges and backend capabilities."""
    model = facts(repo)
    live = read()
    effective = (live["backend"] if repo and live["repo"] == repo else model.get("backend")) if backend == "auto" else backend
    effective = "torch" if str(effective).startswith("torch") or not effective else effective
    return generation_rows(model, effective)


@rpc("engine.presets", where="host")
def presets(repo="", revision=None, backend="auto"):
    """Sampling profiles with their field values and sources."""
    from .settings import GenSettings

    model = facts(repo, revision)
    rows = generation_rows(model, backend)
    sampling = [row for row in rows if row["group"] == "Sampling" and row["key"] not in ("seed", "sampler_lens")]
    keys = {row["key"] for row in sampling}
    keys |= {"repetition_penalty", "presence_penalty", "frequency_penalty", "repetition_context_size",
             "dry_multiplier", "dry_base", "dry_allowed_length", "dry_sequence_breakers"}
    by_key = {row["key"]: row for row in rows if row["key"] in keys}
    card_sources = {key: row["source"] for key, row in by_key.items()}
    card = dict(id="card", label="Card", values={key: row["recommended"] for key, row in by_key.items()},
                source="Checkpoint recommendations and documented defaults", sources=card_sources,
                checkpoint_recommendation=any(s not in ("Bistro",) and not s.startswith("Family ·") for s in card_sources.values()))
    settings = GenSettings()
    baseline = {key: getattr(settings, key) for key in by_key}
    profiles = (
        ("Precise", dict(temperature=.6, top_p=.95, top_k=40, min_p=.05),
         "Bistro coding profile"),
        ("Balanced", dict(temperature=.8, top_p=1., top_k=0, min_p=.05, repetition_penalty=1.05),
         "Bistro adaptation of SillyTavern Universal-Light"),
        ("Creative", dict(temperature=1., top_p=1., top_k=0, min_p=.05, dry_multiplier=.8, xtc_probability=.25),
         "Bistro creative writing profile"),
        ("Greedy", dict(temperature=0., top_p=1., top_k=0, min_p=0.),
         "Deterministic argmax · MLX LM and Transformers"),
    )
    return [card, *(dict(id=label.lower(), label=label, values={**baseline, **changes}, source=source,
                         sources=dict.fromkeys(baseline, source)) for label, changes, source in profiles)]


@rpc("engine.template_controls", where="host")
def template_controls(repo="", revision=None, tools=None):
    from jinja2 import TemplateError
    from .templates import controls, select

    model = _model_info(repo, revision, detail=True)
    template = select(model.get("template"), tools)
    source = model.get("template_source", "")
    try:
        return dict(fields=controls(template, source, model.get("special_tokens", {})) if template else [], source=source)
    except TemplateError as exc:
        return dict(fields=[], source=source, warning=str(exc))


@rpc("engine.render_prompt", where="host")
def render_prompt(repo, messages=None, template_kwargs=None, revision=None, tools=None):
    from jinja2 import TemplateError
    from .templates import preview, select

    model = _model_info(repo, revision, detail=True)
    template = select(model.get("template"), tools)
    try:
        result = preview(template, model.get("special_tokens", {}), messages, template_kwargs, tools)
    except TemplateError as exc:
        return dict(prompt="", warning=str(exc), source=model.get("template_source", ""))
    return dict(result, source=model.get("template_source", ""), kind="checkpoint preview")


@rpc("engine.plan", where="host")
def plan(repo, spec=None):
    from .launch_plan import plan as project
    return project(repo, spec)


@rpc("engine.remembered", where="host")
def remembered(repo):
    from .history import remembered as previous
    return previous(repo)


@rpc("engine.storage_roots", where="host")
def storage_roots(measure=False):
    from .storage import rows
    return rows(probe=measure)


@rpc("engine.set_library_roots", where="host")
def set_library_roots(roots):
    if not isinstance(roots, list) or any(not isinstance(root, str) or not Path(root).expanduser().is_absolute()
                                          for root in roots):
        raise ValueError("Choose absolute folders for library roots.")
    directories = list(dict.fromkeys(str(Path(root).expanduser().resolve()) for root in roots))
    for directory in directories:
        candidate = Path(directory)
        if candidate == Path(candidate.anchor) or candidate == Path(paths.volume_of(candidate)):
            raise ValueError("Choose a library folder inside each volume.")
        if candidate.exists() and not candidate.is_dir():
            raise ValueError("A library root must be a folder.")
    paths.save_settings(library_roots=directories)
    return storage_roots()


@rpc("engine.move_model", where="host")
def move_model(path, root, ctx=None):
    from ..library import move_model as move
    return (yield from move(path, root, ctx=ctx))


@rpc("engine.library", where="host")
def library():
    """List one picker row for every local model copy."""
    from .catalog import inventory
    return inventory()


@rpc("engine.hub_search", where="host")
def hub_search(query, limit=12, ctx=None):
    """Search pinned Hub metadata and bounded checkpoint headers."""
    from .hub import search
    return search(query, limit, ctx)


@rpc("engine.download", where="host")
def download(repo, revision=None, root=None, ctx=None):
    """Download a complete Hub repository as one verified library folder."""
    from .hub import download as fetch
    return (yield from fetch(repo, revision, root, ctx))


@rpc("engine.storage_destinations", where="host")
def storage_destinations():
    """Describe storage for future writes and list connected choices."""
    return paths.storage_destinations()


@rpc("engine.set_storage_destination", where="host")
def set_storage_destination(kind, destination):
    """Change the storage destination for future downloads or quantized outputs."""
    return paths.set_storage_destination(kind, destination)


@rpc("engine.cache_preferences", where="host")
def cache_preferences(update=None):
    """Read or update the two cache controls in Manager → Compute."""
    keys = ("kv_prefix_reuse", "kv_trim_sliding")
    if update:
        from .. import statefiles
        if any(k not in keys or not isinstance(v, bool) for k, v in update.items()):
            raise ValueError("Cache preferences are boolean settings.")
        statefiles.update(paths.SETTINGS_FILE, lambda previous: {**previous, **update})
    saved = paths.settings()
    return {k: bool(saved.get(k, True)) for k in keys}
