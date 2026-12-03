"""Generation defaults and capabilities, shared by the host and execution worker."""
from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from math import isfinite

BACKENDS = ("mlx", "mlx-vlm", "torch", "llama.cpp", "remote")
LOCAL = ("mlx", "mlx-vlm", "torch")
EMULATED = {
    name: LOCAL for name in ("typical_p", "top_n_sigma", "dry_multiplier", "dry_base", "dry_allowed_length",
                             "dry_sequence_breakers", "xtc_threshold", "xtc_probability",
                             "mirostat_mode", "mirostat_tau", "mirostat_eta", "logit_bias")
}
EMULATED.update(
    min_new_tokens=("mlx", "mlx-vlm"), no_repeat_ngram_size=("mlx", "mlx-vlm"),
    guidance_scale=("mlx",), negative_prompt=("mlx",),
    presence_penalty=("torch",), frequency_penalty=("torch",), repetition_penalty=("torch",),
    repetition_context_size=("torch",), min_p=("mlx-vlm",),
)
EXTRA_NATIVE = {
    name: ("llama.cpp",) for name in ("typical_p", "top_n_sigma", "repetition_context_size", "dry_multiplier",
                                     "dry_base", "dry_allowed_length", "dry_sequence_breakers", "xtc_threshold",
                                     "xtc_probability", "mirostat_mode", "mirostat_tau", "mirostat_eta", "logit_bias")
}
EXTRA_NATIVE.update(
    min_new_tokens=("torch",), no_repeat_ngram_size=("torch",), num_beams=("torch",), length_penalty=("torch",),
    guidance_scale=("torch",), negative_prompt=("torch",), repetition_context_size=("mlx", "mlx-vlm", "llama.cpp"),
    seed=("mlx-vlm",), repetition_penalty=("mlx-vlm",), presence_penalty=("mlx-vlm",), frequency_penalty=("mlx-vlm",),
)


def model_context(config):
    """Read the checkpoint's declared input limit without a tokenizer sentinel or hard cap."""
    def get(obj, key):
        return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)

    for obj in (get(config, "text_config"), get(config, "llm_config"), config):
        for key in ("max_position_embeddings", "n_positions", "max_seq_len", "max_sequence_length",
                    "seq_length", "context_length", "n_ctx"):
            value = get(obj, key)
            if isinstance(value, int) and value > 0:
                return value
    return None


def dial(label, default, kind="number", low=None, high=None, step=None, supported=(), reason=""):
    caps = dict.fromkeys(BACKENDS, "unavailable")
    caps.update(dict.fromkeys(supported, "native"))
    return field(default=default, metadata=dict(label=label, type=kind, min=low, max=high, step=step,
                                               capabilities=caps, reason=reason))


@dataclass
class GenSettings:
    max_new_tokens: int = dial("Max new tokens", 512, "integer", 1, "context", 1, BACKENDS)
    min_new_tokens: int = dial("Min new tokens", 0, "integer", 0, "max_new_tokens", 1)
    temperature: float = dial("Temperature", 0.8, "number", 0, None, .01, BACKENDS)
    top_p: float = dial("Top p", .95, "number", 0, 1, .01, BACKENDS)
    top_k: int = dial("Top k", 40, "integer", 0, "vocab", 1, BACKENDS)
    min_p: float = dial("Min p", 0., "number", 0, 1, .01, ("mlx", "torch", "llama.cpp", "remote"))
    typical_p: float = dial("Typical p", 1., "number", 0, 1, .01)
    top_n_sigma: float = dial("Top n sigma", -1., "number", -1, None, .1)
    repetition_penalty: float = dial("Repetition penalty", 1., "number", .01, None, .01, ("mlx", "torch", "llama.cpp", "remote"))
    repetition_context_size: int = dial("Penalty range", 256, "integer", 0, "context", 1)
    presence_penalty: float = dial("Presence penalty", 0., "number", -2, 2, .01, ("mlx", "llama.cpp", "remote"))
    frequency_penalty: float = dial("Frequency penalty", 0., "number", -2, 2, .01, ("mlx", "llama.cpp", "remote"))
    no_repeat_ngram_size: int = dial("No-repeat n-gram size", 0, "integer", 0, "context", 1)
    dry_multiplier: float = dial("DRY multiplier", 0., "number", 0, None, .01)
    dry_base: float = dial("DRY base", 1.75, "number", 1, None, .01)
    dry_allowed_length: int = dial("DRY allowed length", 2, "integer", 0, "context", 1)
    dry_sequence_breakers: tuple[str, ...] = dial("DRY sequence breakers", ("\n", ":", '"', "*"), "list")
    xtc_threshold: float = dial("XTC threshold", .1, "number", 0, .5, .01)
    xtc_probability: float = dial("XTC probability", 0., "number", 0, 1, .01)
    mirostat_mode: int = dial("Mirostat mode", 0, "integer", 0, 2, 1)
    mirostat_tau: float = dial("Mirostat tau", 5., "number", .01, None, .01)
    mirostat_eta: float = dial("Mirostat eta", .1, "number", .01, 1, .01)
    dynatemp_range: float = dial("Dynamic temperature range", 0., "number", 0, 10, .01)
    dynatemp_exponent: float = dial("Dynamic temperature exponent", 1., "number", .01, 10, .01)
    smoothing_factor: float = dial("Smoothing factor", 0., "number", 0, 10, .01)
    smoothing_curve: float = dial("Smoothing curve", 1., "number", 1, 3, .01)
    top_a: float = dial("Top a", 0., "number", 0, 1, .01, ("remote",))
    tfs: float = dial("Tail-free sampling", 1., "number", 0, 1, .01)
    epsilon_cutoff: float = dial("Epsilon cutoff", 0., "number", 0, 1, .00001)
    eta_cutoff: float = dial("Eta cutoff", 0., "number", 0, 1, .00001)
    min_keep: int = dial("Minimum candidates", 1, "integer", 1, "vocab", 1)
    temperature_last: bool = dial("Temperature last", True, "boolean")
    banned_strings: tuple[str, ...] = dial("Banned strings", (), "list")
    ignore_eos: bool = dial("Ignore EOS", False, "boolean", supported=("mlx", "mlx-vlm", "torch", "llama.cpp"))
    sampler_lens: bool = dial("Capture token candidates", False, "boolean", supported=("mlx", "mlx-vlm", "torch", "llama.cpp"))
    logit_bias: dict = field(default_factory=dict, metadata=dict(label="Logit bias", type="object",
                                                                 capabilities={"remote": "native"}))
    seed: int = dial("Seed", -1, "integer", -1, 2**32 - 1, 1, ("mlx", "torch", "llama.cpp", "remote"))
    stop: tuple[str, ...] = dial("Stop strings", (), "list", supported=BACKENDS)
    num_beams: int = dial("Beams", 1, "integer", 1, None, 1)
    length_penalty: float = dial("Length penalty", 1., "number", step=.01)
    penalty_alpha: float = dial("Contrastive penalty", 0., "number", 0, 1, .01)
    dola_layers: str | tuple[int, ...] | None = dial("DoLa layers", None, "layers")
    guidance_scale: float = dial("Guidance scale", 1., "number", 1, None, .01)
    negative_prompt: str = dial("Negative prompt", "", "text")
    reasoning: str | int = dial("Reasoning", "auto", "select", supported=BACKENDS)
    constraint: dict | str | None = dial("Output constraint", None, "object", supported=BACKENDS)
    template_kwargs: dict = field(default_factory=dict, metadata=dict(
        label="Template parameters", type="object", capabilities=dict.fromkeys(BACKENDS, "native")))


EMULATED.update(dict.fromkeys((
    "dynatemp_range", "dynatemp_exponent", "smoothing_factor", "smoothing_curve", "top_a", "tfs",
    "epsilon_cutoff", "eta_cutoff", "min_keep", "temperature_last", "banned_strings", "ignore_eos",
), LOCAL))
EXTRA_NATIVE.update(dict.fromkeys(("dynatemp_range", "dynatemp_exponent", "min_keep", "temperature_last"), ("llama.cpp",)))

# Track ranges describe a useful operating region. Wider hard bounds preserve saved settings.
# Each entry is (soft low, soft high, neutral, explanation).
_TRACKS = {
    "temperature": (0, 2, 1, "Divides logits before sampling. Zero selects the highest-scoring token."),
    "top_p": (.1, 1, 1, "Keeps the smallest leading group whose cumulative probability reaches p."),
    "min_p": (0, .3, 0, "Drops tokens below this fraction of the highest probability."),
    "top_k": (0, 200, 0, "Limits the pool to the highest-scoring k tokens."),
    "typical_p": (.2, 1, 1, "Keeps tokens whose surprisal is closest to the distribution's entropy."),
    "top_n_sigma": (-1, 4, -1, "Cuts off logits more than n standard deviations below the maximum."),
    "xtc_probability": (0, 1, 0, "Chance of removing the most probable tokens above the XTC threshold."),
    "xtc_threshold": (0, .5, .5, "Probability a token must reach before XTC considers it for removal."),
    "dynatemp_range": (0, 1, 0, "Varies temperature on either side of the base according to normalized entropy."),
    "dynatemp_exponent": (.2, 3, None, "Shapes how strongly entropy moves temperature toward the upper end."),
    "smoothing_factor": (0, 1, 0, "Reshapes each logit's distance from the leading logit with a polynomial."),
    "smoothing_curve": (1, 3, None, "Moves smoothing from quadratic toward cubic."),
    "top_a": (0, .5, 0, "Drops probabilities below a times the square of the highest probability."),
    "tfs": (.5, 1, 1, "Truncates where the cumulative curvature of ranked probabilities reaches this threshold."),
    "epsilon_cutoff": (0, .002, 0, "Drops tokens below this absolute probability."),
    "eta_cutoff": (0, .005, 0, "Drops tokens below the smaller of eta and an entropy-adjusted threshold."),
    "min_keep": (1, 16, 1, "Minimum survivors at each truncation stage, subject to prior masks."),
    "mirostat_mode": (0, 2, 0, "Chooses the version of adaptive surprisal control."),
    "mirostat_tau": (1, 10, None, "Target token surprisal in bits."),
    "mirostat_eta": (.01, .5, None, "How quickly Mirostat adjusts after a sampled token."),
    "seed": (-1, 65535, -1, "Selects a repeatable random stream in the current runtime."),
    "max_new_tokens": (1, "context", None, "Maximum generated tokens, limited by the context left after the prompt."),
    "min_new_tokens": (0, 256, 0, "Suppresses end-of-sequence tokens until this many tokens have been generated."),
    "repetition_penalty": (.8, 1.5, 1, "Rescales the logits of tokens already seen in the penalty window."),
    "repetition_context_size": (0, 4096, 0, "Number of recent tokens counted by repetition penalties."),
    "presence_penalty": (-2, 2, 0, "Subtracts a fixed amount from previously seen tokens."),
    "frequency_penalty": (-2, 2, 0, "Subtracts an amount proportional to each token's recent count."),
    "no_repeat_ngram_size": (0, 8, 0, "Prevents another occurrence of an already seen n-gram."),
    "dry_multiplier": (0, 2, 0, "Strength of the exponential penalty for extending a repeated sequence."),
    "dry_base": (1, 3, None, "Growth rate of the DRY penalty with repeated sequence length."),
    "dry_allowed_length": (0, 16, None, "Length beyond which extending a repeated sequence is penalized."),
    "num_beams": (1, 8, 1, "Number of partial sequences retained by beam search."),
    "length_penalty": (-2, 2, None, "Exponent of the sequence-length normalization in beam search."),
    "penalty_alpha": (0, 1, 0, "Balances model confidence against degeneration in contrastive search."),
    "guidance_scale": (1, 5, 1, "Amplifies the difference between conditional and negative-prompt scores."),
}
_GROUPS = {
    "main samplers": "temperature top_p min_p top_k",
    "sampler chain": ("temperature_last typical_p top_n_sigma xtc_probability xtc_threshold dynatemp_range "
                      "dynatemp_exponent smoothing_factor smoothing_curve mirostat_mode mirostat_tau mirostat_eta "
                      "top_a tfs epsilon_cutoff eta_cutoff min_keep seed sampler_lens"),
    "length": "max_new_tokens min_new_tokens stop banned_strings ignore_eos",
    "repetition": ("repetition_penalty repetition_context_size presence_penalty frequency_penalty no_repeat_ngram_size "
                   "dry_multiplier dry_base dry_allowed_length dry_sequence_breakers"),
    "search": "num_beams length_penalty penalty_alpha dola_layers",
    "guidance": "guidance_scale negative_prompt logit_bias reasoning constraint template_kwargs",
}
_ORDER = {k: (group, rank) for group, keys in _GROUPS.items() for rank, k in enumerate(keys.split(), 1)}
_PARENT = {"xtc_threshold": "xtc_probability", "dynatemp_exponent": "dynatemp_range",
           "smoothing_curve": "smoothing_factor", "mirostat_tau": "mirostat_mode", "mirostat_eta": "mirostat_mode",
           "dry_base": "dry_multiplier", "dry_allowed_length": "dry_multiplier", "dry_sequence_breakers": "dry_multiplier",
           "length_penalty": "num_beams", "negative_prompt": "guidance_scale"}
_TEXT_MEANINGS = {
    "temperature_last": "Scales logits after truncation. Turn it off to apply temperature before the cutoffs.",
    "banned_strings": "Suppresses the final token of each banned token sequence in its plain and space-prefixed encodings.",
    "ignore_eos": "Suppresses end-of-sequence tokens. The output budget and explicit stop strings still apply.",
    "sampler_lens": "Captures the final sampling step when requested.",
}
_FALLBACK_LIMITS = {"context": 8192, "vocab": 32768}
# Previously open bounds. Preserve practical extension space, with finite endpoints for scrubbing.
_WIDE = {"temperature": 20, "top_n_sigma": 100, "repetition_penalty": 100, "dry_multiplier": 100,
         "dry_base": 10, "mirostat_tau": 100, "num_beams": 64, "guidance_scale": 100, "length_penalty": 20}


_FAMILY = {
    "qwen3": ((.6, .95, 20, 0., 1.), "Qwen/Qwen3-4B generation config"),
    "qwen3_5": ((1., .95, 20, 0., 1.), "Qwen/Qwen3.5-4B model card"),
    "gemma3": ((1., .95, 64, 0., 1.), "google/gemma-3-4b-it generation config"),
    "gemma4": ((1., .95, 64, 0., 1.), "google/gemma-4-E4B-it generation config"),
    "lfm2": ((.3, 1., 50, .15, 1.05), "LiquidAI/LFM2-2.6B model card"),
    "lfm2.5": ((.1, 1., 50, 0., 1.05), "LiquidAI/LFM2.5-1.2B-Instruct model card"),
    "smollm3": ((.6, .95, 0, 0., 1.), "HuggingFaceTB/SmolLM3-3B model card"),
    "granite": ((.5, .95, 50, 0., 1.), "Granite 4 model cards"),
    "phi4-mini": ((0., .95, 40, 0., 1.), "microsoft/Phi-4-mini-instruct model card"),
    "llama3.2": ((.6, .9, 0, 0., 1.), "meta-llama/Llama-3.2-3B-Instruct generation config"),
}


def defaults(config, generation, recommendations, context=None, *, repo=""):
    values = GenSettings()
    result = {f.name: {"value": getattr(values, f.name), "source": "Bistro"} for f in fields(values)}
    family = str(config.get("model_type") or "").lower().replace("-", "_")
    lower = str(repo).lower()
    for marker, name in (("lfm2.5", "lfm2.5"), ("phi-4-mini", "phi4-mini"), ("llama-3.2", "llama3.2"),
                         ("smollm3", "smollm3"), ("qwen3.5", "qwen3_5")):
        if marker in lower:
            family = name
            break
    if family.startswith("granite") and "granite-4" in lower:
        family = "granite"
    if family in _FAMILY:
        targets, source = _FAMILY[family]
        for k, v in zip(("temperature", "top_p", "top_k", "min_p", "repetition_penalty"), targets):
            result[k] = {"value": v, "source": f"Family · {source}"}
    for key in result:
        for source, data in (("generation_config.json", generation), ("README.md", recommendations),
                             ("config.json", config)):
            if key in data and data[key] is not None:
                if isinstance(result[key]["value"], (int, float)) and (
                        not isinstance(data[key], (int, float)) or not isfinite(data[key])):
                    continue
                result[key] = {"value": data[key], "source": source}
                break
    if generation.get("do_sample") is False:
        result["temperature"] = {"value": 0., "source": "generation_config.json (greedy)"}
    if context:
        for key in ("max_new_tokens", "min_new_tokens"):
            limit = context if key == "max_new_tokens" else result["max_new_tokens"]["value"]
            result[key]["value"] = max(int(key == "max_new_tokens"), min(limit, int(result[key]["value"])))
    return result


def capability(item, backend):
    if backend in EMULATED.get(item.name, ()):
        mode = "emulated"
    elif backend in EXTRA_NATIVE.get(item.name, ()):
        mode = "native"
    else:
        mode = item.metadata.get("capabilities", {}).get(backend, "unavailable")
    reasons = {
        "num_beams": "This kernel does not provide beam search.",
        "length_penalty": "Length penalty is applied during beam search.",
        "penalty_alpha": "Contrastive search requires an additional decoding implementation.",
        "dola_layers": "DoLa requires intermediate-layer logits and a dedicated decoding loop.",
        "min_new_tokens": "llama-server cannot suppress EOS for only the first N generated tokens.",
        "banned_strings": "The GGUF server does not expose context-dependent token sequence bans.",
        "ignore_eos": "This route does not expose the model's EOS stop control.",
        "constraint": "This output constraint cannot be enforced by the installed kernel.",
    }
    return {"mode": mode, "why": "" if mode != "unavailable" else
            reasons.get(item.name, "This kernel does not expose this generation control.")}


def normalize(settings, context=0, vocab=0):
    limits = {"context": context or None, "vocab": vocab or None}
    updates = {}
    for f in fields(settings):
        value = getattr(settings, f.name)
        m = f.metadata
        if m["type"] in ("number", "integer"):
            value = float(value) if value is not None else f.default
            if not isfinite(value):
                value = f.default
            low = m.get("min")
            high = limits.get(m.get("max"), m.get("max"))
            high = _WIDE.get(f.name, high)
            if low is None and f.name == "length_penalty":
                low = -20
            if high == "max_new_tokens":
                high = updates["max_new_tokens"]
            if low is not None:
                value = max(low, value)
            if high is not None:
                value = min(high, value)
            updates[f.name] = int(value) if m["type"] == "integer" else float(value)
        elif m["type"] == "list":
            updates[f.name] = tuple(value.splitlines() if isinstance(value, str) else value or ())
    return replace(settings, **updates)


def generation_rows(facts, backend):
    values = facts["defaults"]
    limits = {"context": facts.get("max_context") or _FALLBACK_LIMITS["context"],
              "vocab": facts.get("vocab") or _FALLBACK_LIMITS["vocab"],
              "max_new_tokens": facts.get("max_context") or _FALLBACK_LIMITS["context"]}
    rows = []
    for f in fields(GenSettings):
        m = f.metadata
        cap = capability(f, backend)
        choices = [{"value": s, "label": s.title()} for s in ("auto", "on", "off")] if f.name == "reasoning" else []
        subgroup, rank = _ORDER[f.name]
        low, high, neutral, meaning = _TRACKS.get(f.name, (None, None, f.default if m["type"] == "boolean" else None, ""))
        if f.name == "temperature_last":
            neutral = None
        hard_low = m.get("min")
        if f.name == "length_penalty":
            hard_low = -20
        hard_high = limits.get(m.get("max"), _WIDE.get(f.name, m.get("max")))
        high = limits.get(high, high)
        recommended, source = values[f.name]["value"], values[f.name]["source"]
        if low is not None:
            recommended = max(hard_low, min(hard_high, recommended))
            low = min(low, recommended)
            high = min(hard_high, max(high, recommended))
        rows.append(dict(key=f.name, label=m["label"], subgroup=subgroup, rank=rank,
            group="Sampling" if subgroup in ("main samplers", "sampler chain") else "Decoding",
            type=m["type"], choices=choices, default=recommended, recommended=recommended, source=source,
            min=hard_low, max=hard_high, hard_min=hard_low, hard_max=hard_high, soft_min=low, soft_max=high,
            scale="log" if f.name in ("max_new_tokens", "repetition_context_size") else "linear", neutral=neutral,
            meaning=meaning or _TEXT_MEANINGS.get(f.name, ""), parent=_PARENT.get(f.name),
            step=m.get("step"), max_ref="max_new_tokens" if f.name == "min_new_tokens" else None,
            available=cap["mode"] != "unavailable", why_not=cap["why"], note_id=f.name,
            capabilities={b: capability(f, b) for b in BACKENDS}))
    return rows
