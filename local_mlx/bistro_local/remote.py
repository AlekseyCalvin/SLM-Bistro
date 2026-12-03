"""Remote chat models in the BISTRO tab through the official client libraries: `openai` (OpenAI and OpenRouter),
`anthropic` and `ollama`. A Custom Hub Repo ID of the form `provider:model` selects one:

    openrouter:qwen/qwen3-235b-a22b     openai:gpt-5-mini     anthropic:claude-haiku-5-5     ollama:llama3.2

Keys come from the masthead sign-ins (OpenRouter's OAuth, the key popover) through the environment, so none reaches
the page. History, the system prompt, sampling dials, stop strings, reasoning and the chat's tools go with each
request; tool calls come back as Hermes text, as on the local runtimes, so the chat's tool loop runs them."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import threading
import time
from dataclasses import dataclass, field

# The lean idle host installs a minimal bistro.config stand-in. In that process only,
# importing the framework-independent metadata/tool-format modules must not make the
# Space package prepare torchvision (and therefore Torch).
_lean_config = sys.modules.get("bistro.config")
if _lean_config is not None and not hasattr(_lean_config, "EFFECTIVE_CORES"):
    os.environ.setdefault("BISTRO_LAZY_TORCHVISION", "1")

from bistro.model_metadata import ReasoningCapability
from bistro.tool_format import args_dict, call_id, hermes_call_text, normalize_tools

PROVIDERS = ("openrouter", "openai", "anthropic", "ollama")
_RE = re.compile(rf"^({'|'.join(PROVIDERS)}):(.+)$")
LABEL = "remote API"
LAST: dict = {}
OR_BASE = "https://openrouter.ai/api/v1"
_REMOTE_STOP = threading.Event()


def _log_space(stage: str, message: str) -> None:
    from .headroom import log_space
    log_space(stage, message)


def parse(repo: str) -> tuple[str, str] | None:
    m = _RE.match((repo or "").strip())
    return (m.group(1), m.group(2).strip()) if m else None


@dataclass
class RemoteBundle:
    repo_id: str
    provider: str
    name: str
    load_s: float = 0.0
    modality: str = "text"
    runtime: str = LABEL
    n_params: int = 0
    model: object = None
    tokenizer: object = None
    max_context_length: int | None = None
    dtype_str: str = ""
    meta: dict = field(default_factory=dict)
    unsupported: dict = field(default_factory=dict)
    reasoning: ReasoningCapability = field(default_factory=lambda: ReasoningCapability(
        supported=False, mechanism="remote", note="OpenRouter's model metadata does not advertise a reasoning switch."))

    def summary(self) -> str:
        return f"{self.repo_id} [{self.provider} API] · keys from the masthead sign-ins · nothing is loaded locally"


def _reasoning_for(meta: dict) -> ReasoningCapability:
    cfg = meta.get("reasoning") if isinstance(meta.get("reasoning"), dict) else {}
    supported = bool(cfg) or "reasoning" in (meta.get("supported_parameters") or [])
    mandatory = bool(cfg.get("mandatory"))
    note = "The provider applies the model's own reasoning policy."
    if mandatory:
        note = "This model requires reasoning; its provider does not accept a disable switch."
    elif not supported:
        note = "OpenRouter's model metadata does not advertise a reasoning switch."
    return ReasoningCapability(supported=supported, mechanism="remote", note=note)


@dataclass
class _Request:
    """Provider-neutral generation settings; both BISTRO and the serving core build this once."""
    max_tokens: int = 1024
    temperature: float = .7
    top_p: float = .95
    top_k: int = 0
    min_p: float = 0.
    top_a: float = 0.
    repetition_penalty: float = 1.
    presence_penalty: float = 0.
    frequency_penalty: float = 0.
    seed: int | None = None
    stops: tuple[str, ...] = ()
    reasoning: str | int | dict = "auto"
    reasoning_effort: str = ""
    response_format: object = None
    logit_bias: dict = field(default_factory=dict)
    template_kwargs: dict = field(default_factory=dict)
    tool_choice: object = None
    provider: object = None
    models: tuple[str, ...] = ()
    logprobs: bool = False
    top_logprobs: int = 0
    modalities: tuple[str, ...] = ()
    image_config: dict = field(default_factory=dict)
    session_id: str = ""

    @classmethod
    def from_chat_kw(cls, kw: dict) -> "_Request":
        return cls(
            max_tokens=max(1, int(kw.get("max_new_tokens", 1024) or 1024)),
            temperature=float(kw.get("temperature", .7) or 0.) if kw.get("do_sample", True) else 0.,
            top_p=float(kw.get("top_p", .95) if kw.get("top_p", .95) is not None else .95),
            top_k=int(kw.get("top_k", 0) or 0), min_p=float(kw.get("min_p", 0.) or 0.),
            top_a=float(kw.get("top_a", 0.) or 0.), repetition_penalty=float(kw.get("repetition_penalty", 1.) or 1.),
            presence_penalty=float(kw.get("presence_penalty", 0.) or 0.),
            frequency_penalty=float(kw.get("frequency_penalty", 0.) or 0.),
            seed=int(kw["seed"]) if kw.get("seed") is not None and int(kw["seed"]) >= 0 else None,
            stops=tuple(s.strip() for s in str(kw.get("stop_strings_str") or "").split(",") if s.strip())[:4],
            reasoning=kw.get("reasoning_mode", "auto") or "auto",
            logit_bias=dict(kw.get("logit_bias") or {}) if isinstance(kw.get("logit_bias"), dict) else {},
            provider=kw.get("provider"), models=tuple(kw.get("models") or ()),
            logprobs=bool(kw.get("logprobs", False)), top_logprobs=int(kw.get("top_logprobs", 0) or 0),
            modalities=tuple(kw.get("modalities") or ()), image_config=dict(kw.get("image_config") or {}),
            session_id=str(kw.get("session_id") or ""),
        )

    @classmethod
    def from_gen_req(cls, req, bundle=None) -> "_Request":
        from . import serve
        temp, top_p, top_k, min_p = serve._sampling(bundle or getattr(req, "bundle", None), req)
        settings = getattr(req, "settings", None)
        tk = dict(getattr(req, "template_kwargs", None) or {})
        bias = getattr(req, "logit_bias", None)
        if bias is None:
            bias = getattr(settings, "logit_bias", None)
        reasoning = getattr(req, "reasoning", None)
        if reasoning is None:
            reasoning = getattr(settings, "reasoning", "auto") if settings is not None else "auto"
        if "enable_thinking" in tk:
            reasoning = "on" if tk["enable_thinking"] else "off"
        return cls(
            max_tokens=max(1, int(req.max_tokens or getattr(settings, "max_new_tokens", 1024) or 1024)),
            temperature=float(temp or 0.), top_p=float(top_p if top_p is not None else .95),
            top_k=int(top_k or 0), min_p=float(min_p or 0.),
            top_a=float(getattr(req, "top_a", None) if getattr(req, "top_a", None) is not None
                        else getattr(settings, "top_a", 0.) or 0.),
            repetition_penalty=float(req.repetition_penalty if req.repetition_penalty is not None else
                                     getattr(settings, "repetition_penalty", 1.) or 1.),
            presence_penalty=float(req.presence_penalty if req.presence_penalty is not None else
                                   getattr(settings, "presence_penalty", 0.) or 0.),
            frequency_penalty=float(req.frequency_penalty if req.frequency_penalty is not None else
                                    getattr(settings, "frequency_penalty", 0.) or 0.),
            seed=int(req.seed) if req.seed is not None and int(req.seed) >= 0 else None,
            stops=tuple(str(s) for s in (req.stop or getattr(settings, "stop", ()) or ()) if s)[:4], reasoning=reasoning,
            reasoning_effort=str(tk.get("reasoning_effort") or ""), response_format=req.response_format,
            logit_bias=dict(bias) if isinstance(bias, dict) else {},
            template_kwargs=tk, tool_choice=req.tool_choice,
            provider=getattr(req, "provider", None), models=tuple(getattr(req, "models", None) or ()),
            logprobs=bool(getattr(req, "logprobs", False)), top_logprobs=int(getattr(req, "top_logprobs", 0) or 0),
            modalities=tuple(getattr(req, "modalities", None) or ()),
            image_config=dict(getattr(req, "image_config", None) or {}),
            session_id=str(getattr(req, "session_id", None) or ""),
        )


def _key(env: str, who: str, secret_name: str = "") -> str:
    k = os.environ.get(env, "").strip()
    if not k and secret_name and env not in os.environ:
        try:
            from . import account
            k = (account.secret_get(secret_name) or "").strip()
        except Exception:
            k = ""
    if not k:
        raise ValueError(f"No {who} key: sign in from the masthead icons first.")
    return k


def client(provider: str):
    if provider == "openrouter":
        import openai
        return openai.OpenAI(base_url=OR_BASE, api_key=_key("OPENROUTER_API_KEY", "OpenRouter", "openrouter"),
                             default_headers={"X-Title": "SLM Bistro", "HTTP-Referer": "https://huggingface.co/spaces/AlekseyCalvin/SLM_Bistro"})
    if provider == "openai":
        import openai
        return openai.OpenAI(api_key=_key("OPENAI_API_KEY", "OpenAI", "openai"))
    if provider == "anthropic":
        import anthropic
        return anthropic.Anthropic(api_key=_key("ANTHROPIC_API_KEY", "Anthropic", "anthropic"))
    import ollama
    return ollama.Client(host=os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434")


def load(repo: str) -> RemoteBundle:
    p = parse(repo)
    if p is None:
        raise ValueError(f"{repo} is not a remote model id")
    t0 = time.perf_counter()
    c = client(p[0])
    if p[0] == "ollama":   # a local server: check it runs and has the model
        try:
            names = {m.model for m in c.list().models}
        except Exception as e:
            raise ValueError(f"Ollama is not reachable at {os.environ.get('OLLAMA_HOST') or '127.0.0.1:11434'} "
                             f"({type(e).__name__}). Start `ollama serve` first.") from None
        if p[1] not in names and f"{p[1]}:latest" not in names:
            raise ValueError(f"Ollama has no model {p[1]} (has: {', '.join(sorted(names)) or 'none'}). "
                             f"`ollama pull {p[1]}` first.")
    max_ctx = None
    modality = "text"
    meta = {}
    if p[0] == "openrouter":
        try:
            from . import openrouter_free
            meta = openrouter_free.lookup_model(p[1]) or {}
            max_ctx = meta.get("context_length")
            if meta.get("is_vlm") or meta.get("has_audio_input"):
                modality = "multimodal"
        except Exception:
            meta = {}
    return RemoteBundle(
        repo_id=repo.strip(), provider=p[0], name=p[1], load_s=time.perf_counter() - t0,
        modality=modality, runtime=f"{p[0]} API", max_context_length=max_ctx, meta=meta,
        reasoning=_reasoning_for(meta) if p[0] == "openrouter" else ReasoningCapability(
            supported=True, mechanism="remote", note="The provider applies the model's own reasoning policy."),
    )


# ------------------------------------------------------------------------------------------------ streaming
def _anthropic_messages(msgs: list[dict]) -> tuple[str, list[dict]]:
    system, out = "", []
    for m in msgs:
        if m["role"] == "system":
            system = m["content"]
        elif m["role"] == "assistant" and m.get("tool_calls"):
            blocks = ([{"type": "text", "text": m["content"]}] if m.get("content") else []) + [
                {"type": "tool_use", "id": t["id"], "name": t["function"]["name"],
                 "input": args_dict(t["function"]["arguments"])} for t in m["tool_calls"]]
            out.append({"role": "assistant", "content": blocks})
        elif m["role"] == "tool":
            block = {"type": "tool_result", "tool_use_id": m.get("tool_call_id") or "call_0", "content": m["content"]}
            if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return system, out


def _ollama_messages(msgs: list[dict]) -> list[dict]:
    out = []
    for m in msgs:
        m = dict(m)
        if m.get("tool_calls"):
            m["tool_calls"] = [{"function": {"name": t["function"]["name"],
                                             "arguments": args_dict(t["function"]["arguments"])}} for t in m["tool_calls"]]
        m.pop("tool_call_id", None)
        out.append(m)
    return out


def _drop(b: RemoteBundle, name: str, reason: str) -> None:
    b.unsupported[name] = reason


def _tool_choice(choice):
    if isinstance(choice, dict) and choice.get("name") and not choice.get("function"):
        return {"type": "function", "function": {"name": choice["name"]}}
    return choice


_OPENROUTER_RANGES = {
    "temperature": (0., 2.), "top_p": (0., 1.), "min_p": (0., 1.), "top_a": (0., 1.),
    "repetition_penalty": (0., 2.), "presence_penalty": (-2., 2.), "frequency_penalty": (-2., 2.),
}


def _messages_key(msgs: list[dict]) -> str:
    raw = json.dumps(msgs, ensure_ascii=False, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _public(value):
    """Convert SDK response models into JSON-safe provider metadata."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _public(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_public(v) for v in value]
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        return _public(dump())
    if hasattr(value, "__dict__"):
        return _public(vars(value))
    return str(value)


def _merge_reasoning_details(rows: list, incoming) -> list:
    """Merge streaming text fragments by their provider index without altering opaque blocks."""
    if not isinstance(incoming, list):
        return rows
    for item in incoming:
        if not isinstance(item, dict):
            rows.append(item)
            continue
        key = (item.get("type"), item.get("index"), item.get("format")) if item.get("index") is not None else None
        if key is not None and isinstance(item.get("text"), str):
            for old in reversed(rows):
                if isinstance(old, dict) and (old.get("type"), old.get("index"), old.get("format")) == key \
                        and isinstance(old.get("text"), str):
                    old["text"] += item["text"]
                    break
            else:
                rows.append(dict(item))
        else:
            rows.append(dict(item))
    return rows


def _tool_signature(calls) -> list:
    return [{"name": str(c.get("name") or ""),
             "arguments": c.get("arguments") if isinstance(c.get("arguments"), dict) else {}}
            for c in calls]


def _replay_reasoning(b: RemoteBundle, msgs: list[dict]) -> list[dict]:
    """Restore reasoning for the same structured tool turn when a caller omitted it.

    The conversational harness builds assistant tool messages itself. OpenRouter requires the
    original reasoning/details to continue reasoning after a tool result; matching the exact
    ordered name/argument signature keeps this scoped to that turn and avoids guessing across chats.
    """
    saved = getattr(b, "_openrouter_reasoning", None)
    if not isinstance(saved, dict) or not saved.get("signature"):
        return msgs
    idx = next((i for i in range(len(msgs) - 1, -1, -1)
                if msgs[i].get("role") == "assistant" and msgs[i].get("tool_calls")), -1)
    if idx < 0 or not any(m.get("role") == "tool" for m in msgs[idx + 1:]):
        return msgs
    if saved.get("prefix") != _messages_key(msgs[:idx]):
        return msgs
    calls = [{"name": (c.get("function") or {}).get("name"),
              "arguments": args_dict((c.get("function") or {}).get("arguments"))}
             for c in msgs[idx].get("tool_calls") or []]
    if _tool_signature(calls) != saved["signature"]:
        return msgs
    out = list(msgs)
    message = dict(msgs[idx])
    if saved.get("reasoning") and not message.get("reasoning") and not message.get("reasoning_content"):
        message["reasoning"] = saved["reasoning"]
    if saved.get("reasoning_details") and not message.get("reasoning_details"):
        message["reasoning_details"] = saved["reasoning_details"]
    out[idx] = message
    return out


def _openai_body(b: RemoteBundle, msgs: list[dict], req: _Request, tools: list[dict]):
    """One OpenAI-compatible mapping for OpenRouter and OpenAI, with per-model capability labels."""
    if b.provider == "openrouter":
        msgs = _replay_reasoning(b, msgs)
    supported = set(b.meta.get("supported_parameters") or [])
    known = bool(supported)
    def allows(name: str) -> bool:
        if name == "response_format":
            return not known or "response_format" in supported or "structured_outputs" in supported
        return not known or name in supported
    def put(name: str, value, *, nonzero: bool = False):
        if value is None or nonzero and not value:
            return
        if b.provider == "openrouter" and name in _OPENROUTER_RANGES:
            low, high = _OPENROUTER_RANGES[name]
            if not low <= float(value) <= high:
                _drop(b, name, f"OpenRouter accepts {name} from {low:g} to {high:g}.")
                return
        if allows(name):
            body[name] = value
        else:
            _drop(b, name, "The selected provider does not advertise this parameter.")

    body: dict = {"model": b.name, "messages": msgs, "stream": True,
                  "stream_options": {"include_usage": True}}
    token_key = "max_tokens" if "max_tokens" in supported and "max_completion_tokens" not in supported else "max_completion_tokens"
    max_tokens = max(1, int(req.max_tokens))
    provider_cap = b.meta.get("max_completion_tokens")
    if provider_cap and max_tokens > int(provider_cap):
        _drop(b, "max_new_tokens", f"The selected provider caps one response at {int(provider_cap):,} tokens.")
        max_tokens = int(provider_cap)
    body[token_key] = max_tokens
    put("temperature", float(req.temperature))
    put("top_p", float(req.top_p))
    put("presence_penalty", float(req.presence_penalty), nonzero=True)
    put("frequency_penalty", float(req.frequency_penalty), nonzero=True)
    put("seed", req.seed)
    if req.logit_bias:
        bias, invalid = {}, []
        for key, value in req.logit_bias.items():
            try:
                token = int(str(key))
                amount = -100.0 if value is False else float(value)
                if token < 0 or not math.isfinite(amount) or not -100.0 <= amount <= 100.0:
                    raise ValueError
            except (TypeError, ValueError):
                invalid.append(str(key))
                continue
            bias[token] = amount
        if not allows("logit_bias"):
            _drop(b, "logit_bias", "The selected provider does not advertise this parameter.")
        else:
            if bias:
                body["logit_bias"] = bias
            if invalid:
                _drop(b, "logit_bias", "Remote API models accept numeric token ids with biases from -100 to 100; "
                                      f"ignored {', '.join(invalid[:4])}.")
    if req.stops:
        put("stop", list(req.stops))
    extra: dict = {}
    if b.provider == "openrouter":
        # These are OpenRouter extensions, not named arguments on OpenAI's SDK method.
        # They must travel in extra_body even though OpenRouter's HTTP schema documents them.
        for name, value in (("top_k", int(req.top_k)), ("min_p", float(req.min_p))):
            if not allows(name):
                _drop(b, name, "The selected provider does not advertise this parameter.")
            elif name == "min_p" and not 0. <= value <= 1.:
                _drop(b, name, "OpenRouter accepts min_p from 0 to 1.")
            else:
                extra[name] = value
        if float(req.repetition_penalty) != 1.0:
            if not allows("repetition_penalty"):
                _drop(b, "repetition_penalty", "The selected provider does not advertise this parameter.")
            elif not 0. <= float(req.repetition_penalty) <= 2.:
                _drop(b, "repetition_penalty", "OpenRouter accepts repetition_penalty from 0 to 2.")
            else:
                extra["repetition_penalty"] = float(req.repetition_penalty)
        if req.top_a:
            if not 0. <= float(req.top_a) <= 1.:
                _drop(b, "top_a", "OpenRouter accepts top_a from 0 to 1.")
            elif allows("top_a"):
                extra["top_a"] = float(req.top_a)
            else:
                _drop(b, "top_a", "The selected provider does not advertise this parameter.")
        rf = req.response_format
        if isinstance(rf, dict) and "json_schema" in rf and "type" not in rf:
            rf = {"type": "json_schema", "json_schema": rf["json_schema"]}
        if rf and allows("response_format"):
            if isinstance(rf, dict) and rf.get("type") in ("json_object", "json_schema"):
                body["response_format"] = rf
            else:
                _drop(b, "constraint", "OpenRouter enforces JSON object/schema outputs, not this constraint type.")
        elif rf:
            _drop(b, "constraint", "The selected provider does not enforce this output constraint.")
            try:
                from . import serve
                body["messages"] = serve._json_hint(msgs, rf)
            except Exception:
                pass
        reasoning: dict = {}
        mandatory = bool((b.meta.get("reasoning") or {}).get("mandatory"))
        if isinstance(req.reasoning, int) and not isinstance(req.reasoning, bool):
            if allows("reasoning") and int(req.reasoning) > 0:
                reasoning["max_tokens"] = int(req.reasoning)
            else:
                _drop(b, "reasoning", "The selected provider does not accept a reasoning token budget.")
        elif isinstance(req.reasoning, dict):
            if allows("reasoning"):
                reasoning = {str(k): v for k, v in req.reasoning.items() if k in ("enabled", "effort", "max_tokens", "exclude")}
            else:
                _drop(b, "reasoning", "The selected provider does not advertise a reasoning switch.")
        elif req.reasoning in ("on", "off"):
            if not allows("reasoning"):
                _drop(b, "reasoning", "The selected provider does not advertise a reasoning switch.")
            elif req.reasoning == "off" and mandatory:
                _drop(b, "reasoning", "This model requires reasoning.")
            else:
                reasoning["enabled"] = req.reasoning == "on"
        if req.reasoning_effort and req.reasoning != "off" and allows("reasoning"):
            reasoning = {"effort": req.reasoning_effort}
        if reasoning:
            extra["reasoning"] = reasoning
        if req.logprobs:
            if allows("logprobs"):
                body["logprobs"] = True
                top = max(0, min(20, int(req.top_logprobs or 0)))
                if top:
                    body["top_logprobs"] = top
            else:
                _drop(b, "logprobs", "The selected provider does not advertise token logprobs.")
        if req.modalities:
            body["modalities"] = list(dict.fromkeys(str(x) for x in req.modalities))
        if req.image_config:
            body["image_config"] = dict(req.image_config)
        if req.session_id:
            body["session_id"] = req.session_id[:256]
        route = req.provider if isinstance(req.provider, dict) else None
        fallbacks = list(req.models)
        if route is None or not fallbacks:
            from . import openrouter_free
            defaults = openrouter_free.provider_request_options()
            route = route if route is not None else defaults.get("provider")
            fallbacks = fallbacks or list(defaults.get("models") or [])
        if route is not None:
            extra["provider"] = route
        if fallbacks:
            extra["models"] = list(dict.fromkeys(str(x) for x in fallbacks if str(x).strip()))[:20]
        for key in req.template_kwargs:
            if key not in ("enable_thinking", "reasoning_effort"):
                _drop(b, f"template_kwargs.{key}", "OpenRouter has no matching template parameter.")
    schemas, choice = [], _tool_choice(req.tool_choice)
    if tools and choice != "none":
        schemas = normalize_tools(tools)
        if not allows("tools"):
            _drop(b, "tools", "The selected provider does not advertise tool calling.")
            schemas = []
        elif schemas:
            body["tools"] = schemas
            if choice is not None:
                body["tool_choice"] = choice
    return body, extra


def _is_openrouter_client(c) -> bool:
    try:
        return str(getattr(c, "base_url", "")).rstrip("/") == OR_BASE.rstrip("/")
    except Exception:
        return False


def _openai_stream(c, body: dict, extra: dict, stop):
    stream = None
    finished = False
    try:
        stream = c.chat.completions.create(**body, extra_body=extra or None)
        for ch in stream:
            if stop.is_set():
                break
            usage = getattr(ch, "usage", None)
            generation_id = getattr(ch, "id", None)
            if generation_id:
                yield "", "", None, {"generation_id": str(generation_id)}
            if usage is not None:
                details = getattr(usage, "completion_tokens_details", None)
                prompt_details = getattr(usage, "prompt_tokens_details", None)
                row = {"in": getattr(usage, "prompt_tokens", None), "out": getattr(usage, "completion_tokens", None)}
                if details is not None:
                    row["reasoning_tokens"] = getattr(details, "reasoning_tokens", None)
                if prompt_details is not None:
                    row["cached_tokens"] = getattr(prompt_details, "cached_tokens", None)
                    row["cache_write_tokens"] = getattr(prompt_details, "cache_write_tokens", None)
                yield "", "", None, row
            error = getattr(ch, "error", None)
            choices = getattr(ch, "choices", None) or []
            if not choices:
                if error:
                    message = getattr(error, "message", None) or (error.get("message") if isinstance(error, dict) else None) \
                              or "the provider ended the stream with an error"
                    raise RuntimeError(str(message)[:400])
                continue
            choice = choices[0]
            error = error or getattr(choice, "error", None)
            finish = getattr(choice, "finish_reason", None)
            if error or finish == "error":
                message = getattr(error, "message", None) or (error.get("message") if isinstance(error, dict) else None) \
                          or "the provider ended the stream with an error"
                raise RuntimeError(str(message)[:400])
            if finish:
                finished = True
                yield "", "", None, {"finish": finish}
            logprobs = getattr(choice, "logprobs", None)
            if logprobs is not None:
                yield "", "", None, {"logprobs": _public(logprobs)}
            d = choice.delta
            images = getattr(d, "images", None)
            if images:
                yield "", "", None, {"images": _public(images)}
            r = getattr(d, "reasoning", None) or getattr(d, "reasoning_content", None) or ""
            details = getattr(d, "reasoning_details", None)
            if details:
                yield "", "", None, {"reasoning_details": _public(details)}
            for tc in getattr(d, "tool_calls", None) or []:
                fn = getattr(tc, "function", None)
                yield "", "", {"index": int(getattr(tc, "index", 0)), "id": getattr(tc, "id", None) or "",
                                "name": (getattr(fn, "name", "") if fn else "") or "",
                                "arguments": (getattr(fn, "arguments", "") if fn else "") or ""}, None
            yield getattr(d, "content", None) or "", r, None, None
        if not finished:
            yield "", "", None, {"finish": "cancelled" if stop.is_set() else "stop"}
    finally:
        close = getattr(stream, "close", None)
        try:
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
        finally:
            # Quota belongs to the request stream, not to one caller's wrapper. Proxy agents and
            # other direct users of this shared primitive therefore cannot bypass the refresh.
            if _is_openrouter_client(c):
                _refresh_quota()


def _refresh_quota(b: RemoteBundle | None = None) -> None:
    if b is not None and b.provider != "openrouter":
        return
    try:
        from . import account
        account.openrouter_refresh()
    except Exception as e:
        _log_space("ERROR", f"OpenRouter quota refresh failed: {type(e).__name__}: {e}")


def _events_impl(b: RemoteBundle, msgs: list[dict], kw, tools: list[dict], stop=None):
    """(text, reasoning, tool_call_delta, usage) tuples from one shared provider path."""
    req = kw if isinstance(kw, _Request) else _Request.from_chat_kw(kw)
    stop = stop or _REMOTE_STOP
    b.unsupported = {}
    c = client(b.provider)
    if b.provider in ("openai", "openrouter"):
        body, extra = _openai_body(b, msgs, req, tools)
        yield from _openai_stream(c, body, extra, stop)
    elif b.provider == "anthropic":
        system, am = _anthropic_messages(msgs)
        # The current SDK (2.x) takes no sampling parameters: Claude models set their own.
        body = dict(model=b.name, messages=am, max_tokens=int(req.max_tokens))
        if system:
            body["system"] = system
        if req.stops:
            body["stop_sequences"] = list(req.stops)
        schemas = normalize_tools(tools) if tools and req.tool_choice != "none" else []
        if schemas:
            body["tools"] = [{"name": t["function"]["name"], "description": t["function"].get("description", ""),
                              "input_schema": t["function"].get("parameters") or {"type": "object", "properties": {}}}
                             for t in schemas]
        if req.reasoning in ("on", "off"):
            body["thinking"] = {"type": "adaptive" if req.reasoning == "on" else "disabled"}
        idx = -1
        with c.messages.stream(**body) as s:
            for ev in s:
                if stop.is_set():
                    break
                kind = getattr(ev, "type", "")
                if kind == "content_block_start" and getattr(ev.content_block, "type", "") == "tool_use":
                    idx += 1
                    yield "", "", {"index": idx, "id": getattr(ev.content_block, "id", "") or "",
                                    "name": ev.content_block.name, "arguments": ""}, None
                elif kind == "content_block_delta":
                    dt = getattr(ev.delta, "type", "")
                    if dt == "text_delta":
                        yield ev.delta.text, "", None, None
                    elif dt == "thinking_delta":
                        yield "", ev.delta.thinking, None, None
                    elif dt == "input_json_delta":
                        yield "", "", {"index": idx, "id": "", "name": "", "arguments": ev.delta.partial_json}, None
                elif kind == "message_delta" and getattr(ev, "usage", None):
                    yield "", "", None, {"out": ev.usage.output_tokens, "finish": getattr(ev, "stop_reason", None)}
    else:
        opts = {"temperature": float(req.temperature), "top_p": float(req.top_p), "top_k": int(req.top_k),
                "min_p": float(req.min_p), "repeat_penalty": float(req.repetition_penalty),
                "num_predict": int(req.max_tokens)}
        if req.stops:
            opts["stop"] = list(req.stops)
        if req.seed is not None:
            opts["seed"] = int(req.seed)
        body = dict(model=b.name, messages=_ollama_messages(msgs), stream=True, options=opts)
        schemas = normalize_tools(tools) if tools and req.tool_choice != "none" else []
        if schemas:
            body["tools"] = schemas
            if req.tool_choice is not None:
                body["tool_choice"] = _tool_choice(req.tool_choice)
        if req.reasoning in ("on", "off"):
            body["think"] = req.reasoning == "on"
        n = 0
        for ch in c.chat(**body):
            if stop.is_set():
                break
            m = ch.message
            for tc in m.tool_calls or []:
                yield "", "", {"index": n, "id": getattr(tc, "id", "") or "", "name": tc.function.name,
                                "arguments": json.dumps(dict(tc.function.arguments))}, None
                n += 1
            yield m.content or "", getattr(m, "thinking", None) or "", None, None
            if ch.done:
                yield "", "", None, {"in": ch.prompt_eval_count, "out": ch.eval_count,
                                      "finish": getattr(ch, "done_reason", None) or "stop"}


def _events(b: RemoteBundle, msgs: list[dict], kw, tools: list[dict], stop=None):
    yield from _events_impl(b, msgs, kw, tools, stop)


def _image_data_url(path) -> str:
    import base64
    import mimetypes
    from pathlib import Path
    fp = Path(path).expanduser()
    mime = mimetypes.guess_type(fp.name)[0] or "image/png"
    return f"data:{mime};base64,{base64.b64encode(fp.read_bytes()).decode('ascii')}"


def _audio_part(path) -> dict:
    import base64
    from pathlib import Path
    fp = Path(path).expanduser()
    fmt = fp.suffix.lstrip(".").lower() or "wav"
    return {"type": "input_audio", "input_audio": {
        "data": base64.b64encode(fp.read_bytes()).decode("ascii"), "format": fmt,
    }}


def _attach_media(msgs: list[dict], image_path=None, video_path=None, audio_path=None) -> list[dict]:
    """Attach local images, video keyframes or audio to the last user turn."""
    import io
    from bistro.chat import _load_pil_images
    paths = image_path if isinstance(image_path, (list, tuple)) else ([image_path] if image_path else [])
    parts = [{"type": "image_url", "image_url": {"url": _image_data_url(p)}} for p in paths if p]
    audios = audio_path if isinstance(audio_path, (list, tuple)) else ([audio_path] if audio_path else [])
    parts.extend(_audio_part(p) for p in audios if p)
    if video_path:
        import base64
        for image in _load_pil_images(None, video_path):
            buf = io.BytesIO()
            image.save(buf, format="JPEG", quality=90)
            parts.append({"type": "image_url", "image_url": {
                "url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")}})
    if not parts:
        return msgs
    out = [dict(m) for m in msgs]
    idx = next((i for i in range(len(out) - 1, -1, -1) if out[i].get("role") == "user"), -1)
    if idx < 0:
        out.append({"role": "user", "content": parts})
        return out
    old = out[idx].get("content")
    text = old if isinstance(old, str) else "\n".join(str(p.get("text") or "") for p in (old or []) if isinstance(p, dict))
    out[idx]["content"] = ([{"type": "text", "text": text}] if text else []) + parts
    return out


def stream(b: RemoteBundle, kw: dict):
    """BISTRO chat on a remote model, with the yields of `bistro.chat.stream_response`."""
    from bistro.chat import STOP_EVENT, rebuild_display_history
    from . import llama_local as LL, macmon
    from .tools import active

    tele = macmon.telemetry_html
    raw_history, show = kw["raw_history"], kw["show_reasoning"]
    if kw.get("audio_path") and not b.meta.get("has_audio_input"):
        msg = "This remote model does not advertise audio input."
        new_raw = raw_history + [{"role": "assistant", "content": msg}]
        yield rebuild_display_history(new_raw, show), new_raw, b.summary(), tele(b.repo_id)
        return
    if (kw.get("image_path") or kw.get("video_path")) and b.modality != "multimodal":
        msg = "This remote model does not advertise image input."
        new_raw = raw_history + [{"role": "assistant", "content": msg}]
        yield rebuild_display_history(new_raw, show), new_raw, b.summary(), tele(b.repo_id)
        return
    STOP_EVENT.clear()
    msgs = LL._messages(raw_history, kw["user_message"], kw["system_prompt"], kw["max_history_turns"])
    if kw.get("image_path") or kw.get("video_path") or kw.get("audio_path"):
        msgs = _attach_media(msgs, kw.get("image_path"), kw.get("video_path"), kw.get("audio_path"))
    tools = active()
    _log_space("GEN", f"remote generation on `{b.repo_id}` ({len(msgs)} messages)")
    text, think, calls, usage = "", "", {}, {}
    t0, t_first, t_last, n = time.perf_counter(), None, 0.0, 0
    failed = False

    def shown() -> str:
        return (f"<think>{think}</think>\n\n" if think else "") + text

    try:
        for c, r, tc, u in _events(b, msgs, _Request.from_chat_kw(kw), tools, STOP_EVENT):
            if u:
                usage.update({k: v for k, v in u.items() if v is not None})
                for image in u.get("images") or []:
                    url = (image.get("image_url") or {}).get("url") if isinstance(image, dict) and isinstance(image.get("image_url"), dict) else None
                    if url:
                        text += ("\n\n" if text else "") + f"![Generated image]({url})"
            if tc:
                x = calls.setdefault(int(tc["index"]), {"name": "", "arguments": ""})
                x["name"] += tc["name"]
                x["arguments"] += tc["arguments"]
            if c or r or tc:
                n += 1
                t_first = t_first or time.perf_counter()
            text, think = text + c, think + r
            now = time.perf_counter()
            if now - t_last >= 0.06:
                t_last = now
                new_raw = raw_history + [{"role": "assistant", "content": shown()}]
                yield (rebuild_display_history(new_raw, show), new_raw, b.summary(),
                       tele(b.repo_id, f"⚡ {n} chunks · {now - t0:.1f}s", active=True))
    except Exception as e:
        failed = True
        _log_space("ERROR", f"remote generation error on `{b.repo_id}`: {type(e).__name__}: {e}")
        text = text or f"⚠️ {b.provider} error on `{b.name}`: `{type(e).__name__}: {str(e)[:400]}`"

    if calls:
        text = (text.rstrip() + "\n" if text.strip() else "") + "\n".join(
            hermes_call_text({"name": x["name"], "arguments": args_dict(x["arguments"])}) for _, x in sorted(calls.items()))
    dt = time.perf_counter() - t0
    out_n = usage.get("out")
    rate = f"{out_n / max(0.01, dt - ((t_first or t0) - t0)):.1f} tok/s · {out_n} tok" if out_n else f"{n} chunks"
    line = ("⚠️ generation failed" if failed else f"✓ {rate} · TTFT {((t_first or t0) - t0):.2f}s") \
        + (f" · prompt {usage['in']} tok" if usage.get("in") else "") + f" · {b.provider} API"
    if usage.get("reasoning_tokens"):
        line += f" · reasoning {usage['reasoning_tokens']} tok"
    if usage.get("cached_tokens"):
        line += f" · cached {usage['cached_tokens']} tok"
    generation_id = usage.get("generation_id")
    receipt = None
    if generation_id and b.provider == "openrouter":
        from . import openrouter_free
        openrouter_free.queue_generation(str(generation_id))
    if b.unsupported:
        line += " · not applied: " + ", ".join(sorted(b.unsupported))
    LAST.clear()
    LAST.update(repo=b.repo_id, line=line, generation_id=generation_id, generation=receipt,
                generation_url=f"https://openrouter.ai/activity?generation={generation_id}" if generation_id else "")
    _log_space("GEN", f"{line} on `{b.repo_id}`")
    final_raw = raw_history + [{"role": "assistant", "content": shown()}]
    yield rebuild_display_history(final_raw, show), final_raw, b.summary(), tele(b.repo_id, line)


def _openai_messages(msgs: list[dict]) -> list[dict]:
    """Normalize harness/OpenAI messages, encoding local image/audio paths for remote models."""
    from pathlib import Path

    out = []
    for m in msgs or []:
        content = m.get("content")
        if isinstance(content, list):
            parts = []
            for p in content:
                if not isinstance(p, dict):
                    parts.append({"type": "text", "text": str(p)})
                elif p.get("type") == "image" and p.get("path"):
                    if Path(p["path"]).expanduser().is_file():
                        parts.append({"type": "image_url", "image_url": {"url": _image_data_url(p["path"])}})
                elif p.get("type") in ("audio", "input_audio") and (p.get("path") or p.get("audio_path")):
                    parts.append(_audio_part(p.get("path") or p.get("audio_path")))
                elif p.get("type") == "input_audio" and isinstance(p.get("input_audio"), dict):
                    parts.append(p)
                elif p.get("type") == "image_url" and isinstance(p.get("image_url"), dict):
                    url = p["image_url"].get("url")
                    if isinstance(url, str) and url and not url.startswith(("http://", "https://", "data:")):
                        if Path(url).expanduser().is_file():
                            parts.append({"type": "image_url", "image_url": {"url": _image_data_url(url)}})
                    else:
                        parts.append(p)
                else:
                    parts.append(p)
            out.append({**m, "content": parts})
        else:
            out.append(dict(m))
    return out


def generate_events(b: RemoteBundle, req, stop):
    """Stream `serve.generate` events (`start`, `reasoning`, `text`, `tool`, `done`) for a `RemoteBundle`."""
    from . import serve

    raw_msgs = req.messages or ([{"role": "user", "content": req.prompt or ""}] if req.prompt else [])
    prompt_est = max(1, sum(len(str(m.get("content") or "")) for m in raw_msgs) // 4)
    msgs = _openai_messages(raw_msgs)
    tools = list(req.tools or [])
    request = _Request.from_gen_req(req, b)
    t0 = time.perf_counter()
    t_first = None
    out = serve.GenOut(model=b.repo_id, runtime=b.provider)
    calls: dict[int, dict[str, str]] = {}
    images: list[dict] = []
    yield "start", {"prompt_tokens": prompt_est}
    for c, r, tc, u in _events(b, msgs, request, tools, stop):
        if u:
            if u.get("reasoning_details"):
                details = out.runtime_stats.setdefault("reasoning_details", [])
                _merge_reasoning_details(details, u["reasoning_details"])
            for key in ("generation_id", "reasoning_tokens", "cached_tokens", "cache_write_tokens"):
                if u.get(key) is not None:
                    out.runtime_stats[key] = u[key]
            if u.get("logprobs") is not None:
                out.runtime_stats.setdefault("logprobs", []).append(u["logprobs"])
            if u.get("images"):
                images.extend(x for x in u["images"] if isinstance(x, dict))
            if u.get("in") is not None:
                out.prompt_tokens = int(u["in"])
            if u.get("out") is not None:
                out.completion_tokens = int(u["out"])
            if u.get("finish"):
                out.finish = "cancelled" if stop.is_set() and u["finish"] != "error" else u["finish"]
        if tc:
            t_first = t_first or time.perf_counter()
            entry = calls.setdefault(int(tc["index"]), {"id": "", "name": "", "arguments": ""})
            entry["id"] = tc.get("id") or entry["id"]
            entry["name"] += tc.get("name") or ""
            entry["arguments"] += tc.get("arguments") or ""
        if r:
            t_first = t_first or time.perf_counter()
            out.reasoning += r
            yield "reasoning", r
        if c:
            t_first = t_first or time.perf_counter()
            out.text += c
            yield "text", c
    if stop.is_set():
        out.finish = "cancelled"
    if images:
        out.runtime_stats["images"] = images
        links = []
        for image in images:
            url = (image.get("image_url") or {}).get("url") if isinstance(image.get("image_url"), dict) else image.get("url")
            if isinstance(url, str) and url:
                links.append(f"![Generated image]({url})")
        if links:
            out.text += ("\n\n" if out.text else "") + "\n\n".join(links)
    generation_id = out.runtime_stats.get("generation_id")
    if generation_id and b.provider == "openrouter":
        out.runtime_stats["generation_url"] = f"https://openrouter.ai/activity?generation={generation_id}"
        from . import openrouter_free
        openrouter_free.queue_generation(str(generation_id))
    for i in sorted(calls):
        item = calls[i]
        call = {"id": item["id"] or call_id(), "name": item["name"], "arguments": args_dict(item["arguments"])}
        out.calls.append(call)
        yield "tool", call
    if out.calls:
        out.finish = "tool_calls"
        if out.reasoning or out.runtime_stats.get("reasoning_details"):
            b._openrouter_reasoning = {
                "prefix": _messages_key(msgs),
                "signature": _tool_signature(out.calls),
                "reasoning": out.reasoning,
                "reasoning_details": out.runtime_stats.get("reasoning_details") or [],
            }
    if not out.prompt_tokens:
        out.prompt_tokens = prompt_est
    if not out.completion_tokens and (out.text or out.reasoning):
        out.completion_tokens = max(1, (len(out.text) + len(out.reasoning)) // 4)
    now = time.perf_counter()
    out.ttft = (t_first - t0) if t_first is not None else (now - t0)
    out.total_s = now - t0
    if b.unsupported:
        out.runtime_stats["unsupported"] = dict(b.unsupported)
    yield "done", out
