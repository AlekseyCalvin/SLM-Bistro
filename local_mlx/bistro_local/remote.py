"""Remote chat models in the BISTRO tab through the official client libraries: `openai` (OpenAI and OpenRouter),
`anthropic` and `ollama`. A Custom Hub Repo ID of the form `provider:model` selects one:

    openrouter:qwen/qwen3-235b-a22b     openai:gpt-5-mini     anthropic:claude-haiku-5-5     ollama:llama3.2

Keys come from the masthead sign-ins (OpenRouter's OAuth, the key popover) through the environment, so none reaches
the page. History, the system prompt, sampling dials, stop strings, reasoning and the chat's tools go with each
request; tool calls come back as Hermes text, as on the local runtimes, so the chat's tool loop runs them."""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field

from bistro.chat import STOP_EVENT, rebuild_display_history
from bistro.engine import ReasoningCapability
from bistro.telemetry import log_space

from . import llama_local as LL
from . import macmon
from . import tools as TL

PROVIDERS = ("openrouter", "openai", "anthropic", "ollama")
_RE = re.compile(rf"^({'|'.join(PROVIDERS)}):(.+)$")
LABEL = "remote API"
LAST: dict = {}
OR_BASE = "https://openrouter.ai/api/v1"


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
    reasoning: ReasoningCapability = field(default_factory=lambda: ReasoningCapability(
        supported=True, mechanism="remote", note="The provider applies the model's own template; Reasoning Mode "
                                                 "on/off asks for or skips its reasoning where the API has the switch."))

    def summary(self) -> str:
        return f"{self.repo_id} [{self.provider} API] · keys from the masthead sign-ins · nothing is loaded locally"


def _key(env: str, who: str) -> str:
    k = os.environ.get(env, "")
    if not k:
        raise ValueError(f"No {who} key: sign in from the masthead icons first.")
    return k


def client(provider: str):
    if provider == "openrouter":
        import openai
        return openai.OpenAI(base_url=OR_BASE, api_key=_key("OPENROUTER_API_KEY", "OpenRouter"),
                             default_headers={"X-Title": "SLM Bistro", "HTTP-Referer": "https://huggingface.co/spaces/AlekseyCalvin/SLM_Bistro"})
    if provider == "openai":
        import openai
        return openai.OpenAI(api_key=_key("OPENAI_API_KEY", "OpenAI"))
    if provider == "anthropic":
        import anthropic
        return anthropic.Anthropic(api_key=_key("ANTHROPIC_API_KEY", "Anthropic"))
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
    return RemoteBundle(repo_id=repo.strip(), provider=p[0], name=p[1], load_s=time.perf_counter() - t0)


# ------------------------------------------------------------------------------------------------ streaming
def _anthropic_messages(msgs: list[dict]) -> tuple[str, list[dict]]:
    system, out = "", []
    for m in msgs:
        if m["role"] == "system":
            system = m["content"]
        elif m["role"] == "assistant" and m.get("tool_calls"):
            blocks = ([{"type": "text", "text": m["content"]}] if m.get("content") else []) + [
                {"type": "tool_use", "id": t["id"], "name": t["function"]["name"],
                 "input": TL.args_dict(t["function"]["arguments"])} for t in m["tool_calls"]]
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
                                             "arguments": TL.args_dict(t["function"]["arguments"])}} for t in m["tool_calls"]]
        m.pop("tool_call_id", None)
        out.append(m)
    return out


def _events(b: RemoteBundle, msgs: list[dict], kw: dict, tools: list[dict]):
    """(text, reasoning, tool_call_delta, usage) tuples from the provider's stream."""
    c = client(b.provider)
    temp = float(kw["temperature"]) if kw["do_sample"] else 0.0
    stops = [s.strip() for s in (kw.get("stop_strings_str") or "").split(",") if s.strip()][:4]
    mode = kw.get("reasoning_mode", "auto")
    if b.provider in ("openai", "openrouter"):
        body = dict(model=b.name, messages=msgs, stream=True, max_completion_tokens=int(kw["max_new_tokens"]),
                    temperature=temp, top_p=float(kw["top_p"]), stream_options={"include_usage": True})
        if stops:
            body["stop"] = stops
        if int(kw.get("seed", -1)) >= 0:
            body["seed"] = int(kw["seed"])
        if tools:
            body["tools"] = tools
        extra = {}
        if b.provider == "openrouter":
            extra = {"top_k": int(kw["top_k"]) or None, "min_p": float(kw["min_p"]) or None,
                     "repetition_penalty": float(kw["repetition_penalty"]) if float(kw["repetition_penalty"]) != 1 else None}
            if mode in ("on", "off"):
                extra["reasoning"] = {"enabled": mode == "on"}
            extra = {k: v for k, v in extra.items() if v is not None}
        for ch in c.chat.completions.create(**body, extra_body=extra or None):
            if STOP_EVENT.is_set():
                break
            if ch.usage:
                yield "", "", None, {"in": ch.usage.prompt_tokens, "out": ch.usage.completion_tokens}
            if not ch.choices:
                continue
            d = ch.choices[0].delta
            r = getattr(d, "reasoning", None) or getattr(d, "reasoning_content", None) or ""
            for tc in d.tool_calls or []:
                yield "", "", {"index": tc.index, "name": (tc.function.name if tc.function else "") or "",
                               "arguments": (tc.function.arguments if tc.function else "") or ""}, None
            yield d.content or "", r, None, None
    elif b.provider == "anthropic":
        system, am = _anthropic_messages(msgs)
        # the current SDK (2.x) takes no sampling parameters: Claude models set their own
        body = dict(model=b.name, messages=am, max_tokens=int(kw["max_new_tokens"]))
        if system:
            body["system"] = system
        if stops:
            body["stop_sequences"] = stops
        if tools:
            body["tools"] = [{"name": t["function"]["name"], "description": t["function"].get("description", ""),
                              "input_schema": t["function"].get("parameters") or {"type": "object", "properties": {}}}
                             for t in tools]
        if mode in ("on", "off"):
            body["thinking"] = {"type": "adaptive" if mode == "on" else "disabled"}
        idx = -1
        with c.messages.stream(**body) as s:
            for ev in s:
                if STOP_EVENT.is_set():
                    break
                t = getattr(ev, "type", "")
                if t == "content_block_start" and getattr(ev.content_block, "type", "") == "tool_use":
                    idx += 1
                    yield "", "", {"index": idx, "name": ev.content_block.name, "arguments": ""}, None
                elif t == "content_block_delta":
                    dt = getattr(ev.delta, "type", "")
                    if dt == "text_delta":
                        yield ev.delta.text, "", None, None
                    elif dt == "thinking_delta":
                        yield "", ev.delta.thinking, None, None
                    elif dt == "input_json_delta":
                        yield "", "", {"index": idx, "name": "", "arguments": ev.delta.partial_json}, None
                elif t == "message_delta" and getattr(ev, "usage", None):
                    yield "", "", None, {"out": ev.usage.output_tokens}
    else:
        opts = {"temperature": temp, "top_p": float(kw["top_p"]), "top_k": int(kw["top_k"]), "min_p": float(kw["min_p"]),
                "repeat_penalty": float(kw["repetition_penalty"]), "num_predict": int(kw["max_new_tokens"])}
        if stops:
            opts["stop"] = stops
        if int(kw.get("seed", -1)) >= 0:
            opts["seed"] = int(kw["seed"])
        body = dict(model=b.name, messages=_ollama_messages(msgs), stream=True, options=opts)
        if tools:
            body["tools"] = tools
        if mode in ("on", "off"):
            body["think"] = mode == "on"
        n = 0
        for ch in c.chat(**body):
            if STOP_EVENT.is_set():
                break
            m = ch.message
            for tc in m.tool_calls or []:
                yield "", "", {"index": n, "name": tc.function.name, "arguments": json.dumps(dict(tc.function.arguments))}, None
                n += 1
            yield m.content or "", getattr(m, "thinking", None) or "", None, None
            if ch.done:
                yield "", "", None, {"in": ch.prompt_eval_count, "out": ch.eval_count}


def stream(b: RemoteBundle, kw: dict):
    """BISTRO chat on a remote model, with the yields of `bistro.chat.stream_response`."""
    tele = macmon.telemetry_html
    raw_history, show = kw["raw_history"], kw["show_reasoning"]
    if kw.get("image_path") or kw.get("audio_path") or kw.get("video_path"):
        new_raw = raw_history + [{"role": "assistant", "content": "⚠️ Media input runs on the local torch runtime."}]
        yield rebuild_display_history(new_raw, show), new_raw, b.summary(), tele(b.repo_id)
        return
    STOP_EVENT.clear()
    msgs = LL._messages(raw_history, kw["user_message"], kw["system_prompt"], kw["max_history_turns"])
    tools = TL.active()
    log_space("GEN", f"remote generation on `{b.repo_id}` ({len(msgs)} messages)")
    text, think, calls, usage = "", "", {}, {}
    t0, t_first, t_last, n = time.perf_counter(), None, 0.0, 0

    def shown() -> str:
        return (f"<think>{think}</think>\n\n" if think else "") + text

    try:
        for c, r, tc, u in _events(b, msgs, kw, tools):
            if u:
                usage.update({k: v for k, v in u.items() if v is not None})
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
        log_space("ERROR", f"remote generation error on `{b.repo_id}`: {type(e).__name__}: {e}")
        text = text or f"⚠️ {b.provider} error on `{b.name}`: `{type(e).__name__}: {str(e)[:400]}`"
    if calls:
        text = (text.rstrip() + "\n" if text.strip() else "") + "\n".join(
            TL.hermes_call_text({"name": x["name"], "arguments": TL.args_dict(x["arguments"])}) for _, x in sorted(calls.items()))
    dt = time.perf_counter() - t0
    out_n = usage.get("out")
    rate = f"{out_n / max(0.01, dt - ((t_first or t0) - t0)):.1f} tok/s · {out_n} tok" if out_n else f"{n} chunks"
    line = f"✓ {rate} · TTFT {((t_first or t0) - t0):.2f}s" + (f" · prompt {usage['in']} tok" if usage.get("in") else "") \
        + f" · {b.provider} API"
    LAST.clear()
    LAST.update(repo=b.repo_id, line=line)
    log_space("GEN", f"{line} on `{b.repo_id}`")
    final_raw = raw_history + [{"role": "assistant", "content": shown()}]
    yield rebuild_display_history(final_raw, show), final_raw, b.summary(), tele(b.repo_id, line)
