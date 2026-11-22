"""Tool-call message formats shared by the chat, the local API server and training: tool schemas kept as OpenAI
function tools (from OpenAI, Responses-API, Anthropic or bare forms), chat messages prepared for Hugging Face chat
templates (structured `tool_calls`, `tool` turns), and the Hermes `<tool_call>` format (NousResearch) for templates
that render no tools. The Space uses it only for datasets that carry tool calls."""
from __future__ import annotations

import json
import re
import uuid
from typing import Any

HERMES_START, HERMES_END = "<tool_call>", "</tool_call>"


# ── schemas and messages ─────────────────────────────────────────────────────────────────────────────────────────────

def normalize_tools(tools: Any) -> list[dict]:
    """OpenAI function tools from OpenAI (`{"type": "function", "function": {...}}`), Responses-API
    (`{"type": "function", "name": ...}`), Anthropic (`input_schema`) or bare (`{"name", "parameters"}`) forms.
    Server-side tool types (web search, code execution) have no local implementation and are dropped."""
    if isinstance(tools, str):
        tools = json.loads(tools) if tools.strip() else []
    out = []
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        f = t.get("function") if isinstance(t.get("function"), dict) else t
        if t.get("type") not in (None, "function", "custom") and "function" not in t and "input_schema" not in t:
            continue
        name = f.get("name")
        if not name:
            continue
        params = f.get("parameters") or f.get("input_schema") or f.get("parameters_json_schema") or {"type": "object", "properties": {}}
        fn = {"name": str(name), "description": str(f.get("description") or ""), "parameters": params}
        out.append({"type": "function", "function": fn})
    return out


def tool_names(tools: list[dict] | None) -> set[str]:
    return {t["function"]["name"] for t in tools or [] if t.get("function")}


def text_of(content: Any) -> str:
    """Text of a message content: a string, or OpenAI / Anthropic / Responses parts."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        content = [content]
    parts = []
    for p in content if isinstance(content, list) else [content]:
        if isinstance(p, str):
            parts.append(p)
        elif isinstance(p, dict) and p.get("type") in (None, "text", "input_text", "output_text") and "text" in p:
            parts.append(str(p["text"]))
        elif isinstance(p, dict) and p.get("type") == "tool_result":
            parts.append(text_of(p.get("content")))
    return "".join(parts)


def call_id() -> str:
    return "call_" + uuid.uuid4().hex[:24]


def args_dict(a: Any) -> Any:
    """Tool-call arguments as an object where they parse (templates render them with `tojson`)."""
    if isinstance(a, str):
        s = a.strip()
        if not s:
            return {}
        try:
            return json.loads(s)
        except Exception:
            return a
    return a if a is not None else {}


def args_json(a: Any) -> str:
    return a if isinstance(a, str) else json.dumps(a if a is not None else {}, ensure_ascii=False)


def norm_call(c: dict) -> dict:
    """{"id", "name", "arguments"} from an OpenAI tool call, a parser's {"name", "arguments"} or a bare call."""
    f = c.get("function") if isinstance(c.get("function"), dict) else c
    args = f.get("arguments", f.get("parameters", f.get("input", {})))
    return {"id": c.get("id") or call_id(), "name": str(f.get("name") or ""), "arguments": args_dict(args)}


def hermes_call_text(c: dict) -> str:
    return f"{HERMES_START}\n" + json.dumps({"name": c["name"], "arguments": args_dict(c["arguments"])},
                                            ensure_ascii=False) + f"\n{HERMES_END}"


def tools_prompt(tools: list[dict]) -> str:
    """Hermes function-calling prompt (NousResearch), for chat templates that do not render `tools`."""
    sigs = "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
    return ("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n" + sigs +
            "\n</tools>\n\nFor each function call, return a json object with function name and arguments within "
            "<tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n"
            "</tool_call>")


def template_messages(messages: list[dict], native: bool, tools: list[dict] | None = None) -> list[dict]:
    """OpenAI-form chat messages → messages a Hugging Face chat template renders. Native templates get structured
    `tool_calls` (arguments as objects) and `tool` turns with their function name; other templates get the calls as
    Hermes `<tool_call>` text, the results as `<tool_response>` user turns and the tools in the system turn."""
    names: dict[str, str] = {}
    out: list[dict] = []
    for m in messages:
        role = str(m.get("role") or "user")
        role = {"developer": "system", "function": "tool", "ipython": "tool"}.get(role, role)
        content = text_of(m.get("content"))
        if role == "assistant":
            calls = [norm_call(c) for c in m.get("tool_calls") or []]
            if m.get("function_call"):   # the legacy OpenAI single call
                calls.append(norm_call(m["function_call"]))
            for c in calls:
                names[c["id"]] = c["name"]
            if not calls:
                out.append({"role": "assistant", "content": content})
            elif native:
                out.append({"role": "assistant", "content": content,
                            "tool_calls": [{"id": c["id"], "type": "function",
                                            "function": {"name": c["name"], "arguments": c["arguments"]}} for c in calls]})
            else:
                body = "\n".join(hermes_call_text(c) for c in calls)
                out.append({"role": "assistant", "content": (content + "\n" if content else "") + body})
        elif role == "tool":
            tid = m.get("tool_call_id") or ""
            name = m.get("name") or m.get("tool_name") or names.get(tid, "")
            if native:
                t = {"role": "tool", "content": content}
                if tid:
                    t["tool_call_id"] = tid
                if name:
                    t["name"] = name
                out.append(t)
            else:
                block = f"<tool_response>\n{content}\n</tool_response>"
                if out and out[-1]["role"] == "user" and out[-1]["content"].startswith("<tool_response>"):
                    out[-1]["content"] += "\n" + block
                else:
                    out.append({"role": "user", "content": block})
        else:
            out.append({"role": role if role in ("system", "user") else "user", "content": content})
    if tools and not native:
        block = tools_prompt(tools)
        if out and out[0]["role"] == "system":
            out[0] = {"role": "system", "content": (out[0]["content"] + "\n\n" if out[0]["content"] else "") + block}
        else:
            out.insert(0, {"role": "system", "content": block})
    return out


# ── training rows ────────────────────────────────────────────────────────────────────────────────────────────────────

TOOL_ROLES = {"tool", "function", "ipython", "observation", "tool_response", "function_response"}
_WRAPPED = re.compile(r"^\s*<tool_response>\s*(.*?)\s*</tool_response>\s*$", re.S)


def _loads(v: Any) -> Any:
    if isinstance(v, str) and v.strip()[:1] in ("[", "{"):
        try:
            return json.loads(v)
        except Exception:
            return v
    return v


def tool_row(ex: dict) -> dict | None:
    """A training row with tool data as `{"messages": [...], "tools": [...]}` (messages may carry `tool_calls`, and
    `tool` turns), or None when the row has none. Forms: OpenAI / TRL (`messages` with `tool_calls` and `tool` turns,
    a `tools` or legacy `functions` column), ShareGPT with `tool` / `function_call` / `observation` turns (Hermes,
    Glaive-style), and xLAM (`query`, `tools`, `answers`)."""
    tools = normalize_tools(_loads(ex.get("tools") or ex.get("functions")) or [])
    if ex.get("query") is not None and ex.get("answers") is not None:
        calls = [norm_call(c) for c in (_loads(ex["answers"]) or []) if isinstance(c, dict)]
        if calls:
            return {"messages": [{"role": "user", "content": str(ex["query"])},
                                 {"role": "assistant", "content": "", "tool_calls": calls}], "tools": tools}
    conv = next((_loads(ex[k]) for k in ("messages", "conversations", "conversation", "chat") if ex.get(k) is not None), None)
    if not isinstance(conv, list):
        return None
    msgs, found = [], bool(tools)
    for t in conv:
        if not isinstance(t, dict):
            return None
        raw_role = str(t.get("role", t.get("from", "user")) or "user").strip().lower()
        content = text_of(t.get("content", t.get("value", "")))
        calls = [norm_call(c) for c in (_loads(t.get("tool_calls")) or []) if isinstance(c, dict)]
        if isinstance(t.get("function_call"), dict):
            calls.append(norm_call(t["function_call"]))
        if raw_role in TOOL_ROLES:
            role, found = "tool", True
            m = _WRAPPED.match(content)
            content = m.group(1) if m else content
        elif raw_role == "function_call":   # ShareGPT turns holding a call as JSON
            role = "assistant"
            got = _loads(content)
            if isinstance(got, (dict, list)):
                calls += [norm_call(c) for c in (got if isinstance(got, list) else [got]) if isinstance(c, dict)]
                content = ""
        else:
            role = {"human": "user", "gpt": "assistant", "bot": "assistant", "model": "assistant",
                    "developer": "system"}.get(raw_role, raw_role if raw_role in ("system", "user", "assistant") else "user")
        found = found or bool(calls)
        m = {"role": role, "content": content}
        if calls:
            m["tool_calls"] = [{"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                               for c in calls]
        for k in ("name", "tool_call_id"):
            if t.get(k):
                m[k] = str(t[k])
        msgs.append(m)
    return {"messages": msgs, "tools": tools} if found and msgs else None


def flat_row(r: dict) -> dict:
    """`tool_row` output with one column schema for Arrow: every message has role, content, tool_calls (JSON text,
    "" for none), name and tool_call_id; tools as JSON text."""
    msgs = [{"role": m["role"], "content": m.get("content") or "",
             "tool_calls": json.dumps(m["tool_calls"], ensure_ascii=False) if m.get("tool_calls") else "",
             "name": m.get("name", ""), "tool_call_id": m.get("tool_call_id", "")} for m in r["messages"]]
    return {"messages": msgs, "tools": json.dumps(r.get("tools") or [], ensure_ascii=False)}


def unflat(msgs: list[dict], tools: Any) -> tuple[list[dict], list[dict]]:
    """`flat_row` columns back to template messages and tools."""
    out = []
    for m in msgs or []:
        t = {"role": m.get("role", "user"), "content": m.get("content") or ""}
        tc = _loads(m.get("tool_calls"))
        if tc:
            t["tool_calls"] = [{"id": c.get("id") or call_id(), "type": "function",
                                "function": {"name": (c.get("function") or c).get("name", ""),
                                             "arguments": args_dict((c.get("function") or c).get("arguments", {}))}}
                               for c in tc if isinstance(c, dict)]
        for k in ("name", "tool_call_id"):
            if m.get(k):
                t[k] = m[k]
        out.append(t)
    return out, normalize_tools(_loads(tools) or [])


def render_tools(tok: Any, msgs: list[dict], tools: list[dict], add_generation_prompt: bool = False) -> str | None:
    """The chat template with `tools=` when it renders tools; else the Hermes form (tools in the system turn, calls
    and results as text). None when neither renders."""
    tpl = str(getattr(tok, "chat_template", "") or "")
    tries = []
    if "tools" in tpl or "tool_calls" in tpl:
        tries.append((template_messages(msgs, True), {"tools": tools} if tools else {}))
    tries.append((template_messages(msgs, False, tools), {}))
    for m, kw in tries:
        try:
            out = tok.apply_chat_template(m, tokenize=False, add_generation_prompt=add_generation_prompt, **kw)
            if isinstance(out, str) and out:
                return out
        except Exception:
            continue
    return None
