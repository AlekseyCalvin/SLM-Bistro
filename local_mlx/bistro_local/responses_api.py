"""Open Responses (https://www.openresponses.org, specification 2026-04-24) on the local runtimes.

- `POST /v1/responses`: JSON or form body; a ResponseResource, or SSE events when `stream` is true.
- `POST /v1/responses/compact`: a compacted context window (one `compaction` item to start a new chain from).
- `WS /v1/responses`: WebSocket mode; `response.create` turns run in order, with a connection-local store for
  `store: false` chains.
- Beyond the spec, as OpenAI's API has them: `GET` / `DELETE /v1/responses/{id}`, `GET …/input_items`,
  `POST …/cancel` (for `background: true`).

One event generator (`run`) feeds all transports, including gRPC (`grpc_api`), so their events cannot drift apart.
Events follow the spec's order: `response.created`, `response.in_progress`, then for each item
`response.output_item.added`, `response.content_part.added`, deltas, `….done`, `response.content_part.done`,
`response.output_item.done`, and one terminal `response.completed` / `response.incomplete` / `response.failed`.
`tool_choice` is enforced: `required` and a named function force a call through the template, `allowed_tools`
narrows the tools the model sees and drops any other call."""
from __future__ import annotations

import asyncio
import base64
import json
import time
import uuid
from collections import OrderedDict
from typing import Any, AsyncIterator

from fastapi import Request, WebSocket, WebSocketDisconnect   # module level: route annotations resolve from globals
from fastapi.responses import JSONResponse, StreamingResponse

from bistro.telemetry import log_space

from . import serve as S
from . import tools as T

SPEC = "2026-04-24"
KEEP = 500           # stored responses kept in memory (oldest dropped first)
WS_LIMIT_S = 60 * 60  # WebSocket connections are limited to 60 minutes
COMPACT_VERBATIM = 1536   # tokens: a window this small is kept word for word, longer ones are summarized
ERROR_TYPES = {400: "invalid_request", 401: "invalid_request", 404: "not_found", 422: "invalid_request",
               429: "too_many_requests", 499: "server_error", 500: "server_error"}


class OpenRespError(S.ApiError):
    def __init__(self, status: int, message: str, code: str = "", param: str | None = None, type_: str = ""):
        super().__init__(status, message, type_ or ERROR_TYPES.get(status, "server_error"))
        self.code = code or self.kind
        self.param = param

    def payload(self) -> dict:
        return {"type": self.kind, "code": self.code, "message": self.message, "param": self.param}


def error_body(e: S.ApiError) -> dict:
    if isinstance(e, OpenRespError):
        return {"error": e.payload()}
    kind = ERROR_TYPES.get(e.status, "server_error") if e.kind in ("invalid_request_error", "api_error",
                                                                     "not_found_error") else e.kind
    return {"error": {"type": kind, "code": e.kind, "message": e.message, "param": None}}


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:24]}"


# ------------------------------------------------------------------------------------------------ store
class Store:
    """Responses kept for `previous_response_id`, `item_reference`, GET and input_items. The global store holds
    `store: true` responses; each WebSocket connection also keeps its own turns (`store: false` included)."""

    def __init__(self, keep: int = KEEP):
        self.keep = keep
        self.data: "OrderedDict[str, dict]" = OrderedDict()
        self.items: dict[str, dict] = {}

    def put(self, rid: str, rec: dict) -> None:
        self.data[rid] = rec
        self.data.move_to_end(rid)
        for it in rec["input"] + rec["response"]["output"]:
            if it.get("id"):
                self.items[it["id"]] = it
        while len(self.data) > self.keep:
            _, old = self.data.popitem(last=False)
            for it in old["input"] + old["response"]["output"]:
                self.items.pop(it.get("id"), None)

    def get(self, rid: str) -> dict | None:
        return self.data.get(rid)

    def pop(self, rid: str) -> dict | None:
        rec = self.data.pop(rid, None)
        if rec:
            for it in rec["input"] + rec["response"]["output"]:
                self.items.pop(it.get("id"), None)
        return rec


STORE = Store()
BACKGROUND: dict[str, dict] = {}   # rid -> {"task", "stop"} for background responses


class Scope:
    """Where a request looks up and stores responses: the global store, plus a connection-local one (WebSocket,
    gRPC Session)."""

    def __init__(self, local: Store | None = None):
        self.local = local

    def find(self, rid: str) -> dict | None:
        return (self.local.get(rid) if self.local is not None else None) or STORE.get(rid)

    def item(self, iid: str) -> dict | None:
        return (self.local.items.get(iid) if self.local is not None else None) or STORE.items.get(iid)

    def keep(self, rid: str, rec: dict, store: bool) -> None:
        if store:
            STORE.put(rid, rec)
        if self.local is not None:
            self.local.put(rid, rec)

    def evict(self, rid: str) -> None:
        if self.local is not None:
            self.local.pop(rid)


# ------------------------------------------------------------------------------------------------ input
def _text_parts(content: Any, images: list) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise OpenRespError(400, "message content must be a string or a list of content parts", param="input")
    out = []
    for p in content:
        if isinstance(p, str):
            out.append(p)
            continue
        t = p.get("type")
        if t in ("input_text", "output_text", "text", "summary_text", "reasoning_text"):
            out.append(str(p.get("text") or ""))
        elif t == "refusal":
            out.append(str(p.get("refusal") or ""))
        elif t in ("input_image", "input_file", "input_video"):
            images.append(t)
        else:
            raise OpenRespError(400, f"unknown content part type `{t}`", param="input")
    return "".join(out)


def _messages_of_compaction(enc: str) -> list[dict]:
    try:
        raw = enc.removeprefix("bistro.v1.")
        data = json.loads(base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4)))
        return [m for m in data["messages"] if isinstance(m, dict) and m.get("role")]
    except Exception:
        raise OpenRespError(400, "this compaction item was not made by this server (encrypted_content unreadable)",
                            param="input") from None


def normalize_input(inp: Any) -> list[dict]:
    """The request's input as a list of items, each with an id (assigned when the client sent none)."""
    if inp is None:
        return []
    if isinstance(inp, str):
        inp = [{"type": "message", "role": "user", "content": inp}]
    if not isinstance(inp, list):
        raise OpenRespError(400, "input must be a string or a list of items", param="input")
    out = []
    for it in inp:
        if not isinstance(it, dict):
            raise OpenRespError(400, "each input item must be an object", param="input")
        it = dict(it)
        t = it.get("type") or ("message" if "role" in it else ("item_reference" if "id" in it else ""))
        it["type"] = t
        if t not in ("message", "function_call", "function_call_output", "reasoning", "compaction", "item_reference"):
            raise OpenRespError(400, f"unknown input item type `{t}`", param="input")
        if t != "item_reference" and not it.get("id"):
            it["id"] = _id({"message": "msg", "function_call": "fc", "function_call_output": "fco",
                            "reasoning": "rs", "compaction": "cmp"}[t])
        out.append(it)
    return out


def to_messages(items: list[dict], scope: Scope, known_calls: set[str]) -> list[dict]:
    """OpenAI chat messages for input items (the core's common form); `known_calls` gathers call ids so a
    function_call_output must answer a call the conversation has."""
    msgs: list[dict] = []
    for it in items:
        t = it["type"]
        if t == "item_reference":
            ref = scope.item(str(it.get("id") or ""))
            if ref is None:
                raise OpenRespError(404, f"item `{it.get('id')}` is not stored here", "item_not_found", "input")
            msgs += to_messages([ref], scope, known_calls)
        elif t == "message":
            role = it.get("role") or "user"
            if role not in ("user", "assistant", "system", "developer"):
                raise OpenRespError(400, f"unknown message role `{role}`", param="input")
            content = it.get("content")
            if isinstance(content, list) and any(isinstance(p, dict) and p.get("type") in (
                    "input_image", "input_audio", "input_video", "input_file") for p in content):
                if any(p.get("type") == "input_file" for p in content if isinstance(p, dict)):
                    raise OpenRespError(400, "input_file requires document ingestion; use the retrieval API or image parts",
                                        param="input")
                from .media import parts
                try:
                    content = parts([{"role": role, "content": content}])[0][0]["content"]
                except ValueError as error:
                    raise OpenRespError(400, str(error), param="input") from error
            else:
                content = _text_parts(content, [])
            msgs.append({"role": "system" if role == "developer" else role, "content": content})
        elif t == "function_call":
            cid = str(it.get("call_id") or "")
            if not cid or not it.get("name"):
                raise OpenRespError(400, "a function_call item needs call_id and name", param="input")
            known_calls.add(cid)
            call = {"id": cid, "type": "function", "function": {"name": it["name"], "arguments": it.get("arguments") or "{}"}}
            if msgs and msgs[-1].get("role") == "assistant" and msgs[-1].get("_calls"):
                msgs[-1]["tool_calls"].append(call)
            else:
                msgs.append({"role": "assistant", "content": "", "tool_calls": [call], "_calls": True})
        elif t == "function_call_output":
            cid = str(it.get("call_id") or "")
            if cid not in known_calls:
                raise OpenRespError(400, f"no function_call with call_id `{cid}` in this conversation", "invalid_call_id",
                                    "input")
            out = it.get("output")
            msgs.append({"role": "tool", "tool_call_id": cid,
                         "content": out if isinstance(out, str) else _text_parts(out, [])})
        elif t == "compaction":
            msgs += _messages_of_compaction(str(it.get("encrypted_content") or ""))
        # reasoning items are the model's own past thoughts: not replayed into the prompt
    for m in msgs:
        m.pop("_calls", None)
    return msgs


def _calls_in(msgs: list[dict]) -> set[str]:
    return {c["id"] for m in msgs for c in m.get("tool_calls") or []}


# ------------------------------------------------------------------------------------------------ tools
def _flat_tool(t: dict) -> dict:
    f = t.get("function") if isinstance(t.get("function"), dict) else t
    return {"type": "function", "name": str(f.get("name") or ""), "description": f.get("description"),
            "parameters": f.get("parameters"), "strict": f.get("strict") if f.get("strict") is not None else None}


def tools_of(body: dict) -> tuple[list[dict], Any, Any, set[str] | None]:
    """(tools for the core, tool_choice for the core, tool_choice echoed in the response, allowed names)."""
    raw = body.get("tools") or []
    if not isinstance(raw, list):
        raise OpenRespError(400, "tools must be a list", param="tools")
    flat = []
    for t in raw:
        if not isinstance(t, dict) or (t.get("type") or "function") != "function":
            raise OpenRespError(400, f"tool type `{t.get('type') if isinstance(t, dict) else t}` is not supported: "
                                     "this server runs function tools", param="tools")
        ft = _flat_tool(t)
        if not ft["name"]:
            raise OpenRespError(400, "a function tool needs a name", param="tools")
        flat.append(ft)
    tc = body.get("tool_choice")
    tc = "auto" if tc is None else tc
    allowed: set[str] | None = None
    echo: Any = tc
    core: Any = tc
    names = {t["name"] for t in flat}
    if isinstance(tc, str):
        if tc not in ("auto", "none", "required"):
            raise OpenRespError(400, f"tool_choice `{tc}` is not one of auto, none, required", param="tool_choice")
        if tc == "required" and not flat:
            raise OpenRespError(400, "tool_choice is `required` but no tools were given", param="tool_choice")
    elif isinstance(tc, dict) and tc.get("type") == "function":
        n = str(tc.get("name") or (tc.get("function") or {}).get("name") or "")
        if n not in names:
            raise OpenRespError(400, f"tool_choice names `{n}`, which is not among the tools", param="tool_choice")
        allowed, echo, core = {n}, {"type": "function", "name": n}, {"type": "function", "function": {"name": n}}
    elif isinstance(tc, dict) and tc.get("type") == "allowed_tools":
        allowed = {str(x.get("name") or "") for x in tc.get("tools") or [] if isinstance(x, dict)}
        unknown = allowed - names
        if unknown:
            raise OpenRespError(400, f"allowed_tools names tools that are not given: {', '.join(sorted(unknown))}",
                                param="tool_choice")
        mode = tc.get("mode") or "auto"
        if mode not in ("auto", "none", "required"):
            raise OpenRespError(400, f"allowed_tools mode `{mode}` is not one of auto, none, required", param="tool_choice")
        echo = {"type": "allowed_tools", "mode": mode, "tools": [{"type": "function", "name": n} for n in sorted(allowed)]}
        core = mode
    else:
        raise OpenRespError(400, "tool_choice is not a known form", param="tool_choice")
    visible = [t for t in flat if allowed is None or t["name"] in allowed]
    if core == "required" and len(visible) == 1:   # one eligible tool: a required call is a call to it
        core = {"type": "function", "function": {"name": visible[0]["name"]}}
    core_tools = [{"type": "function", "function": {k: v for k, v in (("name", t["name"]), ("description", t["description"]),
                                                                      ("parameters", t["parameters"])) if v is not None}}
                  for t in visible]
    return core_tools, core, echo, (allowed if allowed is not None else names)


# ------------------------------------------------------------------------------------------------ resource
def _reasoning_cfg(body: dict) -> dict | None:
    r = body.get("reasoning")
    if not isinstance(r, dict):
        return None
    eff = r.get("effort")
    summ = r.get("summary")
    return {"effort": eff if eff in ("none", "low", "medium", "high", "xhigh") else None,
            "summary": summ if summ in ("concise", "detailed", "auto") else None}


def _text_cfg(body: dict) -> dict:
    fmt = (body.get("text") or {}).get("format") if isinstance(body.get("text"), dict) else None
    out = {"format": fmt if isinstance(fmt, dict) and fmt.get("type") in ("text", "json_object", "json_schema")
           else {"type": "text"}}
    v = (body.get("text") or {}).get("verbosity") if isinstance(body.get("text"), dict) else None
    if v in ("low", "medium", "high"):
        out["verbosity"] = v
    return out


def resource(rid: str, body: dict, model: str, status: str, output: list[dict], usage: dict | None,
             created: int, error: dict | None = None, incomplete: dict | None = None, echo_tc: Any = "auto",
             tools: list[dict] | None = None) -> dict:
    num = S._num
    return {
        "id": rid, "object": "response", "created_at": created,
        "completed_at": int(time.time()) if status in ("completed", "incomplete", "failed", "cancelled") else None,
        "status": status, "incomplete_details": incomplete, "model": model,
        "previous_response_id": body.get("previous_response_id"), "instructions": body.get("instructions"),
        "output": output, "error": error, "tools": tools if tools is not None else [],
        "tool_choice": echo_tc, "truncation": body.get("truncation") if body.get("truncation") in ("auto", "disabled") else "disabled",
        "parallel_tool_calls": bool(body.get("parallel_tool_calls", True)), "text": _text_cfg(body),
        "top_p": num(body.get("top_p")) if body.get("top_p") is not None else 1.0,
        "presence_penalty": num(body.get("presence_penalty")) or 0.0,
        "frequency_penalty": num(body.get("frequency_penalty")) or 0.0,
        "top_logprobs": int(body.get("top_logprobs") or 0),
        "temperature": num(body.get("temperature")) if body.get("temperature") is not None else 1.0,
        "reasoning": _reasoning_cfg(body), "usage": usage,
        "max_output_tokens": S._num(body.get("max_output_tokens"), int),
        "max_tool_calls": S._num(body.get("max_tool_calls"), int), "store": bool(body.get("store", True)),
        "background": bool(body.get("background", False)), "service_tier": str(body.get("service_tier") or "default"),
        "metadata": body.get("metadata") if isinstance(body.get("metadata"), dict) else {},
        "safety_identifier": body.get("safety_identifier"), "prompt_cache_key": body.get("prompt_cache_key"),
        "output_text": "".join(p.get("text", "") for it in output if it.get("type") == "message"
                               for p in it.get("content") or [] if p.get("type") == "output_text"),
    }


def _usage(out: S.GenOut, bundle) -> dict:
    rt = 0
    if out.reasoning:
        try:
            rt = len(bundle.tokenizer.encode(out.reasoning, add_special_tokens=False))
        except Exception:
            rt = 0
    return {"input_tokens": out.prompt_tokens, "output_tokens": out.completion_tokens,
            "total_tokens": out.prompt_tokens + out.completion_tokens,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": min(rt, out.completion_tokens)}}


# ------------------------------------------------------------------------------------------------ request
def parse_request(body: dict, scope: Scope) -> tuple[S.GenReq, dict]:
    """The core request and the context to store: (GenReq, {input, context, allowed, echo_tc, tools})."""
    if not isinstance(body, dict):
        raise OpenRespError(400, "the request body must be a JSON object")
    for k, kind in (("temperature", float), ("top_p", float), ("max_output_tokens", int)):
        if body.get(k) is not None:
            try:
                kind(body[k])
            except (TypeError, ValueError):
                raise OpenRespError(400, f"`{k}` must be a number", param=k) from None
    prev_ctx: list[dict] = []
    prev = body.get("previous_response_id")
    if prev:
        rec = scope.find(str(prev))
        if rec is None:
            raise OpenRespError(404 if scope.local is None else 400, f"Previous response with id '{prev}' not found.",
                                "previous_response_not_found", "previous_response_id",
                                "not_found" if scope.local is None else "invalid_request")
        prev_ctx = [dict(m) for m in rec["context"] if m.get("role") != "system"]
    items = normalize_input(body.get("input"))
    known = _calls_in(prev_ctx)
    new = to_messages(items, scope, known)
    msgs = ([{"role": "system", "content": str(body["instructions"])}] if body.get("instructions") else []) + prev_ctx + new
    if not any(m.get("role") != "system" for m in msgs):
        raise OpenRespError(400, "input is empty: send at least one message", param="input")
    tools, core_tc, echo_tc, allowed = tools_of(body)
    tf = _text_cfg(body)["format"]
    rf = ({"type": "json_schema", "json_schema": {"schema": tf.get("schema")}} if tf.get("type") == "json_schema"
          else ({"type": "json_object"} if tf.get("type") == "json_object" else None))
    req = S.GenReq(messages=msgs, tools=tools, tool_choice=core_tc if tools else "none",
                   max_tokens=S._num(body.get("max_output_tokens"), int), temperature=S._num(body.get("temperature")),
                   top_p=S._num(body.get("top_p")), top_k=S._num(body.get("top_k"), int),
                   presence_penalty=S._num(body.get("presence_penalty")),
                   frequency_penalty=S._num(body.get("frequency_penalty")), seed=S._num(body.get("seed"), int),
                   template_kwargs=S._template_kw(body), response_format=rf, model=str(body.get("model") or ""),
                   endpoint="/v1/responses")
    flat = [_flat_tool(t) for t in body.get("tools") or []]
    return req, {"input": items, "context": msgs, "allowed": allowed, "echo_tc": echo_tc, "tools": flat}


class _Watch:
    """`is_disconnected` for the core: the HTTP request's, or a flag the WebSocket / gRPC side sets."""

    def __init__(self, request=None, flag: asyncio.Event | None = None, stop=None):
        self.request, self.flag, self.stop = request, flag, stop

    async def is_disconnected(self) -> bool:
        if self.stop is not None and self.stop.is_set():
            return True
        if self.flag is not None and self.flag.is_set():
            return True
        return bool(self.request is not None and await self.request.is_disconnected())


# ------------------------------------------------------------------------------------------------ run
async def run(body: dict, scope: Scope, watch: _Watch | None = None, rid: str | None = None) -> AsyncIterator[dict]:
    """Open Responses events for one request, each with its `sequence_number`; the last one is terminal. A request
    error before generation raises OpenRespError (the transports answer it as an HTTP / WS / gRPC error)."""
    req, ctx = parse_request(body, scope)
    req = await S._bundle_for(req)
    bundle = req.bundle
    model = bundle.repo_id
    rid = rid or _id("resp")
    created = int(time.time())
    seq = [0]
    out_items: list[dict] = []
    calls_kept = [0]
    max_calls = S._num(body.get("max_tool_calls"), int)
    parallel = bool(body.get("parallel_tool_calls", True))

    def ev(kind: str, **kw) -> dict:
        seq[0] += 1
        return {"type": kind, "sequence_number": seq[0], **kw}

    def res(status, usage=None, error=None, incomplete=None, output=None):
        return resource(rid, body, model, status, out_items if output is None else output, usage, created, error,
                        incomplete, ctx["echo_tc"], ctx["tools"])

    yield ev("response.created", response=res("in_progress"))
    yield ev("response.in_progress", response=res("in_progress"))
    open_item: dict | None = None
    buf = {"text": ""}

    def close(final: str = "completed"):
        nonlocal open_item
        it, open_item = open_item, None
        if it is None:
            return
        idx = len(out_items) - 1
        if it["type"] == "message":
            part = {"type": "output_text", "text": buf["text"], "annotations": [], "logprobs": []}
            it.update(content=[part], status=final)
            yield ev("response.output_text.done", item_id=it["id"], output_index=idx, content_index=0, text=buf["text"],
                     logprobs=[])
            yield ev("response.content_part.done", item_id=it["id"], output_index=idx, content_index=0, part=part)
        else:   # reasoning
            part = {"type": "reasoning_text", "text": buf["text"]}
            it.update(content=[part], status=final)
            yield ev("response.reasoning.done", item_id=it["id"], output_index=idx, content_index=0, text=buf["text"])
            yield ev("response.content_part.done", item_id=it["id"], output_index=idx, content_index=0, part=part)
        yield ev("response.output_item.done", output_index=idx, item=dict(it))

    def opened(kind: str):
        nonlocal open_item
        if kind == "message":
            it = {"type": "message", "id": _id("msg"), "status": "in_progress", "role": "assistant", "content": []}
            part = {"type": "output_text", "text": "", "annotations": [], "logprobs": []}
        else:
            it = {"type": "reasoning", "id": _id("rs"), "status": "in_progress", "summary": [], "content": []}
            part = {"type": "reasoning_text", "text": ""}
        out_items.append(it)
        open_item, buf["text"] = it, ""
        idx = len(out_items) - 1
        yield ev("response.output_item.added", output_index=idx, item=dict(it))
        yield ev("response.content_part.added", item_id=it["id"], output_index=idx, content_index=0, part=part)

    done = None
    try:
        async for kind, v in S._events(req, watch):
            if kind in ("text", "reasoning"):
                want = "message" if kind == "text" else "reasoning"
                if open_item is None or open_item["type"] != want:
                    for x in close():
                        yield x
                    for x in opened(want):
                        yield x
                buf["text"] += v
                idx = len(out_items) - 1
                yield ev("response.output_text.delta" if kind == "text" else "response.reasoning.delta",
                         item_id=open_item["id"], output_index=idx, content_index=0, delta=v,
                         **({"logprobs": []} if kind == "text" else {}))
            elif kind == "tool":
                if v["name"] not in ctx["allowed"] or (not parallel and calls_kept[0] >= 1) or (
                        max_calls is not None and calls_kept[0] >= max_calls):
                    log_space("API", f"/v1/responses: dropped call `{v['name']}` (tool_choice / parallel / max_tool_calls)")
                    continue
                calls_kept[0] += 1
                for x in close():
                    yield x
                args = T.args_json(v["arguments"])
                it = {"type": "function_call", "id": _id("fc"), "call_id": v["id"], "name": v["name"], "arguments": "",
                      "status": "in_progress"}
                out_items.append(it)
                idx = len(out_items) - 1
                yield ev("response.output_item.added", output_index=idx, item=dict(it))
                yield ev("response.function_call_arguments.delta", item_id=it["id"], output_index=idx, delta=args)
                yield ev("response.function_call_arguments.done", item_id=it["id"], output_index=idx, arguments=args)
                it.update(arguments=args, status="completed")
                yield ev("response.output_item.done", output_index=idx, item=dict(it))
            elif kind == "done":
                done = v
        if done is None:   # the client went away, or the response was cancelled
            for x in close("incomplete"):
                yield x
            yield ev("response.incomplete" if not (watch and watch.stop and watch.stop.is_set()) else "response.failed",
                     response=res("cancelled" if watch and watch.stop and watch.stop.is_set() else "incomplete",
                                  incomplete={"reason": "cancelled"}))
            return
        length = done.finish == "length"
        for x in close("incomplete" if length else "completed"):
            yield x
        if not out_items:   # nothing generated: still one (empty) assistant message
            for x in opened("message"):
                yield x
            for x in close("incomplete" if length else "completed"):
                yield x
        has_calls = any(i["type"] == "function_call" for i in out_items)
        for i in out_items:
            if i["type"] == "message":
                i["phase"] = "commentary" if has_calls else "final_answer"
        usage = _usage(done, bundle)
        final = res("incomplete" if length else "completed", usage,
                    incomplete={"reason": "max_output_tokens"} if length else None)
        assistant = {"role": "assistant", "content": final["output_text"]}
        calls = [{"id": i["call_id"], "type": "function", "function": {"name": i["name"], "arguments": i["arguments"]}}
                 for i in out_items if i["type"] == "function_call"]
        if calls:
            assistant["tool_calls"] = calls
        scope.keep(rid, {"response": final, "input": ctx["input"], "context": ctx["context"] + [assistant]},
                   bool(body.get("store", True)))
        yield ev("response.incomplete" if length else "response.completed", response=final)
    except S.ApiError as e:
        err = e if isinstance(e, OpenRespError) else OpenRespError(e.status, e.message, e.kind,
                                                                    type_=ERROR_TYPES.get(e.status, "server_error"))
        for x in close("incomplete"):
            yield x
        yield ev("error", error=err.payload())
        yield ev("response.failed", response=res("failed", error={"code": err.code, "message": err.message}))


async def collect(body: dict, scope: Scope, watch: _Watch | None = None, rid: str | None = None) -> dict:
    """The terminal ResponseResource of `run` (non-streaming requests)."""
    last = None
    async for e in run(body, scope, watch, rid):
        last = e
        if e["type"] == "error":
            err = e["error"]
            raise OpenRespError(500 if err["type"] == "server_error" else 400, err["message"], err["code"], err["param"],
                                err["type"])
    return last["response"]


# ------------------------------------------------------------------------------------------------ compact
_SUMMARY_PROMPT = ("Summarize the conversation above for a fresh context window. Keep every fact, decision, name, "
                   "number, instruction and open task; drop pleasantries. Write it as compact notes.")


async def compact(body: dict, scope: Scope) -> dict:
    """POST /v1/responses/compact: the context window as one `compaction` item. Short windows are kept word for word;
    longer ones keep the last two messages and a summary of the rest, written by the model."""
    if not isinstance(body, dict) or not str(body.get("model") or "").strip():
        raise OpenRespError(400, "`model` is required", "missing_required_parameter", "model")
    prev_ctx: list[dict] = []
    if body.get("previous_response_id"):
        rec = scope.find(str(body["previous_response_id"]))
        if rec is None:
            raise OpenRespError(404, f"Previous response with id '{body['previous_response_id']}' not found.",
                                "previous_response_not_found", "previous_response_id")
        prev_ctx = [m for m in rec["context"] if m.get("role") != "system"]
    items = normalize_input(body.get("input"))
    msgs = prev_ctx + to_messages(items, scope, _calls_in(prev_ctx))
    if body.get("instructions"):
        msgs = [{"role": "system", "content": str(body["instructions"])}] + msgs
    if not msgs:
        raise OpenRespError(400, "nothing to compact: send input or previous_response_id", param="input")
    text = "\n".join(f"{m['role']}: {m.get('content') or ''}" for m in msgs)
    est = max(1, len(text) // 4)
    usage = {"input_tokens": est, "output_tokens": 0, "total_tokens": est, "input_tokens_details": {"cached_tokens": 0},
             "output_tokens_details": {"reasoning_tokens": 0}}
    keep = msgs
    if est > COMPACT_VERBATIM and len(msgs) > 3:
        head, tail = msgs[:-2], msgs[-2:]
        sreq = S.GenReq(messages=[m for m in head if m.get("role") in ("system", "user", "assistant")]
                        + [{"role": "user", "content": _SUMMARY_PROMPT}], max_tokens=768, temperature=0.2,
                        template_kwargs={"enable_thinking": False}, model=str(body["model"]), endpoint="/v1/responses/compact")
        sreq = await S._bundle_for(sreq)
        out, _ = await S._collect(sreq, None)
        usage.update(input_tokens=out.prompt_tokens, output_tokens=out.completion_tokens,
                     total_tokens=out.prompt_tokens + out.completion_tokens)
        keep = [{"role": "system", "content": "Summary of the earlier conversation:\n" + out.text.strip()}] + tail
    enc = "bistro.v1." + base64.urlsafe_b64encode(json.dumps({"messages": keep}, ensure_ascii=False).encode()).decode().rstrip("=")
    return {"id": _id("cmp"), "object": "response.compaction", "created_at": int(time.time()),
            "output": [{"type": "compaction", "id": _id("cmp"), "encrypted_content": enc, "created_by": "slm-bistro"}],
            "usage": usage}


# ------------------------------------------------------------------------------------------------ background
async def start_background(body: dict, scope: Scope) -> dict:
    rid = _id("resp")
    stop = asyncio.Event()
    parse_request(body, scope)   # request errors answer the POST itself
    holder = {"resource": resource(rid, body, str(body.get("model") or ""), "queued", [], None, int(time.time()))}

    async def work():
        try:
            async for e in run(body, scope, _Watch(stop=stop), rid):
                if "response" in e:
                    holder["resource"] = e["response"]
        except S.ApiError as e:
            holder["resource"] = dict(holder["resource"], status="failed", error={"code": e.kind, "message": e.message})
        finally:
            if holder["resource"]["status"] in ("queued", "in_progress"):
                holder["resource"] = dict(holder["resource"], status="cancelled", completed_at=int(time.time()))
            rec = scope.find(rid) or {"input": normalize_input(body.get("input")), "context": []}
            STORE.put(rid, {**rec, "response": holder["resource"]})

    BACKGROUND[rid] = {"stop": stop, "holder": holder, "task": asyncio.create_task(work())}
    return holder["resource"]


def get(rid: str) -> dict:
    if rid in BACKGROUND and not BACKGROUND[rid]["task"].done():
        return BACKGROUND[rid]["holder"]["resource"]
    rec = STORE.get(rid)
    if rec is None:
        raise OpenRespError(404, f"Response with id '{rid}' not found.", "response_not_found", "response_id")
    return rec["response"]


def delete(rid: str) -> dict:
    if STORE.pop(rid) is None and rid not in BACKGROUND:
        raise OpenRespError(404, f"Response with id '{rid}' not found.", "response_not_found", "response_id")
    BACKGROUND.pop(rid, None)
    return {"id": rid, "object": "response", "deleted": True}


def cancel(rid: str) -> dict:
    bg = BACKGROUND.get(rid)
    if bg is None:
        raise OpenRespError(400, f"Response '{rid}' is not a background response (only those can be cancelled).",
                            "not_cancellable", "response_id")
    bg["stop"].set()
    return dict(bg["holder"]["resource"], status="cancelled")


def input_items(rid: str) -> dict:
    rec = STORE.get(rid)
    if rec is None:
        raise OpenRespError(404, f"Response with id '{rid}' not found.", "response_not_found", "response_id")
    data = [dict(i, status=i.get("status") or "completed") for i in rec["input"]]
    return {"object": "list", "data": data, "first_id": data[0]["id"] if data else None,
            "last_id": data[-1]["id"] if data else None, "has_more": False}


# ------------------------------------------------------------------------------------------------ HTTP / WS
def ws_error(status: int, err: OpenRespError) -> dict:
    return {"type": "error", "status": status, "error": err.payload()}


class Session:
    """WebSocket mode, shared by `WS /v1/responses` and gRPC `Responses.Session`: `response.create` turns run one
    after another, with a connection-local store (so `store: false` chains continue on this connection only). A turn
    that fails evicts the `previous_response_id` it continued from; connections end after 60 minutes."""

    def __init__(self):
        self.scope = Scope(Store(keep=64))
        self.gone = asyncio.Event()
        self.opened = time.time()
        self.expired = False

    async def turn(self, msg: Any) -> AsyncIterator[dict]:
        if time.time() - self.opened > WS_LIMIT_S:
            self.expired = True
            yield ws_error(400, OpenRespError(400, "this connection reached its 60-minute limit: open a new one",
                                              "websocket_connection_limit_reached"))
            return
        if not isinstance(msg, dict) or msg.get("type") != "response.create":
            yield ws_error(400, OpenRespError(400, "send `response.create` messages", param="type"))
            return
        body = {k: v for k, v in msg.items() if k not in ("type", "stream", "stream_options", "background")}
        prev = str(body.get("previous_response_id") or "")
        gen = run(body, self.scope, _Watch(flag=self.gone))
        try:
            async for e in gen:
                yield e
                if e["type"] == "error":   # the error ends the turn for the client: its response.failed is not sent
                    self.scope.evict(prev)
                    return
        except S.ApiError as e:
            self.scope.evict(prev)
            err = e if isinstance(e, OpenRespError) else OpenRespError(e.status, e.message, e.kind)
            yield ws_error(400 if err.code == "previous_response_not_found" else err.status, err)
        finally:
            await gen.aclose()


def sse(e: dict) -> str:
    return f"event: {e['type']}\ndata: {json.dumps(e, ensure_ascii=False)}\n\n"


async def body_of(request) -> dict:
    ct = (request.headers.get("content-type") or "").lower()
    if "application/x-www-form-urlencoded" in ct or "multipart/form-data" in ct:
        form = await request.form()
        out = {}
        for k, v in form.multi_items():
            try:
                out[k] = json.loads(v) if isinstance(v, str) else v
            except (ValueError, TypeError):
                out[k] = v
        return out
    try:
        b = await request.json()
    except Exception:
        raise OpenRespError(400, "the request body is not JSON") from None
    if not isinstance(b, dict):
        raise OpenRespError(400, "the request body must be a JSON object")
    return b


def mount(app) -> None:
    """The Open Responses routes on the API server's FastAPI app."""
    @app.post("/v1/responses")
    async def create(request: Request):
        body = await body_of(request)
        scope = Scope()
        if body.get("background") and not body.get("stream"):
            return JSONResponse(await start_background(body, scope))
        if not body.get("stream"):
            return JSONResponse(await collect(body, scope, _Watch(request)))
        gen = run(body, scope, _Watch(request))
        first = await gen.__anext__()   # request errors become an HTTP error, not a stream

        async def stream():
            yield sse(first)
            async for e in gen:
                yield sse(e)

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/v1/responses/compact")
    async def compact_route(request: Request):
        return JSONResponse(await compact(await body_of(request), Scope()))

    @app.get("/v1/responses/{rid}")
    async def get_route(rid: str):
        return JSONResponse(get(rid))

    @app.delete("/v1/responses/{rid}")
    async def delete_route(rid: str):
        return JSONResponse(delete(rid))

    @app.post("/v1/responses/{rid}/cancel")
    async def cancel_route(rid: str):
        return JSONResponse(cancel(rid))

    @app.get("/v1/responses/{rid}/input_items")
    async def items_route(rid: str):
        return JSONResponse(input_items(rid))

    @app.websocket("/v1/responses")
    async def ws(socket: WebSocket):
        key = S._key()
        if key:
            h = socket.headers.get("authorization") or ""
            got = h[7:].strip() if h.lower().startswith("bearer ") else (socket.headers.get("x-api-key") or "")
            if got != key:
                await socket.close(code=1008, reason="invalid or missing API key")
                return
        await socket.accept()
        sess = Session()
        try:
            while True:
                raw = await socket.receive_text()
                try:
                    msg = json.loads(raw)
                except ValueError:
                    await socket.send_text(json.dumps(ws_error(400, OpenRespError(400, "the message is not JSON"))))
                    continue
                async for e in sess.turn(msg):
                    await socket.send_text(json.dumps(e, ensure_ascii=False))
                if sess.expired:
                    await socket.close()
                    return
        except WebSocketDisconnect:
            sess.gone.set()
