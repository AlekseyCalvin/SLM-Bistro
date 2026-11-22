"""Gemini-compatible content, function calls, typed generation, streaming and token counting.

This is a local protocol adapter over the same model runtimes, not a proxy to Google's service. Cloud-hosted
search/code execution, Google file IDs and provider safety ratings are not fabricated by this adapter.
"""
from __future__ import annotations

import json
import re
import uuid


def _get(value, camel, default=None):
    snake = re.sub(r"(?<!^)(?=[A-Z])", "_", camel).lower()
    return value.get(camel, value.get(snake, default))


def schema(value):
    """Convert the legacy Google Schema enum spelling; retain recursive JSON Schema refs verbatim."""
    if isinstance(value, list):
        return [schema(v) for v in value]
    if not isinstance(value, dict):
        return value
    out = {k: schema(v) for k, v in value.items() if k not in ("nullable", "propertyOrdering")}
    if isinstance(out.get("type"), str):
        out["type"] = out["type"].lower()
    if value.get("nullable"):
        out = {"anyOf": [out, {"type": "null"}]}
    return out


def request(body, model, endpoint):
    from . import serve as S
    from . import tools as T
    messages, pending = [], {}
    system = _get(body, "systemInstruction")
    if system:
        messages.append({"role": "system", "content": "".join(p.get("text", "") for p in system.get("parts", []))})
    for turn in body.get("contents", []):
        role = "assistant" if turn.get("role") == "model" else "user"
        parts, calls, thoughts = [], [], []
        def flush():
            if parts or calls or thoughts:
                msg = {"role": role, "content": list(parts)}
                if calls:
                    msg["tool_calls"] = list(calls)
                if thoughts:
                    msg["reasoning_content"] = "".join(thoughts)
                messages.append(msg)
                parts.clear(); calls.clear(); thoughts.clear()
        for part in turn.get("parts", []):
            if "text" in part:
                if part.get("thought"):
                    thoughts.append(part["text"])
                else:
                    parts.append({"type": "text", "text": part["text"]})
            elif _get(part, "functionCall") is not None:
                call = _get(part, "functionCall")
                cid = call.get("id") or T.call_id()
                pending.setdefault(call["name"], []).append(cid)
                calls.append({"id": cid, "type": "function", "function": {
                    "name": call["name"], "arguments": call.get("args", {})}})
            elif _get(part, "functionResponse") is not None:
                result = _get(part, "functionResponse")
                flush()
                ids = pending.get(result["name"], [])
                cid = result.get("id") or (ids[0] if ids else T.call_id())
                if cid in ids:
                    ids.remove(cid)
                messages.append({"role": "tool", "tool_call_id": cid, "name": result["name"],
                                 "content": json.dumps(result.get("response", {}), ensure_ascii=False)})
            elif _get(part, "inlineData") is not None or _get(part, "fileData") is not None:
                inline = _get(part, "inlineData")
                blob = inline if inline is not None else _get(part, "fileData")
                mime = _get(blob, "mimeType", "")
                kind = mime.split("/", 1)[0]
                if kind not in ("image", "audio", "video"):
                    raise S.ApiError(400, f"Media type {mime!r} is not a native model input; index documents through RAG")
                uri = f"data:{mime};base64,{blob['data']}" if inline is not None else _get(blob, "fileUri", "")
                if str(uri).startswith(("gs:", "https://generativelanguage.googleapis.com/")):
                    raise S.ApiError(400, "Google-hosted file IDs need a local file, data URI or accessible HTTP URL")
                parts.append({"type": kind, kind: uri})
            else:
                raise S.ApiError(400, "Unsupported content part: " + ", ".join(part))
        flush()
    tools = []
    for group in body.get("tools", []):
        declarations = _get(group, "functionDeclarations")
        if declarations is None:
            raise S.ApiError(400, "Local Gemini endpoints accept functionDeclarations; hosted search/code tools need their provider")
        for declaration in declarations:
            tools.append({"type": "function", "function": {"name": declaration["name"],
                "description": declaration.get("description", ""), "parameters": schema(
                    _get(declaration, "parametersJsonSchema", declaration.get("parameters", {"type": "object"})))}})
    function_config = _get(_get(body, "toolConfig", {}), "functionCallingConfig", {})
    mode = str(function_config.get("mode", "AUTO")).upper()
    if mode not in ("AUTO", "NONE", "ANY", "VALIDATED", "MODE_UNSPECIFIED"):
        raise S.ApiError(400, "Unknown function calling mode: " + mode)
    allowed = _get(function_config, "allowedFunctionNames", [])
    if allowed:
        known = {t["function"]["name"] for t in tools}
        if set(allowed) - known:
            raise S.ApiError(400, "allowedFunctionNames must name a declared function")
        tools = [t for t in tools if t["function"]["name"] in allowed]
    choice = "none" if mode == "NONE" else "required" if mode == "ANY" else "auto"
    if mode == "ANY" and len(tools) == 1:
        choice = {"type": "function", "function": {"name": tools[0]["function"]["name"]}}
    config = _get(body, "generationConfig", {})
    fmt = None
    output_schema = _get(config, "responseJsonSchema", _get(config, "responseSchema"))
    mime = _get(config, "responseMimeType", "text/plain")
    if mime == "text/x.enum":
        values = (output_schema or {}).get("enum", [])
        if not values or not all(isinstance(v, str) for v in values):
            raise S.ApiError(400, "text/x.enum requires a nonempty string enum")
        fmt = {"type": "regex", "regex": "(" + "|".join(re.escape(v) for v in values) + ")"}
    elif output_schema is not None:
        fmt = {"type": "json_schema", "json_schema": {"name": "response", "schema": schema(output_schema)}}
    elif mime == "application/json":
        fmt = {"type": "json_object"}
    elif mime != "text/plain":
        raise S.ApiError(400, f"Response MIME type {mime!r} is not supported by this text-generation endpoint")
    thinking = _get(config, "thinkingConfig", {})
    kwargs = {}
    if _get(thinking, "thinkingBudget") is not None:
        kwargs["enable_thinking"] = _get(thinking, "thinkingBudget") != 0
    if _get(thinking, "thinkingLevel") is not None:
        kwargs["reasoning_effort"] = str(_get(thinking, "thinkingLevel")).lower()
    return S.GenReq(messages=messages, tools=tools, tool_choice=choice, response_format=fmt, model=model,
                    endpoint=endpoint, max_tokens=_get(config, "maxOutputTokens"), temperature=config.get("temperature"),
                    top_p=_get(config, "topP"), top_k=_get(config, "topK"), seed=config.get("seed"),
                    stop=_get(config, "stopSequences", []), presence_penalty=_get(config, "presencePenalty"),
                    frequency_penalty=_get(config, "frequencyPenalty"), template_kwargs=kwargs)


def _candidate(out, index=0):
    parts = []
    if out.reasoning:
        parts.append({"text": out.reasoning, "thought": True})
    if out.text:
        parts.append({"text": out.text})
    parts.extend({"functionCall": {"name": c["name"], "args": c["arguments"], "id": c["id"]}} for c in out.calls)
    return {"index": index, "content": {"role": "model", "parts": parts},
            "finishReason": "MAX_TOKENS" if out.finish == "length" else "STOP"}


def _usage(out):
    return {"promptTokenCount": out.prompt_tokens, "candidatesTokenCount": out.completion_tokens,
            "totalTokenCount": out.prompt_tokens + out.completion_tokens}


def model_list():
    from . import serve as S
    return {"models": [{"name": "models/" + e["id"], "displayName": e["id"],
            "supportedGenerationMethods": ["generateContent", "streamGenerateContent", "countTokens"]}
                       for e in S.model_entries()]}


def mount(app, body_of):
    from fastapi import Request
    from starlette.concurrency import run_in_threadpool
    from starlette.responses import JSONResponse, StreamingResponse
    from . import serve as S

    async def generate(model: str, request_: Request):
        body = await body_of(request_)
        endpoint = request_.url.path
        if body.get("cachedContent"):
            raise S.ApiError(400, "Provider cachedContent IDs are not local conversation IDs; send their contents")
        req = await S._bundle_for(request(body, model, endpoint))
        count = int(_get(_get(body, "generationConfig", {}), "candidateCount", 1))
        if count < 1:
            raise S.ApiError(400, "candidateCount must be positive")
        rid = "bistro-" + uuid.uuid4().hex
        if endpoint.endswith(":generateContent"):
            candidates, usage = [], None
            for index in range(count):
                out, _ = await S._collect(req, request_)
                candidates.append(_candidate(out, index))
                if usage is None:
                    usage = _usage(out)
                else:
                    usage["candidatesTokenCount"] += out.completion_tokens
                    usage["totalTokenCount"] = usage["promptTokenCount"] + usage["candidatesTokenCount"]
            return JSONResponse({"candidates": candidates, "usageMetadata": usage, "modelVersion": req.bundle.repo_id,
                                 "responseId": rid})
        async def stream():
            for index in range(count):
                try:
                    async for kind, value in S._events(req, request_):
                        chunk = {"modelVersion": req.bundle.repo_id, "responseId": rid}
                        part = None
                        if kind in ("text", "reasoning"):
                            part = {"text": value, **({"thought": True} if kind == "reasoning" else {})}
                        elif kind == "tool":
                            part = {"functionCall": {"name": value["name"], "args": value["arguments"], "id": value["id"]}}
                        elif kind == "done":
                            candidate = _candidate(value, index)
                            candidate["content"]["parts"] = []  # final metadata must not repeat streamed text/calls
                            chunk.update(candidates=[candidate], usageMetadata=_usage(value))
                        else:
                            continue
                        if part:
                            chunk["candidates"] = [{"index": index, "content": {"role": "model", "parts": [part]}}]
                        yield S._sse(chunk)
                except S.ApiError as error:
                    yield S._sse({"error": {"code": error.status, "message": error.message, "status": "INTERNAL"}})
                    return
        return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    async def count(model: str, request_: Request):
        body = await body_of(request_)
        body = _get(body, "generateContentRequest", body)
        req = await S._bundle_for(request(body, model, request_.url.path))
        return {"totalTokens": await run_in_threadpool(S.count_tokens, req)}

    async def models():
        return model_list()

    # Use concrete annotations: FastAPI resolves them against the module globals, not this local scope.
    generate.__annotations__["request_"] = count.__annotations__["request_"] = Request
    for version in ("v1beta", "v1"):
        if version == "v1beta":
            app.add_api_route(f"/{version}/models", models, methods=["GET"])
        for operation in ("generateContent", "streamGenerateContent"):
            app.add_api_route(f"/{version}/models/{{model:path}}:{operation}", generate, methods=["POST"])
        app.add_api_route(f"/{version}/models/{{model:path}}:countTokens", count, methods=["POST"])
