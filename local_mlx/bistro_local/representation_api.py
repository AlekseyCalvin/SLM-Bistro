"""HTTP embeddings, reranking and retrieval behind the parent server's authentication."""
from __future__ import annotations

import base64
from fastapi import Request
from starlette.concurrency import run_in_threadpool


def mount(app, body_of):
    from . import serve as S, retrieval
    from .representations import ENGINE

    @app.post("/v1/embeddings")
    async def embeddings(request: Request):
        body = await body_of(request)
        inputs = body.get("input")
        if isinstance(inputs, str):
            inputs = [inputs]
        if not isinstance(inputs, list) or not inputs or not all(isinstance(v, (str, dict)) for v in inputs):
            raise S.ApiError(400, "input must be text or an array of text/multimodal inputs")
        if not body.get("model"):
            raise S.ApiError(400, "Choose an embedding model")
        encoding = body.get("encoding_format", "float")
        if encoding not in ("float", "base64"):
            raise S.ApiError(400, "encoding_format must be float or base64")
        def run():
            with S.LOCK:
                values = ENGINE.embed(body["model"], inputs, body.get("backend", "auto"),
                                      batch_size=int(body.get("batch_size", 8)),
                                      max_length=int(body.get("max_length", 512)), pooling=body.get("pooling", "auto"),
                                      dimensions=int(body["dimensions"]) if body.get("dimensions") not in (None, "") else None)
                tokens = ENGINE.last.get("prompt_tokens")
                if tokens is None:
                    tokens = sum(min(int(body.get("max_length", 512)), len(ENGINE.current.tokenizer.encode(v)))
                                 for v in inputs if isinstance(v, str))
                return values, tokens
        values, tokens = await run_in_threadpool(run)
        return {"object": "list", "model": body["model"], "data": [
            {"object": "embedding", "index": i, "embedding": v.tolist() if encoding == "float" else
             base64.b64encode(v.astype("<f4").tobytes()).decode()} for i, v in enumerate(values)],
             "usage": {"prompt_tokens": tokens, "total_tokens": tokens}}

    @app.post("/v1/rerank")
    async def rerank(request: Request):
        body = await body_of(request)
        documents = body.get("documents")
        if not isinstance(documents, list) or not body.get("query") or not body.get("model"):
            raise S.ApiError(400, "Reranking requires model, query and documents")
        documents = [d.get("text", "") if isinstance(d, dict) else d for d in documents]
        if not all(isinstance(d, str) for d in documents):
            raise S.ApiError(400, "Reranker documents must be strings or text objects")
        def run():
            with S.LOCK:
                return ENGINE.rerank(body["model"], body["query"], documents, body.get("backend", "auto"), body.get("top_n"))
        return {"results": await run_in_threadpool(run), "model": body["model"]}

    @app.post("/v1/bistro/retrieve")
    async def retrieve(request: Request):
        body = await body_of(request)
        def run():
            with S.LOCK:
                return retrieval.search(body["index"], body["query"], int(body.get("top_k", 5)), body.get("backend"),
                                        bool(body.get("hybrid", True)), body.get("reranker", ""))
        return {"results": await run_in_threadpool(run)}

    @app.post("/v1/bistro/decisions")
    async def decisions(request: Request):
        from .decisions import predict
        body = await body_of(request)
        return await run_in_threadpool(predict, body["model"], body.get("state"), body["questions"],
                                       body.get("backend", "auto"), body.get("media"),
                                       int(body.get("samples", 1)), body.get("calibration_rows"))

    @app.post("/v1/bistro/decisions/calibrate")
    async def decision_calibration(request: Request):
        from .decisions import calibrate_remote
        body = await body_of(request)
        return await run_in_threadpool(calibrate_remote, body["model"], body.get("rows") or [],
                                       int(body.get("samples", 1)), int(body.get("max_rows", 32)))
