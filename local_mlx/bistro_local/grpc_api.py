"""gRPC service of the API server (`proto/openresponses.proto`): Open Responses (Create, CreateStream, Session as
the WebSocket mode, Compact, Get, Delete, Cancel, InputItems), Chat Completions and Models.

The calls go through `responses_api` and `serve`, the code the HTTP routes run, so the two transports answer
alike. Objects travel as google.protobuf.Struct; integral numbers in requests are read back as ints. The server
runs grpc.aio on its own thread and event loop beside uvicorn, with the standard health service
(`grpc.health.v1`) and server reflection (so `grpcurl` and Postman list the methods without the .proto)."""
from __future__ import annotations

import asyncio
import json
import os
import threading
from typing import Any

# before grpc loads: the app forks helpers (sysctl, llama-server) while gRPC threads run, and fork support would log
# a line for each fork
os.environ.setdefault("GRPC_ENABLE_FORK_SUPPORT", "false")
os.environ.setdefault("GRPC_VERBOSITY", "ERROR")

import grpc  # noqa: E402
from google.protobuf import json_format, struct_pb2

from bistro.telemetry import log_space

from . import responses_api as R
from . import serve as S
from .proto import openresponses_pb2 as pb
from .proto import openresponses_pb2_grpc as pbg

PACKAGE = "bistro.openresponses.v1"
OPEN_METHODS = ("/grpc.health.v1.", "/grpc.reflection.")   # no key needed
STATUS = {400: grpc.StatusCode.INVALID_ARGUMENT, 401: grpc.StatusCode.UNAUTHENTICATED,
          404: grpc.StatusCode.NOT_FOUND, 422: grpc.StatusCode.INVALID_ARGUMENT,
          429: grpc.StatusCode.RESOURCE_EXHAUSTED, 499: grpc.StatusCode.CANCELLED}


# ------------------------------------------------------------------------------------------------ conversion
def _ints(v: Any) -> Any:
    if isinstance(v, float) and v.is_integer() and abs(v) < 2 ** 53:
        return int(v)
    if isinstance(v, dict):
        return {k: _ints(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_ints(x) for x in v]
    return v


def to_dict(s: struct_pb2.Struct) -> dict:
    return _ints(json_format.MessageToDict(s, preserving_proto_field_name=True))


def to_struct(d: dict) -> struct_pb2.Struct:
    s = struct_pb2.Struct()
    s.update(json.loads(json.dumps(d, default=str)))
    return s


def body(d: dict) -> pb.Body:
    return pb.Body(body=to_struct(d))


def event(e: dict) -> pb.Event:
    return pb.Event(type=str(e.get("type") or ""), sequence_number=int(e.get("sequence_number") or 0), data=to_struct(e))


async def _abort(context, e: Exception):
    if not isinstance(e, S.ApiError):
        log_space("API", f"gRPC: {type(e).__name__}: {str(e)[:300]}")
        e = S.ApiError(500, f"{type(e).__name__}: {str(e)[:500]}", "server_error")
    payload = R.error_body(e)
    context.set_trailing_metadata((("openresponses-error", json.dumps(payload)),))   # metadata is ASCII
    await context.abort(STATUS.get(e.status, grpc.StatusCode.INTERNAL), e.message)


class _Ctx:
    """`is_disconnected` for the generation core: the call was cancelled or its deadline passed."""

    def __init__(self, context):
        self.context = context

    async def is_disconnected(self) -> bool:
        return self.context.cancelled() or self.context.done()


def _counted(fn):
    async def wrapped(self, request, context):
        S.STATS["requests"] += 1
        try:
            return await fn(self, request, context)
        except (grpc.aio.AbortError, asyncio.CancelledError):
            raise
        except Exception as e:
            await _abort(context, e)
    wrapped.__name__ = fn.__name__
    return wrapped


def _counted_stream(fn):
    async def wrapped(self, request, context):
        S.STATS["requests"] += 1
        try:
            async for x in fn(self, request, context):
                yield x
        except (grpc.aio.AbortError, asyncio.CancelledError):
            raise
        except Exception as e:
            await _abort(context, e)
    wrapped.__name__ = fn.__name__
    return wrapped


# ------------------------------------------------------------------------------------------------ services
class Responses(pbg.ResponsesServicer):
    @_counted
    async def Create(self, request, context):
        b = to_dict(request.body)
        if b.get("background"):
            return body(await R.start_background(b, R.Scope()))
        b.pop("stream", None)
        return body(await R.collect(b, R.Scope(), _Ctx(context)))

    @_counted_stream
    async def CreateStream(self, request, context):
        b = to_dict(request.body)
        b.pop("background", None)
        async for e in R.run(b, R.Scope(), _Ctx(context)):
            yield event(e)

    async def Session(self, request_iterator, context):
        S.STATS["requests"] += 1
        sess = R.Session()
        try:
            async for msg in request_iterator:
                async for e in sess.turn(to_dict(msg.body)):
                    yield event(e)
                if sess.expired:
                    return
        finally:
            sess.gone.set()

    @_counted
    async def Compact(self, request, context):
        return body(await R.compact(to_dict(request.body), R.Scope()))

    @_counted
    async def Get(self, request, context):
        return body(R.get(request.id))

    @_counted
    async def Delete(self, request, context):
        return body(R.delete(request.id))

    @_counted
    async def Cancel(self, request, context):
        return body(R.cancel(request.id))

    @_counted
    async def InputItems(self, request, context):
        return body(R.input_items(request.id))


class ChatCompletions(pbg.ChatCompletionsServicer):
    @_counted
    async def Create(self, request, context):
        b = to_dict(request.body)
        b["stream"] = False
        return body(await S.openai_chat(b, _Ctx(context)))

    @_counted_stream
    async def CreateStream(self, request, context):
        b = to_dict(request.body)
        b["stream"] = True
        res = await S.openai_chat(b, _Ctx(context))
        if isinstance(res, dict):
            yield pb.Event(type=str(res.get("object") or "chat.completion"), sequence_number=1, data=to_struct(res))
            return
        n = 0
        async for chunk in res:   # SSE text from the HTTP code path: one `data:` line per chunk
            for line in str(chunk).splitlines():
                if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                    continue
                d = json.loads(line[5:].strip())
                n += 1
                yield pb.Event(type=str(d.get("object") or "chat.completion.chunk"), sequence_number=n, data=to_struct(d))


class Models(pbg.ModelsServicer):
    @_counted
    async def List(self, request, context):
        return body({"object": "list", "data": [{"id": e["id"], "object": "model", "created": 0,
                                                 "owned_by": e["id"].split("/")[0] if "/" in e["id"] else "bistro",
                                                 "loaded": e["loaded"]} for e in S.model_entries()]})


# ------------------------------------------------------------------------------------------------ auth
def _metadata_key(md) -> str:
    d = {k.lower(): v for k, v in (md or ())}
    h = d.get("authorization") or ""
    return h[7:].strip() if h.lower().startswith("bearer ") else (d.get("x-api-key") or "")


class _Auth(grpc.aio.ServerInterceptor):
    """The API key, when the server has one: `authorization: Bearer <key>` or `x-api-key` metadata."""

    async def intercept_service(self, continuation, details):
        h = await continuation(details)
        key = S._key()
        if h is None or not key or details.method.startswith(OPEN_METHODS) or _metadata_key(details.invocation_metadata) == key:
            return h

        async def deny(request, context):
            await context.abort(grpc.StatusCode.UNAUTHENTICATED, "invalid or missing API key")

        async def deny_stream(request, context):
            await context.abort(grpc.StatusCode.UNAUTHENTICATED, "invalid or missing API key")
            yield  # pragma: no cover

        kw = dict(request_deserializer=h.request_deserializer, response_serializer=h.response_serializer)
        if h.unary_unary:
            return grpc.unary_unary_rpc_method_handler(deny, **kw)
        if h.unary_stream:
            return grpc.unary_stream_rpc_method_handler(deny_stream, **kw)
        if h.stream_unary:
            return grpc.stream_unary_rpc_method_handler(deny, **kw)
        return grpc.stream_stream_rpc_method_handler(deny_stream, **kw)


# ------------------------------------------------------------------------------------------------ server
class GrpcServer:
    def __init__(self):
        self.loop: asyncio.AbstractEventLoop | None = None
        self.server: grpc.aio.Server | None = None
        self.thread: threading.Thread | None = None
        self.address = ""
        self.error = ""

    @property
    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive() and self.server is not None

    def start(self, host: str, port: int) -> str:
        self.stop()
        ready = threading.Event()
        self.error = ""

        async def serve():
            from grpc_health.v1 import health_pb2, health_pb2_grpc
            from grpc_health.v1.health import aio as health_aio
            from grpc_reflection.v1alpha import reflection
            server = grpc.aio.server(interceptors=[_Auth()], options=[
                ("grpc.max_receive_message_length", 64 * 1024 * 1024), ("grpc.max_send_message_length", 64 * 1024 * 1024)])
            pbg.add_ResponsesServicer_to_server(Responses(), server)
            pbg.add_ChatCompletionsServicer_to_server(ChatCompletions(), server)
            pbg.add_ModelsServicer_to_server(Models(), server)
            health = health_aio.HealthServicer()
            health_pb2_grpc.add_HealthServicer_to_server(health, server)
            names = [pb.DESCRIPTOR.services_by_name[n].full_name for n in ("Responses", "ChatCompletions", "Models")]
            for n in [""] + names:
                await health.set(n, health_pb2.HealthCheckResponse.SERVING)
            reflection.enable_server_reflection(names + [health_pb2.DESCRIPTOR.services_by_name["Health"].full_name,
                                                         reflection.SERVICE_NAME], server)
            bind = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
            try:
                bound = server.add_insecure_port(bind)
            except RuntimeError as e:
                bound, self.error = 0, str(e)
            if not bound:
                self.error = self.error or f"port {port} on {host} is in use"
                ready.set()
                return
            await server.start()
            self.server = server
            ready.set()
            await server.wait_for_termination()

        def main():
            self.loop = asyncio.new_event_loop()
            try:
                self.loop.run_until_complete(serve())
            except Exception as e:
                self.error = f"{type(e).__name__}: {e}"
                ready.set()
            finally:
                self.loop.close()
                self.loop, self.server = None, None

        self.thread = threading.Thread(target=main, daemon=True, name="bistro-grpc")
        self.thread.start()
        ready.wait(10)
        if not self.running:
            return f"✗ gRPC did not start on {host}:{port}: {self.error or 'see the log'}"
        shown = "127.0.0.1" if host in ("0.0.0.0", "::") else host
        self.address = f"{shown}:{port}"
        log_space("API", f"gRPC on {host}:{port} ({PACKAGE}: Responses, ChatCompletions, Models · health · reflection)")
        return f"● gRPC {self.address}"

    def stop(self) -> None:
        if self.server is not None and self.loop is not None:
            fut = asyncio.run_coroutine_threadsafe(self.server.stop(1.0), self.loop)
            try:
                fut.result(5)
            except Exception:
                pass
        if self.thread is not None:
            self.thread.join(timeout=5)
        self.thread, self.server, self.address = None, None, ""


GRPC = GrpcServer()
