"""Programmatic access to every Python handler in the local app, including stateful training and probes.

The same Gradio preprocessing, validation, state and generator execution are used headlessly. Specialized services
(skills, MCP, Hub search, serving) also have lightweight APIs that do not construct the UI.
"""
from __future__ import annotations

import asyncio
import copy
import inspect
import uuid
from typing import Any, AsyncIterator


class Session:
    def __init__(self):
        self.demo = None
        self.state = None
        self.values: dict[int, Any] = {}
        self.id = uuid.uuid4().hex

    def _ensure(self):
        if self.demo is not None:
            return
        from .app import create_demo
        from gradio.state_holder import SessionState
        self.demo = create_demo()
        self.state = SessionState(self.demo)
        self.values = {bid: copy.deepcopy(getattr(c, "value", None)) for bid, c in self.demo.blocks.items()}

    def actions(self) -> list[dict]:
        self._ensure()
        out = []
        for aid, fn in self.demo.fns.items():
            if fn.fn is None:
                continue
            signature = inspect.signature(fn.fn)
            params = list(signature.parameters)
            direct = (not any(p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) for p in signature.parameters.values())
                      and len(params) >= len(fn.inputs))
            out.append({"id": aid, "name": fn.api_name if isinstance(fn.api_name, str) else f"{fn.name}:{aid}",
                        "function": fn.name,
                        "inputs": [{"name": params[i] if direct else f"input_{i}", "id": c._id,
                                    "label": getattr(c, "label", None), "component": type(c).__name__,
                                    "default": None if getattr(c, "type", None) == "password" else self.values.get(c._id),
                                    "secret": getattr(c, "type", None) == "password"} for i, c in enumerate(fn.inputs)],
                        "outputs": [{"id": c._id, "label": getattr(c, "label", None),
                                     "component": type(c).__name__} for c in fn.outputs],
                        "streaming": inspect.isgeneratorfunction(fn.fn) or inspect.isasyncgenfunction(fn.fn)})
        return out

    async def stream(self, action: str | int, parameters: dict | list | None = None, *, event_data: dict | None = None) -> AsyncIterator[dict]:
        self._ensure()
        catalog = self.actions()
        found = [a for a in catalog if action in (a["id"], str(a["id"]), a["name"])]
        if len(found) != 1:
            raise ValueError(f"Action {action!r} is unknown or ambiguous; inspect Session.actions()")
        action = found[0]
        fn = self.demo.fns[action["id"]]
        ins = action["inputs"]
        if isinstance(parameters, list):
            if len(parameters) != len(ins):
                raise ValueError(f"Expected {len(ins)} ordered inputs, received {len(parameters)}")
            values = parameters
        else:
            params = dict(parameters or {})
            values, used = [], set()
            for p in ins:
                matches = [k for k in params if k in (p["name"], str(p["id"]), p["label"])]
                if len(matches) > 1:
                    raise ValueError(f"Multiple values provided for {p['name']}")
                if matches:
                    used.add(matches[0])
                    values.append(params[matches[0]])
                else:
                    values.append(self.values.get(p["id"]))
            if set(params) - used:
                raise ValueError(f"Unknown input keys: {sorted(set(params) - used)}")
        import gradio as gr
        request = gr.Request(session_hash=self.id)
        iterator = None
        try:
            while True:
                result = await self.demo.process_api(fn, values, state=self.state, request=request,
                                                     session_hash=self.id, iterator=iterator, explicit_call=True,
                                                     simple_format=True, event_data=gr.EventData(None, event_data) if event_data else None)
                iterator = result.get("iterator")
                data = result["data"]
                for comp, value in zip(fn.outputs, data):
                    if isinstance(value, dict) and value.get("__type__") == "update":
                        if "value" in value:
                            self.values[comp._id] = value["value"]
                    else:
                        self.values[comp._id] = value
                yield {"action": action["name"], "data": data, "generating": result.get("is_generating", False)}
                if not result.get("is_generating"):
                    break
        finally:
            if iterator is not None and hasattr(iterator, "aclose"):
                await iterator.aclose()

    async def acall(self, action: str | int, parameters: dict | list | None = None) -> list:
        last = None
        async for event in self.stream(action, parameters):
            last = event["data"]
        return last or []

    def call(self, action: str | int, parameters: dict | list | None = None) -> list:
        """Synchronous API. In notebooks with a running event loop use `await session.acall(...)`."""
        return asyncio.run(self.acall(action, parameters))


def generate(request: dict):
    """All inference options of `serve.GenReq`; yields text/reasoning/tool/done events without HTTP."""
    from .app import _patch_runtime
    from .serve import GenReq, generate as run, resolve
    import threading
    _patch_runtime()
    req = GenReq(**request)
    req.bundle = resolve(req.model)
    stop = threading.Event()
    try:
        yield from run(req, stop)
    finally:
        stop.set()
