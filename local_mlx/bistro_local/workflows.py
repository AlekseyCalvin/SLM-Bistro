"""Typed decisions and sequential DAG generation, sharing the inference API and selected tools."""
from __future__ import annotations

import json
import re
import time
from typing import Callable

from .extensions import REGISTRY
from .structured import Spec, json_schema

_REF = re.compile(r"\$\{([A-Za-z][\w-]*)(#[^}]*)?\}")


def typed(request: dict, schema=None, generate: Callable | None = None):
    from .api import generate as default_generate
    body = dict(request)
    if schema is not None:
        body["response_format"] = {"type": "json_schema", "json_schema": {"schema": json_schema(schema)}}
    spec = Spec.parse(body.get("response_format"))
    if spec is None:
        raise ValueError("Typed generation requires a schema, JSON-object, regex or EBNF constraint")
    out = None
    for kind, event in (generate or default_generate)(body):
        if kind == "done":
            out = event
    if out is None:
        raise ValueError("Generation ended without a completed result")
    text = out["text"] if isinstance(out, dict) else out.text
    return spec.validate(text)


def decision(prompt: str, choices: list[str], model: str = "", **options):
    if not choices or len(choices) != len(set(choices)) or not all(isinstance(c, str) and c for c in choices):
        raise ValueError("Decisions require distinct non-empty choices")
    schema = {"type": "object", "properties": {"choice": {"type": "string", "enum": choices}},
              "required": ["choice"], "additionalProperties": False}
    request = {"model": model, "messages": [{"role": "user", "content": prompt}], **options}
    return typed(request, schema)


def _refs(value) -> set[str]:
    if isinstance(value, str):
        return {m[1] for m in _REF.finditer(value)}
    if isinstance(value, list):
        return set().union(*(_refs(v) for v in value)) if value else set()
    if isinstance(value, dict):
        return _refs(list(value.values()))
    return set()


def _get(results: dict, name: str, pointer: str | None):
    value = results[name]
    pointer = (pointer or "#")[1:]
    if not pointer:
        return value
    if not pointer.startswith("/"):
        raise ValueError("DAG references use JSON pointers: ${node#/path/to/value}")
    for part in pointer[1:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        value = value[int(part)] if isinstance(value, list) else value[part]
    return value


def substitute(value, results):
    if isinstance(value, str):
        match = _REF.fullmatch(value)
        if match:
            return _get(results, match[1], match[2])
        return _REF.sub(lambda m: (v if isinstance(v := _get(results, m[1], m[2]), str)
                                   else json.dumps(v, ensure_ascii=False)), value)
    if isinstance(value, list):
        return [substitute(v, results) for v in value]
    if isinstance(value, dict):
        return {k: substitute(v, results) for k, v in value.items()}
    return value


def order(graph: dict) -> list[dict]:
    nodes = graph.get("nodes", [])
    if not isinstance(nodes, list) or not nodes:
        raise ValueError("A workflow requires a non-empty nodes list")
    by_id = {}
    for n in nodes:
        if not isinstance(n, dict) or not re.fullmatch(r"[A-Za-z][\w-]{0,63}", str(n.get("id", ""))):
            raise ValueError("Every workflow node requires a valid id")
        if n["id"] in by_id:
            raise ValueError("Workflow node ids must be unique")
        if n.get("kind", "generate") not in ("generate", "tool", "value"):
            raise ValueError("Workflow node kind must be generate, tool or value")
        by_id[n["id"]] = n
    pending = {n["id"]: set(n.get("depends_on", [])) | _refs(n) for n in nodes}
    unknown = set().union(*pending.values()) - by_id.keys()
    if unknown:
        raise ValueError(f"Unknown workflow dependencies: {sorted(unknown)}")
    ordered = []
    while pending:
        ready = [name for name, dependencies in pending.items() if not dependencies]
        if not ready:
            raise ValueError("Workflow contains a dependency cycle")
        for name in ready:
            ordered.append(by_id[name])
            del pending[name]
        for dependencies in pending.values():
            dependencies.difference_update(ready)
    return ordered


def run(graph: dict, initial: dict | None = None, generate: Callable | None = None):
    """Yield completed typed node values. One model executes at a time; dependencies are explicit/JSON-pointer refs."""
    results = dict(initial or {})
    for node in order(graph):
        sid = node["id"]
        if sid in results:
            yield {"id": sid, "value": results[sid], "resumed": True, "seconds": 0}
            continue
        n = substitute(node, results)
        start = time.monotonic()
        kind = n.get("kind", "generate")
        if kind == "value":
            value = n.get("value")
        elif kind == "tool":
            value = REGISTRY.call(n["name"], n.get("arguments", {}))
            try:
                value = json.loads(value)
            except (ValueError, TypeError):
                pass
        else:
            value = typed(n["request"], n.get("schema"), generate)
        results[sid] = value
        yield {"id": sid, "value": value, "resumed": False, "seconds": time.monotonic() - start}
