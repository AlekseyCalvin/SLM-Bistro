"""Named local tools shared by skills, MCP, BISTRO and programmatic callers.

Providers register only tools the user selected. Merely discovering a skill or MCP config executes nothing.
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from typing import Callable

from jsonschema import Draft202012Validator


@dataclass
class Tool:
    schema: dict
    call: Callable[[dict], object]
    source: str


_SOURCE_PRIORITY = {
    "builtins": 40,
    "agent": 30,
    "skills": 20,
}


def _priority(source: str) -> int:
    if source in _SOURCE_PRIORITY:
        return _SOURCE_PRIORITY[source]
    if source.startswith("mcp"):
        return 10
    return 15


class Registry:
    def __init__(self):
        self._by_source: dict[str, dict[str, Tool]] = {}
        self._tools: dict[str, Tool] = {}
        self._lock = threading.RLock()

    def _rebuild(self) -> None:
        merged: dict[str, Tool] = {}
        # Deterministic precedence: builtins > agent > skills > mcp (never crashes on name collision).
        ordered_sources = sorted(self._by_source.items(), key=lambda kv: (_priority(kv[0]), kv[0]))
        for _source, tools in ordered_sources:
            for name, tool in tools.items():
                merged[name] = tool
        self._tools = merged

    def replace(self, source: str, tools: list[Tool]) -> None:
        with self._lock:
            validated: dict[str, Tool] = {}
            for t in tools:
                name = t.schema["function"]["name"]
                Draft202012Validator.check_schema(t.schema["function"].get("parameters", {"type": "object"}))
                validated[name] = t
            if validated:
                self._by_source[source] = validated
            else:
                self._by_source.pop(source, None)
            self._rebuild()

    def schemas(self) -> list[dict]:
        with self._lock:
            return [t.schema for t in self._tools.values()]

    def names(self) -> set[str]:
        with self._lock:
            return set(self._tools)

    def snapshot(self) -> list[Tool]:
        with self._lock:
            return list(self._tools.values())

    def call(self, name: str, arguments: dict):
        with self._lock:
            t = self._tools[name]
        Draft202012Validator(t.schema["function"].get("parameters", {})).validate(arguments)
        result = t.call(arguments)
        return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, default=str)


REGISTRY = Registry()


def function(name: str, description: str, properties: dict, required=()) -> dict:
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": list(required),
                           "additionalProperties": False}}}
