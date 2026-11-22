"""Display multimodal messages without flattening the model's raw conversation or losing existing tool filters."""
from __future__ import annotations

from bistro import chat as _chat

_ORIGINAL = _chat.rebuild_display_history


def rebuild(raw_history, show_reasoning=True):
    from .media import parts
    normalized, _assets = parts(raw_history or [])
    display = []
    for message in normalized:
        content = message.get("content", "")
        if not isinstance(content, list):
            if isinstance(content, dict) and "path" in content:
                display.append({**message, "role": "assistant" if message.get("role") == "tool" else message.get("role", "user")})
            else:
                display.extend(_ORIGINAL([message], show_reasoning))
            continue
        for part in content:
            if part["type"] == "text":
                if part.get("text"):
                    display.extend(_ORIGINAL([{**message, "content": part["text"]}], show_reasoning))
            else:
                value = part[part["type"]]
                display.append({**message, "role": "assistant" if message.get("role") == "tool" else message.get("role", "user"),
                                "content": {"path": value}})
    return display


def install():
    import sys
    for name in ("bistro.chat", "bistro.ui.bistro_tab", "bistro_local.mlx_chat", "bistro_local.remote"):
        module = sys.modules.get(name)
        if module is not None and hasattr(module, "rebuild_display_history"):
            module.rebuild_display_history = rebuild
