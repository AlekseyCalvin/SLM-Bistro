"""Keep system instructions when a model's template omits the system role."""
from __future__ import annotations

from bistro.tool_format import text_of


def system_texts(messages):
    return [text_of(m.get("content")).strip() for m in messages if m.get("role") in ("system", "developer")
            and text_of(m.get("content")).strip()]


def has_system(prompt, texts):
    from html import unescape

    normalized = " ".join(unescape(prompt).split())
    return all(" ".join(text.split()) in normalized for text in texts)


def fold_system(messages):
    texts = system_texts(messages)
    if not texts:
        return messages
    merged = "\n\n".join(texts) + "\n\n"
    turns = [dict(m) for m in messages if m.get("role") not in ("system", "developer")]
    for turn in turns:
        if turn.get("role") == "user":
            content = turn.get("content")
            turn["content"] = ([{"type": "text", "text": merged}, *content] if isinstance(content, list)
                               else merged + text_of(content))
            return turns
    return [{"role": "user", "content": merged.strip()}, *turns]


def render(tok, messages, tools=None, tool_choice=None, template_kwargs=None):
    from ..tools import render as render_template

    result = render_template(tok, messages, tools, tool_choice, template_kwargs)
    systems = system_texts(messages)
    if systems and not has_system(result[0], systems):
        result = render_template(tok, fold_system(messages), tools, tool_choice, template_kwargs)
        if not has_system(result[0], systems):
            result = ("\n\n".join(systems) + "\n\n" + result[0], result[1], result[2])
    return result
