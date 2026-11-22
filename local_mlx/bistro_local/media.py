"""Keep media on its original turn while adapting OpenAI, Anthropic and processor message formats."""
from __future__ import annotations

import copy
import base64
import io
import re
import urllib.request

MARKER = re.compile(r"\[BISTRO_MEDIA_(\d+)\]")


def load_image(source):
    from PIL import Image
    if source.startswith("data:"):
        header, encoded = source.split(",", 1)
        if ";base64" not in header or len(encoded) > 90_000_000:
            raise ValueError("Image data must be base64 and at most 64 MiB")
        data = base64.b64decode(encoded, validate=True)
    elif source.startswith(("https://", "http://")):
        with urllib.request.urlopen(source, timeout=30) as response:
            data = response.read((64 << 20) + 1)
        if len(data) > 64 << 20:
            raise ValueError("Image exceeds 64 MiB")
    else:
        with Image.open(source) as image:
            return image.convert("RGB")
    with Image.open(io.BytesIO(data)) as image:
        return image.convert("RGB")


def parts(messages: list[dict]) -> tuple[list[dict], dict[str, list[str]]]:
    out, media = [], {"image": [], "audio": [], "video": []}
    for original in messages:
        message = copy.deepcopy(original)
        content = message.get("content")
        if isinstance(content, list):
            normalized = []
            for p in content:
                if not isinstance(p, dict):
                    raise ValueError("Message content parts must be objects")
                typ = p.get("type", "text")
                if typ in ("text", "input_text", "output_text"):
                    normalized.append({"type": "text", "text": str(p.get("text", ""))})
                    continue
                kind = {"image_url": "image", "input_image": "image", "input_audio": "audio",
                        "video_url": "video", "input_video": "video"}.get(typ, typ)
                if kind not in media:
                    raise ValueError(f"Unsupported media content part: {typ}")
                value = (p.get(typ) or p.get(kind) or p.get("source") or p.get("url") or p.get("path")
                         or p.get("image_url") or p.get("video_url"))
                if isinstance(value, dict):
                    if value.get("type") == "base64" or value.get("data"):
                        mime = value.get("media_type") or f"{kind}/{value.get('format', 'wav' if kind == 'audio' else 'png')}"
                        value = f"data:{mime};base64,{value['data']}"
                    else:
                        value = value.get("url") or value.get("path")
                if not isinstance(value, str) or not value:
                    raise ValueError(f"A {kind} part needs a URL, path or base64 source")
                media[kind].append(value)
                normalized.append({"type": kind, kind: value})
            message["content"] = normalized
        out.append(message)
    return out, media


def has_media(messages: list[dict] | None) -> bool:
    return any(isinstance(m.get("content"), list) and any(
        isinstance(p, dict) and p.get("type") not in ("text", "input_text", "output_text")
        for p in m["content"]) for m in messages or [])


def mark(messages: list[dict]) -> tuple[list[dict], list[dict]]:
    """Survive text-oriented tool formatting without losing media order or attaching old images to new turns."""
    out, records = [], []
    for original in messages:
        m = dict(original)
        if isinstance(m.get("content"), list):
            text = []
            for p in m["content"]:
                if p["type"] == "text":
                    text.append(p["text"])
                else:
                    text.append(f"[BISTRO_MEDIA_{len(records)}]")
                    records.append(p)
            m["content"] = "".join(text)
        out.append(m)
    return out, records


def restore(messages: list[dict], records: list[dict]) -> list[dict]:
    out = []
    for original in messages:
        m = dict(original)
        text = m.get("content")
        if isinstance(text, str) and MARKER.search(text):
            content, cursor = [], 0
            for match in MARKER.finditer(text):
                if match.start() > cursor:
                    content.append({"type": "text", "text": text[cursor:match.start()]})
                index = int(match[1])
                if index >= len(records):
                    raise ValueError("Invalid media placeholder")
                content.append(dict(records[index]))
                cursor = match.end()
            if cursor < len(text):
                content.append({"type": "text", "text": text[cursor:]})
            m["content"] = content
        out.append(m)
    return out
