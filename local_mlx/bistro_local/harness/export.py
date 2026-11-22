"""One-call conversation exports: Markdown, JSONL (archive or SFT), and self-contained HTML.

Host-safe (stdlib + paths/sessions only; never imports torch, mlx, transformers or scipy).
Ported concepts:
- Pi ``export-html/index.ts`` & Oh-My-Pi ``export/share.ts`` (MIT): self-contained single-file HTML viewer
- Bistro ``conversation_data.py``: role-preserving OpenAI messages + tools SFT export
"""
from __future__ import annotations

import html
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .. import paths
from .sessions import SessionStore, default_session_store

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_FENCE_RE = re.compile(r"```([A-Za-z0-9_+-]*)\n(.*?)```", re.S)


def _safe_filename(title: str, session_id: str, ext: str) -> str:
    slug = _SAFE_NAME_RE.sub("-", (title or "talk").strip()).strip("-._")[:48] or "talk"
    return f"{slug}-{session_id[:8]}.{ext}"


def _format_ts(ts_val: Any) -> str:
    if isinstance(ts_val, str) and ts_val:
        return ts_val
    if isinstance(ts_val, (int, float)):
        return datetime.fromtimestamp(ts_val, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return ""


def render_markdown(
    session_data: dict[str, Any],
    *,
    include_reasoning: bool = True,
    include_tools: bool = True,
) -> str:
    header = session_data.get("header") or {}
    title = session_data.get("title") or "Untitled talk"
    model_spec = session_data.get("model_spec") or {}
    model = model_spec.get("short_name") or model_spec.get("repo_id") or model_spec.get("repo") or ""

    lines = [
        "---",
        f"id: {session_data.get('id', '')}",
        f"title: {json.dumps(title, ensure_ascii=False)}",
        f"model: {json.dumps(str(model), ensure_ascii=False)}",
        f"course: {json.dumps(str(session_data.get('course') or ''), ensure_ascii=False)}",
        f"cwd: {json.dumps(str(session_data.get('cwd') or ''), ensure_ascii=False)}",
        f"created: {json.dumps(str(header.get('ts') or ''), ensure_ascii=False)}",
        "---",
        "",
        f"# {title}",
        "",
    ]

    for rec in session_data.get("records") or []:
        rtype = rec.get("type")
        if rtype == "user":
            lines.append("## User")
            lines.append("")
            lines.append(str(rec.get("content") or ""))
            lines.append("")
        elif rtype == "reasoning" and include_reasoning:
            body = str(rec.get("content") or "").strip()
            if body:
                lines.append("<details>")
                lines.append("<summary>Reasoning</summary>")
                lines.append("")
                lines.append(body)
                lines.append("")
                lines.append("</details>")
                lines.append("")
        elif rtype == "assistant":
            lines.append("## Assistant")
            lines.append("")
            lines.append(str(rec.get("content") or ""))
            lines.append("")
        elif rtype == "tool_call" and include_tools:
            name = rec.get("name") or "tool"
            args = json.dumps(rec.get("arguments") or {}, ensure_ascii=False, indent=2)
            lines.append("<details>")
            lines.append(f"<summary>Tool call: {name}</summary>")
            lines.append("")
            lines.append("```json")
            lines.append(args)
            lines.append("```")
            lines.append("")
            lines.append("</details>")
            lines.append("")
        elif rtype == "tool_result" and include_tools:
            name = rec.get("name") or "tool"
            status = "error" if rec.get("is_error") else "ok"
            lines.append("<details>")
            lines.append(f"<summary>Tool result: {name} ({status})</summary>")
            lines.append("")
            lines.append("```text")
            lines.append(str(rec.get("content") or ""))
            lines.append("```")
            lines.append("")
            lines.append("</details>")
            lines.append("")
        elif rtype == "compaction":
            lines.append("> *Context compacted*")
            lines.append("")
            lines.append(str(rec.get("summary") or ""))
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def render_sft_jsonl(session_data: dict[str, Any]) -> str:
    """Export active branch as one OpenAI-style messages + tools SFT JSONL line."""
    messages: list[dict[str, Any]] = []
    settings = session_data.get("settings") or {}
    sys_prompt = str(settings.get("system_prompt") or "").strip()
    if sys_prompt:
        messages.append({"role": "system", "content": sys_prompt})

    pending_calls: list[dict[str, Any]] = []
    for rec in session_data.get("records") or []:
        rtype = rec.get("type")
        if rtype == "user":
            if pending_calls:
                messages.append({"role": "assistant", "content": "", "tool_calls": pending_calls})
                pending_calls = []
            messages.append({"role": "user", "content": str(rec.get("content") or "")})
        elif rtype == "tool_call":
            pending_calls.append({
                "id": rec.get("call_id") or rec.get("id") or "",
                "type": "function",
                "function": {
                    "name": rec.get("name") or "",
                    "arguments": json.dumps(rec.get("arguments") or {}, ensure_ascii=False),
                },
            })
        elif rtype == "tool_result":
            if pending_calls:
                messages.append({"role": "assistant", "content": "", "tool_calls": pending_calls})
                pending_calls = []
            messages.append({
                "role": "tool",
                "tool_call_id": rec.get("call_id") or "",
                "name": rec.get("name") or "",
                "content": str(rec.get("content") or ""),
            })
        elif rtype == "assistant":
            msg: dict[str, Any] = {"role": "assistant", "content": str(rec.get("content") or "")}
            if pending_calls:
                msg["tool_calls"] = pending_calls
                pending_calls = []
            messages.append(msg)

    if pending_calls:
        messages.append({"role": "assistant", "content": "", "tool_calls": pending_calls})

    model_spec = session_data.get("model_spec") or {}
    row = {
        "session_id": session_data.get("id", ""),
        "title": session_data.get("title", ""),
        "model": model_spec.get("repo_id") or model_spec.get("short_name") or "",
        "messages": messages,
    }
    return json.dumps(row, ensure_ascii=False) + "\n"


def _render_text_with_code(text: str) -> str:
    """Minimal safe HTML renderer for prose + fenced code blocks inside exported HTML."""
    out: list[str] = []
    pos = 0
    for m in _FENCE_RE.finditer(text):
        before = text[pos:m.start()]
        if before:
            out.append(f"<div class='prose'>{html.escape(before)}</div>")
        lang = html.escape(m.group(1) or "text")
        code = m.group(2)
        out.append(
            f"<div class='codewrap'><div class='codebar'><span>{lang}</span>"
            f"<button type='button' class='copybtn' onclick='copyCode(this)'>Copy</button></div>"
            f"<pre><code>{html.escape(code)}</code></pre></div>"
        )
        pos = m.end()
    tail = text[pos:]
    if tail:
        out.append(f"<div class='prose'>{html.escape(tail)}</div>")
    return "".join(out) or "<div class='prose'></div>"


def render_html(
    session_data: dict[str, Any],
    *,
    include_reasoning: bool = True,
    include_tools: bool = True,
) -> str:
    """Render a self-contained single-file HTML viewer (zero external dependencies)."""
    title = str(session_data.get("title") or "Untitled talk")
    header = session_data.get("header") or {}
    model_spec = session_data.get("model_spec") or {}
    model = str(model_spec.get("short_name") or model_spec.get("repo_id") or model_spec.get("repo") or "—")
    course = str(session_data.get("course") or "Open table")
    created = _format_ts(header.get("ts"))

    blocks: list[str] = []
    for rec in session_data.get("records") or []:
        rtype = rec.get("type")
        ts = html.escape(_format_ts(rec.get("ts")))
        if rtype == "user":
            body = _render_text_with_code(str(rec.get("content") or ""))
            blocks.append(f"<section class='turn user'><div class='role'>USER <span>{ts}</span></div>{body}</section>")
        elif rtype == "reasoning" and include_reasoning:
            body = html.escape(str(rec.get("content") or "").strip())
            if body:
                blocks.append(
                    f"<details class='think'><summary>REASONING</summary><pre class='think-body'>{body}</pre></details>"
                )
        elif rtype == "assistant":
            body = _render_text_with_code(str(rec.get("content") or ""))
            blocks.append(f"<section class='turn assistant'><div class='role'>ASSISTANT <span>{ts}</span></div>{body}</section>")
        elif rtype == "tool_call" and include_tools:
            name = html.escape(str(rec.get("name") or "tool"))
            args = html.escape(json.dumps(rec.get("arguments") or {}, ensure_ascii=False, indent=2))
            blocks.append(
                f"<details class='tool'><summary>TOOL CALL · {name}</summary><pre><code>{args}</code></pre></details>"
            )
        elif rtype == "tool_result" and include_tools:
            name = html.escape(str(rec.get("name") or "tool"))
            status = "ERR" if rec.get("is_error") else "OK"
            body = html.escape(str(rec.get("content") or ""))
            blocks.append(
                f"<details class='tool {'err' if rec.get('is_error') else ''}'><summary>TOOL RESULT · {name} · {status}</summary>"
                f"<pre><code>{body}</code></pre></details>"
            )
        elif rtype == "compaction":
            body = html.escape(str(rec.get("summary") or ""))
            blocks.append(f"<details class='tool'><summary>COMPACTED CONTEXT</summary><div class='prose'>{body}</div></details>")

    body_html = "\n".join(blocks)
    safe_title = html.escape(title)
    safe_meta = html.escape(f"Model: {model}  ·  Course: {course}  ·  Created: {created}  ·  ID: {session_data.get('id', '')}")

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{safe_title} · SLM Bistro</title>
<style>
:root {{
  --bg: #0f0e0d; --panel: #171513; --ink: #e8e0cf; --muted: #a69c89;
  --accent: #c83e2b; --gilt: #c9a24b; --teal: #4fa39b; --line: #2d2924;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0; padding: 2rem 1.25rem 4rem; background: var(--bg); color: var(--ink);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Georgia, serif; line-height: 1.55;
}}
main {{ max-width: 56rem; margin: 0 auto; }}
header {{ border-bottom: 1px solid var(--line); padding-bottom: 1rem; margin-bottom: 1.5rem; }}
h1 {{ margin: 0 0 .35rem; font-size: 1.65rem; font-weight: 600; color: var(--ink); }}
.meta {{ font-family: ui-monospace, "IBM Plex Mono", monospace; font-size: .88rem; color: var(--muted); }}
.turn {{ margin: 1.1rem 0; padding: 1rem 1.15rem; background: var(--panel); border: 1px solid var(--line); border-left: 3px solid var(--line); }}
.turn.user {{ border-left-color: var(--gilt); }}
.turn.assistant {{ border-left-color: var(--accent); }}
.role {{ font-family: ui-monospace, "IBM Plex Mono", monospace; font-size: .85rem; letter-spacing: .08em; color: var(--gilt); margin-bottom: .5rem; display: flex; justify-content: space-between; }}
.turn.assistant .role {{ color: var(--teal); }}
.role span {{ color: var(--muted); font-size: .8rem; }}
.prose {{ white-space: pre-wrap; word-break: break-word; }}
.codewrap {{ margin: .75rem 0; border: 1px solid var(--line); background: #0a0908; }}
.codebar {{ display: flex; justify-content: space-between; align-items: center; padding: .3rem .65rem; border-bottom: 1px solid var(--line); font-family: ui-monospace, monospace; font-size: .8rem; color: var(--muted); }}
.copybtn {{ background: transparent; color: var(--gilt); border: 1px solid var(--line); padding: .15rem .5rem; cursor: pointer; font-family: inherit; font-size: .8rem; }}
.copybtn:hover {{ border-color: var(--gilt); }}
pre {{ margin: 0; padding: .75rem .9rem; overflow-x: auto; font-family: ui-monospace, "IBM Plex Mono", monospace; font-size: .9rem; }}
details {{ margin: .5rem 0; padding: .45rem .8rem; background: #131110; border: 1px solid var(--line); }}
details.err {{ border-left: 3px solid var(--accent); }}
summary {{ cursor: pointer; font-family: ui-monospace, "IBM Plex Mono", monospace; font-size: .85rem; color: var(--muted); }}
.think-body {{ white-space: pre-wrap; color: var(--muted); margin-top: .5rem; }}
</style>
</head>
<body>
<main>
<header>
  <h1>{safe_title}</h1>
  <div class="meta">{safe_meta}</div>
</header>
{body_html}
</main>
<script>
function copyCode(btn) {{
  const code = btn.closest('.codewrap').querySelector('code').textContent;
  navigator.clipboard.writeText(code).then(() => {{
    const old = btn.textContent; btn.textContent = 'Copied';
    setTimeout(() => btn.textContent = old, 1200);
  }});
}}
</script>
</body>
</html>
"""


def export_session(
    session_id: str,
    fmt: str = "md",
    *,
    store_inst: SessionStore | None = None,
    include_reasoning: bool = True,
    include_tools: bool = True,
    destination: str | Path | None = None,
) -> dict[str, Any]:
    """Export one session to ``md``, ``jsonl``, ``jsonl-sft``, or ``html`` in a single call."""
    s = store_inst or default_session_store()
    norm_fmt = (fmt or "md").strip().lower()
    if norm_fmt not in ("md", "markdown", "jsonl", "jsonl-sft", "sft", "html"):
        raise ValueError(f"Unsupported export format: {fmt!r}. Choose md, jsonl, jsonl-sft, or html.")

    data = s.read(session_id, include_all=(norm_fmt == "jsonl"))
    title = data.get("title") or "talk"

    if norm_fmt in ("md", "markdown"):
        ext = "md"
        mime = "text/markdown; charset=utf-8"
        text = render_markdown(data, include_reasoning=include_reasoning, include_tools=include_tools)
    elif norm_fmt == "html":
        ext = "html"
        mime = "text/html; charset=utf-8"
        text = render_html(data, include_reasoning=include_reasoning, include_tools=include_tools)
    elif norm_fmt in ("jsonl-sft", "sft"):
        ext = "jsonl"
        mime = "application/x-ndjson; charset=utf-8"
        text = render_sft_jsonl(data)
    else:
        ext = "jsonl"
        mime = "application/x-ndjson; charset=utf-8"
        # Export valid tree JSONL archive (header + title slot + all valid entries).
        raw_lines = []
        if data.get("header"):
            raw_lines.append(json.dumps(data["header"], ensure_ascii=False, separators=(",", ":")))
        raw_lines.append(json.dumps({
            "type": "title", "v": 1, "title": title,
            "source": data.get("title_source", "auto"),
        }, ensure_ascii=False, separators=(",", ":")))
        for rec in data.get("all_records") or data.get("records") or []:
            raw_lines.append(json.dumps(rec, ensure_ascii=False, separators=(",", ":")))
        text = "\n".join(raw_lines) + "\n"

    filename = _safe_filename(title, session_id, ext)
    if destination:
        out_path = Path(destination).expanduser()
        if out_path.is_dir() or str(destination).endswith(("/", os.sep)):
            out_path = out_path / filename
    else:
        out_dir = paths.folder("exports") / "talks"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / filename

    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_bytes = text.encode("utf-8")
    out_path.write_bytes(raw_bytes)

    result: dict[str, Any] = {
        "id": session_id,
        "fmt": "md" if norm_fmt == "markdown" else ("jsonl-sft" if norm_fmt == "sft" else norm_fmt),
        "filename": out_path.name,
        "path": str(out_path),
        "mime": mime,
        "bytes": len(raw_bytes),
    }
    # Inline content for instant one-click browser download when reasonably sized (<= 2 MB).
    if len(raw_bytes) <= 2 * 1024 * 1024:
        result["content"] = text
    return result
