"""Context budgeting, tool-output trimming, orphan-call hygiene, and two-stage compaction.

Ported patterns:
- OpenAI Agents SDK ``tool_output_trimmer.py`` & ``session_persistence.py`` (MIT):
  sliding-window tool output trimmer (`recent_turns=2`, `max_output_chars=500`, `preview_chars=200`),
  orphan tool-call dropping
- Pi ``compaction/compaction.ts`` & ``compaction/utils.ts`` (MIT):
  safe cut-point discovery (never splitting tool_call <-> tool_result pairs),
  `<read-files>` and `<modified-files>` tracking
- Oh-My-Pi ``compaction/compaction.ts`` (MIT):
  Stage 1 zero-LLM-cost shake/trim before Stage 2 local summarization
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class TrimConfig:
    recent_turns: int = 2
    max_output_chars: int = 500
    preview_chars: int = 200


def budget_params(context_window: int) -> tuple[int, int]:
    """Adaptive ``(reserve_tokens, keep_recent_tokens)`` scaled for 4K–1M local windows."""
    cw = max(1024, int(context_window or 8192))
    reserve = min(16384, max(1024, int(cw * 0.20)))
    keep_recent = min(20000, max(512, int(cw * 0.35)))
    if reserve + keep_recent >= cw:
        reserve = max(512, int(cw * 0.25))
        keep_recent = max(512, int(cw * 0.35))
    return reserve, keep_recent


def should_compact(context_tokens: int, context_window: int) -> bool:
    if not context_window or context_window <= 0:
        return False
    reserve, _ = budget_params(context_window)
    return int(context_tokens) > int(context_window) - reserve


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    """Fast heuristic token estimator (~3.6 chars/token) used when tokenizer count is unavailable."""
    chars = 0
    for m in messages:
        chars += 16
        c = m.get("content")
        if isinstance(c, str):
            chars += len(c)
        elif c is not None:
            chars += len(json.dumps(c, ensure_ascii=False))
        if m.get("tool_calls"):
            chars += len(json.dumps(m["tool_calls"], ensure_ascii=False))
    return max(1, int(chars / 3.6))


def drop_orphan_tool_calls(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop unmatched assistant tool_calls or dangling tool_results before prompt replay."""
    answered_ids = {
        str(m.get("tool_call_id"))
        for m in messages
        if m.get("role") == "tool" and m.get("tool_call_id")
    }
    valid_call_ids: set[str] = set()
    cleaned: list[dict[str, Any]] = []
    for m in messages:
        role = m.get("role")
        if role == "assistant" and m.get("tool_calls"):
            kept_calls = [
                tc for tc in m["tool_calls"]
                if not tc.get("id") or str(tc["id"]) in answered_ids
            ]
            for tc in kept_calls:
                if tc.get("id"):
                    valid_call_ids.add(str(tc["id"]))
            if kept_calls:
                copy_m = dict(m)
                copy_m["tool_calls"] = kept_calls
                cleaned.append(copy_m)
            elif (m.get("content") or "").strip():
                copy_m = dict(m)
                copy_m.pop("tool_calls", None)
                cleaned.append(copy_m)
        elif role == "tool":
            tid = m.get("tool_call_id")
            if not tid or str(tid) in valid_call_ids:
                cleaned.append(m)
        else:
            cleaned.append(m)
    return cleaned


def trim_old_tool_outputs(
    messages: list[dict[str, Any]],
    cfg: TrimConfig | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Trim old ``tool`` messages outside the most recent ``recent_turns`` user turns.

    Returns ``(trimmed_messages, trimmed_count)``.
    """
    cfg = cfg or TrimConfig()
    user_indices = [i for i, m in enumerate(messages) if m.get("role") == "user"]
    if len(user_indices) <= cfg.recent_turns:
        return [dict(m) for m in messages], 0
    cutoff = user_indices[-cfg.recent_turns]

    out: list[dict[str, Any]] = []
    trimmed = 0
    for idx, m in enumerate(messages):
        copy_m = dict(m)
        if idx < cutoff and copy_m.get("role") == "tool":
            body = str(copy_m.get("content") or "")
            if len(body) > cfg.max_output_chars:
                preview = body[: cfg.preview_chars].rstrip()
                copy_m["content"] = (
                    f"{preview}\n…[trimmed {len(body) - len(preview):,} chars from earlier turn]"
                )
                trimmed += 1
        out.append(copy_m)
    return out, trimmed


def extract_file_ops(records: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    """Collect read and modified file paths from tool_call records."""
    read_files: list[str] = []
    modified_files: list[str] = []
    seen_r: set[str] = set()
    seen_m: set[str] = set()
    for rec in records:
        if rec.get("type") != "tool_call":
            continue
        name = rec.get("name")
        args = rec.get("arguments") or {}
        path = str(args.get("path") or "").strip()
        if not path:
            continue
        if name == "read_file" and path not in seen_r:
            seen_r.add(path)
            read_files.append(path)
        elif name in ("edit_file", "write_file") and path not in seen_m:
            seen_m.add(path)
            modified_files.append(path)
    return read_files, modified_files


def records_to_messages(
    records: list[dict[str, Any]],
    *,
    system_prompt: str = "",
) -> list[dict[str, Any]]:
    """Convert session JSONL records (respecting latest reset_boundary / compaction) into OpenAI messages.

    Strips prior-turn ``reasoning`` blocks so small-model context is never bloated by old chain-of-thought.
    """
    # Respect latest reset_boundary or compaction record along the branch.
    start_idx = 0
    compaction_rec: dict[str, Any] | None = None
    for idx, rec in enumerate(records):
        rtype = rec.get("type")
        if rtype == "reset_boundary":
            start_idx = idx + 1
            compaction_rec = None
        elif rtype == "compaction":
            compaction_rec = rec
            first_kept = rec.get("first_kept_entry_id")
            if first_kept:
                for j in range(idx, -1, -1):
                    if records[j].get("id") == first_kept:
                        start_idx = j
                        break
                else:
                    start_idx = idx + 1
            else:
                start_idx = idx + 1

    messages: list[dict[str, Any]] = []
    if system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})

    if compaction_rec is not None:
        summary = str(compaction_rec.get("summary") or "").strip()
        r_files = compaction_rec.get("read_files") or []
        m_files = compaction_rec.get("modified_files") or []
        parts = ["Earlier conversation summary:", summary]
        if r_files:
            parts.append("<read-files>\n" + "\n".join(r_files) + "\n</read-files>")
        if m_files:
            parts.append("<modified-files>\n" + "\n".join(m_files) + "\n</modified-files>")
        messages.append({"role": "user", "content": "\n\n".join(p for p in parts if p)})
        messages.append({"role": "assistant", "content": "Understood; continuing from the compacted context."})

    pending_calls: list[dict[str, Any]] = []
    for rec in records[start_idx:]:
        rtype = rec.get("type")
        if rtype in ("compaction", "reset_boundary", "model_load_spec", "settings_snapshot", "label", "reasoning", "attachments"):
            continue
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

    return drop_orphan_tool_calls(messages)


def find_safe_cut_index(messages: list[dict[str, Any]], keep_recent_tokens: int) -> int:
    """Find the earliest safe cut index keeping ~``keep_recent_tokens`` at the tail.

    Never cuts inside a ``tool_call`` <-> ``tool_result`` sequence; only cuts before a ``user`` message.
    """
    n = len(messages)
    if n <= 2:
        return 0
    acc = 0
    cut = 0
    for idx in range(n - 1, -1, -1):
        m = messages[idx]
        acc += estimate_tokens([m])
        if acc >= keep_recent_tokens and m.get("role") == "user":
            cut = idx
            break
    if cut == 0:
        # Fallback: keep at least the final user turn.
        user_idxs = [i for i, m in enumerate(messages) if m.get("role") == "user"]
        if len(user_idxs) >= 2:
            cut = user_idxs[-1]
    return cut


def extractive_summary(messages: list[dict[str, Any]], max_chars: int = 1600) -> str:
    """Zero-LLM deterministic summary fallback when local summarization is unavailable or fails."""
    lines: list[str] = []
    for m in messages:
        role = m.get("role")
        if role == "system":
            continue
        text = str(m.get("content") or "").strip().replace("\n", " ")
        if role == "user" and text:
            lines.append(f"- User asked: {text[:180]}")
        elif role == "assistant" and text:
            lines.append(f"- Assistant answered: {text[:180]}")
        elif role == "tool" and text:
            name = m.get("name") or "tool"
            lines.append(f"- Tool {name}: {text[:120]}")
    joined = "\n".join(lines)
    return joined[:max_chars] if len(joined) > max_chars else (joined or "Prior conversation context.")


def compact_if_needed(
    messages: list[dict[str, Any]],
    records: list[dict[str, Any]],
    context_window: int,
    *,
    count_tokens_fn: Callable[[list[dict[str, Any]]], int] | None = None,
    summarize_fn: Callable[[list[dict[str, Any]]], str] | None = None,
    force: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Two-stage compaction: Stage 1 trims old tool outputs; Stage 2 summarizes older turns if still over budget.

    Returns ``(new_messages, compaction_record_payload_or_None)``.
    """
    counter = count_tokens_fn or estimate_tokens
    tokens_before = counter(messages)
    if not force and not should_compact(tokens_before, context_window):
        return messages, None

    # Stage 1 (shake): zero-LLM-cost trimming of old tool outputs.
    shaken, trimmed_n = trim_old_tool_outputs(messages)
    tokens_after_shake = counter(shaken)
    if not force and trimmed_n > 0 and not should_compact(tokens_after_shake, context_window):
        return shaken, None

    # Stage 2 (soft summary): separate system message, find safe cut point, summarize older span.
    system_msgs = [m for m in shaken if m.get("role") == "system"]
    body_msgs = [m for m in shaken if m.get("role") != "system"]
    _, keep_recent = budget_params(context_window)
    cut = find_safe_cut_index(body_msgs, keep_recent)
    if cut <= 0:
        return shaken, None

    older = body_msgs[:cut]
    kept = body_msgs[cut:]
    read_files, modified_files = extract_file_ops(records)

    summary = ""
    if summarize_fn is not None:
        try:
            summary = (summarize_fn(older) or "").strip()
        except Exception:
            summary = ""
    if not summary:
        summary = extractive_summary(older)

    summary_blocks = ["Earlier conversation summary:", summary]
    if read_files:
        summary_blocks.append("<read-files>\n" + "\n".join(read_files) + "\n</read-files>")
    if modified_files:
        summary_blocks.append("<modified-files>\n" + "\n".join(modified_files) + "\n</modified-files>")

    compacted = [
        *system_msgs,
        {"role": "user", "content": "\n\n".join(summary_blocks)},
        {"role": "assistant", "content": "Understood; continuing from the compacted context."},
        *kept,
    ]
    tokens_after = counter(compacted)

    # Identify first_kept_entry_id from session records if possible.
    first_kept_entry_id = ""
    kept_user_text = next((str(m.get("content") or "") for m in kept if m.get("role") == "user"), "")
    if kept_user_text:
        for rec in reversed(records):
            if rec.get("type") == "user" and str(rec.get("content") or "") == kept_user_text:
                first_kept_entry_id = rec.get("id") or ""
                break

    payload = {
        "summary": summary,
        "first_kept_entry_id": first_kept_entry_id,
        "tokens_before": tokens_before,
        "tokens_after": tokens_after,
        "read_files": read_files,
        "modified_files": modified_files,
    }
    return compacted, payload
