"""Agentic generation loop tuned for small local models (0.6B–8B) across MLX, torch, and llama.cpp.

Core design:
- Uses Sol's engine seam (`bistro_local.engine.generate`: `GenSettings`, `stream`, `count_tokens`, `context_window`),
  with an injectable `EngineAdapter` for deterministic scripted tests.
- Persists every turn (`model_load_spec`, `settings_snapshot`, `attachments`, `user`, `reasoning`,
  `tool_call`, `tool_result`, `assistant`, `compaction`) to `SessionStore`.
- Guard rails for small local models:
  1. Turning tools off stops tool calls at once (no tools passed, no parsing/execution).
  2. Default `max_rounds = 32` with no artificial low ceiling, plus a final "answer now" round (`tools=None`).
  3. Intra-generation repetition guard via `bistro_local.loopguard.looping`.
  4. Canonical repeat-call blocker (identical `(name, args)` in same turn returns synthetic error).
  5. File-by-file scan breaker (4 sequential `read_file` calls or >8 in one turn nudges toward grep/glob/shell;
     6+ consecutive blind reads blocks further individual reads until another strategy is used).
  6. Multi-family tool-call parsing (ported from oMLX `tool_calling.py`) + optional `xgrammar` `structural_tag`
     constrained decoding of tool calls when supported by the backend.
  7. Two-stage context compaction (shake/trim -> local summary) + single overflow auto-retry.

Ported patterns:
- OpenAI Agents SDK `run.py`, `tool_execution.py`, `tool_output_trimmer.py` (MIT)
- Pi `agent-session.ts`, `compaction.ts` (MIT)
- oMLX `tool_calling.py` (Apache-2.0)
"""
from __future__ import annotations

import dataclasses
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

from .. import loopguard
from .compaction import (
    compact_if_needed,
    estimate_tokens,
    records_to_messages,
)
from .sessions import SessionStore, default_session_store
from .tool_parser import (
    build_tool_call_structural_tag,
    enrich_tool_params_for_gemma4,
    extract_thinking,
    parse_model_tool_calls,
)
from .tools_builtin import (
    ToolRuntime,
    default_permissions,
    folder_manifest,
)

DEFAULT_MAX_ROUNDS = 32
_SEQ_READ_NUDGE = 4
_SEQ_READ_BLOCK = 6
_TOTAL_READ_NUDGE = 8

_DEFAULT_AGENT_HINT = (
    "You have access to local workspace and web tools. "
    "Locate files with list_dir, glob, or grep before calling read_file; "
    "never read large folders file by file. Be concise and accurate."
)


@dataclass
class EngineAdapter:
    """Seam between the agent loop and model execution (default wraps `bistro_local.engine.generate`)."""
    stream_fn: Callable[..., Iterator[tuple[str, Any]]]
    count_tokens_fn: Callable[[Any], int] | None = None
    context_window_fn: Callable[[], int] | None = None
    model_spec_fn: Callable[[], dict[str, Any]] | None = None
    tokenizer_fn: Callable[[], Any] | None = None
    supports_structural_tag: bool = False


def live_engine_adapter() -> EngineAdapter:
    """Build an EngineAdapter backed by Sol's `bistro_local.engine.generate`."""
    from ..engine import generate as EG

    def _model_spec() -> dict[str, Any]:
        try:
            from ..dual import DUAL
            cur = DUAL.current
            if cur is None:
                return {}
            repo = getattr(cur, "repo_id", "") or ""
            short = repo.split("/")[-1] if "/" in repo and not repo.startswith("/") else Path(repo).name
            return {
                "repo_id": repo,
                "short_name": short,
                "backend": getattr(cur, "runtime", "") or "",
                "context": int(getattr(cur, "_engine_context", 0) or getattr(cur, "max_context_length", 0) or 0),
            }
        except Exception:
            return {}

    def _tokenizer():
        try:
            from ..dual import DUAL
            cur = DUAL.current
            return getattr(cur, "tokenizer", None) if cur is not None else None
        except Exception:
            return None

    return EngineAdapter(
        stream_fn=EG.stream,
        count_tokens_fn=EG.count_tokens,
        context_window_fn=EG.context_window,
        model_spec_fn=_model_spec,
        tokenizer_fn=_tokenizer,
        supports_structural_tag=True,
    )


def _normalize_settings(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Accept both flat settings dicts and bistro.js's structured shape:
    `{system, gen: {...}, tools: {name: 'off'|'ask'|'allow'}, reasoning, agent, ...}`."""
    src = dict(raw or {})
    out: dict[str, Any] = {}
    if isinstance(src.get("gen"), dict):
        out.update(src["gen"])
    for k, v in src.items():
        if k not in ("gen", "system", "tools"):
            out[k] = v
    if "system" in src and "system_prompt" not in out:
        out["system_prompt"] = src["system"] or ""
    if isinstance(src.get("tools"), dict) and "tool_permissions" not in out:
        out["tool_permissions"] = dict(src["tools"])
    elif isinstance(src.get("tools"), bool) and "tools_enabled" not in out:
        out["tools_enabled"] = src["tools"]
    if "reasoning" in src and src["reasoning"] is not None:
        out["reasoning"] = src["reasoning"]
    # If an agent id is active, merge its instructions / folders / max_rounds without overriding explicit dials.
    agent_id = out.get("agent") or out.get("agent_id")
    if isinstance(agent_id, str) and agent_id.strip():
        try:
            from ..lean import agents as _agents
            ag = next((a for a in _agents.list_agents() if a.get("id") == agent_id), None)
            if isinstance(ag, dict):
                inst = str(ag.get("instructions") or "").strip()
                if inst:
                    cur_sys = str(out.get("system_prompt") or "").strip()
                    out["system_prompt"] = f"{cur_sys}\n\n{inst}".strip() if cur_sys else inst
                if ag.get("folders") and not out.get("folders"):
                    out["folders"] = list(ag["folders"])
                if ag.get("max_rounds") and "max_rounds" not in src and "max_rounds" not in (src.get("gen") or {}):
                    out["max_rounds"] = int(ag["max_rounds"])
        except Exception:
            pass
    return out


def _short_tool_label(name: str, args: dict[str, Any]) -> str:
    for key in ("path", "pattern", "query", "url", "command"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            s = val.strip().replace("\n", " ")
            return f"{name} · {s[:60]}{'…' if len(s) > 60 else ''}"
    return name


def _build_gen_settings(raw: dict[str, Any] | None, *, constraint: Any = None):
    from ..engine.settings import GenSettings

    cfg = raw or {}
    valid = {f.name for f in dataclasses.fields(GenSettings)}
    kw: dict[str, Any] = {}
    for k, v in cfg.items():
        if k in valid and v is not None:
            if k == "stop" and isinstance(v, list):
                kw[k] = tuple(str(x) for x in v)
            elif k == "dry_sequence_breakers" and isinstance(v, list):
                kw[k] = tuple(str(x) for x in v)
            else:
                kw[k] = v
    if constraint is not None:
        kw["constraint"] = constraint
    return GenSettings(**kw)


def _prepare_attachments(attachments: list[dict[str, Any]] | None) -> tuple[list[dict[str, Any]], list[str], str]:
    """Summarize attachments cleanly: folders get a compact directory manifest, files get bounded text."""
    if not attachments:
        return [], [], ""
    normalized: list[dict[str, Any]] = []
    folders: list[str] = []
    blocks: list[str] = []
    for idx, item in enumerate(attachments):
        if isinstance(item, str):
            p = Path(item).expanduser()
            item = {"kind": "folder" if p.is_dir() else "file", "name": p.name, "path": str(p)}
        if not isinstance(item, dict):
            continue
        rec = dict(item)
        rec.setdefault("id", f"att_{idx + 1}")
        path_str = str(rec.get("path") or "").strip()
        kind = str(rec.get("kind") or "")
        if path_str:
            p = Path(path_str).expanduser()
            if not kind:
                kind = "folder" if p.is_dir() else "file"
            rec["kind"] = kind
            rec.setdefault("name", p.name)
            if kind == "folder" and p.is_dir():
                folders.append(str(p.resolve()))
                manifest = folder_manifest(p)
                rec["inline_summary"] = manifest[:2000]
                blocks.append(manifest)
            elif kind == "file" and p.is_file():
                try:
                    data = p.read_bytes()
                    rec["bytes"] = len(data)
                    if p.suffix.lower() in _AUDIO_SUFFIXES:
                        normalized.append(rec)
                        continue
                    if b"\0" not in data[:4096]:
                        txt = data.decode("utf-8", errors="replace")
                        snippet = txt[:8000]
                        if len(txt) > 8000:
                            snippet += f"\n[truncated: {len(txt):,} chars total; use read_file for more]"
                        blocks.append(f"Attached file `{p.name}` ({p}):\n{snippet}")
                except OSError:
                    pass
        elif rec.get("text"):
            blocks.append(f"Attached `{rec.get('name', 'note')}`:\n{str(rec['text'])[:8000]}")
        normalized.append(rec)
    return normalized, folders, "\n\n".join(blocks)


_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff", ".heic", ".heif"}
_AUDIO_SUFFIXES = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".aiff", ".aif"}
_MEDIA_LIMIT = 64 << 20   # bounded inline media, matching the image path


def _attached_images(attachments: list[dict[str, Any]]) -> list[str]:
    """Local image files among this turn's attachments, as paths media.load_image opens itself (no copy)."""
    out = []
    for rec in attachments:
        p = Path(str(rec.get("path") or "")).expanduser()
        if rec.get("kind") == "file" and p.suffix.lower() in _IMAGE_SUFFIXES and p.is_file():
            try:
                if p.stat().st_size <= _MEDIA_LIMIT:
                    out.append(str(p.resolve()))
            except OSError:
                pass
    return out


def _attached_audio(attachments: list[dict[str, Any]]) -> list[str]:
    """Local audio files kept as paths; the provider adapter performs bounded base64 encoding."""
    out = []
    for rec in attachments:
        p = Path(str(rec.get("path") or "")).expanduser()
        if rec.get("kind") in ("file", "audio") and p.suffix.lower() in _AUDIO_SUFFIXES and p.is_file():
            try:
                if p.stat().st_size <= _MEDIA_LIMIT:
                    out.append(str(p.resolve()))
            except OSError:
                pass
    return out


def _takes_audio() -> bool:
    try:
        from .. import remote
        from ..engine.generate import _bundle
        bundle = _bundle()
        if isinstance(bundle, remote.RemoteBundle):
            return bool(bundle.meta.get("has_audio_input"))
    except Exception:
        pass
    return False


def _takes_images() -> bool:
    """Whether the loaded checkpoint has a vision tower: MLX-VLM, or a torch model loaded with its image processor."""
    try:
        from .. import serve
        from ..engine.generate import _bundle
        bundle = _bundle()
        kind = serve._kind(bundle)
        if kind == "mlx-vlm":
            return True
        if kind == "torch":
            processor = getattr(bundle, "processor", None)
            config = getattr(getattr(bundle, "model", None), "config", None)
            return getattr(processor, "image_processor", None) is not None or getattr(config, "vision_config", None) is not None
    except Exception:
        pass
    return False


def _is_gemma4_tokenizer(tok: Any) -> bool:
    if tok is None:
        return False
    tpl = str(getattr(tok, "chat_template", "") or "")
    name = str(getattr(tok, "name_or_path", "") or "").lower()
    return "<|tool_call>" in tpl or "gemma-4" in name or "gemma4" in name


def _detect_call_markers(tok: Any) -> tuple[str, str]:
    start = getattr(tok, "tool_call_start", None)
    end = getattr(tok, "tool_call_end", None)
    if isinstance(start, str) and isinstance(end, str) and start and end:
        return start, end
    tpl = str(getattr(tok, "chat_template", "") or "")
    if "<tool_call>" in tpl and "</tool_call>" in tpl and "<function=" not in tpl:
        return "<tool_call>", "</tool_call>"
    return "", ""


def _is_context_overflow_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(tok in msg for tok in ("context length", "context_length", "too long", "exceeds context", "kv cache full", "prompt is too long"))


def _trim_repeated_tail(text: str) -> str:
    m = loopguard._EXACT.search(text[-4000:])
    if m:
        unit = m.group(1)
        idx = text.rfind(m.group(0))
        if idx >= 0:
            return text[:idx] + unit
    return text


def _call_fingerprint(name: str, arguments: dict[str, Any]) -> str:
    try:
        canon = json.dumps(arguments, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    except TypeError:
        canon = str(arguments)
    return f"{name}:{canon}"


def _build_extra_tools(
    *,
    cwd: str,
    course: str,
    store_inst: SessionStore,
    ask_fn: Callable[[dict[str, Any]], tuple[bool, bool]] | None,
) -> dict[str, tuple[dict[str, Any], Callable[[dict[str, Any]], Any], str]]:
    """Collect optional memory, skill, and MCP tools (deterministic precedence handled by ToolRuntime)."""
    extras: dict[str, tuple[dict[str, Any], Callable[[dict[str, Any]], Any], str]] = {}
    # H3 memory tools if available.
    try:
        from .memory import build_memory_tools
        extras.update(build_memory_tools(cwd=cwd, course=course, session_store=store_inst, ask_fn=ask_fn))
    except ImportError:
        pass
    # Sync enabled skills from disk (host may have toggled skills.json since worker started).
    try:
        from .. import skills as _skills
        _skills.install_tools()
    except Exception:
        pass
    # Active MCP & skill tools from extensions.REGISTRY.
    try:
        from ..extensions import REGISTRY
        for t in REGISTRY.snapshot():
            fn = t.schema.get("function") or {}
            name = fn.get("name")
            if name and name not in extras:
                # Script execution and external MCP calls require approval; read_skill / skill_resource are read-only.
                perm = "ask" if (t.source.startswith("mcp") or name == "skill_script") else "allow"
                extras[name] = (t.schema, lambda a, _n=name: REGISTRY.call(_n, a), perm)
    except Exception:
        pass
    return extras


def _memory_context_block(cwd: str, course: str, ctx_window: int) -> str:
    try:
        from .memory import build_memory_prompt_block
        return build_memory_prompt_block(cwd=cwd, course=course, context_window=ctx_window)
    except ImportError:
        return ""


def _skills_prompt_block() -> str:
    try:
        from .. import skills
        # Progressive disclosure: inject enabled skills' names and descriptions; agent calls read_skill on demand.
        return skills.catalog_prompt() or ""
    except Exception:
        return ""


class AgentLoop:
    """Stateful multi-round agent runner for one user turn."""

    def __init__(
        self,
        *,
        session_store: SessionStore | None = None,
        engine: EngineAdapter | None = None,
        session_allows_map: dict[str, set[str]] | None = None,
    ):
        self.store = session_store or default_session_store()
        self.engine = engine or live_engine_adapter()
        self._session_allows = session_allows_map if session_allows_map is not None else {}

    def run_turn(
        self,
        *,
        session_id: str | None,
        message: str,
        attachments: list[dict[str, Any]] | None = None,
        settings: dict[str, Any] | None = None,
        cancel: threading.Event | None = None,
        ask_fn: Callable[[dict[str, Any]], tuple[bool, bool]] | None = None,
        activity_fn: Callable[..., None] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Run one user message through the agent loop, yielding Contract 4.2 events and returning `{session_id, entry_id}`."""
        cfg = _normalize_settings(settings)
        stop_ev = cancel or threading.Event()
        course = str(cfg.get("course") or "")
        cwd = str(cfg.get("cwd") or "")
        module = str(cfg.get("module") or "bistro")

        model_spec = self.engine.model_spec_fn() if self.engine.model_spec_fn else {}

        # 1. Resolve or lazily create session on first message.
        if not session_id:
            created = self.store.create(
                module=module,
                course=course,
                cwd=cwd,
                model_spec=model_spec or None,
                settings=cfg,
            )
            session_id = created["id"]
        else:
            self.store.append_snapshots(
                session_id,
                settings=cfg,
                model_spec=model_spec or None,
            )

        yield {"type": "session", "id": session_id}

        # 2. Attachments & workspace roots.
        norm_att, att_folders, att_text = _prepare_attachments(attachments)
        if norm_att:
            self.store.append(session_id, "attachments", {"items": norm_att})

        workspace_roots: list[str | Path] = []
        for f in (cfg.get("folders") or []):
            if f:
                workspace_roots.append(f)
        if cwd:
            workspace_roots.append(cwd)
        workspace_roots.extend(att_folders)
        if not workspace_roots:
            sess_meta = self.store.read(session_id)
            if sess_meta.get("cwd"):
                workspace_roots.append(sess_meta["cwd"])

        # 3. Record user turn.
        user_content = str(message or "")
        if att_text:
            user_content_for_model = f"{att_text}\n\n{user_content}".strip() if user_content else att_text
        else:
            user_content_for_model = user_content
        user_rec = self.store.append(
            session_id,
            "user",
            {
                "content": user_content,
                "attachment_ids": [a["id"] for a in norm_att] if norm_att else [],
            },
        )
        last_entry_id = user_rec["id"]

        # 4. Determine tool enablement: turning tools off MUST stop tool calls at once!
        tools_enabled_flag = cfg.get("tools_enabled", True)
        perms = default_permissions()
        if isinstance(cfg.get("tool_permissions"), dict):
            for k, v in cfg["tool_permissions"].items():
                if v in ("off", "ask", "allow"):
                    perms[k] = v

        session_allows = self._session_allows.setdefault(session_id, set())
        artifacts_dir = self.store.artifacts_dir(session_id)
        extras = _build_extra_tools(
            cwd=str(workspace_roots[0]) if workspace_roots else "",
            course=course,
            store_inst=self.store,
            ask_fn=ask_fn,
        )
        tool_rt = ToolRuntime(
            workspace_roots=workspace_roots,
            permissions=perms,
            ask_fn=ask_fn,
            session_allows=session_allows,
            artifacts_dir=artifacts_dir,
            extra_tools=extras,
        )

        active_tools: list[dict[str, Any]] = tool_rt.enabled_schemas() if tools_enabled_flag else []
        tools_are_on = bool(tools_enabled_flag and active_tools)

        # 5. Assemble system prompt (user system prompt + memory + skills + compact tool guidance).
        ctx_window = 0
        if self.engine.context_window_fn is not None:
            try:
                ctx_window = int(self.engine.context_window_fn() or 0)
            except Exception:
                ctx_window = 0
        if ctx_window <= 0:
            ctx_window = int(cfg.get("context_window") or model_spec.get("context") or 32768)

        sys_parts: list[str] = []
        user_sys = str(cfg.get("system_prompt") or "").strip()
        if user_sys:
            sys_parts.append(user_sys)
        mem_block = _memory_context_block(str(workspace_roots[0]) if workspace_roots else "", course, ctx_window)
        if mem_block:
            sys_parts.append(mem_block)
        skills_block = _skills_prompt_block()
        if skills_block:
            sys_parts.append(skills_block)
        if tools_are_on:
            sys_parts.append(_DEFAULT_AGENT_HINT)
            if workspace_roots:
                sys_parts.append(f"Workspace root: {workspace_roots[0]}")
        full_system = "\n\n".join(p for p in sys_parts if p)

        # 6. Build initial messages from session branch.
        sess_data = self.store.read(session_id)
        records = list(sess_data.get("records") or [])
        messages = records_to_messages(records, system_prompt=full_system)
        # Replace final user message content with attachment-enriched prompt for this turn only.
        if att_text and messages and messages[-1].get("role") == "user":
            messages[-1] = {**messages[-1], "content": user_content_for_model}
        # Advertised image/audio inputs become content parts; text-only turns keep the string.
        images = _attached_images(norm_att)
        audios = _attached_audio(norm_att)
        if (images or audios) and messages and messages[-1].get("role") == "user":
            parts = [{"type": "text", "text": user_content_for_model}]
            if images:
                if _takes_images():
                    parts.extend({"type": "image_url", "image_url": {"url": p}} for p in images)
                else:
                    from .. import progress
                    progress.activity("warning", "This model does not advertise image input, so the attached image was not sent",
                                      images=[Path(p).name for p in images])
            if audios:
                if _takes_audio():
                    parts.extend({"type": "input_audio", "path": p} for p in audios)
                else:
                    from .. import progress
                    progress.activity("warning", "This model does not advertise audio input, so the attached audio was not sent",
                                      audio=[Path(p).name for p in audios])
            if len(parts) > 1:
                messages[-1] = {**messages[-1], "content": parts}

        # 7. Max rounds (default 32, no artificial low ceiling).
        raw_rounds = cfg.get("max_rounds", DEFAULT_MAX_ROUNDS)
        try:
            max_rounds = int(raw_rounds) if raw_rounds is not None else DEFAULT_MAX_ROUNDS
        except (TypeError, ValueError):
            max_rounds = DEFAULT_MAX_ROUNDS
        if max_rounds <= 0:
            max_rounds = DEFAULT_MAX_ROUNDS

        tokenizer = self.engine.tokenizer_fn() if self.engine.tokenizer_fn else None

        # Gemma 4 parameter-name workaround (`description` collides in Gemma 4 templates).
        is_gemma4 = tools_are_on and _is_gemma4_tokenizer(tokenizer)
        prompt_tools = enrich_tool_params_for_gemma4(active_tools) if is_gemma4 else active_tools

        # Build xgrammar structural_tag if enabled & supported & JSON-marker format.
        tool_constraint = None
        if (
            tools_are_on
            and cfg.get("constrained_tools", True)
            and not cfg.get("constraint")
            and self.engine.supports_structural_tag
        ):
            start_m, end_m = _detect_call_markers(tokenizer)
            if start_m and end_m:
                tool_constraint = build_tool_call_structural_tag(
                    prompt_tools, start_marker=start_m, end_marker=end_m
                )

        # Token counter helper (engine counter with heuristic fallback).
        def _count(msgs: list[dict[str, Any]]) -> int:
            if self.engine.count_tokens_fn is not None:
                try:
                    return int(self.engine.count_tokens_fn(msgs))
                except Exception:
                    pass
            return estimate_tokens(msgs)

        # Local summarization helper for Stage 2 compaction.
        def _summarize(older_msgs: list[dict[str, Any]]) -> str:
            sum_prompt = [
                {
                    "role": "system",
                    "content": "Summarize this conversation concisely for continuity. Keep key facts, decisions, file paths, and open tasks.",
                },
                {
                    "role": "user",
                    "content": "\n".join(
                        f"{m.get('role', 'user')}: {str(m.get('content') or '')[:600]}"
                        for m in older_msgs
                    )[:12000],
                },
            ]
            sum_settings = _build_gen_settings({"max_new_tokens": 384, "temperature": 0.2, "reasoning": "off"})
            chunks: list[str] = []
            for ev_k, ev_v in self.engine.stream_fn(sum_prompt, sum_settings, tools=None, cancel=stop_ev):
                if ev_k == "text" and isinstance(ev_v, str):
                    chunks.append(ev_v)
            return "".join(chunks).strip()

        # Guard state for this turn.
        seen_calls: dict[str, int] = {}
        consecutive_reads = 0
        total_reads = 0
        overflow_retried = False
        constrained_failed = False
        last_candidates: dict[str, Any] | None = None

        # Total loop iterations: up to `max_rounds` tool rounds + 1 final "answer now" round if budget reached.
        total_iters = (max_rounds + 1) if tools_are_on else 1

        for rnd in range(total_iters):
            if stop_ev.is_set():
                yield {"type": "status", "text": "Stopped."}
                break

            is_final_answer_round = tools_are_on and rnd == max_rounds
            round_tools = None if (not tools_are_on or is_final_answer_round) else prompt_tools

            if is_final_answer_round:
                yield {"type": "status", "text": f"Tool budget ({max_rounds} rounds) reached; writing final answer."}
                messages.append({
                    "role": "user",
                    "content": "Tool budget reached. Do not call more tools; answer using the evidence already gathered.",
                })

            # Auto-compact before generation if over context budget.
            messages, comp_payload = compact_if_needed(
                messages, records, ctx_window,
                count_tokens_fn=_count,
                summarize_fn=_summarize if cfg.get("llm_compaction", True) else None,
            )
            if comp_payload is not None:
                comp_rec = self.store.append(session_id, "compaction", comp_payload)
                records.append(comp_rec)
                yield {
                    "type": "status",
                    "text": f"Compacted context ({comp_payload['tokens_before']:,} → {comp_payload['tokens_after']:,} tokens)",
                }

            active_constraint = None
            if round_tools and tool_constraint is not None and not constrained_failed:
                active_constraint = tool_constraint
            elif cfg.get("constraint"):
                active_constraint = cfg.get("constraint")

            gen_settings = _build_gen_settings(cfg, constraint=active_constraint)

            # Run one streaming generation with intra-generation loopguard & overflow/constraint fallback.
            round_cancel = threading.Event()
            raw_text_parts: list[str] = []
            raw_reason_parts: list[str] = []
            done_calls: list[dict[str, Any]] = []
            usage_stats: dict[str, Any] = {}
            round_candidates: dict[str, Any] | None = None
            finish_reason = "stop"
            loop_tripped = False

            def _normalize_done_call(item: Any) -> dict[str, Any] | None:
                if not isinstance(item, dict):
                    return None
                fn = item.get("function") if isinstance(item.get("function"), dict) else item
                cname = str(fn.get("name") or item.get("name") or "").strip()
                if not cname:
                    return None
                raw_args = fn.get("arguments", fn.get("parameters", item.get("arguments", {})))
                if isinstance(raw_args, str):
                    try:
                        parsed = json.loads(raw_args) if raw_args.strip() else {}
                        cargs = parsed if isinstance(parsed, dict) else {"value": parsed}
                    except Exception:
                        cargs = {}
                elif isinstance(raw_args, dict):
                    cargs = dict(raw_args)
                else:
                    cargs = {}
                out_call: dict[str, Any] = {"name": cname, "arguments": cargs}
                if item.get("id"):
                    out_call["id"] = str(item["id"])
                return out_call

            def _run_stream(g_set):
                nonlocal finish_reason, loop_tripped, round_candidates
                raw_text_parts.clear()
                raw_reason_parts.clear()
                done_calls.clear()
                round_candidates = None
                round_cancel.clear()
                checked_len = 0

                # Propagate external stop_ev into round_cancel without leaking threads.
                for kind, val in self.engine.stream_fn(
                    messages, g_set, tools=round_tools, cancel=round_cancel
                ):
                    if stop_ev.is_set():
                        round_cancel.set()
                        finish_reason = "cancelled"
                        break
                    if kind == "prefill":
                        toks = (val or {}).get("tokens") if isinstance(val, dict) else None
                        if toks:
                            yield {"type": "status", "text": f"Prefilled {toks:,} tokens"}
                    elif kind == "reasoning":
                        delta = str(val or "")
                        if delta:
                            raw_reason_parts.append(delta)
                            yield {"type": "reasoning", "delta": delta}
                    elif kind == "text":
                        delta = str(val or "")
                        if delta:
                            raw_text_parts.append(delta)
                            yield {"type": "text", "delta": delta}
                            # Check intra-generation loopguard periodically (~every 120 chars).
                            joined_len = sum(len(p) for p in raw_text_parts)
                            if joined_len - checked_len >= 120:
                                checked_len = joined_len
                                tail = "".join(raw_text_parts)[-6000:]
                                if loopguard.looping(tail):
                                    loop_tripped = True
                                    finish_reason = "loop_guard"
                                    round_cancel.set()
                                    yield {"type": "status", "text": "Repetition loop detected; trimmed output."}
                                    break
                    elif kind == "candidates" and isinstance(val, dict):
                        round_candidates = dict(val)
                    elif kind == "stats" and isinstance(val, dict):
                        usage_stats.update(val)
                        yield {"type": "usage", **val}
                    elif kind == "done":
                        finish_reason = (val.get("finish") if isinstance(val, dict) else getattr(val, "finish", None)) or finish_reason
                        raw_done_calls = val.get("calls") if isinstance(val, dict) else getattr(val, "calls", None)
                        if isinstance(raw_done_calls, list):
                            for dc in raw_done_calls:
                                norm = _normalize_done_call(dc)
                                if norm is not None:
                                    done_calls.append(norm)
                        if not usage_stats:
                            usage_stats.update({
                                "prompt_tokens": getattr(val, "prompt_tokens", 0),
                                "completion_tokens": getattr(val, "completion_tokens", 0),
                                "tps": getattr(val, "tps", 0.0),
                                "ttft": getattr(val, "ttft", 0.0),
                                "finish": finish_reason,
                            })
                            yield {"type": "usage", **usage_stats}

            try:
                yield from _run_stream(gen_settings)
            except Exception as exc:
                if active_constraint is not None and active_constraint is tool_constraint and not constrained_failed:
                    # Backend rejected structural_tag: retry this round unconstrained.
                    constrained_failed = True
                    yield {"type": "status", "text": "Constrained tool decoding unavailable on this route; retrying unconstrained."}
                    gen_settings = _build_gen_settings(cfg, constraint=cfg.get("constraint"))
                    yield from _run_stream(gen_settings)
                elif _is_context_overflow_error(exc) and not overflow_retried:
                    overflow_retried = True
                    messages, comp_payload = compact_if_needed(
                        messages, records, ctx_window,
                        count_tokens_fn=_count,
                        summarize_fn=None,
                        force=True,
                    )
                    if comp_payload is not None:
                        comp_rec = self.store.append(session_id, "compaction", comp_payload)
                        records.append(comp_rec)
                    yield {"type": "status", "text": "Context overflow; compacted history and retrying."}
                    yield from _run_stream(gen_settings)
                else:
                    raise

            if round_candidates is not None:
                last_candidates = round_candidates

            raw_text = "".join(raw_text_parts)
            raw_reasoning = "".join(raw_reason_parts)
            if loop_tripped:
                raw_text = _trim_repeated_tail(raw_text)

            # Extract embedded <think> if engine returned raw text with tags rather than separate reasoning events.
            if not raw_reasoning and ("<think>" in raw_text or "</think>" in raw_text):
                extracted_think, raw_text = extract_thinking(raw_text)
                if extracted_think:
                    raw_reasoning = extracted_think

            if raw_reasoning.strip():
                r_rec = self.store.append(
                    session_id, "reasoning",
                    {"content": raw_reasoning.strip(), "format": "think_tag"},
                )
                records.append(r_rec)
                last_entry_id = r_rec["id"]

            # Parse tool calls ONLY when tools are active on this round!
            # Turning tools off (or being on the final answer-now round) stops tool calls immediately.
            calls: list[dict[str, Any]] = []
            cleaned_text = raw_text
            if round_tools and not stop_ev.is_set() and not loop_tripped:
                cleaned_text, calls = parse_model_tool_calls(
                    raw_text,
                    tokenizer=tokenizer,
                    tools=prompt_tools,
                    restore_gemma4=is_gemma4,
                )
                if not calls and done_calls:
                    calls = list(done_calls)

            if not calls:
                a_rec = self.store.append(
                    session_id,
                    "assistant",
                    {
                        "content": cleaned_text,
                        "finish_reason": finish_reason,
                        "usage": usage_stats,
                        "model_repo": model_spec.get("repo_id", ""),
                    },
                )
                records.append(a_rec)
                last_entry_id = a_rec["id"]
                break

            # We have tool calls to execute in this round.
            if cleaned_text.strip():
                a_rec = self.store.append(
                    session_id,
                    "assistant",
                    {
                        "content": cleaned_text,
                        "finish_reason": "tool_calls",
                        "usage": usage_stats,
                        "model_repo": model_spec.get("repo_id", ""),
                    },
                )
                records.append(a_rec)
                last_entry_id = a_rec["id"]

            assistant_msg_calls = []
            tool_result_msgs = []

            for call in calls:
                if stop_ev.is_set():
                    break
                cname = str(call.get("name") or "")
                cargs = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
                cid = str(call.get("id") or f"call_{rnd}_{len(assistant_msg_calls) + 1}")

                tc_payload = {
                    "call_id": cid,
                    "name": cname,
                    "arguments": cargs,
                    "round": rnd + 1,
                }
                tc_rec = self.store.append(session_id, "tool_call", tc_payload)
                records.append(tc_rec)
                last_entry_id = tc_rec["id"]

                yield {"type": "tool_call", "call": {"id": cid, "name": cname, "arguments": cargs, "round": rnd + 1}}
                label = _short_tool_label(cname, cargs)
                if activity_fn:
                    activity_fn("tool", label, tool=cname, round=rnd + 1, done=False)

                assistant_msg_calls.append({
                    "id": cid,
                    "type": "function",
                    "function": {"name": cname, "arguments": json.dumps(cargs, ensure_ascii=False)},
                })

                t0 = time.perf_counter()
                fp = _call_fingerprint(cname, cargs)
                repeat_count = seen_calls.get(fp, 0)
                seen_calls[fp] = repeat_count + 1

                # Guard 1: Repeat-call blocker.
                if repeat_count >= 1:
                    exec_res_content = (
                        "error: Repeated identical call blocked. "
                        "Use the result you already received or try a different query/path."
                    )
                    exec_is_err = True
                    exec_trunc = False
                    exec_diff = ""
                    exec_art = ""
                else:
                    # Guard 2: File-by-file scan breaker.
                    nudge_suffix = ""
                    block_read = False
                    if cname == "read_file":
                        consecutive_reads += 1
                        total_reads += 1
                        if consecutive_reads >= _SEQ_READ_BLOCK:
                            block_read = True
                        elif consecutive_reads >= _SEQ_READ_NUDGE or total_reads > _TOTAL_READ_NUDGE:
                            nudge_suffix = (
                                f"\n[Harness note: You have read {total_reads} files individually. "
                                "Stop reading files one by one: use grep to search across files, "
                                "glob or list_dir to inspect structure, or run_shell to aggregate stats across the folder.]"
                            )
                    elif cname in ("grep", "glob", "list_dir", "run_shell", "run_python"):
                        consecutive_reads = 0

                    if block_read:
                        exec_res_content = (
                            f"error: File-by-file scan breaker triggered after {consecutive_reads} consecutive read_file calls. "
                            "Stop reading files individually; use grep, glob, list_dir, or run_shell to search/aggregate, "
                            "or answer with what you already have."
                        )
                        exec_is_err = True
                        exec_trunc = False
                        exec_diff = ""
                        exec_art = ""
                    else:
                        tr = tool_rt.execute(cname, cargs, call_id=cid)
                        exec_res_content = tr.content + nudge_suffix
                        exec_is_err = tr.is_error
                        exec_trunc = tr.truncated
                        exec_diff = tr.diff
                        exec_art = tr.artifact_path

                elapsed_ms = int((time.perf_counter() - t0) * 1000)
                res_payload = {
                    "call_id": cid,
                    "name": cname,
                    "content": exec_res_content,
                    "is_error": exec_is_err,
                    "truncated": exec_trunc,
                    "artifact_path": exec_art,
                    "diff": exec_diff,
                    "elapsed_ms": elapsed_ms,
                }
                tr_rec = self.store.append(session_id, "tool_result", res_payload)
                records.append(tr_rec)
                last_entry_id = tr_rec["id"]

                yield {"type": "tool_result", "result": res_payload}
                if activity_fn:
                    activity_fn(
                        "tool",
                        f"{label} · {'error' if exec_is_err else f'{elapsed_ms} ms'}",
                        tool=cname,
                        is_error=exec_is_err,
                        elapsed_ms=elapsed_ms,
                        done=True,
                        **({"level": "error"} if exec_is_err else {}),
                    )

                tool_result_msgs.append({
                    "role": "tool",
                    "tool_call_id": cid,
                    "name": cname,
                    "content": exec_res_content,
                })

            messages.append({"role": "assistant", "content": cleaned_text, "tool_calls": assistant_msg_calls})
            messages.extend(tool_result_msgs)

        if last_candidates is not None:
            yield {"type": "candidates", **last_candidates}

        return {"session_id": session_id, "entry_id": last_entry_id}
