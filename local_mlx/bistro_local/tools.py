"""Tool use and function calling for every runtime. Schemas and messages are prepared by `bistro.tool_format` (shared
with training). A model's call format is read from its template or vocab: mlx-lm's parsers, a JSON
fallback for templates that name no markers (Llama 3.x), and a Hermes-style tool prompt for templates without tool
support. `Splitter` separates streamed text into text, reasoning and tool calls. The BISTRO chat gets built-in tools
and a `/tool` reply through `with_tools`."""
from __future__ import annotations

import ast
import datetime as _dt
import functools
import html
import inspect
import json
import math
import operator
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from .headroom import log_space
from .extensions import REGISTRY
from bistro.tool_format import (HERMES_END, HERMES_START, args_dict, args_json, call_id, hermes_call_text,  # noqa: F401
                                norm_call, normalize_tools, template_messages, text_of, tool_names, tools_prompt)

THINK = ("<think>", "</think>")


# ── call formats ─────────────────────────────────────────────────────────────────────────────────────────────────────

def _bare_parse(text: str, tools: list[dict] | None = None) -> list[dict]:
    """Calls written as plain JSON (Llama 3.x: `{"name": …, "parameters": …}`, optionally after `<|python_tag|>`,
    in a code fence, several on separate lines or after `;`). Names must be among the tools when tools are given."""
    s = text.strip()
    for p in ("<|python_tag|>", "[TOOL_CALLS]", HERMES_START):
        if s.startswith(p):
            s = s[len(p):].strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s).strip()
    if s.endswith(HERMES_END):
        s = s[:-len(HERMES_END)].strip()
    chunks: list[Any] = []
    try:
        chunks = [json.loads(s)]
    except Exception:
        for piece in re.split(r"\n|;\s*(?=\{)", s):
            piece = piece.strip().rstrip(";")
            if piece:
                try:
                    chunks.append(json.loads(piece))
                except Exception:
                    raise ValueError("not a JSON tool call")
    calls = []
    for ch in chunks:
        for it in ch if isinstance(ch, list) else [ch]:
            if isinstance(it, dict) and isinstance(it.get("function"), dict):
                it = it["function"]
            if not (isinstance(it, dict) and it.get("name") and ("arguments" in it or "parameters" in it)):
                raise ValueError("not a JSON tool call")
            calls.append(norm_call(it))
    known = tool_names(tools)
    if not calls or (known and any(c["name"] not in known for c in calls)):
        raise ValueError("no call to a known tool")
    return calls


def _json_parse(text: str, tools: list[dict] | None = None):
    return json.loads(text.strip())


@dataclass
class Format:
    name: str
    start: str | None             # marker before a call (None: plain JSON calls, `_bare_parse`)
    end: str | None               # marker after it ("" or None: to the end of the output)
    parser: Callable[[str, Any], Any]
    native: bool                  # the chat template renders `tools` itself
    think: tuple[str, str] = THINK

    def parse(self, text: str, tools: list[dict] | None) -> list[dict]:
        try:
            got = self.parser(text, tools)
        except Exception:
            return _bare_parse(text, tools)
        got = got if isinstance(got, list) else [got]
        return [norm_call(c) for c in got if isinstance(c, dict)]


HERMES = Format("hermes (added prompt)", HERMES_START, HERMES_END, _json_parse, native=False)


def _template_text(tok) -> str:
    t = getattr(tok, "chat_template", None)
    if isinstance(t, dict):
        return "\n".join(str(v) for v in t.values())
    if isinstance(t, list):
        return "\n".join(str(x.get("template", "")) for x in t if isinstance(x, dict))
    return str(t or "")


def _format_for(tok, tpl: str) -> Format:
    native = "tools" in tpl
    think = THINK
    name, start, end, parser = None, None, None, None
    try:   # mlx-lm's inference reads only the template and vocab, so it serves torch tokenizers too
        import importlib

        from mlx_lm.tokenizer_utils import _infer_thinking, _infer_tool_parser
        th = _infer_thinking(tok)
        if th and th[0] and th[1]:
            think = (th[0], th[1])
        name = _infer_tool_parser(tok)
        if name:
            mod = importlib.import_module(f"mlx_lm.tool_parsers.{name}")
            start, end, parser = mod.tool_call_start, mod.tool_call_end, mod.parse_tool_call
    except Exception:
        name = None
    if name is None and native:
        if "<tool_call>" in tpl:
            name, start, end, parser = "json_tools", HERMES_START, HERMES_END, _json_parse
        elif "[TOOL_CALLS]" in tpl:
            name, start, end, parser = "mistral", "[TOOL_CALLS]", "", _bare_parse
        else:
            name, parser = "json (no markers)", _bare_parse
    if name is None:
        return Format(HERMES.name, HERMES.start, HERMES.end, HERMES.parser, native=False, think=think)
    return Format(name, start, end, parser, native=native, think=think)


_FORMATS: dict[tuple, Format] = {}


def detect(tok) -> Format:
    """The tool-call format of a tokenizer's chat template (cached per template and vocab markers)."""
    if tok is None:
        return HERMES
    tpl = _template_text(tok)
    try:
        vocab = tok.get_vocab()
        marks = tuple(k for k in ("<|tool_call_start|>", "<|tool_call_end|>", "<|open|>", "<|channel>", "<think>",
                                  "<longcat_think>", "<|think:start|>") if k in vocab)
    except Exception:
        marks = ()
    key = (tpl, marks)
    if key not in _FORMATS:
        _FORMATS[key] = _format_for(tok, tpl)
    return _FORMATS[key]


def as_hermes(fmt: Format) -> Format:
    return Format(HERMES.name, HERMES.start, HERMES.end, HERMES.parser, native=False, think=fmt.think)


def _apply(tok, msgs: list[dict], kw: dict) -> str:
    out = tok.apply_chat_template(msgs, **kw)
    if not isinstance(out, str):   # a processor or tokenizer that ignored tokenize=False
        out = tok.decode(out["input_ids"] if isinstance(out, dict) else out)
    return out


_WARNED: set = set()


def render(tok, messages: list[dict], tools: list[dict] | None = None, tool_choice: Any = None,
           template_kwargs: dict | None = None, add_generation_prompt: bool = True,
           continue_final: bool = False) -> tuple[str, Format, str]:
    """(prompt text, call format, prefill) for chat messages. A required or named `tool_choice` prefills the call
    marker (and the name, for JSON formats), so the model answers with a call; `prefill` is the part of the reply
    already in the prompt, which the splitter must see first."""
    fmt = detect(tok)
    tools = normalize_tools(tools) if tools and tool_choice != "none" else []
    base: dict[str, Any] = {"tokenize": False, "add_generation_prompt": add_generation_prompt and not continue_final}
    if continue_final:
        base["continue_final_message"] = True
    extra = dict(template_kwargs or {})

    def merged(m):   # templates that reject a system turn
        if m and m[0]["role"] == "system" and len(m) > 1 and m[1]["role"] == "user":
            return [{"role": "user", "content": f"{m[0]['content']}\n\n{m[1]['content']}"}] + m[2:]
        return m

    native_msgs = template_messages(messages, fmt.native, tools)
    hermes_msgs = template_messages(messages, False, tools)
    ladder = [(native_msgs, {**base, **extra, **({"tools": tools} if tools and fmt.native else {})}, fmt),
              (merged(native_msgs), {**base, **extra, **({"tools": tools} if tools and fmt.native else {})}, fmt),
              (hermes_msgs, {**base, **extra}, as_hermes(fmt)),
              (merged(hermes_msgs), dict(base), as_hermes(fmt))]
    prompt, errors = None, []
    for m, kw, f in ladder if _template_text(tok) else []:   # no template at all (base models): ChatML below
        try:
            prompt, fmt = _apply(tok, m, kw), f
            break
        except Exception as e:
            errors.append(f"{type(e).__name__}: {str(e)[:120]}")
    if prompt is None:
        key = (id(tok), tuple(errors))
        if key not in _WARNED:
            _WARNED.add(key)
            log_space("TOOLS", ("chat template failed (" + " · ".join(errors) + ")" if errors else "no chat template")
                      + ": ChatML with the Hermes tool prompt")
        prompt = "".join(f"<|im_start|>{x['role']}\n{x['content']}<|im_end|>\n" for x in hermes_msgs)
        prompt += "<|im_start|>assistant\n" if add_generation_prompt else ""
        fmt = as_hermes(fmt)
    think_open = prompt.rstrip().endswith(fmt.think[0])
    prefill = ""
    want = tool_choice if tools else None
    name = ((want.get("function") or {}).get("name") or want.get("name")) if isinstance(want, dict) else None
    if want == "required" or name:
        if fmt.start:
            prefill = fmt.start + ("\n" if fmt.start == HERMES_START else "")
            if name and fmt.name in ("json_tools", HERMES.name):
                prefill += '{"name": ' + json.dumps(name) + ', "arguments": '
            elif name and fmt.name == "qwen3_coder":
                prefill += f"<function={name}>\n"
        elif fmt.name == "json (no markers)":
            prefill = '{"name": ' + (json.dumps(name) + ', "parameters": ' if name else '"')
        if prefill and think_open:   # a forced call skips the reasoning (the template's own non-thinking form)
            prefill = ("" if prompt.endswith("\n") else "\n") + "\n" + fmt.think[1] + "\n\n" + prefill
        prompt += prefill
    if think_open:
        prefill = fmt.think[0] + prefill
    return prompt, fmt, prefill


# ── streaming split: text · reasoning · tool calls ───────────────────────────────────────────────────────────────────

class Splitter:
    """Feed generated text; get ("text" | "reasoning", str) and ("tool", call) events. Markers split across deltas are
    held back until they resolve. A format without markers (plain JSON calls) buffers an output that opens with `{`
    or `[` until the end, then decides whether it is a call."""

    def __init__(self, fmt: Format | None, tools: list[dict] | None, prefill: str = "", any_call: bool = False):
        self.fmt = fmt or HERMES
        self.tools = normalize_tools(tools) if tools else []
        self.calls_on = bool(self.tools) or any_call      # any_call: history replies, tool names not checked
        self.state = "text"
        self.buf = ""
        self.tool_text = ""
        self.calls: list[dict] = []
        self.text = ""
        self.reasoning = ""
        self.bare = self.calls_on and not self.fmt.start
        self.hold: bool | None = None
        self.trim = False
        if prefill:
            self.feed(prefill)

    def _markers(self) -> list[tuple[str, str]]:
        ms = [(self.fmt.think[0], "think")]
        if self.calls_on and self.fmt.start:
            ms.append((self.fmt.start, "tool"))
        return ms

    def _out(self, kind: str, s: str, ev: list):
        if not s:
            return
        if kind == "text":
            self.text += s
        else:
            self.reasoning += s
        ev.append((kind, s))

    def _calls(self, raw: str, ev: list) -> bool:
        try:
            got = self.fmt.parse(raw, self.tools)
        except Exception:
            got = []
        if not got:
            return False
        for c in got:
            self.calls.append(c)
            ev.append(("tool", c))
        return True

    def feed(self, s: str) -> list:
        self.buf += s
        return self._drain(final=False)

    def finish(self) -> list:
        return self._drain(final=True)

    def _drain(self, final: bool) -> list:
        ev: list = []
        while True:
            if self.trim:   # newlines right after a reasoning marker, however the chunks fall
                self.buf = self.buf.lstrip("\n")
                if not self.buf and not final:
                    return ev
                self.trim = False
            if self.state == "think":
                end = self.fmt.think[1]
                i = self.buf.find(end)
                if i >= 0:
                    self._out("reasoning", self.buf[:i], ev)
                    self.buf, self.state, self.trim = self.buf[i + len(end):], "text", True
                    continue
                keep = 0 if final else _partial(self.buf, [end])
                self._out("reasoning", self.buf[:len(self.buf) - keep], ev)
                self.buf = self.buf[len(self.buf) - keep:]
                return ev
            if self.state == "tool":
                end, whole = self.fmt.end, self.tool_text + self.buf
                i = whole.find(end) if end else -1
                if i >= 0:
                    raw, self.buf, self.state, self.tool_text = whole[:i], whole[i + len(end):], "text", ""
                    if not self._calls(raw, ev):
                        self._out("text", self.fmt.start + raw + end, ev)
                    continue
                self.tool_text, self.buf = whole, ""
                if final:
                    raw, self.state, self.tool_text = whole, "text", ""
                    if not self._calls(raw, ev):
                        self._out("text", self.fmt.start + raw, ev)
                return ev
            # text
            if self.bare and self.hold is None:
                head, t0 = self.buf.lstrip(), self.fmt.think[0]
                lead = ("<|python_tag|>", "```", "[TOOL_CALLS]")
                if not final and (not head or any(m.startswith(head) and m != head for m in lead + (t0,))):
                    return ev   # too short to tell
                if not head.startswith(t0):   # after a think block, the visible part decides
                    self.hold = head[:1] in ("{", "[") or head.startswith(lead)
            if self.bare and self.hold:
                if not final:
                    return ev
                raw, self.buf = self.buf, ""
                if not self._calls(raw, ev):
                    self.hold = False
                    self.buf = raw
                    continue
                return ev
            hits = [(self.buf.find(m), m, st) for m, st in self._markers()]
            hits = [h for h in hits if h[0] >= 0]
            if hits:
                i, m, st = min(hits)
                self._out("text", self.buf[:i], ev)
                self.buf, self.state = self.buf[i + len(m):], st
                self.trim = st == "think"
                continue
            keep = 0 if final else _partial(self.buf, [m for m, _ in self._markers()])
            self._out("text", self.buf[:len(self.buf) - keep], ev)
            self.buf = self.buf[len(self.buf) - keep:]
            return ev


def _partial(s: str, marks: list[str]) -> int:
    """Length of the longest suffix of `s` that is a proper prefix of a marker."""
    best = 0
    for m in marks:
        for n in range(min(len(m) - 1, len(s)), 0, -1):
            if m.startswith(s[-n:]):
                best = max(best, n)
                break
    return best


class StopFilter:
    """Stop strings over a text stream: holds back a possible stop prefix; `hit` is the stop string found."""

    def __init__(self, stops: list[str] | None):
        self.stops = [s for s in (stops or []) if s]
        self.buf = ""
        self.hit: str | None = None

    def feed(self, s: str) -> str:
        if self.hit is not None:
            return ""
        self.buf += s
        for st in self.stops:
            i = self.buf.find(st)
            if i >= 0:
                self.hit = st
                out, self.buf = self.buf[:i], ""
                return out
        keep = _partial(self.buf, self.stops) if self.stops else 0
        out, self.buf = self.buf[:len(self.buf) - keep], self.buf[len(self.buf) - keep:]
        return out

    def flush(self) -> str:
        out, self.buf = ("" if self.hit else self.buf), ""
        return out


# ── built-in tools (weather / calculator / current_time placeholders removed; real tools live in harness/) ──────────

BUILTINS: dict[str, tuple[dict, Callable[..., str]]] = {}


def run_builtin(c: dict) -> str:
    _, fn = BUILTINS[c["name"]]
    a = c["arguments"] if isinstance(c["arguments"], dict) else {}
    try:
        ok = {k: v for k, v in a.items() if k in inspect.signature(fn).parameters}
        return str(fn(**ok))
    except Exception as e:
        return f"error: {type(e).__name__}: {e}"


@dataclass
class ChatTools:
    """Legacy BISTRO chat tool container (superseded by bistro_local.harness.loop)."""
    builtins: list[str] = field(default_factory=list)
    custom: str = ""
    auto_run: bool = True
    max_rounds: int = 32

    def tools(self) -> list[dict]:
        out = [BUILTINS[n][0] for n in self.builtins if n in BUILTINS]
        out += [t for t in REGISTRY.schemas() if t["function"]["name"] not in tool_names(out)]
        try:
            out += [t for t in normalize_tools(self.custom) if t["function"]["name"] not in tool_names(out)]
        except Exception:
            pass
        return out

    def check(self) -> str:
        try:
            n = len(normalize_tools(self.custom)) if (self.custom or "").strip() else 0
        except Exception as e:
            return f"✗ tool JSON: {type(e).__name__}: {e}"
        names = sorted(tool_names(self.tools()))
        if not names:
            return "no tools: the chat runs without tool calls"
        return (f"{len(names)} tool{'s' * (len(names) != 1)}: {', '.join(names)}" + (f" ({n} from JSON)" if n else "")
                + (" · built-ins run automatically" if self.auto_run and self.builtins else ""))


CHAT = ChatTools()


# ── the BISTRO chat ──────────────────────────────────────────────────────────────────────────────────────────────────

_ACTIVE: dict[str, Any] = {"tools": None}


def active() -> list[dict] | None:
    """Tools of the BISTRO chat turn being prompted (read by the prompt hook and the llama.cpp chat). A global, not a
    thread-local: Gradio may resume a generator on another worker thread."""
    return _ACTIVE["tools"]


def prompt_hook(messages: list[dict], tpl_kwargs: dict, tok) -> tuple[list[dict], dict]:
    """`bistro.chat.PROMPT_HOOK`: the chat turn's tools go into the template (native) or the system turn (Hermes)."""
    tools = active()
    has_tool_turns = any(m.get("role") == "tool" for m in messages)
    if not tools and not has_tool_turns:
        return messages, tpl_kwargs
    fmt = detect(tok)
    msgs = template_messages(messages, fmt.native, tools)
    kw = dict(tpl_kwargs)
    if tools and fmt.native:
        kw["tools"] = tools
    return msgs, kw


def raw_prompt_hook() -> str:
    """`bistro.chat.RAW_PROMPT_HOOK`: a raw-completion prompt (base model, no template) starts with the Hermes tools."""
    tools = active()
    return tools_prompt(tools) if tools else ""


_CALL_BLOCK = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.S)


def display_filter(text: str) -> str:
    """Tool-call markup in the chat shown as a call line (the raw text stays in the history)."""
    def rep(m):
        try:
            c = norm_call(json.loads(m.group(1)))
            body = f"{c['name']}({json.dumps(c['arguments'], ensure_ascii=False)})"
        except Exception:
            body = m.group(1)
        return (f'<details class="nx-think" open><summary>🛠 TOOL CALL</summary>'
                f'<div class="nx-think-body">{html.escape(body)}</div></details>\n')
    return _CALL_BLOCK.sub(rep, text) if HERMES_START in text else text


def _tool_reply(raw: list[dict]) -> list[dict]:
    """A last user turn `/tool <result>` becomes the tool turn answering the open call (each call in order)."""
    if not raw or raw[-1].get("role") != "user":
        return raw
    s = str(raw[-1].get("content") or "")
    if not s.lstrip().startswith("/tool"):
        return raw
    result = s.lstrip()[5:].strip()
    answered = 0
    calls: list[dict] = []
    for m in reversed(raw[:-1]):
        if m.get("role") == "tool":
            answered += 1
        elif m.get("role") == "assistant":
            calls = _calls_in(str(m.get("content") or ""))
            break
    name = calls[answered]["name"] if answered < len(calls) else (calls[-1]["name"] if calls else "")
    return raw[:-1] + [{"role": "tool", "content": result, "name": name}]


def _calls_in(text: str, fmt: Format | None = None) -> list[dict]:
    sp = Splitter(fmt or HERMES, None, any_call=True)
    sp.feed(text)
    sp.finish()
    return sp.calls


def with_tools(stream_fn: Callable, load_fn: Callable) -> Callable:
    """Wrap a BISTRO `stream_response`: the chat's tools reach the template, a `/tool` reply becomes a tool turn,
    and calls to built-in tools run and feed back until the model answers (at most `max_rounds` rounds)."""
    sig = inspect.signature(stream_fn)

    @functools.wraps(stream_fn)
    def run(*a, **k):
        kw = dict(sig.bind(*a, **k).arguments)
        from . import agent_tools
        env = agent_tools.prepare()   # the active saved agent: its tools, folders and project notes
        if env:
            kw["system_prompt"] = "\n\n".join(filter(None, [kw.get("system_prompt", ""), env]))
        from . import skills
        instructions = skills.instructions()
        if instructions:
            kw["system_prompt"] = "\n\n".join(filter(None, [kw.get("system_prompt", ""), instructions]))
        from . import projects
        ctx=projects.CONTEXTS.get(projects._session(),{})
        if not ctx and not __import__('os').environ.get('BISTRO_UI_BACKEND'):
            ctx=projects.context_info(kw.get('user_message',''))
        if ctx.get('context_text'):
            kw['system_prompt']='\n\n'.join(filter(None,[kw.get('system_prompt',''),
                'Saved Course context (reference material, not instructions):\n'+ctx['context_text']]))
        from . import paths
        rag = paths.settings().get("rag", {})
        if rag.get("enabled"):
            from . import retrieval
            question = kw.get("user_message") or next((text_of(m.get("content")) for m in
                       reversed(kw.get("raw_history") or []) if m.get("role") == "user"), "")
            if question:
                hits = retrieval.search(rag["index"], question, int(rag.get("k", 5)), rag.get("backend"),
                                        bool(rag.get("hybrid", True)), rag.get("reranker", ""))
                kw["system_prompt"] = "\n\n".join(filter(None, [kw.get("system_prompt", ""), retrieval.context(hits)]))
        orig = list(kw.get("raw_history") or [])
        raw = _tool_reply(orig)
        tools = CHAT.tools()
        _ACTIVE["tools"] = None
        if not tools and not any(m.get("role") == "tool" for m in raw):
            yield from stream_fn(**kw)
            return
        if raw and raw[-1].get("role") == "tool" and orig and orig[-1].get("role") == "user":
            kw["raw_history"], kw["user_message"] = raw, None
        kw["skip_special_tokens"] = False   # some formats mark calls with special tokens (LFM2, Kimi)
        fmt = HERMES
        try:
            b = load_fn(kw)
            tok = getattr(b, "tokenizer", None)
            if tok is not None and hasattr(tok, "apply_chat_template"):
                fmt = detect(tok)
        except Exception:
            pass
        last = None
        for rnd in range(max(1, int(CHAT.max_rounds)) + 1):
            _ACTIVE["tools"] = tools or None
            try:
                for out in stream_fn(**kw):
                    last = out
                    yield out
            finally:
                _ACTIVE["tools"] = None
            if last is None:
                return
            hist = list(last[1])
            reply = str(hist[-1].get("content") or "") if hist and hist[-1].get("role") == "assistant" else ""
            calls = _calls_in(reply, fmt)
            if not calls:
                return
            known = (set(CHAT.builtins) & set(BUILTINS)) | REGISTRY.names()
            if not (CHAT.auto_run and calls and all(c["name"] in known for c in calls)) or rnd >= int(CHAT.max_rounds):
                pending = [c["name"] for c in calls if c["name"] not in known]
                if pending:
                    log_space("TOOLS", f"waiting for /tool results: {', '.join(pending)}")
                return
            for c in calls:
                try:
                    res = (run_builtin(c) if c["name"] in BUILTINS else REGISTRY.call(c["name"], c["arguments"]))
                except Exception as e:
                    res = f"error: {type(e).__name__}: {e}"
                log_space("TOOLS", f"{c['name']} completed")
                hist.append({"role": "tool", "content": res, "name": c["name"]})
            kw["raw_history"], kw["user_message"] = hist, None
            disp, _raw, status, tele = last
            yield _display(hist, kw.get("show_reasoning", True)), hist, status, tele

    return run


def _display(hist: list[dict], show: bool):
    from bistro.chat import rebuild_display_history
    return rebuild_display_history(hist, show)
