"""Tools · Function Calling, appended to the BISTRO tab's left column: built-in tools, pasted JSON schemas, automatic
runs of the built-ins and `/tool` replies for the rest. Each control writes to `tools.CHAT`; API requests bring their
own tools instead (◉ SERVER)."""
from __future__ import annotations

import json
from types import SimpleNamespace

from ..lean import registry as gr

from bistro.ui import advisor as AD

from .. import tools as TL

HINTS = {
    "Tools · Function Calling": "Functions the chat model may call. Its chat template renders them when it has a tool format (Qwen, Llama 3.x, Mistral, LFM2, Granite …); other templates get the Hermes `<tool_call>` prompt. Answer a call with a message `/tool <result>`.",
    "Built-in Tools": "Run on this machine when the model calls them: `calculator` (arithmetic and math functions only) and `current_time`.",
    "Tool Schemas (JSON)": "OpenAI function tools: a list of `{\"type\": \"function\", \"function\": {name, description, parameters}}` (Anthropic `input_schema` and bare `{name, parameters}` also work). The app does not run these: answer each call with `/tool <result>`.",
    "Run Connected Tools Automatically": "Calls to selected built-ins, skills and enabled MCP tools run and feed "
                                         "their results back until the model answers, within Tool Rounds.",
    "Tool Rounds": "Most call → result rounds per message.",
}

EXAMPLE = json.dumps([{"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                                                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
                   "required": ["city"]}}}], indent=2)


def format_line() -> str:
    from ..dual import DUAL
    b = DUAL.current
    if b is None:
        return "no model loaded: the call format is read from its chat template at the first message"
    tok = getattr(b, "tokenizer", None)
    if tok is None or not hasattr(tok, "apply_chat_template"):
        return f"{b.repo_id}: llama.cpp renders tools with the GGUF's own template and parses the calls (--jinja)"
    f = TL.detect(tok)
    return (f"{b.repo_id}: {f.name} · " + ("the template renders tools" if f.native else
                                          "no tool format in the template: the Hermes tool prompt is added")
            + (f" · calls between {f.start} and {f.end or 'the end'}" if f.start else " · calls written as plain JSON"))


def build_tools_panel(B: SimpleNamespace) -> SimpleNamespace:
    P = SimpleNamespace()
    with gr.Accordion("Tools · Function Calling", open=False):
        P.builtins = gr.CheckboxGroup(list(TL.BUILTINS), value=list(TL.CHAT.builtins), label="Built-in Tools")
        with gr.Row():
            P.auto = gr.Checkbox(value=TL.CHAT.auto_run, label="Run Connected Tools Automatically")
            P.rounds = gr.Slider(1, 8, value=TL.CHAT.max_rounds, step=1, label="Tool Rounds")
        P.custom = gr.Code(value=TL.CHAT.custom, language="json", label="Tool Schemas (JSON)", lines=6)
        with gr.Row():
            P.example = gr.Button("Insert Example Schema", variant="secondary")
            P.fmt = gr.Button("Model's Call Format", variant="secondary")
        P.status = gr.Textbox(value=TL.CHAT.check(), label="Tools", interactive=False, lines=2, elem_classes=["nx-status"])
        P.adv_box = gr.HTML("", elem_classes=["nx-adv-float"])

    def put(builtins, auto, rounds, custom):
        TL.CHAT.builtins, TL.CHAT.auto_run = list(builtins or []), bool(auto)
        TL.CHAT.max_rounds, TL.CHAT.custom = int(rounds), custom or ""
        return TL.CHAT.check()

    ins = [P.builtins, P.auto, P.rounds, P.custom]
    for c in ins:
        c.change(put, ins, P.status, queue=False, api_name=False)
    P.example.click(lambda cur: cur if (cur or "").strip() else EXAMPLE, P.custom, P.custom, queue=False, api_name=False)
    P.fmt.click(format_line, None, P.status, queue=False, api_name=False)

    adv = AD.Advisor("tools")
    adv.watch(builtins=P.builtins, custom=P.custom)
    _rules(adv)
    adv.wire(B.adv_mode, P.adv_box)
    return P


def _rules(adv: AD.Advisor):
    T = AD.Tip

    @adv.rule("builtins", "custom")
    def template(v):
        if not (v.get("builtins") or (v.get("custom") or "").strip()):
            return []
        from ..dual import DUAL
        b = DUAL.current
        tok = getattr(b, "tokenizer", None) if b is not None else None
        if tok is None or not hasattr(tok, "apply_chat_template") or TL.detect(tok).native:
            return []
        return [T("this model's chat template has no tool format: Bistro adds the Hermes tool prompt, which "
                  "tool-tuned models (Qwen, Llama 3.x, LFM2, Granite, Hermes) follow most reliably",
                  "NousResearch Hermes-Function-Calling")]
