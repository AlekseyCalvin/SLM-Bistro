"""Local prompt controls. The shared Space's defaults and history-zero semantics stay intact."""
from __future__ import annotations


def history_value(enabled, turns):
    """-1 is the local unlimited sentinel; 0 continues to mean a single turn."""
    return max(0, int(turns or 0)) if enabled else -1


def install_prompt_history():
    import functools
    import inspect
    import sys
    from bistro import chat
    if getattr(chat.build_prompt, '_local_unlimited', False):
        return
    original = chat.build_prompt
    sig = inspect.signature(original)

    @functools.wraps(original)
    def build_prompt(*args, **kwargs):
        bound = sig.bind(*args, **kwargs)
        if int(bound.arguments.get('max_history_turns', 8)) < 0:
            bound.arguments['max_history_turns'] = len(bound.arguments.get('raw_history') or []) + 1
        return original(*bound.args, **bound.kwargs)

    build_prompt._local_unlimited = True
    chat.build_prompt = build_prompt
    # MLX imports the formatter by name before the local layout is assembled.
    for name in ('bistro_local.mlx_chat', 'bistro_local.dual'):
        mod = sys.modules.get(name)
        if mod is not None and getattr(mod, 'build_prompt', None) is original:
            mod.build_prompt = build_prompt


def customize(demo, bw, patch, ancestor, append):
    from ..lean import registry as gr
    from bistro.config import CHAT_TEMPLATE_PRESETS
    from .workspace_ui import hide

    parent = ancestor(bw.system_prompt, gr.Accordion)
    patch(bw.max_history_turns, minimum=-1, value=-1, visible=False)
    patch(bw.template_mode, visible=False)
    patch(bw.system_prompt, lines=8)
    patch(bw.max_input_tokens, minimum=0, value=0, info='Zero uses the model context window, reserving the requested output tokens. A positive value imposes an optional prompt-token cap.')
    patch(bw.custom_template, lines=8, placeholder='Enter a Jinja chat template', visible=False)

    def limits():
        with gr.Row():
            enabled = gr.Checkbox(value=False, label='Limit chat history',
                info='Off keeps the whole conversation, up to the model context window. On keeps the chosen number of previous turns; zero gives single-turn prompts.')
            turns = gr.Number(value=6, minimum=0, precision=0, label='Previous turns',
                info='Used only when Limit chat history is on. Zero excludes earlier messages.')
        enabled.change(history_value, [enabled, turns], bw.max_history_turns, queue=False, api_name=False)
        turns.change(history_value, [enabled, turns], bw.max_history_turns, queue=False, api_name=False)
    append(parent, limits)
    own = bw.template_preset.value
    old = list(bw.template_preset.choices)
    choices = [("Model's own", own)] + [(c[0], c[1]) for c in old if c[1] != own]
    choices += [('Raw completion', 'Raw completion'), ('Jinja template', 'Jinja template')]
    patch(bw.template_preset, choices=choices)

    def on_template_preset_change(preset_name):
        if preset_name == 'Jinja template':
            return gr.update(visible=True), 'auto (model template)'
        return gr.update(value=CHAT_TEMPLATE_PRESETS.get(preset_name, {}).get('template', ''), visible=False), ('raw completion (no chat tags)' if preset_name == 'Raw completion' else 'auto (model template)')

    for bf in demo.fns.values():
        if bf.name == 'on_template_preset_change':
            bf.fn = on_template_preset_change
            bf.outputs = [bw.custom_template, bw.template_mode]


def context_stream(stream_fn, load_fn):
    """Resolve local sentinels before every backend, including remote, GGUF and media runtimes."""
    import functools
    import inspect
    signature = inspect.signature(stream_fn)

    @functools.wraps(stream_fn)
    def stream(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        kw = dict(bound.arguments)
        if int(kw.get('max_history_turns', 8)) < 0:
            kw['max_history_turns'] = len(kw.get('raw_history') or []) + 1
        if int(kw.get('max_input_tokens', 0)) == 0:
            bundle = load_fn(kw)
            window = getattr(bundle, 'max_context_length', None)
            kw['max_input_tokens'] = max(1, int(window) - int(kw.get('max_new_tokens', 0))) if window else (1 << 31) - 1
        yield from stream_fn(**kw)
    return stream
