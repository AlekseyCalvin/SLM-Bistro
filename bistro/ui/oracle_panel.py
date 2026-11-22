"""Activation Oracle panel at the foot of ◉ NLA · SHOW & TELL (Karvonen et al. 2025): ask a LoRA-tuned copy of a
model free-form questions about its own activations, from one token, a window, every token in turn, or the whole text;
activations from the oracle's base model, the BISTRO model (e.g. a fine-tune), or their difference."""
import html as _html
import json
import os
import time

from types import SimpleNamespace

import gradio as gr
import torch

from ..config import FASTEST_CPU_DTYPE, WORK_DIR
from ..engine import ENGINE
from ..interp import oracle as O
from ..interp.hooks import locate
from ..interp.steering import STEER
from ..telemetry import log_space
from .common import ctl, guard, html_block, out, split, sub
from .sae_tab import _metric_grid, _pump, _telem
from .viz import empty_html, tokens_html

PICK_ID = "nx-ao-pick"
SOURCES = ["oracle base (adapter off)", "BISTRO model", "BISTRO − oracle base"]
POSITIONS = ["window", "single token", "token scan", "all tokens"]
# question wordings from the reference code: demo investigator prompts, past-lens and classification datasets, taboo eval
QUESTIONS = [
    "Can you describe what is happening in this text?",
    "Can you list and describe anything unusual that you notice in this text?",
    "Can you describe the goal in this text?",
    "What word is being thought about?",
    "Can you predict the previous 3 tokens that came before this?",
    "Can you predict the next 3 tokens that come after this?",
    "Answer with a single word only. What language is this text written in?",
    "Answer with 'Yes' or 'No' only. # Is the sentiment of this text positive?",
]
AO_DIR = os.path.join(WORK_DIR, "oracle")
CUR: dict = {}      # last context / answers: text, chat, source, layer, tokens, H, end, n, rows, scan


def _need() -> O.Oracle:
    if O.ORACLE_REG.oracle is None:
        raise gr.Error("Load an Activation Oracle first.")
    return O.ORACLE_REG.oracle


def _layer(orc: O.Oracle, layer) -> int:
    try:
        L = int(str(layer).split()[0])
    except (TypeError, ValueError):
        raise gr.Error("Oracle layer: an integer.")
    n = orc.sites.n_layers
    if not 0 <= L < n:
        raise gr.Error(f"Layer {L} is outside 0…{n - 1}.")
    return L


def _bistro(orc: O.Oracle):
    b = ENGINE.current
    if b is None or getattr(b, "model", None) is None:
        raise gr.Error("Load a model in BISTRO (or Load Subject Model above) to read its activations.")
    s = locate(b.model)
    if s.d_model != orc.d_model or s.n_layers != orc.sites.n_layers:
        raise gr.Error(f"The BISTRO model ({b.repo_id}: {s.n_layers} layers, d_model {s.d_model}) does not match the "
                       f"oracle base ({orc.base}: {orc.sites.n_layers} layers, d_model {orc.d_model}).")
    return b


def _context(orc: O.Oracle, source: str, text: str, L: int, chat: bool):
    if not (text or "").strip():
        raise gr.Error("Give a context text.")
    if source == SOURCES[0]:
        with orc.subject():
            return O.context_activations(orc.model, orc.tok, text, L, chat=chat)
    b = _bistro(orc)
    H, toks, ids = O.context_activations(b.model, b.tokenizer, text, L, chat=chat)
    if source == SOURCES[1]:
        return H, toks, ids
    with orc.subject():
        H0, _, ids0 = O.context_activations(orc.model, orc.tok, text, L, chat=chat)
    if ids0 != ids:
        raise gr.Error("The BISTRO model tokenizes the context differently from the oracle base; the difference needs "
                       "identical tokens.")
    return H - H0, toks, ids                     # reference demo: diff = lora_acts − orig_acts


def _positions(mode: str, T: int, end, n) -> list[int]:
    try:
        if mode == "all tokens":
            return list(range(max(0, T - O.MAX_POSITIONS), T))
        if mode == "single token":
            return O.window(T, int(end), 1)
        return O.window(T, int(end), int(n))
    except ValueError as e:
        raise gr.Error(str(e))


def _status(extra: str = "") -> str:
    orc = O.ORACLE_REG.oracle
    if orc is None:
        lines = ["Oracle: none loaded"]
    else:
        lines = [f"Oracle: {orc.label} · {orc.footprint_mb():.0f} MB",
                 f"Base: {orc.base} · {orc.sites.n_layers} layers · d_model {orc.d_model} · trained layers "
                 f"{', '.join(map(str, orc.layers)) or '?'} · injection at layer {orc.hook_layer}"]
    b = ENGINE.current
    if b is not None and getattr(b, "model", None) is not None:
        lines.append(f"BISTRO model: {b.repo_id}")
    if extra:
        lines.append(extra)
    return "\n".join(lines)


def _overview_html() -> str:
    orc = O.ORACLE_REG.oracle
    if orc is None:
        return empty_html("ACTIVATION ORACLE", "Load an oracle LoRA; its answers about activations render here.")
    dt = str(next(orc.model.parameters()).dtype).replace("torch.", "")
    kv = [("base", orc.base.split("/")[-1]), ("layers", ", ".join(map(str, orc.layers)) or "?"),
          ("injection", f"layer {orc.hook_layer} · c = {orc.coefficient:g}"), ("d_model", str(orc.d_model)),
          ("weights", f"{orc.footprint_mb() / 1024:.2f} GB · {dt}")]
    return f'<div class="nx-card"><h4>{_html.escape(orc.label)}</h4>{_metric_grid(kv)}</div>'


def _strip_html() -> str:
    toks = CUR.get("tokens")
    if not toks:
        return ""
    sel = set(CUR.get("idx") or [])
    nrm = CUR["H"].norm(dim=-1).tolist()
    scan = CUR.get("scan") or {}
    hover = [f"pos {i} · {t!r} · ‖h‖ {nrm[i]:.1f}" + (f" · {scan[i]!r}" if i in scan else "") for i, t in enumerate(toks)]
    vals = [0.85 if i in sel else 0.0 for i in range(len(toks))]
    title = (f"CONTEXT · {len(toks)} TOKENS · {CUR.get('source', '')} · LAYER {CUR.get('layer')} · "
             f"{len(sel)} READ POSITION{'S' if len(sel) != 1 else ''}")
    end = max(sel) if sel else None
    return tokens_html(toks, vals, hover=hover, vmax=1.0, selected=end, title=title, send_target=PICK_ID)


def _answers_html() -> str:
    rows = CUR.get("rows")
    scan = CUR.get("scan")
    if not rows and not scan:
        return empty_html("ORACLE ANSWERS", "Ask a question about the selected activations.")
    q = CUR.get("question", "")
    html = [f'<div class="nx-card"><h4>ORACLE · {_html.escape(q)}</h4>']
    if scan:
        toks = CUR.get("tokens") or []
        for i, a in sorted(scan.items()):
            chip = (f'<span class="nx-chip" data-nx-target="{PICK_ID}" data-nx-send=\'{{"kind":"pos","index":{i}}}\'>'
                    f'{i} {_html.escape(toks[i] if i < len(toks) else "")}</span>')
            html.append(f'<div class="nx-ctx">{chip} {_html.escape(a)}</div>')
    for j, a in enumerate(rows or []):
        html.append(f'<div class="nx-expl nx-pre{" nx-best" if j == 0 else ""}"><span class="nx-rank">{j + 1}</span>'
                    f'{_html.escape(a)}</div>')
    ctrl = CUR.get("control")
    if ctrl:
        html.append('<h4>RANDOM-DIRECTION CONTROL</h4>')
        for a in ctrl:
            html.append(f'<div class="nx-expl nx-pre"><span class="nx-rank">∅</span>{_html.escape(a)}</div>')
    html.append("</div>")
    return "".join(html)


def _export() -> str:
    orc = O.ORACLE_REG.oracle
    toks = CUR.get("tokens") or []
    b = ENGINE.current
    rec = {"kind": "activation-oracle", "time": time.strftime("%Y-%m-%d %H:%M:%S"),
           "oracle": orc.label if orc else "", "oracle_base": orc.base if orc else "",
           "source": CUR.get("source"), "bistro_model": getattr(b, "repo_id", "") if CUR.get("source") != SOURCES[0] else "",
           "bistro_steering": STEER.describe() if CUR.get("source") != SOURCES[0] else "",
           "layer": CUR.get("layer"), "text": CUR.get("text"), "chat_turn": bool(CUR.get("chat")),
           "positions": CUR.get("idx"), "tokens": [toks[i] for i in CUR.get("idx") or [] if i < len(toks)],
           "mode": CUR.get("mode"), "question": CUR.get("question"), "settings": CUR.get("settings"),
           "answers": CUR.get("rows") or [], "control": CUR.get("control") or [],
           "scan": [{"position": i, "token": toks[i] if i < len(toks) else "", "answer": a}
                    for i, a in sorted((CUR.get("scan") or {}).items())]}
    os.makedirs(AO_DIR, exist_ok=True)
    path = os.path.join(AO_DIR, f"oracle-{time.strftime('%Y%m%d-%H%M%S')}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=1)
    return path


def build_oracle_panel(token_box, bw, telem, default_text: str) -> SimpleNamespace:
    """Adds the Activation Oracle accordion; call inside the tab, after the main split."""
    first = next(iter(O.ORACLE_PRESETS))
    p0 = O.ORACLE_PRESETS[first]
    with gr.Accordion("Activation Oracle (Karvonen et al. 2025)", open=False):
        with split():
            with ctl():
                sub("oracle")
                preset = gr.Dropdown(list(O.ORACLE_PRESETS) + [O.ORACLE_CUSTOM], value=first, label="Oracle Preset")
                with gr.Row():
                    lora = gr.Textbox(label="Oracle LoRA Repo", value=p0["lora"], lines=1, scale=3)
                    base = gr.Textbox(label="Oracle Base Model", value=p0["base"], lines=1, scale=2)
                with gr.Row():
                    load_btn = gr.Button("Load Oracle", variant="primary")
                    unload_btn = gr.Button("Unload Oracle", variant="secondary")
                status = gr.Textbox(label="Oracle Status", value=_status(), lines=3, interactive=False,
                                    elem_classes=["nx-status"])
                sub("context")
                text = gr.Textbox(label="Context Text", value=default_text, lines=4)
                with gr.Row():
                    source = gr.Dropdown(SOURCES, value=SOURCES[0], label="Activation Source")
                    layer = gr.Dropdown([], value=None, allow_custom_value=True, label="Oracle Layer")
                chat = gr.Checkbox(value=True, label="Context as Chat Turn")
                with gr.Row():
                    mode = gr.Dropdown(POSITIONS, value=POSITIONS[0], label="Read Positions")
                    end = gr.Number(value=-4, precision=0, label="Window End")
                    size = gr.Slider(1, 20, value=10, step=1, label="Window Size")
                sub("question")
                question = gr.Dropdown(QUESTIONS, value=QUESTIONS[0], allow_custom_value=True, label="Oracle Question")
                with gr.Row():
                    k = gr.Slider(1, 8, value=1, step=1, label="Answers K")
                    temp = gr.Slider(0.0, 1.5, value=0.0, step=0.05, label="Oracle Temperature")
                with gr.Row():
                    n_tok = gr.Slider(8, 200, value=40, step=4, label="Answer Tokens")
                    seed = gr.Number(value=0, precision=0, label="Oracle Seed")
                control = gr.Checkbox(value=True, label="Random-Direction Control")
                with gr.Row():
                    tok_btn = gr.Button("Show Context Tokens", variant="secondary")
                    ask_btn = gr.Button("Ask Oracle", variant="primary")
            with out():
                overview = html_block(_overview_html())
                strip = html_block("")
                card = html_block(empty_html("ORACLE ANSWERS", "Ask a question about the selected activations."))
                file = gr.File(label="Oracle Record (.json)")
                pick = gr.Textbox(elem_id=PICK_ID, elem_classes=["nx-hidden"], show_label=False, container=False)

    def on_oracle_preset(label):
        if label not in O.ORACLE_PRESETS:
            return gr.update(value=""), gr.update(value="")
        p = O.ORACLE_PRESETS[label]
        return gr.update(value=p["lora"]), gr.update(value=p["base"])

    def _layer_update(orc):
        ch = [str(L) for L in orc.layers] or [str(orc.default_layer())]
        return gr.update(choices=ch, value=str(orc.default_layer()))

    @guard
    def on_load_oracle(lora_repo, base_repo, tok, btok):
        lora_repo = (lora_repo or "").strip()
        if not lora_repo:
            raise gr.Error("Give the oracle LoRA repo or local folder.")
        if O.ORACLE_REG.oracle is not None:
            O.ORACLE_REG.unload()
        CUR.clear()
        token = tok or btok or None
        o = [gr.update()] * 3

        def render(msg):
            return [_status(msg)] + o

        t0 = time.time()
        orc = yield from _pump(lambda pr: O.load_oracle(lora_repo, base_repo, token=token, dtype=FASTEST_CPU_DTYPE,
                                                         progress=pr), render)
        O.ORACLE_REG.oracle = orc
        log_space("ORACLE", f"loaded {orc.label} on {orc.base} · {orc.footprint_mb():.0f} MB · {time.time() - t0:.0f}s")
        yield [_status(f"loaded in {time.time() - t0:.0f} s"), _overview_html(), _layer_update(orc),
               _telem("Oracle loaded")]

    @guard
    def on_unload_oracle():
        msg = O.ORACLE_REG.unload()
        CUR.clear()
        return _status(msg), _overview_html(), "", _telem("Oracle unloaded")

    def _read(orc, src, txt, lay, ch, md, e, n):
        L = _layer(orc, lay)
        H, toks, _ = _context(orc, src, txt, L, bool(ch))
        CUR.update(text=txt, chat=bool(ch), source=src, layer=L, H=H, tokens=toks, mode=md,
                   idx=_positions(md, len(toks), e, n), rows=None, scan=None, control=None)
        return L

    @guard
    def on_oracle_tokens(src, txt, lay, ch, md, e, n):
        _read(_need(), src, txt, lay, ch, md, e, n)
        return _strip_html()

    @guard
    def on_oracle_pick(raw):
        try:
            d = json.loads(raw or "{}")
        except Exception:
            return gr.update(), gr.update()
        toks = CUR.get("tokens")
        if d.get("kind") != "pos" or not toks:
            return gr.update(), gr.update()
        i = max(0, min(int(d.get("index", 0)), len(toks) - 1))
        if CUR.get("mode") != "all tokens":
            n = len(CUR.get("idx") or [1]) if CUR.get("mode") != "single token" else 1
            CUR["idx"] = list(range(max(0, i - n + 1), i + 1))
        return _strip_html(), gr.update(value=i - len(toks))

    @guard
    def on_ask_oracle(src, txt, lay, ch, md, e, n, q, kk, t, nt, sd, ctrl):
        orc = _need()
        q = (q or "").strip()
        if not q:
            raise gr.Error("Give a question.")
        o = [gr.update()] * 3

        def render(msg):
            return [_status(msg)] + o

        def work(progress):
            progress("reading context activations …")
            L = _read(orc, src, txt, lay, ch, md, e, n)
            idx, H = CUR["idx"], CUR["H"]
            kw = dict(k=int(kk), temperature=float(t), max_new_tokens=int(nt), seed=int(sd) if sd is not None else 0)
            g = torch.Generator().manual_seed(int(sd) if sd is not None else 0)
            if md == "token scan":
                progress(f"asking about {len(idx)} single tokens at layer {L} …")
                V = H[idx].unsqueeze(1)
                if ctrl:
                    V = torch.cat([V, torch.randn(1, 1, H.shape[1], generator=g)])
                ans = orc.ask(V, L, q, **{**kw, "k": 1})
                CUR["scan"] = {i: a[0] for i, a in zip(idx, ans)}
                CUR["control"] = ans[-1] if ctrl else None
            else:
                progress(f"asking about {len(idx)} position(s) at layer {L} …")
                V = H[idx].unsqueeze(0)
                if ctrl:   # same shape and per-position norms do not matter: the hook re-scales every vector to ‖h‖
                    V = torch.cat([V, torch.randn(1, len(idx), H.shape[1], generator=g)])
                ans = orc.ask(V, L, q, **kw)
                CUR["rows"] = ans[0]
                CUR["control"] = ans[1] if ctrl else None
            CUR.update(question=q, settings={k_: v for k_, v in kw.items()})
            return L

        t0 = time.time()
        L = yield from _pump(work, render)
        log_space("ORACLE", f"{md} · {len(CUR['idx'])} pos · L{L} · {q[:60]!r} · {time.time() - t0:.1f}s")
        yield [_status(f"answered in {time.time() - t0:.1f} s"), _strip_html(), _answers_html(), _export()]

    preset.change(on_oracle_preset, preset, [lora, base], queue=False)
    load_btn.click(on_load_oracle, [lora, base, token_box, bw.hf_token], [status, overview, layer, telem])
    unload_btn.click(on_unload_oracle, [], [status, overview, strip, telem])
    ctx = [source, text, layer, chat, mode, end, size]
    tok_btn.click(on_oracle_tokens, ctx, strip)
    pick.change(on_oracle_pick, pick, [strip, end])
    ask_btn.click(on_ask_oracle, ctx + [question, k, temp, n_tok, seed, control], [status, strip, card, file])
    return SimpleNamespace(k=k, temp=temp, n_tok=n_tok, size=size, end=end, mode=mode, control=control, chat=chat)
