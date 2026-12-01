"""The local edition's frame: masthead, account icons with their popovers, the footer, and the CSS / JS for them.

Nothing here takes permanent room: sign-ins, keys and preferences open as popovers from icons in the masthead
(`data-pop` buttons toggle `#nx-pop-*` groups; a click outside or Esc closes them). The icons are a gr.HTML block that
the page script moves into the masthead's slot, so the server can redraw them after a sign-in."""
from __future__ import annotations

import platform
import webbrowser
from html import escape as _h
from types import SimpleNamespace

from ..lean import registry as gr

from bistro.ui import theme as T

from .. import HAS_MLX, IS_MAC, account, courses, headroom, macmon, paths
from .. import imports as IM

HINTS: dict = {}

# ------------------------------------------------------------------------------------------------ banner
_FACE_SVG = ("<defs><filter id='bsShadowR' x='-5%' y='-5%' width='115%' height='125%'>"
             "<feOffset dx='3' dy='3' in='SourceAlpha' result='o'/><feFlood flood-color='#c1272d'/>"
             "<feComposite in2='o' operator='in' result='s'/><feMerge><feMergeNode in='s'/>"
             "<feMergeNode in='SourceGraphic'/></feMerge></filter>"
             "<filter id='bsShadowO' x='-5%' y='-5%' width='115%' height='125%'>"
             "<feOffset dx='2.5' dy='3' in='SourceAlpha' result='o'/><feFlood flood-color='#6e1f1a'/>"
             "<feComposite in2='o' operator='in' result='s'/><feMerge><feMergeNode in='s'/>"
             "<feMergeNode in='SourceGraphic'/></feMerge></filter></defs>")


def banner() -> str:
    """SLM / BISTRO title: the Space banner's geometry, with drop shadows as SVG filters (CSS text-shadow on SVG text
    renders only in WebKit, doubled against the glyph stroke) and the fonts at their real weights (no faux bold).

    SLM is two layers on one tile grid: Nepos Initials Flowers (the floral letter) under Nepos Antiplex (the tile with
    the letter cut out), so the florals show only inside the letter. BISTRO is Kirimomi Swash, placed letter by letter
    so the letters' centres step evenly (plain tracking spaces its swash capitals unevenly): the T leans on the R and
    the R's leg kicks the O."""
    return f"""
    <div class="nx-wide-banner" aria-label="SLM BISTRO">
      <svg viewBox="0 0 690 96" preserveAspectRatio="xMinYMid meet" xmlns="http://www.w3.org/2000/svg">
        <defs>
          <linearGradient id="bsGilt" x1="0%" y1="0%" x2="100%" y2="0%">
            <stop offset="0%" stop-color="#c9a227"/><stop offset="55%" stop-color="#f0e7cd"/>
            <stop offset="100%" stop-color="#3ecfe0"/>
          </linearGradient>
          <linearGradient id="bsRed" x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stop-color="#ff6b5e"/><stop offset="45%" stop-color="#c1272d"/>
            <stop offset="100%" stop-color="#6e1f1a"/>
          </linearGradient>
        </defs>
        {_FACE_SVG}
        <polygon points="0,74 685,64 685,68 0,79" fill="url(#bsRed)" opacity="0.92"/>
        <polygon points="18,10 198,4 186,16 6,18" fill="#c1272d" opacity="0.85"/>
        <polygon points="232,8 670,12 662,15 226,13" fill="#c9a227" opacity="0.55"/>
        <path class="nx-flow-line" d="M 6,60 C 110,20 220,80 345,38 C 460,0 565,70 682,28"
              fill="none" stroke="url(#bsGilt)" stroke-width="2" opacity="0.6"/>
        <g filter="url(#bsShadowO)">
          <text x="33" y="60.5" font-family="'Nepos Initials','Vremena Grotesk',sans-serif" font-size="59.2"
                letter-spacing="3.4" fill="#c1272d">SLM</text>
          <text x="33" y="60.5" font-family="'Nepos Antiplex','Vremena Grotesk',sans-serif" font-size="59.2"
                letter-spacing="3.4" fill="#f0e7cd">SLM</text>
        </g>
        <rect x="216" y="8" width="7" height="62" transform="skewX(-15)" fill="#c9a227" opacity="0.9"/>
        <text x="248 294.8 327.6 363.0 395.8 442.7" y="61" font-family="'Kirimomi Swash','Murena',Georgia,serif"
              font-size="52.2" fill="#ebe0c6" filter="url(#bsShadowO)">BISTRO</text>
        <g class="nx-surreal-star" transform="translate(640, 36)">
          <path d="M -22,-6 C -10,-26 16,-22 22,2 C 12,-12 -8,-14 -22,-6 Z" fill="#f0a848" stroke="#c1272d" stroke-width="1.3"/>
          <polygon points="0,-18 4,-4 18,0 4,4 0,18 -4,4 -18,0 -4,-4" fill="#3ecfe0" stroke="#121315" stroke-width="1"/>
          <circle cx="0" cy="0" r="3.2" fill="#f0e7cd"/><circle cx="-26" cy="12" r="2.8" fill="#c9a227"/>
          <circle cx="24" cy="-14" r="2.8" fill="#ff6b5e"/>
          <line x1="-26" y1="12" x2="0" y2="0" stroke="#c9a227" stroke-width="1.1"/>
          <line x1="0" y1="0" x2="24" y2="-14" stroke="#3ecfe0" stroke-width="1.1"/>
        </g>
        <text x="17" y="92" font-family="'IBM Plex Mono',monospace" font-size="12.0" letter-spacing="2.1"
              fill="#d8b5a8">· SMALL · MODEL · INFERENCE &amp; FINE-TUNING · STUDIO ·</text>
      </svg>
    </div>"""


def masthead() -> str:
    gpu = "MPS" if IS_MAC else "CPU"
    chip = macmon.CHIP if IS_MAC else (platform.processor() or platform.machine())
    return (
        '<div class="nx-mast nx-mast-local"><div class="nx-wedge"></div>'
        f'<div class="nx-brand-cluster">{T._phenakistoscope_inline_svg()}{banner()}</div>'
        '<div class="nx-tag">'
        '<span class="nx-voyage">Foretaste <b>Worlds of Cyber-Communist Ease</b> via <b>Free &amp; Open Models</b>!</span>'
        '<div id="nx-icon-slot" class="nx-icon-slot"></div>'
        '</div></div>'
    )


def footer() -> str:
    return ('<div class="nx-foot nx-foot-local">by <a href="https://huggingface.co/AlekseyCalvin" target="_blank" '
            'rel="noopener">A.C.T.</a> · <a href="mailto:alekseycalvin@gmail.com">alekseycalvin@gmail.com</a></div>')


# ------------------------------------------------------------------------------------------------ icons
_HF_ON = ("<svg viewBox='0 0 32 32' aria-hidden='true'><circle cx='16' cy='15' r='12.5' fill='#FFD21E'/>"
          "<ellipse cx='11.4' cy='12.4' rx='1.8' ry='2.2' fill='#3a2a10'/><ellipse cx='20.6' cy='12.4' rx='1.8' ry='2.2' fill='#3a2a10'/>"
          "<path d='M9.6 17.4c1.5 3.5 3.9 5 6.4 5s4.9-1.5 6.4-5z' fill='#3a2a10'/>"
          "<path d='M13 20.6c1-.9 2-.9 3-.9s2 0 3 .9c-.9.9-1.9 1.3-3 1.3s-2.1-.4-3-1.3z' fill='#f2516b'/>"
          "<ellipse cx='6.6' cy='22.6' rx='3.4' ry='2.6' fill='#FF9D0B' transform='rotate(-30 6.6 22.6)'/>"
          "<ellipse cx='25.4' cy='22.6' rx='3.4' ry='2.6' fill='#FF9D0B' transform='rotate(30 25.4 22.6)'/></svg>")
_HF_OFF = ("<svg viewBox='0 0 32 32' aria-hidden='true'><circle cx='16' cy='15' r='12.5' fill='#5b5c61'/>"
           "<ellipse cx='11.4' cy='12.6' rx='1.7' ry='2' fill='#26272b'/><ellipse cx='20.6' cy='12.6' rx='1.7' ry='2' fill='#26272b'/>"
           "<path d='M10.6 21.6c1.4-2.4 3.3-3.4 5.4-3.4s4 1 5.4 3.4' stroke='#26272b' stroke-width='2' fill='none' "
           "stroke-linecap='round'/></svg>")
_OR = ("<svg viewBox='0 0 512 512' aria-hidden='true' fill='currentColor' stroke='currentColor'>"
       "<path d='M3 248.945C18 248.945 76 236 106 219C136 202 136 202 198 158C276.497 102.293 332 120.945 423 120.945' "
       "stroke-width='90' fill='none'/><path d='M511 121.5L357.25 210.268L357.25 32.7324L511 121.5Z'/>"
       "<path d='M0 249C15 249 73 261.945 103 278.945C133 295.945 133 295.945 195 339.945C273.497 395.652 329 377 420 377' "
       "stroke-width='90' fill='none'/><path d='M508 376.445L354.25 287.678L354.25 465.213L508 376.445Z'/></svg>")
_KEY = ("<svg viewBox='0 0 24 24' aria-hidden='true' fill='none' stroke='currentColor' stroke-width='1.8' "
        "stroke-linecap='round' stroke-linejoin='round'><circle cx='7.5' cy='15.5' r='4'/>"
        "<path d='M10.4 12.6 20 3m-3.5 3.5 2.5 2.5M14 9l2 2'/></svg>")
_GEAR = ("<svg viewBox='0 0 24 24' aria-hidden='true' fill='none' stroke='currentColor' stroke-width='1.7' "
         "stroke-linecap='round' stroke-linejoin='round'><circle cx='12' cy='12' r='3.2'/>"
         "<path d='M19.4 15a1.7 1.7 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-1.8-.3 1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.1a1.7 1.7 0 0 0-1.1-1.5 1.7 1.7 0 0 0-1.8.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.7 1.7 0 0 0 .3-1.8 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1a1.7 1.7 0 0 0 1.5-1.1 1.7 1.7 0 0 0-.3-1.8l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.8.3H9a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 1 1.5 1.7 1.7 0 0 0 1.8-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.8V9a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1z'/></svg>")


def _hf_line() -> tuple[bool, str]:
    s = account.refresh_status()
    if s.get("user"):
        role = {"write": "read + write", "read": "read only", "fineGrained": "fine-grained"}.get(s.get("role"), s.get("role") or "")
        return True, f"{s['user']} · {role} · {s['source']}"
    return False, f"signed out{' · ' + s['error'] if s.get('error') else ''} · public repos still load"


def _or_line() -> tuple[bool, str]:
    if not account.has_key("openrouter"):
        return False, "not connected"
    s = account.openrouter_status()
    if s.get("error") or not s.get("ok"):
        err = s.get("error") or "verification failed"
        return False, f"key could not be verified ({err[:60]})"
    use = f" · used ${float(s['usage'] or 0):.2f}" if s.get("usage") is not None else ""
    lim = f" of ${float(s['limit']):.2f}" if s.get("limit") else ""
    line = f"{s.get('label') or 'key'}{use}{lim}"
    try:
        from .. import openrouter_free
        payload = openrouter_free.status_payload()
        quota = openrouter_free.quota_text(payload)
        if quota:
            line += " · " + quota
    except Exception:
        pass
    return True, line


def icons_html() -> str:
    hf_ok, hf_tip = _hf_line()
    or_ok, or_tip = _or_line()
    n_keys = sum(account.has_key(k) for k in ("openai", "anthropic"))
    btn = ('<button type="button" class="nx-ico{cls}" data-pop="{pop}"{extra} data-tip="{tip}" aria-label="{tip}">'
           '<span class="nx-ico-g">{svg}</span><span class="nx-ico-t">{txt}</span></button>')
    return ('<div class="nx-ico-row">'
            + btn.format(cls=" on" if hf_ok else "", pop="hf", extra="", svg=_HF_ON if hf_ok else _HF_OFF,
                         txt="Signed In" if hf_ok else "Signed Out", tip=_h("Hugging Face · " + hf_tip))
            + btn.format(cls=" on" if or_ok else "", pop="or", extra=f' data-or-valid="{"1" if or_ok else "0"}"',
                         svg=_OR, txt="Signed In" if or_ok else "Signed Out", tip=_h("OpenRouter · " + or_tip))
            + btn.format(cls=" on" if n_keys else "", pop="keys", extra="", svg=_KEY, txt=f"Keys {n_keys}" if n_keys else "Keys",
                         tip=_h("OpenAI · Anthropic · Ollama endpoints for remote chat"))
            + btn.format(cls=" nx-ico-gear", pop="prefs", extra="", svg=_GEAR, txt="",
                         tip="view preferences · open MANAGER")
            + '</div>')


def _hf_md() -> str:
    ok, line = _hf_line()
    s = account.STATE
    orgs = f"  \norgs: {', '.join(s['orgs'])}" if ok and s.get("orgs") else ""
    return (f"**{'Signed in as ' + s['user'] if ok else 'Not signed in'}**  \n{line}{orgs}")


def _or_md() -> str:
    ok, line = _or_line()
    if ok:
        return f"**Connected** · {line}"
    if account.has_key("openrouter"):
        return f"**Key not verified** · {line}"
    return "**Not connected** · Paste a key below, or use Sign In with OpenRouter."


def _keys_md() -> str:
    rows = [("OpenAI", account.has_key("openai")), ("Anthropic", account.has_key("anthropic"))]
    host = paths.os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434"
    return " · ".join(f"{n} {'✓' if ok else '—'}" for n, ok in rows) + f" · Ollama {host}"


# ------------------------------------------------------------------------------------------------ popovers
def build(demo: gr.Blocks, bw=None, menus: list | None = None) -> SimpleNamespace:
    from ..dual import LOAD_MODES
    W = SimpleNamespace()
    W.icons = gr.HTML(icons_html(), elem_id="nx-acct", padding=False)
    with gr.Group(elem_id="nx-pop-hf", elem_classes=["nx-pop"]):
        gr.HTML('<div class="nx-pop-h">Hugging Face</div>', padding=False)
        W.hf_md = gr.Markdown(elem_classes=["nx-pop-md"])
        with gr.Row():
            W.hf_go = gr.Button("Sign In with Browser", variant="primary", size="sm")
            W.hf_out = gr.Button("Sign Out", size="sm")
        W.hf_tok = gr.Textbox(show_label=False, type="password", placeholder="or paste an access token (hf_…) and press ⏎",
                              container=False)
        with gr.Accordion("browser sign-in app", open=False, elem_classes=["nx-pop-acc"]):
            W.cid = gr.Textbox(label="OAuth Client ID", value=account.client_id(), container=False, show_label=False,
                               placeholder="client ID of an app at huggingface.co/settings/applications/new",
                               info=f"its redirect URI: {account.redirect_uri()}")
    with gr.Group(elem_id="nx-pop-or", elem_classes=["nx-pop"]):
        gr.HTML('<div class="nx-pop-h">OpenRouter</div>', padding=False)
        W.or_md = gr.Markdown(elem_classes=["nx-pop-md"])
        with gr.Row():
            W.or_go = gr.Button("Sign In with OpenRouter", variant="primary", size="sm")
            W.or_out = gr.Button("Sign Out", size="sm")
        W.or_tok = gr.Textbox(show_label=False, type="password", placeholder="or paste a key (sk-or-…) and press ⏎",
                              container=False)
    with gr.Group(elem_id="nx-pop-keys", elem_classes=["nx-pop"]):
        gr.HTML('<div class="nx-pop-h">Remote endpoints</div>', padding=False)
        W.keys_md = gr.Markdown(elem_classes=["nx-pop-md"])
        W.oa_key = gr.Textbox(show_label=False, type="password", placeholder="OpenAI key (sk-…) ⏎ · blank ⏎ removes it",
                              container=False)
        W.an_key = gr.Textbox(show_label=False, type="password", placeholder="Anthropic key (sk-ant-…) ⏎ · blank ⏎ removes it",
                              container=False)
        W.ol_host = gr.Textbox(show_label=False, placeholder="Ollama host (default http://127.0.0.1:11434) ⏎",
                               container=False)
        gr.HTML('<div class="nx-pop-note">Chat with them in ◉ BISTRO: Custom Repo <code>openrouter:vendor/model</code>, '
                '<code>openai:model</code>, <code>anthropic:model</code> or <code>ollama:model</code>.</div>', padding=False)
    with gr.Group(elem_id="nx-pop-prefs", elem_classes=["nx-pop", "nx-pop-wide"]):
        gr.HTML('<div class="nx-pop-h">Preferences</div>'
                '<div class="nx-pop-sec">view</div>'
                '<label class="nx-fs">text size <input type="range" min="0.8" max="1.45" step="0.05" value="1" '
                'aria-label="text size"></label>'
                '<div class="nx-adv"><span class="nx-hint" data-nxk="Tuning Advisor">advisor</span>'
                '<span class="nx-adv-seg" role="group" aria-label="tuning advisor">'
                '<button type="button" data-m="off" aria-pressed="false">off</button>'
                '<button type="button" data-m="advise" aria-pressed="true">advise</button>'
                '<button type="button" data-m="auto" aria-pressed="false">auto</button></span></div>'
                '<div class="nx-seg-row"><span>motion</span><span class="nx-seg" data-pref="still">'
                '<button type="button" data-v="0">on</button><button type="button" data-v="1">still</button></span>'
                '<span>density</span><span class="nx-seg" data-pref="compact">'
                '<button type="button" data-v="0">roomy</button><button type="button" data-v="1">compact</button></span>'
                '</div><div class="nx-pop-sec">models</div>', padding=False)
        with gr.Row(elem_classes=["nx-pop-row"]):
            W.mode = gr.Dropdown(LOAD_MODES, value=_default_mode(), label="default backend", scale=3,
                                 elem_classes=["nx-pop-dd"])
            W.fit = gr.Radio(headroom.MODES, value=headroom.mode(), label="model larger than memory", scale=2)
        W.offline = gr.Checkbox(value=bool(paths.settings().get("offline")),
                                label="Hub offline · load only what is already on this computer")
        W.lib_md = gr.Markdown(elem_classes=["nx-pop-md"])
        with gr.Row(elem_classes=["nx-pop-row"]):
            W.lib_find = gr.Button("Find Models on This Computer", size="sm")
            W.lib_add = gr.Button("Add Model Folder…", size="sm")
        with gr.Row(elem_classes=["nx-pop-row", "nx-pop-end"]):
            W.lib_pick = gr.Dropdown([], multiselect=True, label="remove from the menu · the files stay", scale=4,
                                     elem_classes=["nx-pop-dd"])
            W.lib_del = gr.Button("Forget", size="sm", scale=1, min_width=70)
        gr.HTML('<div class="nx-pop-sec">history</div>', padding=False)
        with gr.Row(elem_classes=["nx-pop-row"]):
            W.rec = gr.Checkbox(value=courses.recording_on(), label="record courses · on this computer only")
            W.pause = gr.Checkbox(value=False, label="pause in this window")
        gr.HTML('<div class="nx-pop-sec">app</div>', padding=False)
        with gr.Row(elem_classes=["nx-pop-row"]):
            W.free = gr.Button("Free Memory", size="sm")
            W.open_root = gr.Button("Open Data Folder", size="sm")
            W.restart = gr.Button("Restart", size="sm", variant="stop")
        W.app_md = gr.Markdown(elem_classes=["nx-pop-md"])
        gr.HTML('<button type="button" class="nx-pop-link" data-goto="PREFS">folders · compute · runtimes · libraries →'
                '</button>', padding=False)
    W.poll = gr.Timer(2.0, active=False)

    def _all():
        return icons_html(), _hf_md(), _or_md(), _keys_md()

    outs = [W.icons, W.hf_md, W.or_md, W.keys_md]

    def hf_token(tok):
        try:
            account.sign_in_token(tok)
        except ValueError as e:
            raise gr.Error(str(e)) from None
        return (*_all(), "")

    def hf_browser(cid):
        if (cid or "").strip():
            paths.save_settings(hf_oauth_client_id=cid.strip())
        try:
            webbrowser.open(account.oauth_start())
        except ValueError as e:
            raise gr.Error(str(e)) from None
        gr.Info("Finish signing in in your browser.")
        return gr.Timer(active=True)

    def or_browser():
        try:
            webbrowser.open(account.openrouter_start())
        except ValueError as e:
            raise gr.Error(str(e)) from None
        gr.Info("Finish connecting in your browser.")
        return gr.Timer(active=True)

    def poll():
        hf, orr = account.oauth_result(), account.openrouter_result()
        if hf is None and orr is None:
            return (*[gr.update()] * 4, gr.Timer(active=True))
        for r in (hf, orr):
            if r:
                gr.Warning(r)
        for f in (account.STATE.get("flow"), account.OR_STATE.get("flow")):
            if f and f.get("done"):
                f["done"] = False    # reported once
                f["error"] = None
        account.refresh_status(force=True)
        return (*_all(), gr.Timer(active=False))

    def or_key(k):
        account.set_key("openrouter", k)
        account.openrouter_status(force=True)
        return (*_all(), "")

    def key(name):
        def run(v):
            account.set_key(name, v)
            return (*_all(), "")
        return run

    W.hf_tok.submit(hf_token, W.hf_tok, [*outs, W.hf_tok], api_name=False)
    W.hf_go.click(hf_browser, W.cid, W.poll, api_name=False)
    W.hf_out.click(lambda: (account.sign_out(), _all())[1], None, outs, api_name=False)
    W.or_go.click(or_browser, None, W.poll, api_name=False)
    W.or_out.click(lambda: (account.set_key("openrouter", ""), _all())[1], None, outs, api_name=False)
    W.or_tok.submit(or_key, W.or_tok, [*outs, W.or_tok], api_name=False)
    W.oa_key.submit(key("openai"), W.oa_key, [*outs, W.oa_key], api_name=False)
    W.an_key.submit(key("anthropic"), W.an_key, [*outs, W.an_key], api_name=False)
    W.ol_host.submit(key("ollama_host"), W.ol_host, [*outs, W.ol_host], api_name=False)
    W.poll.tick(poll, None, [*outs, W.poll], api_name=False)
    demo.load(_all, None, outs, api_name=False)
    _wire_prefs(demo, W, bw, menus)
    return W



# ------------------------------------------------------------------------------------------------ gear
def _default_mode() -> str:
    from ..dual import DEFAULT_MODE, LOAD_MODES
    m = paths.settings().get("default_load_mode")
    return m if m in LOAD_MODES else DEFAULT_MODE


def _lib_md() -> str:
    lib = IM.library()
    n = {k: sum(e.get("kind") == k for e in lib) for k in ("model", "gguf", "adapter", "weights")}
    if not lib:
        return ("**No local models in the menu yet.** Find reads Hugging Face caches, LM Studio, Ollama, Jan, GPT4All "
                "and llama.cpp folders; the 📁 in any model field picks one.")
    parts = [f"{v} {k}{'s' if v != 1 else ''}" for k, v in n.items() if v]
    fs = IM.model_folders()
    return (f"**{len(lib)} local models in the menu** · " + " · ".join(parts)
            + (f"  \nfolders: {', '.join(fs)}" if fs else ""))


def _lib_choices():
    return [(IM.label(e), e["path"]) for e in IM.library()]


def _wire_prefs(demo: gr.Blocks, W, bw, menus):
    from . import pickers as PK
    menus = menus or []

    def lib_refresh(note=""):
        ch = PK.sync_menu()
        return (_lib_md() + (f"  \n{note}" if note else ""), gr.update(choices=_lib_choices(), value=[]),
                *[gr.update(choices=ch) for _ in menus])

    lib_outs = [W.lib_md, W.lib_pick, *menus]

    def find():
        n, places = IM.scan()
        return lib_refresh(f"read {', '.join(places) or 'nothing'} · {n} new")

    def add_folder():
        p = IM.pick("folder", "Choose a folder of models")
        if not p:
            return lib_refresh()
        IM.add_model_folder(p)
        return find()

    def forget(sel):
        n = IM.forget(sel or [])
        return lib_refresh(f"{n} removed from the menu")

    def set_mode(m):
        paths.save_settings(default_load_mode=m)
        if bw is not None:
            bw.load_mode.value = m
            bw.load_mode.constructor_args["value"] = m
        return gr.update(value=m) if bw is not None else gr.update()

    def free():
        from ..dual import DUAL
        msg = DUAL.unload_all()
        DUAL.remote = None
        import gc
        gc.collect()
        return f"released · {msg or 'nothing was loaded'}"

    def open_root():
        import subprocess
        subprocess.Popen(["open", str(paths.ROOT)])
        return f"opened {paths.ROOT}"

    def restart():
        from .. import updater
        updater.restart()

    W.lib_find.click(find, None, lib_outs, api_name=False)
    W.lib_add.click(add_folder, None, lib_outs, api_name=False, concurrency_id="nx-pick", concurrency_limit=1)
    W.lib_del.click(forget, W.lib_pick, lib_outs, api_name=False)
    W.mode.input(set_mode, W.mode, bw.load_mode if bw is not None else [], api_name=False)
    W.offline.input(lambda v: (paths.save_settings(offline=bool(v)), IM.set_offline(bool(v)))[1], W.offline, None,
                    api_name=False)
    W.fit.input(lambda v: paths.save_settings(preflight=v) and None, W.fit, None, api_name=False)
    W.rec.input(lambda v: paths.save_settings(record_courses=bool(v)) and None, W.rec, None, api_name=False)
    W.pause.input(lambda v: courses.pause(courses.current_session(), bool(v)), W.pause, None, api_name=False)
    W.free.click(free, None, W.app_md, api_name=False)
    W.open_root.click(open_root, None, W.app_md, api_name=False)
    W.restart.click(restart, None, None, api_name=False)
    demo.load(lambda: (_lib_md(), gr.update(choices=_lib_choices(), value=[])), None, [W.lib_md, W.lib_pick],
              api_name=False)
    for fn in (find, add_folder, forget, set_mode, free, open_root):
        fn._nx_course = True

# ------------------------------------------------------------------------------------------------ CSS / JS
CSS = """
/* ── local edition frame ── */
footer, .gradio-container > footer, div.footer { display: none !important; }
.nx-mast-local { flex-wrap: nowrap; }
.nx-mast-local .nx-wide-banner { height: 80px; max-width: 760px; }
.nx-mast-local .nx-tag { flex: 0 1 auto; display: flex; flex-direction: column; align-items: flex-end; gap: .45rem; }
.nx-mast-local .nx-voyage { white-space: nowrap; }
@media (max-width: 1100px) { .nx-mast-local { flex-wrap: wrap; } .nx-mast-local .nx-voyage { white-space: normal; } }
.nx-icon-slot { min-height: 46px; display: flex; justify-content: flex-end; }
#nx-acct { background: transparent !important; border: 0 !important; padding: 0 !important; margin: 0 !important;
  min-height: 0 !important; box-shadow: none !important; }
.nx-ico-row { display: flex; gap: .35rem; align-items: flex-end; }
.nx-ico { all: unset; cursor: pointer; position: relative; display: inline-flex; flex-direction: column; align-items: center;
  gap: 2px; padding: 3px 6px 2px; border: 1px solid transparent; color: #6f7076; font-family: var(--nx-mono);
  font-size: .64rem; letter-spacing: .04em; line-height: 1.1; }
.nx-ico:hover, .nx-ico:focus-visible { border-color: var(--nx-line); color: var(--nx-ink-soft); background: rgba(255,255,255,.03); }
.nx-ico.on { color: var(--nx-ink); }
.nx-ico-g { width: 26px; height: 26px; display: block; }
.nx-ico-g svg { width: 100%; height: 100%; display: block; }
.nx-ico.on .nx-ico-t { color: var(--nx-viridian); }
.nx-ico-gear .nx-ico-g { width: 24px; height: 24px; margin: 1px 0; }
.nx-ico-gear .nx-ico-t { display: none; }
.nx-ico-gear { align-self: flex-start; }
#nx-acct, #nx-acct > *, #nx-acct .prose, .nx-icon-slot, .nx-mast-local .nx-tag { overflow: visible !important; }
#nx-tipbox { position: fixed; z-index: 2000; display: none; max-width: min(420px, 90vw); background: #0d0e10;
  border: 1px solid var(--nx-gilt-dim); color: var(--nx-ink); padding: 4px 8px; font-family: var(--nx-mono);
  font-size: .72rem; line-height: 1.35; box-shadow: 0 8px 22px rgba(0,0,0,.5); pointer-events: none; }
.nx-pop { position: fixed !important; z-index: 1000; width: min(400px, 92vw) !important; display: none !important;
  padding: 12px 14px 12px !important; gap: 8px !important; background: #141518 !important;
  border: 1px solid var(--nx-gilt-dim) !important; border-top: 3px solid var(--nx-vermilion) !important;
  border-radius: 0 !important; box-shadow: 0 18px 46px rgba(0,0,0,.6) !important; }
.nx-pop[data-open="1"] { display: flex !important; flex-direction: column; }
.nx-pop > * { background: transparent !important; border: 0 !important; }
.nx-pop-h { font-family: var(--nx-bars); font-size: 1.15rem; letter-spacing: .12em; color: var(--nx-gilt); }
.nx-pop-md, .nx-pop-md p { font-family: var(--nx-mono) !important; font-size: .78rem !important; color: var(--nx-ink-soft); }
.nx-pop-note { font-family: var(--nx-mono); font-size: .7rem; color: var(--nx-sepia); line-height: 1.45; }
.nx-pop-note code { color: var(--nx-teal); background: transparent; }
.nx-pop input[type=password], .nx-pop input[type=text], .nx-pop textarea { font-family: var(--nx-mono) !important;
  font-size: .8rem !important; }
.nx-pop .nx-fs, .nx-pop .nx-adv { display: flex; margin: .5rem 0 0; }
.nx-pop-link { all: unset; cursor: pointer; margin-top: .7rem; font-family: var(--nx-mono); font-size: .74rem;
  color: var(--nx-teal); border-bottom: 1px dotted var(--nx-teal); align-self: flex-start; }
.nx-pop-acc { padding: 0 !important; }
.nx-pop-wide { width: min(470px, 94vw) !important; max-height: calc(100vh - 120px); overflow-y: auto !important;
  scrollbar-width: thin; scrollbar-color: #3a3b40 transparent; }
.nx-pop-sec { font-family: var(--nx-bars); font-size: .86rem; letter-spacing: .16em; color: var(--nx-sepia);
  text-transform: uppercase; border-bottom: 1px solid #2a2b30; margin: .7rem 0 .25rem; padding-bottom: 2px; }
.nx-pop-sec:first-of-type { margin-top: .2rem; }
.nx-pop-row { gap: 8px !important; align-items: center !important; flex-wrap: wrap !important; }
.nx-pop-row > * { min-width: 0 !important; }
.nx-pop-end { align-items: flex-end !important; }
.nx-pop .block, .nx-pop .form, .nx-pop .wrap { overflow: visible !important; }
.nx-pop .block { padding: 2px 0 !important; background: transparent !important; border: 0 !important;
  box-shadow: none !important; }
.nx-pop .form { background: transparent !important; border: 0 !important; gap: 6px !important; }
.nx-pop [data-testid="block-info"], .nx-pop .block-title, .nx-pop label > span { font-family: var(--nx-mono) !important;
  font-size: .72rem !important; letter-spacing: .02em !important; text-transform: none !important;
  color: var(--nx-sepia) !important; font-weight: 400 !important; }
.nx-pop input[type=checkbox] + span, .nx-pop label.checkbox-container span { color: var(--nx-ink-soft) !important; }
.nx-pop button.sm, .nx-pop .nx-pop-row button { font-family: var(--nx-mono) !important; font-size: .74rem !important;
  letter-spacing: .02em !important; text-transform: none !important; white-space: nowrap !important;
  padding: 5px 10px !important; min-height: 0 !important; border-radius: 0 !important; font-weight: 400 !important; }
.nx-pop fieldset .wrap label { padding: 3px 8px !important; }
.nx-pop label, .nx-pop .info { font-family: var(--nx-mono) !important; font-size: .74rem !important; }
.nx-pop .nx-pop-dd input { font-family: var(--nx-mono) !important; font-size: .78rem !important; }
.nx-seg-row { display: flex; align-items: center; gap: .5rem; margin-top: .5rem; font-family: var(--nx-mono);
  font-size: .74rem; color: var(--nx-ink-soft); flex-wrap: wrap; }
.nx-seg { display: inline-flex; border: 1px solid var(--nx-line); margin-right: .6rem; }
.nx-seg button { all: unset; cursor: pointer; padding: 2px 8px; color: var(--nx-sepia); font-size: .72rem; }
.nx-seg button[aria-pressed="true"] { background: var(--nx-gilt-dim); color: var(--nx-ink); }
html.nx-still *, html.nx-still *::before, html.nx-still *::after { animation: none !important; transition: none !important; }
html.nx-compact .block, html.nx-compact .form { padding: 6px 8px !important; }
html.nx-compact .gap, html.nx-compact .gr-group { gap: 6px !important; }
html.nx-compact .nx-split > * { gap: 8px !important; }

/* tabs: every tab visible, wrapping instead of an overflow menu */
.tab-wrapper { height: auto !important; padding-bottom: 0 !important; }
.tab-container { flex-wrap: wrap !important; height: auto !important; overflow: visible !important; row-gap: 2px; }
.tab-container .overflow-menu, .tab-wrapper .overflow-menu { display: none !important; }
.tab-nav button, button[role="tab"] { font-size: clamp(.86rem, .98vw, 1.02rem) !important; padding: .42rem .8rem !important;
  letter-spacing: .07em; }

/* course · template strip */
.nx-course { gap: 6px !important; align-items: center !important; padding: 5px 8px !important; margin: 2px 0 8px !important;
  background: #141518 !important; border: 1px solid #2c2d32 !important; border-left: 3px solid var(--nx-gilt) !important;
  flex-wrap: nowrap !important; }
.nx-course > .block, .nx-course .form { background: transparent !important; border: 0 !important; box-shadow: none !important; }
.nx-cb-labw { flex: 0 0 auto !important; min-width: 0 !important; width: auto !important; overflow: visible !important;
  padding: 0 !important; }
.nx-cb-lab { font-family: var(--nx-bars); font-size: 1rem; letter-spacing: .14em; color: var(--nx-gilt); text-transform: uppercase;
  padding: 0 2px 0 4px; white-space: nowrap; }
.nx-course .nx-cb-lab:not(:first-child) { margin-left: 10px; }
.nx-course input { font-family: var(--nx-mono) !important; font-size: .8rem !important; }
.nx-course .wrap { min-height: 30px !important; }
.nx-cb-btn, .nx-course .nx-cb-btn { flex: 0 0 30px !important; width: 30px !important; min-width: 30px !important; height: 30px !important;
  padding: 0 !important; font-family: var(--nx-mono) !important; font-size: 1rem !important; line-height: 1 !important;
  border-radius: 0 !important; border: 1px solid var(--nx-line) !important; background: #1b1c20 !important;
  color: var(--nx-ink-soft) !important; box-shadow: none !important; }
.nx-cb-btn:hover { color: var(--nx-ink) !important; border-color: var(--nx-gilt-dim) !important; }
.nx-cb-del:hover, .nx-cb-tdel:hover { color: #ff8a80 !important; border-color: var(--nx-vermilion) !important; }
.nx-cb-dl { position: absolute !important; width: 1px !important; height: 1px !important; overflow: hidden !important;
  opacity: 0 !important; pointer-events: none; }

/* no cut-off labels in dropdowns */
.nx-ctl .wrap-inner input, .nx-ctl input.border-none { text-overflow: clip !important; }
.nx-ctl .secondary-wrap { min-width: 0; }

/* one-line text boxes: one scrolling line, no scrollbar stub, no wrap over the next label */
textarea[rows="1"] { white-space: pre !important; overflow-x: auto !important; overflow-y: hidden !important;
  scrollbar-width: none; resize: none !important; }
textarea[rows="1"]::-webkit-scrollbar { display: none; }

/* footer */
.nx-foot-local { font-family: var(--nx-mono) !important; font-style: normal !important; font-size: .74rem !important;
  letter-spacing: .04em; opacity: .8; margin: .9rem 0 .6rem !important; }

/* PREFS tables */
.nx-kv, .prose table.nx-kv { width: 100%; border-collapse: collapse; font-family: var(--nx-mono); font-size: .8rem;
  border: 0 !important; margin: 0 !important; }
.nx-kv td, .prose .nx-kv td { padding: 6px 10px 6px 0 !important; vertical-align: top; border: 0 !important;
  border-bottom: 1px solid #2a2b30 !important; background: transparent !important; }
.nx-kv tr:last-child td { border-bottom: 0; }
.nx-kv td:first-child { color: var(--nx-gilt); white-space: nowrap; width: 1%; font-weight: 600; }
.nx-kv .nx-dim { color: var(--nx-sepia); font-size: .74rem; }
"""

JS = r"""
(function () {
  function slot() {
    var s = document.getElementById("nx-icon-slot"), a = document.getElementById("nx-acct");
    if (s && a && a.parentNode !== s) s.appendChild(a);
  }
  setInterval(slot, 400);
  function closeAll() { document.querySelectorAll(".nx-pop").forEach(function (p) { p.dataset.open = "0"; }); }
  function place(p, b) {
    var r = b.getBoundingClientRect();
    p.style.top = Math.round(r.bottom + 8) + "px";
    p.style.right = Math.max(8, Math.round(window.innerWidth - r.right)) + "px";
  }
  document.addEventListener("click", function (e) {
    var t = e.target;
    var b = t.closest && t.closest("[data-pop]");
    if (b) {
      var p = document.getElementById("nx-pop-" + b.dataset.pop);
      var open = p && p.dataset.open !== "1";
      closeAll();
      if (p && open) { place(p, b); p.dataset.open = "1"; }
      if (tip) tip.style.display = "none";
      e.preventDefault(); e.stopPropagation(); return;
    }
    var g = t.closest && t.closest("[data-goto]");
    if (g) {
      closeAll();
      document.querySelectorAll('button[role="tab"]').forEach(function (x) {
        if (x.textContent.indexOf(g.dataset.goto) >= 0) x.click();
      });
      return;
    }
    if (!(t.closest && (t.closest(".nx-pop") || t.closest(".options") || t.closest("ul[role=listbox]")))) closeAll();
  }, true);
  document.addEventListener("keydown", function (e) { if (e.key === "Escape") closeAll(); });
  setInterval(function () {   // Gradio's tab bar can register its last tab twice: show each label once
    var seen = {};
    document.querySelectorAll('.tab-container button[role="tab"]').forEach(function (b) {
      var k = b.textContent.trim();
      b.style.display = seen[k] ? "none" : "";
      seen[k] = 1;
    });
  }, 700);
  var tip = null;
  function tipFor(t) {
    if (!tip) { tip = document.createElement("div"); tip.id = "nx-tipbox"; document.body.appendChild(tip); }
    if (!t) { tip.style.display = "none"; return; }
    tip.textContent = t.getAttribute("data-tip");
    tip.style.display = "block";
    var r = t.getBoundingClientRect(), w = tip.offsetWidth, h = tip.offsetHeight;
    var left = Math.min(Math.max(8, r.right - w), window.innerWidth - w - 8);
    var top = r.bottom + 6 + h > window.innerHeight ? r.top - h - 6 : r.bottom + 6;
    tip.style.left = Math.round(left) + "px"; tip.style.top = Math.round(top) + "px";
  }
  document.addEventListener("mouseover", function (e) {
    var t = e.target.closest && e.target.closest("[data-tip]");
    var open = t && t.dataset.pop && (document.getElementById("nx-pop-" + t.dataset.pop) || {}).dataset;
    tipFor(t && !t.closest(".nx-pop[data-open='1']") && !(open && open.open === "1") ? t : null);
  });
  document.addEventListener("scroll", function () { tipFor(null); }, true);
  function pref(k, v) {
    document.documentElement.classList.toggle("nx-" + k, v === "1");
    document.querySelectorAll('.nx-seg[data-pref="' + k + '"] button').forEach(function (b) {
      b.setAttribute("aria-pressed", b.dataset.v === v ? "true" : "false");
    });
    try { localStorage.setItem("nx-" + k, v); } catch (x) {}
  }
  document.addEventListener("click", function (e) {
    var b = e.target.closest && e.target.closest(".nx-seg button");
    if (b) pref(b.parentNode.dataset.pref, b.dataset.v);
  });
  var pn = 0, pt = setInterval(function () {
    if (document.querySelector(".nx-seg") || ++pn > 60) {
      clearInterval(pt);
      ["still", "compact"].forEach(function (k) {
        var v = "0";
        try { v = localStorage.getItem("nx-" + k) || (k === "still" && matchMedia("(prefers-reduced-motion: reduce)").matches ? "1" : "0"); } catch (x) {}
        pref(k, v);
      });
    }
  }, 250);
  var TIPS = %TIPS%;
  setInterval(function () {
    Object.keys(TIPS).forEach(function (c) {
      document.querySelectorAll("." + c).forEach(function (el) {
        var b = el.tagName === "BUTTON" ? el : el.querySelector("button") || el;
        if (!b.title) b.title = TIPS[c];
      });
    });
  }, 1500);
})();
"""
