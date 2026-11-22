"""App styling, outward-projecting pastry-flower neural phenakistoscope,
horizontally wide animated 'SLM BISTRO' banner, and KaTeX hover-tooltip engine."""
import base64
import json
import os

import gradio as gr

from .common import term
from .glossary import DEFS, HINTS, slug
from .viz import MAP_CSS, MAP_JS

ASSETS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "assets"))
FONTS = os.path.join(ASSETS, "fonts")
LOGOS = os.path.join(ASSETS, "logos")


def _font_url(name: str) -> str:
    return f"/gradio_api/file={os.path.join(FONTS, name)}"


def _phenakistoscope_uri() -> str:
    svg_path = os.path.join(LOGOS, "phenakistoscope.svg")
    if os.path.exists(svg_path):
        with open(svg_path, "rb") as f:
            return "data:image/svg+xml;base64," + base64.b64encode(f.read()).decode()
    return ""


def theme() -> gr.themes.Base:
    t = gr.themes.Base(
        primary_hue=gr.themes.colors.red,
        secondary_hue=gr.themes.colors.cyan,
        neutral_hue=gr.themes.colors.zinc,
        font=[
            gr.themes.Font("Neueral"),
            gr.themes.GoogleFont("IBM Plex Mono"),
            gr.themes.Font("ui-monospace"),
            gr.themes.Font("monospace"),
        ],
        font_mono=[
            gr.themes.GoogleFont("IBM Plex Mono"),
            gr.themes.Font("ui-monospace"),
            gr.themes.Font("Menlo"),
            gr.themes.Font("monospace"),
        ],
        radius_size=gr.themes.sizes.radius_sm,
        spacing_size=gr.themes.sizes.spacing_md,
    )
    dark = dict(
        body_background_fill="#121315",
        body_background_fill_dark="#121315",
        body_text_color="#e9e6dd",
        body_text_color_dark="#e9e6dd",
        body_text_color_subdued="#94917f",
        body_text_color_subdued_dark="#94917f",
        background_fill_primary="#17181b",
        background_fill_primary_dark="#17181b",
        background_fill_secondary="#1b1c1f",
        background_fill_secondary_dark="#1b1c1f",
        block_background_fill="#17181b",
        block_background_fill_dark="#17181b",
        block_border_color="#36373c",
        block_border_color_dark="#36373c",
        block_label_background_fill="#1b1c1f",
        block_label_background_fill_dark="#1b1c1f",
        block_label_text_color="#94917f",
        block_label_text_color_dark="#94917f",
        block_title_text_color="#cac6ba",
        block_title_text_color_dark="#cac6ba",
        border_color_primary="#36373c",
        border_color_primary_dark="#36373c",
        border_color_accent="#c9a227",
        border_color_accent_dark="#c9a227",
        input_background_fill="#1b1c1f",
        input_background_fill_dark="#1b1c1f",
        input_border_color="#3c3d42",
        input_border_color_dark="#3c3d42",
        input_border_color_focus="#c9a227",
        input_border_color_focus_dark="#c9a227",
        panel_background_fill="#17181b",
        panel_background_fill_dark="#17181b",
        panel_border_color="#36373c",
        panel_border_color_dark="#36373c",
        color_accent="#ff6b5e",
        color_accent_soft="#2a1414",
        color_accent_soft_dark="#2a1414",
        slider_color="#3ecfe0",
        slider_color_dark="#3ecfe0",
        loader_color="#c9a227",
        loader_color_dark="#c9a227",
        checkbox_background_color="#1b1c1f",
        checkbox_background_color_dark="#1b1c1f",
        checkbox_background_color_selected="#3ecfe0",
        checkbox_background_color_selected_dark="#3ecfe0",
        checkbox_border_color="#3c3d42",
        checkbox_border_color_dark="#3c3d42",
        button_primary_background_fill="#c1272d",
        button_primary_background_fill_dark="#c1272d",
        button_primary_background_fill_hover="#e04a3a",
        button_primary_background_fill_hover_dark="#e04a3a",
        button_primary_text_color="#ebe0c6",
        button_primary_text_color_dark="#ebe0c6",
        button_primary_border_color="#c1272d",
        button_primary_border_color_dark="#c1272d",
        button_secondary_background_fill="transparent",
        button_secondary_background_fill_dark="transparent",
        button_secondary_background_fill_hover="rgba(201,162,39,.12)",
        button_secondary_background_fill_hover_dark="rgba(201,162,39,.12)",
        button_secondary_text_color="#c9a227",
        button_secondary_text_color_dark="#c9a227",
        button_secondary_border_color="#6e6236",
        button_secondary_border_color_dark="#6e6236",
        button_cancel_background_fill="transparent",
        button_cancel_background_fill_dark="transparent",
        button_cancel_text_color="#ff6b5e",
        button_cancel_text_color_dark="#ff6b5e",
        button_cancel_border_color="#7a3a33",
        button_cancel_border_color_dark="#7a3a33",
        table_even_background_fill="#17181b",
        table_even_background_fill_dark="#17181b",
        table_odd_background_fill="#1b1c1f",
        table_odd_background_fill_dark="#1b1c1f",
        table_border_color="#36373c",
        table_border_color_dark="#36373c",
        code_background_fill="#131013",
        code_background_fill_dark="#131013",
        shadow_drop="none",
        shadow_drop_lg="none",
        block_shadow="none",
        block_shadow_dark="none",
    )
    try:
        return t.set(**dark)
    except Exception:
        return t


def _head() -> str:
    tips = json.dumps(
        {"d": {slug(k): v for k, v in DEFS.items()}, "h": HINTS},
        ensure_ascii=False,
    ).replace("</", "<\\/")
    return (
        """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Cormorant+Garamond:ital,wght@0,600;1,600&family=IBM+Plex+Mono:wght@400;500;600;700&family=IBM+Plex+Sans:ital,wght@0,400;0,500;0,600;1,400&display=swap" rel="stylesheet">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<meta name="color-scheme" content="dark">
<script>
window.NX_TIPS = """
        + tips
        + """;
(function () {
  function setFs(v) {
    document.documentElement.style.setProperty("--nx-fs", v);
    var r = document.querySelector(".nx-fs input");
    if (r) r.value = v;
  }
  document.addEventListener("input", function (e) {
    if (e.target.matches && e.target.matches(".nx-fs input")) {
      setFs(e.target.value);
      try { localStorage.setItem("nx-fs", e.target.value); } catch (x) {}
    }
  }, true);
  var fs = null;
  try { fs = localStorage.getItem("nx-fs"); } catch (x) {}
  if (fs) {
    setFs(fs);
    var n = 0, t = setInterval(function () {
      if (document.querySelector(".nx-fs input") || ++n > 40) { setFs(fs); clearInterval(t); }
    }, 250);
  }

  // Tuning advisor: the masthead switch writes its mode into the hidden #nx-adv-mode box every tab's advisor reads
  function advBox() { return document.querySelector("#nx-adv-mode textarea, #nx-adv-mode input"); }
  function setAdv(m, quiet) {
    document.querySelectorAll(".nx-adv-seg button").forEach(function (b) {
      b.setAttribute("aria-pressed", b.dataset.m === m ? "true" : "false");
    });
    var box = advBox(), v = quiet ? m + "~quiet" : m;
    if (!box) return false;
    if (box.value !== v) {
      var set = Object.getOwnPropertyDescriptor(box.tagName === "TEXTAREA" ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype, "value").set;
      set.call(box, v);
      box.dispatchEvent(new Event("input", { bubbles: true }));
      box.dispatchEvent(new Event("change", { bubbles: true }));
    }
    return true;
  }
  document.addEventListener("click", function (e) {
    var t = e.target && e.target.closest ? e.target : null; if (!t) return;
    var b = t.closest(".nx-adv-seg button");
    if (b) { setAdv(b.dataset.m); try { localStorage.setItem("nx-adv", b.dataset.m); } catch (x) {} return; }
    var x = t.closest(".nx-adv-x");
    if (x) { var note = x.closest(".nx-advice"); if (note) note.classList.add("nx-gone"); }
  });
  var am = null;
  try { am = localStorage.getItem("nx-adv"); } catch (x) {}
  if (am && am !== "advise") {
    var an = 0, at = setInterval(function () {
      if ((document.querySelector(".nx-adv-seg") && setAdv(am, true)) || ++an > 80) clearInterval(at);
    }, 250);
  }

  // Hover tooltips (typeset with KaTeX for $...$ expressions)
  var TIPS = window.NX_TIPS, tip = null, cur = null;
  var TITLES = 'span[data-testid="block-info"], button.label-wrap > span:first-child, .nx-bar-title, .nx-subbar, span.label-text, label.float span, .header-row .label p, label[data-testid="block-label"], input[data-testid="checkbox"] + span';
  function mark() {
    document.querySelectorAll(TITLES).forEach(function (e) {
      var k = (e.textContent || "").trim();
      if (e.dataset.nxk === k) return;
      e.dataset.nxk = k;
      e.classList.toggle("nx-hint", !!TIPS.h[k]);
    });
  }
  var queued = false;
  new MutationObserver(function () {
    if (!queued) {
      queued = true;
      requestAnimationFrame(function () { queued = false; mark(); });
    }
  }).observe(document.documentElement, { childList: true, subtree: true, characterData: true });

  function esc(s) { return s.replace(/[&<>]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]; }); }
  function typeset(s) {
    return s.split(/(\\$[^$]+\\$)/).map(function (p) {
      if (p.length > 2 && p[0] === "$" && p[p.length - 1] === "$") {
        var m = p.slice(1, -1);
        try { if (window.katex) return window.katex.renderToString(m, { throwOnError: false }); } catch (x) {}
        return "<i>" + esc(m) + "</i>";
      }
      return esc(p);
    }).join("");
  }
  function textOf(el) {
    if (el.classList.contains("nx-def")) {
      var c = [].slice.call(el.classList).filter(function (x) { return x.indexOf("nxk-") === 0; })[0];
      return c ? TIPS.d[c.slice(4)] : "";
    }
    return TIPS.h[el.dataset.nxk] || "";
  }
  function show(el) {
    var s = textOf(el); if (!s) return;
    if (!tip) {
      tip = document.createElement("div");
      tip.className = "nx-tip";
      tip.setAttribute("role", "tooltip");
      document.body.appendChild(tip);
    }
    tip.innerHTML = typeset(s);
    tip.style.display = "block";
    cur = el;
    var r = el.getBoundingClientRect(), w = tip.offsetWidth, h = tip.offsetHeight;
    var x = Math.min(Math.max(8, r.left - 4), window.innerWidth - w - 8), y = r.bottom + 8;
    if (y + h > window.innerHeight - 8) y = Math.max(8, r.top - h - 8);
    tip.style.left = x + "px";
    tip.style.top = y + "px";
  }
  function hide() { if (tip) tip.style.display = "none"; cur = null; }
  function hintOf(t) { return t && t.closest ? t.closest(".nx-def, .nx-hint") : null; }
  document.addEventListener("mouseover", function (e) {
    var el = hintOf(e.target);
    if (el) { if (el !== cur) show(el); } else if (cur) hide();
  }, true);
  document.addEventListener("scroll", hide, true);
  document.addEventListener("touchstart", function (e) {
    var el = hintOf(e.target);
    if (el) { if (el === cur) hide(); else show(el); } else hide();
  }, { passive: true, capture: true });
})();
</script>
"""
    )


HEAD = _head() + "<script>" + MAP_JS + "</script>\n"


def css() -> str:
    F = _font_url
    sigil_uri = _phenakistoscope_uri()
    return f"""
@font-face {{ font-family: 'Vremena Grotesk'; src: url('{F("vremenagrotesk-webfont.woff")}') format('woff'); font-display: swap; }}
@font-face {{ font-family: 'Neueral'; src: url('{F("neueral-regular-webfont.woff2")}') format('woff2'); font-weight: 400; font-display: swap; }}
@font-face {{ font-family: 'Neueral'; src: url('{F("neueral-bold-webfont.woff2")}') format('woff2'); font-weight: 700; font-display: swap; }}
@font-face {{ font-family: 'Murena'; src: url('{F("MurenaRegular-webfont.woff2")}') format('woff2'); font-style: normal; font-display: swap; }}
@font-face {{ font-family: 'Murena'; src: url('{F("MurenaItalic-webfont.woff2")}') format('woff2'); font-style: italic; font-display: swap; }}
@font-face {{ font-family: 'Myra Caps'; src: url('{F("Myra_4F_Caps_Bold-webfont.woff2")}') format('woff2'); font-display: swap; }}
@font-face {{ font-family: 'Wicky Javick'; src: url('{F("wicky_javick_bold-webfont.woff2")}') format('woff2'); font-display: swap; }}
@font-face {{ font-family: 'Bebas Local'; src: url('{F("BebasNeue-Regular.ttf")}') format('truetype'); font-display: swap; }}

:root {{
  --nx-void:#121315; --nx-panel:#17181b; --nx-panel2:#1b1c1f; --nx-line:#36373c;
  --nx-ink:#e9e6dd; --nx-ink-soft:#cac6ba; --nx-sepia:#94917f; --nx-label:#ddd0b3; --nx-info:#ab9f84; --nx-note:#b7ae98;
  --nx-rubric:#ff6b5e; --nx-vermilion:#c1272d; --nx-oxblood:#6e1f1a; --nx-gilt:#c9a227; --nx-gilt-dim:#6e6236;
  --nx-teal:#3ecfe0; --nx-viridian:#3fd07f; --nx-helio:#b39df1; --nx-amber:#f0a848; --nx-bar:#131013; --nx-bar-ink:#ebe0c6;
  --nx-parch:#f0e7cd;
  --nx-bars:"Bebas Neue","Bebas Local","Arial Narrow",sans-serif;
  --nx-mono:"IBM Plex Mono",ui-monospace,Menlo,monospace;
  --nx-ui:"Neueral","Avenir Next",system-ui,sans-serif;
  --nx-caption:"Murena","Cormorant Garamond",Georgia,serif;
  --nx-brand:"Myra Caps","Vremena Grotesk","Neueral",sans-serif;
  --nx-text:"IBM Plex Sans",system-ui,-apple-system,"Segoe UI",sans-serif;
  --nx-fs: 1;
}}

body, gradio-app, .gradio-container {{
  background:
    radial-gradient(900px 480px at 88% -5%, rgba(193,39,45,.16), transparent 62%),
    radial-gradient(760px 540px at -8% 22%, rgba(93,63,142,.14), transparent 58%),
    radial-gradient(1100px 800px at 55% 118%, rgba(31,107,71,.12), transparent 60%),
    repeating-conic-gradient(from 0deg at 50% -40%, transparent 0deg 5.6deg, rgba(201,162,39,.022) 5.6deg 6deg),
    var(--nx-void) !important;
  color: var(--nx-ink);
}}

/* ── Full-width fluid container & zero-cutoff layout ─────────────────────────── */
.gradio-container, main.contain {{ max-width: none !important; width: 100% !important; font-family: var(--nx-ui); }}
.gradio-container {{ padding: 0 clamp(10px, 1.6vw, 28px) !important; --layout-gap: 10px; }}
.block, .form {{ min-width: 0 !important; }}
.html-container {{ overflow-x: auto; max-width: 100%; }}
footer {{ opacity: .45; }}

.nx-split {{
  display: grid !important;
  grid-template-columns: minmax(0, clamp(340px, 36%, 510px)) minmax(0, 1fr);
  gap: 12px 18px !important;
  align-items: start !important;
}}
.nx-split > .nx-ctl, .nx-split > .nx-out {{ min-width: 0 !important; width: auto !important; max-width: none !important; }}
.nx-sticky {{ position: sticky !important; top: 8px; }}
@media (max-width: 940px) {{
  .nx-split {{ grid-template-columns: minmax(0, 1fr); }}
  .nx-sticky {{ position: static !important; }}
}}

/* ── Masthead: Vertically Thin, Horizontally Wide Banner + Phenakistoscope ───── */
.nx-mast-wrap, .block.nx-mast-wrap, .block:has(.nx-mast) {{
  margin: 0 !important;
  padding: 0 !important;
  border: none !important;
  background: transparent !important;
  min-height: 0 !important;
}}
.nx-mast {{
  position: relative;
  overflow: hidden;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: .65rem 1.4rem;
  padding: .55rem clamp(.8rem, 1.8vw, 1.5rem) .5rem;
  background: var(--nx-bar);
  border-bottom: 3px solid var(--nx-vermilion);
  margin: 0;
  flex-wrap: wrap;
}}
.nx-submast-note {{
  display: flex;
  align-items: center;
  justify-content: flex-end;
  gap: .5rem;
  padding: 2px .55rem;
  margin: 0;
  font-family: var(--nx-mono);
  font-size: .68rem;
  line-height: 1.2;
  letter-spacing: .02em;
  color: var(--nx-sepia);
  opacity: .88;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}}
.nx-submast-note .nx-submast-sep {{
  color: var(--nx-gilt-dim);
}}
@media (max-width: 700px) {{
  .nx-submast-note {{
    justify-content: flex-start;
    font-size: .62rem;
    white-space: normal;
  }}
}}
.nx-wedge {{
  position: absolute; top: 0; bottom: 0; left: -60px; width: 48%; opacity: .45; pointer-events: none;
  background: linear-gradient(102deg, var(--nx-vermilion), var(--nx-oxblood) 88%);
  clip-path: polygon(0 100%, 12% 0, 100% 100%);
  animation: nxwedge .9s cubic-bezier(.2,.8,.2,1) both;
}}
@keyframes nxwedge {{ from {{ transform: translateX(-40%); }} to {{ transform: none; }} }}

.nx-brand-cluster {{
  position: relative;
  z-index: 1;
  display: flex;
  align-items: center;
  gap: .85rem;
  min-width: 0;
  flex: 1 1 520px;
}}

/* Hypnotizing Outward-Projecting Optical Illusion Square (Phenakistoscope) */
.nx-sigil {{
  position: relative;
  width: 78px;
  height: 78px;
  flex: 0 0 78px;
  border: 1.5px solid var(--nx-gilt);
  background: #0d0c0f;
  overflow: hidden;
  box-shadow: 0 0 0 1px var(--nx-vermilion), inset 0 0 16px rgba(193,39,45,.38);
}}
@media (max-width: 700px) {{
  .nx-sigil {{ width: 60px; height: 60px; flex-basis: 60px; }}
}}
.nx-sigil svg.nx-phena-layer {{
  position: absolute;
  inset: -14%;
  width: 128%;
  height: 128%;
  transform-origin: 50% 50%;
  pointer-events: none;
}}
@keyframes nx-project-out-cw {{
  0%   {{ transform: scale(0.14) rotate(0deg);   opacity: 0; }}
  18%  {{ opacity: 0.95; }}
  78%  {{ opacity: 0.82; }}
  100% {{ transform: scale(1.42) rotate(120deg); opacity: 0; }}
}}
@keyframes nx-project-out-ccw {{
  0%   {{ transform: scale(0.14) rotate(15deg);   opacity: 0; }}
  18%  {{ opacity: 0.92; }}
  78%  {{ opacity: 0.78; }}
  100% {{ transform: scale(1.42) rotate(-105deg); opacity: 0; }}
}}
@keyframes nx-core-spin {{
  to {{ transform: rotate(-360deg); }}
}}
.nx-sigil .ph-1 {{ animation: nx-project-out-cw 8s linear infinite 0s; }}
.nx-sigil .ph-2 {{ animation: nx-project-out-ccw 8s linear infinite -2s; }}
.nx-sigil .ph-3 {{ animation: nx-project-out-cw 8s linear infinite -4s; }}
.nx-sigil .ph-4 {{ animation: nx-project-out-ccw 8s linear infinite -6s; }}
.nx-sigil .ph-core {{
  position: absolute; inset: 0; width: 100%; height: 100%;
  animation: nx-core-spin 18s linear infinite;
}}

/* Vertically thin, horizontally wide animated Constructivist-Surrealist Banner */
.nx-wide-banner {{
  flex: 1 1 380px;
  min-width: 260px;
  max-width: 740px;
  height: 76px;
  display: flex;
  align-items: center;
}}
.nx-wide-banner svg {{
  width: 100%;
  height: 100%;
  overflow: visible;
  display: block;
}}
@keyframes nx-synapse-flow {{
  to {{ stroke-dashoffset: -160; }}
}}
@keyframes nx-eye-pulse {{
  0%, 100% {{ transform: scale(1); opacity: 0.92; }}
  50% {{ transform: scale(1.09); opacity: 1; }}
}}
@keyframes nx-star-orbit {{
  0%, 100% {{ transform: translateY(0px) rotate(0deg); }}
  50% {{ transform: translateY(-2.5px) rotate(12deg); }}
}}
.nx-flow-line {{
  stroke-dasharray: 14 8;
  animation: nx-synapse-flow 5.5s linear infinite;
}}
.nx-lucid-eye {{
  transform-box: fill-box;
  transform-origin: center;
  animation: nx-eye-pulse 4.2s ease-in-out infinite;
}}
.nx-surreal-star {{
  transform-box: fill-box;
  transform-origin: center;
  animation: nx-star-orbit 5s ease-in-out infinite;
}}

/* Right-side Masthead Taglines (Retained verbatim from user's original app.py) */
.nx-mast .nx-tag {{
  position: relative;
  z-index: 1;
  text-align: right;
  line-height: 1.38;
  flex: 1 1 360px;
}}
.nx-mast .nx-tag .nx-voyage {{
  font-family: var(--nx-ui);
  font-size: clamp(.94rem, 1.15vw, 1.08rem);
  letter-spacing: .018em;
  color: var(--nx-bar-ink);
}}
.nx-mast .nx-tag .nx-subvoyage {{
  font-family: var(--nx-caption);
  font-size: clamp(.92rem, 1.08vw, 1.04rem);
  color: var(--nx-ink-soft);
}}
.nx-mast .nx-tag b {{ color: var(--nx-teal); font-weight: 600; }}
.nx-mast .nx-tag i {{ color: var(--nx-rubric); font-style: italic; }}
.nx-fs {{
  display: inline-flex; align-items: center; gap: .45rem; margin: .18rem .9rem 0 0;
  font-family: var(--nx-mono); font-size: .78rem; color: var(--nx-sepia);
}}
.nx-fs input {{ width: 96px; accent-color: var(--nx-gilt); }}
.nx-adv {{
  display: inline-flex; align-items: center; gap: .45rem; margin-top: .18rem;
  font-family: var(--nx-mono); font-size: .78rem; color: var(--nx-sepia);
}}
.nx-adv .nx-hint {{ color: inherit; }}
.nx-adv-seg {{ display: inline-flex; border: 1px solid var(--nx-line); }}
.nx-adv-seg button {{
  all: unset; cursor: pointer; padding: 0 .38rem; line-height: 1.45; font: inherit; color: var(--nx-sepia);
}}
.nx-adv-seg button + button {{ border-left: 1px solid var(--nx-line); }}
.nx-adv-seg button:hover {{ color: var(--nx-ink); }}
.nx-adv-seg button:focus-visible {{ outline: 1px solid var(--nx-teal); outline-offset: -1px; }}
.nx-adv-seg button[aria-pressed="true"] {{ background: var(--nx-gilt); color: var(--nx-void); }}
.nx-adv-seg button[data-m="off"][aria-pressed="true"] {{ background: var(--nx-line); color: var(--nx-ink-soft); }}
@media (max-width: 860px) {{
  .nx-mast .nx-tag {{ text-align: left; }}
}}

/* ── Live Compute Telemetry Strip ────────────────────────────────────────────── */
.nx-telem-wrap, .block.nx-telem-wrap {{
  margin: 0 0 .45rem !important;
  padding: 0 !important;
  border: none !important;
  background: transparent !important;
  min-height: 0 !important;
}}
.nx-telem-bar {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: .35rem .75rem;
  padding: .32rem .8rem;
  background: #141216;
  border: 1px solid #2e2f34;
  border-left: 3px solid var(--nx-gilt);
  font-family: var(--nx-mono);
  font-size: .8rem;
  color: var(--nx-ink-soft);
}}
.nx-t-item b {{ color: var(--nx-gilt); font-weight: 600; margin-right: .2rem; }}
.nx-t-sep {{ color: #4e4f56; }}
.nx-t-meter {{
  display: inline-block; width: 44px; height: 6px; background: #26272c;
  border: 1px solid #3c3d44; vertical-align: middle; margin: 0 .2rem; overflow: hidden;
}}
.nx-t-meter i {{ display: block; height: 100%; background: linear-gradient(90deg, var(--nx-teal), var(--nx-vermilion)); }}
.nx-t-model {{ color: var(--nx-teal); font-weight: 500; }}
.nx-t-gen {{
  margin-left: auto;
  background: rgba(62, 207, 224, 0.1);
  border: 1px solid rgba(62, 207, 224, 0.35);
  color: var(--nx-parch);
  padding: .08rem .48rem;
  border-radius: 2px;
}}

/* ── Tabs · Section Bars · Dials · Accordions · Sliders ──────────────────────── */
.tab-nav button, button[role="tab"] {{
  font-family: var(--nx-ui) !important;
  font-weight: 700 !important;
  font-size: clamp(1rem, 1.2vw, 1.16rem) !important;
  letter-spacing: .09em;
  white-space: nowrap;
  padding: .48rem 1rem !important;
  color: #a8957a !important;
}}
.tab-nav button.selected, button[role="tab"][aria-selected="true"] {{
  color: var(--nx-bar-ink) !important;
  border-bottom: 3px solid var(--nx-vermilion) !important;
  background: rgba(193,39,45,.09) !important;
}}

.block.nx-bar, .block.nx-subhead {{
  height: auto !important; min-height: 0 !important; padding: 0 !important;
  overflow: visible !important; border: none !important; background: transparent !important;
}}
.prose.nx-bar, .prose.nx-subhead {{
  display: block !important; height: auto !important; min-height: 0 !important;
  width: 100% !important; margin: 0 !important; padding: 0 !important;
}}
.block.nx-bar {{ margin-top: 6px !important; }}
.nx-bar-row {{ display: flex; align-items: center; gap: .8rem; }}
.nx-bar-title {{
  font-family: var(--nx-bars); letter-spacing: .18em; font-size: 1.2rem; line-height: 1.15;
  color: var(--nx-bar-ink); background: var(--nx-bar); display: inline-block;
  padding: .18rem .95rem .1rem .85rem; white-space: nowrap;
  clip-path: polygon(0 0, 100% 0, calc(100% - 10px) 100%, 0 100%);
  transform: rotate(-.9deg); border-left: 3px solid var(--nx-vermilion);
}}
.block.nx-subhead {{ margin-top: 4px !important; }}
.nx-sub-row {{ display: flex; align-items: center; gap: .6rem; }}
.nx-subbar {{
  font-family: var(--nx-bars); font-size: 1.05rem; letter-spacing: .18em;
  color: var(--nx-gilt); white-space: nowrap; line-height: 1.2;
}}
.nx-bar-rule {{
  flex: 1; height: 1px;
  background: linear-gradient(90deg, rgba(201,162,39,.5), rgba(201,162,39,.08) 70%, transparent);
}}

/* Dial titles & labels — never cut off */
span[data-testid="block-info"], .block-title, .header-row .label p {{
  font-family: var(--nx-bars) !important;
  font-size: 1.06rem !important;
  font-weight: 400 !important;
  letter-spacing: .07em;
  line-height: 1.15;
  color: var(--nx-label) !important;
  text-transform: none;
  white-space: normal !important;
  overflow: visible !important;
  text-overflow: clip !important;
}}
.info-text {{
  font-family: var(--nx-text) !important; font-size: .82rem !important; line-height: 1.28;
  color: var(--nx-info) !important; margin: .08rem 0 .25rem !important;
}}

fieldset .wrap {{ gap: .28rem .28rem !important; }}
fieldset .wrap > label, label[data-testid$="-radio-label"] {{
  padding: .22rem .48rem !important; font-family: var(--nx-text) !important; font-size: .9rem !important;
}}
span.label-text, fieldset .wrap > label span {{
  font-family: var(--nx-text) !important; font-size: .9rem !important; color: var(--nx-ink-soft);
  white-space: normal !important;
}}
.min_value, .max_value {{ font-size: .75rem !important; color: var(--nx-sepia) !important; }}

/* Accordions */
button.label-wrap {{ padding: .48rem .25rem !important; }}
button.label-wrap > span:first-child {{
  font-family: var(--nx-ui) !important; font-weight: 700 !important; font-size: .98rem !important;
  letter-spacing: .09em; text-transform: uppercase; color: #e3d6b4 !important;
  white-space: normal !important; text-align: left !important;
}}
.accordion > .label-wrap, button.label-wrap {{ border-bottom: 1px solid #2c2d31; }}

/* Buttons */
button.primary, button.secondary, button.stop, button.lg, button.sm {{
  font-family: var(--nx-bars) !important;
  letter-spacing: .12em; font-weight: 400 !important; font-size: 1.1rem !important;
  border-radius: 2px !important; padding-top: .38rem !important; padding-bottom: .34rem !important;
}}
button.primary {{
  clip-path: polygon(0 0, 100% 0, calc(100% - 9px) 100%, 0 100%);
  padding-right: 1.3rem !important;
}}
button.secondary {{ border: 1px solid #7a6a3a !important; background: rgba(201,162,39,.05) !important; }}
button.stop {{ border: 1px solid #8a3a33 !important; background: rgba(193,39,45,.08) !important; }}
button.secondary:hover {{ background: rgba(201,162,39,.14) !important; }}

/* Inputs & Sliders — zero cutoff two-row grid for sliders */
input, textarea, select, .wrap-inner input {{
  font-family: var(--nx-mono) !important; color: var(--nx-ink) !important;
}}
textarea, input[type="text"], input[type="password"], .wrap-inner input, .secondary-wrap input {{
  font-size: calc(.92rem * var(--nx-fs)) !important; line-height: 1.45 !important;
}}
input[type="number"] {{ font-size: calc(.9rem * var(--nx-fs)) !important; }}
.wrap-inner input {{ text-overflow: ellipsis !important; padding-right: 1.6rem !important; }}

.wrap:has(> .head):has(> .slider_input_container) {{
  display: grid !important;
  grid-template-columns: minmax(0, 1fr) auto;
  grid-template-areas: "lab lab" "trk num";
  align-items: center;
  column-gap: .5rem;
  row-gap: .15rem;
}}
.wrap > .head {{ display: contents !important; }}
.wrap > .head > label {{ grid-area: lab; min-width: 0; white-space: normal !important; }}
.wrap > .head > .tab-like-container {{ grid-area: num; }}
.wrap > .slider_input_container {{ grid-area: trk; min-width: 0; }}
.head input[type="number"] {{ width: 4.2em !important; min-width: 0 !important; padding: 0 .25rem !important; text-align: center; }}
.head .reset-button {{ padding: 0 .18rem !important; font-size: .8rem !important; min-width: 0 !important; }}

.nx-ctl .form > .block, .nx-ctl .row > .block, .nx-ctl .row > .column, .nx-ctl .row > .form,
.nx-out .form > .block, .nx-out .row > .block, .nx-out .row > .column, .nx-out .row > .form {{
  min-width: min(160px, 100%) !important;
}}
.row, .gr-row {{
  flex-wrap: wrap !important;
}}
.nx-msg-box, .block.nx-msg-box {{
  width: 100% !important;
  min-width: 100% !important;
}}
.nx-msg-box textarea {{
  min-height: 4.4rem !important;
  width: 100% !important;
}}
.nx-action-row {{
  display: flex !important;
  flex-wrap: nowrap !important;
  gap: .5rem !important;
  width: 100% !important;
}}
.nx-action-row > button, .nx-action-row > .block {{
  min-width: 0 !important;
}}

@media (max-width: 680px) {{
  .gradio-container {{ padding: 0 8px !important; }}
  .nx-brand-cluster {{ flex: 1 1 100% !important; gap: .55rem !important; }}
  .nx-wide-banner {{ min-width: 0 !important; height: 54px !important; flex: 1 1 180px !important; }}
  .nx-mast .nx-tag {{ flex: 1 1 100% !important; text-align: left !important; }}
  .nx-telem-bar {{ font-size: .72rem !important; padding: .28rem .55rem !important; gap: .25rem .5rem !important; }}
  .nx-t-gen {{ margin-left: 0 !important; width: 100%; text-align: center; }}
  .tab-nav button, button[role="tab"] {{ padding: .4rem .65rem !important; font-size: .92rem !important; letter-spacing: .05em !important; }}
  .nx-ctl .form > .block, .nx-ctl .row > .block, .nx-out .form > .block, .nx-out .row > .block {{
    min-width: 100% !important;
  }}
  .nx-action-row > button, .nx-action-row > .block {{
    min-width: 0 !important;
    flex: 1 1 auto !important;
  }}
}}

/* Chatbot & Reasoning Trace Collapsible Styling */
.nx-status textarea {{
  color: var(--nx-ink-soft) !important; background: #131013 !important;
  border-left: 3px solid var(--nx-gilt-dim) !important; font-size: calc(.84rem * var(--nx-fs)) !important;
}}
details.nx-think {{
  background: rgba(19, 16, 19, 0.78);
  border-left: 3px solid var(--nx-teal);
  border-top: 1px solid #2b2c32;
  border-right: 1px solid #2b2c32;
  border-bottom: 1px solid #2b2c32;
  padding: .45rem .75rem;
  margin: .25rem 0 .65rem;
  border-radius: 2px;
}}
details.nx-think > summary {{
  font-family: var(--nx-bars);
  letter-spacing: .14em;
  color: var(--nx-teal);
  cursor: pointer;
  font-size: .95rem;
  user-select: none;
}}
.nx-think-body {{
  font-family: var(--nx-mono);
  font-size: calc(.84rem * var(--nx-fs));
  color: var(--nx-note);
  white-space: pre-wrap;
  margin-top: .35rem;
  line-height: 1.48;
}}

.nx-empty {{
  border: 1px dashed rgba(201,162,39,.28); border-radius: 3px; padding: 1.1rem 1.3rem; min-height: 120px;
  display: flex; flex-direction: column; justify-content: center; gap: .4rem; background: rgba(19,16,19,.35);
}}
.nx-empty b {{ font-family: var(--nx-bars); font-weight: 400; font-size: 1.2rem; letter-spacing: .14em; color: #8f8063; }}
.nx-empty span {{ font-family: var(--nx-text); font-size: .9rem; color: #857a63; line-height: 1.45; }}

/* Hover tooltips */
.nx-def {{ border-bottom: 1px dotted var(--nx-gilt); cursor: help; color: var(--nx-ink-soft); }}
.nx-hint {{
  cursor: help; text-decoration: underline dotted rgba(201,162,39,.7) !important;
  text-underline-offset: .2em; text-decoration-thickness: 1px !important;
}}
.nx-tip {{
  position: fixed; z-index: 10000; display: none; pointer-events: none;
  max-width: min(420px, calc(100vw - 16px)); background: #1d1b1e; color: #e6dcc3;
  border: 1px solid var(--nx-gilt-dim); border-radius: 4px; padding: .6rem .8rem;
  font-family: var(--nx-text); font-size: .92rem; line-height: 1.48; text-transform: none;
  box-shadow: 0 10px 28px rgba(0,0,0,.55);
}}
.nx-tip .katex {{ font-size: 1.02em; color: #f4ecd6; }}

/* Footer */
.nx-foot {{
  font-family: var(--nx-caption); font-style: italic; font-size: .9rem; color: var(--nx-sepia);
  text-align: center; margin: 1.1rem 0 .4rem;
}}
.nx-foot a {{ color: var(--nx-gilt); text-decoration: none; border-bottom: 1px dotted var(--nx-gilt-dim); }}

/* Loading spinner override with Phenakistoscope */
svg[viewBox="-1200 -1200 3000 3000"] {{ display: none !important; }}
div:has(> svg[viewBox="-1200 -1200 3000 3000"]) {{
  width: var(--size-16); height: var(--size-16);
  background: url("{sigil_uri}") center / contain no-repeat;
  opacity: .92; animation: nx-core-spin 3.6s linear infinite;
}}
.wrap.generating {{ border-color: var(--nx-gilt-dim) !important; }}
.progress-bar {{ background-color: var(--nx-gilt) !important; }}
""" + MAP_CSS


def _phenakistoscope_inline_svg() -> str:
    """Hypnotizing square optical illusion projecting outwards: a stroboscopic phenakistoscope
    with neural networks made out of pastries (croissants, brioche spirals, tartlets) and botanical flowers."""
    ring_defs = """
    <svg viewBox="-200 -200 400 400" width="0" height="0" style="position:absolute">
      <defs>
        <g id="bistro-pastry-flower-ring">
          <!-- Constructivist Recursive Square Frame -->
          <rect x="-175" y="-175" width="350" height="350" fill="none" stroke="#c1272d" stroke-width="5"/>
          <rect x="-165" y="-165" width="330" height="330" fill="none" stroke="#3ecfe0" stroke-width="2.2" transform="rotate(7.5)"/>
          <rect x="-152" y="-152" width="304" height="304" fill="none" stroke="#c9a227" stroke-width="1.8" transform="rotate(15)"/>
          <!-- 8-Fold Botanical Flower Petals + Croissant Pastry Hidden Nodes + Neural Axons -->
          <g id="pf-quad">
            <!-- Sector 0 deg -->
            <g>
              <path d="M 0,-28 C -22,-58 -24,-102 0,-136 C 24,-102 22,-58 0,-28 Z" fill="#c1272d" stroke="#f0e7cd" stroke-width="1.4" opacity="0.9"/>
              <path d="M 0,-36 C -9,-64 -9,-96 0,-122 C 9,-96 9,-64 0,-36 Z" fill="none" stroke="#3ecfe0" stroke-width="1.4"/>
              <!-- Neural Axon Synapses -->
              <path d="M 0,-124 C -32,-138 -42,-158 -24,-176" fill="none" stroke="#3ecfe0" stroke-width="2"/>
              <path d="M 0,-124 C 32,-138 42,-158 24,-176" fill="none" stroke="#f0a848" stroke-width="2"/>
              <!-- Golden Croissant / Brioche Crescent Node -->
              <path d="M -36,-154 C -18,-184 18,-184 36,-154 C 22,-167 -22,-167 -36,-154 Z" fill="#f0a848" stroke="#f0e7cd" stroke-width="1.3"/>
              <circle cx="0" cy="-76" r="4.5" fill="#f0e7cd" stroke="#121315" stroke-width="1.2"/>
              <circle cx="0" cy="-134" r="5.5" fill="#3ecfe0" stroke="#121315" stroke-width="1.2"/>
              <circle cx="0" cy="-170" r="5" fill="#3fd07f" stroke="#121315" stroke-width="1.2"/>
            </g>
            <!-- Sector 45 deg -->
            <g transform="rotate(45)">
              <path d="M 0,-28 C -22,-58 -24,-102 0,-136 C 24,-102 22,-58 0,-28 Z" fill="#6e1f1a" stroke="#c9a227" stroke-width="1.4" opacity="0.9"/>
              <path d="M 0,-36 C -9,-64 -9,-96 0,-122 C 9,-96 9,-64 0,-36 Z" fill="none" stroke="#f0a848" stroke-width="1.4"/>
              <path d="M -36,-154 C -18,-184 18,-184 36,-154 C 22,-167 -22,-167 -36,-154 Z" fill="#ebe0c6" stroke="#c1272d" stroke-width="1.3"/>
              <circle cx="0" cy="-134" r="5.5" fill="#f0a848" stroke="#121315" stroke-width="1.2"/>
            </g>
          </g>
          <use href="#pf-quad" transform="rotate(90)"/>
          <use href="#pf-quad" transform="rotate(180)"/>
          <use href="#pf-quad" transform="rotate(270)"/>
        </g>
      </defs>
    </svg>
    """
    return (
        ring_defs
        + """
    <span class="nx-sigil" title="Pastry-Flower Neural Phenakistoscope (Outward Stroboscopic Projection)">
      <svg class="nx-phena-layer ph-1" viewBox="-200 -200 400 400"><use href="#bistro-pastry-flower-ring"/></svg>
      <svg class="nx-phena-layer ph-2" viewBox="-200 -200 400 400"><use href="#bistro-pastry-flower-ring"/></svg>
      <svg class="nx-phena-layer ph-3" viewBox="-200 -200 400 400"><use href="#bistro-pastry-flower-ring"/></svg>
      <svg class="nx-phena-layer ph-4" viewBox="-200 -200 400 400"><use href="#bistro-pastry-flower-ring"/></svg>
      <svg class="ph-core" viewBox="-100 -100 200 200">
        <circle cx="0" cy="0" r="24" fill="#121315" stroke="#c9a227" stroke-width="2.5"/>
        <polygon points="0,-20 6,-6 20,0 6,6 0,20 -6,6 -20,0 -6,-6" fill="#c1272d" stroke="#f0e7cd" stroke-width="1.2"/>
        <polygon points="0,-14 4,-4 14,0 4,4 0,14 -4,4 -14,0 -4,-4" fill="#3ecfe0" transform="rotate(45)"/>
        <circle cx="0" cy="0" r="4.5" fill="#f0e7cd"/>
      </svg>
    </span>
    """
    )


def _wide_constructivist_surrealist_banner() -> str:
    """Minimalistic, vertically thin, horizontally wide animated title banner for 'SLM BISTRO'
    blending Soviet Constructivist geometric architecture with French Surrealistic lucidity."""
    return """
    <div class="nx-wide-banner" aria-label="SLM BISTRO">
      <svg viewBox="0 0 690 84" preserveAspectRatio="xMinYMid meet" xmlns="http://www.w3.org/2000/svg">
        <defs>
          <linearGradient id="bsGilt" x1="0%" y1="0%" x2="100%" y2="0%">
            <stop offset="0%" stop-color="#c9a227"/>
            <stop offset="55%" stop-color="#f0e7cd"/>
            <stop offset="100%" stop-color="#3ecfe0"/>
          </linearGradient>
          <linearGradient id="bsRed" x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stop-color="#ff6b5e"/>
            <stop offset="45%" stop-color="#c1272d"/>
            <stop offset="100%" stop-color="#6e1f1a"/>
          </linearGradient>
        </defs>

        <!-- Diagonal Suprematist Beams & Geometric Horizon -->
        <polygon points="0,72 685,62 685,66 0,77" fill="url(#bsRed)" opacity="0.92"/>
        <polygon points="18,10 198,4 186,16 6,18" fill="#c1272d" opacity="0.85"/>
        <polygon points="222,8 670,12 662,15 216,13" fill="#c9a227" opacity="0.55"/>
        <rect x="204" y="6" width="8" height="62" transform="skewX(-16)" fill="#c9a227" opacity="0.88"/>

        <!-- Lucid Synaptic Wave (Animated Continuous Flow) -->
        <path class="nx-flow-line" d="M 6,58 C 110,18 220,78 345,36 C 460,-2 565,68 682,26"
              fill="none" stroke="url(#bsGilt)" stroke-width="2" opacity="0.78"/>
        <path d="M 12,64 C 145,42 275,68 425,52 C 535,38 615,58 684,48"
              fill="none" stroke="#3ecfe0" stroke-width="1" stroke-dasharray="3 5" opacity="0.55"/>

        <!-- "SLM" — Bold Stencil-Wedge Typography with Organic Flourish -->
        <text x="14" y="59"
              font-family="'Vremena Grotesk', 'Myra Caps', 'Bebas Neue', sans-serif"
              font-size="54" font-weight="700" letter-spacing="4"
              fill="#f0e7cd" stroke="#121315" stroke-width="1.2"
              style="text-shadow: 3px 3px 0 #c1272d;">SLM</text>

        <!-- "BISTRO" — Lockup (Murena / Vremena + Organic Calligraphic Ligatures) -->
        <text x="218" y="58"
              font-family="'Murena', 'Cormorant Garamond', 'Vremena Grotesk', Georgia, serif"
              font-style="italic" font-size="58" font-weight="600" letter-spacing="6"
              fill="#ebe0c6"
              style="text-shadow: 2px 3px 0 #6e1f1a, 4px 4px 0 rgba(0,0,0,0.5);">BISTRO</text>

        <!-- Lucid Eye-Crescent & Croissant-Rose Accent above the 'I' & 'O' -->
        <g class="nx-lucid-eye" transform="translate(301, 14)">
          <path d="M -16,0 Q 0,-11 16,0 Q 0,11 -16,0 Z" fill="#131013" stroke="#3ecfe0" stroke-width="1.8"/>
          <circle cx="0" cy="0" r="4.2" fill="#c1272d"/>
          <circle cx="1.2" cy="-1.2" r="1.5" fill="#f0e7cd"/>
        </g>

        <!-- Compass + Croissant/Botanical Star Emblem at Right Terminal -->
        <g class="nx-surreal-star" transform="translate(638, 36)">
          <!-- Croissant crescent arc -->
          <path d="M -22,-6 C -10,-26 16,-22 22,2 C 12,-12 -8,-14 -22,-6 Z" fill="#f0a848" stroke="#c1272d" stroke-width="1.3"/>
          <!-- Surrealist 4-point star -->
          <polygon points="0,-18 4,-4 18,0 4,4 0,18 -4,4 -18,0 -4,-4" fill="#3ecfe0" stroke="#121315" stroke-width="1"/>
          <circle cx="0" cy="0" r="3.2" fill="#f0e7cd"/>
          <circle cx="-26" cy="12" r="2.8" fill="#c9a227"/>
          <circle cx="24" cy="-14" r="2.8" fill="#ff6b5e"/>
          <line x1="-26" y1="12" x2="0" y2="0" stroke="#c9a227" stroke-width="1.1"/>
          <line x1="0" y1="0" x2="24" y2="-14" stroke="#3ecfe0" stroke-width="1.1"/>
        </g>

        <!-- Subtle Micro-Caption Bar underneath -->
        <text x="17" y="88"
              font-family="'IBM Plex Mono', monospace" font-size="9.5" letter-spacing="2.6"
              fill="#d8b5a8">  · SMALL · MODEL · INFERENCE &amp; FINE-TUNING · STUDIO · </text>
      </svg>
    </div>
    """


def masthead() -> str:
    return (
        f'<div class="nx-mast"><div class="nx-wedge"></div>'
        f'  <div class="nx-brand-cluster">'
        f'    {_phenakistoscope_inline_svg()}'
        f'    {_wide_constructivist_surrealist_banner()}'
        f'  </div>'
        f'  <div class="nx-tag">'
        f'    <span class="nx-voyage">Foretaste <b>Worlds of Cyber-Communist Ease</b> via '
        f'    <b>{term("Small Language Models")}</b> Free on the Hub!</span><br>'
        f'    <span class="nx-subvoyage">With a <b>CURATED MENU of MODELS</b>: micro to LLM-ish, pilots &amp; icons, '
        f'    agents &amp; poets, all with <b>{term("original chat templates")}</b></span><br>'
        f'    <label class="nx-fs">text size <input type="range" min="0.8" max="1.45" step="0.05" value="1" aria-label="text size"></label>'
        f'    <span class="nx-adv"><span class="nx-hint" data-nxk="Tuning Advisor">advisor</span>'
        f'<span class="nx-adv-seg" role="group" aria-label="tuning advisor">'
        f'<button type="button" data-m="off" aria-pressed="false">off</button>'
        f'<button type="button" data-m="advise" aria-pressed="true">advise</button>'
        f'<button type="button" data-m="auto" aria-pressed="false">auto</button></span></span>'
        f'  </div>'
        f'</div>'
        f'<div class="nx-submast-note">'
        f'  <span>Please duplicate space for stablest use.</span>'
        f'  <span class="nx-submast-sep">·</span>'
        f'  <span>Report any bugs/lapses in comments. We will attend to them shortly.</span>'
        f'</div>'
    )


def footer(version: str = "2.0") -> str:
    return (
        f'<div class="nx-foot">Small LM Bistro v{version} · Cyber-Communist SLM &amp; {term("PEFT")} Atelier by '
        f'<a href="https://huggingface.co/AlekseyCalvin" target="_blank" rel="noopener">A.C.T.</a> · '
        f'<a href="mailto:alekseycalvin@gmail.com">alekseycalvin@gmail.com</a></div>'
    )
