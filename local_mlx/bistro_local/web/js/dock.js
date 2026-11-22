// R3b (OVERRIDE 5) · Info core strip right of MENU / COURSE (or full-width below on narrow windows) + unfolding hover-over sheet.
import { h, esc, store, debounce } from './core.js';
import { md, typeset, hasMath, loadKatex } from './md.js';
import { findHoverTarget, resolveDockNote, getNoteByKey, linkifySource, onNotesLoaded } from './notes.js';

const CSS_HREF = '/web/dock.css';
const STORE_KEY = 'dock.state';
const MOBILE_BP = 768;
const MIN_SIDE_PX = 180; // owner: info must not cost vertical room on desktop; a narrow strip beats dropping below
const HYSTERESIS_PX = 20;

let booted = false;
let state = {
  frozen: false,
  peek: false,
  unfolded: false,
  frozenNote: null,
};

let activeNote = null;
let lastHoverNote = null;
let lastTarget = null;
let copyTimer = null;
let suppressNextOutsideClick = false;

let dockEl = null;
let stripEl = null;
let titleEl = null;
let optEl = null;
let rangeEl = null;
let coreEl = null;
let sheetEl = null;
let peekEl = null;
let freezeBtn = null;
let copyBtn = null;
let peekBtn = null;
let foldBtn = null;

function loadState() {
  const saved = store(STORE_KEY);
  if (saved && typeof saved === 'object') {
    state = {
      frozen: false,   // FREEZE is gone (owner, 2026-11-19): a note never pins itself
      peek: !!saved.peek,
      unfolded: false,
      frozenNote: saved.frozenNote && typeof saved.frozenNote === 'object' ? saved.frozenNote : null,
    };
  }
  if (state.frozen && !state.frozenNote) state.frozen = false;
}

function saveState() {
  store(STORE_KEY, {
    frozen: !!state.frozen,
    peek: !!state.peek,
    frozenNote: state.frozen ? state.frozenNote : null,
  });
}

function ensureCss() {
  if (!document.getElementById('nx-dock-css')) {
    document.head.appendChild(h('link', { id: 'nx-dock-css', rel: 'stylesheet', href: CSS_HREF }));
  }
}

function disableLegacyTip() {
  const tip = document.getElementById('tip');
  if (tip) {
    tip.style.display = 'none';
    tip.setAttribute('aria-hidden', 'true');
  }
}

function naturalRowWidth(rowEl) {
  if (!rowEl || !rowEl.offsetParent) return 0;
  const cs = getComputedStyle(rowEl);
  const pad = (parseFloat(cs.paddingLeft) || 0)
    + (parseFloat(cs.paddingRight) || 0)
    + (parseFloat(cs.borderLeftWidth) || 0)
    + (parseFloat(cs.borderRightWidth) || 0);
  const gap = parseFloat(cs.columnGap || cs.gap) || 8;
  const kids = [...rowEl.children].filter(c => c.offsetParent !== null && !c.hidden);
  if (!kids.length) return 0;
  let w = pad;
  kids.forEach((k, i) => {
    w += k.getBoundingClientRect().width;
    if (i > 0) w += gap;
  });
  return Math.ceil(w);
}

function syncSheetPosition() {
  if (!dockEl || !sheetEl) return;
  const r = dockEl.getBoundingClientRect();
  sheetEl.style.setProperty('--nx-sheet-top', `${Math.max(40, Math.round(r.bottom))}px`);
  if (window.innerWidth <= MOBILE_BP) {
    sheetEl.style.left = '';
    sheetEl.style.right = '';
    return;
  }
  const sheetW = Math.min(38 * parseFloat(getComputedStyle(document.documentElement).fontSize || '17.5'), window.innerWidth - 30);
  if (r.width >= sheetW && r.left + sheetW <= window.innerWidth - 8) {
    sheetEl.style.left = '0';
    sheetEl.style.right = 'auto';
  } else {
    sheetEl.style.left = 'auto';
    sheetEl.style.right = '0';
  }
}

function syncPlacement() {
  // 2026-11-19 (evening): the band is the telemetry line over the model bar, with the dock spanning both on the right.
  // The dock's box is exactly their height; the strip shows as many lines of the crux as fit and extends while live.
  const bars = document.getElementById('bars');
  const barModel = document.getElementById('bar-model');
  if (!bars || !barModel) return;
  const rem = parseFloat(getComputedStyle(document.documentElement).fontSize || '17.5');
  if (window.innerWidth <= MOBILE_BP) {
    bars.style.setProperty('--nx-info-h', `${Math.round(5.6 * rem)}px`);
    bars.classList.add('nx-info-below');
    syncSheetPosition();
    return;
  }
  const barsW = bars.clientWidth;
  if (barsW <= 0) return;
  const freeRight = barsW - naturalRowWidth(barModel) - 10;
  const wasBelow = bars.classList.contains('nx-info-below');
  const shouldBelow = freeRight < (wasBelow ? MIN_SIDE_PX + HYSTERESIS_PX : MIN_SIDE_PX);
  bars.classList.toggle('nx-info-below', shouldBelow);
  bars.style.setProperty('--nx-info-h', `${Math.round(5.6 * rem)}px`);
  if (dockEl && coreEl && stripEl) {
    const box = dockEl.getBoundingClientRect().height;
    const head = stripEl.querySelector('.nx-info-head')?.getBoundingClientRect().height || rem * 1.35;
    const line = (parseFloat(getComputedStyle(coreEl).lineHeight) || rem * 1.32);
    const lines = shouldBelow ? 3 : Math.max(1, Math.floor((box - head - rem * .55) / line));
    dockEl.style.setProperty('--nx-core-lines', String(lines));
  }
  syncSheetPosition();
}

function syncBodyClasses() {
  document.body.classList.add('nx-dock-on');
  document.body.classList.toggle('nx-dock-frozen', !!state.frozen);
  document.body.classList.toggle('nx-dock-peek', !!state.peek);
  document.body.classList.toggle('nx-dock-unfolded', !!state.unfolded);

  if (dockEl) {
    dockEl.classList.toggle('frozen', !!state.frozen);
    dockEl.classList.toggle('unfolded', !!state.unfolded);
    dockEl.setAttribute('aria-expanded', String(!!state.unfolded));
  }
  if (sheetEl) {
    sheetEl.hidden = !state.unfolded;
  }
  if (foldBtn) {
    foldBtn.setAttribute('aria-expanded', String(!!state.unfolded));
    foldBtn.classList.toggle('on', !!state.unfolded);
    foldBtn.textContent = state.unfolded ? '▲' : '▾';
    foldBtn.title = state.unfolded ? 'Fold note back (Esc)' : 'Unfold full note over work area';
  }
  if (freezeBtn) {
    freezeBtn.setAttribute('aria-pressed', String(!!state.frozen));
    freezeBtn.classList.toggle('on', !!state.frozen);
    freezeBtn.title = state.frozen ? 'Unfreeze note (follow pointer/focus again)' : 'Freeze current note';
  }
  if (peekBtn) {
    peekBtn.setAttribute('aria-pressed', String(!!state.peek));
    peekBtn.classList.toggle('on', !!state.peek);
  }
}

function sanitizeSvg(raw) {
  const src = String(raw || '').trim();
  if (!src.startsWith('<svg')) return '';
  try {
    const doc = new DOMParser().parseFromString(src, 'image/svg+xml');
    if (doc.querySelector('parsererror')) return '';
    const svg = doc.documentElement;
    if (!svg || svg.tagName.toLowerCase() !== 'svg') return '';
    const stripTags = new Set(['script', 'foreignobject', 'iframe', 'object', 'embed', 'link']);
    const walk = (node) => {
      for (const child of [...node.children]) {
        if (stripTags.has(child.tagName.toLowerCase())) {
          child.remove();
        } else {
          for (const attr of [...child.attributes]) {
            const name = attr.name.toLowerCase();
            const val = attr.value.trim();
            if (name.startsWith('on') || /^javascript:/i.test(val) || /^data:text\/html/i.test(val)) {
              child.removeAttribute(attr.name);
            }
          }
          walk(child);
        }
      }
    };
    for (const attr of [...svg.attributes]) {
      const name = attr.name.toLowerCase();
      if (name.startsWith('on') || /^javascript:/i.test(attr.value.trim())) {
        svg.removeAttribute(attr.name);
      }
    }
    walk(svg);
    if (!svg.getAttribute('role')) svg.setAttribute('role', 'img');
    return new XMLSerializer().serializeToString(svg);
  } catch {
    return '';
  }
}

function renderRichMarkdown(src) {
  if (!src) return '';
  const figs = [];
  const stashFig = (svgHtml, caption = '') => {
    const clean = sanitizeSvg(svgHtml);
    if (!clean) return '';
    const idx = figs.length;
    const cap = caption ? `<figcaption>${esc(caption)}</figcaption>` : '';
    figs.push(`<figure class="nx-dock-fig">${clean}${cap}</figure>`);
    return `\n\n@@NXFIG_${idx}@@\n\n`;
  };

  let prepared = String(src).replace(/```(svg|figure)\b[^\n]*\n([\s\S]*?)```/gi, (m, _kind, inner) => {
    const trimmed = inner.trim();
    const svgMatch = trimmed.match(/<svg[\s\S]*<\/svg>/i);
    if (!svgMatch) return m;
    const rest = trimmed.replace(svgMatch[0], '').trim();
    return stashFig(svgMatch[0], rest);
  });

  const codeMask = [];
  prepared = prepared
    .replace(/```[\s\S]*?```/g, m => `\u0001${codeMask.push(m) - 1}\u0001`)
    .replace(/`[^`]*`/g, m => `\u0001${codeMask.push(m) - 1}\u0001`);
  prepared = prepared.replace(/<svg\b[\s\S]*?<\/svg>/gi, m => stashFig(m) || m);
  prepared = prepared.replace(/\u0001(\d+)\u0001/g, (_, i) => codeMask[+i]);

  let html = md(prepared, { inline: false });
  html = html.replace(/(?:<p>\s*)?@@NXFIG_(\d+)@@(?:\s*<\/p>)?/g, (_, i) => figs[+i] || '');
  html = html.replace(/<img\b([^>]*)>/gi, '<figure class="nx-dock-fig"><img loading="lazy"$1></figure>');
  html = html.replace(/<a\s+href="(https?:\/\/[^"]+)"/gi, '<a href="$1" target="_blank" rel="noopener noreferrer"');
  return html;
}

function renderFiguresHtml(figures) {
  if (!Array.isArray(figures) || !figures.length) return '';
  const blocks = [];
  for (const fig of figures) {
    if (!fig) continue;
    const cap = fig.caption ? `<figcaption>${esc(fig.caption)}</figcaption>` : '';
    if (fig.svg) {
      const clean = sanitizeSvg(fig.svg);
      if (clean) blocks.push(`<figure class="nx-dock-fig">${clean}${cap}</figure>`);
    } else if (fig.src) {
      const alt = esc(fig.alt || fig.caption || 'Note figure');
      blocks.push(`<figure class="nx-dock-fig"><img src="${esc(fig.src)}" alt="${alt}" loading="lazy">${cap}</figure>`);
    }
  }
  return blocks.length ? `<div class="nx-dock-figs">${blocks.join('')}</div>` : '';
}

// ── the folded box's gist (owner, 2026-11-21) ────────────────────────────────────────────────────────────────────
// The folded box never changes size. Its gist ends at the phrase-ending punctuation (. ! ? ; :) nearest the box's
// capacity, measured with the real face, width, justification and hyphenation. After a semicolon or colon the gist
// reads "…head; …" and the unfolded sheet resumes "…it is not …"; after a full stop the sheet resumes with the next
// sentence. The sheet never repeats what the box shows.
const ABBR = /(?:^|[\s(])(?:e\.g|i\.e|etc|vs|cf|al|fig|figs|eq|eqs|approx|resp|incl|no|vol|ca|dr|mr|ms|st|min|max)\.$/i;

// places a phrase or word may end, outside maths, code and link text: [{at, kind: 'sentence' | 'clause' | 'word'}]
function cutPoints(src) {
  const pts = [];
  let math = 0, code = false, link = 0;
  for (let i = 0; i < src.length; i++) {
    const c = src[i];
    if (c === '\\' && !code) { i++; continue; }
    if (c === '`') { code = !code; continue; }
    if (code) continue;
    if (c === '$') { const d = src[i + 1] === '$' ? 2 : 1; if (math === 0) math = d; else if (math === d) math = 0; i += d - 1; continue; }
    if (math) continue;
    if (c === '[') { link++; continue; }
    if (c === ']') { link = Math.max(0, link - 1); continue; }
    if (link) continue;
    const before = src.slice(0, i);
    const balanced = ((before.match(/\*\*/g) || []).length % 2 === 0) && ((before.match(/__/g) || []).length % 2 === 0);
    if (/\s/.test(c) && i > 0 && !/\s/.test(src[i - 1]) && balanced) pts.push({ at: i, kind: 'word' });
    if (!'.!?;:'.includes(c)) continue;
    let j = i + 1;
    while (j < src.length && '"\')”’*_'.includes(src[j])) j++;   // closing quotes and emphasis belong to the phrase
    if (j < src.length && !/\s/.test(src[j])) continue;            // 1.5, e.g.x, URLs
    if (c === '.' && ABBR.test(src.slice(Math.max(0, i - 9), i + 1))) continue;
    const upto = src.slice(0, j);
    if ((upto.match(/\*\*/g) || []).length % 2 || (upto.match(/__/g) || []).length % 2) continue;
    pts.push({ at: j, kind: '.!?'.includes(c) ? 'sentence' : 'clause' });
  }
  return pts;
}

const gistCache = new Map();
let mathReady = false;
let fontEpoch = 0;   // KaTeX's fonts load only once maths is first typeset: every finished font load re-measures
function fitGist(src) {
  const key = `${coreEl.clientWidth}x${coreEl.clientHeight}|${mathReady}|${fontEpoch}|${src}`;
  if (gistCache.has(key)) return gistCache.get(key);
  const fits = text => { coreEl.innerHTML = renderRichMarkdown(text); return coreEl.scrollHeight <= coreEl.clientHeight + 1; };
  const piece = p => {
    const head = src.slice(0, p.at).trimEnd();
    return p.kind === 'sentence' ? head : `${head} …`;
  };
  let out = { gist: src, rest: '' };
  if (coreEl.clientHeight > 0 && !fits(src)) {
    const all = cutPoints(src);
    const search = pts => {   // the longest cut that still fits (fit only shrinks as the text grows)
      let lo = 0, hi = pts.length - 1, best = -1;
      while (lo <= hi) { const m = (lo + hi) >> 1; if (fits(piece(pts[m]))) { best = m; lo = m + 1; } else hi = m - 1; }
      return best < 0 ? null : pts[best];
    };
    const p = search(all.filter(q => q.kind !== 'word')) || search(all.filter(q => q.kind === 'word'));
    if (p) {
      const tail = src.slice(p.at).trimStart();
      out = { gist: piece(p), rest: p.kind === 'sentence' ? tail : `…${tail}` };
    }
  }
  if (gistCache.size > 400) gistCache.clear();
  gistCache.set(key, out);
  return out;
}

function renderSheetHtml(note, rest = null) {   // rest: what the folded box left of the core; null renders the whole note
  if (!note) {
    return `<div class="tt-h">Info</div><p>Move the pointer over any control or focus it with the keyboard to read its note here.</p><p>Click an underlined label to unfold its full note.</p>`;
  }

  const optHtml = note.option && note.option !== note.title
    ? `<span class="nx-info-sheet-opt">${esc(note.option)}</span>`
    : '';
  const rangeBadge = note.range
    ? `<span class="nx-info-sheet-range">${esc(note.range)}</span>`
    : '';

  const headHtml = (note.title || optHtml || rangeBadge)
    ? `<div class="nx-info-sheet-head">${note.title ? `<span class="tt-h">${esc(note.title)}</span>` : ''}${optHtml}${rangeBadge}</div>`
    : '';

  const coreText = note.core || note.body || note.title || '';
  const coreHtml = coreText
    ? `<div class="nx-info-sheet-core">${renderRichMarkdown(coreText)}</div>`
    : '';

  const bodyHtml = note.body && note.body.trim() !== coreText.trim()
    ? `<div class="nx-info-sheet-body">${renderRichMarkdown(note.body)}</div>`
    : '';

  const figsHtml = renderFiguresHtml(note.figures);

  const typicalHtml = note.typical
    ? `<div class="tt-range"><span class="tt-k">Typical</span>${renderRichMarkdown(note.typical)}</div>`
    : '';

  const sourceMd = note.source ? linkifySource(note.source) : '';
  const sourceHtml = sourceMd
    ? `<div class="tt-source"><span class="tt-k">Source</span>${renderRichMarkdown(sourceMd)}</div>`
    : '';

  const keysHtml = note.keys?.length
    ? `<div class="tt-keys">${note.keys.map(k => (/^[A-Za-z0-9]$/.test(k) ? `<span class="kc">${esc(k)}</span>` : esc(k))).join(' ')}</div>`
    : '';

  if (rest === null) return `${headHtml}${coreHtml}${bodyHtml}${figsHtml}${typicalHtml}${sourceHtml}${keysHtml}`;
  // unfolded under the folded box: it continues where the box stopped (the box carries the title, option and range)
  const restHtml = rest ? `<div class="nx-info-sheet-core">${renderRichMarkdown(rest)}</div>` : '';
  return `${restHtml}${bodyHtml}${figsHtml}${typicalHtml}${sourceHtml}${keysHtml}`;
}

function renderNote(note) {
  if (!coreEl || !sheetEl) return;
  activeNote = note || null;
  if (copyBtn) copyBtn.disabled = !activeNote;
  if (freezeBtn) freezeBtn.disabled = !state.frozen && !activeNote;

  if (!activeNote) {
    if (titleEl) titleEl.textContent = 'Info';
    if (optEl) { optEl.hidden = true; optEl.textContent = ''; }
    if (rangeEl) { rangeEl.hidden = true; rangeEl.textContent = ''; }
    coreEl.classList.add('is-empty');
    coreEl.innerHTML = '<p>Move the pointer over or focus any control for its core note · click or drag down to unfold.</p>';
  } else {
    if (titleEl) titleEl.textContent = activeNote.title || 'Info';
    if (optEl) {
      const showOpt = !!(activeNote.option && activeNote.option !== activeNote.title);
      optEl.hidden = !showOpt;
      optEl.textContent = showOpt ? activeNote.option : '';
    }
    if (rangeEl) {
      rangeEl.hidden = !activeNote.range;
      rangeEl.textContent = activeNote.range || '';
    }
    coreEl.classList.remove('is-empty');
  }
  note = activeNote;
  const coreText = note ? (note.core || note.body || note.title || '') : '';
  let rest = '';
  if (note) {
    let gist;
    ({ gist, rest } = fitGist(coreText));
    coreEl.innerHTML = renderRichMarkdown(gist);
    // maths measured as raw TeX first; once KaTeX has loaded, the cut is measured again on the typeset maths
    if (!mathReady && hasMath(coreText)) loadKatex().then(() => { mathReady = true; if (activeNote === note) renderNote(note); });
  }
  sheetEl.innerHTML = renderSheetHtml(note, note ? rest : null);
  sheetEl.scrollTop = 0;
  const more = !note || !!sheetEl.textContent.trim() || !!sheetEl.querySelector('figure, img, svg');
  if (foldBtn) foldBtn.disabled = !more;
  // the box's maths is never swapped in after measuring (that grew it past its cut); the re-cut above handles it
  if (state.unfolded) typeset(sheetEl);
}

function setUnfolded(next, opts = {}) {
  const target = !!next;
  if (target && !activeNote && !lastHoverNote) {
    // Allow opening even on empty note so user sees hint, or render current state.
  }
  state.unfolded = target;
  if (state.unfolded) {
    hidePeek();
    syncSheetPosition();
    if (opts.liveHeight && sheetEl) {
      sheetEl.style.maxHeight = `${Math.round(opts.liveHeight)}px`;
    } else if (sheetEl) {
      sheetEl.style.maxHeight = '';
    }
    syncBodyClasses();
    typeset(sheetEl);
  } else {
    if (sheetEl) sheetEl.style.maxHeight = '';
    syncBodyClasses();
  }
}

function hidePeek() {
  if (!peekEl) return;
  peekEl.style.display = 'none';
  peekEl.innerHTML = '';
}

function rectsOverlap(a, b) {
  return !(a.right <= b.left || a.left >= b.right || a.bottom <= b.top || a.top >= b.bottom);
}

function getAvoidElement(target) {
  if (!target || !target.closest) return target;
  return target.closest('.f, .a-param, .p7-field, .nx-bar-ctl, .ck, button, .b, .nx-tab, .nx-chip, .nx-list-item, .nx-combo, input, select, textarea') || target;
}

function positionPeek(target) {
  if (!peekEl || !target || !target.isConnected) { hidePeek(); return; }
  const margin = 8;
  const gap = 10;
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const usableRight = vw - margin;
  const usableBottom = vh - margin;

  peekEl.style.visibility = 'hidden';
  peekEl.style.display = 'block';
  peekEl.style.maxWidth = `${Math.max(180, Math.min(360, usableRight - margin))}px`;

  const pkW = peekEl.offsetWidth || 240;
  const pkH = peekEl.offsetHeight || 56;

  let avoidEl = getAvoidElement(target);
  let avoidRect = avoidEl.getBoundingClientRect();
  const targetRect = target.getBoundingClientRect();
  if (avoidRect.height > vh * 0.48 || avoidRect.width > vw * 0.72) {
    avoidRect = targetRect;
  }
  const dockRect = dockEl && dockEl.offsetWidth && dockEl.offsetHeight
    ? dockEl.getBoundingClientRect()
    : null;

  const clampX = x => Math.max(margin, Math.min(x, usableRight - pkW));
  const clampY = y => Math.max(margin, Math.min(y, usableBottom - pkH));

  const candidates = [
    { left: clampX(avoidRect.left), top: avoidRect.bottom + gap },
    { left: clampX(avoidRect.left), top: avoidRect.top - pkH - gap },
    { left: avoidRect.right + gap, top: clampY(avoidRect.top) },
    { left: avoidRect.left - pkW - gap, top: clampY(avoidRect.top) },
  ];

  const isInside = r => r.left >= margin && r.top >= margin && r.right <= usableRight && r.bottom <= usableBottom;
  const boxOf = c => ({ left: c.left, top: c.top, right: c.left + pkW, bottom: c.top + pkH });

  let chosen = null;
  for (const cand of candidates) {
    const box = boxOf(cand);
    const hitDock = dockRect && rectsOverlap(box, dockRect);
    if (isInside(box) && !rectsOverlap(box, avoidRect) && !rectsOverlap(box, targetRect) && !hitDock) {
      chosen = cand;
      break;
    }
  }

  if (!chosen) {
    let bestScore = -Infinity;
    for (const cand of candidates) {
      const box = boxOf(cand);
      if (rectsOverlap(box, avoidRect) || rectsOverlap(box, targetRect)) continue;
      if (dockRect && rectsOverlap(box, dockRect)) continue;
      const visW = Math.max(0, Math.min(box.right, usableRight) - Math.max(box.left, margin));
      const visH = Math.max(0, Math.min(box.bottom, usableBottom) - Math.max(box.top, margin));
      const area = visW * visH;
      if (area > bestScore) { bestScore = area; chosen = cand; }
    }
  }

  if (!chosen) {
    const aboveTop = targetRect.top - pkH - gap;
    const belowTop = targetRect.bottom + gap;
    chosen = {
      left: clampX(targetRect.left),
      top: belowTop + pkH <= usableBottom ? belowTop : (aboveTop >= margin ? aboveTop : Math.max(margin, usableBottom - pkH)),
    };
    const finalBox = boxOf(chosen);
    if (rectsOverlap(finalBox, targetRect)) {
      hidePeek();
      return;
    }
  }

  peekEl.style.left = `${Math.round(chosen.left)}px`;
  peekEl.style.top = `${Math.round(chosen.top)}px`;
  peekEl.style.visibility = 'visible';
}

function showPeek(note, target) {
  if (!peekEl || state.unfolded || !state.peek || !note || !target) {
    hidePeek();
    return;
  }
  const coreSrc = note.core || note.body || '';
  if (!coreSrc) { hidePeek(); return; }
  peekEl.innerHTML = `<div class="nx-peek-core">${renderRichMarkdown(coreSrc)}</div>`;
  positionPeek(target);
  typeset(peekEl).then(() => {
    if (peekEl.style.display !== 'none' && lastTarget === target && state.peek && !state.unfolded) {
      positionPeek(target);
    }
  });
}

function handleTarget(rawTarget) {
  if (!rawTarget || (rawTarget.closest && rawTarget.closest('#nx-dock, #nx-peek'))) return;
  if (state.unfolded) return;
  const target = findHoverTarget(rawTarget);
  if (!target) {
    lastTarget = null;
    hidePeek();
    return;
  }
  const note = resolveDockNote(target);
  if (!note) {
    lastTarget = null;
    hidePeek();
    return;
  }
  lastTarget = target;
  lastHoverNote = note;
  if (!state.frozen && (!activeNote || activeNote.id !== note.id)) {
    renderNote(note);
  }
  if (state.peek) {
    showPeek(note, target);
  } else {
    hidePeek();
  }
}

function toggleFreeze(explicitNote = null) {
  if (state.frozen && !explicitNote) {
    state.frozen = false;
    state.frozenNote = null;
    saveState();
    syncBodyClasses();
    renderNote(lastHoverNote || activeNote || null);
    return;
  }

  const targetNote = explicitNote || activeNote || lastHoverNote;
  if (explicitNote && state.frozen && state.frozenNote?.id === explicitNote.id) {
    state.frozen = false;
    state.frozenNote = null;
    saveState();
    syncBodyClasses();
    renderNote(explicitNote);
    return;
  }
  if (!targetNote) return;

  state.frozen = true;
  state.frozenNote = targetNote;
  saveState();
  syncBodyClasses();
  renderNote(targetNote);
}

function execCopySync(text) {
  const prev = document.activeElement;
  const ta = document.createElement('textarea');
  ta.value = text;
  ta.setAttribute('readonly', '');
  ta.style.cssText = 'position:fixed;left:-9999px;top:0;opacity:0;';
  document.body.appendChild(ta);
  try {
    ta.focus({ preventScroll: true });
    ta.select();
    ta.setSelectionRange(0, text.length);
    return !!document.execCommand('copy');
  } catch {
    return false;
  } finally {
    ta.remove();
    try { if (prev && prev !== document.body && prev.focus) prev.focus({ preventScroll: true }); } catch {}
  }
}

async function copyActiveNote() {
  const note = activeNote || state.frozenNote;
  if (!note) return;
  const text = note.rawMarkdown || note.core || note.title || '';
  if (!text) return;
  let ok = execCopySync(text);
  if (!ok) {
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
        ok = true;
      }
    } catch {}
  }
  if (ok && copyBtn) {
    clearTimeout(copyTimer);
    copyBtn.classList.add('copied');
    copyBtn.textContent = 'Copied';
    copyTimer = setTimeout(() => {
      copyBtn.classList.remove('copied');
      copyBtn.textContent = 'Copy';
    }, 1200);
  }
}

function togglePeek() {
  state.peek = !state.peek;
  if (!state.peek) hidePeek();
  else if (!state.unfolded && lastTarget && lastHoverNote) showPeek(lastHoverNote, lastTarget);
  saveState();
  syncBodyClasses();
}

function attachStripInteraction() {
  if (!stripEl) return;
  let pointerId = null;
  let startY = 0;
  let wasOpen = false;
  let dragged = false;

  const reset = () => {
    pointerId = null;
    window.removeEventListener('pointermove', onMove);
    window.removeEventListener('pointerup', onUp);
    window.removeEventListener('pointercancel', onUp);
  };

  const onMove = (e) => {
    if (pointerId === null || e.pointerId !== pointerId) return;
    const dy = e.clientY - startY;
    if (!wasOpen && dy > 12) {
      dragged = true;
      setUnfolded(true, { liveHeight: Math.min(window.innerHeight * 0.7, Math.max(150, 140 + dy * 2.2)) });
    } else if (wasOpen && dy < -14) {
      dragged = true;
      setUnfolded(false);
    } else if (dragged && !wasOpen && dy <= 10) {
      setUnfolded(false);
    }
  };

  const onUp = (e) => {
    if (pointerId === null || e.pointerId !== pointerId) return;
    const dy = e.clientY - startY;
    const didDrag = dragged;
    reset();
    if (sheetEl) sheetEl.style.maxHeight = '';
    if (didDrag) {
      if (!wasOpen && dy < 12) {
        setUnfolded(false);
      } else if (!wasOpen) {
        setUnfolded(true);
        suppressNextOutsideClick = true;
        setTimeout(() => { suppressNextOutsideClick = false; }, 0);
      }
      return;
    }
    if (Math.abs(dy) <= 6) {
      setUnfolded(!state.unfolded);
      suppressNextOutsideClick = true;
      setTimeout(() => { suppressNextOutsideClick = false; }, 0);
    }
  };

  stripEl.addEventListener('pointerdown', (e) => {
    if (e.button !== 0) return;
    if (e.target.closest('.nx-info-ctl, a, button')) return;
    pointerId = e.pointerId;
    startY = e.clientY;
    wasOpen = state.unfolded;
    dragged = false;
    try { stripEl.setPointerCapture(e.pointerId); } catch {}
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    window.addEventListener('pointercancel', onUp);
    e.preventDefault();
  });
}

function buildDom() {
  const bars = document.getElementById('bars');
  const mountHost = bars || document.getElementById('app');
  if (!mountHost) return false;
  if (document.getElementById('nx-dock')) return true;

  freezeBtn = h('button', {
    type: 'button',
    class: 'nx-info-btn',
    'data-act': 'freeze',
    'aria-pressed': 'false',
    title: 'Freeze current note (also click any underlined label)',
  }, 'Freeze');

  copyBtn = h('button', {
    type: 'button',
    class: 'nx-info-btn',
    'data-act': 'copy',
    disabled: 'disabled',
    title: 'Copy full note Markdown',
  }, 'Copy');

  peekBtn = h('button', {
    type: 'button',
    class: 'nx-info-btn',
    'data-act': 'peek',
    'aria-pressed': 'false',
    title: 'Peek: show only the core sentence beside hovered controls',
  }, 'Peek');

  foldBtn = h('button', {
    type: 'button',
    class: 'nx-info-btn nx-info-fold',
    'data-act': 'unfold',
    'aria-expanded': 'false',
    title: 'Unfold / fold full note (Esc)',
  }, '▾');

  titleEl = h('span', { class: 'tt-h', id: 'nx-info-title' }, 'Info');
  optEl = h('span', { class: 'nx-info-opt', hidden: true });
  rangeEl = h('span', { class: 'nx-info-range', hidden: true });

  const headEl = h('div', { class: 'nx-info-head' },
    h('span', { class: 'nx-info-dot', 'aria-hidden': 'true' }),
    titleEl,
    optEl,
    rangeEl,
    h('div', { class: 'nx-info-ctl' }, copyBtn, peekBtn, foldBtn),
  );

  coreEl = h('div', { id: 'nx-info-core', class: 'nx-info-core is-empty' });
  const gripEl = h('div', { class: 'nx-info-grip', 'aria-hidden': 'true' });

  stripEl = h('div', {
    class: 'nx-info-strip',
    title: 'Click or drag down to unfold the full note',
  }, headEl, coreEl, gripEl);

  sheetEl = h('div', {
    id: 'nx-info-sheet',
    class: 'nx-info-sheet nx-scroll',
    hidden: true,
    role: 'region',
    'aria-label': 'Full control note',
  });

  dockEl = h('aside', {
    id: 'nx-dock',
    class: 'nx-dock',
    'aria-label': 'Control note',
    'aria-expanded': 'false',
  }, stripEl, sheetEl);

  mountHost.appendChild(dockEl);

  const layer = document.getElementById('layer') || document.body;
  peekEl = h('div', {
    id: 'nx-peek',
    class: 'nx-peek',
    role: 'tooltip',
    'aria-live': 'polite',
  });
  peekEl.style.display = 'none';
  layer.appendChild(peekEl);

  copyBtn.addEventListener('click', (e) => { e.stopPropagation(); copyActiveNote(); });
  peekBtn.addEventListener('click', (e) => { e.stopPropagation(); togglePeek(); });
  foldBtn.addEventListener('click', (e) => { e.stopPropagation(); setUnfolded(!state.unfolded); });
  attachStripInteraction();
  return true;
}

function disabledTargetAt(e) {
  const box = e.target?.closest?.('.nx-bar-grp, .nx-barline, .f');
  if (!box) return null;
  const x = e.clientX, y = e.clientY;
  for (const el of box.querySelectorAll('[data-cid][disabled], button[disabled]')) {
    const r = el.getBoundingClientRect();
    if (r.width > 0 && r.height > 0 && x >= r.left && x <= r.right && y >= r.top && y <= r.bottom) {
      return el;
    }
  }
  return null;
}

function wireEvents() {
  const debouncedHover = debounce((target) => handleTarget(target), 100);

  document.addEventListener('mouseover', (e) => {
    if (state.unfolded) return;
    debouncedHover(findHoverTarget(e.target) ? e.target : (disabledTargetAt(e) || e.target));
  });

  document.addEventListener('mousemove', (e) => {
    if (state.unfolded) return;
    if (e.target?.closest?.('#bars, .nx-bar-grp, .f') && !findHoverTarget(e.target)) {
      const dis = disabledTargetAt(e);
      if (dis && dis !== lastTarget) debouncedHover(dis);
    }
  }, { passive: true });

  document.addEventListener('focusin', (e) => {
    if (e.target?.closest?.('#nx-dock, #nx-peek')) return;
    if (state.unfolded) setUnfolded(false);
    handleTarget(e.target);
  });

  document.addEventListener('click', (e) => {
    if (suppressNextOutsideClick) return;
    const infoLbl = e.target?.closest?.('.f-n.has-info, [data-dock-pin]');
    if (infoLbl) {
      const note = resolveDockNote(infoLbl);   // an underlined label opens its full note; Esc or a click outside folds it
      if (note) { renderNote(note); setUnfolded(true); }
      return;
    }
    if (state.unfolded && dockEl && !dockEl.contains(e.target)) {
      setUnfolded(false);
    }
  });

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      if (state.unfolded) setUnfolded(false);
      hidePeek();
    }
  });

  window.addEventListener('scroll', hidePeek, { capture: true, passive: true });
  window.addEventListener('blur', hidePeek);
  window.addEventListener('resize', () => {
    hidePeek();
    syncPlacement();
  });
  window.addEventListener('bistro:bars', () => requestAnimationFrame(syncPlacement));

  const bars = document.getElementById('bars');
  if (bars) {
    let rafId = 0;
    const schedule = () => {
      if (rafId) return;
      rafId = requestAnimationFrame(() => {
        rafId = 0;
        syncPlacement();
      });
    };
    if (typeof ResizeObserver !== 'undefined') {
      const ro = new ResizeObserver(schedule);
      ro.observe(bars);
      const m1 = document.getElementById('bar-model');
      const m2 = document.getElementById('bar-ctx');
      if (m1) ro.observe(m1);
      if (m2) ro.observe(m2);
    }
    if (typeof MutationObserver !== 'undefined') {
      const mo = new MutationObserver(schedule);
      mo.observe(bars, { childList: true, subtree: true, attributes: true, attributeFilter: ['hidden', 'class', 'style'] });
    }
  }

  onNotesLoaded(() => {
    const cur = state.frozen ? (state.frozenNote || activeNote) : activeNote;
    if (!cur?.key) return;
    const fresh = getNoteByKey(cur.key, cur.option || null);
    if (!fresh) return;
    const merged = {
      ...cur,
      core: fresh.core || cur.core,
      body: fresh.body || cur.body,
      typical: fresh.typical || cur.typical,
      source: fresh.source || cur.source,
      figures: fresh.figures?.length ? fresh.figures : (cur.figures || []),
    };
    if (state.frozen) {
      state.frozenNote = merged;
      saveState();
    }
    renderNote(merged);
  });
}

export function initDock() {
  if (booted) return;
  booted = true;
  ensureCss();
  disableLegacyTip();
  loadState();

  const mount = () => {
    disableLegacyTip();
    if (!buildDom()) return;
    syncBodyClasses();
    renderNote(state.frozen ? state.frozenNote : null);
    wireEvents();
    requestAnimationFrame(syncPlacement);
    // the gist is measured: cut it again when the box changes size or the note face finishes loading
    let size = '';
    new ResizeObserver(() => {
      const s = `${coreEl.clientWidth}x${coreEl.clientHeight}`;
      if (s !== size) { size = s; if (activeNote) renderNote(activeNote); }
    }).observe(coreEl);
    document.fonts?.addEventListener?.('loadingdone', () => { fontEpoch++; if (activeNote) renderNote(activeNote); });
    // notes are full of maths: load KaTeX while idle, so a gist is measured on typeset maths from the first hover
    (window.requestIdleCallback || (f => setTimeout(f, 400)))(() => loadKatex().then(() => {
      mathReady = true; if (activeNote) renderNote(activeNote);
    }));
  };

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', mount, { once: true });
  } else {
    mount();
  }
}
