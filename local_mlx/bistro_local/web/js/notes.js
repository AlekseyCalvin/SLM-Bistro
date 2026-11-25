// Documentation lookup and R4 {core, md, typical, source, options} normalization.
import { S, prop, type } from './core.js';
import { initDock } from './dock.js';

export const slug = s => String(s || '').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');

let notes = {}, atelier = [], loading = null, loaded = false;
const listeners = new Set();

export function onNotesLoaded(fn) {
  if (loaded) { try { fn(); } catch {} return () => {}; }
  listeners.add(fn);
  return () => listeners.delete(fn);
}

export function loadNotes() {
  initDock();
  if (!loading) {
    loading = Promise.all([
      fetch('/web/notes.json').then(r => (r.ok ? r.json() : {})).catch(() => ({})),
      fetch('/api/train/catalog').then(r => (r.ok ? r.json() : {})).catch(() => ({})),
    ]).then(([n, c]) => {
      notes = n || {};
      atelier = c?.fields || [];
      loaded = true;
      for (const fn of [...listeners]) { try { fn(); } catch {} }
      listeners.clear();
    });
  }
  return loading;
}

function moduleOf(id) {
  for (const m of S.schema?.modules || []) {
    const ids = [
      ...(m.stage || []), ...(m.primary || []), ...(m.bar || []), ...(m.composer || []),
      ...(m.sections || []).flatMap(s => [...(s.outputs || []), ...(s.pages || []).flatMap(p => p.items || [])]),
    ];
    if (ids.includes(+id)) return m.key;
  }
  return 'frame';
}

export function noteKey(id) {
  if (prop(id, 'note_key')) return prop(id, 'note_key');
  if (+id >= 900000 && +id < 960000) {
    const f = atelier[+id - 900000];
    if (f) return 'atelier.' + f.key;
  }
  return moduleOf(id) + '.' + slug(prop(id, 'label') || prop(id, 'value'));
}

const GREEK = { α: '\\alpha', β: '\\beta', Δ: '\\Delta', λ: '\\lambda', ρ: '\\rho' };

function cleanVarMath(text) {
  if (!text) return '';
  // Preserve code spans/blocks and markdown links while converting legacy bold single-letter math.
  const keep = [];
  const stash = s => `\u0000${keep.push(s) - 1}\u0000`;
  let s = String(text)
    .replace(/```[\s\S]*?```/g, m => stash(m))
    .replace(/`[^`]*`/g, m => stash(m))
    .replace(/\]\([^)]*\)/g, m => stash(m));
  s = s.replace(/\*\*([A-Za-zαβΔλρ])\*\*/g, (_, v) => '$' + (GREEK[v] || v) + '$');
  return s.replace(/\u0000(\d+)\u0000/g, (_, i) => keep[+i]);
}

function stripMetaPrefix(s, re) {
  return String(s || '').trim().replace(re, '').trim();
}

export function linkifySource(src) {
  const s = stripMetaPrefix(src, /^Source:\s*/i);
  if (!s) return '';
  const keep = [];
  const stash = m => `\u0000${keep.push(m) - 1}\u0000`;
  const masked = s
    .replace(/`[^`]*`/g, stash)
    .replace(/\[[^\]]*\]\([^)]+\)/g, stash);
  const linked = masked.replace(/(^|[\s(—·,;])(https?:\/\/[^\s)>,;]+)/g, (_, pre, url) => {
    const clean = url.replace(/[.,;!?]+$/, '');
    const trail = url.slice(clean.length);
    return `${pre}[${clean}](${clean})${trail}`;
  });
  return linked.replace(/\u0000(\d+)\u0000/g, (_, i) => keep[+i]);
}

function normalizeFigures(raw) {
  const list = Array.isArray(raw) ? raw : raw ? [raw] : [];
  const out = [];
  for (const item of list) {
    if (!item) continue;
    if (typeof item === 'string') {
      const s = item.trim();
      if (s.startsWith('<svg')) out.push({ svg: s });
      else if (s) out.push({ src: s });
    } else if (typeof item === 'object') {
      if (item.svg || item.src || item.html) {
        out.push({
          svg: item.svg || '',
          src: item.src || '',
          alt: item.alt || item.caption || '',
          caption: item.caption || '',
        });
      }
    }
  }
  return out;
}

function extractInlineMeta(text) {
  const lines = String(text || '').replace(/\r\n?/g, '\n').split('\n');
  let typical = '', source = '';
  const bodyLines = [];
  for (const line of lines) {
    const trimmed = line.trim();
    if (/^Typical:\s*/i.test(trimmed) && !typical) {
      typical = stripMetaPrefix(trimmed, /^Typical:\s*/i);
    } else if (/^Source:\s*/i.test(trimmed) && !source) {
      source = stripMetaPrefix(trimmed, /^Source:\s*/i);
    } else {
      bodyLines.push(line);
    }
  }
  const cleanText = bodyLines.join('\n').replace(/\n{3,}/g, '\n\n').trim();
  return { text: cleanText, typical, source };
}

export function normalizeNote(raw, extra = {}) {
  if (!raw) return null;
  if (extra.option != null && typeof raw === 'object' && raw.options?.[extra.option] != null) {
    return normalizeNote(raw.options[extra.option], {
      key: extra.key || raw.key || '',
      option: extra.option,
      typical: '',
      source: '',
    });
  }
  let core = '', body = '', typical = '', source = '', figures = [];

  if (typeof raw === 'string') {
    const parsed = extractInlineMeta(raw);
    const paras = parsed.text ? parsed.text.split(/\n\s*\n/).map(p => p.trim()).filter(Boolean) : [];
    core = paras[0] || '';
    body = paras.slice(1).join('\n\n');
    typical = parsed.typical;
    source = parsed.source;
  } else if (typeof raw === 'object') {
    const hasExplicitCore = typeof raw.core === 'string' && raw.core.trim().length > 0;
    const rawCore = hasExplicitCore ? raw.core.trim() : '';
    const rawMd = typeof raw.md === 'string' ? raw.md.trim() : '';
    typical = stripMetaPrefix(raw.typical || '', /^Typical:\s*/i);
    source = stripMetaPrefix(raw.source || '', /^Source:\s*/i);
    figures = normalizeFigures(raw.figures ?? raw.figure);

    if (hasExplicitCore) {
      core = rawCore;
      if (rawMd && rawMd !== rawCore) {
        body = rawMd.startsWith(rawCore) ? rawMd.slice(rawCore.length).trim() : rawMd;
      }
    } else if (rawMd) {
      const parsed = extractInlineMeta(rawMd);
      if (parsed.typical && !typical) typical = parsed.typical;
      if (parsed.source && !source) source = parsed.source;
      const paras = parsed.text ? parsed.text.split(/\n\s*\n/).map(p => p.trim()).filter(Boolean) : [];
      core = paras[0] || '';
      body = paras.slice(1).join('\n\n');
    }
  }

  core = cleanVarMath(core);
  body = cleanVarMath(body);
  typical = cleanVarMath(typical || stripMetaPrefix(extra.typical || '', /^Typical:\s*/i));
  source = stripMetaPrefix(source || extra.source || '', /^Source:\s*/i);
  const fullMd = body ? (core ? `${core}\n\n${body}` : body) : core;

  return {
    key: extra.key || raw.key || '',
    option: extra.option ?? raw.option ?? null,
    core,
    body,
    md: fullMd,
    typical,
    source,
    figures,
  };
}

export function getNoteByKey(key, option = null) {
  if (!key) return null;
  const n = notes[key];
  if (!n) return null;
  if (option != null && n.options?.[option] != null) {
    return normalizeNote(n.options[option], { key, option, typical: '', source: '' });
  }
  return normalizeNote(n, { key });
}

export function noteFor(el) {
  if (!el) return null;
  const id = el.dataset.noteId || el.closest('[data-cid]')?.dataset.cid;
  const key = el.dataset.note || (id != null ? noteKey(id) : '');
  const option = el.dataset.noteOption ?? null;
  return getNoteByKey(key, option);
}

// A group's internal field inventory is not a keyboard shortcut (the old ATELIER data-keys collision).
export const shortcutKeys = el => (el?.dataset?.keys || '').split(/\s+/).filter(k => /^(?:[A-Za-z0-9]|⌘|⌃|⌥|⇧|\\)$/.test(k));

function labelOf(el, cid) {
  if (!el) return '';
  if (el.dataset.tiph) return el.dataset.tiph.trim();
  if (cid != null && S.comps?.[+cid]) {
    const l = prop(+cid, 'label');
    if (l) return String(l).trim();
    if (type(+cid) === 'button') {
      const v = prop(+cid, 'value');
      if (v) return String(v).trim();
    }
  }
  const fld = el.closest('.f, .a-param, .p7-field');
  const fn = fld?.querySelector('.f-n, .ck-t, .a-param-title');
  if (fn?.dataset?.tiph) return fn.dataset.tiph.trim();
  if (fn?.textContent?.trim()) return fn.textContent.trim();
  if (el.classList.contains('nx-rail-i')) return el.textContent.trim();
  if (el.classList.contains('nx-tab')) return el.textContent.trim();
  if (el.tagName === 'BUTTON') return el.textContent.trim();
  return '';
}

function buildCopyMarkdown(note) {
  const lines = [];
  if (note.title) {
    lines.push(`### ${note.title}${note.option ? ` (${note.option})` : ''}`);
  } else if (note.key) {
    lines.push(`### ${note.key}${note.option ? ` (${note.option})` : ''}`);
  }
  if (note.core) lines.push(note.core);
  if (note.body) lines.push(note.body);
  if (note.range) lines.push(`Range: ${note.range}`);
  if (note.typical) lines.push(`Typical: ${note.typical}`);
  if (note.source) lines.push(`Source: ${note.source}`);
  if (note.keys?.length) lines.push(`Shortcut: ${note.keys.join(' ')}`);
  return lines.join('\n\n');
}

export function findHoverTarget(rawTarget) {
  if (!rawTarget || !rawTarget.closest) return null;
  if (rawTarget.closest('#nx-dock, #nx-peek')) return null;

  // 1. Sub-controls inside a field (e.g. .f-reset, .pick, .a-method) with their own explicit note/tip.
  const explicit = rawTarget.closest('[data-note],[data-note-id],[data-tipmd],[data-tip],[data-tip2],[data-keys]');
  const fieldWrap = rawTarget.closest('.f[data-cid], .f[data-note], .a-param, .p7-field, .nx-bar-ctl[data-cid]');

  if (explicit) {
    if (explicit.dataset.keys && !shortcutKeys(explicit).length
        && !explicit.dataset.tipmd && !explicit.dataset.tip && !explicit.dataset.tip2
        && !explicit.dataset.note && !explicit.dataset.noteId) {
      // Ignore ATELIER's group data-keys inventory; continue checking field/title below.
    } else {
      return explicit;
    }
  }

  // 2. Any interactive control inside a field wrapper (.f[data-cid] / .f[data-note] / .nx-bar-ctl[data-cid]) inherits its field note.
  if (fieldWrap) {
    const labelNode = fieldWrap.querySelector('[data-note-id], [data-note], [data-tipmd]');
    if (labelNode) return labelNode;
    if (fieldWrap.dataset.note || fieldWrap.dataset.cid) return fieldWrap;
  }

  // 2b. Standalone controls with data-cid (e.g. MENU / COURSE / composer buttons) backed by notes.json.
  const cidEl = rawTarget.closest('[data-cid]');
  if (cidEl && cidEl.dataset.cid && getNoteByKey(noteKey(cidEl.dataset.cid))) {
    return cidEl;
  }

  // 3. Plain title fallback on non-listbox, non-combo-value elements.
  const titled = rawTarget.closest('[title]');
  if (titled && !titled.closest('.nx-list') && titled.tagName !== 'IFRAME' && !titled.classList.contains('nx-combo-btn')) {
    if (titled.title) titled.dataset.tip2 = titled.title;
    titled.removeAttribute('title');
    return titled;
  }

  return null;
}

export function resolveDockNote(target) {
  if (!target) return null;

  // Distinguish sub-buttons (e.g., .f-reset or .pick) that carry data-tip without data-note/data-note-id
  // from their parent [data-cid] container so their own hint isn't overwritten by the parent field's note.
  const hasOwnNoteId = !!(target.dataset.note || target.dataset.noteId || target.dataset.noteOption);
  const hasOwnTip = !!(target.dataset.tip || target.dataset.tip2 || target.dataset.tipmd);
  const isSubTipOnly = hasOwnTip && !hasOwnNoteId && !target.dataset.cid;

  const cid = isSubTipOnly ? null : (target.dataset.noteId || target.closest('[data-cid]')?.dataset.cid || null);
  const key = isSubTipOnly ? '' : (target.dataset.note || target.closest('[data-note]')?.dataset.note || (cid != null ? noteKey(cid) : ''));
  const option = target.dataset.noteOption ?? null;

  let resolved = key ? getNoteByKey(key, option) : null;

  // Fallback to data-tipmd / data-tip / data-tip2 when notes.json lacks this key (or for sub-buttons).
  const rawTipMd = target.dataset.tipmd || '';
  const rawPlain = target.dataset.tip || target.dataset.tip2 || '';
  const live = target.dataset.noteLive || '';
  const range = (!isSubTipOnly && (target.dataset.tiprange || target.closest('.f')?.querySelector('[data-tiprange]')?.dataset.tiprange)) || '';
  const keys = shortcutKeys(target);

  if (!resolved) {
    if (rawTipMd) {
      resolved = normalizeNote(rawTipMd, { key, option });
    } else if (rawPlain) {
      resolved = normalizeNote({ core: rawPlain, md: rawPlain }, { key, option });
    } else if (keys.length) {
      const lbl = labelOf(target, cid);
      const fallback = lbl ? `Shortcut for **${lbl}**.` : 'Keyboard shortcut.';
      resolved = normalizeNote({ core: fallback, md: fallback }, { key, option });
    }
  }

  if (!resolved || (!resolved.core && !resolved.body && !resolved.typical && !resolved.source && !keys.length)) {
    return null;
  }

  const title = option && target.classList.contains('nx-list-item')
    ? (labelOf(target, cid) || key)
    : (labelOf(target, cid) || (option ? `${key} · ${option}` : ''));

  const note = {
    id: [resolved.key || key || title, option || '', rawPlain || '', rawTipMd || '', live, keys.join('+')].join('::'),
    key: resolved.key || key || '',
    title: title || (option ? String(option) : '') || (resolved.key || ''),
    option: option || (target.getAttribute('role') === 'option' ? target.textContent.trim() : null),
    core: live || resolved.core,
    body: [live && resolved.core, resolved.body].filter(Boolean).join('\n\n'),
    typical: resolved.typical,
    source: resolved.source,
    range,
    keys,
    figures: resolved.figures || [],
  };
  note.rawMarkdown = buildCopyMarkdown(note);
  return note;
}
