// Control renderers. Each takes a component id and a scope; values stay in the store, so a control can be drawn
// in several places at once. Explanations live in hover text only, never as captions under a control.
import { S, h, get, set, prop, type, watch, trigger, has, apply, equal, debounce, ICON, esc, api, shown, store } from './core.js';
import { md, typeset, hasMath } from './md.js';
import { pickPaths, fileData, fileUrl } from './native.js';
import { jsonControl, NAMES } from './jsonform.js';
import { noteKey } from './notes.js';
import { buttonRole } from './roles.js';

export function scope() {
  const offs = [];
  return { add: f => offs.push(f), watch: (id, fn) => offs.push(watch(id, fn)), dispose: () => { offs.splice(0).forEach(f => { try { f(); } catch {} }); } };
}

const SHORT = {
  'Quantize Loaded Model (and Push if checked)': 'Quantize · push', 'Inspect Dataset & View Specific Row #': 'Inspect dataset',
  'Train Adapter on CPU ▶': 'Train ▶', 'Run Empirical Optimizer Trajectory Race ◈': 'Race optimizers ◈',
  'Run Calibrated Decision Prediction ▶': 'Predict ▶', 'Inspect checkpoint modules (no download)': 'Inspect modules',
  'Test with openai · anthropic · ollama': 'Test clients', 'Steer Chat with Feature': 'Steer chat', 'Steer Chat with Edit': 'Steer chat',
  'Steer Chat Along Path': 'Steer chat', 'Generate Original vs Steered': 'Compare', 'Preview Steered Continuations': 'Preview',
  'Compute & Attach Steering': 'Attach steering', 'Detach All Steering': 'Detach all', 'Attach / Mix Adapter(s)': 'Attach',
  'Detach Adapters': 'Detach', 'Collect Activations & Evaluate': 'Collect · evaluate', 'Compare Manifold vs Linear Paths': 'Compare paths',
  'Read Manifold with Loaded SAE': 'Read with SAE', 'Load Adapter into BISTRO Chat': 'Use in chat', 'Push Last Trained SAE to Hub': 'Push SAE',
  'Create dataset · add to library': 'Create dataset', 'Download Chat History': 'Download', 'Use these passages in chat': 'Use in chat',
  'Forget Attention Measurements': 'Forget measurements', 'Build / Update Native Layer': 'Build layer', 'Check Claims (AR Ablation)': 'Check claims',
  'Apply Retrieval to Chat': 'Use in chat', 'Build / Replace Index': 'Build index', 'Use Current Conversation': 'From chat',
  'Generate Typed Output': 'Generate', 'Insert Example Schema': 'Example schema', "Model's Call Format": 'Call format',
  'Install / Update llama.cpp': 'Install llama.cpp', 'Roll Back Library Update': 'Roll back', 'Hot-Swap to Bistro': 'Use in chat',
  'Back up saved Course now': 'Back up now', 'Build / update embeddings': 'Build embeddings', 'Find Models on This Computer': 'Find on this computer',
  'Find models on this computer': 'Find on this computer', 'Add locally · no download': 'Add locally',
};
export const displayText = s => String(s ?? '').replace(/^native$/i, 'Multimodal').replace(/native layer/gi, 'multimodal environment').replace(/native\s*\(model['’]s own\)/gi, "Model's own").replace(/native multimodal/gi, 'Multimodal').replace(/native runtime/gi, 'Multimodal runtime').replace(/native python/gi, 'Multimodal Python').replace(/\bnative\b/gi, "model's own").replace(/[\u{1F300}-\u{1FAFF}\uFE0F]/gu, '').trim();
export const shortLabel = s => displayText(SHORT[s] || s);

// labels stay short and one line; the full original label heads the hover text
const LABEL = {
  'Atelier TensorBoard, Row Inspector, Checkpoint & Training Log': 'Training log',
  'Active Model & Reasoning Telemetry': 'Active model', 'Use this plan instead of On-Load Quantization': 'Use this plan on load',
};
export const fullLabel = id => prop(id, 'label') || '';
export function label(id) {
  const l = fullLabel(id);
  if (NAMES[l]) return displayText(NAMES[l]);
  if (LABEL[l]) return LABEL[l];
  if (/Dataset Preview/.test(l)) return 'Dataset preview';
  if (l.length > 28) { const s = l.replace(/\s*\([^)]*\)\s*$/, ''); if (s.length >= 6) return s; }
  return displayText(l);
}
export function info(id) {
  const i = prop(id, 'info');
  return typeof i === 'string' ? i.trim() : '';
}
function tipAttrs(id) {
  const t = info(id);
  const a = { 'data-note-id': id }; 
  if (t) { a['data-tipmd'] = t; a['data-tiph'] = fullLabel(id); }
  else if (fullLabel(id) !== label(id)) a['data-tip'] = fullLabel(id);
  const t2 = type(id);
  if (t2 === 'slider' || t2 === 'number') {
    const lo = prop(id, 'minimum'), hi = prop(id, 'maximum');
    if (lo != null && hi != null) a['data-tiprange'] = `${lo} … ${hi}${prop(id, 'step') != null ? ' · step ' + prop(id, 'step') : ''}`;
  }
  return a;
}

const promptLike = id => /prompt|template|input text|second text|third text|context text|question|rewrite|instruction/i.test(fullLabel(id)) && !/preset|mode|position|tokens|limit|repo|model|seed|temperature|through|read|continue/i.test(fullLabel(id));
const wideLabel = id => /repo|folder|path|checkpoint|dataset|template|listen|address|url|model|adapter|preset/i.test(fullLabel(id));
const wideDropLabel = id => wideLabel(id) || /recipe|architecture|distribution|source|entry|schedule|gguf|oracle|quant|scheme|draft/i.test(fullLabel(id));
const FULL = new Set(['textbox', 'code', 'html', 'markdown', 'dataframe', 'gallery', 'file', 'checkboxgroup', 'chatbot', 'image', 'audio', 'video']);
export function isWide(id) {
  const t = type(id);
  if (t === 'textbox') return (prop(id, 'lines') || 1) > 1 || promptLike(id) || wideLabel(id) || !!S.schema.pickers[id] || !interactive(id) || (prop(id, 'elem_classes') || []).includes('nx-status');
  if (t === 'dropdown') return !!S.schema.pickers[id] || wideDropLabel(id) || choices(id).some(c => String(c.l || '').length > 20) || String(get(id) || '').length > 20;
  if (t === 'radio') return (prop(id, 'choices') || []).length > 3;
  return FULL.has(t);
}

// Keep single-line controls strictly one line: give wide/panel room first, or step down to .8rem before clipping.
function attachSingleFit(el, sc) {
  let busy = false;
  const fit = () => {
    if (busy || !el.isConnected || el.clientWidth < 16) return;
    busy = true;
    try {
      el.classList.remove('fit-sm');
      if (el.scrollWidth <= el.clientWidth + 1) return;
      const fld = el.closest('.f');
      if (fld && !fld.classList.contains('wide')) {
        if (fld.closest('.p7-nla-grid')) {
          if (el.classList.contains('nx-combo-btn')) fld.classList.add('wide');
          else if (!fld.classList.contains('fit-span2')) fld.classList.add('fit-span2');
          else fld.classList.add('wide');
        } else if (el.closest('.nx-grid, .p7-grid')) {
          fld.classList.add('wide');
        }
      }
      if (el.scrollWidth <= el.clientWidth + 1) return;
      const needPx = el.scrollWidth - el.clientWidth;
      if (needPx > 1) el.dispatchEvent(new CustomEvent('bistro:fitwidth', { bubbles: true, detail: { needPx: Math.ceil(needPx), el } }));
      if (el.scrollWidth > el.clientWidth + 1) el.classList.add('fit-sm');
    } finally { busy = false; }
  };
  el._bistroFitLine = fit;
  let lastW = -1;
  const ro = new ResizeObserver(entries => {
    const w = entries[0].contentRect.width;
    if (Math.abs(w - lastW) < 1) return;
    lastW = w; fit();
  });
  ro.observe(el);
  sc.add(() => ro.disconnect());
  return () => requestAnimationFrame(fit);
}

export function persistTaHeight(el, key, sc) {
  const k = 'ta.' + key;
  const saved = store(k);
  if (typeof saved === 'number' && saved >= 64) el.style.height = saved + 'px';
  let armed = false, baseH = 0;
  const onDown = () => { armed = true; baseH = el.offsetHeight; };
  const onUp = () => {
    if (!armed) return;
    armed = false;
    const hNow = Math.round(el.offsetHeight);
    if (el.style.height && Math.abs(hNow - baseH) >= 2 && hNow >= 64) store(k, hNow);
  };
  el.addEventListener('pointerdown', onDown);
  window.addEventListener('pointerup', onUp);
  el.addEventListener('dblclick', e => {
    if (e.offsetY > el.clientHeight - 16 && e.offsetX > el.clientWidth - 16) {
      el.style.height = '';
      try { localStorage.removeItem('nx.' + k); } catch {}
    }
  });
  sc.add(() => window.removeEventListener('pointerup', onUp));
}

// ── field: label row + control ─────────────────────────────────────────────────────────────────────────────────
export function field(id, sc, o = {}) {
  const t = type(id);
  const wrap = h('div', { class: 'f f-' + t + (o.wide ?? isWide(id) ? ' wide' : ''), 'data-cid': id });
  const ctl = control(id, sc, o);
  if (!ctl) return null;
  const lab = label(id);
  const bare = ['button', 'checkbox', 'html', 'markdown', 'timer', 'state'].includes(t) || prop(id, 'show_label') === false && !lab || o.bare;
  if (!bare && lab) {
    const name = h('span', { class: 'f-n' + (info(id) ? ' has-info' : ''), ...tipAttrs(id) }, lab);
    const reset = h('button', { class: 'f-reset', html: ICON.reset, 'data-tip': 'Back to default', onclick: () => set(id, S.def[id], { user: true }) });
    wrap.append(h('div', { class: 'f-l' }, name, h('span', { class: 'f-sp' }), reset));
  }
  wrap.append(ctl);
  const sync = () => {
    wrap.classList.toggle('hide', !shown(id));
    const ch = 'value' in (S.comps[id]?.p || {}) && interactive(id) && !['button', 'html', 'markdown'].includes(t) && !equal(get(id), S.def[id]);
    wrap.classList.toggle('changed', !!ch);
  };
  sync();
  sc.watch(id, sync);
  return wrap;
}

// Gradio's rule: a component no handler reads is an output, so it is not editable unless it says so
export function interactive(id) {
  const v = prop(id, 'interactive');
  if (v === false) return false;
  if (v == null && S.outOnly?.has(+id)) return false;
  return true;
}

export function control(id, sc, o = {}) {
  const t = type(id);
  const r = R[t];
  return r ? r(id, sc, o) : null;
}

// ── renderers ──────────────────────────────────────────────────────────────────────────────────────────────────
const R = {};

R.slider = (id, sc) => {
  const rng = h('input', { type: 'range', class: 'rng' });
  const num = h('input', { type: 'number', class: 'in num' });
  const cfg = () => {
    const lo = +(prop(id, 'minimum') ?? 0), hi = +(prop(id, 'maximum') ?? 100), st = prop(id, 'step') ?? 1;
    rng.min = lo; rng.max = hi; rng.step = st; num.step = st;
    rng.disabled = num.disabled = !interactive(id);
    const v = get(id) ?? lo;
    rng.value = v;
    if (document.activeElement !== num) num.value = v;
    rng.style.setProperty('--pct', `${hi > lo ? ((Math.min(Math.max(+v, lo), hi) - lo) / (hi - lo)) * 100 : 0}%`);
  };
  const val = x => { const st = prop(id, 'step') ?? 1; const n = +x; return Number.isInteger(+st) && Number.isInteger(n) ? n : +n.toFixed(6); };
  rng.addEventListener('input', () => { set(id, val(rng.value), { fire: false, src: rng }); num.value = rng.value; cfg(); });
  rng.addEventListener('change', () => { const v = val(rng.value); S.val[id] = undefined; set(id, v, { user: true }); trigger(id, 'release'); });
  num.addEventListener('change', () => { if (num.value === '') return; set(id, val(num.value), { user: true }); });
  cfg();
  sc.watch(id, cfg);
  return h('div', { class: 'sl' }, rng, num);
};

R.number = (id, sc) => {
  const num = h('input', { type: 'number', class: 'in' });
  const cfg = () => {
    if (prop(id, 'minimum') != null) num.min = prop(id, 'minimum');
    if (prop(id, 'maximum') != null) num.max = prop(id, 'maximum');
    num.step = prop(id, 'step') ?? 'any';
    num.disabled = !interactive(id);
    if (document.activeElement !== num) num.value = get(id) ?? '';
  };
  num.addEventListener('change', () => { const v = num.value === '' ? null : +num.value; set(id, v, { user: true }); });
  num.addEventListener('keydown', e => { if (e.key === 'Enter') trigger(id, 'submit'); });
  cfg(); sc.watch(id, cfg);
  return num;
};

R.checkbox = (id, sc) => {
  const box = h('input', { type: 'checkbox' });
  const lab = label(id);
  const text = h('span', { class: 'ck-t' + (info(id) ? ' has-info' : ''), ...tipAttrs(id) }, lab);
  const cfg = () => { box.checked = !!get(id); box.disabled = !interactive(id); text.textContent = label(id); };
  box.addEventListener('change', () => { set(id, box.checked, { user: true }); trigger(id, 'select'); });
  cfg(); sc.watch(id, cfg);
  return h('label', { class: 'ck' }, box, text);
};

// a choice is a value, [label, value], or [label, value, group, detail]: groups head the list, details sit at the right
function choices(id) {
  return (prop(id, 'choices') || []).map(c => Array.isArray(c) ? { l: displayText(c[0]), v: c[1], g: c[2] || '', d: c[3] || '' } : { l: displayText(c), v: c, g: '', d: '' });
}
export { choices };

R.radio = (id, sc) => {
  const seg = h('div', { class: 'seg', role: 'radiogroup' });
  const cfg = () => {
    seg.textContent = '';
    seg.classList.toggle('dis', !interactive(id));
    for (const c of choices(id)) {
      const b = h('button', { type: 'button', 'aria-pressed': equal(get(id), c.v) ? 'true' : 'false' }, c.l);
      b.onclick = () => { set(id, c.v, { user: true }); trigger(id, 'select'); };
      seg.append(b);
    }
  };
  cfg(); sc.watch(id, cfg);
  return seg;
};

R.checkboxgroup = (id, sc) => {
  const box = h('div', { class: 'chips' });
  const cfg = () => {
    box.textContent = '';
    const cur = get(id) || [];
    for (const c of choices(id)) {
      const on = cur.some(x => equal(x, c.v));
      const b = h('button', { type: 'button', 'aria-pressed': on ? 'true' : 'false' }, c.l);
      b.onclick = () => { if (!interactive(id)) return; const now = get(id) || []; set(id, on ? now.filter(x => !equal(x, c.v)) : [...now, c.v], { user: true }); };
      box.append(b);
    }
  };
  cfg(); sc.watch(id, cfg);
  return box;
};

// combobox: native-feeling list with filtering; custom values where the control allows them
R.dropdown = (id, sc) => {
  const wrap = h('div', { class: 'nx-combo' });
  const btn = h('button', { type: 'button', class: 'nx-combo-btn open', 'aria-haspopup': 'listbox', 'aria-expanded': 'false' });
  wrap.append(btn);
  const fit = attachSingleFit(btn, sc);
  const multi = () => !!prop(id, 'multiselect');
  const text = () => {
    const v = get(id);
    const ch = choices(id);
    const lab = x => (ch.find(c => equal(c.v, x)) || { l: x == null ? '' : String(x) }).l;
    if (multi()) return (v || []).map(lab).join(', ');
    return v == null || v === '' ? '' : lab(v);
  };
  const cfg = () => {
    const t = text();
    btn.innerHTML = t ? esc(t) : `<span class="ph">${esc(prop(id, 'placeholder') || (interactive(id) ? 'Choose…' : '—'))}</span>`;
    btn.title = t;
    btn.disabled = !interactive(id);
    fit();
  };
  btn.addEventListener('click', () => openList(id, btn));
  cfg(); sc.watch(id, cfg);
  if (S.schema.pickers[id]) wrap.append(pickButton(id));
  return wrap;
};

let openListEl = null;
export function openList(id, anchor, onPick, o = {}) {
  closeList();
  const ch = choices(id);
  const multi = !!prop(id, 'multiselect');
  const custom = !!prop(id, 'allow_custom_value');
  const r = anchor.getBoundingClientRect();
  const list = h('div', { class: 'nx-list' });
  const filter = h('input', { class: 'in', placeholder: custom ? 'Filter, or type a value…' : 'Filter…' });
  const ul = h('ul');
  let hl = 0, shown = [];
  const draw = () => {
    const q = filter.value.trim().toLowerCase();
    shown = ch.filter(c => !q || c.l.toLowerCase().includes(q) || String(c.v).toLowerCase().includes(q));
    ul.textContent = '';
    const cur = get(id);
    let g = null;
    shown.forEach((c, i) => {
      if (c.g && c.g !== g) { g = c.g; ul.append(h('li', { class: 'nx-list-g', role: 'presentation' }, c.g)); }
      const sel = multi ? (cur || []).some(x => equal(x, c.v)) : equal(cur, c.v);
      const li = h('li', { class: (sel ? 'sel ' : '') + (i === hl ? 'hl' : ''), role: 'option', 'aria-selected': String(sel), 'data-note-id': id, 'data-note-option': String(c.v) },
        c.d ? h('span', { class: 'nx-list-l' }, c.l) : c.l, c.d ? h('span', { class: 'nx-list-d' }, c.d) : null);
      li.onmousedown = e => { e.preventDefault(); pick(c.v); };
      ul.append(li);
    });
    if (custom && q && !shown.some(c => c.l.toLowerCase() === q)) {
      const li = h('li', { class: 'nx-list-custom' + (shown.length ? '' : ' hl') }, `Use “${filter.value.trim()}”`);
      li.onmousedown = e => { e.preventDefault(); pick(filter.value.trim()); };
      ul.append(li);
    }
  };
  const pick = v => {
    if (onPick) { onPick(v); closeList(); return; }
    if (multi) {
      const cur = get(id) || [];
      set(id, cur.some(x => equal(x, v)) ? cur.filter(x => !equal(x, v)) : [...cur, v], { user: true });
      draw();
      return;
    }
    set(id, v, { user: true });
    trigger(id, 'select');
    closeList();
  };
  filter.addEventListener('input', () => { hl = 0; draw(); });
  filter.addEventListener('keydown', e => {
    const opts = () => ul.querySelectorAll('li:not(.nx-list-g)');
    if (e.key === 'ArrowDown') { hl = Math.min(hl + 1, Math.max(opts().length - 1, 0)); draw(); e.preventDefault(); }
    else if (e.key === 'ArrowUp') { hl = Math.max(hl - 1, 0); draw(); e.preventDefault(); }
    else if (e.key === 'Enter') { const li = opts()[hl]; if (li) li.dispatchEvent(new MouseEvent('mousedown')); e.preventDefault(); }
    else if (e.key === 'Escape') closeList();
  });
  ul.setAttribute('role', 'listbox');
  if (o.intro) list.append(h('p', { class: 'nx-context-intro' }, o.intro));
  list.append(filter, ul);
  if (o.actions?.length) list.append(h('div', { class: 'nx-context-actions' }, ...o.actions));
  anchor.setAttribute('aria-expanded', 'true');
  document.body.append(list);
  draw();
  list.style.width = 'max-content';
  const natural = list.scrollWidth;
  const w = Math.min(innerWidth - 20, Math.max(r.width, natural, 260));
  const below = window.innerHeight - r.bottom;
  list.style.left = Math.min(r.left, window.innerWidth - w - 8) + 'px';
  list.style.width = w + 'px';
  if (below < 260 && r.top > below) { list.style.bottom = (window.innerHeight - r.top + 2) + 'px'; ul.style.maxHeight = Math.min(320, r.top - 60) + 'px'; }
  else { list.style.top = (r.bottom + 2) + 'px'; ul.style.maxHeight = Math.min(320, below - 60) + 'px'; }
  draw();
  filter.focus();
  openListEl = list; list._anchor = anchor;
  setTimeout(() => document.addEventListener('mousedown', outside, true), 0);
}
function outside(e) { if (openListEl && !openListEl.contains(e.target)) closeList(); }
export function closeList() { if (openListEl) { openListEl._anchor?.setAttribute('aria-expanded', 'false'); openListEl.remove(); openListEl = null; document.removeEventListener('mousedown', outside, true); } }

function pickButton(id) {
  const meta = S.schema.pickers[id] || {};
  const b = h('button', { type: 'button', class: 'pick', html: ICON.folder, 'data-tip': 'Choose on this computer · used in place, nothing is copied' });
  b.onclick = async e => {
    e.preventDefault();
    const [p] = await pickPaths({ mode: meta.mode || 'any', message: 'Choose ' + (label(id) || 'a path').toLowerCase(), start: get(id) || '' });
    if (!p) return;
    set(id, p, { user: true });
    trigger(id, 'blur');
    if (meta.model) {
      const r = await api('/api/remember', { path: p }).catch(() => ({}));
      if (r.line) S.hooks.toast?.({ kind: 'warn', text: r.line });
      S.hooks.refreshMenu?.();
    }
  };
  return b;
}

R.textbox = (id, sc, o = {}) => {
  const rawLines = prop(id, 'lines') || 1;
  const lines = prop(id, 'type') !== 'password' && promptLike(id) ? Math.max(rawLines, 8) : rawLines;
  const status = !interactive(id) || (prop(id, 'elem_classes') || []).includes('nx-status');
  if (status && !o.editable) {
    const st = h('div', { class: 'st' });
    const cfg = () => { const v = get(id); st.textContent = v == null ? '' : String(v); st.classList.toggle('err', /^(✗|error|Error|ERROR)/.test(st.textContent)); };
    cfg(); sc.watch(id, cfg);
    return st;
  }
  const pw = prop(id, 'type') === 'password';
  const multi = lines > 1;
  const el = multi
    ? h('textarea', { class: 'ta', rows: Math.max(lines, 8), spellcheck: 'false' })
    : h('input', { class: 'in', type: pw ? 'password' : 'text', spellcheck: 'false', autocomplete: 'off' });
  const fit = multi ? (() => {}) : attachSingleFit(el, sc);
  if (multi) persistTaHeight(el, prop(id, 'elem_id') || fullLabel(id) || id, sc);
  el.placeholder = displayText(prop(id, 'placeholder') || '');
  const cfg = (kind, src) => {
    if (src === el) return;
    if (document.activeElement !== el || kind === 'value') el.value = get(id) ?? '';
    el.disabled = !interactive(id);
    fit();
  };
  const fire = debounce(() => { trigger(id, 'input'); trigger(id, 'change'); }, 420);
  el.addEventListener('input', () => { S.val[id] = el.value; fit(); fire(); });
  el.addEventListener('keydown', e => {
    if (e.key === 'Enter' && (lines === 1 || e.metaKey || e.ctrlKey)) { e.preventDefault(); set(id, el.value, { fire: false, src: el }); trigger(id, 'submit'); }
  });
  el.addEventListener('blur', () => trigger(id, 'blur'));
  cfg(); sc.watch(id, cfg);
  if (S.schema.pickers[id]) return h('div', { class: 'in-wrap' }, el, pickButton(id));
  return el;
};

R.code = (id, sc) => {
  if (prop(id, 'language') === 'json') return jsonControl(id, sc, () => interactive(id));   // data as controls, never as brackets
  const ta = h('textarea', { class: 'ta code', rows: Math.max(prop(id, 'lines') || 8, 8), spellcheck: 'false' });
  persistTaHeight(ta, prop(id, 'elem_id') || fullLabel(id) || id, sc);
  const cfg = (k, src) => { if (src === ta) return; if (document.activeElement !== ta) ta.value = get(id) ?? ''; ta.readOnly = !interactive(id); };
  const fire = debounce(() => { trigger(id, 'input'); trigger(id, 'change'); }, 500);
  ta.addEventListener('input', () => { S.val[id] = ta.value; fire(); });
  ta.addEventListener('keydown', e => {
    if (e.key === 'Tab') { e.preventDefault(); const s = ta.selectionStart; ta.setRangeText('  ', s, ta.selectionEnd, 'end'); S.val[id] = ta.value; fire(); }
  });
  cfg(); sc.watch(id, cfg);
  return ta;
};

// patch HTML in place: unchanged nodes are kept, so live readings never flicker or reallocate the page
export function patchHTML(el, html) {
  if (el._html === html) return;
  el._html = html;
  const t = document.createElement('template');
  t.innerHTML = html || '';
  morph(el, t.content);
}
function morph(a, b) {
  const an = [...a.childNodes], bn = [...b.childNodes];
  for (let i = 0; i < bn.length; i++) {
    const x = an[i], y = bn[i];
    if (!x) { a.append(y); continue; }
    if (x.nodeType !== y.nodeType || x.nodeName !== y.nodeName) { a.replaceChild(y, x); continue; }
    if (x.nodeType === 3 || x.nodeType === 8) { if (x.nodeValue !== y.nodeValue) x.nodeValue = y.nodeValue; continue; }
    if (x.nodeName === 'svg' || x.nodeName === 'SCRIPT') { if (x.outerHTML !== y.outerHTML) a.replaceChild(y, x); continue; }
    for (const at of [...x.attributes]) if (!y.hasAttribute(at.name)) x.removeAttribute(at.name);
    for (const at of [...y.attributes]) if (x.getAttribute(at.name) !== at.value) x.setAttribute(at.name, at.value);
    morph(x, y);
  }
  for (let i = an.length - 1; i >= bn.length; i--) an[i].remove();
}

R.html = (id, sc) => {
  const el = h('div', { class: 'html-out' });
  if (prop(id, 'elem_id')) el.id = prop(id, 'elem_id');   // scripts in the layout find their panel by this id (the system monitor's live update)
  const cfg = () => {
    patchHTML(el, get(id) == null ? '' : String(get(id)));
    // Name the configured environment in the runtime overview. Result text, paths and source titles
    // are data: the generic HTML patcher never rewrites their words or characters.
    el.querySelectorAll('table.nx-kv td:first-child').forEach(n => { if (n.textContent.trim() === 'MLX native') n.textContent = 'MLX multimodal'; });
  };
  cfg(); sc.watch(id, cfg);
  return el;
};

R.markdown = (id, sc) => {
  const el = h('div', { class: 'md' });
  const cfg = () => { const v = get(id); el.innerHTML = v ? md(String(v)) : ''; if (hasMath(v)) typeset(el); el.hidden = !v; };
  cfg(); sc.watch(id, cfg);
  return el;
};

R.button = (id, sc, o = {}) => {
  const b = h('button', { type: 'button', class: 'b' });
  const cfg = () => {
    const full = String(get(id) ?? prop(id, 'value') ?? '');
    const lab = o.label || shortLabel(full);
    b.textContent = lab;
    if (lab !== full) b.dataset.tip = full; else delete b.dataset.tip;
    const v = prop(id, 'variant');
    b.className = 'b' + (v === 'primary' ? ' primary run' : v === 'stop' ? ' stop danger' : '') + (o.sm ? ' sm' : '') + (o.cls ? ' ' + o.cls : '') + (b.classList.contains('busy') ? ' busy' : '');
    b.classList.add(buttonRole(b));
    b.disabled = prop(id, 'interactive') === false;
    b.hidden = prop(id, 'visible') === false;
  };
  b.addEventListener('click', () => trigger(id, 'click'));
  cfg(); sc.watch(id, cfg);
  b.dataset.cid = id;
  return b;
};

function files(v) { return (Array.isArray(v) ? v : v ? [v] : []).map(x => (x && x.video) ? x.video : x).filter(Boolean); }
const fname = f => f.orig_name || (f.path || '').split('/').pop() || 'file';

R.file = (id, sc) => {
  const box = h('div', { class: 'file-chip' });
  const many = () => ['multiple', 'directory'].includes(prop(id, 'file_count'));
  const input = () => interactive(id);
  const cfg = () => {
    box.textContent = '';
    const fs = files(get(id));
    box.classList.toggle('drop', input());
    box.classList.toggle('on', fs.length > 0);
    if (!fs.length) { box.append(h('span', { class: 'fn' }, input() ? 'Choose or drop a file…' : '—')); return; }
    box.append(h('span', { class: 'fn', title: fs.map(f => f.path).join('\n') }, fs.map(fname).join(', ')));
    if (!input()) {
      box.append(h('a', { onclick: e => { e.stopPropagation(); api('/api/reveal', { path: fs[0].path }); } }, 'Reveal'));
      box.append(h('a', { href: fileUrl(fs[0].path), download: fname(fs[0]), onclick: e => e.stopPropagation() }, 'Save'));
    } else box.append(h('a', { onclick: e => { e.stopPropagation(); set(id, many() ? [] : null, { user: true }); trigger(id, 'clear'); } }, 'Clear'));
  };
  box.addEventListener('click', async () => {
    if (!input()) return;
    const ps = await pickPaths({ mode: prop(id, 'file_count') === 'directory' ? 'folder' : 'file', multiple: many() });
    if (!ps.length) return;
    set(id, many() ? ps.map(fileData) : fileData(ps[0]), { user: true });
    trigger(id, 'upload');
  });
  box.addEventListener('nx-drop', e => {
    if (!input()) return;
    const ps = e.detail;
    set(id, many() ? ps.map(fileData) : fileData(ps[0]), { user: true });
    trigger(id, 'upload');
  });
  box.dataset.dropTarget = '1';
  cfg(); sc.watch(id, cfg);
  return box;
};

function media(tag) {
  return (id, sc) => {
    const box = h('div', { class: 'media-out' });
    const cfg = () => {
      const f = files(get(id))[0];
      box.textContent = '';
      if (f?.path || f?.url) {
        const src = f.path ? fileUrl(f.path) : f.url;
        box.append(tag === 'image' ? h('img', { src, alt: fname(f) }) : h(tag, { src, controls: true, preload: 'metadata' }));
      } else if (interactive(id)) {
        const chip = h('div', { class: 'file-chip drop' }, h('span', { class: 'fn' }, `Choose or drop ${tag === 'image' ? 'an image' : tag === 'audio' ? 'audio' : 'a video'}…`));
        chip.onclick = async () => { const [p] = await pickPaths({ mode: 'file' }); if (p) set(id, tag === 'video' ? { video: fileData(p), subtitles: null } : fileData(p), { user: true }); };
        box.append(chip);
      }
    };
    cfg(); sc.watch(id, cfg);
    return box;
  };
}
R.image = media('image'); R.audio = media('audio'); R.video = media('video');

R.gallery = (id, sc) => {
  const g = h('div', { class: 'gal' });
  const cfg = () => {
    g.textContent = '';
    for (const it of get(id) || []) {
      const f = it.image || it[0] || it;
      const cap = it.caption ?? it[1] ?? '';
      if (!f?.path) continue;
      g.append(h('figure', null, h('img', { src: fileUrl(f.path), loading: 'lazy' }), cap ? h('figcaption', null, cap) : null));
    }
    g.hidden = !g.children.length;
  };
  cfg(); sc.watch(id, cfg);
  return g;
};

R.dataframe = (id, sc) => {
  const wrap = h('div', { class: 'tbl-wrap nx-scroll' });
  const cfg = () => {
    const v = get(id);
    let headers = prop(id, 'headers') || [], data = [];
    if (v && Array.isArray(v.data)) { data = v.data; headers = v.headers || headers; }
    else if (Array.isArray(v)) data = v;
    const edit = interactive(id) && prop(id, 'interactive') === true;
    const t = h('table', { class: 'tbl' });
    if (headers.length) t.append(h('thead', null, h('tr', null, headers.map(x => h('th', null, String(x))))));
    const tb = h('tbody');
    data.forEach((row, r) => {
      const tr = h('tr');
      row.forEach((cell, c) => {
        const td = h('td', { title: String(cell ?? '') }, cell == null ? '' : String(cell));
        if (edit) {
          td.contentEditable = 'true';
          td.onblur = () => { const now = JSON.parse(JSON.stringify(get(id) || { headers, data })); (now.data || now)[r][c] = td.textContent; set(id, now, { user: true }); };
        }
        tr.append(td);
      });
      tr.onclick = () => {
        wrap.querySelectorAll('tr.sel').forEach(x => x.classList.remove('sel'));
        tr.classList.add('sel');
        if (has(id, 'select')) trigger(id, 'select', { index: [r, 0], value: row[0], row_value: row, col_value: null, selected: true });
      };
      tb.append(tr);
    });
    t.append(tb);
    wrap.textContent = '';
    wrap.append(t);
  };
  cfg(); sc.watch(id, cfg);
  return wrap;
};

R.timer = () => null;
R.state = () => null;
R.chatbot = () => null;   // drawn by chat.js
