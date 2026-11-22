// Renders a registry field list (key, label, type, default, stage, info, choices, when, min, max, step, group, wide,
// advanced, fw) on signals. Values sit in the shared store under synthetic ids, so the controls, reset marks and hover
// help are those of every other view; `when`, `fw`, `advanced` and choices are derivations of those values and of the
// signals the caller's `ctx` reads.
//   const P = fieldSet(fields, { name, values, named, ctx: () => ({ fw: 'torch', method: m.value }), advanced: () => bool })
//   P.view(stageOrFn) -> Node      P.get(key) / P.set(key, v)      P.values() -> {key: value}      P.visible(key)
//   P.reset(values)                P.dispose()   `name` keeps the ids (and values) across rebuilds of the same panel
// Field extras: `lines` (text rows), `choices` may be a function of ({get, ...ctx}) and is then tracked; a `rows` field is a
// repeating-row table: `columns: [{key, label, type: label|text|number|select, default, min, step, choices, width, show(rows)}]`,
// value = array of row objects (each gets a `_k`), `addable: false` leaves adding to the caller.
import { S, sig, set, apply, equal } from './core.js';
import { scope, field } from './controls.js';
import { slug } from './notes.js';
import { el, effect, reactive, dispose, each } from './rx.js';

const TYPE = { textarea: 'textbox', slider: 'slider', number: 'number', toggle: 'checkbox', select: 'dropdown', combo: 'dropdown', text: 'textbox',
               model: 'textbox', dataset: 'textbox', path: 'textbox', multi: 'checkboxgroup' };
const LIST = new Set(['select', 'combo', 'multi']);
const BASES = new Map();
let next = 960000;   // ATELIER keeps 900000 and up

export function fieldSet(fields, o = {}) {
  const ctx = o.ctx || (() => ({})), saved = o.values || {};
  let base = o.name ? BASES.get(o.name) : null;
  if (base == null) { base = next; next += fields.length + 1; if (o.name) BASES.set(o.name, base); }
  const ids = {}, F = {};
  const choicesRaw = f => {
    let c = f.choices;
    if (c && !Array.isArray(c) && typeof c === 'object') { const fw = ctx().fw; c = c[fw] || c.torch || Object.values(c)[0]; }
    if (typeof c === 'function') c = c({ ...ctx(), get: k => sig(ids[k]).value });
    if (typeof c === 'string') c = (o.named || {})[c] || [];
    return c || [];
  };
  fields.forEach((f, i) => {
    const id = base + i;
    ids[f.key] = id; F[f.key] = f;
    if (S.comps[id]) return;
    const module = o.module || (o.name === 'components' ? 'manager' : (o.name || '').split(/[.:-]/)[0]);
    const note_key = f.note_key || (module === 'atelier' ? 'atelier.' + f.key : module + '.' + slug(f.label));
    const p = { note_key, label: f.label, info: f.info || '', value: f.default, interactive: true, visible: true, placeholder: f.placeholder || '' };
    if (f.min != null) p.minimum = f.min;
    if (f.max != null) p.maximum = f.max;
    if (f.step != null) p.step = f.step;
    if (f.type === 'combo') p.allow_custom_value = true;
    if (LIST.has(f.type)) p.choices = choicesRaw(f);
    if (['text', 'model', 'path', 'dataset'].includes(f.type)) p.lines = 1;
    if (f.type === 'textarea') p.lines = f.lines || 3;
    if (f.type === 'rows') p.interactive = false;
    S.comps[id] = { t: TYPE[f.type] || 'textbox', p };
    S.def[id] = f.default;
    S.val[id] = f.key in saved ? saved[f.key] : f.default;
    if (f.type === 'dataset' || f.type === 'path') S.schema.pickers[id] = { mode: 'any' };
    if (f.type === 'model') S.schema.pickers[id] = { mode: 'folder' };
  });

  const get = k => sig(ids[k]).value;
  const valueOf = k => (k in ids ? get(k) : ctx()[k]);
  const visible = reactive(k => {
    const f = F[k];
    if (!f) return false;
    if (f.fw && !f.fw.includes(ctx().fw)) return false;
    if (f.advanced && o.advanced && !o.advanced()) return false;
    for (const [key, c] of Object.entries(f.when || {})) {
      const v = valueOf(key);
      if (c && !Array.isArray(c)) { if ((c.not || []).includes(v)) return false; }
      else if (!c.some(x => x === v || (typeof x === 'number' && +v === x))) return false;
    }
    return true;
  });

  const sc = scope(), stops = [], roots = [];
  for (const f of fields.filter(f => LIST.has(f.type))) {   // choices follow the context; a select never keeps a value it no longer offers
    const id = ids[f.key];
    let prev;
    stops.push(effect(() => {
      const ch = choicesRaw(f);
      if (!equal(ch, prev)) { prev = ch; apply(id, { __type__: 'update', choices: ch }); }
      if (f.type !== 'select' || !ch.length) return;
      const vals = ch.map(c => (Array.isArray(c) ? c[1] : c));
      if (!vals.includes(get(f.key))) set(id, vals.includes(f.default) ? f.default : vals[0]);
    }));
  }

  let seq = 0;
  const rowsOf = k => get(k) || [];
  const setRows = (k, rows) => set(ids[k], rows, { user: true });
  const addRow = (k, row) => setRows(k, [...rowsOf(k), { ...row, _k: ++seq + '.' + Date.now() }]);
  function rowsView(f) {
    const cols = f.columns || [], shown = c => !c.show || c.show(rowsOf(f.key));
    const grid = () => ({ gridTemplateColumns: cols.filter(shown).map(c => c.width || 'minmax(0, 1fr)').join(' ') + (f.addable === false && !f.removable ? '' : ' 1.5rem') });
    const cell = (c, item) => {
      const cur = () => item.value[c.key], put = v => setRows(f.key, rowsOf(f.key).map(r => (r._k === item.value._k ? { ...r, [c.key]: v } : r)));
      const hide = () => (shown(c) ? null : 'none');
      if (c.type === 'label') return el('span', { class: 'fx-c', style: () => ({ display: hide() }), 'data-tip': () => String(cur() ?? '') }, () => cur());
      if (c.type === 'select') return el('select', { class: 'in sm', style: () => ({ display: hide() }), onchange: e => put(e.target.value) },
        ...(c.choices || []).map(x => { const v = Array.isArray(x) ? x[1] : x; return el('option', { value: v, selected: () => cur() === v }, Array.isArray(x) ? x[0] : x); }));
      return el('input', { class: 'in sm', type: c.type === 'number' ? 'number' : 'text', min: c.min, step: c.step, placeholder: c.placeholder || '',
                           style: () => ({ display: hide() }), '.value': () => cur() ?? '', onchange: e => put(e.target.value) });
    };
    const rm = item => el('button', { class: 'nx-icon-btn fx-rm', type: 'button', html: '\u00d7', 'data-tip': 'Remove', onclick: () => setRows(f.key, rowsOf(f.key).filter(r => r._k !== item.value._k)) });
    const wrap = el('div', { class: 'f wide fx-rows' },
      el('div', { class: 'f-l' }, el('span', { class: 'f-n' + (f.info ? ' has-info' : ''), 'data-note-id': ids[f.key], 'data-tipmd': f.info || null, 'data-tiph': f.label }, f.label)),
      el('div', { class: 'fx-r head', style: grid }, cols.map(c => el('span', { style: () => ({ display: shown(c) ? null : 'none' }) }, c.label)), f.addable === false && !f.removable ? null : el('span')),
      each(() => rowsOf(f.key), r => r._k, (r, i, item) => el('div', { class: 'fx-r', style: grid }, cols.map(c => cell(c, item)), f.addable === false && !f.removable ? null : rm(item))),
      () => (rowsOf(f.key).length ? null : el('div', { class: 'at-muted' }, f.empty || 'None')),
      f.addable === false ? null : el('div', { class: 'at-row' }, el('button', { class: 'b sm ghost', type: 'button',
        onclick: () => addRow(f.key, Object.fromEntries(cols.map(c => [c.key, c.default ?? '']))) }, '+ Add')));
    return wrap;
  }

  // a group of fields as the other views draw them: optional title, two columns; hidden fields leave no gap
  function view(pick) {
    const keep = typeof pick === 'function' ? pick : f => f.stage === pick;
    const groups = new Map();
    for (const f of fields.filter(keep)) { const g = f.group || ''; if (!groups.has(g)) groups.set(g, []); groups.get(g).push(f); }
    const root = el('div', { class: 'fx-set' });
    for (const [g, fs] of groups) {
      const grid = el('div', { class: 'nx-grid c2' });
      for (const f of fs) {
        const node = f.type === 'rows' ? rowsView(f) : field(ids[f.key], sc, { wide: f.wide || (['multi', 'dataset', 'model', 'path'].includes(f.type) ? true : undefined) });
        if (node) grid.append(el('div', { class: () => (visible(f.key) ? 'fx' : 'fx off') }, node));
      }
      root.append(el('div', { class: () => (fs.some(f => visible(f.key)) ? 'at-group' : 'fx off') }, g ? el('div', { class: 'nx-page-t' }, g) : null, grid));
    }
    roots.push(root);
    return root;
  }

  return {
    ids, F, get, visible, view,
    set: (k, v) => set(ids[k], v, { user: true }),
    addRow, setRows, rowsOf,
    reset: vals => { for (const f of fields) set(ids[f.key], f.key in (vals || {}) ? vals[f.key] : f.default, { fire: false }); },
    values: () => Object.fromEntries(fields.map(f => [f.key, get(f.key)])),
    dispose() { stops.splice(0).forEach(s => s()); sc.dispose(); roots.splice(0).forEach(dispose); },
  };
}
