// Structured data as controls. Any field whose value is JSON is drawn as a form (text boxes, numbers, switches,
// choices, repeating rows, nested groups) and any JSON result as a readout (rows, tables, chips, bars). The JSON text
// stays the stored value, so every handler keeps working; "as text" and a dropped .json / .jsonl file remain for
// people who have the data already. A field's structure comes from SPEC (by label) or is inferred from its value.
//   spec: { t: text | number | bool | choice | list | map | object | shape | constraint | any, label, tip, def, … }
import { h, S, get, prop, trigger, debounce } from './core.js';

const ROLE = { t: 'choice', label: 'Who', options: [['User', 'user'], ['System', 'system'], ['Model', 'assistant'], ['Tool result', 'tool']] };
const EMPTY_SHAPE = () => ({ type: 'object', properties: {}, required: [], additionalProperties: false });
const REQUEST = { t: 'object', label: 'Request', fields: {
  messages: { t: 'list', label: 'Messages', noun: 'message', def: { role: 'user', content: '' },
              item: { t: 'object', fields: { role: ROLE, content: { t: 'text', long: true, label: 'Text' } } } },
  prompt: { t: 'text', long: true, label: 'Prompt' },
  max_tokens: { t: 'number', int: true, min: 1, label: 'Max tokens' },
  temperature: { t: 'number', min: 0, max: 2, step: 0.05, label: 'Temperature', tip: '0 always picks the likeliest token' },
  model: { t: 'text', label: 'Model', ph: 'the loaded model' } } };
const SPEC = {
  'Generation Request': REQUEST,
  'Output Constraint': { t: 'constraint' },
  'Generation DAG': { t: 'object', fields: { nodes: { t: 'list', label: 'Steps', noun: 'step',
    def: { id: 'step', request: { messages: [{ role: 'user', content: '' }], max_tokens: 128, temperature: 0 }, schema: EMPTY_SHAPE() },
    item: { t: 'object', fields: {
      id: { t: 'text', label: 'Step name', tip: 'Later steps quote this step as ${name#/field}' },
      kind: { t: 'choice', label: 'Does', options: [['Generate', 'generate'], ['Call a tool', 'tool'], ['Fixed value', 'value']] },
      request: REQUEST, schema: { t: 'shape', label: 'Output shape' } } } } } },
  'Native Decision Request': { t: 'object', fields: {
    state: { t: 'text', long: true, label: 'Text to judge' },
    questions: { t: 'map', label: 'Questions', noun: 'question', key: 'Name', def: { type: 'choice', instructions: '', criteria: [] },
      item: { t: 'object', fields: {
        type: { t: 'choice', label: 'Answer', options: [['One of the options', 'choice'], ['Yes / no', 'bool'], ['Score', 'score']] },
        instructions: { t: 'text', long: true, label: 'Instruction' },
        criteria: { t: 'list', label: 'Options', noun: 'option', def: '', item: { t: 'text' } } } } },
    model: { t: 'text', label: 'Model', ph: 'the loaded model' },
    backend: { t: 'choice', label: 'Runs on', options: [['Automatic', 'auto'], ['OpenRouter', 'openrouter'], ['MLX', 'mlx'], ['PyTorch', 'torch']] },
    samples: { t: 'number', int: true, min: 1, max: 20, label: 'Structured samples', note: 'bistro.openrouter-decision-samples',
      tip: 'Repeated structured answers provide empirical probabilities; one sample returns a validated label without invented confidence.' } } },
  'Tool Schemas (JSON)': { t: 'list', noun: 'tool', blank: [],
    def: { type: 'function', function: { name: '', description: '', parameters: { type: 'object', properties: {}, required: [] } } },
    item: { t: 'object', hide: ['type'], fields: { function: { t: 'object', flat: true, fields: {
      name: { t: 'text', label: 'Name' }, description: { t: 'text', long: true, label: 'What it does' },
      parameters: { t: 'shape', label: 'Inputs' } } } } } },
  'Script Arguments': { t: 'list', noun: 'argument', def: '', blank: [], item: { t: 'text' } },
  'MCP Configuration': { t: 'object', fields: { mcpServers: { t: 'map', label: 'Servers', noun: 'server', key: 'Name',
    def: { command: '', args: [], env: {} },
    item: { t: 'object', fields: { command: { t: 'text', label: 'Command' }, url: { t: 'text', label: 'Address' },
      args: { t: 'list', label: 'Arguments', noun: 'argument', def: '', item: { t: 'text' } },
      env: { t: 'map', label: 'Environment', noun: 'variable', key: 'Name', def: '', item: { t: 'text' } } } } } } },
  'MCP Arguments': { t: 'object', fields: { name: { t: 'text', label: 'Tool' },
    arguments: { t: 'map', label: 'Inputs', noun: 'input', key: 'Name', def: '', item: { t: 'any' } } } },
};
// names shown for fields whose stored label is a data term
export const NAMES = { 'Generation Request': 'Request', 'Output Constraint': 'Output shape', 'Typed Output': 'Result',
  'Generation DAG': 'Workflow', 'Workflow Results': 'Step results', 'Native Decision Request': 'Decision', 'Decision Scores': 'Scores',
  'Scored Decisions': 'Decisions', 'Tool Schemas (JSON)': 'Tools the model may call', 'Script Arguments': 'Arguments',
  'MCP Configuration': 'Servers', 'MCP Arguments': 'Tool call', 'MCP Result': 'Tool result' };

const VOCAB = { role: ROLE, messages: REQUEST.fields.messages, temperature: REQUEST.fields.temperature, max_tokens: REQUEST.fields.max_tokens,
  schema: { t: 'shape', label: 'Output shape' }, parameters: { t: 'shape', label: 'Inputs' }, input_schema: { t: 'shape', label: 'Inputs' },
  response_format: { t: 'constraint', label: 'Output shape' }, request: REQUEST };
export const human = k => { const s = String(k).replace(/[_-]+/g, ' ').replace(/([a-z])([A-Z])/g, '$1 $2').trim(); return s ? s[0].toUpperCase() + s.slice(1) : s; };
const isObj = v => v && typeof v === 'object' && !Array.isArray(v);
const clone = v => (v === undefined ? v : JSON.parse(JSON.stringify(v)));

function infer(v, key) {
  if (key && VOCAB[key] && (VOCAB[key].t !== 'shape' || isObj(v))) return VOCAB[key];
  if (typeof v === 'boolean') return { t: 'bool' };
  if (typeof v === 'number') return { t: 'number' };
  if (Array.isArray(v)) return { t: 'list', noun: 'item', item: v.length ? infer(v[0]) : { t: 'text' }, def: v.length ? blank(infer(v[0]), v[0]) : '' };
  if (isObj(v)) return { t: 'object', fields: {} };
  return { t: 'text', long: typeof v === 'string' && (v.length > 70 || v.includes('\n')) };
}
function blank(spec, like) {
  if (spec.def !== undefined) return clone(spec.def);
  switch (spec.t) {
    case 'bool': return false;
    case 'number': return spec.min ?? 0;
    case 'choice': return spec.options[0][1];
    case 'list': return [];
    case 'map': return {};
    case 'shape': return EMPTY_SHAPE();
    case 'constraint': return { type: 'json_schema', json_schema: { name: 'answer', schema: EMPTY_SHAPE() } };
    case 'object': { const o = {}; for (const k in spec.fields) o[k] = blank(spec.fields[k]); if (isObj(like)) for (const k in like) if (!(k in o)) o[k] = blank(infer(like[k], k), like[k]); return o; }
    default: return '';
  }
}

// ── editors: each returns a Node and reports a new value through put(v) ──────────────────────────────────────────────
const row = (name, tip, ctl, cls = '', note = '') => h('div', { class: 'jf-r ' + cls }, name ? h('span', { class: 'jf-n' + (tip || note ? ' has-info' : ''), 'data-tip': tip || null, 'data-note': note || null }, name) : null, ctl);
const addBtn = (text, fn) => h('button', { type: 'button', class: 'jf-add', onclick: fn }, '+ ' + text.toLowerCase());   // a quiet line, not a frame button (owner: oversized buttons everywhere)
const delBtn = fn => h('button', { class: 'jf-x', 'data-tip': 'Remove', 'aria-label': 'Remove', onclick: fn }, '×');

function edit(spec, v, put, key) {
  if (!spec || spec.t === 'any') spec = infer(v, key);
  switch (spec.t) {
    case 'text': {
      const e = spec.long ? h('textarea', { class: 'ta', rows: Math.min(8, Math.max(2, String(v ?? '').split('\n').length + 1)), placeholder: spec.ph || '' })
                          : h('input', { class: 'in', type: 'text', placeholder: spec.ph || '' });
      e.value = v == null ? '' : (typeof v === 'string' ? v : JSON.stringify(v));
      e.addEventListener('input', () => put(e.value));
      return e;
    }
    case 'number': {
      const e = h('input', { class: 'in', type: 'number', min: spec.min, max: spec.max, step: spec.step ?? (spec.int ? 1 : 'any') });
      e.value = v ?? '';
      e.addEventListener('input', () => { const n = spec.int ? parseInt(e.value, 10) : parseFloat(e.value); if (!Number.isNaN(n)) put(n); });
      return e;
    }
    case 'bool': {
      const e = h('input', { type: 'checkbox', class: 'jf-ck' }); e.checked = !!v;
      e.addEventListener('change', () => put(e.checked));
      return e;
    }
    case 'choice': {
      const opts = spec.options.some(o => o[1] === v) || v == null || v === '' ? spec.options : [...spec.options, [String(v), v]];
      const e = h('select', { class: 'in' }, opts.map(([l, x]) => h('option', { value: String(x) }, l)));
      e.value = String(v ?? spec.options[0][1]);
      e.addEventListener('change', () => put(opts.find(o => String(o[1]) === e.value)[1]));
      return e;
    }
    case 'list': return listEdit(spec, Array.isArray(v) ? v : [], put);
    case 'map': return mapEdit(spec, isObj(v) ? v : {}, put);
    case 'object': return objEdit(spec, isObj(v) ? v : {}, put);
    case 'shape': return shapeEdit(isObj(v) ? v : EMPTY_SHAPE(), put);
    case 'constraint': return constraintEdit(isObj(v) ? v : blank(spec), put);
  }
  return h('span');
}

function objEdit(spec, v, put) {
  const box = h('div', { class: 'jf-o' });
  const keys = [...Object.keys(spec.fields || {}).filter(k => k in v), ...Object.keys(v).filter(k => !(spec.fields || {})[k])].filter(k => !(spec.hide || []).includes(k));
  for (const k of keys) {
    const fs = (spec.fields || {})[k] || infer(v[k], k);
    const node = edit(fs, v[k], x => { v[k] = x; put(v); }, k);
    if (fs.flat) { box.append(...node.childNodes); continue; }
    const deep = ['list', 'map', 'object', 'shape', 'constraint'].includes(fs.t) || fs.long;
    box.append(row(fs.label || human(k), fs.tip, node, deep ? 'deep' : '', fs.note || ''));
  }
  const missing = Object.keys(spec.fields || {}).filter(k => !(k in v) && !(spec.hide || []).includes(k) && !spec.fields[k].flat);
  if (missing.length) {
    const more = h('select', { class: 'in jf-more' }, h('option', { value: '' }, '+ Add a setting…'), missing.map(k => h('option', { value: k }, spec.fields[k].label || human(k))));
    more.addEventListener('change', () => { if (!more.value) return; v[more.value] = blank(spec.fields[more.value]); put(v, true); });
    box.append(h('div', { class: 'jf-r' }, h('span', { class: 'jf-n' }), more));
  }
  return box;
}

function listEdit(spec, v, put) {
  const box = h('div', { class: 'jf-l' });
  v.forEach((item, i) => {
    const node = edit(spec.item, item, x => { v[i] = x; put(v); });
    box.append(h('div', { class: 'jf-i' + (node.classList.contains('jf-o') ? ' card' : '') }, node, delBtn(() => { v.splice(i, 1); put(v, true); })));
  });
  box.append(addBtn(spec.noun || 'item', () => { v.push(blank(spec.item.t === 'object' || spec.def !== undefined ? { ...spec.item, def: spec.def } : spec.item, v[0])); put(v, true); }));
  return box;
}

function mapEdit(spec, v, put) {
  const box = h('div', { class: 'jf-l' });
  for (const k of Object.keys(v)) {
    const name = h('input', { class: 'in jf-k', type: 'text', placeholder: spec.key || 'Name' }); name.value = k;
    name.addEventListener('change', () => {   // renaming keeps the order of the entries
      const nk = name.value.trim();
      if (!nk || nk === k || nk in v) { name.value = k; return; }
      const next = {}; for (const q of Object.keys(v)) next[q === k ? nk : q] = v[q];
      for (const q of Object.keys(v)) delete v[q];
      Object.assign(v, next); put(v, true);
    });
    const node = edit(spec.item, v[k], x => { v[k] = x; put(v); });
    const card = node.classList.contains('jf-o');
    box.append(h('div', { class: 'jf-i' + (card ? ' card' : ' kv') }, card ? h('div', { class: 'jf-o' }, row(spec.key || 'Name', '', name), ...node.childNodes) : [name, node],
      delBtn(() => { delete v[k]; put(v, true); })));
  }
  box.append(addBtn(spec.noun || 'entry', () => { let n = spec.noun || 'entry', i = 1; while ((n + (i > 1 ? ' ' + i : '')) in v) i++; v[n + (i > 1 ? ' ' + i : '')] = blank({ ...spec.item, def: spec.def }); put(v, true); }));
  return box;
}

// ── output shape: a JSON Schema object as rows of named, typed fields ────────────────────────────────────────────────
const KINDS = [['Text', 'string'], ['Number', 'number'], ['Whole number', 'integer'], ['Yes / no', 'boolean'], ['One of…', 'enum'], ['List', 'array'], ['Group', 'object']];
const SIMPLE = new Set(['type', 'description', 'enum', 'items', 'properties', 'required', 'additionalProperties', 'title']);
function kindOf(p) {
  if (!isObj(p) || Object.keys(p).some(k => !SIMPLE.has(k))) return 'custom';
  if (Array.isArray(p.enum)) return 'enum';
  return ['string', 'number', 'integer', 'boolean', 'array', 'object'].includes(p.type) ? p.type : 'custom';
}
const fresh = kind => kind === 'enum' ? { type: 'string', enum: [] } : kind === 'array' ? { type: 'array', items: { type: 'string' } }
  : kind === 'object' ? { type: 'object', properties: {}, required: [], additionalProperties: false } : { type: kind };

function shapeEdit(s, put) {
  if (kindOf(s) !== 'object') return h('div', { class: 'jf-note' }, 'This shape uses schema features the builder does not draw; edit it as text.');
  s.properties ||= {}; s.required ||= [];
  const box = h('div', { class: 'jf-s' });
  const names = Object.keys(s.properties);
  if (names.length) box.append(h('div', { class: 'jf-sh' }, h('span', {}, 'Field'), h('span', {}, 'Holds'), h('span', {}, 'Details'), h('span', { 'data-tip': 'The answer must include this field' }, 'Required'), h('span')));
  for (const k of names) {
    const p = s.properties[k], kind = kindOf(p);
    const name = h('input', { class: 'in', type: 'text', placeholder: 'name' }); name.value = k;
    name.addEventListener('change', () => {
      const nk = name.value.trim();
      if (!nk || nk === k || nk in s.properties) { name.value = k; return; }
      const next = {}; for (const q of Object.keys(s.properties)) next[q === k ? nk : q] = s.properties[q];
      s.properties = next; s.required = s.required.map(r => (r === k ? nk : r)); put(s, true);
    });
    const sel = h('select', { class: 'in' }, (kind === 'custom' ? [...KINDS, ['Custom', 'custom']] : KINDS).map(([l, x]) => h('option', { value: x }, l)));
    sel.value = kind;
    sel.addEventListener('change', () => { s.properties[k] = { ...fresh(sel.value), ...(p.description ? { description: p.description } : {}) }; put(s, true); });
    const req = h('input', { type: 'checkbox', class: 'jf-ck' }); req.checked = s.required.includes(k);
    req.addEventListener('change', () => { s.required = req.checked ? [...new Set([...s.required, k])] : s.required.filter(r => r !== k); put(s); });
    box.append(h('div', { class: 'jf-sr' }, name, sel, detail(p, kind, x => { s.properties[k] = x; put(s); }, () => put(s, true)), req,
      delBtn(() => { delete s.properties[k]; s.required = s.required.filter(r => r !== k); put(s, true); })));
    const inner = kind === 'object' ? p : kind === 'array' && kindOf(p.items) === 'object' ? p.items : null;
    if (inner) box.append(h('div', { class: 'jf-sub' }, shapeEdit(inner, (x, redraw) => put(s, redraw))));
  }
  box.append(addBtn('field', () => { let i = 1; while (('field' + i) in s.properties) i++; s.properties['field' + i] = { type: 'string' }; s.required.push('field' + i); put(s, true); }));
  return box;
}
function detail(p, kind, put, redraw) {
  const text = (val, ph, on) => { const e = h('input', { class: 'in', type: 'text', placeholder: ph }); e.value = val; e.addEventListener('input', () => on(e.value)); return e; };
  const list = str => str.split(',').map(x => x.trim()).filter(Boolean);
  if (kind === 'enum') return text((p.enum || []).join(', '), 'options, separated by commas', x => { p.enum = list(x); put(p); });
  if (kind === 'array') {
    const ik = kindOf(p.items || {});
    const sel = h('select', { class: 'in' }, KINDS.filter(o => o[1] !== 'array').map(([l, x]) => h('option', { value: x }, 'of ' + l.toLowerCase())));
    sel.value = ik === 'custom' ? 'string' : ik;
    sel.addEventListener('change', () => { p.items = fresh(sel.value); put(p); redraw(); });
    return ik === 'enum' ? h('span', { class: 'jf-2' }, sel, text((p.items.enum || []).join(', '), 'options, separated by commas', x => { p.items.enum = list(x); put(p); })) : sel;
  }
  if (kind === 'custom') return h('span', { class: 'jf-note', 'data-tip': JSON.stringify(p) }, 'kept as given');
  return text(p.description || '', kind === 'object' ? 'what this group is (optional)' : 'what goes here (optional)', x => { if (x) p.description = x; else delete p.description; put(p); });
}

function constraintEdit(v, put) {
  const kind = v.type === 'json' ? 'json_object' : v.type === 'ebnf' ? 'grammar' : v.type;
  const OPTS = [['Named fields', 'json_schema'], ['Any JSON object', 'json_object'], ['A pattern (regular expression)', 'regex'], ['A grammar (EBNF)', 'grammar']];
  if (!OPTS.some(o => o[1] === kind)) return h('div', { class: 'jf-note' }, `This is a "${v.type}" constraint; edit it as text.`);
  const box = h('div', { class: 'jf-o' });
  const sel = h('select', { class: 'in' }, OPTS.map(([l, x]) => h('option', { value: x }, l))); sel.value = kind;
  const swap = next => { for (const k of Object.keys(v)) delete v[k]; Object.assign(v, next); put(v, true); };
  sel.addEventListener('change', () => swap(sel.value === 'json_schema' ? { type: 'json_schema', json_schema: { name: 'answer', schema: EMPTY_SHAPE() } }
    : sel.value === 'json_object' ? { type: 'json_object' } : { type: sel.value, [sel.value]: '' }));
  box.append(row('The answer is', 'What the model is held to, token by token', sel));
  if (kind === 'json_schema') {
    v.json_schema ||= { name: 'answer', schema: EMPTY_SHAPE() };
    if (!isObj(v.json_schema.schema)) v.json_schema.schema = EMPTY_SHAPE();
    box.append(row('Fields', '', shapeEdit(v.json_schema.schema, (x, redraw) => put(v, redraw)), 'deep'));
  } else if (kind === 'regex' || kind === 'grammar') {
    const src = v[kind] ?? v.grammar ?? v.value ?? '';
    box.append(row(kind === 'regex' ? 'Pattern' : 'Grammar', kind === 'regex' ? 'For example  (yes|no)  or  [0-9]{4}-[0-9]{2}' : 'EBNF rules; the first rule is the whole answer',
      edit({ t: 'text', long: kind === 'grammar' }, src, x => { v[kind] = x; put(v); }), 'deep'));
  }
  return box;
}

// ── readout: a JSON result as rows, tables, chips and bars ───────────────────────────────────────────────────────────
const scalar = v => v === null || typeof v !== 'object';
const fmt = v => (v === null ? '—' : typeof v === 'number' ? (Number.isInteger(v) ? String(v) : String(+v.toFixed(4))) : typeof v === 'boolean' ? (v ? 'yes' : 'no') : String(v));
export function readout(v, depth = 0) {
  if (scalar(v)) return h('span', { class: 'jr-v' + (typeof v === 'string' && v.length > 80 ? ' long' : '') }, fmt(v));
  if (Array.isArray(v)) {
    if (!v.length) return h('span', { class: 'jr-v dim' }, 'none');
    if (v.every(scalar)) return h('span', { class: 'jr-chips' }, v.map(x => h('span', { class: 'jr-chip' }, fmt(x))));
    if (v.every(isObj)) {
      const cols = [...new Set(v.flatMap(o => Object.keys(o)))];
      if (cols.length <= 8 && v.every(o => Object.values(o).every(x => scalar(x) || (Array.isArray(x) && x.every(scalar)))))
        return h('table', { class: 'jr-t' }, h('thead', {}, h('tr', {}, cols.map(c => h('th', {}, human(c))))),
          h('tbody', {}, v.map(o => h('tr', {}, cols.map(c => h('td', {}, c in o ? readout(o[c], depth + 1) : ''))))));
    }
    return h('div', { class: 'jr-l' }, v.map((x, i) => h('div', { class: 'jr-li' }, h('span', { class: 'jr-ix' }, String(i + 1)), readout(x, depth + 1))));
  }
  const keys = Object.keys(v);
  if (!keys.length) return h('span', { class: 'jr-v dim' }, 'empty');
  const nums = keys.map(k => v[k]);
  if (keys.length > 1 && nums.every(x => typeof x === 'number' && x >= 0 && x <= 1)) {   // shares or probabilities: bars
    const top = Math.max(...nums);
    return h('div', { class: 'jr-bars' }, keys.map(k => h('div', { class: 'jr-bar' + (v[k] === top ? ' top' : '') }, h('span', { class: 'jr-bn' }, k),
      h('span', { class: 'jr-bt' }, h('i', { style: { width: (100 * v[k]).toFixed(1) + '%' } })), h('span', { class: 'jr-bv' }, (100 * v[k]).toFixed(1) + '%'))));
  }
  return h('div', { class: 'jr-o' + (depth ? ' in' : '') }, keys.map(k => h('div', { class: 'jr-r' }, h('span', { class: 'jr-k' }, human(k)), readout(v[k], depth + 1))));
}

// ── the control for a JSON-valued field ──────────────────────────────────────────────────────────────────────────────
export function jsonControl(id, sc, interactive) {
  const lab = prop(id, 'label') || '';
  const spec = SPEC[lab];
  const wrap = h('div', { class: 'jf' }), body = h('div', { class: 'jf-b' });
  const ta = h('textarea', { class: 'ta code', rows: Math.min(prop(id, 'lines') || 6, 12), spellcheck: 'false' });
  let raw = false, last = null, value, closeChoice = () => {};
  sc.add(() => closeChoice());
  // Native selects cannot wrap their closed value. Keep their change handlers and values,
  // while presenting the same choices in the frame's wrapping list.
  const wrapChoice = select => {
    const button = h('button', { type: 'button', class: 'nx-combo-btn', 'aria-haspopup': 'listbox', 'aria-expanded': 'false' });
    const host = h('div', { class: 'nx-combo' }, select, button);
    select.hidden = true;
    const sync = () => { button.textContent = select.selectedOptions[0]?.textContent || ''; };
    select.addEventListener('change', sync); sync();
    button.onclick = () => {
      closeChoice();
      let index = Math.max(0, select.selectedIndex);
      const list = h('ul', { class: 'nx-choice-options', role: 'listbox', tabindex: '0' });
      const popup = h('div', { class: 'nx-list' }, list);
      const options = [...select.options];
      const close = () => { popup.remove(); button.setAttribute('aria-expanded', 'false'); document.removeEventListener('pointerdown', outside, true); };
      const outside = e => { if (!popup.contains(e.target) && !button.contains(e.target)) close(); };
      const choose = i => { close(); select.value = options[i].value; select.dispatchEvent(new Event('change', { bubbles: true })); if (button.isConnected) button.focus(); };
      const highlight = () => [...list.children].forEach((n, i) => { n.classList.toggle('hl', i === index); n.setAttribute('aria-selected', String(i === index)); });
      options.forEach((o, i) => list.append(h('li', { role: 'option', onclick: () => choose(i) }, o.textContent)));
      document.querySelector('#layer').append(popup);
      const r = button.getBoundingClientRect(), canvas = document.createElement('canvas'), ctx = canvas.getContext('2d');
      ctx.font = getComputedStyle(button).font;
      const width = Math.min(innerWidth - 20, Math.max(r.width, ...options.map(o => ctx.measureText(o.textContent).width + 45)));
      popup.style.width = width + 'px';
      popup.style.left = Math.max(10, Math.min(r.left, innerWidth - width - 10)) + 'px';
      popup.style.top = Math.max(10, Math.min(r.bottom + 4, innerHeight - popup.offsetHeight - 10)) + 'px';
      list.onkeydown = e => {
        if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); close(); button.focus(); }
        else if (['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(e.key)) {
          e.preventDefault(); index = e.key === 'Home' ? 0 : e.key === 'End' ? options.length - 1 : (index + (e.key === 'ArrowDown' ? 1 : options.length - 1)) % options.length; highlight();
          list.children[index].scrollIntoView({ block: 'nearest' });
        } else if (['Enter', ' '].includes(e.key)) { e.preventDefault(); choose(index); }
      };
      closeChoice = close; button.setAttribute('aria-expanded', 'true'); highlight(); list.focus();
      document.addEventListener('pointerdown', outside, true);
    };
    return host;
  };
  const fire = debounce(() => { trigger(id, 'input'); trigger(id, 'change'); }, 500);
  const store = text => { last = text; S.val[id] = text; fire(); };
  const parse = text => {
    if (!String(text ?? '').trim()) return { ok: true, v: interactive() && spec ? (spec.blank !== undefined ? clone(spec.blank) : blank(spec)) : undefined };
    try { return { ok: true, v: JSON.parse(text) }; } catch (e) { return { ok: false }; }
  };
  const draw = () => {
    closeChoice();
    body.textContent = '';
    const text = get(id) ?? '';
    const p = parse(text);
    const edits = interactive();
    tools.style.display = edits || String(text).trim() ? '' : 'none';
    toggle.textContent = raw ? 'As a form' : 'As text';
    toggle.dataset.tip = raw ? 'Back to the controls' : 'Show or paste the same data as JSON text';
    if (raw || !p.ok) {
      ta.value = text; ta.readOnly = !edits;
      body.append(ta);
      if (!p.ok && !raw) body.append(h('div', { class: 'jf-note' }, 'This text is not complete JSON yet; the controls return once it is.'));
      return;
    }
    value = p.v;
    if (!edits) { body.append(value === undefined ? h('span', { class: 'jr-v dim' }, 'Nothing yet') : h('div', { class: 'jr' }, readout(value))); return; }
    const put = (v, redraw) => { value = v; store(JSON.stringify(v, null, 2)); if (redraw) draw(); };
    body.append(edit(spec || infer(value), value, put));
    body.querySelectorAll('select').forEach(select => { const anchor = document.createTextNode(''); select.before(anchor); anchor.replaceWith(wrapChoice(select)); });
  };
  const toggle = h('button', { class: 'jf-tool', onclick: () => { raw = !raw; draw(); } });
  const copy = h('button', { class: 'jf-tool', 'data-tip': 'Copy as JSON', onclick: () => navigator.clipboard?.writeText(String(get(id) ?? '')) }, 'Copy');
  const file = h('input', { type: 'file', accept: '.json,.jsonl,application/json', style: { display: 'none' } });
  const load = async f => {
    const text = await f.text();
    const rows = f.name.endsWith('.jsonl') ? '[' + text.split('\n').filter(l => l.trim()).join(',') + ']' : text;
    try { store(JSON.stringify(JSON.parse(rows), null, 2)); raw = false; draw(); } catch { S.hooks.toast?.({ kind: 'err', text: `${f.name} is not valid JSON` }); }
  };
  file.addEventListener('change', () => file.files[0] && load(file.files[0]));
  const open = h('button', { class: 'jf-tool', 'data-tip': 'Fill this from a .json or .jsonl file (or drop one here)', onclick: () => file.click() }, 'From file…');
  const tools = h('div', { class: 'jf-tools' }, toggle, copy, interactive() ? open : null, file);
  ta.addEventListener('input', () => store(ta.value));
  wrap.addEventListener('dragover', e => { if (interactive()) { e.preventDefault(); wrap.classList.add('drop'); } });
  wrap.addEventListener('dragleave', () => wrap.classList.remove('drop'));
  wrap.addEventListener('drop', e => { wrap.classList.remove('drop'); const f = e.dataTransfer?.files?.[0]; if (f && interactive()) { e.preventDefault(); load(f); } });
  wrap.append(tools, body);
  draw();
  sc.watch(id, () => { if ((get(id) ?? '') !== last) { last = get(id) ?? ''; if (!wrap.contains(document.activeElement) || !interactive()) draw(); } });
  return wrap;
}
