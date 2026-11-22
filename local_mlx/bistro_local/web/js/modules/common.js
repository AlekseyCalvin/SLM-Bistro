import { S, h, api, get, prop } from '../core.js';
import { toast } from '../ui.js';
export { h };
export const idFor = (label, t) => +Object.keys(S.comps).find(k => (!t || S.comps[k].t === t) && prop(+k, 'label') === label);
export const bytes = n => n == null ? 'Unknown' : n >= 2 ** 30 ? `${(n / 2 ** 30).toFixed(2)} GiB` : n >= 2 ** 20 ? `${(n / 2 ** 20).toFixed(1)} MiB` : n >= 1024 ? `${(n / 1024).toFixed(1)} KiB` : `${n} B`;
export const count = n => n == null ? 'Unknown' : n >= 1e9 ? `${(n / 1e9).toFixed(2)} B` : n >= 1e6 ? `${(n / 1e6).toFixed(1)} M` : n.toLocaleString();
export const selectedModel = () => { const k = Object.keys(S.comps).find(k => prop(+k, 'elem_id') === 'nx-model-chooser'); return k == null ? '' : get(+k); };
export const error = e => toast({ kind: 'err', text: String(e.message || e) });
export async function request(path, body) { const r = await api(path, body); if (r.error) throw Error(r.error); return r; }
export function heading(text, note) { return h('div', { class: 'nx-page-t', 'data-tipmd': note || '' }, text); }
export function field(label, input, note, key) {
  if (!input.hasAttribute('aria-label')) input.setAttribute('aria-label', label);
  return h('div', { class: 'p7-field' }, h('span', { class: 'f-n has-info', 'data-tipmd': note || '', 'data-note': key || '' }, label), input);
}
export function select(choices, value, change, attrs = {}) {
  const s = h('select', { class: 'in', ...attrs });
  for (const c of choices) { const [label, val] = Array.isArray(c) ? c : [c, c]; s.append(h('option', { value: val }, label)); }
  s.value = String(value ?? ''); s.onchange = () => change(s.value); return s;
}
export function table(headers, rows, cls = '') {
  return h('table', { class: 'p7-table ' + cls }, h('thead', null, h('tr', null, headers.map(x => h('th', null, x)))), h('tbody', null, rows.map(cells => h('tr', null, cells.map(x => h('td', null, x))))));
}
