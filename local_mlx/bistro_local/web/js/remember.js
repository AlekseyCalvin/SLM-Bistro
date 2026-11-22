// Every control a person sets keeps its value across restarts (owner, 2026-11-19: "settings persist"). A user edit
// (core.set with {user: true}) is written to prefs '_values' under a stable key — module / section / page / label —
// because component ids change when the layout is rebuilt. At boot the remembered values are put back before the
// first module is drawn, without firing any handler. A dropdown only gets back a value it still offers; secrets,
// files, chats, tables, states and buttons are never remembered.
import { S, prop } from './core.js';
import { prefs } from './prefs.js';

const SKIP_T = new Set(['button', 'state', 'chatbot', 'file', 'image', 'audio', 'video', 'gallery', 'dataframe', 'html', 'markdown', 'json', 'timer', 'uploadbutton', 'downloadbutton']);
const KEYS = new Map(), IDS = new Map();
let P = null;

function keyOf(mod, sec, page, id, seen) {
  const label = prop(id, 'label') || prop(id, 'elem_id') || '';
  if (!label) return null;
  const base = [mod, sec, page, label].join(' / ');
  const n = (seen.get(base) || 0) + 1; seen.set(base, n);
  return n > 1 ? base + ' #' + n : base;
}

function eligible(id) {
  const c = S.comps[id];
  if (!c || SKIP_T.has(c.t)) return false;
  if (c.p.type === 'password' || prop(id, 'interactive') === false) return false;
  if (c.p.elem_id === 'nx-model-chooser') return false;   // follows the workspace
  if (/token|api key|password|secret/i.test(c.p.label || '')) return false;
  return true;
}

function build() {
  const seen = new Map();
  for (const m of S.schema.modules) for (const s of m.sections || []) for (const p of s.pages || []) for (const id of p.items || []) {
    if (!eligible(id) || KEYS.has(id)) continue;
    const k = keyOf(m.key, s.title, p.title || '', id, seen);
    if (k) { KEYS.set(id, k); IDS.set(k, id); }
  }
}

function fits(id, v) {
  const c = S.comps[id];
  if (v == null) return false;
  if (typeof v === 'string' && v.length > 20000) return false;
  if ((c.t === 'dropdown' || c.t === 'radio') && !prop(id, 'allow_custom_value')) {
    const vals = (prop(id, 'choices') || []).map(x => (Array.isArray(x) ? x[1] : x));
    const ok = x => vals.some(y => JSON.stringify(y) === JSON.stringify(x));
    return Array.isArray(v) && prop(id, 'multiselect') ? v.every(ok) : ok(v);
  }
  if (c.t === 'checkboxgroup') { const vals = (prop(id, 'choices') || []).map(x => (Array.isArray(x) ? x[1] : x)); return Array.isArray(v) && v.every(x => vals.includes(x)); }
  if (c.t === 'slider' || c.t === 'number') return typeof v === 'number' && Number.isFinite(v);
  if (c.t === 'checkbox') return typeof v === 'boolean';
  return typeof v === 'string' || typeof v === 'number' || typeof v === 'boolean' || Array.isArray(v);
}

export async function restoreValues() {
  build();
  P = await prefs('_values');
  let n = 0;
  for (const [k, v] of Object.entries(P.values)) {
    const id = IDS.get(k);
    if (id == null || !fits(id, v)) continue;
    S.val[id] = v; n++;
  }
  return n;
}

// called by core.set for user edits
export function remember(id, v) {
  const k = KEYS.get(+id);
  if (!k || !P) return;
  const def = S.def[+id];
  P.set(k, JSON.stringify(v) === JSON.stringify(def) ? null : v);
}
