// Store, events and handler calls. Every control is a component id from the exported layout; its value lives
// here whether or not it is on screen, so a control can appear in several places (inspector, composer, dialogs).

import { signal, reactive } from './rx.js';

// Values and property overrides live in `raw` and are mirrored by one signal per id, created on first read. S.val / S.ov
// are proxies, so a direct `S.val[id] = v` still works (it updates the signal, silently for `watch`) and a read inside an
// effect() is tracked. S.comps is a proxy too: assigning a component marks the layout changed, which `shown` depends on.
const raw = { val: {}, ov: {}, comps: {} };
const SIG = { equals: (a, b) => a === b && (a === null || typeof a !== 'object') };   // objects always count as changed
const VS = new Map(), OS = new Map();
const lazy = (m, r, id) => { let s = m.get(id); if (!s) { s = signal(r[id], SIG); m.set(id, s); } return s; };
export const sig = id => lazy(VS, raw.val, +id);
export const propSig = id => lazy(OS, raw.ov, +id);
const INT = /^\d+$/;
function mirror(r, m) {
  return new Proxy(r, {
    get(t, k) { if (typeof k === 'string' && INT.test(k)) lazy(m, r, +k).value; return t[k]; },
    set(t, k, v) { t[k] = v; if (typeof k === 'string' && INT.test(k)) { const s = m.get(+k); if (s) s.value = v; } return true; },
    deleteProperty(t, k) { delete t[k]; if (typeof k === 'string' && INT.test(k)) { const s = m.get(+k); if (s) s.value = undefined; } return true; },
  });
}
const layout = signal(0);
let layoutN = 0;
const bump = () => { layout.value = ++layoutN; };

export const S = {
  schema: null,
  comps: new Proxy(raw.comps, { set(t, k, v) { t[k] = v; bump(); return true; }, deleteProperty(t, k) { delete t[k]; bump(); return true; } }),
  val: mirror(raw.val, VS), ov: mirror(raw.ov, OS), def: {}, views: new Map(), trig: new Map(), after: new Map(), deps: {},
  running: new Map(), pending: new Map(), session: 'desk', hooks: { toast: null, ask: null, open: null, close: null, busy: null },
  timers: new Map(),
};

export const comp = id => S.comps[id];
export const type = id => S.comps[id]?.t;
export function prop(id, k) {
  const o = S.ov[id];
  if (o && k in o) return o[k];
  const c = S.comps[id];
  return c ? c.p[k] : undefined;
}
export const get = id => S.val[id];
export const visible = id => prop(id, 'visible') !== false;

export function watch(id, fn) {
  let s = S.views.get(id);
  if (!s) { s = new Set(); S.views.set(id, s); }
  s.add(fn);
  return () => s.delete(fn);
}
function notify(id, kind, src) {
  const s = S.views.get(+id);
  if (s) for (const f of [...s]) { try { f(kind, src); } catch (e) { console.error(e); } }
}

export function equal(a, b) {
  if (a === b) return true;
  if (typeof a !== typeof b || a === null || b === null || typeof a !== 'object') return false;
  try { return JSON.stringify(a) === JSON.stringify(b); } catch { return false; }
}

// set a value; user edits fire `input`, any real change fires `change` (Gradio semantics)
export function set(id, v, o = {}) {
  id = +id;
  const old = raw.val[id];
  S.val[id] = v;
  if (!o.silent) notify(id, 'value', o.src);
  if (o.user) S.hooks?.remember?.(id, v);   // remember.js: survives a restart
  if (o.fire === false) return;
  if (o.user) trigger(id, 'input');
  if (!equal(old, v)) trigger(id, 'change');
}

export function apply(id, v) {
  id = +id;
  if (v && typeof v === 'object' && !Array.isArray(v) && v.__type__ === 'update') {
    const props = {};
    for (const k in v) if (k !== '__type__' && k !== 'value') props[k] = v[k];
    if (Object.keys(props).length) {
      S.ov[id] = { ...(raw.ov[id] || {}), ...props };
      notify(id, 'props');
      if ('every' in props || 'active' in props || 'value' in props) retime(id);
    }
    if ('value' in v) set(id, v.value);
    return;
  }
  set(id, v);
}

export function index(schema) {
  S.schema = schema;
  for (const k in schema.comps) {
    const c = schema.comps[k];
    S.comps[+k] = c;
    if ('value' in c.p) { S.val[+k] = c.p.value; S.def[+k] = c.p.value; }
  }
  const read = new Set(schema.deps.flatMap(d => d.in)), written = new Set(schema.deps.flatMap(d => d.out));
  S.outOnly = new Set([...written].filter(i => !read.has(i)));
  for (const d of schema.deps) {
    S.deps[d.id] = d;
    for (const [t, ev] of d.tg) {
      if (ev === 'then' || ev === 'success' || ev === 'failure') {
        if (d.after != null) push(S.after, d.after, d);
      } else push(S.trig, `${t}:${ev}`, d);
    }
  }
}
function push(m, k, v) { const a = m.get(k); if (a) a.push(v); else m.set(k, [v]); }

export function has(id, ev) { return S.trig.has(`${id}:${ev}`); }
export function trigger(id, ev, ed) {
  const ds = S.trig.get(`${id}:${ev}`);
  if (ds) for (const d of ds) run(d, ed);
}

// ── visibility through layout containers (rows, groups, columns a handler can hide) ───────────────────────────
const ancestors = new Map();
const ancVer = signal(0);
export function indexContainers() {
  for (const k in S.comps) {
    const c = S.comps[k];
    if (c.kids) for (const kid of c.kids) { if (kid === +k) continue; const a = ancestors.get(kid) || []; a.push(+k); ancestors.set(kid, a); }
  }
  for (const [kid, list] of ancestors) for (const anc of list) watch(anc, kind => { if (kind === 'props') notify(kid, 'props'); });
  ancVer.update(n => n + 1);
}
// derived: tracks the control's own `visible`, every ancestor's (accordions stay reachable), the layout and the container index
const shownOf = reactive(id => {
  void layout.value; void ancVer.value;
  if (prop(id, 'visible') === false) return false;
  for (const a of ancestors.get(id) || []) if (S.comps[a].t !== 'accordion' && prop(a, 'visible') === false) return false;
  return true;
});
export const shown = id => shownOf(+id);

// ── handler calls ─────────────────────────────────────────────────────────────────────────────────────────────
export async function stream(url, body, onMsg, signal) {
  const r = await fetch(url, { method: 'POST', body: JSON.stringify(body), headers: { 'Content-Type': 'application/json' }, signal });
  if (!r.ok) throw new Error((await r.text()) || r.statusText);
  const reader = r.body.getReader();
  const dec = new TextDecoder();
  let buf = '';
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf('\n')) >= 0) {
      const line = buf.slice(0, i); buf = buf.slice(i + 1);
      if (line.trim()) onMsg(JSON.parse(line));
    }
  }
  if (buf.trim()) onMsg(JSON.parse(buf));
}

export async function api(path, body) {
  const r = await fetch(path, body === undefined ? undefined : { method: 'POST', body: JSON.stringify(body), headers: { 'Content-Type': 'application/json' } });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}

function wire(id) {
  const t = type(id);
  if (t === 'state') return null;
  const v = S.val[id];
  return v === undefined ? null : v;
}

const JS_INPUTS = {
  monitor: () => [!!document.querySelector('.nx-dlg[data-eid="nx-monitor-dialog"]') && !document.hidden],
};

function runJs(d, inputs) {
  const js = String(d.js || '');
  let m;
  if ((m = js.match(/bistroOpen\('([^']+)'\)/))) S.hooks.open?.(m[1]);
  if ((m = js.match(/bistroClose\('([^']+)'\)/))) S.hooks.close?.(m[1]);
  if (js.includes('nx-telem-live') && inputs && inputs[0]) {
    const tele = Object.keys(S.comps).find(k => S.comps[k].p.elem_id === 'nx-telem-live');
    if (tele) set(+tele, inputs[0], { fire: false });
  }
  if (js.includes('nx-monitor-live') && inputs && inputs[0]) {   // the monitor's fresh sample goes into its panel
    const live = Object.keys(S.comps).find(k => S.comps[k].p.elem_id === 'nx-monitor-live');
    if (live) set(+live, inputs[0], { fire: false });
  }
}

export async function run(d, ed) {
  for (const c of d.cancels || []) S.running.get(c)?.abort();
  let inputs = d.in.map(wire);
  if (d.js && String(d.js).includes('nx-monitor-dialog')) inputs = JS_INPUTS.monitor();
  if (d.js && !d.back) { runJs(d, inputs); chain(d, true); return; }
  if (!d.back) { chain(d, true); return; }
  if (S.running.has(d.id)) { S.pending.set(d.id, ed ?? null); return; }
  const ctrl = new AbortController();
  S.running.set(d.id, ctrl);
  S.hooks.busy?.(d, true);
  let ok = true, skipped = false;
  try {
    await stream('/api/run', { fn: d.id, values: inputs, session: S.session, ed: ed ?? null }, msg => {
      if (msg.data) d.out.forEach((o, i) => { if (i < msg.data.length) apply(o, msg.data[i]); });
      else if (msg.error) { ok = false; S.hooks.toast?.({ kind: 'err', title: d.n || 'Error', text: msg.error }); }
      else if (msg.note) S.hooks.toast?.({ kind: msg.note.kind === 'warning' ? 'warn' : 'info', text: msg.note.text });
      else if (msg.ask) S.hooks.ask?.(msg.ask, d);
      else if (msg.skip) skipped = true;
    }, ctrl.signal);
  } catch (e) {
    if (e.name !== 'AbortError') { ok = false; S.hooks.toast?.({ kind: 'err', title: d.n || 'Error', text: String(e.message || e) }); }
  }
  S.running.delete(d.id);
  S.hooks.busy?.(d, false);
  if (S.pending.has(d.id)) { const p = S.pending.get(d.id); S.pending.delete(d.id); run(d, p); return; }
  chain(d, ok, skipped);
}

function chain(d, ok) {
  for (const n of S.after.get(d.id) || []) {
    if (n.succ && !ok) continue;
    if (n.fail && ok) continue;
    run(n);
  }
}

export function isRunning(pred) {
  for (const id of S.running.keys()) if (pred(S.deps[id])) return true;
  return false;
}

// ── timers (Gradio Timer components) ──────────────────────────────────────────────────────────────────────────
const SLOW = { 0.6: 2.5 };   // progress polls slow down while nothing runs
export function retime(id) {
  if (type(id) !== 'timer') return;
  if (S.schema.deps.some(d => d.n === 'progress' && d.tg.some(([t]) => +t === +id))) return; // load topic replaces the old Activity timer
  if (S.schema.deps.some(d => d.tg.some(([t]) => +t === +id) && d.out.length && d.out.every(o => prop(o, 'elem_id') === 'nx-telem-live'))) return; // telemetry.js reads frame.telemetry instead
  clearInterval(S.timers.get(id));
  S.timers.delete(id);
  if (prop(id, 'active') === false) return;
  let every = +(prop(id, 'value') ?? get(id) ?? 1) || 1;
  const fast = every;
  // the system monitor's timer asks only while its dialog is open (opening it fires one tick at once, ui.js)
  const monitor = S.schema.deps.some(d => d.tg.some(([t]) => +t === +id) && d.js && String(d.js).includes('nx-monitor-dialog'));
  const tick = () => {
    if (document.hidden) return;
    if (monitor && !JS_INPUTS.monitor()[0]) return;
    if (SLOW[fast] && S.running.size === 0) {
      tick.n = (tick.n || 0) + 1;
      if (tick.n % Math.round(SLOW[fast] / fast)) return;
    }
    trigger(id, 'tick');
  };
  S.timers.set(id, setInterval(tick, Math.max(every, 0.5) * 1000));
}
export function startTimers() { for (const k in S.comps) if (S.comps[k].t === 'timer') retime(+k); }

// ── helpers ───────────────────────────────────────────────────────────────────────────────────────────────────
export function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  if (attrs) for (const k in attrs) {
    const v = attrs[k];
    if (v == null || v === false) continue;
    if (k === 'class') el.className = v;
    else if (k === 'html') el.innerHTML = v;
    else if (k === 'text') el.textContent = v;
    else if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else if (k === 'style' && typeof v === 'object') Object.assign(el.style, v);
    else el.setAttribute(k, v === true ? '' : v);
  }
  for (const kid of kids.flat()) if (kid != null && kid !== false) el.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  return el;
}
export const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
export function debounce(fn, ms) { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; }
export function store(key, v) {
  try { if (v === undefined) return JSON.parse(localStorage.getItem('nx.' + key) || 'null'); localStorage.setItem('nx.' + key, JSON.stringify(v)); } catch { return null; }
}
export const ICON = {
  folder: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round"><path d="M3 6.5A1.5 1.5 0 0 1 4.5 5h4.2l2 2.2h8.8A1.5 1.5 0 0 1 21 8.7v9.8a1.5 1.5 0 0 1-1.5 1.5h-15A1.5 1.5 0 0 1 3 18.5z"/></svg>',
  reset: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M3.2 6.2A5 5 0 1 1 3 10"/><path d="M3 2.6v3.8h3.8"/></svg>',
  close: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"><path d="M4 4l8 8M12 4l-8 8"/></svg>',
  clip: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M20.5 11.5 12 20a5 5 0 0 1-7.1-7.1l8.6-8.6a3.3 3.3 0 0 1 4.7 4.7l-8.5 8.6a1.7 1.7 0 0 1-2.4-2.4l7.9-7.9"/></svg>',
  collapse: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M10 3 5 8l5 5"/></svg>',
  expand: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M6 3l5 5-5 5"/></svg>',
  wide: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><rect x="1.5" y="3" width="13" height="10"/><path d="M6 3v10"/></svg>',
  tools: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M14.7 6.3a4 4 0 0 0-5.4 5.2L3.6 17.2a1.6 1.6 0 0 0 2.3 2.3l5.7-5.7a4 4 0 0 0 5.2-5.4l-2.4 2.4-2.2-.4-.4-2.2z"/></svg>',
  copy: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><rect x="5" y="5" width="9" height="9"/><path d="M11 5V2H2v9h3"/></svg>',
  open: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"><path d="M9 2h5v5M14 2 7 9M12 9.5V14H2V4h4.5"/></svg>',
};
