// The page's reactive layer, on the vendored Signalium build (../vendor/signalium.js).
//   signal(v)            .value / .update(fn)          reactive(fn)  memoized derivation (call it)
//   effect(fn) -> stop   fn runs now and again after any signal it read changed. Signalium flushes dirty watchers once
//                        per macrotask, so a burst of synchronous writes re-runs an effect once. fn may return a cleanup.
//   topic(name)          a signal-like object (`.value`) fed by one shared long poll of POST /api/state
//   el(tag, attrs, ...kids), each(list, key, render), bind(parent, fn), dispose(node)   DOM that updates in place
// Constraint: without Signalium's Babel transform, signals read after the first `await` of an async reactive are not
// tracked. Read everything before awaiting, or feed a signal from the async code (topic() does this through a relay).
import { signal, reactive, watcher, relay, task } from '../vendor/signalium.js';

export { signal, reactive, watcher, relay, task };

const doc = () => globalThis.document;
const noop = () => {};

export function effect(fn) {
  let cleanup, dead = false;
  const w = watcher(() => {
    if (dead) return {};
    if (typeof cleanup === 'function') { try { cleanup(); } catch (e) { console.error(e); } }
    cleanup = undefined;
    try { const r = fn(); if (typeof r === 'function') cleanup = r; } catch (e) { console.error(e); }
    return {};   // a fresh object every run, so the watcher always counts a re-run as a change
  });
  const off = w.addListener(noop, { skipInitial: true });
  void w.value;   // first run now
  return () => {
    if (dead) return;
    dead = true; off();
    if (typeof cleanup === 'function') { try { cleanup(); } catch (e) { console.error(e); } }
    cleanup = undefined;
  };
}

// ── topics: one long-poll loop for every watched topic ────────────────────────────────────────────────────────────
export const POLL = { url: '/api/state', wait: 20, backoff: 500, maxBackoff: 15000 };
const LAST = new Map();       // last value seen per topic, readable without being watched
const SINKS = new Map();      // name -> relay state, present while the topic is watched
const TOPICS = new Map();
let since = 0, ctl = null, gen = 0, backoff = 0;
const same = (a, b) => { if (a === b) return true; try { return JSON.stringify(a) === JSON.stringify(b); } catch { return false; } };
const sleep = ms => new Promise(r => setTimeout(r, ms));
const visible = () => new Promise(r => {
  const d = doc();
  if (!d || !d.hidden) return r();
  const f = () => { if (!d.hidden) { d.removeEventListener('visibilitychange', f); r(); } };
  d.addEventListener('visibilitychange', f);
});

function restart() {   // topic set changed: end the request in flight; a new topic needs a full read, so `since` resets
  ctl?.abort();
  ctl = null;
  if (!SINKS.size) { gen++; return; }
  if (!ctl) loop(++gen);
}
async function loop(my) {
  while (my === gen && SINKS.size) {
    try {
      await visible();
      if (my !== gen) return;
      ctl = new AbortController();
      const r = await globalThis.fetch(POLL.url, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, signal: ctl.signal,
        body: JSON.stringify({ topics: [...SINKS.keys()], since, wait: POLL.wait }),
      });
      if (!r.ok) throw new Error(r.statusText || String(r.status));
      const j = await r.json();
      if (my !== gen) return;
      backoff = 0;
      if (typeof j.v === 'number') since = j.v;
      for (const k in j.topics || {}) {
        LAST.set(k, j.topics[k]);
        const s = SINKS.get(k);
        if (s && !same(s.value, j.topics[k])) s.value = j.topics[k];
      }
    } catch (e) {
      if (my !== gen) return;
      if (e && e.name === 'AbortError') continue;
      backoff = backoff ? Math.min(backoff * 2, POLL.maxBackoff) : POLL.backoff;
      await sleep(backoff);
    }
  }
}

export function topic(name) {
  let t = TOPICS.get(name);
  if (t) return t;
  const r = relay(state => {
    SINKS.set(name, state);
    state.value = LAST.get(name);
    since = 0;
    restart();
    return () => { SINKS.delete(name); restart(); };
  });
  t = { name, get value() { const v = r.value; return v === undefined ? LAST.get(name) : v; } };
  TOPICS.set(name, t);
  return t;
}
export function _resetTopics() { gen++; ctl?.abort(); ctl = null; SINKS.clear(); LAST.clear(); TOPICS.clear(); since = 0; backoff = 0; }

// ── DOM ───────────────────────────────────────────────────────────────────────────────────────────────────────────
const owned = new WeakMap();   // node -> stop functions of the effects that keep it up to date
function own(node, off) { const a = owned.get(node); if (a) a.push(off); else owned.set(node, [off]); }
export function dispose(node) {
  if (!node) return;
  const a = owned.get(node);
  if (a) { owned.delete(node); for (const f of a) f(); }
  if (node.childNodes) for (const k of [...node.childNodes]) dispose(k);
}

function setAttr(e, k, v, prev) {
  if (k[0] === '.') { e[k.slice(1)] = v; return; }
  const off = v == null || v === false;
  if (k === 'class') e.className = off ? '' : v;
  else if (k === 'html') e.innerHTML = off ? '' : v;
  else if (k === 'text') e.textContent = off ? '' : v;
  else if (k === 'style' && v && typeof v === 'object') {
    if (prev && typeof prev === 'object') for (const p in prev) if (!(p in v)) e.style[p] = '';
    Object.assign(e.style, v);
  } else if (off) e.removeAttribute(k);
  else e.setAttribute(k, v === true ? '' : v);
}

const mine = new WeakSet();   // text nodes this layer made, safe to rewrite in place
function nodesOf(v, prev, out) {
  if (Array.isArray(v)) { for (const x of v) nodesOf(x, prev, out); return; }
  if (v == null || v === false || v === true) return;
  if (v.nodeType) { out.push(v); return; }
  const p = prev[out.length];
  if (p && p.nodeType === 3 && mine.has(p)) { p.data = String(v); out.push(p); return; }
  const t = doc().createTextNode(String(v));
  mine.add(t); out.push(t);
}

// Fill [start, end) under `parent` with whatever `fn` returns (node, string, array), reusing nodes that stay.
export function bind(parent, fn, owner = parent) {
  const start = doc().createComment(''), end = doc().createComment('');
  parent.append(start, end);
  let cur = [];
  own(owner, effect(() => {
    const out = [];
    nodesOf(fn(), cur, out);
    const keep = new Set(out);
    for (const n of cur) if (!keep.has(n)) { n.remove(); dispose(n); }
    const p = end.parentNode;
    if (!p) { cur = out; return; }
    let pos = start.nextSibling;
    for (const n of out) { if (pos === n) pos = pos.nextSibling; else p.insertBefore(n, pos); }
    cur = out;
  }));
  return parent;
}

export function el(tag, attrs, ...kids) {
  const e = doc().createElement(tag);
  if (attrs) for (const k in attrs) {
    const v = attrs[k];
    if (k.startsWith('on') && typeof v === 'function') { e.addEventListener(k.slice(2), v); continue; }
    if (typeof v === 'function') { let prev; own(e, effect(() => { const x = v(); setAttr(e, k, x, prev); prev = x; })); continue; }
    if (v == null || v === false) continue;
    setAttr(e, k, v);
  }
  for (const kid of kids.flat(Infinity)) {
    if (typeof kid === 'function') bind(e, kid);
    else if (kid != null && kid !== false) e.append(kid.nodeType ? kid : doc().createTextNode(String(kid)));
  }
  return e;
}

// Keyed list for use as an `el` child: render(item, index, itemSignal) runs once per key and must return a Node.
// A later item under the same key lands in itemSignal; the node is kept, so focus and scroll survive.
export function each(listFn, keyFn, renderFn) {
  let cache = new Map();
  return () => {
    const next = new Map(), out = [];
    let i = 0;
    for (const it of listFn() || []) {
      let k = keyFn(it, i);
      if (next.has(k)) { let n = 2; while (next.has(`${k}#${n}`)) n++; k = `${k}#${n}`; }
      let e = cache.get(k);
      if (e) { e.item.value = it; } else { const item = signal(it, { equals: false }); e = { item, node: renderFn(it, i, item) }; }
      next.set(k, e); out.push(e.node); i++;
    }
    cache = next;
    return out;
  };
}
