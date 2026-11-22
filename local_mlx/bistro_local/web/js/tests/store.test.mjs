// Run: node web/js/tests/store.test.mjs   (no browser: a tiny DOM stand-in covers what rx.js touches)
import assert from 'node:assert/strict';

// ── minimal DOM ─────────────────────────────────────────────────────────────────────────────────────────────────
class N {
  constructor(t) { this.nodeType = t; this.childNodes = []; this.parentNode = null; this.listeners = {}; }
  get nextSibling() { const p = this.parentNode; return p ? p.childNodes[p.childNodes.indexOf(this) + 1] || null : null; }
  append(...ks) { for (const k of ks) { k.remove?.(); k.parentNode = this; this.childNodes.push(k); } }
  insertBefore(k, ref) { k.remove(); k.parentNode = this; const i = ref ? this.childNodes.indexOf(ref) : -1; if (i < 0) this.childNodes.push(k); else this.childNodes.splice(i, 0, k); }
  remove() { const p = this.parentNode; if (p) { p.childNodes.splice(p.childNodes.indexOf(this), 1); this.parentNode = null; } }
  addEventListener(n, f) { (this.listeners[n] ||= []).push(f); }
  removeEventListener(n, f) { this.listeners[n] = (this.listeners[n] || []).filter(x => x !== f); }
}
class E extends N {
  constructor(tag) { super(1); this.tag = tag; this.attrs = {}; this.style = {}; this.className = ''; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  removeAttribute(k) { delete this.attrs[k]; }
  set textContent(v) { this.childNodes = [new T(String(v))]; }
  get text() { return this.childNodes.map(k => k.nodeType === 3 ? k.data : k.nodeType === 1 ? k.text : '').join(''); }
}
class T extends N { constructor(d) { super(3); this.data = d; } }
globalThis.document = { hidden: false, createElement: t => new E(t), createTextNode: d => new T(d), createComment: () => new N(8),
  addEventListener() {}, removeEventListener() {} };

const { S, set, get, apply, watch, prop, shown, index, indexContainers, sig, propSig, visible } = await import('../core.js');
const rx = await import('../rx.js');
const { signal, effect, el, each, dispose, topic } = rx;
const tick = (ms = 15) => new Promise(r => setTimeout(r, ms));
let n = 0;
const test = async (name, fn) => { try { await fn(); n++; console.log('ok  ', name); } catch (e) { console.log('FAIL', name, '\n', e); process.exitCode = 1; } };

// schema: 1 slider (value 3), 2 checkbox, 3 row [4], 4 textbox in row 3, 5 accordion [6], 6 textbox in accordion
index({ comps: {
  1: { t: 'slider', p: { value: 3 } }, 2: { t: 'checkbox', p: { value: false } }, 3: { t: 'row', p: {}, kids: [4] },
  4: { t: 'textbox', p: { value: 'a' } }, 5: { t: 'accordion', p: {}, kids: [6] }, 6: { t: 'textbox', p: { value: 'b' } } },
  deps: [{ id: 0, in: [1], out: [4], tg: [[1, 'change'], [1, 'input']], n: 'd' }] });
indexContainers();
const log = [];
S.deps = {}; S.trig.clear();
S.trig.set('1:change', [{ id: 9, in: [], out: [], tg: [], js: 'x' }]);   // js-only handler: run() takes the chain path

await test('set -> watch: synchronous, args (kind, src), new value visible', () => {
  const off = watch(1, (kind, src) => log.push([kind, src, get(1)]));
  set(1, 7, { src: 'me' });
  assert.deepEqual(log, [['value', 'me', 7]]);
  set(1, 8, { silent: true });
  assert.equal(log.length, 1); assert.equal(get(1), 8);
  off(); set(1, 9); assert.equal(log.length, 1);
});
await test('set fires change only on a real change, input when user', () => {
  const seen = [];
  S.trig.set('2:input', []); S.trig.set('2:change', []);
  const g = S.trig.get.bind(S.trig); S.trig.get = k => { seen.push(k); return g(k); };
  set(2, true, { user: true }); set(2, true, { user: true }); set(2, true);
  S.trig.get = g;
  assert.equal(seen.filter(k => k === '2:input').length, 2); assert.equal(seen.filter(k => k === '2:change').length, 1);
});
await test('apply with an update payload: props then value, notifications in order', () => {
  const k = []; const off = watch(4, kind => k.push(kind));
  apply(4, { __type__: 'update', visible: false, label: 'L', value: 'z' });
  off();
  assert.deepEqual(k, ['props', 'value']);
  assert.equal(prop(4, 'visible'), false); assert.equal(prop(4, 'label'), 'L'); assert.equal(get(4), 'z');
  apply(4, { __type__: 'update', visible: true }); assert.equal(get(4), 'z'); assert.equal(visible(4), true);
  apply(4, 'plain'); assert.equal(get(4), 'plain');
});
await test('shown walks hidden ancestors; accordions stay reachable; recomputes after changes', () => {
  assert.equal(shown(4), true);
  apply(3, { __type__: 'update', visible: false }); assert.equal(shown(4), false); assert.equal(shown(3), false);
  apply(3, { __type__: 'update', visible: true }); assert.equal(shown(4), true);
  apply(5, { __type__: 'update', visible: false }); assert.equal(shown(6), true); assert.equal(shown(5), false);
  apply(5, { __type__: 'update', visible: true });
  S.ov[4] = { visible: false }; assert.equal(shown(4), false);   // direct mutation
  S.ov[4] = {}; assert.equal(shown(4), true);
  S.comps[7] = { t: 'textbox', p: { visible: false } }; assert.equal(shown(7), false);
  S.comps[7] = { t: 'textbox', p: { visible: true } }; assert.equal(shown(7), true);   // re-registration seen
});
await test('direct S.val writes reach the signal, silently for watch', async () => {
  const seen = []; const off = watch(1, () => seen.push(1));
  S.val[1] = 42; assert.equal(get(1), 42); assert.equal(sig(1).value, 42); assert.equal(seen.length, 0);
  S.val[1] = undefined; set(1, 5, { user: true, fire: false }); assert.equal(sig(1).value, 5);
  off();
  assert.ok(1 in S.val); assert.ok(Object.keys(S.val).includes('1'));
  assert.equal(propSig(4).value, S.ov[4]);
});
await test('effect: runs now, re-runs on signal and S.val change, bursts batch to one run, dispose stops', async () => {
  const a = signal(1); let runs = 0, seen;
  const stop = effect(() => { runs++; seen = a.value + get(1); });
  assert.equal(runs, 1);
  a.value = 2; a.value = 3; a.value = 4; await tick();
  assert.equal(runs, 2); assert.equal(seen, 4 + get(1));
  set(1, 100); await tick(); assert.equal(runs, 3); assert.equal(seen, 104);
  S.val[1] = 200; await tick(); assert.equal(seen, 204);
  const r4 = runs; apply(1, { __type__: 'update', minimum: 1 }); await tick(); assert.equal(runs, r4);   // props are a separate signal
  stop(); a.value = 9; await tick(); assert.equal(seen, 204);
});
await test('effect cleanup runs before each re-run and on dispose', async () => {
  const a = signal(0), cl = []; const stop = effect(() => { const v = a.value; return () => cl.push(v); });
  a.value = 1; await tick(); stop(); assert.deepEqual(cl, [0, 1]);
});
await test('el: reactive attribute, text child and class update only what changed', async () => {
  const c = signal('x'), cls = signal('a'); let built = 0;
  const e = el('div', { class: () => cls.value, title: () => c.value === 'x' ? null : c.value }, 'static ', () => 'v=' + c.value, el('i', null, () => { built++; return 'k'; }));
  assert.equal(e.className, 'a'); assert.equal(e.text, 'static v=xk'); assert.equal('title' in e.attrs, false);
  c.value = 'y'; await tick();
  assert.equal(e.text, 'static v=yk'); assert.equal(e.attrs.title, 'y'); assert.equal(built, 1);
  dispose(e); c.value = 'z'; await tick(); assert.equal(e.text, 'static v=yk');
});
await test('el: function child may return nodes; swapped nodes are disposed', async () => {
  const on = signal(true), inner = signal(0); let innerRuns = 0;
  const e = el('div', null, () => on.value ? el('p', null, () => { innerRuns++; return 'n' + inner.value; }) : 'off');
  assert.equal(e.text, 'n0'); inner.value = 1; await tick(); assert.equal(e.text, 'n1');
  on.value = false; await tick(); assert.equal(e.text, 'off');
  const r = innerRuns; inner.value = 2; await tick(); assert.equal(innerRuns, r);
});
await test('each: keeps nodes per key, reorders, drops, and feeds the item signal', async () => {
  const list = signal([{ id: 'a', v: 1 }, { id: 'b', v: 2 }]); let made = 0;
  const e = el('ul', null, each(() => list.value, x => x.id, (x, i, item) => { made++; return el('li', null, () => x.id + item.value.v); }));
  const li = () => e.childNodes.filter(k => k.nodeType === 1);
  assert.deepEqual(li().map(k => k.text), ['a1', 'b2']);
  const [A, B] = li();
  list.value = [{ id: 'b', v: 5 }, { id: 'a', v: 1 }, { id: 'c', v: 3 }]; await tick();
  assert.deepEqual(li().map(k => k.text), ['b5', 'a1', 'c3']); assert.equal(made, 3);
  assert.equal(li()[0], B); assert.equal(li()[1], A);
  list.value = [{ id: 'c', v: 3 }]; await tick(); assert.deepEqual(li().map(k => k.text), ['c3']);
  list.value = [{ id: 'c', v: 3 }, { id: 'c', v: 4 }]; await tick(); assert.equal(li().length, 2);
});
await test('topic: one shared loop, since/topics in body, only while watched, backoff on error, pauses when hidden', async () => {
  rx._resetTopics(); Object.assign(rx.POLL, { backoff: 10, maxBackoff: 40 });
  const calls = []; let v = 0, fail = 1, resolveHold;
  globalThis.fetch = (url, init) => {
    const body = JSON.parse(init.body); calls.push({ url, body, at: Date.now() });
    if (fail > 0) { fail--; return Promise.resolve({ ok: false, status: 500, statusText: 'boom' }); }
    return new Promise((res, rej) => {
      init.signal.addEventListener('abort', () => rej(Object.assign(new Error('aborted'), { name: 'AbortError' })));
      const reply = () => res({ ok: true, json: async () => ({ v, topics: Object.fromEntries(body.topics.map(t => [t, { n: v, t }])) }) });
      if (calls.length === 2) { v = 1; reply(); } else resolveHold = () => { v++; reply(); };
    });
  };
  const jobs = topic('jobs'), packs = topic('packs'); assert.equal(topic('jobs'), jobs);
  await tick(30); assert.equal(calls.length, 0, 'idle while unwatched');
  let got; const stop = effect(() => { got = jobs.value; }); await tick(60);
  assert.equal(calls[0].url, '/api/state'); assert.deepEqual(calls[0].body.topics, ['jobs']); assert.equal(calls[0].body.since, 0); assert.equal(calls[0].body.wait, 20);
  assert.ok(calls.length >= 2, 'retried after the error'); assert.deepEqual(got, { n: 1, t: 'jobs' });
  const stop2 = effect(() => { void packs.value; }); await tick(40);
  const last = calls[calls.length - 1]; assert.deepEqual(last.body.topics.sort(), ['jobs', 'packs']); assert.equal(last.body.since, 0);
  resolveHold(); await tick(30); assert.equal(calls[calls.length - 1].body.since, 2, 'next request carries the version just seen');
  assert.deepEqual(jobs.value, { n: 2, t: 'jobs' });
  stop(); stop2(); await tick(20); const c = calls.length; await tick(60); assert.equal(calls.length, c, 'loop ends when nothing is watched');
  assert.deepEqual(jobs.value, { n: 2, t: 'jobs' }, 'last value readable unwatched');
  document.hidden = true; const c2 = calls.length; const s3 = effect(() => { void jobs.value; }); await tick(40); assert.equal(calls.length, c2, 'paused while hidden');
  s3(); rx._resetTopics(); document.hidden = false;
});
console.log(n, 'tests passed'); process.exit(process.exitCode || 0);
