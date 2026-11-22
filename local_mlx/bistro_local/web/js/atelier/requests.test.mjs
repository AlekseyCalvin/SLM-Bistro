import test from 'node:test';
import assert from 'node:assert/strict';
import { requestKey, requestLane } from './requests.js';
const sleep = ms => new Promise(r => setTimeout(r, ms));
const deferred = () => { let resolve, reject; const promise = new Promise((a, b) => { resolve = a; reject = b; }); return { promise, resolve, reject }; };
test('stable payload keys ignore object insertion order', () => {
    assert.equal(requestKey({ b: 1, a: { y: 2, x: 3 } }), requestKey({ a: { x: 3, y: 2 }, b: 1 }));
});
test('success and failure remain settled until inputs change or explicit retry', async () => {
    let calls = 0; const errors = [], results = [];
    const q = requestLane({ wait: 5, request: async p => { calls++; if (p.bad) throw Error('missing'); return p; }, success: r => results.push(r), error: e => errors.push(e.message) });
    try {
        q.set({ bad: true }); await sleep(25);
        for (let i = 0; i < 100; i++) q.set({ bad: true });
        await sleep(25); assert.equal(calls, 1); assert.deepEqual(errors, ['missing']);
        q.set({ bad: true }, { force: true }); await sleep(25); assert.equal(calls, 2);
        q.set({ bad: false }); await sleep(25); q.set({ bad: false }); await sleep(25);
        assert.equal(calls, 3); assert.deepEqual(results, [{ bad: false }]);
    } finally { q.dispose(); }
});
test('drag bursts coalesce and slow requests serialize, suppressing stale success/error', async () => {
    const pending = [], seen = [], errors = []; let active = 0, peak = 0;
    const q = requestLane({ wait: 5, request: p => { active++; peak = Math.max(peak, active); const d = deferred(); pending.push({ p, ...d }); return d.promise.finally(() => active--); }, success: r => seen.push(r), error: e => errors.push(e.message) });
    try {
        for (let i = 0; i < 100; i++) q.set({ value: i });
        await sleep(25); assert.equal(pending.length, 1); assert.equal(pending[0].p.value, 99);
        q.set({ value: 100 }); await sleep(25); q.set({ value: 101 }); await sleep(25);
        assert.equal(pending.length, 1);
        pending[0].resolve(99); await sleep(25); assert.equal(pending.length, 2); assert.equal(pending[1].p.value, 101);
        q.set({ value: 102 }); pending[1].reject(Error('stale failure')); await sleep(25);
        pending[2].resolve(102); await sleep(25);
        assert.deepEqual(seen, [102]); assert.deepEqual(errors, []); assert.equal(peak, 1);
    } finally { q.dispose(); }
});
test('empty inputs and disposal cancel pending work and ignore running results', async () => {
    let calls = 0, seen = 0; const d = deferred();
    const q = requestLane({ wait: 5, request: () => { calls++; return d.promise; }, success: () => seen++ });
    q.set({ id: 1 }); q.set(null); await sleep(25); assert.equal(calls, 0);
    q.set({ id: 2 }); await sleep(25); assert.equal(calls, 1);
    q.set({ id: 3 }); q.dispose(); d.resolve('old'); await sleep(25);
    assert.equal(calls, 1); assert.equal(seen, 0);
});
