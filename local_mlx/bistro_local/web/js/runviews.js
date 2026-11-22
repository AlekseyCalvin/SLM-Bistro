// What a run is doing, in space. Two readings of the same logged numbers, nothing simulated:
//   Relief: one signal over the steps, repeated at growing smoothing spans (front row raw, back row the long trend).
//   Path: three signals against each other, one point per logged step, coloured from the first step to the latest.
import { h, store } from './core.js';
import { scene } from './scene3d.js';
import { menu } from './ui.js';
import { instrumentPanel, terrainScene, RUN_NOTES } from './atelier/run_instruments.js';

const num = v => typeof v === 'number' && isFinite(v);
const NICE = { loss: 'loss', eval_loss: 'validation loss', learning_rate: 'learning rate', lr: 'learning rate', grad_norm: 'gradient norm',
               step: 'step', moved: 'accumulated lr × gradient norm', dloss: 'loss change', epoch: 'epoch', rewards_margins: 'preference margin',
               optimizer_gradient_norm:'optimizer gradient norm', update_norm:'measured update norm', effective_lr:'effective learning rate', update_to_weight:'update / weight', descent_alignment:'descent alignment', mean_token_accuracy: 'token accuracy', reward: 'reward', kl: 'KL' };
export const nice = k => NICE[k] || k.replace(/_/g, ' ');
const fmt = v => !num(v) ? '' : Math.abs(v) >= 1000 || (Math.abs(v) < 0.01 && v) ? v.toExponential(1) : String(+v.toPrecision(3));

// One row per logged step. The lr × gradient-norm sum is a logged-sample proxy,
// not displacement of the weights; no missing-step values are filled in.
export function rowsOf(ms) {
  const by = new Map();
  for (const m of ms) { if (!num(m.step)) continue; by.set(m.step, Object.assign(by.get(m.step) || {}, m)); }
  const rows = [...by.values()].sort((a, b) => a.step - b.step);
  for(const r of rows){const o=r.instruments?.optimizer;for(const [key,source] of [['update_norm','update_norm'],['optimizer_gradient_norm','gradient_norm'],['effective_lr','effective_lr'],['update_to_weight','update_to_weight'],['descent_alignment','descent_alignment']])if(num(o?.[source]))r[key]=o[source];}
  let moved = 0, prev = null;
  for (const r of rows) {
    const lr = num(r.learning_rate) ? r.learning_rate : r.lr;
    if (num(lr) && num(r.grad_norm)) { moved += lr * r.grad_norm; r.moved = moved; }
    if (num(r.loss)) { if (prev != null) r.dloss = r.loss - prev; prev = r.loss; }
  }
  return rows;
}
export function keysOf(rows) {
  const n = new Map();
  for (const r of rows) for (const [k, v] of Object.entries(r)) if (num(v) && !['max_steps', 'kind', 't', 'time', 'iteration'].includes(k)) n.set(k, (n.get(k) || 0) + 1);
  return [...n].filter(([, c]) => c >= 2).map(([k]) => k);
}

function scale(vals) {   // → [-1, 1]; a log axis where the values are positive and span more than a decade
  const v = vals.filter(num);
  let lo = Math.min(...v), hi = Math.max(...v);
  const log = lo > 0 && hi / lo > 12;
  if (log) { lo = Math.log(lo); hi = Math.log(hi); }
  const d = hi - lo || 1;
  return { f: x => ((log ? Math.log(x) : x) - lo) / d * 2 - 1, lo: Math.min(...v), hi: Math.max(...v), log };
}
const thin = (a, n) => a.length <= n ? a : Array.from({ length: n }, (_, i) => a[Math.round(i * (a.length - 1) / (n - 1))]);
const FLOOR = [[-1, -1, -1], [1, -1, -1], [1, -1, 1], [-1, -1, 1], [-1, -1, -1]];

function relief(rows, key, marks) {
  const src = thin(rows.filter(r => num(r[key])), 150);
  if (src.length < 4) return null;
  const n = src.length, sy = scale(src.map(r => r[key])), sx = scale(src.map(r => r.step));
  const v = src.map(r => sy.f(r[key])), K = 11, top = Math.max(2, n / 3), grid = [], spans = [];
  for (let k = 0; k < K; k++) {
    const span = Math.pow(top, k / (K - 1)), a = 2 / (span + 1), fw = [], bw = [];
    let e = v[0];
    for (let i = 0; i < n; i++) { e += a * (v[i] - e); fw[i] = e; }
    e = v[n - 1];
    for (let i = n - 1; i >= 0; i--) { e += a * (v[i] - e); bw[i] = e; }
    spans.push(span);
    grid.push(src.map((r, i) => [sx.f(r.step), (fw[i] + bw[i]) / 2, k / (K - 1) * 2 - 1]));
  }
  const it = [{ t: 'line', pts: FLOOR, c: 'sepia', a: .35, w: 1 }];
  for (let k = K - 1; k >= 1; k--) it.push({ t: 'line', pts: grid[k], c: 'gilt', a: .22 + .5 * (1 - k / K), w: 1 });
  for (let i = 0; i < n; i += Math.max(1, Math.round(n / 22))) it.push({ t: 'line', pts: grid.map(g => g[i]), c: 'gilt', a: .2, w: .9 });
  it.push({ t: 'line', pts: grid[0], c: 'verm', c2: RGBT, w: 2.4 });
  it.push({ t: 'line', pts: grid[K - 1], c: 'ink', a: .8, w: 1.5 });
  it.push({ t: 'pt', p: grid[0][n - 1], c: 'teal', r: 5 });
  for (const m of marks || []) {   // saved checkpoints stand on the floor under the step they were written at
    if (m.step < src[0].step || m.step > src[n - 1].step) continue;
    const j = src.reduce((b, r, i) => Math.abs(r.step - m.step) < Math.abs(src[b].step - m.step) ? i : b, 0);
    it.push({ t: 'line', pts: [[grid[0][j][0], -1, -1], grid[0][j]], c: 'gilt', a: .7, w: 1 }, { t: 'pt', p: [grid[0][j][0], -1, -1], c: 'gilt', r: 3.5 });
  }
  if (key === 'loss') for (const r of rows) if (num(r.eval_loss)) it.push({ t: 'pt', p: [sx.f(r.step), Math.max(-1.2, Math.min(1.2, sy.f(r.eval_loss))), -1], c: 'ink', r: 4, ring: true });
  it.push({ t: 'text', p: [-1, -1.16, -1], s: `step ${src[0].step}` }, { t: 'text', p: [1, -1.16, -1], s: `step ${src[n - 1].step}`, al: 'right' },
    { t: 'text', p: [-1.06, 1, -1], s: fmt(sy.hi), al: 'right' }, { t: 'text', p: [-1.06, -1, -1], s: fmt(sy.lo), al: 'right' });
  return { items: it, note: `${nice(key)}${sy.log ? ' (log scale)' : ''} · red-to-blue row: as logged · rows behind it: the same signal smoothed over longer spans, up to ~${Math.round(spans[K - 1])} steps (white)` };
}
const RGBT = [62, 207, 224];

function path(rows, ax, marks) {
  const src = thin(rows.filter(r => ax.every(k => num(r[k]))), 320);
  if (src.length < 3) return null;
  const sc = ax.map(k => scale(src.map(r => r[k])));
  const P = src.map(r => [sc[0].f(r[ax[0]]), sc[1].f(r[ax[1]]), sc[2].f(r[ax[2]])]);   // x across, y up, z into the screen
  const it = [];
  for (let i = 0; i <= 4; i++) { const t = i / 2 - 1; it.push({ t: 'line', pts: [[t, -1, -1], [t, -1, 1]], c: 'sepia', a: .22, w: .9 }, { t: 'line', pts: [[-1, -1, t], [1, -1, t]], c: 'sepia', a: .22, w: .9 }); }
  it.push({ t: 'line', pts: P.map(p => [p[0], -1, p[2]]), c: 'sepia', a: .55, w: 1.1 });   // the path's shadow on the floor
  for (let i = 0; i < P.length; i += Math.max(1, Math.round(P.length / 14))) it.push({ t: 'line', pts: [[P[i][0], -1, P[i][2]], P[i]], c: 'gilt', a: .25, w: .9 });
  it.push({ t: 'line', pts: P, c: 'verm', c2: RGBT, w: 2.3 });
  it.push({ t: 'pt', p: P[0], c: 'verm', r: 4 }, { t: 'pt', p: P[P.length - 1], c: 'teal', r: 5.5 });
  for (const m of marks || []) {
    const j = src.reduce((b, r, i) => Math.abs(r.step - m.step) < Math.abs(src[b].step - m.step) ? i : b, 0);
    if (Math.abs(src[j].step - m.step) <= Math.max(2, (src[src.length - 1].step - src[0].step) / 40)) it.push({ t: 'pt', p: P[j], c: 'gilt', r: 5, ring: true });
  }
  const span = i => `${nice(ax[i])} ${fmt(sc[i].lo)} → ${fmt(sc[i].hi)}${sc[i].log ? ' (log)' : ''}`;
  it.push({ t: 'text', p: [1.1, -1, -1], s: 'across →' }, { t: 'text', p: [-1.1, 1, -1], s: 'up', al: 'right' }, { t: 'text', p: [-1.1, -1, 1], s: 'deep', al: 'right' });
  return { items: it, note: `across: ${span(0)} · up: ${span(1)} · deep: ${span(2)} · steps ${src[0].step} → ${src[src.length - 1].step} · rings: checkpoints` };
}

export function runView(host) {
  const st = Object.assign({ mode: 'relief', key: 'loss', ax: ['moved', 'loss', 'grad_norm'], spin: true }, store('atelier.view3d') || {});
  const box = h('div', { class: 'rv' });
  const bar = h('div', { class: 'rv-bar' });
  const stage = h('div', { class: 'rv-stage' });
  const note = h('div', { class: 'rv-note' });
  box.append(bar);
  const panel = instrumentPanel(box);
  box.append(stage, note);
  host.append(box);
  const sc = scene(stage, { spin: st.spin });
  let rows = [], marks = [], keys = [], readings = null;
  const save = () => store('atelier.view3d', st);
  const sel = (cur, opts, on, tip) => {
    const s = h('button', { class: 'b rv-sel', 'data-role':'open', 'data-tip': tip, 'aria-label': tip }, nice(cur));
    s.onclick = () => menu(s, opts.map(k => ({label:nice(k),run:()=>{on(k);save();controls();draw();}})));
    return s;
  };
  function controls() {
    bar.textContent = '';
    const tab = (k, label, tip) => { const b = h('button', { class: 'b rv-tab' + (st.mode === k ? ' on' : ''), 'data-tip': tip }, label); b.onclick = () => { st.mode = k; save(); controls(); draw(); }; return b; };
    bar.append(tab('relief', 'Relief', 'One signal over the steps. The front row is the signal as logged; every row behind it is the same signal smoothed over a longer span, so noise sits in front and the trend at the back.'),
      tab('path', 'Path', 'Three signals plotted against each other, one point per logged step. Axes are recorded signals or the stated lr × gradient-norm sum. This sum is an update-size proxy, not measured displacement of the weights.'));
    for (const [mode, label] of [['sample','Sample'],['flow','Flow'],['optimizer','Optimizer'],['terrain','Terrain']]) {const b=tab(mode,label,'Measured run readings; unavailable signals are left empty.');b.removeAttribute('data-tip');b.setAttribute('data-tipmd',RUN_NOTES[mode]);bar.append(b);}
    const axes=h('div',{class:'rv-axes'});
    if (st.mode === 'relief') axes.append(sel(st.key, keys.filter(k => !['step', 'moved', 'epoch'].includes(k)), v => { st.key = v; }, 'The signal the relief is built from'));
    else if (st.mode === 'path') st.ax.forEach((a, i) => axes.append(h('div',{class:'rv-axis'},h('span', { class: 'rv-ax' }, ['across', 'up', 'deep'][i]), sel(a, keys, v => { st.ax[i] = v; }, 'Signal on this axis. The update-size proxy adds learning rate × gradient norm only when both are logged; “loss change” is the difference from the previous logged step.'))));
    if(axes.childNodes.length)bar.append(axes);
    const sp = h('button', { class: 'b rv-tab' + (st.spin ? ' on' : ''), 'data-tip': 'Turn slowly. Drag the figure to turn it yourself.' }, 'Spin');
    sp.onclick = () => { st.spin = sc.spin(); sp.classList.toggle('on', st.spin); save(); };
    const gestures=h('div',{class:'rv-gestures'});
    gestures.append(h('span', { class: 'rv-sp' }), sp, h('button', { class: 'b rv-tab', onclick: () => sc.zoom(1 / 1.2) }, '−'), h('button', { class: 'b rv-tab', onclick: () => sc.zoom(1.2) }, '+'),
      h('button', { class: 'b rv-tab', onclick: () => sc.reset() }, 'Reset'));
    if(['relief','path','terrain'].includes(st.mode))bar.append(gestures);
  }
  function draw() {
    if (!keys.includes(st.key)) st.key = keys.includes('loss') ? 'loss' : keys.find(k => !['step', 'moved', 'epoch'].includes(k)) || 'loss';
    const used=new Set();
    st.ax=st.ax.map(a=>{const k=keys.includes(a)&&!used.has(a)?a:['moved','loss','grad_norm','optimizer_gradient_norm','update_norm','step','learning_rate','dloss'].find(k=>keys.includes(k)&&!used.has(k))||'step';used.add(k);return k;});
    box.dataset.view=st.mode;
    const r = st.mode === 'relief' ? relief(rows, st.key, marks) : st.mode === 'path' ? path(rows, st.ax, marks) : st.mode === 'terrain' ? terrainScene(readings) : null;
    panel.set(st.mode, readings);
    stage.hidden = !['relief','path','terrain'].includes(st.mode);
    stage.style.display = stage.hidden ? 'none' : '';
    note.hidden = stage.hidden;
    box.classList.toggle('empty', !r);
    // Numeric ranges live outside the rotating geometry, so a line or perspective cannot obscure them.
    sc.set(r ? r.items.filter(it => it.t !== 'text') : []);
    note.textContent = r ? r.note + (st.mode === 'relief' ? ` · values ${fmt(rows.reduce((v,r)=>num(r[st.key])?Math.min(v,r[st.key]):v,Infinity))} to ${fmt(rows.reduce((v,r)=>num(r[st.key])?Math.max(v,r[st.key]):v,-Infinity))} · updates ${rows[0]?.step}–${rows.at(-1)?.step}` : '') : (st.mode === 'terrain' ? 'Request a measured slice while this local run is active.' : rows.length ? 'These signals have too few logged steps to draw yet.' : 'Waiting for logged run signals.');
  }
  return {
    el: box,
    update(ms, mk) {
      rows = rowsOf(ms); marks = mk || [];
      readings = ms.findLast(m => m.instruments)?.instruments || null;
      const k = ['step', ...keysOf(rows).filter(x => x !== 'step')];
      if (k.join() !== keys.join()) { keys = k; controls(); }
      box.hidden = false;
      draw();
    },
    dispose() { panel.dispose(); sc.dispose(); },
  };
}
