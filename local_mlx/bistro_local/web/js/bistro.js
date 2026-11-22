// BISTRO · INFERENCE, drawn by the page (2026-11-19 evening; WORKSPACE.md 2.3–2.6). The left column is the module:
// its recipe line at the head, its sections (PROMPT · SAMPLING · DECODING · TOOLS, then GUIDED and STEERING), and the
// talks below them. Loading, precision, speed, adapters, GGUF and the KV cache live in the launch deck
// (model_panel.js); export lives in each talk's menu.
//
// Every number is a dial (dials.js): its track is the engine registry's soft range for the loaded model, with the
// model's own recommendation as a gold tick. The person's changes are remembered per model (prefs 'bistro',
// `m:<repo>:gen.<key>`), so each model keeps its own; a value never touched follows the model. Recipes at the rail head
// set the whole module at once; presets at the head of SAMPLING set the samplers. The optional samplers are a chain of
// switches drawn from the registry in the engine's order, so a sampler the engine adds appears here by itself.
import { h, S, get, watch } from './core.js';
import { UI, toast, menu, popover, closePop, pagedBody } from './ui.js';
import { rpc } from './rpc.js';
import { prefs } from './prefs.js';
import { topic } from './rx.js';
import { dial, seg, toggle, row, head, name, fmt } from './dials.js';

// legacy sections whose settings now live in the launch deck, the talks or the harness
const MOVED = ['Quantize', 'Speed', 'Adapters', 'GGUF', 'Memory', 'Export', 'Retrieval'];
export const READY = Object.fromEntries(MOVED.map(k => [k, true]));

const B = { rows: [], byKey: {}, repo: '', stale: true, pf: null, toolRows: [], redraw: new Set(), presets: null, conv: null, lensOpen: false };
const DEFAULT_SYSTEM = 'You are a helpful and concise AI assistant. Answer directly.';

const NOTE = { max_new_tokens: 'max-new-tokens', min_new_tokens: 'min-new-tokens', temperature: 'temperature', top_p: 'top-p-nucleus',
  top_k: 'top-k', min_p: 'min-p', typical_p: 'typical-p', repetition_penalty: 'repetition-penalty', no_repeat_ngram_size: 'no-repeat-n-gram',
  seed: 'seed', stop: 'stop-strings', num_beams: 'num-beams', length_penalty: 'length-penalty', penalty_alpha: 'contrastive-penalty',
  dola_layers: 'dola-contrasting-layers', guidance_scale: 'cfg-guidance-scale', negative_prompt: 'negative-prompt-for-cfg' };
const noteOf = r => 'bistro.' + (NOTE[r.key] || String(r.label || r.key).toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, ''));

// each filter's colour (the sigil's petals and three more): its dial track, its rule in the chain and the outline of
// what it cuts in the lens, so dragging a dial shows which bars it takes away
const HUE = { top_n_sigma: 'var(--sp-7)', top_k: 'var(--sp-2)', typical_p: 'var(--sp-5)', top_p: 'var(--sp-3)', min_p: 'var(--sp-1)',
  xtc_probability: 'var(--sp-4)', xtc_threshold: 'var(--sp-4)', temperature: 'var(--sp-6)', dynatemp_range: 'var(--sp-6)',
  dynatemp_exponent: 'var(--sp-6)', smoothing_factor: 'var(--sp-6)', smoothing_curve: 'var(--sp-6)', mirostat_mode: 'var(--sp-6)',
  mirostat_tau: 'var(--sp-6)', mirostat_eta: 'var(--sp-6)', top_a: '#8fb4ff', tfs: '#a6dc72', epsilon_cutoff: '#ff8a65', eta_cutoff: '#ff8a65' };
const CUT = { 'top-nσ': 'top_n_sigma', 'top-k': 'top_k', typical: 'typical_p', 'top-p': 'top_p', 'min-p': 'min_p', 'top-a': 'top_a',
  'tail-free': 'tfs', epsilon: 'epsilon_cutoff', eta: 'eta_cutoff', greedy: 'temperature' };

// the optional samplers: a switch each; `on` is the value switching one on gives; its dials appear under it
const CHAIN = [
  { key: 'typical_p', label: 'Typical', on: .95, dials: [['typical_p', 'Mass']] },
  { key: 'top_n_sigma', label: 'Top nσ', on: 1, dials: [['top_n_sigma', 'Sigmas']] },
  { key: 'xtc_probability', label: 'XTC', on: .5, dials: [['xtc_threshold', 'Threshold'], ['xtc_probability', 'Probability']] },
  { key: 'dynatemp_range', label: 'Dynamic temperature', on: .5, dials: [['dynatemp_range', 'Range'], ['dynatemp_exponent', 'Exponent']] },
  { key: 'smoothing_factor', label: 'Smoothing', on: .3, dials: [['smoothing_factor', 'Factor'], ['smoothing_curve', 'Curve']] },
  { key: 'mirostat_mode', label: 'Mirostat', on: 2, mirostat: true },
  { key: 'top_a', label: 'Top-a', on: .1, dials: [['top_a', 'Strength']] },
  { key: 'tfs', label: 'Tail-free', on: .95, dials: [['tfs', 'Mass']] },
  { key: 'epsilon_cutoff', label: 'Epsilon', on: .0003, dials: [['epsilon_cutoff', 'Cut-off']] },
  { key: 'eta_cutoff', label: 'Eta', on: .002, dials: [['eta_cutoff', 'Cut-off']] },
];
const MAIN = ['temperature', 'top_p', 'min_p', 'top_k'];
const NO_OFF = new Set(['temperature', 'min_keep', 'seed', 'max_new_tokens']);   // their neutral value is not "off"

// starting points when the engine has none for this model (its presets win: engine.presets)
const LOCAL_PRESETS = [
  { id: 'precise', label: 'Precise', source: 'Bistro', values: { temperature: .3, top_p: .9, top_k: 40, min_p: .05, xtc_probability: 0, mirostat_mode: 0 } },
  { id: 'balanced', label: 'Balanced', source: 'Bistro', values: { temperature: .7, top_p: 1, top_k: 0, min_p: .05, xtc_probability: 0, mirostat_mode: 0 } },
  { id: 'creative', label: 'Creative', source: 'Bistro', values: { temperature: 1, top_p: 1, top_k: 0, min_p: .1, xtc_threshold: .1, xtc_probability: .5, mirostat_mode: 0 } },
  { id: 'greedy', label: 'Greedy', source: 'Bistro', values: { temperature: 0, top_p: 1, top_k: 0, min_p: 0, xtc_probability: 0, mirostat_mode: 0 } },
];
const presets = () => B.presets?.length ? B.presets : LOCAL_PRESETS;
const presetValues = id => presets().find(p => p.id === id)?.values || LOCAL_PRESETS.find(p => p.id === id)?.values || {};

// ── values ──────────────────────────────────────────────────────────────────────────────────────────────────────
const pk = k => `m:${B.repo || '*'}:gen.${k}`;
const dflt = k => B.byKey[k]?.default;
export function gv(k) { const v = B.pf?.get(pk(k)); return v !== undefined && v !== null ? v : dflt(k); }
const redrawAll = () => { for (const f of B.redraw) f(); };
function sv(k, v, { redraw = false } = {}) {
  B.pf.set(pk(k), JSON.stringify(v) === JSON.stringify(dflt(k)) ? null : v);
  B.settle?.(k, v);
  if (redraw) redrawAll();
}
const samplerKeys = () => B.rows.filter(r => r.group === 'Sampling' && r.type !== 'boolean' || r.key === 'temperature_last').map(r => r.key);

// the model these settings are for: the loaded one, else the one chosen in the Menu (so ranges, presets and the
// template's controls are the chosen model's before it loads)
const chooserId = () => +Object.keys(S.comps).find(k => S.comps[k].p?.elem_id === 'nx-model-chooser');
const chosen = () => { const id = chooserId(); return id ? String(get(id) || '').trim() : ''; };
async function loadRows() {
  const st = await rpc('engine.status').catch(() => ({}));
  const live = topic('engine').value;
  const repo = (live?.loaded ? live.repo : st?.loaded ? st.repo : chosen() || st?.repo) || '';
  if (!B.stale && repo === B.repo && B.rows.length) return;
  B.repo = repo; B.stale = false;
  B.rows = await rpc('engine.generation_fields', { repo }).catch(() => []);
  B.byKey = Object.fromEntries(B.rows.map(r => [r.key, r]));
  B.presets = await rpc('engine.presets', { repo }).catch(() => null);
}

// one numeric setting as a dial: the registry's soft range is the track, a remembered value beyond it widens it
function numDial(k, o = {}) {
  const r = B.byKey[k];
  if (!r) return null;
  let lo = r.soft_min ?? r.min ?? 0, hi = o.max ?? r.soft_max ?? r.max ?? 1;
  const v = +gv(k);
  if (Number.isFinite(v)) { if (v > hi && (r.hard_max == null || v <= r.hard_max)) hi = v; if (v < lo) lo = v; }
  const neutral = NO_OFF.has(k) ? undefined : r.neutral ?? undefined;
  const el = dial({ label: o.label || r.label, note: noteOf(r), tipmd: r.meaning || undefined, min: lo, max: hi,
    step: r.step ?? (r.type === 'integer' ? 1 : .01), scale: r.scale === 'log' ? 'log' : undefined,
    value: v, mark: typeof r.default === 'number' ? r.default : undefined, neutral, offLabel: neutral != null ? (o.off || 'off') : undefined,
    disabled: r.available === false, why: r.why_not, format: o.format, snap: o.snap,
    onInput: x => B.live?.(k, x), onCommit: x => sv(k, x, { redraw: o.redraw }) }).el;
  if (HUE[k]) el.style.setProperty('--dl-hue', HUE[k]);
  if (r.available === false && r.why_not) { el.classList.add('has-info'); el.dataset.tiph = r.label; el.dataset.tipmd = r.why_not; }
  return el;
}

// a sampler in the chain: a switch with its name; its own dials appear when it is on
function chainItem(label, noteKey, isOn, turnOn, turnOff, dials, hue, why) {
  const box = h('div', { class: 'bt-chain' });
  if (hue) box.style.setProperty('--dl-hue', hue);
  const draw = () => {
    const on = isOn();
    box.classList.toggle('on', on);
    box.replaceChildren(toggle({ label, note: noteKey, value: on, disabled: !!why, why, onChange: v => { (v ? turnOn : turnOff)(); draw(); B.live?.(); } }).el,
      ...(on ? dials().filter(Boolean) : []));
  };
  draw();
  return box;
}
function chainFromRegistry() {
  return CHAIN.filter(c => B.byKey[c.key]).sort((a, b) => (B.byKey[a.key].rank ?? 99) - (B.byKey[b.key].rank ?? 99)).map(c => {
    const r = B.byKey[c.key], neutral = r.neutral ?? 0;
    const why = r.available === false ? r.why_not || 'This backend does not run it.' : '';
    const dials = c.mirostat ? () => [
      row('Version', noteOf(r), seg({ cls: 'dk-mini', value: +gv('mirostat_mode'), options: [{ value: 1, label: '1' }, { value: 2, label: '2' }], onPick: v => { sv('mirostat_mode', v); B.live?.(); } }).el),
      numDial('mirostat_tau', { label: 'Target (τ)' }), numDial('mirostat_eta', { label: 'Rate (η)' })]
      : () => c.dials.map(([k, l]) => numDial(k, { label: l }));
    return chainItem(c.label, noteOf(r), () => +gv(c.key) !== +neutral, () => sv(c.key, c.on), () => sv(c.key, neutral), dials, HUE[c.key], why);
  });
}

// ── the sampler lens: what the chain does to a next-token distribution ─────────────────────────────────────────
// Bars are candidates for the next token, most likely first: the real top slice of the last generated token when the
// engine reported it (sampler lens capture), else a typical small-model curve. Filters run on the untempered
// distribution in llama.cpp's order (temperature first when "temperature last" is off); temperature, its dynamic range
// and smoothing then reshape the survivors. It is an illustration: the unseen tail cannot be rerun.
const SYNTH = (() => { const z = []; let s = 7; for (let i = 0; i < 48; i++) { s = (s * 9301 + 49297) % 233280; z.push(-1.25 * Math.log(i + 1) + (s / 233280 - .5) * .5); } return z.sort((a, b) => b - a); })();
const soft = (z, T = 1) => { const mx = Math.max(...z); const e = z.map(x => Math.exp((x - mx) / Math.max(T, 1e-3))); const s = e.reduce((a, b) => a + b, 0); return e.map(x => x / s); };
const entropy = p => -p.reduce((a, x) => a + (x > 0 ? x * Math.log(x) : 0), 0);
function lensData(V) {
  const real = B.candidates?.rows?.length ? B.candidates.rows : null;
  const z = real ? real.map(c => Math.log(Math.max(+c.probability || +c.p || 1e-9, 1e-9))) : SYNTH;
  const n = z.length, T = +V.temperature;
  const p0 = soft(z);
  const keep = new Array(n).fill(true), why = new Array(n).fill('');
  const cut = (i, w) => { if (keep[i]) { keep[i] = false; why[i] = w; } };
  if (+V.mirostat_mode) return { z, p0, keep, why, final: tempered(z, keep, T || 1), note: 'Mirostat sets its own cut-off each step', real };
  if (T === 0) { for (let i = 1; i < n; i++) cut(i, 'greedy'); return { z, p0, keep, why, final: p0.map((_, i) => (i ? 0 : 1)), note: 'Greedy: always the first', real }; }
  const pf = V.temperature_last === false ? soft(z, T) : p0;   // what the filters see
  const mx = Math.max(...z);
  const ns = +V.top_n_sigma;
  if (ns > 0) { const m = z.reduce((a, b) => a + b, 0) / n, sd = Math.sqrt(z.reduce((a, b) => a + (b - m) ** 2, 0) / n); for (let i = 0; i < n; i++) if (z[i] < mx - ns * sd) cut(i, 'top-nσ'); }
  const k = +V.top_k; if (k > 0) for (let i = k; i < n; i++) cut(i, 'top-k');
  const typ = +V.typical_p;
  if (typ > 0 && typ < 1) {
    const H = entropy(pf), order = pf.map((p, i) => [Math.abs(-Math.log(p) - H), i]).sort((a, b) => a[0] - b[0]);
    let c = 0; const ok = new Set(); for (const [, i] of order) { ok.add(i); c += pf[i]; if (c >= typ) break; }
    for (let i = 0; i < n; i++) if (!ok.has(i)) cut(i, 'typical');
  }
  const eps = +V.epsilon_cutoff; if (eps > 0) for (let i = 0; i < n; i++) if (pf[i] < eps) cut(i, 'epsilon');
  const eta = +V.eta_cutoff; if (eta > 0) { const th = Math.min(eta, Math.sqrt(eta) * Math.exp(-entropy(pf))); for (let i = 0; i < n; i++) if (pf[i] < th) cut(i, 'eta'); }
  const tfs = +V.tfs;
  if (tfs > 0 && tfs < 1 && n > 2) {
    const d1 = pf.slice(1).map((p, i) => pf[i] - p), d2 = d1.slice(1).map((d, i) => Math.abs(d1[i] - d)), s = d2.reduce((a, b) => a + b, 0) || 1;
    let c = 0; for (let i = 0; i < d2.length; i++) { c += d2[i] / s; if (c > tfs) { for (let j = i + 1; j < n; j++) cut(j, 'tail-free'); break; } }
  }
  const ta = +V.top_a; if (ta > 0) for (let i = 0; i < n; i++) if (pf[i] < ta * pf[0] * pf[0]) cut(i, 'top-a');
  const tp = +V.top_p; if (tp > 0 && tp < 1) { let c = 0; for (let i = 0; i < n; i++) { if (c >= tp) cut(i, 'top-p'); c += pf[i]; } }
  const mp = +V.min_p; if (mp > 0) for (let i = 0; i < n; i++) if (pf[i] < mp * pf[0]) cut(i, 'min-p');
  const mk = Math.max(1, +V.min_keep || 1);   // keep at least this many, the likeliest first
  for (let i = 0, kept = keep.filter(Boolean).length; i < n && kept < mk; i++) if (!keep[i]) { keep[i] = true; why[i] = ''; kept++; }
  const xp = +V.xtc_probability, xt = +V.xtc_threshold, xtc = new Array(n).fill(false);
  if (xp > 0) { const above = []; for (let i = 0; i < n; i++) if (keep[i] && pf[i] >= xt) above.push(i); if (above.length > 1) above.slice(0, -1).forEach(i => { xtc[i] = true; }); }
  // the survivors' shape: smoothing, then temperature (dynamic when a range is set)
  let zz = z;
  const sf = +V.smoothing_factor; if (sf > 0) zz = z.map(x => mx - sf * (x - mx) ** 2 * (1 + (+V.smoothing_curve - 1 || 0) * Math.abs(x - mx) / 3));
  let Te = T;
  const dr = +V.dynatemp_range;
  if (dr > 0) { const ps = tempered(zz, keep, 1), kept = keep.filter(Boolean).length; const Hn = kept > 1 ? entropy(ps) / Math.log(kept) : 0; Te = Math.max(0, T - dr) + 2 * dr * Math.pow(Hn, +V.dynatemp_exponent || 1); }
  return { z, p0, keep, why, xtc, final: tempered(zz, keep, V.temperature_last === false ? 1 : Te), real, Te: dr > 0 ? Te : null };
}
function tempered(z, keep, T) {
  const t = Math.max(T, 1e-3), mx = Math.max(...z.filter((_, i) => keep[i]));
  const e = z.map((x, i) => (keep[i] ? Math.exp((x - mx) / t) : 0)); const s = e.reduce((a, b) => a + b, 0) || 1;
  return e.map(x => x / s);
}
function samplerLens() {
  const NS = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('class', 'bt-lens-svg'); svg.setAttribute('viewBox', '0 0 480 100'); svg.setAttribute('preserveAspectRatio', 'none');
  const read = h('div', { class: 'bt-lens-read' });
  const box = h('div', { class: 'bt-lens has-info', 'data-tiph': 'Sampler lens', 'data-tipmd': 'The candidates for the next token, most likely first. Filled bars survive the chain; their height is the chance each is drawn. Outlines were cut, in the colour of the sampler that cut them (the same colour as its dial). Gold bars are the ones XTC removes when it fires. After a turn these are the real top candidates of its last token, replayed through the dials as you change them; before that, a typical curve.' }, svg, read);
  const draw = (V = currentSampling()) => {
    const d = lensData(V), n = d.z.length, w = 480 / n, top = Math.max(...d.final, ...d.p0) || 1;
    const els = [];
    for (let i = 0; i < n; i++) {
      const x = i * w + .6, bw = Math.max(1, w - 1.2), ho = 96 * Math.sqrt(d.p0[i] / top), hf = 96 * Math.sqrt(d.final[i] / top);   // a square-root scale keeps the tail visible
      const o = document.createElementNS(NS, 'rect');
      o.setAttribute('x', x); o.setAttribute('y', 100 - ho); o.setAttribute('width', bw); o.setAttribute('height', Math.max(.5, ho));
      o.setAttribute('class', 'o'); if (d.why[i] && HUE[CUT[d.why[i]]]) o.style.stroke = HUE[CUT[d.why[i]]];
      els.push(o);
      let last = o;
      if (d.keep[i]) {
        const f = document.createElementNS(NS, 'rect');
        f.setAttribute('x', x); f.setAttribute('y', 100 - hf); f.setAttribute('width', bw); f.setAttribute('height', Math.max(.6, hf));
        f.setAttribute('class', d.xtc?.[i] ? 'f x' : 'f'); els.push(f); last = f;
      }
      const t = document.createElementNS(NS, 'title');
      t.textContent = [d.real ? JSON.stringify(d.real[i]?.text ?? '') : '#' + (i + 1), d.why[i] ? 'cut by ' + d.why[i] : (100 * d.final[i]).toFixed(1) + '%'].join(' · ');
      last.append(t);
    }
    // the cumulative mass, in top-p's colour (top-p cuts where this line crosses its value), on a gilt baseline
    let c = 0;
    const pts = d.p0.map((p, i) => { c += p; return `${(i + 1) * w},${(100 - 96 * c).toFixed(2)}`; });
    const cum = document.createElementNS(NS, 'polyline');
    cum.setAttribute('points', '0,100 ' + pts.join(' ')); cum.setAttribute('class', 'cum');
    const base = document.createElementNS(NS, 'line');
    base.setAttribute('x1', 0); base.setAttribute('x2', 480); base.setAttribute('y1', 99.6); base.setAttribute('y2', 99.6); base.setAttribute('class', 'base');
    svg.replaceChildren(...els, cum, base);
    const kept = d.keep.filter(Boolean).length;
    read.textContent = d.note || [d.real ? 'last token' : 'a typical curve', `${kept} of ${n} survive`, `the first ${(100 * d.final[0]).toFixed(0)}%`, d.Te != null ? `T ${d.Te.toFixed(2)}` : null].filter(Boolean).join(' · ');
  };
  return { el: box, draw };
}
function currentSampling(over = {}) { return Object.fromEntries(samplerKeys().map(k => [k, k in over ? over[k] : gv(k)])); }

// ── sections ────────────────────────────────────────────────────────────────────────────────────────────────────
function lens(host, sc, build, onClose) {
  host.classList.add('bt-host');
  const draw = async () => { await loadRows(); host.replaceChildren(build()); };
  B.redraw.add(draw); sc.add(() => { B.redraw.delete(draw); onClose?.(); });
  draw();
}

function presetStrip() {
  const keys = samplerKeys(), cur = currentSampling();
  const same = v => Object.entries(v).every(([k, x]) => !keys.includes(k) || JSON.stringify(x) === JSON.stringify(cur[k]));
  const saved = B.pf.get('sampling.saved', {}) || {};
  const list = presets();
  const pick = v => { for (const [k, x] of Object.entries(v)) if (B.byKey[k]) sv(k, x); redrawAll(); };
  const tip = p => (p.id === 'card'
    ? "The model's own recommendation, from its generation config or card:\n\n" + Object.entries(p.sources || {}).filter(([, s]) => s && s !== 'Bistro').map(([k, s]) => `- **${B.byKey[k]?.label || k}** ${JSON.stringify(p.values[k])} · ${s}`).join('\n')
      + (Object.values(p.sources || {}).every(s => !s || s === 'Bistro') ? 'This checkpoint publishes none, so the card is Bistro\'s defaults.' : '')
    : `${p.source || 'Bistro'}\n\n` + Object.entries(p.values).filter(([k]) => MAIN.includes(k) || ['xtc_probability', 'dry_multiplier'].includes(k)).map(([k, x]) => `${B.byKey[k]?.label || k} ${x}`).join(' · '));
  const active = list.find(p => same(p.values))?.id || Object.keys(saved).find(nm => same(saved[nm])) || '';
  const s = seg({ cls: 'bt-presets', label: 'Sampling presets', value: active,
    options: [...list.map(p => ({ value: p.id, label: p.label, tipmd: tip(p), full: p.label })), ...Object.keys(saved).map(nm => ({ value: nm, label: nm, tipmd: 'Saved by you' }))],
    onPick: v => pick(list.find(p => p.id === v)?.values || saved[v] || {}) });
  const save = h('button', { type: 'button', class: 'nx-icon-btn bt-save', 'aria-label': 'Save these samplers', 'data-tip': 'Save these sampler values under a name' }, '+');
  save.onclick = () => {
    const nm = h('input', { class: 'in', placeholder: 'Name' });
    const go = () => { const n = nm.value.trim(); if (!n) return; B.pf.set('sampling.saved', { ...saved, [n]: currentSampling() }); closePop(); redrawAll(); };
    nm.addEventListener('keydown', e => { if (e.key === 'Enter') go(); });
    popover(save, 'Save samplers', h('div', { class: 'at-row' }, nm, h('button', { type: 'button', class: 'b sm primary', onclick: go }, 'Save')), { width: 320 });
    nm.focus();
  };
  return h('div', { class: 'bt-prow' }, s.el, save);
}

function samplingSection(host, sc) {
  lens(host, sc, () => {
    B.lensOpen = true;
    const L = samplerLens();
    let over = {};
    B.live = (k, v) => { if (k) over[k] = v; L.draw(currentSampling(over)); };
    B.settle = () => { over = {}; };
    const tl = B.byKey.temperature_last;
    const box = h('div', { class: 'bt-lensbox' }, presetStrip(), L.el,
      h('div', { class: 'bt-main' }, ...MAIN.map(k => numDial(k))),
      head('Chain', 'bistro.sampler-chain'),
      ...chainFromRegistry(),
      tl ? toggle({ label: 'Temperature last', note: noteOf(tl), tipmd: tl.meaning, value: gv('temperature_last') !== false,
        onChange: v => { sv('temperature_last', v); B.live?.(); } }).el : null,
      numDial('min_keep', { label: 'Keep at least' }),
      seedRow());
    L.draw();
    return box;
  }, () => { B.lensOpen = false; B.live = null; B.settle = null; });
}

function seedRow() {
  const r = B.byKey.seed;
  if (!r) return null;
  const v = +gv('seed'), fixed = v >= 0;
  const out = h('span', { class: 'dl-v' }, fixed ? String(v) : '');
  const s = seg({ cls: 'dk-mini', label: 'Seed', value: fixed ? 'fixed' : 'random',
    options: [{ value: 'random', label: 'Random', tipmd: 'A new seed every turn: the same prompt can answer differently.' }, { value: 'fixed', label: 'Fixed', tipmd: 'The same seed every turn: the same prompt and settings give the same answer.' }],
    onPick: x => { const n = x === 'fixed' ? (fixed ? v : Math.floor(Math.random() * 2 ** 31)) : -1; sv('seed', n); out.textContent = n >= 0 ? String(n) : ''; } });
  return row('Seed', noteOf(r), s.el, out);
}

// short texts as chips with an add field (stop strings, banned strings, DRY breakers): text is the one thing typed
function chips(k, label, noteKey) {
  const list = () => { const v = gv(k); return Array.isArray(v) ? [...v] : String(v || '').split('\n').filter(Boolean); };
  const box = h('div', { class: 'bt-chips' });
  const shown = s => s.replace(/\n/g, '↵').replace(/\t/g, '⇥').replace(/^ $/, '␣');
  const draw = () => {
    const add = h('input', { class: 'in bt-chip-in', placeholder: 'add…', spellcheck: 'false', 'aria-label': 'Add to ' + label });
    add.addEventListener('keydown', e => {
      if (e.key !== 'Enter') return; e.preventDefault();
      const t = add.value.replace(/\\n/g, '\n').replace(/\\t/g, '\t'); if (!t) return;
      sv(k, [...list(), t]); draw(); box.querySelector('.bt-chip-in')?.focus();
    });
    box.replaceChildren(...list().map((s, i) => h('span', { class: 'bt-chip' }, h('code', null, shown(s)),
      h('button', { type: 'button', 'aria-label': 'Remove', onclick: () => { const l = list(); l.splice(i, 1); sv(k, l); draw(); } }, '×'))), add);
  };
  draw();
  return h('div', { class: 'dl-row stack' }, name(label, noteKey, { tipmd: B.byKey[k]?.meaning || undefined }), box);
}

// token bias: a word (or token id) and how much to favour or avoid it
function biasRows() {
  const r = B.byKey.logit_bias;
  if (!r) return null;
  const box = h('div', { class: 'bt-bias' });
  const cur = () => ({ ...(gv('logit_bias') || {}) });
  const draw = () => {
    const v = cur();
    const add = h('input', { class: 'in bt-chip-in', placeholder: 'a word or token id…', spellcheck: 'false', 'aria-label': 'Add a token to bias' });
    add.addEventListener('keydown', e => { if (e.key !== 'Enter' || !add.value) return; e.preventDefault(); sv('logit_bias', { ...cur(), [add.value]: -5 }); draw(); });
    box.replaceChildren(...Object.entries(v).map(([tok, b]) => {
      const d = dial({ label: tok, min: -10, max: 10, step: .5, value: Math.max(-10, +b), mark: 0, format: x => (x <= -10 ? 'never' : (x > 0 ? '+' : '') + x),
        onCommit: x => sv('logit_bias', { ...cur(), [tok]: x <= -10 ? -100 : x }) });
      d.el.querySelector('.dl-n').classList.add('bt-tok');
      return h('div', { class: 'bt-biasrow' }, d.el, h('button', { type: 'button', class: 'bt-x', 'aria-label': 'Remove', onclick: () => { const c = cur(); delete c[tok]; sv('logit_bias', c); draw(); } }, '×'));
    }), add);
  };
  draw();
  return h('div', { class: 'dl-row stack' }, name('Token bias', noteOf(r), { tipmd: r.meaning || 'Favour or avoid particular words: each is turned into its tokens for the loaded model, whose logits move by the amount shown. At the left end the word is never produced.' }), box);
}

function decodingSection(host, sc) {
  lens(host, sc, () => {
    const has = k => B.byKey[k];
    const anyPenalty = () => +gv('repetition_penalty') !== 1 || +gv('presence_penalty') || +gv('frequency_penalty');
    const maxTok = B.byKey.max_new_tokens?.soft_max || B.byKey.max_new_tokens?.max || 8192;
    const ie = B.byKey.ignore_eos;
    const box = h('div', { class: 'bt-lensbox' },
      head('Length', 'bistro.max-new-tokens'),
      numDial('max_new_tokens', { snap: niceTokens(maxTok), redraw: true }),
      numDial('min_new_tokens', { max: Math.max(16, Math.min(+gv('max_new_tokens') || 512, B.byKey.min_new_tokens?.hard_max || 8192)), snap: [0, ...niceTokens(+gv('max_new_tokens') || 512)], off: 'none' }),
      has('stop') ? chips('stop', 'Stop strings', noteOf(B.byKey.stop)) : null,
      has('banned_strings') ? chips('banned_strings', 'Never write', noteOf(B.byKey.banned_strings)) : null,
      ie ? toggle({ label: 'Run past the end', note: noteOf(ie), tipmd: ie.meaning || 'Ignore the end-of-text token and keep writing until the length is reached.', value: !!gv('ignore_eos'), onChange: v => sv('ignore_eos', v) }).el : null,
      head('Penalties', 'bistro.repetition-penalty'),   // owner, 2026-11-21: the section says what kind, each dial says which
      numDial('repetition_penalty', { label: 'Repetition', redraw: true }), numDial('presence_penalty', { label: 'Presence', redraw: true }),
      numDial('frequency_penalty', { label: 'Frequency', redraw: true }),
      anyPenalty() ? numDial('repetition_context_size', { label: 'Over the last', off: 'all', format: x => (x ? fmt(x) + ' tokens' : 'all') }) : null,
      numDial('no_repeat_ngram_size', { label: 'Block repeats of', format: x => (x ? x + ' tokens' : 'off') }),
      has('dry_multiplier') ? chainItem('DRY', noteOf(B.byKey.dry_multiplier), () => +gv('dry_multiplier') > 0, () => sv('dry_multiplier', .8), () => sv('dry_multiplier', 0),
        () => [numDial('dry_multiplier', { label: 'Strength' }), numDial('dry_base', { label: 'Base' }), numDial('dry_allowed_length', { label: 'Allowed run' }),
          has('dry_sequence_breakers') ? chips('dry_sequence_breakers', 'Breakers', noteOf(B.byKey.dry_sequence_breakers)) : null], 'var(--sp-2)') : null,
      head('Search and guidance', 'bistro.num-beams'),
      numDial('num_beams', { label: 'Beams', redraw: true }),
      +gv('num_beams') > 1 ? numDial('length_penalty') : null,
      numDial('penalty_alpha', { label: 'Contrastive' }),
      has('dola_layers') ? doLa() : null,
      has('guidance_scale') ? chainItem('Guidance (CFG)', noteOf(B.byKey.guidance_scale), () => +gv('guidance_scale') > 1, () => sv('guidance_scale', 1.5), () => sv('guidance_scale', 1),
        () => [numDial('guidance_scale', { label: 'Scale' }), negPrompt()], 'var(--sp-7)', B.byKey.guidance_scale.available === false ? B.byKey.guidance_scale.why_not : '') : null,
      biasRows());
    return box;
  });
}
function doLa() {
  const r = B.byKey.dola_layers;
  const el = row('DoLa', noteOf(r), seg({ cls: 'dk-mini', value: gv('dola_layers') || '', options: [{ value: '', label: 'Off' }, { value: 'low', label: 'Low' }, { value: 'high', label: 'High' }],
    onPick: v => sv('dola_layers', v || null) }).el);
  if (r.available === false) { el.classList.add('dis', 'has-info'); el.dataset.tiph = 'DoLa'; el.dataset.tipmd = r.why_not || 'Not on this backend.'; }
  return el;
}
function niceTokens(max) {
  const out = []; for (let x = 16; x < max; x *= 2) { out.push(x); if (x >= 1024 && x * 1.5 < max) out.push(x * 1.5); }
  return [...out.sort((a, b) => a - b), max];
}
function negPrompt() {
  const ta = h('textarea', { class: 'in bt-ta', rows: 2, placeholder: 'What the answer should move away from', 'aria-label': 'Negative prompt' });
  ta.value = gv('negative_prompt') || '';
  ta.addEventListener('change', () => sv('negative_prompt', ta.value));
  return h('div', { class: 'dl-row stack' }, name('Negative prompt', noteOf(B.byKey.negative_prompt || { key: 'negative_prompt' })), ta);
}

// PROMPT: the system prompt, then the controls the model's own chat template offers (read from the template)
const COMPOSER_OWNS = new Set(['enable_thinking', 'thinking', 'reasoning_effort']);   // the composer's THINK switch
function promptSection(host, sc) {
  lens(host, sc, () => {
    const ta = h('textarea', { class: 'in bt-sys', rows: 6, wrap: 'soft', spellcheck: 'true', 'aria-label': 'System prompt', placeholder: 'How the model should behave' });
    ta.value = B.pf.get('system', DEFAULT_SYSTEM);
    const grow = () => { ta.style.height = 'auto'; ta.style.height = Math.min(ta.scrollHeight + 2, window.innerHeight * .45) + 'px'; };
    ta.addEventListener('input', () => { B.pf.set('system', ta.value === DEFAULT_SYSTEM ? null : ta.value); grow(); });
    requestAnimationFrame(grow);
    const tpl = h('div', { class: 'bt-tpl' });
    const box = h('div', { class: 'bt-lensbox' }, h('div', { class: 'dl-row stack' }, name('System prompt', 'bistro.system-prompt'), ta), tpl, promptView(() => ta.value));
    templateControls(tpl);
    return box;
  });
}
// See the prompt: the checkpoint's own template rendered with this system prompt, the template's controls and a sample
// question, special tokens lit; it is a sample render, and says so
function promptView(system) {
  const out = h('pre', { class: 'bt-prompt', hidden: true });
  const meta = h('span', { class: 'bt-prompt-m' });
  const btn = h('button', { type: 'button', class: 'b open sm', 'aria-expanded': 'false' }, 'See the prompt');
  const draw = async () => {
    if (!B.repo) { out.textContent = 'Choose a model in the Menu first.'; return; }
    let r;
    try {
      r = await rpc('engine.render_prompt', { repo: B.repo, template_kwargs: B.pf.get(`m:${B.repo}:template`, {}) || {},
        messages: [{ role: 'system', content: system() }, { role: 'user', content: 'A sample question.' }] });
    } catch (e) { out.textContent = String(e.message || e); return; }
    const text = r?.prompt || '';
    const toks = (r?.special_tokens || []).filter(Boolean).sort((a, b) => b.length - a.length);
    const parts = toks.length ? text.split(new RegExp('(' + toks.map(t => t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|') + ')')) : [text];
    out.replaceChildren(...parts.map(p => (toks.includes(p) ? h('b', null, p) : p.replace(/\n/g, '↵\n'))));
    meta.textContent = ['sample question', r?.source, r?.warning].filter(Boolean).join(' · ');
    meta.dataset.tip = 'Rendered by the checkpoint\'s own chat template with this system prompt, the template\'s controls and a sample question. A real turn adds the history and the tools.';
  };
  btn.onclick = () => { const open = out.hidden; out.hidden = !open; meta.hidden = !open; btn.setAttribute('aria-expanded', String(open)); if (open) draw(); };
  meta.hidden = true;
  return h('div', { class: 'bt-pv' }, h('div', { class: 'bt-pv-h' }, btn, meta), out);
}

async function templateControls(into) {
  if (!B.repo) return;
  let res = null;
  try { res = await rpc('engine.template_controls', { repo: B.repo }); } catch { return; }
  const fields = (Array.isArray(res) ? res : res?.fields || []).filter(f => !COMPOSER_OWNS.has(f.key));
  if (!fields.length) return;
  const cur = () => B.pf.get(`m:${B.repo}:template`, {}) || {};
  const set = (k, v) => B.pf.set(`m:${B.repo}:template`, { ...cur(), [k]: v });
  into.append(head('From its template', 'bistro.template-parameters'));
  for (const f of fields) {
    const v = cur()[f.key] ?? f.default, tip = [f.effects, f.source && 'From ' + f.source].filter(Boolean).join('\n\n');
    if (f.type === 'switch' || f.type === 'boolean') into.append(toggle({ label: f.label || f.key, tipmd: tip, value: !!v, onChange: x => set(f.key, x) }).el);
    else if (f.choices?.length) into.append(row(name(f.label || f.key, null, { tipmd: tip }), null, seg({ cls: 'dk-mini dk-wrap', value: v, options: f.choices.map(c => ({ value: c.value ?? c, label: c.label ?? String(c), tipmd: c.note || c.effects })), onPick: x => set(f.key, x) }).el));
    else if (f.type === 'number' || f.type === 'integer') into.append(dial({ label: f.label || f.key, tipmd: tip, min: f.min ?? 0, max: f.max ?? 100, step: f.step ?? (f.type === 'integer' ? 1 : .01), value: +v || 0, mark: f.default, onCommit: x => set(f.key, x) }).el);
    else { const i = h('input', { class: 'in', value: v ?? '', 'aria-label': f.label || f.key }); i.onchange = () => set(f.key, i.value); into.append(row(name(f.label || f.key, null, { tipmd: tip }), null, i)); }
  }
}

function toolsSection(host, sc) {
  host.classList.add('bt-host');
  const draw = async () => {
    let rows = [];
    try { rows = await rpc('harness.tools.list'); } catch { rows = []; }
    B.toolRows = rows || [];
    const list = h('div', { class: 'bt-tools' });
    for (const t of B.toolRows) {
      const cur = B.pf.get('tools.' + t.name, t.level || 'ask');
      list.append(h('div', { class: 'dl-row' }, name(t.label || t.name, null, { tipmd: t.description || '' }),
        seg({ cls: 'dk-mini', value: cur, label: t.label || t.name,
          options: [{ value: 'off', label: 'Off' }, { value: 'ask', label: 'Ask' }, { value: 'allow', label: 'Allow' }],
          onPick: lv => B.pf.set('tools.' + t.name, lv === (t.level || 'ask') ? null : lv) }).el));
    }
    host.replaceChildren(h('div', { class: 'bt-lensbox' }, list));
  };
  draw();
}

// ── recipes: the whole module at once (rail head) ───────────────────────────────────────────────────────────────
const BUILTIN = [
  { name: 'Defaults', note: "The model's own recommendations, the default system prompt, tools as installed.", r: { system: null, gen: {}, tools: {} } },
  { name: 'Precise · greedy', preset: 'greedy', note: 'Deterministic answers for facts and extraction.' },
  { name: 'Balanced chat', preset: 'balanced', note: 'General conversation.' },
  { name: 'Creative writing', preset: 'creative', gen: { max_new_tokens: 4096 }, note: 'Fiction and brainstorming: a wider pool, XTC, longer answers.' },
  { name: 'Reasoning · long', gen: { temperature: .6, top_p: .95, top_k: 20, min_p: 0, max_new_tokens: 16384 }, note: 'Room to think, at the temperatures reasoning models are tuned for.' },
  { name: 'Long code · one shot', system: 'You are an expert programmer. Write complete, runnable code in one answer, with no placeholders.', gen: { temperature: .2, top_p: .95, min_p: .05, max_new_tokens: 16384, repetition_penalty: 1 }, note: 'Complete code in one answer.' },
  { name: 'Three.js scene · one shot', system: 'You write a single self-contained HTML file that builds and animates a Three.js scene. Import three from https://unpkg.com/three@0.170.0/build/three.module.js with an ES module script. Return only the HTML.', gen: { temperature: .4, top_p: .95, min_p: .05, max_new_tokens: 16384 }, note: 'One self-contained HTML file with a Three.js scene, rendered in the chat.' },
];
const builtinRecipe = b => b.r || { ...(b.system ? { system: b.system } : {}), gen: { ...(b.preset ? presetValues(b.preset) : {}), ...(b.gen || {}) } };
function snapshot() {
  const gen = {};
  for (const r of B.rows) { const v = B.pf.get(pk(r.key)); if (v !== undefined && v !== null) gen[r.key] = v; }
  const tools = Object.fromEntries(Object.entries(B.pf.values).filter(([k]) => k.startsWith('tools.')).map(([k, v]) => [k.slice(6), v]));
  return { system: B.pf.get('system', null), gen, tools };
}
function applyRecipe(r, label, { quiet = false } = {}) {
  if ('system' in r) B.pf.set('system', r.system ?? null);
  if (r.gen) {
    for (const row of B.rows) B.pf.set(pk(row.key), null);   // a recipe is the whole state: what it leaves out follows the model
    for (const [k, v] of Object.entries(r.gen)) if (B.byKey[k]) sv(k, v);
  }
  if (r.tools) for (const [k, v] of Object.entries(r.tools)) B.pf.set('tools.' + k, v);
  B.pf.set('recipe', label);
  redrawAll();
  window.dispatchEvent(new CustomEvent('bistro:recipe', { detail: { name: label } }));
  if (!quiet) toast({ kind: 'ok', text: 'Recipe · ' + label });
}
function recipeHead(host) {
  const pick = h('button', { type: 'button', class: 'nx-rh-pick', 'aria-haspopup': 'menu', 'data-tiph': 'Recipe',
    'data-tipmd': 'A recipe sets the whole of BISTRO at once: the system prompt, the samplers, the length and the tools. Each talk also keeps the settings it ran with, and opening it brings them back.' });
  const save = h('button', { type: 'button', class: 'nx-icon-btn nx-rh-save', 'aria-label': 'Save as a recipe', 'data-tip': 'Save the whole module as a recipe: prompt, samplers, length, tools' }, '+');
  const label = () => pick.replaceChildren(h('span', null, B.pf.get('recipe', 'Defaults')), h('i', null, '▾'));
  label();
  window.addEventListener('bistro:recipe', label);
  pick.onclick = async () => {
    const saved = (await B.pf.presets?.()) || [];
    const cur = B.pf.get('recipe', 'Defaults');
    menu(pick, [{ head: 'Starting points' }, ...BUILTIN.map(b => ({ label: b.name, key: b.name === cur ? 'active' : null, run: () => applyRecipe(builtinRecipe(b), b.name) })),
      ...(saved.length ? ['-', { head: 'Saved' }, ...saved.map(n => ({ label: n, key: n === cur ? 'active' : null, run: async () => applyRecipe(await B.pf.loadPreset(n), n) }))] : [])]);
  };
  save.onclick = () => {
    const nm = h('input', { class: 'in', placeholder: 'Recipe name' });
    const go = async () => { const n = nm.value.trim(); if (!n) return; await B.pf.savePreset(n, snapshot()); B.pf.set('recipe', n); label(); closePop(); toast({ kind: 'ok', text: 'Recipe saved · ' + n }); };
    nm.addEventListener('keydown', e => { if (e.key === 'Enter') go(); });
    popover(save, 'Save recipe', h('div', { class: 'at-row' }, nm, h('button', { type: 'button', class: 'b sm primary', onclick: go }, 'Save')), { width: 340 });
    nm.focus();
  };
  host.append(h('span', { class: 'nx-rh-w' }, 'Recipe'), pick, save);
}

// ── GUIDED: the shape of the answer, enforced token by token (structured.py); Workflow and Scored decisions beside it ──
const SHAPES = [
  { value: 'free', label: 'Free', tipmd: 'Any text: nothing is enforced.' },
  { value: 'choice', label: 'One of', tipmd: 'The answer is exactly one of the phrases you list.' },
  { value: 'fields', label: 'Fields', tipmd: 'The answer is a JSON object with exactly these fields, each of its kind. Checked again when it completes.' },
  { value: 'pattern', label: 'Pattern', tipmd: 'The answer matches a regular expression, character for character.' },
];
const KINDS = [{ value: 'string', label: 'text' }, { value: 'number', label: 'number' }, { value: 'boolean', label: 'yes/no' }, { value: 'list', label: 'list' }];
const guided = () => ({ shape: 'free', choices: [], fields: [], pattern: '', ...(B.pf?.get('guided', {}) || {}) });
const setGuided = patch => B.pf?.set('guided', { ...guided(), ...patch });
const reEsc = t => t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
function guidedConstraint(g = guided()) {
  if (g.shape === 'choice' && g.choices.length) return { type: 'regex', regex: '(' + g.choices.map(reEsc).join('|') + ')' };
  if (g.shape === 'pattern' && g.pattern) return { type: 'regex', regex: g.pattern };
  if (g.shape === 'fields') {
    const fs = g.fields.filter(f => f.name);
    if (!fs.length) return null;
    const prop = f => f.kind === 'list' ? { type: 'array', items: { type: 'string' } } : { type: f.kind || 'string' };
    return { type: 'json_schema', json_schema: { name: 'answer', strict: true, schema: { type: 'object', additionalProperties: false,
      properties: Object.fromEntries(fs.map(f => [f.name, prop(f)])), required: fs.map(f => f.name) } } };
  }
  return null;
}
const guidedSample = g => g.shape === 'fields'
  ? '{ ' + g.fields.filter(f => f.name).map(f => `"${f.name}": ${f.kind === 'number' ? '0' : f.kind === 'boolean' ? 'true' : f.kind === 'list' ? '[ "…" ]' : '"…"'}`).join(', ') + ' }'
  : g.shape === 'choice' ? g.choices.join('  ·  ') : g.shape === 'pattern' ? g.pattern : '';

function guidedSection(host, sc) {
  const legacy = S.schema.modules.find(x => x.key === 'bistro')?.sections.find(x => x.title === 'Guided');
  const page = t => legacy?.pages.filter(p => p.title === t) || [];
  const views = [{ value: 'answer', label: 'Answer', tipmd: 'The shape every answer in this conversation must take.' },
    ...(page('Generation DAG').length ? [{ value: 'dag', label: 'Workflow', tipmd: 'A graph of generations whose outputs feed one another.' }] : []),
    ...(page('Scored Decisions').length ? [{ value: 'dec', label: 'Decisions', tipmd: 'Scores for each option of a typed decision, read from the model\'s own probabilities.' }] : [])];
  const body = h('div', { class: 'gd-body' });
  let vs = null;
  const show = v => {
    B.pf?.set('guided.view', v);
    vs?.dispose?.(); vs = null; body.replaceChildren();
    if (v === 'answer') return answer(body);
    vs = { dispose: () => {} };
    const pager = h('div', { class: 'nx-pager' });
    body.append(pager);
    pagedBody(body, page(v === 'dag' ? 'Generation DAG' : 'Scored Decisions'), sc, pager, { cols: 'c1', key: 'sec.guided.' + v });
  };
  const cur = B.pf?.get('guided.view', 'answer') || 'answer';
  host.append(h('div', { class: 'bt-host gd' }, views.length > 1 ? seg({ cls: 'dk-mini gd-views', label: 'Guided view', value: cur, options: views, onPick: show }).el : null, body));
  show(views.some(v => v.value === cur) ? cur : 'answer');

  function answer(into) {
    const r = B.byKey.constraint;
    if (r && r.available === false) { into.append(h('div', { class: 'dk-asis' }, r.why_not || 'This backend cannot enforce an output shape.')); return; }
    const g = guided();
    const pane = h('div', { class: 'gd-pane' });
    const sample = h('div', { class: 'gd-sample' });
    const resample = () => { const t = guidedSample(guided()); sample.textContent = t; sample.hidden = !t; };
    const drawPane = () => {
      const st = guided();
      pane.replaceChildren();
      if (st.shape === 'choice') {
        const box = h('div', { class: 'bt-chips' });
        const drawC = () => {
          const add = h('input', { class: 'in bt-chip-in', placeholder: 'add an answer…', spellcheck: 'false', 'aria-label': 'Add an allowed answer' });
          add.addEventListener('keydown', e => { if (e.key !== 'Enter' || !add.value.trim()) return; e.preventDefault(); setGuided({ choices: [...guided().choices, add.value.trim()] }); drawC(); resample(); box.querySelector('.bt-chip-in')?.focus(); });
          box.replaceChildren(...guided().choices.map((c, i) => h('span', { class: 'bt-chip' }, h('code', null, c),
            h('button', { type: 'button', 'aria-label': 'Remove', onclick: () => { const l = guided().choices; l.splice(i, 1); setGuided({ choices: l }); drawC(); resample(); } }, '×'))), add);
        };
        drawC();
        pane.append(h('div', { class: 'dl-row stack' }, name('Answers', null, { tipmd: 'The model writes exactly one of these and nothing else.' }), box));
      } else if (st.shape === 'fields') {
        const rows = h('div', { class: 'gd-fields' });
        const drawF = () => rows.replaceChildren(...guided().fields.map((f, i) => {
          const nm = h('input', { class: 'in gd-fname', value: f.name || '', placeholder: 'field name', spellcheck: 'false', 'aria-label': 'Field name' });
          nm.addEventListener('change', () => { const l = guided().fields; l[i] = { ...l[i], name: nm.value.trim().replace(/\s+/g, '_') }; setGuided({ fields: l }); nm.value = l[i].name; resample(); });
          return h('div', { class: 'gd-field' }, nm,
            seg({ cls: 'dk-mini', label: 'Kind of ' + (f.name || 'field'), value: f.kind || 'string', options: KINDS,
              onPick: k => { const l = guided().fields; l[i] = { ...l[i], kind: k }; setGuided({ fields: l }); resample(); } }).el,
            h('button', { type: 'button', class: 'bt-x', 'aria-label': 'Remove field', onclick: () => { const l = guided().fields; l.splice(i, 1); setGuided({ fields: l }); drawF(); resample(); } }, '×'));
        }), h('button', { type: 'button', class: 'gd-add', onclick: () => { setGuided({ fields: [...guided().fields, { name: '', kind: 'string' }] }); drawF(); rows.querySelector('.gd-field:last-of-type .gd-fname')?.focus(); } }, '+ field'));
        drawF();
        pane.append(rows);
      } else if (st.shape === 'pattern') {
        const inp = h('input', { class: 'in gd-pat', value: st.pattern, placeholder: 'e.g. [A-Z]{3}-\\d{4}', spellcheck: 'false', 'aria-label': 'Pattern' });
        const bad = h('span', { class: 'gd-bad' });
        inp.addEventListener('input', () => { try { new RegExp(inp.value); bad.textContent = ''; setGuided({ pattern: inp.value }); resample(); } catch (e) { bad.textContent = 'Not a valid pattern yet'; } });
        pane.append(h('div', { class: 'dl-row stack' }, name('Pattern', null, { tipmd: 'A regular expression the whole answer must match. Enforced while the model writes, so it cannot wander off it.' }), inp, bad));
      }
    };
    into.append(row('Shape', null, seg({ cls: 'dk-mini', label: 'Shape of the answer', value: g.shape, options: SHAPES,
      onPick: v => { setGuided({ shape: v, ...(v === 'fields' && !guided().fields.length ? { fields: [{ name: 'answer', kind: 'string' }] } : {}) }); drawPane(); resample(); } }).el), pane, sample);
    drawPane(); resample();
  }
}

// ── what a conversation turn runs with (talk.js calls this) ─────────────────────────────────────────────────────
const SKIP = new Set(['reasoning', 'constraint', 'template_kwargs', 'sampler_lens']);
function genValue(k, v) {
  if (['stop', 'dry_sequence_breakers', 'banned_strings'].includes(k)) return Array.isArray(v) ? v : String(v || '').split('\n').filter(x => x !== '');
  if (k === 'dola_layers') return v || null;
  return v;
}
export function bistroSettings() {
  const gen = {};
  for (const r of B.rows) if (r.available !== false && !SKIP.has(r.key)) gen[r.key] = genValue(r.key, gv(r.key));
  gen.template_kwargs = B.pf?.get(`m:${B.repo}:template`, {}) || {};
  if (B.byKey.sampler_lens) gen.sampler_lens = !!B.lensOpen;   // capture the candidates only while the lens is on screen
  const shape = B.byKey.constraint?.available === false ? null : guidedConstraint();
  if (shape) gen.constraint = shape;
  const tools = Object.fromEntries(B.toolRows.map(t => [t.name, B.pf?.get('tools.' + t.name, t.level || 'ask')]));
  const live = topic('engine').value;
  return { system: B.pf?.get('system', DEFAULT_SYSTEM) ?? DEFAULT_SYSTEM, gen, tools, repo: live?.loaded ? live.repo : B.repo, recipe: B.pf?.get('recipe', null), guided: guided() };
}
// a talk brings its settings back (opening it, or "Use these settings")
export function applyBistroSettings(snap) {
  if (!snap || !B.pf) return;
  const gen = { ...(snap.gen || {}) };
  if (gen.template_kwargs && B.repo) B.pf.set(`m:${B.repo}:template`, gen.template_kwargs);
  if (snap.guided && typeof snap.guided === 'object') B.pf.set('guided', snap.guided);
  for (const k of SKIP) delete gen[k];
  applyRecipe({ system: snap.system ?? null, gen, tools: snap.tools || {} }, snap.recipe || 'From a talk', { quiet: true });
}
// the sampler lens reads the engine's candidates for the last token when a turn reports them
export function samplerCandidates(ev) { B.candidates = ev?.rows?.length ? ev : null; B.live?.(); }

export async function installBistro() {
  UI.hideSections = UI.hideSections || {};
  UI.hideSections.bistro = new Set(MOVED);
  let talk = null, list = null;
  try { talk = await import('./talk.js'); } catch { talk = null; }
  try { list = await import('./talk_list.js'); } catch { list = null; }
  if (!talk?.mountConversation) return { native: false };
  B.pf = await prefs('bistro');
  await loadRows().catch(() => {});
  const reread = () => { B.stale = true; B.candidates = null; loadRows().then(redrawAll); };
  window.addEventListener('bistro:model', reread);
  const cid = chooserId();
  if (cid) watch(cid, () => { if (!topic('engine').value?.loaded && chosen() !== B.repo) reread(); });
  window.addEventListener('bistro:candidates', e => samplerCandidates(e.detail));
  const sections = [
    { key: 'n-prompt', title: 'Prompt', replace: 'Prompt', hint: 'The system prompt and the controls its template offers', build: promptSection },
    { key: 'n-sampling', title: 'Sampling', replace: 'Sampling', hint: 'How the next token is drawn', build: samplingSection },
    { key: 'n-decoding', title: 'Decoding', replace: 'Decoding', hint: 'Length, stop strings, repetition and search', build: decodingSection },
    { key: 'n-tools', title: 'Tools', replace: 'Tools', hint: 'What the agent may use, and when it asks first', build: toolsSection },
    { key: 'n-guided', title: 'Guided', replace: 'Guided', hint: 'The shape every answer must take, enforced while it is written', build: guidedSection },
  ];
  UI.railHead = { ...(UI.railHead || {}), bistro: recipeHead };
  const mountList = list?.mountTalkList || talk.mountTalkList;
  if (mountList) UI.railFoot = { ...(UI.railFoot || {}), bistro: (host, sc) => {
    const t = mountList(host, { module: 'bistro', onOpen: id => B.conv?.open(id), onNew: () => B.conv?.fresh(),
      onApplySettings: snap => applyBistroSettings(snap) });
    sc.add(() => t?.dispose?.());
  } };
  UI.bistroStage = (m, stage, sc) => {
    B.conv = talk.mountConversation(stage, { settings: bistroSettings, apply: snap => applyBistroSettings(snap),
      onOfferLoad: spec => (UI.modelPanel?.offer ? UI.modelPanel.offer(spec) : UI.modelPanel?.toggle?.()) });
    sc.add(() => { B.conv?.dispose?.(); B.conv = null; });
  };
  return { native: true, sections };
}
