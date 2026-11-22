// R7: the compute portion of Agents & Compute. Same page API and state topic as operators.
import { S, h, api, set, get } from './core.js';
import { effect, topic } from './rx.js';
import { spec as atelierSpec } from './atelier.js';

const money = n => '$' + Number(n || 0).toFixed(3);
const live = s => ['starting', 'ready', 'busy', 'stopping', 'release_failed'].includes(s.state);
const call = (action, body = {}) => api('/api/compute/' + action, body);
let current = null, initialized = null;

function style() {
  if (document.getElementById('r7-style')) return;
  document.head.append(h('style', { id: 'r7-style' }, `
.r7-compute {display:flex;flex-direction:column;gap:.65rem;min-width:0;font:1rem var(--nx-text);}
.r7-row {display:flex;flex-wrap:wrap;gap:.45rem;align-items:end;min-width:0;}
.r7-compute label {display:flex;flex-direction:column;gap:.2rem;min-width:0;flex:1 1 7rem;}
.r7-compute label>span,.r7-compute h3 {font-family:var(--nx-bars);letter-spacing:.06em;}
.r7-compute h3 {margin:0;font-size:1.25rem;color:var(--nx-gilt);}
.r7-compute input,.r7-compute select {width:100%;min-width:0;box-sizing:border-box;}
.r7-compute .r7-offer {flex:1 1 22rem;}
.r7-compute .r7-duration {flex:0 0 5.5rem;}
.r7-compute select {font-size:.9rem;}
.r7-compute .r7-message {white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.35;}
.r7-session {border-top:1px solid var(--nx-line);padding-top:.5rem;display:flex;flex-direction:column;gap:.35rem;}
.r7-session strong {font-family:var(--nx-bars);font-size:1.15rem;}
.r7-cost {font-family:var(--nx-mono);}
#r7-telem {color:var(--nx-teal);white-space:normal;font:inherit;cursor:pointer;flex:none;max-width:100%;}
.r7-targets {display:flex;flex-wrap:wrap;gap:.4rem;padding-top:.3rem;}
`));
}

const button = (text, action, kind = '') => h('button', { type: 'button', class: 'b ' + kind, onclick: action }, text);
function label(text, input, note) {
  return h('label', { 'data-tip': note }, h('span', null, text), input);
}

export function mountCompute(container) {
  style();
  initCompute();
  const root = h('section', { class: 'r7-compute', 'aria-label': 'Remote compute' });
  let disposed = false, quote = null, working = false;
  const message = h('div', { class: 'r7-message r7-feedback', role: 'status', 'aria-live': 'polite' });
  const providers = h('div', { class: 'r7-row' });
  const dollars = h('input', { class: 'in', type: 'number', min: 0, max: 2, step: .1, 'aria-label': 'Spending cap in dollars' });
  const minutes = h('input', { class: 'in', type: 'number', min: 1, max: 120, step: 1, 'aria-label': 'Session time cap in minutes' });
  const units = h('input', { class: 'in', type: 'number', min: 0, max: 100, step: .1, 'aria-label': 'Colab compute-unit cap' });
  const unitPrice = h('input', { class: 'in', type: 'number', min: 0, max: 10, step: .001, 'aria-label': 'Colab dollars per compute unit' });
  const offers = h('select', { class: 'in', 'aria-label': 'Remote machine' });
  const duration = h('input', { class: 'in', type: 'number', min: 1, max: 120, step: 1, value: 10, 'aria-label': 'Session minutes' });
  const sessions = h('div');
  const preview = h('div', { class: 'r7-message', role: 'status' });
  const start = button('Start machine', () => act(async () => {
    if (!quote) return;
    const q = quote; invalidate();
    await call('start', { target: q.offer.id, minutes: q.minutes, reserved_usd: q.reserved_usd, dry_run: false });
    message.textContent = 'Starting the selected machine…';
    await read();
  }), 'run');
  start.disabled = true;
  function invalidate() { quote = null; start.disabled = true; preview.textContent = ''; }
  offers.addEventListener('change', invalidate); duration.addEventListener('input', invalidate);
  async function act(fn) {
    if (working || disposed) return;
    working = true; root.setAttribute('aria-busy', 'true');
    root.querySelectorAll('button').forEach(b => { b.disabled = true; });
    try { await fn(); } catch (e) { message.textContent = e.message || String(e); }
    finally { working = false; root.removeAttribute('aria-busy'); root.querySelectorAll('button').forEach(b => { b.disabled = b === start && (!quote || current?.sessions.some(live)); }); }
  }
  async function read() { const s = await call('status'); if (!disposed) draw(s); return s; }
  function draw(s) {
    if (disposed || !s) return;
    current = s;
    if (document.activeElement !== dollars) dollars.value = s.caps.max_usd;
    if (document.activeElement !== minutes) minutes.value = s.caps.max_minutes;
    if (document.activeElement !== units) units.value = s.caps.colab_max_units || 0;
    if (document.activeElement !== unitPrice) unitPrice.value = s.caps.colab_usd_per_unit || 0;
    duration.max = s.caps.max_minutes;
    const active = s.sessions.some(live);
    const k = JSON.stringify(s.providers);
    if (providers.dataset.key !== k) {
      providers.dataset.key = k;
      providers.replaceChildren(...['colab', 'runpod'].map(id => {
        const p = s.providers.find(p => p.id === id), name = id === 'colab' ? 'Colab' : 'RunPod';
        const b = button((p?.connected ? 'Reconnect ' : 'Connect ') + name, () => act(async () => {
          message.textContent = 'Checking ' + name + ' sign-in…';
          draw(await call('connect', { provider: id }));
          message.textContent = current.providers.find(p => p.id === id)?.detail || 'Connected';
        }), 'open');
        b.dataset.tip = id === 'colab' ? 'Uses the Colab CLI sign-in. Free mode requires zero paid compute units; Set a unit budget to use paid compute; CPU and GPU availability comes from Colab.' : 'Uses the RunPod CLI sign-in. Reads current Secure Cloud offers; Preview shows GPU and scratch cost before Start.';
        return b;
      }));
    }
    const offerKey = JSON.stringify(s.offers);
    if (offers.dataset.key !== offerKey) {
      const old = offers.value; offers.dataset.key = offerKey;
      offers.replaceChildren(h('option', { value: '' }, 'Connect a provider, then choose…'), ...s.offers.map(o => h('option', { value: o.id }, `${o.name}${o.memory_gb ? ' · ' + o.memory_gb + ' GB' : ''} · ${o.provider === 'colab' ? (s.caps.colab_max_units ? 'unit budget' : 'free mode') : money(o.price_hr) + '/h'}`)));
      if (s.offers.some(o => o.id === old)) offers.value = old;
    }
    sessions.replaceChildren(...s.sessions.slice().reverse().map(s => {
      const hw = s.hardware || {};
      const row = h('article', { class: 'r7-session', 'data-session': s.id },
        h('strong', null, `${s.name} · ${s.state.replaceAll('_', ' ')}`),
        h('div', null, [hw.gpu || hw.cpu, hw.memory_gb ? hw.memory_gb + ' GiB GPU' : '', hw.cpu_count ? hw.cpu_count + ' CPU threads' : ''].filter(Boolean).join(' · ')),
        h('div', { class: 'r7-cost', 'data-tip': s.cost_basis }, `${money(s.cost_usd)} estimated · ${s.unit_cap ? (s.unit_rate || 0) + ' CU/h · ' + Number(s.units_used || 0).toFixed(2) + ' / ' + s.unit_cap + ' CU' : money(s.price_hr) + '/h'} · ${live(s) ? 'ends ' + new Date(s.deadline * 1000).toLocaleTimeString() : 'released'}`),
        s.job ? h('div', null, 'Training · ' + s.job) : null,
        s.error ? h('div', { class: 'r7-message' }, s.error) : null);
      if (live(s)) row.append(button(s.state === 'release_failed' ? 'Retry Stop machine' : 'Stop machine', () => act(async () => {
        draw(await call('stop', { id: s.id })); message.textContent = 'Release requested for ' + s.name;
      }), 'stop'));
      return row;
    }));
    offers.disabled = active; duration.disabled = active;
    if (active) start.disabled = true;
  }
  const machineField = label('Machine', offers, 'RunPod uses one exact GPU; no more expensive fallback. Colab CPU and T4 work in free mode; other GPUs require a unit budget.'); machineField.classList.add('r7-offer');
  const durationField = label('Minutes', duration, 'Shorter sessions reserve less of the spending cap. Start only after previewing the current quote.'); durationField.classList.add('r7-duration');
  root.append(h('h3', null, 'Remote compute'), providers,
    h('div', { class: 'r7-row' },
      label('Spending cap · USD', dollars, 'Cumulative estimate for Bistro sessions, including GPU and scratch. Default $2. Stop active machines before changing caps.'),
      label('Time cap · minutes', minutes, 'Includes startup, setup, training and retrieval. A separate local watchdog requests release at the deadline; the host must remain online.'),
      button('Save caps', () => act(async () => { draw(await call('caps', { set: { max_usd: Number(dollars.value), max_minutes: Number(minutes.value), colab_max_units: Number(units.value), colab_usd_per_unit: Number(unitPrice.value) } })); invalidate(); message.textContent = 'Caps saved'; }))),
    h('div', { class: 'r7-row' }, label('Colab unit cap', units, 'Zero keeps free mode. To use a paid balance, set a compute-unit allowance and the dollar price you paid per unit. Account consumption drives the guard; other account activity counts conservatively.'), label('Colab USD / unit', unitPrice, 'Enter your own purchase price per compute unit. The unit cap times this price must fit the remaining dollar cap. The displayed dollar cost is an estimate, not a Colab invoice.')),
    h('div', { class: 'r7-row' }, machineField, durationField),
    h('div', { class: 'r7-row' }, button('Preview start', () => act(async () => {
      invalidate(); const r = await call('start', { target: offers.value, minutes: Number(duration.value), dry_run: true });
      quote = r.quote; start.disabled = false;
      preview.textContent = `${quote.offer.name} · ${quote.minutes} ${quote.minutes === 1 ? 'minute' : 'minutes'} · ${money(quote.reserved_usd)} reserved · ${money(quote.max_usd - quote.spent_usd)} budget remaining`;
      preview.dataset.tip = quote.basis;
      message.textContent = 'Preview ready · Start machine allocates this session';
    }), 'open'), start, button('Refresh machines', () => act(async () => { draw(await call('refresh')); message.textContent = 'Machines refreshed'; }))),
    preview, message, sessions);
  container.append(root);
  const off = effect(() => { const s = topic('compute').value; if (s) draw(s); });
  act(read);
  const dispose = () => { disposed = true; off(); root.remove(); };
  dispose.root = root; dispose.dispose = dispose;
  return dispose;
}

// R8 calls once after mountFrame. Mutation observers only restore our small
// additive nodes when the existing telemetry/module renderer replaces its DOM.
export function initCompute() {
  if (initialized) return initialized;
  style();
  let dead = false, pending = false;
  const targetId = () => Object.keys(S.comps).find(k => S.comps[k].p?.note_key === 'atelier.target');
  function paint() {
    pending = false; if (dead) return;
    const sessions = (current?.sessions || []).filter(live), telem = document.querySelector('#telem');
    let tele = document.querySelector('#r7-telem');
    if (sessions.length && telem) {
      if (!tele) { tele = h('span', { id: 'r7-telem', role: 'status', onclick: e => { e.stopPropagation(); document.dispatchEvent(new CustomEvent('bistro:agents-compute')); } }); (telem.querySelector('.nx-telem-bar') || telem).append(tele); }
      const s = sessions[0], hw = s.hardware || {};
      const text = ` · ${s.provider === 'colab' ? 'Colab' : 'RunPod'} · ${hw.gpu || hw.cpu || s.name} · ${hw.memory_gb ? hw.memory_gb + ' GiB · ' : ''}${s.state} · ${money(s.cost_usd)} est.`;
      if (tele.textContent !== text) tele.textContent = text;
      tele.dataset.tip = s.cost_basis;
    } else tele?.remove();
    const host = document.querySelector('.a-targets');
    if (!host) return;
    let row = host.querySelector('.r7-targets');
    const ready = (current?.targets || []).filter(t => !t.session || current.sessions.some(s => s.id === t.session && s.state === 'ready'));
    const key = JSON.stringify([ready, targetId() && get(+targetId())]);
    if (!ready.length || host.querySelector('.a-remote-target')) { row?.remove(); return; }
    if (!row) { row = h('div', { class: 'r7-targets', 'aria-label': 'Connected remote machines' }); host.append(row); }
    if (row.dataset.key === key) return;
    row.dataset.key = key;
    row.replaceChildren(...ready.map(t => button(t.name, async () => {
      const id = targetId(); if (!id) return;
      // Honor the registry's backend restriction before changing the target.
      const s = atelierSpec();
      const cat = await api('/api/train/catalog');
      if (!cat.methods.find(m => m.id === s.method)?.backends?.torch) return;
      set(+id, t.id, { user: true }); schedule();
    }, 'tog')));
    row.querySelectorAll('button').forEach((b, i) => b.setAttribute('aria-pressed', String(get(+targetId()) === ready[i].id)));
  }
  function schedule() { if (!pending && !dead) { pending = true; queueMicrotask(paint); } }
  const openMenu = () => import('./agents.js').then(m => m.openAgents?.()).catch(() => {});
  document.addEventListener('bistro:agents-compute', openMenu);
  const observer = new MutationObserver(schedule);
  const root = document.querySelector('#app') || document.body;
  observer.observe(root, { childList: true, subtree: true });
  const off = effect(() => { const s = topic('compute').value; if (s) current = s; schedule(); });
  call('status').then(s => { current = s; schedule(); }).catch(() => {});
  initialized = () => { dead = true; off(); document.removeEventListener('bistro:agents-compute', openMenu); observer.disconnect(); document.querySelector('#r7-telem')?.remove(); document.querySelectorAll('.r7-targets').forEach(x => x.remove()); initialized = null; };
  return initialized;
}
