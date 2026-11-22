// The telemetry line (owner, 2026-11-19): one line that never wraps, never resizes, never jitters. Its nodes are
// built once and only their text changes; numbers sit in fixed-width tabular slots. Left: this Mac and the app;
// middle: the backend chip and the model's name with its quantization (never a path); right: what the backend is
// doing now, from the `activity` topic. One sampler feeds this line and the full monitor (frame_rpc.py).
import { h } from './core.js';
import { rpc } from './rpc.js';
import { topic, effect } from './rx.js';
import { isCalm } from './calm.js';

const num = (w, cls = '') => h('span', { class: 'tl-n ' + cls, style: { minWidth: w + 'ch' } });
const set = (el, v) => { const s = String(v ?? ''); if (el.textContent !== s) el.textContent = s; };
const fmt1 = v => (v == null ? '–' : (+v).toFixed(1));
const fmt0 = v => (v == null ? '–' : Math.round(+v).toString());

export function mountTelemetry(box, { onBackend } = {}) {
  const chip = h('b', { class: 'tl-chip' });
  const cpu = num(3), gpu = num(3), ram = num(4), tot = h('span'), app = num(5);
  const meter = h('i'), bar = h('span', { class: 'nx-t-meter' }, meter);
  const backend = h('button', { type: 'button', class: 'tl-backend', 'data-tip': 'Backend for the whole app · choose' }, '—');
  const name = h('span', { class: 'tl-name' }), quant = h('span', { class: 'tl-quant' });
  const model = h('span', { class: 'tl-model' }, name, quant);
  const act = h('span', { class: 'tl-act' });
  const sys = h('span', { class: 'tl-seg', 'data-tip': 'Whole-Mac CPU and GPU utilisation; the monitor shows the same figures' },
    chip, ' · CPU ', cpu, '% · GPU ', gpu, '%');
  const mem = h('span', { class: 'tl-seg', 'data-tip': 'Memory in use on this computer, and the part charged to Bistro' },
    'RAM ', ram, '/', tot, ' GiB ', bar, ' · Bistro ', app, ' MiB');
  const sep = () => h('span', { class: 'nx-t-sep' }, '·');
  const line = h('div', { class: 'nx-telem-bar tl-line' }, sys, sep(), mem, sep(), backend, model, act);
  box.replaceChildren(line);
  backend.addEventListener('click', e => { e.stopPropagation(); onBackend?.(backend); });

  let busyText = '', drawnAt = 0, drawnModel = '';
  const modelKey = t => JSON.stringify([t.backend, t.model]);
  const draw = t => {
    if (!t) return;
    drawnAt = performance.now();
    drawnModel = modelKey(t);
    set(chip, (t.chip || '').replace(/^Apple\s+/, ''));
    if (chip.dataset.tip !== t.chip) chip.dataset.tip = t.chip || '';
    set(cpu, fmt0(t.mac_cpu)); set(gpu, t.gpu == null ? '–' : fmt0(t.gpu));
    set(ram, fmt1(t.ram_used)); set(tot, fmt0(t.ram_total));
    const width = Math.min(100, Math.max(0, (t.ram_used / Math.max(0.1, t.ram_total)) * 100)).toFixed(0) + '%';
    if (meter.style.width !== width) meter.style.width = width;
    set(app, t.app_mb == null ? '–' : fmt0(t.app_mb));
    const mdl = t.model || {};
    set(backend, mdl.repo ? (t.backend || 'loaded') : 'no model');
    set(name, mdl.name || '');
    set(quant, mdl.quant ? ' · ' + mdl.quant : '');
    const tip = mdl.repo ? [mdl.repo, t.backend, mdl.quant].filter(Boolean).join(' · ') : 'Load a model from the Menu';
    if (model.dataset.tip !== tip) model.dataset.tip = tip;
    if (!busyText) set(act, mdl.status === 'training' ? 'Training' + (mdl.phase ? ' · ' + mdl.phase : '') : (t.stats || (mdl.repo ? 'Ready' : 'Idle')));
  };

  let latest, timer = null, alive = true, pending = false;
  const sample = topic('telemetry');
  const tick = async () => {
    clearTimeout(timer);
    if (!alive || latest || pending) return;
    if (!document.hidden) {
      pending = true;
      try {
        const value = await rpc('frame.telemetry');
        if (!latest && alive) draw(value);
      } catch {}
      finally { pending = false; }
    }
    if (alive && !latest) timer = setTimeout(tick, document.hidden ? 10000 : isCalm() ? 6000 : 2000);
  };
  const stopSample = effect(() => {
    const value = sample.value;
    if (!value) return;
    latest = value;
    clearTimeout(timer);
    if (!isCalm() || !drawnAt || performance.now() - drawnAt >= 5900 || drawnModel !== modelKey(value)) draw(value);
  });
  // Give the shared long poll its initial read before using the older host's RPC.
  if (!latest) timer = setTimeout(tick, 1000);
  const restore = () => {
    busyText = '';
    act.classList.remove('busy');
    if (latest) draw(latest); else tick();
  };

  // activity: the newest event's text while work runs; the readout falls back to the idle text a moment after
  let clear = null;
  const stopAct = effect(() => {
    let a = topic('activity').value;
    if (Array.isArray(a)) a = a[a.length - 1];
    if (!a) return;
    let text = typeof a === 'string' ? a : a.text || '';
    if (a.total && !a.done) text += ` · ${Math.round(100 * (a.completed || 0) / a.total)} %`;
    if (!text) return;
    busyText = text; set(act, text); act.dataset.tip = text;
    act.classList.toggle('busy', !(a.done || a.level === 'done' || a.kind === 'done' || a.level === 'error' || a.kind === 'error'));
    act.classList.toggle('err', a.level === 'error' || a.kind === 'error');
    clearTimeout(clear);
    clear = setTimeout(restore, a.done || a.level === 'done' || a.kind === 'done' ? 4000 : 30000);
  });

  const wake = () => { if (latest) draw(latest); else tick(); };
  window.addEventListener('bistro:wake', wake);
  window.addEventListener('bistro:model', wake);
  return () => {
    alive = false;
    clearTimeout(timer); clearTimeout(clear);
    stopAct(); stopSample();
    window.removeEventListener('bistro:wake', wake);
    window.removeEventListener('bistro:model', wake);
  };
}
