// P5 -> Claude's instrument. All wire-format adaptation lives here.
import { h } from './core.js';
import { topic, effect } from './rx.js';
import { loadPanel } from './instruments.js';
const LABEL = { resolve: 'Resolve', download: 'Download', config: 'Read config', build: 'Build', weights: 'Weights', warmup: 'Warm-up', quantize: 'Quantize', convert: 'Convert', ready: 'Ready' };
const state = s => ({ running: 'run', error: 'fail', failed: 'fail', completed: 'done' }[s] || s || 'wait');
const bytes = n => n >= 1e9 ? `${(n / 1e9).toFixed(2)} GB` : n >= 1e6 ? `${(n / 1e6).toFixed(1)} MB` : `${Math.round(n / 1e3)} KB`;
export function adaptLoad(p) {
  if (!p || (!p.id && !p.title && !p.label)) return null;
  const failed = p.error?.message || (typeof p.error === 'string' ? p.error : '');
  return {
    title: p.title || p.label || 'Loading model', source: p.source || p.model || '', elapsed: p.elapsed ?? p.elapsed_s,
    stages: (p.stages || []).map(s => {
      const total = +s.total, count = +(s.completed ?? s.count ?? 0), unit = s.unit || '';
      const counts = total > 0 ? `${unit === 'bytes' ? bytes(count) + ' of ' + bytes(total) : `${count} of ${total} ${unit}`}` : count > 0 ? `${unit === 'bytes' ? bytes(count) : `${count} ${unit}`}` : '';
      return { label: s.label || LABEL[s.id] || s.id, state: failed && s.id === p.stage ? 'fail' : state(s.state || s.status),
        detail: s.detail || [s.file, counts, s.speed_bps > 0 ? bytes(s.speed_bps) + '/s' : ''].filter(Boolean).join(' · '),
        frac: s.frac ?? (total > 0 ? Math.min(1, Math.max(0, count / total)) : null) };
    }), error: failed, fix: p.fix || p.error?.action || '', cleanup: p.cleanup || '',
  };
}
export function mountLoading() {
  const dock = h('aside', { id: 'load-dock', class: 'nx-load-dock', hidden: true, 'aria-label': 'Load progress' });
  const host = h('div'), panel = loadPanel(host);
  const dismiss = h('button', { class: 'b quiet sm ld-dismiss', 'aria-label': 'Dismiss load progress' }, 'Dismiss');
  const cleanup = h('div', { class: 'ld-cleanup t-ui', hidden: true });
  host.append(cleanup);
  dock.append(host, dismiss); document.getElementById('bars').append(dock);
  let dismissed = null, current = null, closer = 0;
  dismiss.onclick = () => { dismissed = current; dock.hidden = true; };
  const stop = effect(() => {
    const p = topic('load').value, data = adaptLoad(p);
    if (!data || p.foreground === false) return;
    const id = p.id || p.title || p.label;
    const running = p.status === 'running' || (!p.status && data.stages.some(s => s.state === 'run'));
    if (id !== current) {
      if (!running) return; // a completed operation from before this page opened is not new work
      current = id;
    }
    panel.set(data); dock.hidden = current === dismissed;
    cleanup.textContent = data.cleanup; cleanup.hidden = !data.cleanup;
    dock.dataset.state = data.error ? 'fail' : p.status || 'running';
    clearTimeout(closer);   // finished work closes by itself; a failure stays until dismissed (owner, 2026-11-19)
    if (!data.error && p.status && p.status !== 'running') closer = setTimeout(() => { if (current === id) dock.hidden = true; }, 2500);
  });
  return () => { stop(); panel.destroy(); dock.remove(); };
}
