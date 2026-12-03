// P5 -> Claude's instrument. All wire-format adaptation lives here.
import { h } from './core.js';
import { topic, effect } from './rx.js';
import { loadPanel } from './instruments.js';
const LABEL = { resolve: 'Resolve', wait: 'Wait for accelerator', download: 'Download', config: 'Read configuration',
  build: 'Build model', weights: 'Load weights', placement: 'Place weights in memory', warmup: 'Warm-up',
  quantize: 'Quantize', convert: 'Convert', attention: 'Attention', kernel: 'Kernels', ready: 'Ready',
  measure: 'Measure', setup: 'Prepare runtime', execution: 'Configure execution', machine: 'Start machine' };
const state = s => ({ running: 'run', error: 'fail', failed: 'fail', completed: 'done' }[s] || s || 'wait');
const bytes = n => n >= 1e9 ? `${(n / 1e9).toFixed(2)} GB` : n >= 1e6 ? `${(n / 1e6).toFixed(1)} MB` : n >= 1e3 ? `${(n / 1e3).toFixed(1)} KB` : `${n} B`;
const number = n => n.toLocaleString(undefined, { maximumFractionDigits: 0 });
export function adaptLoad(p, now = Date.now() / 1000) {
  if (!p || (!p.id && !p.title && !p.label)) return null;
  const failed = p.error?.message || (typeof p.error === 'string' ? p.error : '');
  const running = p.status === 'running';
  return {
    title: p.title || p.label || 'Load model', source: p.source || p.model || '',
    elapsed: running && p.started != null ? Math.max(0, now - p.started) : p.elapsed ?? p.elapsed_s,
    stages: (p.stages || []).map(s => {
      const total = +s.total, count = +(s.completed ?? s.count ?? 0), unit = s.unit || '';
      const known = Number.isFinite(total) && total > 0;
      const format = unit === 'bytes' ? bytes : number;
      const counts = known ? `${format(count)} / ${format(total)}${unit && unit !== 'bytes' ? ' ' + unit : ''}`
        : count > 0 ? `${format(count)}${unit && unit !== 'bytes' ? ' ' + unit : ''}` : '';
      const status = state(s.state || s.status);
      const duration = s.started != null ? Math.max(0, (s.ended ?? (status === 'run' ? now : p.updated ?? now)) - s.started) : null;
      const detail = [...new Set([s.file, s.detail].filter(text => text && text !== failed))];
      if (counts) detail.push(counts);
      if (s.speed_bps > 0) detail.push(bytes(s.speed_bps) + '/s');
      return { label: s.label || LABEL[s.id] || s.id, state: status, duration,
        detail: detail.join(' · '), frac: known ? Math.min(1, Math.max(0, count / total)) : null };
    }), error: failed, fix: p.fix || p.error?.action || '', cleanup: p.cleanup || '',
  };
}
export function mountLoading() {
  const dock = h('aside', { id: 'load-dock', class: 'nx-load-dock', hidden: true, 'aria-label': 'Load progress', 'data-note': 'bistro.deck-load-progress' });
  const host = h('div'), panel = loadPanel(host);
  const dismiss = h('button', { class: 'b quiet sm ld-dismiss', 'aria-label': 'Dismiss load progress', 'data-note': 'bistro.deck-load-dismiss' }, 'Dismiss');
  const cleanup = h('div', { class: 'ld-cleanup t-ui', hidden: true });
  host.append(cleanup);
  dock.append(host, dismiss); document.getElementById('bars').append(dock);
  let dismissed = null, current = null, closer = 0;
  // Only current work ticks locally; completed stage durations come from the engine.
  const ticker = setInterval(() => {
    const p = topic('load').value;
    if (!dock.hidden && p?.status === 'running') panel.set(adaptLoad(p));
  }, 250);
  dismiss.onclick = () => { dismissed = current; dock.hidden = true; };
  const stop = effect(() => {
    const p = topic('load').value, data = adaptLoad(p);
    if (!data || p.foreground === false) return;
    const id = p.id || p.title || p.label;
    const running = p.status === 'running' || (!p.status && data.stages.some(s => s.state === 'run'));
    if (id !== current) {
      if (!running && !(data.error && p.updated > Date.now() / 1000 - 2)) return; // a completed operation from before this page opened is not new work
      current = id;
    }
    panel.set(data); dock.hidden = current === dismissed;
    cleanup.textContent = data.cleanup; cleanup.hidden = !data.cleanup;
    dock.dataset.state = data.error ? 'fail' : p.status || 'running';
    clearTimeout(closer);   // finished work closes by itself; a failure stays until dismissed (owner, 2026-11-19)
    if (!data.error && p.status && p.status !== 'running') closer = setTimeout(() => { if (current === id) dock.hidden = true; }, 7000);
  });
  return () => { stop(); clearInterval(ticker); clearTimeout(closer); panel.destroy(); dock.remove(); };
}
