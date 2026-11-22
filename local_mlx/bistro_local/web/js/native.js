// The desktop shell's bridges (open panel, real paths of dropped files, Finder), with browser fallbacks.
import { api } from './core.js';

// the shell sets __nxShell when it has these bridges; an older SLM Bistro.app has only its restart/log handler
const shell = () => window.__nxShell >= 2 && window.webkit?.messageHandlers?.bistro;
export const oldShell = () => !shell() && !!window.webkit?.messageHandlers?.bistro;
const waiting = new Map();
let seq = 0;
window.__nxReply = (id, value) => { const f = waiting.get(id); if (f) { waiting.delete(id); f(value); } };

function ask(msg) {
  return new Promise(res => { const id = ++seq; waiting.set(id, res); shell().postMessage({ ...msg, id }); });
}

export const inShell = () => !!shell();

export async function pickPaths({ mode = 'any', multiple = false, message = '', start = '' } = {}) {
  if (shell()) {
    const r = await ask({ op: 'pick', mode, multiple, message, start });
    const paths = Array.isArray(r) ? r : r ? [r] : [];
    if (paths.length) await api('/api/allow', { paths }).catch(() => {});
    return paths;
  }
  const r = await api('/api/pick', { mode, message, start }).catch(() => ({}));
  return r.path ? [r.path] : [];
}

export function reveal(path) {
  if (shell()) shell().postMessage({ op: 'reveal', path });
  else api('/api/reveal', { path });
}

export const fileUrl = p => '/api/file?path=' + encodeURIComponent(p);
export const fileData = p => ({ path: p, orig_name: p.split('/').pop(), meta: { _type: 'gradio.FileData' } });

// the shell delivers real paths of files dropped anywhere on the window
const dropHandlers = new Set();
export const onDrop = f => { dropHandlers.add(f); return () => dropHandlers.delete(f); };
window.__nxDrop = (paths, x, y) => {
  document.getElementById('dropveil')?.classList.remove('on');
  api('/api/allow', { paths }).catch(() => {});
  const el = document.elementFromPoint(x, y);
  const target = el?.closest?.('[data-drop-target]');
  if (target) { target.dispatchEvent(new CustomEvent('nx-drop', { detail: paths })); return; }
  for (const f of dropHandlers) f(paths, el);
};
window.__nxDragging = on => document.getElementById('dropveil')?.classList.toggle('on', !!on);
