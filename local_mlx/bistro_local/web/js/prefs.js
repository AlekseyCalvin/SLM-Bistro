// Remembered values per module (bistro_local/prefs.py). Read once when a module opens; writes are batched and sent
// half a second after the last change, and again when the page hides, so a restart finds everything as it was.
import { rpc } from './rpc.js';

const cache = new Map();      // module → { values, presets }
const pending = new Map();    // module → { key: value }
let timer = null;

const writes = new Map();

function flushModule(module) {
  if (writes.has(module)) return writes.get(module);
  if (!pending.has(module)) return Promise.resolve();
  const write = (async () => {
    while (pending.has(module)) {
      const values = pending.get(module);
      pending.delete(module);
      try {
        await rpc('prefs.write', { module, values }, { keepalive: module === 'model' });
      } catch (error) {
        pending.set(module, { ...values, ...pending.get(module) });
        throw error;
      }
    }
  })().finally(() => writes.delete(module));
  writes.set(module, write);
  return write;
}

function flush() {
  timer = null;
  for (const module of pending.keys()) flushModule(module).catch(() => {});
}
document.addEventListener('visibilitychange', () => { if (document.hidden && pending.size) flush(); });
window.addEventListener('pagehide', () => { if (pending.size) flush(); });

export async function prefs(module) {
  if (!cache.has(module)) {
    let d = { values: {}, presets: [] };
    try { d = await rpc('prefs.read', { module }); } catch {}
    cache.set(module, { values: d.values || {}, presets: d.presets || [] });
  }
  const c = cache.get(module);
  return {
    values: c.values,
    get: (k, dflt) => (k in c.values ? c.values[k] : dflt),
    set(k, v) {
      if (v === undefined) v = null;
      if (v === null) delete c.values[k]; else c.values[k] = v;
      pending.set(module, { ...(pending.get(module) || {}), [k]: v });
      clearTimeout(timer); timer = setTimeout(flush, 500);
    },
    flush: () => flushModule(module),
    presets: () => c.presets,
    async savePreset(name, values) { const r = await rpc('prefs.preset_save', { module, name, values }); c.presets = r.presets; return r; },
    async loadPreset(name) { return (await rpc('prefs.preset', { module, name })).values; },
    async deletePreset(name) { const r = await rpc('prefs.preset_delete', { module, name }); c.presets = r.presets; return r; },
  };
}
