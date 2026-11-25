// The model picker (WORKSPACE 2.2.3): one searchable list, opened from the Menu's model box. Your library first,
// grouped by the root it lives in; as you type, Hub results under it; then a local folder and the library folder.
// Rows come from engine.library and engine.hub_search (SOL3-E8); choosing one selects it in the Menu, and a Hub row can
// be downloaded in place with real progress. It replaces the bar's ADD MODEL… and FILES… buttons.
import { S, h, set, prop, trigger } from './core.js';
import { rpc } from './rpc.js';
import { request } from './modules/common.js';
import { pickPaths } from './native.js';
import { bytes } from './dials.js';
import { toast } from './ui.js';

const compOf = e => { const k = Object.keys(S.comps || {}).find(k => prop(+k, 'elem_id') === e); return k == null ? null : +k; };
const num = n => n >= 1e9 ? (n / 1e9).toFixed(n >= 1e10 ? 0 : 1) + 'B' : n >= 1e6 ? Math.round(n / 1e6) + 'M' : n >= 1e3 ? Math.round(n / 1e3) + 'K' : String(n);
const prec = p => !p?.format ? null : p.quantized && p.bits ? `${p.bits}-bit ${p.format}` : p.format;
const BACKEND = { mlx: 'MLX', 'mlx-vlm': 'MLX-VLM', 'llama.cpp': 'llama.cpp', 'torch-mps': 'torch GPU', 'torch-cuda': 'torch GPU', 'torch-cpu': 'torch CPU' };
const runsOn = bs => [...new Set(bs.map(b => BACKEND[b] || b))].join(', ');
const ago = t => { const s = Date.now() / 1000 - t; return s < 3600 ? 'used just now' : s < 86400 ? `used ${Math.round(s / 3600)}h ago` : `used ${Math.round(s / 86400)}d ago`; };
const tail = p => String(p || '').split('/').filter(Boolean).slice(-2).join('/');

let box = null, anchor = null, hubCtl = null;
function close() {
  hubCtl?.abort(); hubCtl = null;
  box?.remove(); box = null;
  anchor?.setAttribute('aria-expanded', 'false');
  document.removeEventListener('mousedown', outside, true);
  document.removeEventListener('keydown', onKey, true);
}
function outside(e) { if (box && !box.contains(e.target) && !anchor?.contains(e.target)) close(); }
function onKey(e) {
  if (!box) return;
  if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); close(); anchor?.focus?.(); return; }
  if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
  const rows = [...box.querySelectorAll('.pk-row')], i = rows.indexOf(document.activeElement);
  const next = e.key === 'ArrowDown' ? rows[i + 1] || rows[0] : i <= 0 ? box.querySelector('.pk-q') : rows[i - 1];
  if (next) { e.preventDefault(); next.focus(); }
}

async function choose(target, id) {
  try {
    const r = await request('/api/model/register', { model: target, kind: 'model', select: true });
    const k = compOf('nx-model-chooser');
    if (k != null) set(k, r.entry?.repo || id || target, { fire: true });
    S.hooks?.refreshMenu?.();
    window.dispatchEvent(new Event('bistro:model'));
    close();
  } catch (e) { toast({ kind: 'err', text: String(e.message || e) }); }
}

// a Hugging Face cache snapshot comes back named by its commit hash: name it by its repository instead
const HASH = /^[0-9a-f]{40}$/;
const nameOf = r => (r.name && !HASH.test(r.name) ? r.name : String(r.id || '').split('/').pop() || r.name);
const snapOf = r => (r.revision || String(r.path || '').split('/').pop() || '').slice(0, 7);

function row(r, hub, twins) {
  const size = hub ? r.size_bytes != null && bytes(r.size_bytes) + ' to download' : bytes(r.size_on_disk ?? r.size_bytes);
  const facts = [r.parameters && num(r.parameters), prec(r.stored_precision), r.context && num(r.context) + ' context', size].filter(Boolean).join(' · ');
  // the repository's owner; a Hub row is named by its repository, not by the title inside a GGUF
  const owner = String(r.id || '').includes('/') ? r.id.split('/')[0] : null;
  const name = hub ? String(r.id || r.name).split('/').pop() : nameOf(r);
  const sub = hub
    ? [owner, r.gated && 'gated · request access on the Hub first', r.license && 'licence ' + [].concat(r.license).join(', '), r.backends?.length && 'runs on ' + runsOn(r.backends)]
    : [r.loaded && 'loaded', owner, twins?.has(r.id) && 'snapshot ' + snapOf(r), r.saved_copies?.length && 'saved ' + r.saved_copies.map(c => `${c.bits ? c.bits + '-bit' : c.format} ${bytes(c.size_on_disk)}`).join(', '), r.gguf_files?.length > 1 && r.gguf_files.length + ' GGUF files', r.last_used && ago(r.last_used)];
  const b = h('button', { type: 'button', class: 'pk-row' + (r.loaded ? ' loaded' : ''), role: 'option', 'data-tip': hub ? null : r.path },
    h('span', { class: 'pk-name' }, name), h('span', { class: 'pk-facts' }, facts),
    h('span', { class: 'pk-sub' }, sub.filter(Boolean).join(' · ')));
  b.onclick = () => choose(hub ? r.id : r.path || r.id, r.id);
  if (!hub) return b;
  // a Hub row: choosing it adds it to the Menu (LOAD fetches what it needs); the arrow downloads the whole repository now
  const bar = h('span', { class: 'pk-bar', hidden: true }, h('i'));
  const dl = h('button', { type: 'button', class: 'pk-dl', 'aria-label': 'Download ' + r.id, 'data-tip': 'Download the whole repository now' }, '↓');
  let ctl = null;
  dl.onclick = async e => {
    e.stopPropagation();
    if (ctl) { ctl.abort(); return; }
    ctl = new AbortController(); dl.textContent = '■'; dl.dataset.tip = 'Stop the download'; bar.hidden = false;
    try {
      const res = await rpc('engine.download', { repo: r.id, revision: r.revision || null }, { signal: ctl.signal,
        onData: d => { if (d?.total) bar.firstChild.style.width = (100 * d.completed / d.total).toFixed(1) + '%'; } });
      await choose(res.path || r.id, r.id);
    } catch (err) { if (err.name !== 'AbortError') toast({ kind: 'err', text: String(err.message || err) }); }
    finally { ctl = null; dl.textContent = '↓'; dl.dataset.tip = 'Download the whole repository now'; bar.hidden = true; }
  };
  b.append(bar);
  return h('div', { class: 'pk-hubrow' }, b, dl);
}

export async function openPicker(at, { focus = true } = {}) {
  if (box) { close(); return; }
  anchor = at; at?.setAttribute('aria-expanded', 'true');
  const q = h('input', { class: 'in pk-q', placeholder: 'Search your models and the Hub', spellcheck: 'false', 'aria-label': 'Search models' });
  const list = h('div', { class: 'pk-list', role: 'listbox', 'aria-label': 'Models' });
  const hubBox = h('div', { class: 'pk-hub' });
  // the two bar buttons this replaces: ADD MODEL… (the Hub with its filters) and FILES… (the library folder)
  const hub = h('button', { type: 'button', class: 'pk-act' }, 'Search the Hub…');
  const folder = h('button', { type: 'button', class: 'pk-act' }, 'Open a local folder…');
  const shelf = h('button', { type: 'button', class: 'pk-act' }, 'Show the library folder');
  box = h('div', { class: 'pk', role: 'dialog', 'aria-label': 'Choose a model' }, q, list, h('div', { class: 'pk-foot' }, hub, folder, shelf));
  document.getElementById('layer').append(box);
  const place = () => {
    const r = (at || document.getElementById('bar-model')).getBoundingClientRect(), w = box.getBoundingClientRect().width;
    box.style.left = Math.max(8, Math.min(r.left, innerWidth - w - 8)) + 'px';
    box.style.top = (r.bottom + 6) + 'px';
    box.style.maxHeight = Math.max(240, innerHeight - r.bottom - 22) + 'px';
  };
  place();
  setTimeout(() => { document.addEventListener('mousedown', outside, true); document.addEventListener('keydown', onKey, true); }, 0);
  if (focus) q.focus();

  folder.onclick = async () => {
    const p = await pickPaths({ mode: 'folder', message: 'Choose a model folder' }).catch(() => null);
    const path = Array.isArray(p) ? p[0] : p;
    if (path) choose(path, path);
  };
  const fire = eid => { const k = compOf(eid); close(); if (k != null) trigger(k, 'click'); };
  hub.onclick = () => fire('nx-search-action');
  shelf.onclick = () => fire('nx-folder-action');

  let lib = [];
  const draw = () => {
    const t = q.value.trim().toLowerCase();
    const rows = lib.filter(r => !t || [nameOf(r), r.id, r.family, r.path].join(' ').toLowerCase().includes(t));
    const groups = new Map();
    const CACHE = 'Hugging Face cache';
    const groupOf = r => r.source === 'legacy-cache' ? CACHE : r.root || (r.source === 'import' ? 'Imported folders' : 'Elsewhere on disk');
    for (const r of rows) { const g = groupOf(r); groups.set(g, [...(groups.get(g) || []), r]); }
    const seen = new Map(); for (const r of lib) seen.set(r.id, (seen.get(r.id) || 0) + 1);
    const twins = new Set([...seen].filter(([, n]) => n > 1).map(([id]) => id));
    const kids = [];
    const recent = rs => Math.max(...rs.map(r => (r.loaded ? 1e12 : 0) + (r.last_used || 0)));
    for (const [g, rs] of [...groups].sort((a, b) => recent(b[1]) - recent(a[1]))) {
      kids.push(h('div', { class: 'pk-h', 'data-tip': g.startsWith('/') ? g : null }, g.startsWith('/') ? tail(g) : g, h('span', null, rs.length + (rs.length === 1 ? ' model' : ' models'))));
      // within a root, one family per run of rows, most recently used family first; a family name heads it only when
      // the root holds more than one
      const fams = new Map();
      for (const r of rs) { const f = r.family || 'other'; fams.set(f, [...(fams.get(f) || []), r]); }
      for (const [f, fr] of [...fams].sort((a, b) => (a[0] === 'other') - (b[0] === 'other') || recent(b[1]) - recent(a[1]) || a[0].localeCompare(b[0]))) {
        fr.sort((a, b) => (b.loaded - a.loaded) || ((b.last_used || 0) - (a.last_used || 0)) || nameOf(a).localeCompare(nameOf(b)));
        if (fams.size > 1) kids.push(h('div', { class: 'pk-fam' }, f));
        kids.push(...fr.map(r => row(r, false, twins)));
      }
    }
    if (!kids.length) kids.push(h('div', { class: 'pk-none' }, lib.length ? 'Nothing in your library matches.' : 'Your library is empty: search the Hub above, or open a local folder.'));
    // the built-in list (made for the free CPU Space), under the group name the Menu's choices carry
    const have = new Set(lib.map(r => r.id)), k = compOf('nx-model-chooser');
    const menu = (k == null ? [] : prop(k, 'choices') || []).filter(c => Array.isArray(c) && c[2] && !have.has(c[1]) && (!t || `${c[0]} ${c[1]}`.toLowerCase().includes(t)));
    if (menu.length) kids.push(h('div', { class: 'pk-h' }, menu[0][2], h('span', null, menu.length + (menu.length === 1 ? ' model' : ' models'))),
      ...menu.map(c => row({ id: c[1], name: c[0] }, true)));
    list.replaceChildren(...kids, hubBox);
  };
  let timer = 0;
  const REMOTE_RE = /^(openrouter|openai|anthropic|ollama):.+$/i;
  q.addEventListener('input', () => {
    draw();
    clearTimeout(timer); hubCtl?.abort(); hubCtl = null;
    const t = q.value.trim();
    if (REMOTE_RE.test(t)) {
      const b = h('button', { type: 'button', class: 'pk-row', role: 'option' },
        h('span', { class: 'pk-name' }, t),
        h('span', { class: 'pk-facts' }, 'Remote API'),
        h('span', { class: 'pk-sub' }, 'Select this remote model id in the Menu'));
      b.onclick = () => choose(t, t);
      hubBox.replaceChildren(h('div', { class: 'pk-h' }, 'Remote model'), b);
      return;
    }
    if (t.length < 2) { hubBox.replaceChildren(); return; }
    hubBox.replaceChildren(h('div', { class: 'pk-h' }, 'Hugging Face Hub', h('span', null, 'searching…')));
    timer = setTimeout(async () => {
      const ctl = hubCtl = new AbortController();
      try {
        const rows = await rpc('engine.hub_search', { query: t, limit: 12 }, { signal: ctl.signal });
        if (ctl !== hubCtl || !box) return;
        const have = new Set(lib.map(r => r.id));
        const fresh = (rows || []).filter(r => !have.has(r.id));
        hubBox.replaceChildren(h('div', { class: 'pk-h' }, 'Hugging Face Hub', h('span', null, fresh.length ? fresh.length + ' found' : 'nothing new')), ...fresh.map(r => row(r, true)));
      } catch (e) { if (e.name !== 'AbortError' && ctl === hubCtl) hubBox.replaceChildren(h('div', { class: 'pk-h' }, 'Hugging Face Hub'), h('div', { class: 'pk-none' }, String(e.message || e))); }
    }, 280);
  });
  list.append(h('div', { class: 'pk-none' }, 'Reading your library…'));
  try { lib = await rpc('engine.library') || []; } catch (e) { lib = []; toast({ kind: 'err', text: String(e.message || e) }); }
  if (box) { draw(); place(); }
}

// the Menu's model box opens the picker instead of its plain list; ADD MODEL… and FILES… are entries of the picker
export function installPicker() {
  const bar = document.getElementById('bar-model');
  if (!bar || bar.dataset.picker) return;
  bar.dataset.picker = '1';
  const k = compOf('nx-model-chooser');
  const boxOf = t => t.closest(`.nx-bar-ctl[data-cid="${k}"]`);
  const open = e => {
    const b = boxOf(e.target);
    if (!b || e.target.closest('.nx-model-state')) return;
    e.preventDefault(); e.stopImmediatePropagation();
    if (e.type === 'click' || e.type === 'keydown') openPicker(b);
  };
  bar.addEventListener('mousedown', open, true);
  bar.addEventListener('pointerdown', open, true);
  bar.addEventListener('click', open, true);
  bar.addEventListener('keydown', e => { if (['Enter', ' ', 'ArrowDown'].includes(e.key)) open(e); }, true);
}
