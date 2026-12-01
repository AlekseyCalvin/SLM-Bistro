// R5 · Find a model: unified Hugging Face Hub and local checkpoint browser.
import { S, h, prop, set, run, esc } from './core.js';
import { UI, openDialog, toast } from './ui.js';
import { md } from './md.js';
import { bytes, count, request, error } from './modules/common.js';
import { openPicker } from './picker.js';

export const SIZE_BUCKETS = [
  { key: 'all', label: 'Any size', min: '', max: '' },
  { key: 'lt0.5', label: '< 0.5B', min: '', max: 0.5 },
  { key: '0.5-2', label: '0.5 – 2B', min: 0.5, max: 2 },
  { key: '2-8', label: '2 – 8B', min: 2, max: 8 },
  { key: '8-20', label: '8 – 20B', min: 8, max: 20 },
  { key: '20+', label: '20B+', min: 20, max: '' },
];

export const TASKS = [
  ['All tasks', ''],
  ['Text generation', 'text-generation'],
  ['Vision-language', 'image-text-to-text'],
  ['Speech recognition', 'automatic-speech-recognition'],
  ['Text-to-speech', 'text-to-speech'],
  ['Embeddings', 'feature-extraction'],
];

export const FORMATS = [
  ['All formats', 'all'],
  ['Safetensors', 'safetensors'],
  ['MLX', 'mlx'],
  ['GGUF', 'gguf'],
  ['ONNX', 'onnx'],
];

export const SORTS = [
  ['Trending', 'trending_score'],
  ['Downloads', 'downloads'],
  ['Likes', 'likes'],
  ['Last updated', 'last_modified'],
];

export function ensureFindCss() {
  if (typeof document === 'undefined') return;
  if (document.querySelector('link[data-r5-css="find"]')) return;
  document.head.append(h('link', { rel: 'stylesheet', href: '/web/find.css', 'data-r5-css': 'find' }));
}

export function fitDisplay(fits) {
  const f = fits || {};
  const status = f.status || 'unknown';
  const cls = status === 'ok' ? 'fit-ok' : status === 'tight' ? 'fit-tight' : status === 'offload' ? 'fit-offload' : 'fit-unknown';
  const mem = f.predicted_bytes != null ? ` (${bytes(f.predicted_bytes)})` : '';
  const text = status === 'ok' ? `Fits this machine${mem}`
    : status === 'tight' ? `Tight fit${mem}`
    : status === 'offload' ? `Needs offload${mem}`
    : 'Fit unknown';
  return { status, cls, text, tip: f.basis || f.reason || 'Metadata estimate before loading weights.' };
}

export function formatShortDate(iso) {
  if (!iso) return 'Unknown';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return String(iso).slice(0, 10);
  return d.toISOString().slice(0, 10);
}

export function quantText(q) {
  if (!q) return 'Unquantized / unknown';
  const scheme = q.scheme || 'quantized';
  return q.bits != null ? `${scheme} (${q.bits}-bit)` : scheme;
}

export function filterLocalItems(items, filters, query) {
  const q = (query || '').trim().toLowerCase();
  const bucket = SIZE_BUCKETS.find(b => b.key === filters.bucket) || SIZE_BUCKETS[0];
  const minP = bucket.min !== '' ? Number(bucket.min) * 1e9 : null;
  const maxP = bucket.max !== '' ? Number(bucket.max) * 1e9 : null;
  const quantQ = (filters.quantization || '').trim().toLowerCase();
  const authorQ = (filters.author || '').trim().toLowerCase();
  const libQ = (filters.library || '').trim().toLowerCase();
  const fmtFilter = filters.format && filters.format !== 'all' ? filters.format : '';

  const filtered = (items || []).filter(item => {
    if (filters.source === 'hub') return false;
    if (q) {
      const hay = [item.id, item.name, item.author, item.path, item.format, item.quantization?.scheme].filter(Boolean).join(' ').toLowerCase();
      if (!hay.includes(q)) return false;
    }
    if (fmtFilter) {
      const fmts = item.formats?.length ? item.formats : [item.format];
      if (!fmts.includes(fmtFilter)) return false;
    }
    if (filters.task && item.task && item.task !== filters.task) return false;
    if (libQ && !(item.library || '').toLowerCase().includes(libQ)) return false;
    if (authorQ && !(item.author || 'local').toLowerCase().includes(authorQ)) return false;
    if (quantQ) {
      const qStr = [item.quantization?.scheme, item.quantization?.bits ? `${item.quantization.bits}bit` : '', item.id].filter(Boolean).join(' ').toLowerCase();
      if (!qStr.includes(quantQ)) return false;
    }
    if (minP != null && item.parameters != null && item.parameters < minP) return false;
    if (maxP != null && item.parameters != null && item.parameters > maxP) return false;
    return true;
  });

  return filtered.sort((a, b) => {
    if (filters.sort === 'last_modified') return String(b.last_modified || '').localeCompare(String(a.last_modified || ''));
    return (a.name || a.id || '').localeCompare(b.name || b.id || '');
  });
}

export function mergeCatalogItems(localItems, hubItems, sourceFilter = 'all') {
  if (sourceFilter === 'local') return [...(localItems || [])];
  if (sourceFilter === 'hub') return [...(hubItems || [])];
  const seen = new Set();
  const out = [];
  for (const item of localItems || []) {
    const key = item.path || item.id;
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(item);
  }
  for (const item of hubItems || []) {
    const key = item.id;
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(item);
  }
  return out;
}

function makeSelect(options, value, onChange, attrs = {}) {
  const s = h('select', { class: 'in', ...attrs });
  for (const opt of options) {
    const [label, val] = Array.isArray(opt) ? opt : [opt, opt];
    s.append(h('option', { value: String(val) }, label));
  }
  s.value = String(value ?? '');
  s.onchange = () => onChange(s.value);
  return s;
}

function domForComp(elemId) {
  const k = Object.keys(S.comps || {}).find(id => prop(+id, 'elem_id') === elemId);
  return k != null ? document.querySelector(`[data-cid="${k}"]`) : null;
}

async function registerModel(targetId, kind = 'model', { load = false, close = null } = {}) {
  const r = await request('/api/model/register', { model: targetId, kind, select: true });
  const chooserKey = Object.keys(S.comps || {}).find(k => prop(+k, 'elem_id') === 'nx-model-chooser');
  if (chooserKey != null) set(+chooserKey, r.entry?.repo || targetId, { fire: true });
  S.hooks?.refreshMenu?.();
  window.dispatchEvent(new CustomEvent('r5:model-selected', { detail: { id: targetId, entry: r.entry, facts: r.facts, workspace: r.workspace } }));
  toast({ kind: 'ok', text: load ? `Added ${r.entry?.name || targetId}; starting load` : `Added ${r.entry?.name || targetId} to workspace` });
  if (load) {
    close?.();
    const loadDep = (S.schema?.deps || []).find(d => d.n === 'on_load_model');
    const loadBtn = domForComp('nx-load-action') || document.querySelector('#bar-model button[data-button-role="run"]');
    if (loadBtn) loadBtn.click();
    else if (loadDep) run(loadDep);
  }
  return r;
}

export function findDialog(body, sc, dlg, close) {
  ensureFindCss();
  dlg.style.setProperty('--dw', '84rem');
  dlg.classList.add('r5-find-dlg');

  let dead = false;
  let ticket = 0;
  let inspectTicket = 0;
  let localRaw = [];
  let hubRaw = [];
  let selectedKey = '';
  let inspected = null;

  sc.add(() => { dead = true; ticket++; inspectTicket++; });

  const state = {
    source: 'all',
    task: 'text-generation',
    format: 'all',
    library: '',
    bucket: 'all',
    quantization: '',
    author: '',
    sort: 'trending_score',
  };

  const root = h('div', { class: 'r5-find' });
  const qInput = h('input', {
    class: 'in r5-q',
    type: 'search',
    placeholder: 'Search Hugging Face Hub or local checkpoints, or paste /path/to/model',
    'aria-label': 'Search models',
  });
  const searchBtn = h('button', { class: 'b run' }, 'Search');
  const folderBtn = h('button', { class: 'b open' }, 'Folder…');
  const fileBtn = h('button', { class: 'b open' }, 'File…');

  const srcGroup = h('div', { class: 'r5-find-src', role: 'group', 'aria-label': 'Source filter' });
  const srcBtns = [['all', 'All sources'], ['hub', 'Hub'], ['local', 'Local']].map(([val, label]) => {
    const b = h('button', { type: 'button', class: val === state.source ? 'on' : '', 'aria-pressed': String(val === state.source) }, label);
    b.onclick = () => {
      state.source = val;
      srcBtns.forEach(x => {
        const on = x.val === val;
        x.btn.classList.toggle('on', on);
        x.btn.setAttribute('aria-pressed', String(on));
      });
      renderList();
    };
    srcGroup.append(b);
    return { val, btn: b };
  });

  const filtersBox = h('div', { class: 'r5-find-filters' });
  const fGroup = (label, ctl) => h('div', { class: 'r5-fgrp' }, h('label', null, label), ctl);

  const taskSel = makeSelect(TASKS, state.task, v => { state.task = v; runSearch(); }, { 'aria-label': 'Task' });
  const fmtSel = makeSelect(FORMATS, state.format, v => { state.format = v; runSearch(); }, { 'aria-label': 'Format' });
  const libIn = h('input', { class: 'in', placeholder: 'transformers, mlx, onnx', 'aria-label': 'Library' });
  const sizeSel = makeSelect(SIZE_BUCKETS.map(b => [b.label, b.key]), state.bucket, v => { state.bucket = v; runSearch(); }, { 'aria-label': 'Parameter size' });
  const quantIn = h('input', { class: 'in', placeholder: '4bit, 8bit, q4, bf16', 'aria-label': 'Quantization filter' });
  const authorIn = h('input', { class: 'in', placeholder: 'Qwen, mlx-community…', 'aria-label': 'Author filter' });
  const sortSel = makeSelect(SORTS, state.sort, v => { state.sort = v; runSearch(); }, { 'aria-label': 'Sort order' });

  libIn.onkeydown = e => { if (e.key === 'Enter') runSearch(); };
  libIn.onchange = () => { state.library = libIn.value.trim(); runSearch(); };
  quantIn.onkeydown = e => { if (e.key === 'Enter') runSearch(); };
  quantIn.onchange = () => { state.quantization = quantIn.value.trim(); runSearch(); };
  authorIn.onkeydown = e => { if (e.key === 'Enter') runSearch(); };
  authorIn.onchange = () => { state.author = authorIn.value.trim(); runSearch(); };

  filtersBox.append(
    fGroup('Task', taskSel),
    fGroup('Format', fmtSel),
    fGroup('Library', libIn),
    fGroup('Parameters', sizeSel),
    fGroup('Quantization', quantIn),
    fGroup('Author', authorIn),
    fGroup('Sort', sortSel),
  );

  const statusLine = h('div', { class: 'r5-find-status', role: 'status' }, h('span', null, 'Loading local catalog and Hub metadata…'));
  const listEl = h('div', { class: 'r5-find-list', role: 'listbox', 'aria-label': 'Models found' });
  const detailEl = h('div', { class: 'r5-find-detail' }, h('div', { class: 'r5-empty' }, 'Select a model from the list to inspect its card, checkpoint files, fit estimate, and add controls.'));

  const setStatus = (text, warn = false) => {
    statusLine.replaceChildren(h('span', { class: warn ? 'r5-find-warn' : '' }, text));
  };

  async function inspectItem(item) {
    const key = item.path || item.id;
    selectedKey = key;
    listEl.querySelectorAll('.r5-card').forEach(c => {
      c.classList.toggle('sel', c.dataset.key === key);
      c.setAttribute('aria-selected', String(c.dataset.key === key));
    });
    const mine = ++inspectTicket;
    detailEl.replaceChildren(h('div', { class: 'r5-empty' }, `Inspecting ${item.id || item.name}…`));
    try {
      const data = await request('/api/hub/inspect', { id: item.path || item.id, kind: item.kind || 'model' });
      if (dead || mine !== inspectTicket) return;
      inspected = { item, data };
      renderDetail(item, data);
    } catch (e) {
      if (dead || mine !== inspectTicket) return;
      renderDetail(item, { id: item.id, readme: '', files: [], facts: item.facts || {}, error: e.message });
    }
  }

  function renderDetail(item, data) {
    const facts = data?.facts || item.facts || {};
    const fit = fitDisplay(facts.fits || item.fits);
    const targetId = item.path || data?.id || item.id;
    const isLocal = item.source === 'local' || data?.source === 'local';
    const sizeBytes = facts.weight_bytes ?? item.size_bytes ?? item.download_bytes;
    const params = facts.params ?? facts.parameters ?? item.parameters;
    const fmts = facts.formats || item.formats || (item.format && item.format !== 'unknown' ? [item.format] : []);

    const head = h('div', { class: 'r5-det-head' },
      h('div', { class: 'r5-card-top' },
        h('span', { class: `r5-badge ${isLocal ? 'loc' : 'hub'}` }, isLocal ? 'LOCAL' : 'HUB'),
        h('span', { class: `r5-badge ${fit.cls}`, 'data-tip': fit.tip }, fit.text),
      ),
      h('div', { class: 'r5-det-id' }, data?.name || item.name || targetId),
      item.path || item.author ? h('div', { class: 'r5-card-path' }, isLocal ? (item.path || targetId) : `${data?.author || item.author || ''} · ${targetId}`) : null,
    );

    const addBtn = h('button', { class: 'b' }, 'Add');
    const addLoadBtn = h('button', { class: 'b run' }, 'Add and load');

    addBtn.onclick = async () => {
      addBtn.disabled = true; addLoadBtn.disabled = true;
      try {
        await registerModel(targetId, item.kind || 'model');
        await refreshLocal();
      } catch (e) { error(e); } finally { addBtn.disabled = false; addLoadBtn.disabled = false; }
    };
    addLoadBtn.onclick = async () => {
      addBtn.disabled = true; addLoadBtn.disabled = true;
      try {
        await registerModel(targetId, item.kind || 'model', { load: true, close });
      } catch (e) { error(e); addBtn.disabled = false; addLoadBtn.disabled = false; }
    };

    const actions = h('div', { class: 'r5-det-actions' }, addBtn, addLoadBtn);
    if (data?.url) {
      actions.append(h('a', { class: 'b quiet', href: data.url, target: '_blank', rel: 'noreferrer' }, 'Hub page'));
    }

    const kv = (k, v) => h('div', { class: 'r5-det-kv' }, h('span', null, k), h('strong', null, v));
    const factsGrid = h('div', { class: 'r5-det-facts' },
      kv('Parameters', count(params)),
      kv('Size on disk', bytes(sizeBytes)),
      kv('Format', fmts.length ? fmts.join(', ') : (facts.format || item.format || 'Unknown')),
      kv('Quantization', quantText(facts.quantization || item.quantization)),
      kv('Predicted load memory', facts.fits?.predicted_bytes != null ? bytes(facts.fits.predicted_bytes) : 'Unknown'),
      kv('Updated', formatShortDate(item.last_modified)),
    );

    const files = data?.files || [];
    const filesBox = h('div', { class: 'r5-files-box' }, h('h3', { class: 'r5-sec-h' }, `Files (${files.length})`));
    if (files.length) {
      const tbl = h('table', { class: 'r5-file-table' },
        h('tbody', null, files.slice(0, 80).map(f => h('tr', null, h('td', null, f.name), h('td', null, bytes(f.bytes))))),
      );
      filesBox.append(tbl);
    } else {
      filesBox.append(h('div', { class: 'r5-card-path' }, data?.error ? `File list unavailable: ${data.error}` : 'No individual file entries reported.'));
    }

    const readmeText = (data?.readme || '').trim();
    const readmeBox = h('div', { class: 'r5-readme' }, h('h3', { class: 'r5-sec-h' }, 'Model card'));
    if (readmeText) {
      const rendered = h('div');
      rendered.innerHTML = md(readmeText.slice(0, 12000), { safe: true });
      readmeBox.append(rendered);
    } else {
      readmeBox.append(h('div', { class: 'r5-card-path' }, 'No README card found for this entry.'));
    }

    detailEl.replaceChildren(head, actions, factsGrid, filesBox, readmeBox);
  }

  function renderList() {
    if (dead) return;
    const loc = filterLocalItems(localRaw, state, qInput.value);
    const hub = state.source === 'local' ? [] : hubRaw;
    const rows = mergeCatalogItems(loc, hub, state.source);

    if (!rows.length) {
      listEl.replaceChildren(h('div', { class: 'r5-empty' }, 'No matching models in local inventory or Hub metadata.'));
      return;
    }

    listEl.replaceChildren(...rows.map(item => {
      const key = item.path || item.id;
      const isLocal = item.source === 'local';
      const fit = fitDisplay(item.fits || item.facts?.fits);
      const fmts = (item.formats?.length ? item.formats : [item.format]).filter(x => x && x !== 'unknown');
      const card = h('button', {
        type: 'button',
        class: 'r5-card' + (key === selectedKey ? ' sel' : ''),
        'data-key': key,
        role: 'option',
        'aria-selected': String(key === selectedKey),
      },
        h('div', { class: 'r5-card-top' },
          h('div', { class: 'r5-card-title' },
            h('span', { class: `r5-badge ${isLocal ? 'loc' : 'hub'}` }, isLocal ? 'LOCAL' : 'HUB'),
            h('span', { class: 'r5-card-name' }, item.name || item.id),
            item.author ? h('span', { class: 'r5-card-author' }, item.author) : null,
            item.gated ? h('span', { class: 'r5-badge qnt' }, 'Access gate') : null,
          ),
          h('span', { class: `r5-badge ${fit.cls}`, 'data-tip': fit.tip }, fit.text),
        ),
        h('div', { class: 'r5-card-meta' },
          h('span', null, item.parameters != null ? `${count(item.parameters)} params` : 'Params unknown'),
          h('span', null, bytes(item.size_bytes ?? item.download_bytes)),
          fmts.map(f => h('span', { class: 'r5-badge fmt' }, f)),
          item.quantization ? h('span', { class: 'r5-badge qnt' }, quantText(item.quantization)) : null,
          !isLocal && item.downloads != null ? h('span', null, `${item.downloads.toLocaleString()} dl`) : null,
          !isLocal && item.likes != null ? h('span', null, `${item.likes.toLocaleString()} likes`) : null,
          h('span', null, `Updated ${formatShortDate(item.last_modified)}`),
        ),
        isLocal && item.path ? h('div', { class: 'r5-card-path' }, item.path) : null,
      );
      card.onclick = () => inspectItem(item);
      return card;
    }));
  }

  async function refreshLocal() {
    try {
      const r = await request('/api/hub/local', {});
      if (dead) return;
      localRaw = r.items || [];
      renderList();
    } catch (e) {
      if (!dead) setStatus(`Local inventory error: ${e.message}`, true);
    }
  }

  async function runSearch() {
    const mine = ++ticket;
    const query = qInput.value.trim();
    if (/^(\/|~\/|\.{1,2}\/)/.test(query)) {
      await inspectItem({ id: query, path: query, name: query.split('/').filter(Boolean).pop() || query, source: 'local', kind: 'model' });
      return;
    }
    state.library = libIn.value.trim();
    state.quantization = quantIn.value.trim();
    state.author = authorIn.value.trim();
    const bucket = SIZE_BUCKETS.find(b => b.key === state.bucket) || SIZE_BUCKETS[0];
    setStatus('Searching local checkpoints and Hugging Face Hub…');
    try {
      const body = {
        query,
        task: state.task,
        format: state.format,
        library: state.library,
        min_parameters_b: bucket.min,
        max_parameters_b: bucket.max,
        quantization: state.quantization,
        author: state.author,
        sort: state.sort,
        limit: 30,
        include_local: true,
      };
      const r = await request('/api/hub/search', body);
      if (dead || mine !== ticket) return;
      hubRaw = r.items || [];
      if (Array.isArray(r.local_items)) localRaw = r.local_items;
      const locCount = filterLocalItems(localRaw, state, query).length;
      setStatus(`${hubRaw.length} Hub results · ${locCount} local checkpoints · fit and sizes come from metadata`);
      renderList();
    } catch (e) {
      if (dead || mine !== ticket) return;
      setStatus(`Hub search unavailable (${e.message}); showing local inventory only`, true);
      hubRaw = [];
      renderList();
    }
  }

  async function pickLocal(mode) {
    try {
      const r = await request('/api/pick', { mode, message: 'Choose a local model folder or file' });
      const path = r.path || (Array.isArray(r.paths) ? r.paths[0] : '');
      if (!path) return;
      await registerModel(path, 'model');
      await refreshLocal();
      const hit = localRaw.find(x => x.path === path || x.id === path);
      if (hit) inspectItem(hit);
    } catch (e) { error(e); }
  }

  qInput.onkeydown = e => { if (e.key === 'Enter') runSearch(); };
  qInput.oninput = () => renderList();
  searchBtn.onclick = runSearch;
  folderBtn.onclick = () => pickLocal('folder');
  fileBtn.onclick = () => pickLocal('file');

  root.append(
    h('div', { class: 'r5-find-bar' }, qInput, srcGroup, searchBtn, folderBtn, fileBtn),
    filtersBox,
    statusLine,
    h('div', { class: 'r5-find-split' }, listEl, detailEl),
  );
  body.replaceChildren(root);

  refreshLocal();
  runSearch();
}

export function openFind() {
  const chooser = domForComp('nx-model-chooser');
  openPicker(chooser || document.getElementById('bar-model'));
}

function upgradeFindButton() {
  const bar = document.getElementById('bar-model');
  if (!bar) return;
  const searchBtn = domForComp('nx-search-action')
    || [...bar.querySelectorAll('button')].find(b => /Add model/i.test(b.textContent) || b.dataset.r5FindUpgraded === '1');
  if (searchBtn && searchBtn.dataset.r5FindUpgraded !== '1') {
    searchBtn.dataset.r5FindUpgraded = '1';
    searchBtn.textContent = 'Browse models…';
    searchBtn.title = 'Browse local, cached, Hub and remote models';
  }
}

let findInstalled = false;
export function installFind() {
  ensureFindCss();
  UI.dialogBuilders = { ...(UI.dialogBuilders || {}), 'nx-discovery-dialog': findDialog };
  upgradeFindButton();
  if (findInstalled || typeof document === 'undefined') return;
  findInstalled = true;
  const bar = document.getElementById('bar-model');
  if (bar && typeof MutationObserver !== 'undefined') {
    new MutationObserver(upgradeFindButton).observe(bar, { childList: true, subtree: true });
  }
}

if (typeof window !== 'undefined' && typeof document !== 'undefined') {
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', installFind, { once: true });
  else installFind();
}
