// The Menu's model browser, a panel that opens under the Menu box.
// Four scopes: this Mac (loaded and recent, the library, saved quantized copies, the Hugging Face cache), the
// Hugging Face Hub (searched with the Hub's own organisation: task, format, size, sort, and the model tree of
// quantized versions, fine-tunes, adapters and merges), OpenRouter, and remote GPUs.
// Load always runs the model the person picked; a model that may not fit gets a note naming the ways to lighten it.
import { S, h, get, set, prop, api, store } from './core.js';
import { rpc } from './rpc.js';
import { request } from './modules/common.js';
import { bytes } from './dials.js';
import { UI, toast } from './ui.js';
import { openCatalogDialog, openRouterDetail, openRouterPrice, openRouterModalities } from './openrouter_catalog.js';
import { loadOpenRouterModel } from './openrouter_actions.js';
import { openColabStart } from './colab_start.js';
import {
  normalizeLocalItem, normalizeHubItem, normalizeRemoteId, normalizeMachine, itemKey, recentItems,
} from './picker_data.js';

const compOf = eid => {
  const k = Object.keys(S.comps || {}).find(k => prop(+k, 'elem_id') === eid);
  return k == null ? null : +k;
};
const num = n => n == null || Number(n) <= 0 ? '' : n >= 1e9 ? `${(n / 1e9).toFixed(n >= 1e10 ? 0 : 1)}B` : n >= 1e6 ? `${Math.round(n / 1e6)}M` : n >= 1e3 ? `${Math.round(n / 1e3)}K` : String(Math.round(n));
const count = n => !n ? '0' : n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1e3 ? `${(n / 1e3).toFixed(n >= 1e4 ? 0 : 1)}K` : String(n);
const tail = (p, n = 3) => String(p || '').split('/').filter(Boolean).slice(-n).join('/');
const age = iso => {
  const t = Date.parse(iso || '');
  if (!t) return '';
  const d = Math.max(0, (Date.now() - t) / 86400000);
  return d < 1 ? 'today' : d < 2 ? 'yesterday' : d < 45 ? `${Math.round(d)} days ago` : d < 540 ? `${Math.round(d / 30)} months ago` : `${(d / 365).toFixed(1)} years ago`;
};
const used = t => {
  const s = Math.max(0, Date.now() / 1000 - Number(t || 0));
  return !t ? '' : s < 3600 ? 'used just now' : s < 86400 ? `used ${Math.round(s / 3600)} h ago` : `used ${Math.round(s / 86400)} d ago`;
};
const precision = item => {
  if (!item) return '';
  if (item.format === 'Hosted API') return item.format;
  const fmt = { mlx: 'MLX', gguf: 'GGUF', safetensors: 'Safetensors', onnx: 'ONNX' }[String(item.format).toLowerCase()] || (item.format && item.format !== 'unknown' ? item.format : '');
  const saysBits = /^(?:b?f(?:16|32|64)|fp(?:8|16|32)|bf16|int[48]|q\d)/i.test(fmt);
  const bits = !saysBits && item.bits != null && item.bits > 0 ? `${Number.isInteger(item.bits) ? item.bits : item.bits.toFixed(1)}-bit` : '';
  return [fmt, bits].filter(Boolean).join(' · ');
};
const sizeText = item => {
  const b = item.local ? (item.size_on_disk ?? item.download_bytes) : item.download_bytes;
  return b == null || b <= 0 ? '' : `${item.size_estimated ? '≈ ' : ''}${bytes(b)}`;
};
const FIT = {
  ok: ['Fits', 'ok'], tight: ['Tight fit', 'tight'], offload: ['Needs offload', 'offload'],
  unknown: ['Fit unknown', 'unknown'], remote: ['Remote', 'remote'],
};
const fitOf = item => FIT[item?.fits?.status] || FIT.unknown;
const REMOTE_RE = /^(openrouter|openai|anthropic|ollama):.+/i;
const PATH_RE = /^(\/|~\/|\.{1,2}\/)/;
const REPO_RE = /^[\w.-]+\/[\w.-]+$/;
const WEIGHTS_RE = /\.(?:safetensors|gguf|bin|pt|pth)$/i;
// Folders that hold work in progress or test output, never a model a person chose to keep.
const JUNK_RE = /\/\.staging\/|^\/private\/tmp\/|^\/tmp\/|\/scratchpad\/|\/_test\/|\/\.cache\/bistro-/;
const HASHY = /^[0-9a-f]{24,}$/i;

const TASKS = [['text', 'Text', 'text-generation'], ['vision', 'Vision + text', 'image-text-to-text'],
  ['embed', 'Embeddings', 'feature-extraction'], ['speech', 'Speech', 'automatic-speech-recognition'], ['any', 'Any task', '']];
const FORMATS = [['all', 'Any format'], ['mlx', 'MLX'], ['gguf', 'GGUF'], ['safetensors', 'Safetensors']];
const SIZES = [['any', 'Any size', 0, 0], ['s', 'Up to 2B', 0, 2], ['m', '2 – 9B', 2, 9], ['l', '9 – 35B', 9, 35], ['xl', 'Over 35B', 35, 0]];
const SORTS = [['trending_score', 'Trending'], ['downloads', 'Most downloaded'], ['likes', 'Most liked'], ['last_modified', 'Recently updated'], ['created_at', 'Newest']];
const RELS = [['quantized', 'Quantized'], ['finetune', 'Fine-tunes'], ['adapter', 'Adapters'], ['merge', 'Merges']];
const REL_LABEL = { quantized: 'quantized', finetune: 'fine-tune', 'fine-tune': 'fine-tune', adapter: 'adapter', merge: 'merge', base: 'base' };
const MAC_GROUPS = [['all', 'Everything'], ['recent', 'Loaded and recent'], ['local', 'Library'], ['quantized', 'Saved copies'], ['cached', 'Hub cache']];

let box = null, anchor = null, cssReady = false, activeOnKey = null, onResize = null;
let inventoryCache = null;   // the last full inventory, reused when the browser reopens

function ensurePickerCSS() {
  if (cssReady || typeof document === 'undefined') return;
  cssReady = true;
  if (!document.querySelector('link[data-mxp-css]')) document.head.append(h('link', { rel: 'stylesheet', href: '/web/picker.css', 'data-mxp-css': '1' }));
}

function close() {
  if (!box) return;
  if (activeOnKey) document.removeEventListener('keydown', activeOnKey, true);
  if (onResize) window.removeEventListener('resize', onResize);
  activeOnKey = null; onResize = null;
  box.scrim.remove(); box.browser.remove();
  anchor?.setAttribute('aria-expanded', 'false');
  const previous = anchor;
  box = null; anchor = null;
  previous?.focus?.();
}

function openManagerCompute() {
  close();
  const manager = [...document.querySelectorAll('[role="tab"], button')].find(b => /^MANAGER/i.test(b.textContent.trim()));
  manager?.click();
  let tries = 0;
  const timer = setInterval(() => {
    // The Manager's rail shows a glyph per section; its title is in data-tiph.
    const compute = document.querySelector('.nx-rail-i[data-tiph="Compute"]')
      || [...document.querySelectorAll('button')].find(b => b.textContent.trim() === 'Compute');
    if (compute) { clearInterval(timer); compute.click(); compute.scrollIntoView({ block: 'nearest' }); }
    else if (++tries > 40) clearInterval(timer);
  }, 50);
}

function dispatchSelection(id, detail = {}) {
  S.hooks?.refreshMenu?.();
  window.dispatchEvent(new CustomEvent('r5:model-selected', { detail: { id, ...detail } }));
  window.dispatchEvent(new CustomEvent('bistro:model', { detail: { id, ...detail } }));
}

async function chooseItem(item) {
  if (!item) return null;
  if (item.remoteModel) {
    const k = compOf('nx-model-chooser');
    if (k != null) set(k, item.id, { fire: true });
    dispatchSelection(item.id, { remote: true });
    return { entry: { repo: item.id } };
  }
  const target = item.path || item.id;
  const result = await request('/api/model/register', { model: target, kind: 'model', select: true });
  const k = compOf('nx-model-chooser');
  if (k != null) set(k, result.entry?.repo || item.id || target, { fire: true });
  dispatchSelection(result.entry?.repo || item.id || target, { entry: result.entry, facts: result.facts, workspace: result.workspace });
  return result;
}

// The opening paragraphs of a model card, as plain prose: no front matter, headings, tables, images or HTML.
function cardSummary(readme, limit = 700) {
  let text = String(readme || '').replace(/^---[\s\S]*?\n---\s*/, '');
  const paras = [];
  for (const block of text.split(/\n\s*\n/)) {
    const b = block.trim();
    if (!b || /^(#|\||<|!\[|```|>|\[!\[|- \[)/.test(b)) continue;
    const plain = b.replace(/!\[[^\]]*\]\([^)]*\)/g, '').replace(/\[([^\]]+)\]\([^)]*\)/g, '$1')
      .replace(/<[^>]+>/g, '').replace(/[*_`]{1,3}/g, '').replace(/\s+/g, ' ').trim();
    if (plain.length < 40) continue;
    paras.push(plain);
    if (paras.join(' ').length >= limit) break;
  }
  const out = paras.join('\n\n');
  return out.length > limit ? `${out.slice(0, limit).replace(/\s+\S*$/, '')} …` : out;
}

export async function openPicker(at, { focus = true } = {}) {
  if (box) { close(); return; }
  ensurePickerCSS();
  anchor = at; at?.setAttribute('aria-expanded', 'true');

  const state = {
    scope: 'mac', group: 'all', query: '',
    task: 'text', format: 'all', size: 'any', sort: 'trending_score', fitsOnly: false, tree: null,
    hubLoading: false, hubError: '', loading: true, busy: '', visible: 60,
    orPrice: 'all', orKind: '', orSort: 'free', orLoading: false, orError: '', orTotal: 0,
  };
  let local = [], hub = [], machines = [], selected = null, confirmDelete = false;
  let dead = false, hubTicket = 0, detailTicket = 0, searchTimer = 0, renderFrame = 0;
  const trees = new Map();
  let hosted = [], orTicket = 0;
  const orFull = new Map();

  const search = h('input', { class: 'mxp-search', type: 'search', autocomplete: 'off', spellcheck: 'false', 'aria-label': 'Search models', 'data-note': 'frame.picker-search', 'data-tiph': 'Search' });
  const closeBtn = h('button', { type: 'button', class: 'mxp-close', 'aria-label': 'Close the model browser' }, 'Close');
  const scopes = h('nav', { class: 'mxp-scopes', 'aria-label': 'Where to look', 'data-note': 'frame.picker-scopes', 'data-tiph': 'Where to look' });
  const facets = h('div', { class: 'mxp-facets' });
  const status = h('div', { class: 'mxp-status', role: 'status', 'aria-live': 'polite' });
  const list = h('div', { class: 'mxp-list', role: 'listbox', 'aria-label': 'Models', 'data-note': 'frame.picker-keyboard', 'data-tiph': 'Keyboard' });
  const detail = h('aside', { class: 'mxp-detail', 'aria-label': 'Model details', 'data-note': 'frame.picker-detail', 'data-tiph': 'Model details' });
  const browser = h('div', { class: 'mxp-browser', role: 'dialog', 'aria-modal': 'true', 'aria-label': 'Model browser' },
    h('header', { class: 'mxp-head' }, scopes, search, closeBtn),
    facets,
    h('div', { class: 'mxp-body' }, h('section', { class: 'mxp-center' }, status, list), detail));
  const scrim = h('div', { class: 'mxp-scrim' });
  scrim.onclick = close; closeBtn.onclick = close;
  (document.getElementById('layer') || document.body).append(scrim, browser);
  box = { browser, scrim };
  activeOnKey = onKey;
  document.addEventListener('keydown', activeOnKey, true);

  // Sits under the Menu box, as wide as the space allows, never past the window.
  function place() {
    const r = anchor?.getBoundingClientRect?.();
    const rem = parseFloat(getComputedStyle(document.documentElement).fontSize) || 17;
    const width = Math.min(window.innerWidth - 2 * rem, 90 * rem);
    const top = r ? Math.min(r.bottom + 0.4 * rem, window.innerHeight * 0.3) : 4 * rem;
    const left = r ? Math.max(rem, Math.min(r.left, window.innerWidth - width - rem)) : (window.innerWidth - width) / 2;
    Object.assign(browser.style, { top: `${top}px`, left: `${left}px`, width: `${width}px`, height: `${Math.min(window.innerHeight - top - rem, 50 * rem)}px` });
  }
  onResize = place; window.addEventListener('resize', onResize);
  place();

  // ── scopes and facets ───────────────────────────────────────────────────────
  const SCOPES = [['mac', 'This Mac'], ['hub', 'Hugging Face'], ['openrouter', 'OpenRouter'], ['remote', 'Remote GPUs']];
  const scopeButtons = new Map();
  for (const [key, label] of SCOPES) {
    const b = h('button', { type: 'button', class: 'mxp-scope', 'data-scope': key }, h('span', null, label), h('i', { class: 'mxp-n' }));
    b.onclick = () => setScope(key);
    scopes.append(b); scopeButtons.set(key, b);
  }

  function setScope(key) {
    state.scope = key; state.visible = 60;
    // The details pane follows the scope: a local model's card has no place beside the list of GPUs.
    if (key === 'remote' && selected && !selected.machine) { selected = machines[0] || null; renderDetail(selected); }
    if (key === 'hub' && !hub.length && !state.hubLoading) fetchHub();
    if (key === 'openrouter' && !hosted.length && !state.orLoading) fetchOpenRouter();
    renderFacets(); scheduleRender();
    search.placeholder = key === 'mac' ? 'Filter what is on this Mac, or paste a folder path'
      : key === 'hub' ? 'Search the Hugging Face Hub: a family, author or repo id'
        : key === 'openrouter' ? 'Search OpenRouter: a model, its maker, or a provider' : 'Remote machines';
  }

  function chipGroup(label, key, options, note, onPick) {
    const group = h('div', { class: 'mxp-chips', role: 'group', 'aria-label': label, 'data-note': note, 'data-tiph': label }, h('span', { class: 'mxp-chips-l' }, label));
    for (const [value, text] of options) {
      const b = h('button', { type: 'button', class: `mxp-chip${state[key] === value ? ' on' : ''}`, 'aria-pressed': String(state[key] === value) }, text);
      b.onclick = () => { state[key] = value; state.visible = 60; onPick?.(); renderFacets(); scheduleRender(); };
      group.append(b);
    }
    return group;
  }

  function renderFacets() {
    for (const [key, b] of scopeButtons) { b.classList.toggle('on', state.scope === key); b.setAttribute('aria-pressed', String(state.scope === key)); }
    const kids = [];
    if (state.scope === 'mac') {
      kids.push(chipGroup('Show', 'group', MAC_GROUPS, 'frame.picker-mac'));
    } else if (state.scope === 'hub') {
      if (state.tree) {
        const relLabel = RELS.find(([k]) => k === state.tree.rel)?.[1] || state.tree.rel;
        const back = h('button', { type: 'button', class: 'mxp-chip on' }, 'Back to search');
        back.onclick = () => { state.tree = null; fetchHub(); renderFacets(); };
        kids.push(h('div', { class: 'mxp-tree-bar', 'data-note': 'frame.picker-tree', 'data-tiph': 'Model tree' },
          h('span', null, `${relLabel} of `), h('strong', null, state.tree.base), back));
      } else {
        kids.push(chipGroup('Task', 'task', TASKS.map(([k, l]) => [k, l]), 'frame.picker-task', fetchHub));
      }
      kids.push(chipGroup('Format', 'format', FORMATS, 'frame.picker-format', fetchHub));
      kids.push(chipGroup('Size', 'size', SIZES.map(([k, l]) => [k, l]), 'frame.picker-size', fetchHub));
      kids.push(chipGroup('Order', 'sort', SORTS, 'frame.picker-sort', fetchHub));
      const fits = h('button', { type: 'button', class: `mxp-chip toggle${state.fitsOnly ? ' on' : ''}`, 'aria-pressed': String(state.fitsOnly), 'data-note': 'frame.picker-fits', 'data-tiph': 'Fits this Mac' }, 'Fits this Mac');
      fits.onclick = () => { state.fitsOnly = !state.fitsOnly; renderFacets(); scheduleRender(); };
      kids.push(h('div', { class: 'mxp-chips' }, fits));
    } else if (state.scope === 'openrouter') {
      kids.push(chipGroup('Price', 'orPrice', [['all', 'Free and paid'], ['free', 'Free'], ['paid', 'Paid']], 'bistro.openrouter-catalog-filters', fetchOpenRouter));
      kids.push(chipGroup('Kind', 'orKind', [['', 'Any kind'], ['chat', 'Chat'], ['decisions', 'Decisions'], ['embeddings', 'Embeddings'], ['image', 'Image output'], ['audio', 'Audio']], 'bistro.openrouter-catalog-filters', fetchOpenRouter));
      kids.push(chipGroup('Order', 'orSort', [['free', 'Free first'], ['context', 'Longest context'], ['price', 'Lowest price'], ['throughput', 'Fastest'], ['uptime', 'Most reliable'], ['name', 'Name']], 'bistro.openrouter-catalog-filters', fetchOpenRouter));
      const account = h('button', { type: 'button', class: 'mxp-chip toggle', 'data-note': 'frame.picker-openrouter', 'data-tiph': 'Account and routing' }, 'Account, routing and generations');
      account.onclick = () => { close(); openCatalogDialog({}); };
      kids.push(h('div', { class: 'mxp-chips' }, account));
    }
    facets.replaceChildren(...kids);
    facets.hidden = !kids.length;
  }

  // ── lists ───────────────────────────────────────────────────────────────────
  function scheduleRender() {
    if (renderFrame) return;
    renderFrame = requestAnimationFrame(() => { renderFrame = 0; renderList(); });
  }

  function macItems() {
    const q = state.query.trim().toLowerCase();
    const match = item => !q || [item.name, item.id, item.path, item.family, item.format].filter(Boolean).join(' ').toLowerCase().includes(q);
    const recent = recentItems(local).filter(match);
    const groups = [];
    const add = (key, title, items) => { if (items.length) groups.push({ key, title, items }); };
    if (PATH_RE.test(state.query.trim())) add('path', 'Folder on this Mac', [normalizeLocalItem({ id: state.query.trim(), path: state.query.trim(), name: tail(state.query.trim(), 1), source: 'imported' })]);
    if (state.group === 'all' || state.group === 'recent') add('recent', 'Loaded and recent', recent);
    const shown = new Set(state.group === 'all' ? recent.map(itemKey) : []);
    const rest = key => local.filter(x => x.sourceGroup === key && match(x) && !shown.has(itemKey(x))).sort((a, b) => a.name.localeCompare(b.name));
    if (state.group === 'all' || state.group === 'local') add('local', 'Library', rest('local'));
    if (state.group === 'all' || state.group === 'quantized') add('quantized', 'Saved quantized copies', rest('quantized'));
    if (state.group === 'all' || state.group === 'cached') add('cached', 'Hugging Face cache', rest('cached'));
    return groups;
  }

  function hubItems() {
    const items = state.fitsOnly ? hub.filter(x => ['ok', 'tight'].includes(x.fits?.status)) : hub;
    if (REMOTE_RE.test(state.query.trim())) return [{ key: 'remote-id', title: 'Remote model id', items: [normalizeRemoteId(state.query.trim())] }];
    return items.length ? [{ key: 'hub', title: state.tree ? 'Hub model tree' : state.query.trim() ? 'Search results' : `${SORTS.find(([k]) => k === state.sort)?.[1]} on the Hub`, items }] : [];
  }

  // An OpenRouter catalog row as a browser item: chosen, it runs in the same chat, tools and modules as a local model.
  function hostedItem(row) {
    return { key: `openrouter:${row.id}`, id: `openrouter:${row.id}`, name: row.name || row.id, author: row.id.split('/')[0],
      sourceGroup: 'openrouter', sourceLabel: 'OpenRouter', remoteModel: true, or: row, context: row.context_length };
  }

  function hostedRow(item, selectedKey) {
    const r = item.or;
    const kinds = [r.can_decide ? 'decisions' : '', r.can_embed ? 'embeddings' : '', r.is_vlm ? 'vision' : '', r.has_image_output ? 'image out' : '', r.has_audio_input ? 'audio' : ''].filter(Boolean);
    const key = itemKey(item);
    const row = h('button', { type: 'button', class: `mxp-row${key === selectedKey ? ' on' : ''}`, role: 'option', 'data-key': key,
      'aria-selected': String(key === selectedKey), tabindex: key === selectedKey ? '0' : '-1' },
      h('span', { class: 'mxp-row-name' }, h('b', null, item.name.replace(/^[^:]+:\s*/, '')), h('span', { class: 'mxp-author' }, item.author)),
      h('span', { class: 'mxp-row-tags' }, h('span', { class: `mxp-tag ${r.free ? 'fit ok' : ''}` }, r.free ? 'Free' : 'Paid'),
        ...kinds.slice(0, 2).map(k => h('span', { class: 'mxp-tag rel' }, k))),
      h('span', { class: 'mxp-row-facts' }, [r.context_length ? `${num(r.context_length)} context` : '', r.free ? '' : openRouterPrice(r)].filter(Boolean).join(' · ')),
      h('span', { class: 'mxp-row-extra' }, [openRouterModalities(r), (r.providers || []).slice(0, 3).join(', ')].filter(x => x && x !== '—').join(' · ')));
    row.onclick = () => selectItem(item);
    row.ondblclick = () => loadItem(item);
    return row;
  }

  function rowNode(item, selectedKey) {
    if (item.or) return hostedRow(item, selectedKey);
    const [fitText, fitClass] = fitOf(item);
    const facts = item.machine
      ? [item.family, item.parameters != null ? `${item.parameters} vCPU` : '', item.format, item.memory_bytes != null ? `${bytes(item.memory_bytes)} memory` : '']
      : [num(item.parameters) && `${num(item.parameters)} params`, precision(item), sizeText(item), item.context ? `${num(item.context)} context` : ''];
    const extra = item.local
      ? [item.loaded ? 'loaded now' : used(item.last_used), item.sourceGroup === 'cached' ? 'Hub cache' : tail(item.location || item.path, 2)]
      : item.sourceGroup === 'hub' ? [item.downloads ? `${count(item.downloads)} downloads` : '', item.likes ? `${count(item.likes)} likes` : '', item.updated ? `updated ${age(item.updated)}` : ''] : [];
    const key = itemKey(item);
    const row = h('button', {
      type: 'button', class: `mxp-row${key === selectedKey ? ' on' : ''}`, role: 'option', 'data-key': key,
      'aria-selected': String(key === selectedKey), tabindex: key === selectedKey ? '0' : '-1',
    },
      h('span', { class: 'mxp-row-name' },
        h('b', null, item.name),
        item.author && item.sourceGroup === 'hub' ? h('span', { class: 'mxp-author' }, item.author) : null),
      h('span', { class: 'mxp-row-tags' },
        item.loaded ? h('span', { class: 'mxp-tag loaded' }, 'Loaded') : null,
        item.relation && REL_LABEL[item.relation] && item.relation !== 'base' ? h('span', { class: 'mxp-tag rel' }, REL_LABEL[item.relation]) : null,
        item.gated ? h('span', { class: 'mxp-tag' }, 'gated') : null,
        item.machine || item.remoteModel || !item.fits?.status || item.fits.status === 'unknown' ? null : h('span', { class: `mxp-tag fit ${fitClass}`, title: item.fits?.basis || '' }, fitText)),
      h('span', { class: 'mxp-row-facts' }, facts.filter(Boolean).join(' · ')),
      h('span', { class: 'mxp-row-extra' }, extra.filter(Boolean).join(' · ')));
    row.onclick = () => selectItem(item);
    row.ondblclick = () => loadItem(item);
    return row;
  }

  function renderList() {
    if (dead) return;
    const macCount = local.length;
    scopeButtons.get('mac').querySelector('.mxp-n').textContent = macCount ? String(macCount) : '';
    scopeButtons.get('hub').querySelector('.mxp-n').textContent = state.hubLoading ? '…' : hub.length ? String(hub.length) : '';
    scopeButtons.get('remote').querySelector('.mxp-n').textContent = machines.length ? String(machines.length) : '';
    const kids = [];
    const selectedKey = selected ? itemKey(selected) : '';
    let statusText = '';
    scopeButtons.get('openrouter').querySelector('.mxp-n').textContent = state.orLoading ? '…' : hosted.length ? String(state.orTotal || hosted.length) : '';
    if (state.scope === 'mac' || state.scope === 'hub' || state.scope === 'openrouter') {
      const groups = state.scope === 'mac' ? macItems() : state.scope === 'hub' ? hubItems()
        : hosted.length ? [{ key: 'openrouter', title: state.query.trim() ? 'Search results' : 'Hosted models', items: hosted.map(hostedItem) }] : [];
      let left = state.visible, total = 0;
      for (const g of groups) {
        total += g.items.length;
        if (left <= 0) continue;
        kids.push(h('div', { class: 'mxp-group' }, h('span', null, g.title), h('i', null, String(g.items.length))));
        const rows = g.items.slice(0, left);
        kids.push(...rows.map(item => rowNode(item, selectedKey)));
        left -= rows.length;
      }
      if (total > state.visible) {
        const more = h('button', { type: 'button', class: 'mxp-more' }, `Show ${Math.min(60, total - state.visible)} more`);
        more.onclick = () => { state.visible += 60; renderList(); };
        kids.push(more);
      }
      if (state.scope === 'mac') {
        if (!total && !state.loading) kids.push(h('div', { class: 'mxp-empty' },
          state.query.trim() ? 'Nothing on this Mac matches. ' : 'No models on this Mac yet. ',
          h('button', { type: 'button', class: 'mxp-link', onclick: () => { setScope('hub'); fetchHub(); } }, state.query.trim() ? `Search the Hub for “${state.query.trim()}”` : 'Browse the Hugging Face Hub')));
        else if (state.query.trim() && !PATH_RE.test(state.query.trim())) kids.push(h('button', { type: 'button', class: 'mxp-link wide', onclick: () => { setScope('hub'); fetchHub(); } }, `Search the Hub for “${state.query.trim()}”`));
        statusText = state.loading ? 'Reading this Mac’s library…' : `${total} on this Mac`;
      } else if (state.scope === 'openrouter') {
        if (state.orLoading && !hosted.length) kids.push(h('div', { class: 'mxp-empty' }, 'Reading the OpenRouter catalog…'));
        else if (state.orError && !hosted.length) kids.push(h('div', { class: 'mxp-empty error' }, state.orError));
        else if (!total) kids.push(h('div', { class: 'mxp-empty' }, 'No hosted models match. Widen the price or kind.'));
        statusText = state.orLoading ? 'Reading the OpenRouter catalog…' : `${total} of ${state.orCatalog || total} hosted models`;
      } else {
        if (state.hubLoading && !hub.length) kids.push(h('div', { class: 'mxp-empty' }, 'Asking the Hub…'));
        else if (state.hubError && !hub.length) kids.push(h('div', { class: 'mxp-empty error' }, state.hubError));
        else if (!total) kids.push(h('div', { class: 'mxp-empty' }, state.fitsOnly && hub.length ? 'None of these fit this Mac. Turn off “Fits this Mac”, or open a model’s quantized versions.' : 'No Hub models match. Widen the task, format or size.'));
        statusText = state.hubLoading ? 'Asking the Hub…' : `${total} from the Hub`;
      }
    } else {
      kids.push(...machines.map(m => rowNode(m, selectedKey)));
      kids.push(h('div', { class: 'mxp-card', 'data-note': 'frame.picker-remote', 'data-tiph': 'Remote GPUs' },
        h('h3', null, 'Remote GPUs'),
        h('p', null, 'Run what this Mac can’t: a Colab T4 or L4, or another machine you connect. The model then answers in the same chat and trains in the same ATELIER views.'),
        h('div', { class: 'mxp-actions' },
          h('button', { type: 'button', class: 'mxp-btn primary', 'data-note': 'bistro.colab-start', onclick: () => { close(); openColabStart(); } }, 'Run on Colab…'),
          h('button', { type: 'button', class: 'mxp-btn', onclick: openManagerCompute }, 'Open Compute'))));
      statusText = machines.length ? `${machines.length} machines` : 'No machines connected';
    }
    list.replaceChildren(...kids);
    status.textContent = statusText;
  }

  // ── details ─────────────────────────────────────────────────────────────────
  function btn(label, action, { primary = false, disabled = false, note = 'frame.picker-detail-actions' } = {}) {
    const b = h('button', { type: 'button', class: `mxp-btn${primary ? ' primary' : ''}`, disabled: disabled || Boolean(state.busy), 'data-note': note, 'data-tiph': label }, label);
    b.onclick = action;
    return b;
  }
  const kv = (label, value) => value ? h('div', { class: 'mxp-kv' }, h('span', null, label), h('strong', null, value)) : null;

  function treeSection(item) {
    const t = trees.get(item.id);
    const sec = h('section', { class: 'mxp-sec', 'data-note': 'frame.picker-tree', 'data-tiph': 'Model tree' }, h('h3', null, 'Model tree'));
    if (!t) { sec.append(h('p', { class: 'mxp-note' }, 'Reading the Hub’s model tree…')); return sec; }
    if (t.base_model) {
      const base = h('button', { type: 'button', class: 'mxp-link' }, t.base_model);
      base.onclick = () => selectItem(normalizeHubItem({ id: t.base_model, name: t.base_model.split('/').pop(), author: t.base_model.split('/')[0] }));
      sec.append(h('p', { class: 'mxp-note' }, `${REL_LABEL[t.base_relation] ? `A ${REL_LABEL[t.base_relation]} of ` : 'Built on '}`, base));
    }
    const rels = h('div', { class: 'mxp-rels' });
    for (const [rel, label] of RELS) {
      const r = t.relations?.[rel];
      if (!r?.count) continue;
      const b = h('button', { type: 'button', class: 'mxp-rel' }, h('span', null, label), h('b', null, `${r.count}${r.more ? '+' : ''}`));
      b.onclick = () => { state.scope = 'hub'; state.tree = { base: item.id, rel }; state.query = ''; search.value = ''; renderFacets(); fetchHub(); };
      rels.append(b);
    }
    if (rels.childElementCount) sec.append(rels);
    else if (!t.base_model) sec.append(h('p', { class: 'mxp-note' }, 'No quantized versions, fine-tunes, adapters or merges are linked to this repository on the Hub.'));
    // Ready-made versions of the same family that run here: MLX for this Mac first, then GGUF for llama.cpp.
    const own = list => { const mine = (list || []).filter(x => x.same_model); return mine.length >= 2 ? mine : list || []; };
    const ready = [...own(t.mlx).slice(0, 5), ...own(t.gguf).slice(0, 2)];
    if (ready.length && !item.local) {
      sec.append(h('div', { class: 'mxp-ready', 'data-note': 'frame.picker-variants', 'data-tiph': 'Ready to run here' },
        h('span', null, t.family_root && t.family_root !== item.id ? `Other ready-made builds of ${t.family_root}` : 'Ready to run here'),
        ...ready.map(x => variantLink(x, t))));
    }
    return sec;
  }

  // A tree entry (a ready-made MLX or GGUF build) as a link that selects it, labelled with what decides the choice.
  function variantLink(x, t) {
    const est = x.estimated_bytes;
    const label = [x.format === 'gguf' ? 'GGUF' : 'MLX', x.bits ? `${x.bits}-bit` : '', est ? `≈ ${bytes(est)}` : ''].filter(Boolean).join(' · ');
    const b = h('button', { type: 'button', class: 'mxp-link mxp-variant' }, h('span', null, x.id), h('small', null, label));
    b.onclick = () => selectItem(normalizeHubItem({ id: x.id, name: x.id.split('/').pop(), author: x.id.split('/')[0], library: x.library,
      tags: x.tags, downloads: x.downloads, relation: 'quantized', format: x.format, estimated_bytes: est, fits: x.fits,
      parameters: t?.parameters || 0, quantization: x.bits ? { bits: x.bits, scheme: x.format } : null }));
    return b;
  }

  // A note, never a gate: Load always runs the model the person picked. When the weights may not fit in memory
  // as stored, the note names the ways the app can make them lighter, and the person decides.
  function fitNote(item) {
    const status = item.fits?.status;
    if (!status || status === 'ok' || status === 'unknown') return null;
    const [fitText] = fitOf(item);
    const t = trees.get(item.id);
    const ways = [
      'quantize as it loads (MLX 4, 6 or 8-bit, NF4, HQQ and more, in Set up)',
      'keep some blocks resident and stream the rest from the SSD (Resident blocks)',
      'for mixture-of-experts models, keep only the busiest experts in memory (Expert slots)',
      'prune the blocks, weights or experts that matter least, and heal (ATHANOR · Prune)',
    ];
    if ((t?.mlx || []).length || (t?.gguf || []).length) ways.push('or pick a ready-made build under Ready to run here');
    return h('div', { class: 'mxp-fitnote', 'data-note': 'frame.picker-fit', 'data-tiph': 'Fit' },
      h('p', null, `${fitText}: ${item.fits?.basis || 'it may not fit in memory as stored.'} Load runs it as chosen. Ways to make it lighter: ${ways.slice(0, -1).join('; ')}; ${ways.at(-1)}.`),
      h('button', { type: 'button', class: 'mxp-btn', 'data-note': 'frame.picker-fit', 'data-tiph': 'Prune',
        onclick: () => { store('athanor.prune-model', item.id); UI.openSection('athanor', 'prune'); } }, 'Prune it in ATHANOR'));
  }

  function renderDetail(item) {
    if (dead) return;
    if (!item) { detail.replaceChildren(h('div', { class: 'mxp-empty' }, 'Choose a model to see what it is, how it fits this Mac, and the versions available.')); return; }
    confirmDelete = confirmDelete && itemKey(item) === itemKey(selected);
    const [fitText, fitClass] = fitOf(item);
    const head = h('div', { class: 'mxp-dhead' },
      h('h2', null, item.name),
      h('div', { class: 'mxp-id' }, item.local ? tail(item.path, 4) : item.id),
      h('div', { class: 'mxp-row-tags' }, h('span', { class: 'mxp-tag' }, item.sourceLabel || ''),
        item.machine || item.remoteModel || !item.fits?.status || item.fits.status === 'unknown' ? null : h('span', { class: `mxp-tag fit ${fitClass}`, title: item.fits?.basis || '' }, fitText),
        item.loaded ? h('span', { class: 'mxp-tag loaded' }, 'Loaded') : null));
    if (item.or) { detail.replaceChildren(openRouterDetail(orFull.get(item.or.id) || item.or, close)); return; }
    if (item.machine) {
      const runHere = item.offer && item.provider === 'colab' && !item.notebook_only
        ? btn('Run a model here…', () => { close(); openColabStart({ target: item.id }); }, { primary: true, note: 'bistro.colab-start' }) : null;
      detail.replaceChildren(head, h('div', { class: 'mxp-actions' }, runHere, btn('Open Compute', openManagerCompute, { primary: !runHere, note: 'frame.picker-remote' })),
        h('div', { class: 'mxp-facts' }, kv('Provider', item.family), kv('State', item.state), kv('Accelerator', item.format), kv('Memory', item.memory_bytes != null ? bytes(item.memory_bytes) : '')));
      return;
    }
    const actions = [];
    if (item.remoteModel) {
      actions.push(btn('Use this model', async () => { setBusy('load'); try { await chooseItem(item); close(); } catch (e) { toast({ kind: 'err', text: String(e.message || e) }); } finally { if (box) setBusy(); } }, { primary: true }));
    } else {
      actions.push(btn(state.busy === 'load' ? 'Loading…' : 'Load', () => loadItem(item), { primary: true, note: 'frame.load-model' }));
      actions.push(btn('Set up', () => setupItem(item), { note: 'frame.model' }));
      if (item.local) actions.push(btn(confirmDelete ? 'Confirm: move to Trash' : 'Delete copy', () => deleteItem(item), { disabled: item.loaded, note: 'frame.picker-delete' }));
      if (confirmDelete) actions.push(btn('Keep it', () => { confirmDelete = false; renderDetail(item); }));
      if (!item.local && REPO_RE.test(item.id)) actions.push(btn('Run on Colab…', () => { close(); openColabStart({ model: item.id }); }, { note: 'bistro.colab-start' }));
      if (!item.local && REPO_RE.test(item.id)) actions.push(h('a', { class: 'mxp-btn', href: `https://huggingface.co/${item.id}`, target: '_blank', rel: 'noreferrer' }, 'Hub page'));
    }
    const facts = h('div', { class: 'mxp-facts' },
      kv('Parameters', num(item.parameters)), kv('Weights', precision(item)), kv(item.local ? 'On disk' : 'Download', sizeText(item)),
      kv('Context', item.context ? `${num(item.context)} tokens` : ''), kv('Task', item.task), kv('Runs on', item.runtimeLabel),
      kv('Architecture', item.facts?.architecture || item.config?.architectures?.[0] || ''), kv('License', item.card?.license || ''),
      kv('Updated', item.updated ? age(item.updated) : ''), kv('Downloads', item.downloads ? count(item.downloads) : ''));
    const parts = [head, h('div', { class: 'mxp-actions', 'data-note': 'frame.picker-detail-actions', 'data-tiph': 'Actions' }, ...actions)];
    if (!item.remoteModel) { const note = fitNote(item); if (note) parts.push(note); }
    parts.push(facts);
    const summary = cardSummary(item.readme);
    if (summary) parts.push(h('section', { class: 'mxp-sec' }, h('h3', null, 'From its card'), ...summary.split('\n\n').map(p => h('p', { class: 'mxp-prose' }, p))));
    else if (!item.local && !item.remoteModel && item.inspected) parts.push(h('section', { class: 'mxp-sec' }, h('h3', null, 'From its card'), h('p', { class: 'mxp-note warn' }, 'This repository has no model card: no description, intended use or evaluations.')));
    if (!item.local && !item.remoteModel && REPO_RE.test(item.id)) parts.push(treeSection(item));
    const copies = item.saved_copies || [];
    if (copies.length) parts.push(h('section', { class: 'mxp-sec' }, h('h3', null, `Saved quantized copies · ${copies.length}`),
      ...copies.map(c => {
        const it = local.find(x => x.path === c.path) || normalizeLocalItem({ id: c.path, path: c.path, name: tail(c.path, 1), source: 'imported', size_on_disk: c.size_on_disk });
        const l = h('button', { type: 'button', class: 'mxp-link' }, [c.format, c.bits != null ? `${c.bits}-bit` : '', c.size_on_disk ? bytes(c.size_on_disk) : ''].filter(Boolean).join(' · ') || tail(c.path, 1));
        l.onclick = () => selectItem(it);
        return h('div', { class: 'mxp-copy' }, l);
      })));
    const files = item.files || [];
    if (files.length) parts.push(h('details', { class: 'mxp-sec mxp-files' }, h('summary', null, `Files · ${files.length}`),
      ...files.slice(0, 80).map(f => h('div', { class: 'mxp-file' }, h('span', null, f.name), h('span', null, f.bytes ? bytes(f.bytes) : '')))));
    if (item.error) parts.push(h('p', { class: 'mxp-note error' }, item.error));
    detail.replaceChildren(...parts);
  }

  function setBusy(action = '') { state.busy = action; detail.setAttribute('aria-busy', String(Boolean(action))); renderDetail(selected); }

  function selectItem(item) {
    if (!item) return;
    selected = item; confirmDelete = false;
    renderDetail(item); scheduleRender();
    if (!item.local && !item.remoteModel && !item.machine && REPO_RE.test(item.id)) { inspectHub(item); fetchTree(item); }
    if (item.or && !orFull.has(item.or.id)) {
      api('/api/openrouter/model?id=' + encodeURIComponent(item.or.id)).then(full => {
        if (full && !full.error) orFull.set(item.or.id, full);
        if (!dead && selected?.key === item.key) renderDetail(selected);
      }).catch(() => {});
    }
  }

  async function fetchOpenRouter() {
    const mine = ++orTicket;
    state.orLoading = true; state.orError = ''; scheduleRender();
    const params = new URLSearchParams({ query: state.query.trim(), free: state.orPrice, kind: state.orKind, sort: state.orSort });
    try {
      const data = await api('/api/openrouter/catalog?' + params.toString());
      if (dead || mine !== orTicket) return;
      if (data.error) throw Error(data.error);
      hosted = data.models || []; state.orTotal = data.total || hosted.length; state.orCatalog = data.catalog_total || 0;
    } catch (e) {
      if (dead || mine !== orTicket) return;
      hosted = []; state.orError = `The OpenRouter catalog could not be read: ${String(e.message || e)}`;
    } finally {
      if (!dead && mine === orTicket) { state.orLoading = false; scheduleRender(); }
    }
  }

  async function inspectHub(item) {
    const mine = ++detailTicket;
    try {
      const data = await request('/api/hub/inspect', { id: item.id, kind: 'model' });
      if (dead || mine !== detailTicket || itemKey(selected) !== itemKey(item)) return;
      const facts = data.facts || {};
      const merged = normalizeHubItem({
        ...item, ...data, inspected: true, facts,
        size_bytes: (data.files || []).reduce((n, f) => n + (f.bytes || 0), 0) || item.download_bytes,
        context: facts.context_length ?? item.context, parameters: facts.parameters ?? item.parameters,
        fits: facts.fits ?? item.fits, format: item.format === 'mlx' ? 'mlx' : facts.format || item.format, quantization: facts.quantization || item.quantization,
      });
      selected = merged;
      const at = hub.findIndex(x => x.id === item.id);
      if (at >= 0) hub[at] = merged;
      renderDetail(merged); scheduleRender();
    } catch { /* the search row's metadata still describes the model */ }
  }

  async function fetchTree(item) {
    if (trees.has(item.id)) return;
    try {
      const t = await request('/api/hub/tree', { id: item.id });
      trees.set(item.id, t);
      if (!dead && selected?.id === item.id) renderDetail(selected);
    } catch { trees.set(item.id, { relations: {} }); }
  }

  // ── actions ─────────────────────────────────────────────────────────────────
  async function loadItem(item) {
    if (!item || state.busy) return;
    if (item.or) { await loadOpenRouterModel(orFull.get(item.or.id) || item.or, close); return; }
    setBusy('load');
    try {
      await chooseItem(item);
      close();
      await UI.modelPanel.load();
    } catch (e) { toast({ kind: 'err', text: String(e.message || e) }); }
    finally { if (box) setBusy(); }
  }

  async function setupItem(item) {
    if (!item || state.busy) return;
    setBusy('setup');
    try {
      await chooseItem(item);
      close();
      UI.modelPanel.toggle(true);
    } catch (e) { toast({ kind: 'err', text: String(e.message || e) }); }
    finally { if (box) setBusy(); }
  }

  async function deleteItem(item) {
    if (!item?.local || state.busy) return;
    if (!confirmDelete) { confirmDelete = true; renderDetail(item); return; }
    setBusy('delete');
    try {
      await request('/api/library/delete', { path: item.delete_path || item.path, trash: true });
      toast({ kind: 'ok', text: `Moved ${item.name} to the Trash.` });
      selected = null; confirmDelete = false;
      await refreshLocal();
    } catch (e) { toast({ kind: 'err', text: String(e.message || e) }); }
    finally { if (box) setBusy(); scheduleRender(); }
  }

  // ── data ────────────────────────────────────────────────────────────────────
  function mergeLocal(libraryRows, inventoryRows) {
    const engine = (libraryRows || []).filter(row => !JUNK_RE.test(String(row.path || '')));
    const inventory = (inventoryRows || []).filter(row => row.kind === 'model' && !JUNK_RE.test(String(row.path || '')));
    const byPath = new Map(engine.map(row => [row.path, row]));
    const tinyStub = row => row && row.size_bytes != null && row.size_bytes < (1 << 20) && !row.parameters && !row.stored_precision;
    const usedPaths = new Set();
    const out = [];
    for (const row of inventory) {
      if (row.source === 'legacy-cache') {
        const matches = engine.filter(e => !tinyStub(e) && (e.path === row.fact_path || e.path.startsWith(String(row.path) + '/')));
        if (matches.length) {
          for (const m of matches) { if (usedPaths.has(m.path)) continue; usedPaths.add(m.path); out.push(normalizeLocalItem(m.path === row.fact_path ? row : { ...row, facts: {} }, m)); }
          continue;
        }
      }
      const match = byPath.get(row.path);
      if (tinyStub(match)) { usedPaths.add(match.path); continue; }
      if (match) usedPaths.add(match.path);
      const files = row.facts?.files || [];
      if (!match && !row.facts?.weight_bytes && !files.some(f => WEIGHTS_RE.test(f.name))) continue;
      out.push(normalizeLocalItem(row, match));
    }
    for (const row of engine) if (!usedPaths.has(row.path) && !tinyStub(row)) out.push(normalizeLocalItem({ source: row.source, id: row.id, path: row.path, root: row.root, last_used: row.last_used }, row));
    return out.filter(item => !HASHY.test(item.name));
  }

  // The engine's list is quick; the full inventory walks the Hub cache and the library drive, which can take
  // seconds on a USB disk. Show what is known at once, merge the inventory when it lands, and keep it for the
  // next opening.
  async function refreshLocal() {
    const inventoryJob = request('/api/library').then(inv => { inventoryCache = inv.items || []; return inventoryCache; });
    const libraryRows = await rpc('engine.library').catch(() => []);
    if (dead) return;
    local = mergeLocal(libraryRows, inventoryCache || []);
    state.loading = !inventoryCache; scheduleRender();
    const inventory = await inventoryJob.catch(() => inventoryCache || []);
    if (dead) return;
    local = mergeLocal(libraryRows, inventory);
    state.loading = false;
    if (selected?.local && !local.some(item => itemKey(item) === itemKey(selected))) selected = null;
    scheduleRender();
  }

  async function fetchHub() {
    const mine = ++hubTicket;
    state.hubLoading = true; state.hubError = '';
    scheduleRender();
    const [, , min, max] = SIZES.find(([k]) => k === state.size) || SIZES[0];
    const query = REMOTE_RE.test(state.query.trim()) || PATH_RE.test(state.query.trim()) ? '' : state.query.trim();
    const body = {
      query, limit: 60, sort: state.sort, include_local: false, format: state.format,
      min_parameters_b: min, max_parameters_b: max,
      task: state.tree ? '' : TASKS.find(([k]) => k === state.task)?.[2] || '',
      base_model: state.tree?.base || '', relation: state.tree?.rel || '',
    };
    try {
      const data = await request('/api/hub/search', body);
      if (dead || mine !== hubTicket) return;
      hub = (data.items || []).map(normalizeHubItem);
    } catch (e) {
      if (dead || mine !== hubTicket) return;
      hub = []; state.hubError = `The Hub search failed: ${String(e.message || e)}`;
    } finally {
      if (!dead && mine === hubTicket) { state.hubLoading = false; scheduleRender(); }
    }
  }

  search.addEventListener('input', () => {
    state.query = search.value; state.visible = 60;
    const q = state.query.trim();
    if (PATH_RE.test(q) && state.scope !== 'mac') setScope('mac');
    scheduleRender();
    clearTimeout(searchTimer);
    if (state.scope === 'hub' && !REMOTE_RE.test(q) && (q.length >= 2 || !q)) searchTimer = setTimeout(fetchHub, 320);
    if (state.scope === 'openrouter') searchTimer = setTimeout(fetchOpenRouter, 250);
  });
  search.addEventListener('keydown', e => {
    if (e.key === 'Enter' && state.scope === 'mac' && state.query.trim() && !PATH_RE.test(state.query.trim()) && !macItems().length) { e.preventDefault(); setScope('hub'); fetchHub(); }
  });

  async function loadCatalog() {
    request('/api/compute/status', {}).then(compute => {
      if (dead) return;
      // Running machines first, then the GPUs that can be started; released sessions are history, not choices.
      const live = (compute.sessions || []).filter(row => !['stopped', 'release_failed'].includes(row.state));
      const seen = new Set();
      const offers = (compute.offers || []).filter(row => !row.notebook_only && !seen.has(row.id) && seen.add(row.id));
      machines = [...live.map(row => normalizeMachine(row, false)), ...offers.map(row => normalizeMachine(row, true))];
      scheduleRender();
    }).catch(() => { machines = []; });
    await refreshLocal().catch(() => { state.loading = false; });
    if (dead) return;
    if (selected || state.scope !== 'mac' || state.query) return;   // the person has already moved on
    const current = get(compOf('nx-model-chooser'));
    selected = local.find(item => item.loaded) || local.find(item => item.id === current || item.path === current) || recentItems(local)[0] || null;
    if (!local.length) setScope('hub');
    renderDetail(selected); scheduleRender();
  }

  function onKey(e) {
    if (!box) return;
    if (e.key === 'Escape') {
      e.preventDefault(); e.stopPropagation();
      if (document.activeElement === search && search.value) { search.value = ''; state.query = ''; if (state.scope === 'hub') fetchHub(); scheduleRender(); }
      else close();
      return;
    }
    if (e.key === '/' && !/^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName)) { e.preventDefault(); search.focus(); return; }
    if (e.key === 'Tab') {
      const focusable = [...box.browser.querySelectorAll('button:not(:disabled), input, a[href], summary')].filter(el => el.offsetParent !== null);
      const first = focusable[0], last = focusable.at(-1);
      if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last?.focus(); }
      else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first?.focus(); }
      return;
    }
    const rows = [...list.querySelectorAll('.mxp-row')];
    if (!rows.length) return;
    const index = rows.indexOf(document.activeElement);
    // A click re-renders the list, so the clicked row's button is replaced and focus falls to the page; arrows
    // then step from the selected row. Other text fields keep their own arrow keys.
    const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement?.tagName || '') && document.activeElement !== search;
    const from = index >= 0 ? index : rows.findIndex(row => row.classList.contains('on'));
    if (['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(e.key) && !typing && (index >= 0 || document.activeElement === search || !box.browser.contains(document.activeElement) || document.activeElement === list)) {
      e.preventDefault();
      const next = e.key === 'ArrowDown' ? (from < 0 ? 0 : Math.min(rows.length - 1, from + 1)) : e.key === 'ArrowUp' ? Math.max(0, from - 1) : e.key === 'Home' ? 0 : rows.length - 1;
      rows.forEach((row, i) => { row.tabIndex = i === next ? 0 : -1; });
      rows[next].focus();
      rows[next].click();
      return;
    }
    if (e.key === 'Enter' && index >= 0) {
      e.preventDefault();
      if (selected && (e.metaKey || e.ctrlKey)) loadItem(selected);
    }
  }

  setScope('mac');
  renderDetail(null);
  loadCatalog();
  if (focus) setTimeout(() => search.focus(), 0);
  return {
    close,
    get state() { return { ...state, local: local.length, hub: hub.length, machines: machines.length, selected: selected ? itemKey(selected) : null }; },
  };
}

// The Menu's model box opens the browser instead of its plain list.
export function installPicker() {
  const bar = document.getElementById('bar-model');
  if (!bar || bar.dataset.picker) return;
  bar.dataset.picker = '1';
  const k = compOf('nx-model-chooser');
  const boxOf = target => target.closest(`.nx-bar-ctl[data-cid="${k}"]`);
  const open = e => {
    const control = boxOf(e.target);
    if (!control || e.target.closest('.nx-model-state')) return;
    e.preventDefault(); e.stopImmediatePropagation();
    if (e.type === 'click' || e.type === 'keydown') openPicker(control);
  };
  bar.addEventListener('mousedown', open, true);
  bar.addEventListener('pointerdown', open, true);
  bar.addEventListener('click', open, true);
  bar.addEventListener('keydown', e => { if (['Enter', ' ', 'ArrowDown'].includes(e.key)) open(e); }, true);
}
