// P5 real-file inventory and Hub metadata search share a single view of local/remote models.
import { S, h, set, prop, run } from '../core.js';
import { pickPaths } from '../native.js';
import { openDialog, popover, closePop, toast } from '../ui.js';
import { bytes, count, request, error, table, select, field } from './common.js';
const FILTER_NOTES = {
  format: 'MLX, GGUF and safetensors describe checkpoint layouts. Choosing one does not convert the result.',
  task: 'Select the model task: text, vision, speech or embeddings. Repositories with another task are excluded.',
  kind: 'Models and datasets use separate Hub catalogs. Dataset registration adds a library bookmark.',
  sort: 'Downloads favors established repositories; Trending and Updated help find recent work.',
  max_parameters_b: 'The ceiling is in billions of parameters. Unknown counts may be excluded; name-derived estimates are marked by the service.',
  max_download_gb: 'The ceiling is in GiB of checkpoint downloads. This is disk transfer size, not peak memory during inference or training.',
  author: 'Use a Hub account or organization name.', quantization: 'Match a quantization tag or name. Registration later resolves authoritative checkpoint headers.',
  family: 'Filter an architecture family.', library: 'Filter the publishing library, such as transformers or mlx.',
  languages: 'Filter language tags from repository metadata.', base_model: 'Show checkpoints related to this exact base-model repository.',
  relation: 'Select a relation recorded in Hub metadata, such as an adapter or fine-tune.', tags: 'Match Hub metadata tags.',
};
const fitLabel = f => ({ ok: 'Fits · estimate', offload: 'Needs streaming · estimate', unknown: 'Fit unknown' }[f?.status] || 'Fit unknown');
const quantLabel = q => q ? `${q.scheme}${q.bits != null ? ` · ${q.bits} bit` : ''}${q.basis?.includes('estimate') ? ' (estimate)' : ''}` : 'Not reported';
async function register(repo, kind = 'model') {
  if (kind === 'dataset') {
    const dep = S.schema.deps.find(d => d.n === 'bookmark_result');
    if (!dep) throw Error('Dataset registration is unavailable in this layout');
    set(dep.in[0], repo, { fire: false }); set(dep.in[1], 'dataset', { fire: false });
    await run(dep); S.hooks.refreshMenu?.(); toast({ kind: 'ok', text: `Dataset added to the library · ${repo}` }); return;
  }
  const r = await request('/api/model/register', { model: repo, kind, select: kind !== 'dataset' });
  const key = Object.keys(S.comps).find(k => prop(+k, 'elem_id') === 'nx-model-chooser');
  if (key != null && kind !== 'dataset') set(+key, repo, { fire: false });
  S.hooks.refreshMenu?.(); toast({ kind: 'ok', text: `Added ${r.entry.name || repo} · no weights loaded` });
}

export function findDialog(body, sc, dlg) {
  dlg.style.setProperty('--dw', '78rem'); dlg.classList.add('p7-find-dialog');
  let local = [], remote = [], dead = false, ticket = 0;
  sc.add(() => { dead = true; ticket++; });
  const filters = { format: 'all', task: 'text-generation', sort: 'downloads', limit: 30, kind: 'model' };
  const input = h('input', { class: 'in', placeholder: 'Search the Hub, or enter a local folder / file', 'aria-label': 'Find a model', 'data-tipmd': '**Find a model** searches repository metadata without loading weights. Enter a Hub name or a local folder/file path. Filters constrain the Hub search; local library matches appear in the same table. Registering a result reads its configuration and tensor headers to resolve precision and size. Fit is an estimate, not a measured training budget.' });
  const status = h('div', { class: 'p7-basis', role: 'status' });
  const content = h('div', { class: 'p7-content' });
  const redraw = () => {
    if (dead) return;
    const q = input.value.trim().toLowerCase();
    const localRows = local.filter(x => (filters.kind === 'all' || x.kind === filters.kind || filters.kind === 'model' && x.kind === 'adapter') && (!q || [x.path, x.source, x.id].join(' ').toLowerCase().includes(q)) && (filters.format === 'all' || x.format === filters.format));
    const rows = [...localRows.map(x => ({ ...x, local: true })), ...remote];
    content.replaceChildren(table(['Model / path', 'Size', 'Format / precision', 'Downloads', 'Fits this machine', ''], rows.map(x => [
      h('div', { class: 'p7-path' }, h('b', null, x.local ? x.source || x.id : x.id), x.local ? h('span', null, x.path) : null, h('span', null, x.local ? `Local · ${x.kind}` : x.gated ? 'Hub · access required' : 'Hub')),
      h('div', null, bytes(x.size_bytes ?? x.download_bytes), h('div', null, x.parameters ? `${count(x.parameters)} parameters` : 'Parameters unknown')),
      [x.format || 'Unknown', quantLabel(x.quantization)].join(' · '), x.local ? 'Local' : x.downloads == null ? 'Unknown' : x.downloads.toLocaleString(),
      h('span', { 'data-tip': x.facts?.fits?.basis || x.fits?.basis || 'Registration resolves checkpoint metadata without loading weights.' }, fitLabel(x.facts?.fits || x.fits)),
      h('button', { class: 'b sm', onclick: async e => { const b = e.currentTarget; b.disabled = true; try { await register(x.local ? x.path : x.id, x.kind); } catch (e) { error(e); } finally { b.disabled = false; } } }, 'Add'),
    ])));
    if (!rows.length) content.append(h('div', { class: 'p7-empty' }, 'No matches. Search the Hub or choose a local folder or file.'));
  };
  const run = async () => {
    const mine = ++ticket; const query = input.value.trim();
    if (/^(\/|~\/|\.{1,2}\/)/.test(query)) { try { await register(query, filters.kind === 'dataset' ? 'dataset' : 'model'); } catch (e) { error(e); } return; }
    status.textContent = 'Searching metadata…';
    try { const r = await request('/api/hub/search', { query, ...filters }); if (!dead && ticket === mine) { remote = r.items; status.textContent = `${r.items.length} Hub matches · local matches included · size and fit are metadata estimates`; redraw(); } }
    catch (e) { if (!dead && ticket === mine) { status.textContent = e.message; error(e); } }
  };
  input.onkeydown = e => { if (e.key === 'Enter') run(); };
  input.oninput = redraw;
  const chips = h('div', { class: 'p7-row p7-filters' });
  const chip = (name, key, choices) => {
    const b = h('button', { class: 'b sm tog', 'data-role': 'tog', 'data-tipmd': `**${name}** filters the next Hub metadata search. ${FILTER_NOTES[key] || 'Leave this empty to include all matching repositories.'} Press Search to apply it; no weights are downloaded.` });
    const draw = () => { b.textContent = `${name}: ${choices?.find(c => (Array.isArray(c) ? c[1] : c) === filters[key])?.[0] || filters[key] || 'all'}`; b.setAttribute('aria-pressed', String(!!filters[key] && filters[key] !== 'all')); };
    b.onclick = () => {
      const val = choices ? select(choices, filters[key], v => { filters[key] = v; draw(); closePop(); redraw(); }) : h('input', { class: 'in', value: filters[key] || '', 'aria-label': name });
      if (!choices) val.onchange = () => { filters[key] = val.value; draw(); closePop(); };
      popover(b, name, val);
    }; draw(); chips.append(b);
  };
  chip('Format', 'format', [['all', 'all'], ['MLX', 'mlx'], ['GGUF', 'gguf'], ['Safetensors', 'safetensors']]);
  chip('Task', 'task', [['Text', 'text-generation'], ['Vision', 'image-text-to-text'], ['Speech', 'automatic-speech-recognition'], ['Embeddings', 'feature-extraction'], ['All', '']]);
  chip('Kind', 'kind', [['Models', 'model'], ['Datasets', 'dataset']]);
  chip('Sort', 'sort', [['Downloads', 'downloads'], ['Trending', 'trending_score'], ['Updated', 'last_modified'], ['Likes', 'likes']]);
  for (const [name, key] of [['Min parameters (B)', 'min_parameters_b'], ['Max parameters (B)', 'max_parameters_b'], ['Max download (GiB)', 'max_download_gb'], ['Author', 'author'], ['Quantization', 'quantization'], ['Family', 'family'], ['Library', 'library'], ['Languages', 'languages'], ['Base model', 'base_model'], ['Relation', 'relation'], ['Dataset', 'dataset'], ['Tags', 'tags']]) chip(name, key);
  chip('Results', 'limit', [['10', 10], ['30', 30], ['100', 100]]);
  const pick = async mode => {
    try { const ps = await pickPaths({ mode, multiple: true, message: 'Choose a local model or dataset' }); for (const path of ps) await register(path, filters.kind === 'dataset' ? 'dataset' : 'model'); local = (await request('/api/library')).items; redraw(); } catch (e) { error(e); }
  };
  body.append(h('div', { class: 'p7-row' }, input, h('button', { class: 'b run', onclick: run }, 'Search'), h('button', { class: 'b open', onclick: () => pick('folder') }, 'Folder…'), h('button', { class: 'b open', onclick: () => pick('file') }, 'File…')), chips, status, content);
  request('/api/library').then(r => { local = r.items; redraw(); }, error);
}

export function libraryPanel(host, sc) {
  host.classList.add('p7-fill'); let dead = false; sc.add(() => { dead = true; });
  const content = h('div', { class: 'p7-content' }), status = h('div', { class: 'p7-basis', role: 'status' });
  const keep = select([['After a successful load', 'after_success'], ['Always', 'always'], ['Never', 'never']], 'after_success', async v => {
    try { await request('/api/library/settings', { keep_downloads: v }); status.textContent = 'Download retention saved'; } catch (e) { error(e); }
  }, { 'aria-label': 'Keep downloads' });
  const refresh = async () => {
    try {
      const r = await request('/api/library'); if (dead) return; keep.value = r.keep_downloads;
      const filter = filterBox.value;
      const items = r.items.filter(x => !filter || x.kind === filter);
      content.replaceChildren(table(['Item / path', 'Kind / state', 'Allocated size', 'Format / precision', ''], items.map(x => [
        h('div', { class: 'p7-path' }, h('b', null, x.source || x.id), h('span', null, x.path)), `${x.kind} · ${x.status || ''}`, bytes(x.size_on_disk), `${x.format || 'Unknown'} · ${quantLabel(x.quantization)}`,
        h('div', { class: 'p7-row' }, ['model', 'adapter'].includes(x.kind) ? h('button', { class: 'b sm', onclick: () => register(x.path, x.kind).catch(error) }, 'Use') : null, h('button', { class: 'b sm danger', onclick: () => deleteItem(x) }, 'Trash…')),
      ])));
      if (!items.length) content.append(h('div', { class: 'p7-empty' }, 'No items in this library category.'));
      status.textContent = `${items.length} listed items · allocated bytes · shared file links counted once`;
    } catch (e) { error(e); }
  };
  const deleteItem = item => openDialog('p7-delete', { title: 'Remove library files', build(body, cs, dlg, close) {
    dlg.classList.add('fit'); dlg.style.setProperty('--dw', '48rem');
    const permanent = h('input', { type: 'checkbox' });
    body.append(h('div', { class: 'p7-path' }, item.path), h('p', null, 'The default moves this exact item to Trash. Loaded models and active run files are protected.'), field('Delete permanently instead', permanent, 'Permanent deletion cannot be undone. Trash does not free disk space until it is emptied.'),
      h('div', { class: 'p7-row' }, h('button', { class: 'b quiet', onclick: close }, 'Cancel'), h('button', { class: 'b danger', 'data-confirmed': 'true', onclick: async () => {
        try { const r = await request('/api/library/delete', { path: item.path, trash: !permanent.checked }); close(); toast({ text: r.trashed ? `Moved to Trash · ${r.trash_path}` : `Removed · ${bytes(r.freed_bytes)} freed` }); refresh(); } catch (e) { error(e); }
      } }, 'Remove files')));
  } });
  const filterBox = select([['All items', ''], ['Models', 'model'], ['Datasets', 'dataset'], ['Adapters', 'adapter'], ['Runs', 'run']], '', refresh, { 'aria-label': 'Library category', 'data-tip': 'Filter the real-file inventory by models, datasets, adapters or runs. Delete actions target the exact path in that row.' });
  host.append(h('div', { class: 'p7-row' }, filterBox, field('Keep downloads', keep, 'Choose when downloaded source files become permanent library items. Never keeps them only until the active reader is unloaded.', 'manager.keep-downloads'), h('button', { class: 'b quiet', onclick: refresh }, 'Refresh'), h('button', { class: 'b open', onclick: migrationDialog }, 'Migrate old cache…')), content, status);
  refresh();
}

export function migrationDialog() {
  openDialog('p7-migrate', { title: 'Preview old cache migration', build(body, sc, dlg) {
    dlg.style.setProperty('--dw', '76rem'); let dead = false; sc.add(() => { dead = true; });
    const content = h('div', { class: 'p7-content' }), status = h('div', { class: 'p7-basis', role: 'status' });
    const selected = new Set();
    const render = r => { content.replaceChildren(table(['Migrate', 'Exact source', 'Destinations', 'State'], r.items.map(x => {
      const ck = h('input', { type: 'checkbox', disabled: x.status !== 'planned' || null, 'aria-label': 'Migrate ' + x.source, onchange: () => { if (ck.checked) selected.add(x.source); else selected.delete(x.source); go.disabled = !selected.size; } });
      return [ck, x.source, (x.copies || []).map(c => h('div', { class: 'p7-path' }, c.destination)), `${x.status}${x.error ? ' · ' + x.error : ''}`]; }))); };
    const go = h('button', { class: 'b run', disabled: true, onclick: () => openDialog('p7-migrate-confirm', { title: 'Migrate the selected cache folders', build(b, c, d, close) {
      d.classList.add('fit'); d.style.setProperty('--dw', '50rem');
      const sources = [...selected]; b.append(h('div', { class: 'p7-path' }, sources.map(x => h('p', null, x))), h('p', null, 'The migration verifies every destination before removing a source. Incomplete or conflicting files stay in place.'), h('button', { class: 'b run', onclick: async () => {
        try { const r = await request('/api/library/migrate', { execute: true, sources }); if (!dead) { render(r); status.textContent = 'Migration finished; retained entries show their reason.'; selected.clear(); go.disabled = true; } close(); } catch (e) { error(e); }
      } }, 'Migrate these folders'));
    } }) }, 'Migrate selected folders');
    body.append(content, status, go); status.textContent = 'Reading migration candidates…';
    request('/api/library/migrate', { execute: false }).then(r => { if (!dead) { render(r); status.textContent = r.items.length ? 'Preview only · choose exact sources to migrate' : 'No old cache folders need migration.'; } }, error);
  } });
}
