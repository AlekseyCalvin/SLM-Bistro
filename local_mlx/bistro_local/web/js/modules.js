// P7 only: preserve the frame; replace the criticized module contents with views of existing data/handlers.
import { S, h, type, prop, get, set, watch, store } from './core.js';
import { field, control } from './controls.js';
import { UI, NATIVE, toast } from './ui.js';
import { precisionPanel, modelDialog, startPrecision } from './modules/precision.js';
import { findDialog, libraryPanel } from './modules/library.js';
import { hardwarePanel, kernelsPanel, cachePanel } from './modules/manager.js';
import { mountComputeAccount } from './compute.js';
import { mountSkills } from './skills_page.js';
import { mountLibraryRoots } from './storage_panel.js';
function foldersPanel(items) {
  return (host, sc) => {
    host.classList.add('mg-folders');
    const lab = id => prop(id, 'label') || '';
    const root = items.find(id => lab(id) === 'Root Folder');
    const keep = items.find(id => /^Keep Free/.test(lab(id)));
    const save = items.find(id => type(id) === 'button' && /Save Folders/.test(get(id) || ''));
    const kinds = items.filter(id => type(id) === 'textbox' && prop(id, 'visible') !== false && id !== root);
    const top = h('div', { class: 'mg-f-top' });
    for (const id of [root, keep]) { const f = id != null && field(id, sc, { wide: id === root }); if (f) top.append(f); }
    const grid = h('div', { class: 'mg-f-grid' });
    for (const id of kinds) { const f = field(id, sc, { wide: false }); if (f) grid.append(f); }
    // every library root, the home one first: free space, read speed, order, and moving a model between them (NEON4-H11)
    const roots = h('div', { class: 'mg-f-roots' });
    host.append(top, roots, h('div', { class: 'nx-page-t' }, 'Folder for each kind'), grid);
    mountLibraryRoots(roots, sc);
    if (save != null) {
      host.append(h('div', { class: 'at-row' }, control(save, sc, { sm: true })));
      const out = (S.trig.get(`${save}:click`) || [])[0]?.out?.[0];
      if (out != null) sc.watch(out, () => { const t = String(get(out) || '').trim(); if (t) toast({ kind: 'ok', text: t }); });
    }
  };
}

export function installModules() {
  UI.dialogBuilders = { 'nx-discovery-dialog': findDialog, 'nx-model-dialog': modelDialog };
  const bistro = S.schema.modules.find(m => m.key === 'bistro');
  const prompt = bistro.sections.find(s => s.title === 'Prompt');
  const promptItems = prompt.pages.flatMap(p => p.items);
  const templateItems = promptItems.filter(id => /Template|Generation Prompt|Continue Final/i.test(prop(id, 'label') || ''));
  prompt.pages = [{ title: 'System', items: promptItems.filter(id => !templateItems.includes(id)) }, { title: 'Template', items: templateItems }];
  const guided = bistro.sections.find(s => s.title === 'Guided');
  for (const page of guided.pages) page.items = page.items.filter(id => !(type(id) === 'markdown' && /^Uses the loaded model/.test(get(id) || '')));
  const quantize = bistro.sections.find(s => s.title === 'Quantize');
  // Retain conversion controls for the explicit conversion panel; the rail opens the shared composer first.
  NATIVE.bistro = [{ key: prompt.key, title: 'Prompt', replace: 'Prompt', hint: prompt.hint, build(host, sc) {
    host.classList.add('p7-prompt', 'p7-fill');
    const tabs = h('div', { class: 'nx-pager' }), pages = [];
    let current = store('p7.prompt') || 'System';
    for (const p of prompt.pages) {
      const grid = h('div', { class: 'p7-grid p7-prompt-grid' });
      for (const id of p.items) {
        if (['History Turns', 'Template Mode'].includes(prop(id, 'label'))) continue;
        const f = field(id, sc, { wide: !['Limit chat history', 'Previous turns', 'Add Generation Prompt', 'Continue Final Message'].includes(prop(id, 'label')) });
        if (f) grid.append(f);
      }
      const button = h('button', { 'aria-pressed': String(p.title === current), onclick: () => { current = p.title; store('p7.prompt', current); draw(); } }, p.title);
      tabs.append(button); pages.push({ title: p.title, grid, button });
    }
    const draw = () => pages.forEach(p => { p.grid.classList.toggle('off', p.title !== current); p.button.setAttribute('aria-pressed', String(p.title === current)); });
    host.append(tabs, ...pages.map(p => p.grid)); draw();
  } }, { key: quantize.key, title: 'Quantize', replace: 'Quantize', full: true, hint: 'Stored precision, a per-part next-load plan, and checkpoint export', build: precisionPanel }];
  const manager = S.schema.modules.find(m => m.key === 'manager');
  const compute = manager.sections.find(s => s.title === 'Compute');
  const bookmarks = manager.sections.find(s => s.title === 'Library');
  manager.sections.push({ ...bookmarks, title: 'Bookmarks', key: 'p7-bookmarks' });
  const maintenance = { ...compute, key: 'p7-maintenance', title: 'Runtimes', pages: compute.pages.filter(p => !/^Compute$/i.test(p.title)), outputs: compute.outputs };
  // Preserve installation, folders and update tools as named sections, outside the compute decisions.
  const folders = maintenance.pages.filter(p => p.title === 'Folders');
  maintenance.pages = maintenance.pages.filter(p => p.title !== 'Folders');
  // Folders sits beside Storage, on one page (owner, 2026-11-19: no FOLDERS 1–4 tabs, no "fast" folder or budget)
  manager.sections.push(maintenance);
  const si = manager.sections.findIndex(s => s.title === 'Storage');
  manager.sections.splice(si >= 0 ? si + 1 : manager.sections.length, 0, { ...compute, key: 'p7-folders', title: 'Folders', pages: folders, outputs: [] });
  const folderItems = folders.flatMap(p => p.items);
  NATIVE.manager = [...(NATIVE.manager || []),
    { key: 'p7-library', title: 'Library', replace: 'Library', build: libraryPanel },
    { key: 'p7-compute', title: 'Compute', replace: 'Compute', build: mountComputeAccount },
    { key: 'p7-hardware', title: 'Hardware', before: 'Runtimes', build: hardwarePanel },
    { key: 'p7-kernels', title: 'Kernels', before: 'Runtimes', hint: 'macOS Triton build, MLX Metal kernels, Torch MPS bridges, and Hub kernels pin', build: kernelsPanel },
    { key: 'p7-cache', title: 'Cache', replace: 'Cache', build: cachePanel },
    { key: 'p7-skills', title: 'Skills', replace: 'Skills', hint: 'Discover, enable, read, create and run agent skills', build: mountSkills },
    { key: 'p7-folders', title: 'Folders', replace: 'Folders', hint: 'The library folder, the space to keep free on its disk, and where each kind of file goes', build: foldersPanel(folderItems) },
  ];
  const nla = S.schema.modules.find(m => m.key === 'nla');
  nla.sections = nla.sections.flatMap(s => {
    if (s.title === 'Oracle') return s.pages.map((p, i) => ({ ...s, key: i ? 'p7-oracle-' + i : s.key, title: ['Oracle', 'Context', 'Question'][i], pages: [{ ...p, title: '' }], full: true }));
    if (s.title === 'Read') {
      const items = s.pages.flatMap(p => p.items);
      const by = names => items.filter(id => names.includes(prop(id, 'label') || get(id)));
      const compare = by(['Second Text', 'Third Text', 'Comparison Model Repo']);
      const tuning = by(['Explanations K', 'Sampling Temperature', 'Explanation Tokens', 'NLA Seed', 'Check Claims (AR Ablation)']);
      return [{ ...s, pages: [{ title: '', items: items.filter(id => !compare.includes(id) && !tuning.includes(id)) }], full: true },
        { ...s, title: 'Compare texts', key: 'p7-nla-compare', pages: [{ title: '', items: compare }], full: true },
        { ...s, title: 'Read sampling', key: 'p7-nla-sampling', pages: [{ title: '', items: tuning }], full: true }];
    }
    return [{ ...s, full: true }];
  });
  NATIVE.nla = nla.sections.map(s => ({ ...s, replace: s.title, build(host, sc) {
    host.classList.add('p7-nla-fields');
    if (['Rewrite', 'Compare texts'].includes(s.title)) host.classList.add('p7-nla-pair');
    const grid = h('div', { class: 'p7-nla-grid' });
    for (const id of s.pages.flatMap(p => p.items)) {
      const f = field(id, sc, { wide: false }); if (!f) continue;
      if (f.querySelector('textarea.ta')) f.classList.add('p7-text');
      if (/Status/.test(prop(id, 'label') || '')) f.classList.add('p7-status');
      grid.append(f);
    }
    host.append(grid);
    UI.stageOutputs?.('nla', s, sc);
  } }));
  const history = promptItems.find(id => prop(id, 'label') === 'History Turns');
  const limit = promptItems.find(id => prop(id, 'label') === 'Limit chat history');
  const turns = promptItems.find(id => prop(id, 'label') === 'Previous turns');
  const syncHistory = () => { const v = Number(get(history)); set(limit, v >= 0, { fire: false }); if (v >= 0) set(turns, v, { fire: false }); };
  const stopHistory = watch(history, syncHistory); syncHistory();
  const stopPrecision = startPrecision();
  return () => { stopHistory(); stopPrecision(); };
}
