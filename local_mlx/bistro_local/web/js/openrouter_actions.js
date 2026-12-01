// Shared OpenRouter model actions. Catalog, Free Models and the model page all use this one selection path.
import { S, set } from './core.js';
import { UI, closePop, toast } from './ui.js';
import { request } from './modules/common.js';

const byElem = id => {
  const key = Object.keys(S.comps || {}).find(k => S.comps[k]?.p?.elem_id === id);
  return key == null ? null : +key;
};
const byLabel = label => {
  const key = Object.keys(S.comps || {}).find(k => S.comps[k]?.p?.label === label);
  return key == null ? null : +key;
};

export async function selectOpenRouterModel(row) {
  const repo = String(row?.load_id || (row?.id ? 'openrouter:' + row.id : '')).trim();
  if (!repo) throw new Error('Choose an OpenRouter model first');
  await request('/api/model/register', { model: repo, kind: 'model', select: true });
  const chooser = byElem('nx-model-chooser');
  if (chooser != null) set(chooser, repo, { fire: true });
  S.hooks?.refreshMenu?.();
  window.dispatchEvent(new Event('bistro:model'));
  return repo;
}

export async function loadOpenRouterModel(row, close) {
  try {
    const repo = await selectOpenRouterModel(row);
    close?.(); closePop();
    if (UI.mod !== 'bistro' && typeof UI.go === 'function') UI.go('bistro');
    if (typeof UI.modelPanel?.load === 'function') await UI.modelPanel.load(repo);
    else document.querySelector('#bar-model button[data-button-role="run"]')?.click();
  } catch (e) {
    toast({ kind: 'err', title: 'Could not load model', text: String(e?.message || e) });
  }
}

export async function useOpenRouterForEmbeddings(row, close) {
  try {
    const repo = await selectOpenRouterModel(row);
    for (const label of ['Embedding Model · Local Path', 'Embedding model']) {
      const id = byLabel(label);
      if (id != null) set(id, repo, { user: true });
    }
    close?.(); closePop();
    if (UI.mod !== 'bistro' && typeof UI.go === 'function') UI.go('bistro');
    toast({ kind: 'ok', title: 'Embedding model selected',
      text: 'Retrieval and Course vector controls now use this OpenRouter model. Apply their settings to save the choice.' });
  } catch (e) {
    toast({ kind: 'err', title: 'Could not select embedding model', text: String(e?.message || e) });
  }
}

export async function useOpenRouterForDecisions(row, close) {
  try {
    const repo = await selectOpenRouterModel(row);
    close?.(); closePop();
    if (typeof UI.go === 'function') UI.go('bistro', 'Guided');
    setTimeout(() => {
      const key = Object.keys(S.comps || {}).find(k => String(S.comps[k]?.p?.label || '').endsWith('Decision Request'));
      const id = key == null ? null : +key;
      if (id == null) return;
      let value = {};
      try { value = JSON.parse(S.val[id] || '{}'); } catch { value = {}; }
      set(id, JSON.stringify({ ...value, model: repo, backend: 'openrouter' }, null, 2), { user: true });
    }, 300);
  } catch (e) {
    toast({ kind: 'err', title: 'Could not select decision model', text: String(e?.message || e) });
  }
}
