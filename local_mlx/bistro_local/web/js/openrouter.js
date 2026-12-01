// OpenRouter masthead popover: setup, full catalog/Free Models view, quota and account entry.
import { S, h, get, prop, api } from './core.js';
import { UI, openDialog } from './ui.js';
import { effect, topic } from './rx.js';
import { openCatalogDialog, renderOpenRouterModelActions, ensureOpenRouterCSS } from './openrouter_catalog.js';
import { renderOpenRouterTurnUsage } from './openrouter_turn.js';

const compOf = eid => {
  const k = Object.keys(S.comps || {}).find(id => prop(+id, 'elem_id') === eid);
  return k == null ? null : +k;
};
function readIconValid() {
  const iconsId = compOf('nx-acct');
  const raw = iconsId != null ? String(get(iconsId) || '') : '';
  const m = raw.match(/data-or-valid="([01])"/);
  if (m) return m[1] === '1';
  const btn = document.querySelector('#mast [data-pop="or"]');
  if (btn && btn.dataset.orValid != null) return btn.dataset.orValid === '1';
  return Boolean(btn?.classList.contains('on'));
}

export function openApiFyiDialog() {
  openDialog('nx-or-fyi-dialog', {
    title: 'OpenRouter · API FYI',
    build(body, sc, dlg, close) {
      dlg.style.setProperty('--dw', '44rem'); dlg.classList.add('fit');
      let dead = false; sc.add(() => { dead = true; });
      const content = h('div', { class: 'nx-or-fyi nx-scroll' }, h('div', { class: 'nx-or-cap' }, 'Loading setup steps…'));
      const foot = h('div', { class: 'nx-or-dlg-foot' }, h('span', { class: 'nx-or-cap' }, 'Keys stay on the host and are never returned to this page.'),
        h('button', { type: 'button', class: 'b sm', onclick: close }, 'Close'));
      body.append(content, foot);
      api('/api/openrouter/fyi').then(data => {
        if (dead) return;
        const list = h('ol', { class: 'nx-or-steps' });
        for (const step of data.steps || []) list.append(h('li', { class: 'nx-or-step' },
          h('div', { class: 'nx-or-step-t' }, step.title || ''),
          h('div', { class: 'nx-or-step-b' }, step.body || '',
            step.link_url ? [' ', h('a', { class: 'nx-or-link', href: step.link_url, target: '_blank', rel: 'noopener noreferrer' }, step.link_label || step.link_url)] : null)));
        content.replaceChildren(data.intro ? h('p', { class: 'nx-or-intro' }, data.intro) : null, list,
          data.quota_note ? h('div', { class: 'nx-or-quota' }, data.quota_note,
            data.docs_url ? [' ', h('a', { class: 'nx-or-link', href: data.docs_url, target: '_blank', rel: 'noopener noreferrer' }, 'Limits documentation')] : null) : null);
      }).catch(e => { if (!dead) content.replaceChildren(h('div', { class: 'nx-or-err' }, String(e?.message || e))); });
    },
  });
}

export function openFreeModelsDialog() { openCatalogDialog({ free: true }); }
export function openOpenRouterCatalogDialog() { openCatalogDialog({}); }

function openRouterActive() {
  const eng = topic('engine').value, live = topic('runtime').value;
  const repo = eng?.loaded ? String(eng.repo || '') : String(live?.repo || '');
  const runtime = eng?.loaded ? String(eng.backend || '') : String(live?.runtime || live?.backend || '');
  return repo.startsWith('openrouter:') || /openrouter/i.test(runtime);
}
function quotaLabel(st) {
  if (!st?.valid || st.quota_error || !openRouterActive()) return '';
  if (st.quota_text) return st.quota_text;
  const daily = st.daily || {}, left = st.free_remaining ?? daily.remaining;
  if (left == null || !Number.isFinite(Number(left))) return '';
  const used = st.free_used ?? daily.used, limit = st.free_limit ?? daily.limit;
  const suffix = used != null && limit != null ? ` · ${Number(used).toLocaleString()} / ${Number(limit).toLocaleString()} used` : '';
  return `${Math.max(0, Number(left)).toLocaleString()} free request${Number(left) === 1 ? '' : 's'} left today${suffix}`;
}

export function mountOpenRouterPopover(body, sc) {
  ensureOpenRouterCSS();
  UI.modelPageActions = renderOpenRouterModelActions;
  UI.turnUsage = renderOpenRouterTurnUsage;
  const slot = h('div', { class: 'nx-or-pop-slot' });
  const quota = h('div', { class: 'nx-or-quota', role: 'status', hidden: true });
  let dead = false, status = null;
  sc.add(() => { dead = true; });
  const drawQuota = () => { const text = quotaLabel(status); quota.textContent = text; quota.hidden = !text; };
  const render = valid => {
    if (valid) slot.replaceChildren(h('div', { class: 'nx-or-pop-row' },
      h('button', { type: 'button', class: 'b sm open', onclick: openFreeModelsDialog, 'data-note': 'bistro.openrouter-model-page' }, 'Free Models'),
      h('button', { type: 'button', class: 'b sm open', onclick: openOpenRouterCatalogDialog, 'data-note': 'bistro.openrouter-catalog-filters' }, 'Catalog and account')));
    else slot.replaceChildren(h('div', { class: 'nx-or-cap' }, 'Need an OpenRouter API key? Open the step-by-step guide.'),
      h('div', { class: 'nx-or-pop-row' }, h('button', { type: 'button', class: 'b sm open', onclick: openApiFyiDialog, 'data-note': 'frame.sign-in-with-openrouter' }, 'API FYI')));
  };
  render(readIconValid());
  api('/api/openrouter/status?refresh=1').then(st => {
    if (dead || !st || typeof st.valid !== 'boolean') return;
    status = st; render(st.valid); drawQuota();
  }).catch(() => {});
  sc.add(effect(() => {
    const incoming = topic('openrouter').value; topic('engine').value; topic('runtime').value;
    if (incoming && typeof incoming.valid === 'boolean') status = incoming;
    drawQuota();
  }));
  const iconsId = compOf('nx-acct');
  if (iconsId != null) sc.watch(iconsId, () => render(readIconValid()));
  body.append(slot, quota);
}
