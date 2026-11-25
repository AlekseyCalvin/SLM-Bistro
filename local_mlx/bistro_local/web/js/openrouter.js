// OpenRouter masthead popover actions: API FYI guide and procedurally updated Free Models dialog.
import { S, h, get, set, prop, api } from './core.js';
import { UI, openDialog, closePop, toast } from './ui.js';
import { request } from './modules/common.js';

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

async function loadOpenRouterModel(row, close) {
  const repo = String(row?.load_id || (row?.id ? 'openrouter:' + row.id : '')).trim();
  if (!repo) return;
  try {
    await request('/api/model/register', { model: repo, kind: 'model', select: true });
    const k = compOf('nx-model-chooser');
    if (k != null) set(k, repo, { fire: true });
    S.hooks?.refreshMenu?.();
    window.dispatchEvent(new Event('bistro:model'));
    close?.();
    closePop();
    if (UI.mod !== 'bistro' && typeof UI.go === 'function') UI.go('bistro');
    if (typeof UI.modelPanel?.load === 'function') {
      await UI.modelPanel.load(repo);
    } else {
      const loadBtn = document.querySelector('#bar-model button[data-button-role="run"]');
      loadBtn?.click();
    }
  } catch (e) {
    toast({ kind: 'err', title: 'Could not load model', text: String(e?.message || e) });
  }
}

export function openApiFyiDialog() {
  openDialog('nx-or-fyi-dialog', {
    title: 'OpenRouter · API FYI',
    build(body, sc, dlg, close) {
      dlg.style.setProperty('--dw', '44rem');
      dlg.classList.add('fit');
      let dead = false;
      sc.add(() => { dead = true; });

      const content = h('div', { class: 'nx-or-fyi nx-scroll' },
        h('div', { class: 'nx-or-cap' }, 'Loading setup steps…'));
      const foot = h('div', { class: 'nx-or-dlg-foot' },
        h('span', { class: 'nx-or-cap' }, 'Keys stay on the host and are never returned to this page.'),
        h('button', { type: 'button', class: 'b sm', onclick: close }, 'Close'));
      body.append(content, foot);

      api('/api/openrouter/fyi').then(data => {
        if (dead) return;
        const list = h('ol', { class: 'nx-or-steps' });
        for (const step of data.steps || []) {
          const li = h('li', { class: 'nx-or-step' },
            h('div', { class: 'nx-or-step-t' }, step.title || ''),
            h('div', { class: 'nx-or-step-b' },
              step.body || '',
              step.link_url ? [' ', h('a', {
                class: 'nx-or-link',
                href: step.link_url,
                target: '_blank',
                rel: 'noopener noreferrer',
              }, step.link_label || step.link_url)] : null));
          list.append(li);
        }
        content.replaceChildren(
          data.intro ? h('p', { class: 'nx-or-intro' }, data.intro) : null,
          list,
          data.quota_note ? h('div', { class: 'nx-or-quota' },
            data.quota_note,
            data.docs_url ? [' ', h('a', {
              class: 'nx-or-link',
              href: data.docs_url,
              target: '_blank',
              rel: 'noopener noreferrer',
            }, 'Limits documentation')] : null) : null,
        );
      }).catch(e => {
        if (dead) return;
        content.replaceChildren(h('div', { class: 'nx-or-err' }, String(e?.message || e)));
      });
    },
  });
}

function renderProviders(row) {
  const list = row.providers || [];
  if (!list.length) return h('span', { class: 'nx-or-cap' }, 'Provider varies');
  return h('div', { class: 'nx-or-provs' },
    ...list.map(p => h('span', { class: 'nx-or-prov' }, p.name || 'Unknown')));
}

function renderRetention(row) {
  const box = h('div', { class: 'nx-or-ret' });
  const cls = row.zdr === 'yes' ? 'nx-or-zdr ok' : row.zdr === 'partial' ? 'nx-or-zdr part' : 'nx-or-zdr';
  box.append(h('div', { class: cls }, row.retention_label || 'See provider policy'));

  const links = [];
  const seen = new Set();
  for (const p of row.providers || []) {
    if (p.privacy_policy_url && !seen.has(p.privacy_policy_url)) {
      seen.add(p.privacy_policy_url);
      links.push({ label: (row.providers || []).length > 1 ? `${p.name} policy` : 'Privacy policy', url: p.privacy_policy_url });
    }
  }
  if (!links.length && row.policy_url) {
    links.push({ label: row.is_router ? 'Provider logging docs' : 'Privacy policy', url: row.policy_url });
  }
  if (links.length) {
    const rowEl = h('div', { class: 'nx-or-links' });
    links.forEach((lnk, idx) => {
      if (idx > 0) rowEl.append(h('span', { class: 'nx-or-sep' }, ' · '));
      rowEl.append(h('a', {
        class: 'nx-or-link',
        href: lnk.url,
        target: '_blank',
        rel: 'noopener noreferrer',
      }, lnk.label));
    });
    box.append(rowEl);
  }
  return box;
}

export function openFreeModelsDialog() {
  openDialog('nx-or-free-dialog', {
    title: 'OpenRouter · Free Models',
    build(body, sc, dlg, close) {
      dlg.style.setProperty('--dw', '68rem');
      dlg.style.setProperty('--dh', '46rem');
      let dead = false;
      sc.add(() => { dead = true; });

      let payload = null;
      let busy = false;

      const filterInput = h('input', {
        type: 'search',
        class: 'in nx-or-filter',
        placeholder: 'Filter by model name, id, or provider…',
        spellcheck: 'false',
        'aria-label': 'Filter free models',
      });
      const metaSpan = h('span', { class: 'nx-or-cap nx-or-count' }, 'Loading free models…');
      const refreshBtn = h('button', { type: 'button', class: 'b sm', onclick: () => fetchList(true) }, 'Refresh');
      const toolbar = h('div', { class: 'nx-or-bar' }, filterInput, metaSpan, refreshBtn);

      const listWrap = h('div', { class: 'nx-or-list nx-scroll' });
      const otherLine = h('div', { class: 'nx-or-cap nx-or-other', hidden: true });
      const quotaLine = h('div', { class: 'nx-or-quota nx-or-foot-quota' });
      const foot = h('div', { class: 'nx-or-free-foot' }, otherLine, quotaLine);

      body.append(toolbar, listWrap, foot);

      const draw = () => {
        if (!payload) return;
        const q = filterInput.value.trim().toLowerCase();
        const all = payload.models || [];
        const rows = all.filter(r => {
          if (!q) return true;
          const hay = [
            r.name,
            r.id,
            r.retention_label,
            r.is_vlm ? 'vision vlm image' : '',
            ...(r.providers || []).map(p => p.name),
          ].join(' ').toLowerCase();
          return hay.includes(q);
        });

        const ageMin = payload.fetched_at ? Math.max(0, Math.round((Date.now() / 1000 - payload.fetched_at) / 60)) : 0;
        const freshNote = payload.cached && ageMin > 0 ? ` · cached ${ageMin}m ago` : ' · updated now';
        metaSpan.textContent = (q ? `${rows.length} of ${all.length}` : `${all.length}`)
          + (all.length === 1 ? ' chat model' : ' chat models') + freshNote;

        if (!rows.length) {
          listWrap.replaceChildren(h('div', { class: 'nx-or-empty' },
            all.length ? 'No free chat models match this filter.' : 'No free chat models are currently listed by OpenRouter.'));
        } else {
          const table = h('table', { class: 'nx-or-table' },
            h('thead', null,
              h('tr', null,
                h('th', { scope: 'col' }, 'Model'),
                h('th', { scope: 'col' }, 'Max Context'),
                h('th', { scope: 'col' }, 'Provider'),
                h('th', { scope: 'col' }, 'Data Retention'))),
            h('tbody', null, ...rows.map(r => {
              const nameBtn = h('button', {
                type: 'button',
                class: 'nx-or-model-btn',
                onclick: () => loadOpenRouterModel(r, close),
              }, r.name || r.id);
              const tags = [];
              if (r.is_router) tags.push(h('span', { class: 'nx-or-tag' }, 'Router'));
              if (r.is_vlm) tags.push(h('span', { class: 'nx-or-tag' }, 'Vision'));
              const idRow = h('div', { class: 'nx-or-idrow' },
                h('span', { class: 'nx-or-id' }, r.id),
                ...tags);
              return h('tr', null,
                h('td', { class: 'nx-or-col-model' }, nameBtn, idRow),
                h('td', { class: 'nx-or-col-ctx' }, r.context_label || '—'),
                h('td', { class: 'nx-or-col-prov' }, renderProviders(r)),
                h('td', { class: 'nx-or-col-ret' }, renderRetention(r)));
            })));
          listWrap.replaceChildren(table);
        }

        if (payload.other_free_summary) {
          otherLine.textContent = payload.other_free_summary;
          otherLine.hidden = false;
        } else {
          otherLine.hidden = true;
        }
        quotaLine.textContent = payload.quota_note || '';
      };

      filterInput.addEventListener('input', draw);

      async function fetchList(force) {
        if (busy) return;
        busy = true;
        refreshBtn.disabled = true;
        refreshBtn.textContent = 'Refreshing…';
        if (!payload) {
          listWrap.replaceChildren(h('div', { class: 'nx-or-empty' }, 'Fetching free models from OpenRouter…'));
        }
        try {
          const url = force ? '/api/openrouter/free?refresh=1' : '/api/openrouter/free';
          const res = await api(url);
          if (dead) return;
          payload = res;
          draw();
        } catch (e) {
          if (dead) return;
          metaSpan.textContent = 'Unavailable';
          listWrap.replaceChildren(h('div', { class: 'nx-or-err' }, String(e?.message || e)));
        } finally {
          if (!dead) {
            busy = false;
            refreshBtn.disabled = false;
            refreshBtn.textContent = 'Refresh';
          }
        }
      }

      fetchList(false);
    },
  });
}

export function mountOpenRouterPopover(body, sc) {
  const slot = h('div', { class: 'nx-or-pop-slot' });
  let dead = false;
  sc.add(() => { dead = true; });

  const render = valid => {
    if (valid) {
      const btn = h('button', {
        type: 'button',
        class: 'b sm open',
        onclick: () => openFreeModelsDialog(),
      }, 'Free Models');
      slot.replaceChildren(h('div', { class: 'nx-or-pop-row' }, btn));
    } else {
      const note = h('div', { class: 'nx-or-cap' }, 'Need an OpenRouter API key? Open the step-by-step guide.');
      const btn = h('button', {
        type: 'button',
        class: 'b sm open',
        onclick: () => openApiFyiDialog(),
      }, 'API FYI');
      slot.replaceChildren(note, h('div', { class: 'nx-or-pop-row' }, btn));
    }
  };

  render(readIconValid());

  const syncFromServer = () => {
    api('/api/openrouter/status').then(st => {
      if (!dead && st && typeof st.valid === 'boolean') render(st.valid);
    }).catch(() => {});
  };
  syncFromServer();

  const iconsId = compOf('nx-acct');
  if (iconsId != null) {
    sc.watch(iconsId, () => {
      render(readIconValid());
    });
  }

  body.append(slot);
}
