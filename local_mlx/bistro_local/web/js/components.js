// ◉ MANAGER → Components: what the installation is made of, and the optional packs that can be added or removed while
// the app runs. State comes from /api/packs/* once and then from the `packs` topic (progress lines, final status).
import { api } from './core.js';
import { el, each, signal, reactive, effect, topic, dispose } from './rx.js';
import { fieldSet } from './fields.js';
import { toast } from './ui.js';

const FIELDS = [
  { key: 'kind', label: 'Kind', type: 'select', default: 'all', stage: 'view', choices: ['all', 'runtime', 'format', 'harness', 'tool', 'data'],
    info: 'Which kind of component to list: runtimes run models, formats read files, harnesses run benchmarks, tools do a single job.' },
  { key: 'installed', label: 'Installed only', type: 'toggle', default: false, stage: 'view', info: 'List only the components that are installed.' },
];
const HUES = ['var(--nx-teal)', 'var(--nx-gilt)', 'var(--nx-viridian)', 'var(--nx-helio)', 'var(--nx-amber)'];
const fmt = b => (b >= 1e9 ? (b / 1e9).toFixed(2) + ' GB' : b >= 1e6 ? (b / 1e6).toFixed(1) + ' MB' : b >= 1e3 ? Math.round(b / 1e3) + ' KB' : b + ' B');
const exact = (b, total) => `${b.toLocaleString()} bytes · ${fmt(b)}${total ? ` · ${(100 * b / total).toFixed(1)}% of ${fmt(total)}` : ''}`;

export function mountComponents(host, sc) {
  const packs = signal(null), inv = signal(null), checking = signal(false), starting = signal(null);
  const tp = topic('packs'), stops = [];
  let expect = null, lastError = '';
  const op = () => tp.value?.op || null;
  const idle = reactive(() => !tp.value?.op);
  const P = fieldSet(FIELDS, { name: 'components' });
  const loadInv = () => api('/api/packs/inventory').then(r => { inv.value = r; }, () => {});

  stops.push(effect(() => { const t = tp.value; if (t?.packs) packs.value = t.packs; }));
  stops.push(effect(() => {   // when nothing is running: refresh the size bar, and say how a requested change ended
    const t = tp.value;
    if (t?.op?.state === 'error') lastError = t.op.line || '';
    if (!idle()) return;
    loadInv();
    if (!expect || !t?.packs) return;
    const e = expect, p = t.packs.find(x => x.id === e.id);
    expect = null;
    const ok = p && p.installed === (e.kind === 'install');
    toast({ kind: ok ? 'ok' : 'err', title: e.title, text: ok ? (e.kind === 'install' ? `Added · ${fmt(p.bytes)}` : `Removed · ${fmt(e.bytes)} freed`)
                                                              : `Not ${e.kind === 'install' ? 'added' : 'removed'}${lastError ? ' · ' + lastError : ''}` });
    lastError = '';
  }));
  api('/api/packs/status').then(r => { if (!packs.value) packs.value = r.packs; }, e => toast({ kind: 'err', text: String(e.message || e) }));

  const act = async (p, kind) => {
    expect = { id: p.id, kind, title: p.title, bytes: p.bytes }; starting.value = p.id;
    try { const r = await api(`/api/packs/${kind}`, { id: p.id }); if (r.error) { expect = null; toast({ kind: 'err', title: p.title, text: r.error }); } }
    catch (e) { expect = null; toast({ kind: 'err', title: p.title, text: String(e.message || e) }); }
    starting.value = null;
  };
  const check = async () => {
    checking.value = true;
    try { packs.value = (await api('/api/packs/status?check=1')).packs; } catch (e) { toast({ kind: 'err', text: String(e.message || e) }); }
    checking.value = false;
  };

  // ── size bar ────────────────────────────────────────────────────────────────────────────────────────────────
  const groups = reactive(() => {
    const i = inv.value;
    if (!i) return [];
    const title = id => (packs.value || []).find(p => p.id === id)?.title || id;
    const rows = Object.entries(i.groups).map(([k, bytes]) => ({ k, bytes, name: k === 'core' ? 'Core' : k === 'other' ? 'Other' : title(k.slice(5)) }));
    const rank = g => (g.k === 'core' ? 0 : g.k === 'other' ? 2 : 1);
    rows.sort((a, b) => rank(a) - rank(b) || b.bytes - a.bytes);
    let n = 0;
    return rows.map(g => ({ ...g, color: g.k === 'core' ? 'var(--nx-vermilion)' : g.k === 'other' ? 'var(--nx-sepia)' : HUES[n++ % HUES.length] }));
  });
  const total = () => inv.value?.total || 0;
  const bar = el('div', { class: 'cp-bar' }, each(groups, g => g.k, (g, i, item) =>
    el('div', { class: 'cp-seg', style: () => ({ flex: `${item.value.bytes} 1 0`, background: item.value.color }),
                'data-tip': () => `${item.value.name} · ${exact(item.value.bytes, total())}` })));
  const legend = el('div', { class: 'cp-legend' }, each(groups, g => g.k, (g, i, item) =>
    el('span', { class: 'cp-lg', 'data-tip': () => exact(item.value.bytes, total()) },
      el('i', { style: () => ({ background: item.value.color }) }), () => item.value.name, el('b', null, () => fmt(item.value.bytes)))));
  const table = el('details', { class: 'cp-det' },
    el('summary', null, 'Largest distributions', el('span', { class: 'at-muted' }, () => (inv.value ? ` · ${inv.value.dists.length} installed` : ''))),
    el('div', { class: 'cp-tbl nx-scroll' },
      el('div', { class: 'cp-tr head' }, el('span', null, 'Name'), el('span', null, 'Version'), el('span', null, 'Group'), el('span', { class: 'n' }, 'Size')),
      each(() => (inv.value?.dists || []).slice(0, 40), d => d.name, (d, i, item) =>
        el('div', { class: 'cp-tr', 'data-tip': () => exact(item.value.bytes, total()) },
          el('span', null, () => item.value.name), el('span', null, () => item.value.version),
          el('span', null, () => item.value.group.replace('pack:', '')), el('span', { class: 'n' }, () => fmt(item.value.bytes))))));

  // ── a row per pack ──────────────────────────────────────────────────────────────────────────────────────────
  const rows = () => (packs.value || []).filter(p => (P.get('kind') === 'all' || p.kind === P.get('kind')) && (!P.get('installed') || p.installed));
  const state = p => {
    const o = op();
    if (o && o.id === p.id) return [el('span', { class: 'at-tag on' }, o.kind === 'install' ? 'adding' : 'removing'), el('span', { class: 'cp-line' }, (o.line || '').replace(/\x1b\[[0-9;]*m/g, ''))];
    if (p.installed) {
      return [el('span', { class: 'cp-ver' }, `${p.version ? (/^\d/.test(p.version) ? 'v' : '') + p.version : 'installed'} · ${fmt(p.bytes)}`),
        p.needed_by?.length ? el('span', { class: 'at-muted' }, 'needed by ' + p.needed_by.join(', ')) : null];
    }
    const pl = p.plan;
    if (!pl) return el('span', { class: 'at-muted', 'data-tip': 'Check all asks uv what adding it would change; nothing is installed' }, 'not checked');
    return el('span', { class: pl.verdict === 'ok' ? 'cp-ok' : 'at-err', 'data-tip': (pl.changes || []).map(b => `${b.name} ${b.from} → ${b.to ?? 'removed'}${b.breaks?.length ? ' (breaks ' + b.breaks.join('; ') + ')' : b.core ? ' (core library)' : ''}`).join(' · ') || pl.message }, pl.message);
  };
  const packRow = item => {
    const p = () => item.value;
    const busy = () => !!op() || starting.value != null;
    return el('div', { class: () => 'cp-row' + (op()?.id === p().id ? ' busy' : '') + (p().installed ? ' in' : '') },
      el('div', { class: 'cp-main' },
        el('div', { class: 'at-row' }, el('span', { class: 'cp-t', 'data-tip': () => p().about }, () => p().title),
          el('span', { class: 'at-tag' }, () => p().kind), el('span', { class: 'at-tag', 'data-tip': 'Licence' }, () => p().license)),
        el('div', { class: 'at-row' }, each(() => p().provides, x => x, (x) => el('span', { class: 'at-tag on' }, x)))),
      el('div', { class: 'cp-state' }, () => state(p())),
      el('div', { class: 'cp-act' }, () => {
        const q = p();
        if (!q.installed) {
          const blocked = q.plan?.verdict === 'blocked' || q.plan?.verdict === 'error';
          return el('span', { class: 'cp-btn', 'data-tip': busy() ? 'Another change is running' : blocked ? q.plan.message : (q.plan?.changes?.length ? 'Install this component. ' + q.plan.message : 'Install this component') },
            el('button', { class: 'b sm', disabled: busy() || blocked, onclick: () => act(q, 'install') }, 'Add'));
        }
        return el('span', { class: 'cp-btn', 'data-tip': busy() ? 'Another change is running' : q.removable ? 'Uninstall what this component added and free its size'
                                                    : q.needed_by?.length ? 'Still needed by ' + q.needed_by.join(', ') : 'Nothing to remove' },
          el('button', { class: 'b sm stop', disabled: busy() || !q.removable, onclick: () => act(q, 'remove') }, 'Remove'));
      }));
  };

  const root = el('div', { class: 'cp nx-scroll' },
    el('div', { class: 'cp-top' },
      el('button', { class: 'b sm', disabled: () => checking.value, 'data-tip': 'Ask uv what adding each missing component would change; nothing is installed', onclick: check },
        () => (checking.value ? 'Checking…' : 'Check all')),
      el('div', { class: 'cp-flt' }, P.view('view')), el('span', { class: 'nx-insp-sp' }),
      el('span', { class: 'cp-total', 'data-tip': () => exact(total()) }, () => (inv.value ? `Installed ${fmt(total())}` : ''))),
    bar, legend, table,
    el('div', { class: 'cp-rows' }, each(rows, p => p.id, (p, i, item) => packRow(item)),
      () => (packs.value && !rows().length ? el('div', { class: 'at-muted' }, 'No components match') : null)));
  host.append(root);
  sc.add(() => { stops.forEach(s => s()); P.dispose(); dispose(root); });
}
