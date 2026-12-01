// OpenRouter catalog, account/routing, generation receipts and embedding workbench.
import { h, api } from './core.js';
import { openDialog, toast } from './ui.js';
import { loadOpenRouterModel, useOpenRouterForEmbeddings, useOpenRouterForDecisions } from './openrouter_actions.js';

let cssReady = false;
export function ensureOpenRouterCSS() {
  if (cssReady) return;
  cssReady = true;
  if (!document.querySelector('link[data-openrouter-css]')) {
    const link = document.createElement('link');
    link.rel = 'stylesheet'; link.href = '/web/openrouter.css'; link.dataset.openrouterCss = '1';
    document.head.append(link);
  }
}
const note = key => ({ 'data-note': key });
const money = value => value == null || !Number.isFinite(Number(value)) ? '—' : `$${Number(value).toFixed(6)}`;
const perMillion = value => {
  if (value == null || !Number.isFinite(Number(value))) return '—';
  if (Number(value) < 0) return 'Dynamic';
  const n = Number(value) * 1_000_000;
  return `$${n > 0 && n < .01 ? n.toFixed(4) : n.toFixed(2)}`;
};
const count = value => value == null || !Number.isFinite(Number(value)) ? '—' : Number(value).toLocaleString();
const context = value => !value ? '—' : value >= 1_000_000 ? `${(value / 1_000_000).toFixed(value % 1_000_000 ? 1 : 0)}M` : `${Math.round(value / 1_000)}K`;
const seconds = value => value == null || !Number.isFinite(Number(value)) ? '—' : `${Number(value).toFixed(3)} s`;
const btn = (label, onclick, extra = {}) => h('button', { type: 'button', class: 'b sm', onclick, ...extra }, label);
const field = (label, key, control) => h('label', { class: 'or-field' }, h('span', { class: 'or-label', ...note(key) }, label), control);
const select = (options, value, onchange, extra = {}) => {
  const node = h('select', { class: 'in', onchange, ...extra }, options.map(([v, l]) => h('option', { value: v }, l)));
  node.value = String(value); return node;
};
const number = (value, oninput, extra = {}) => {
  const node = h('input', { class: 'in', type: 'number', value: value ?? '', oninput, ...extra }); return node;
};
const check = (value, onchange, extra = {}) => {
  const node = h('input', { type: 'checkbox', class: 'or-check', onchange, ...extra }); node.checked = !!value; return node;
};

function modalities(row) {
  return [...(row?.input_modalities || []), ...(row?.output_modalities || [])].filter((x, i, a) => a.indexOf(x) === i).join(' · ') || '—';
}
function price(row) {
  const p = row?.pricing || {};
  return `${perMillion(p.prompt)} in · ${perMillion(p.completion)} out`;
}
const priceValue = (key, value) => /prompt|completion|reasoning|cache/.test(key) ? perMillion(value) : money(value);
function providerNames(row) {
  return (row?.providers || []).join(', ') || 'Varies';
}
function actionBar(row, close) {
  const actions = [];
  if (row?.can_chat) actions.push(btn('Chat', () => loadOpenRouterModel(row, close), { ...note('bistro.openrouter-model-actions') }));
  if (row?.can_decide) actions.push(btn('Decisions', () => useOpenRouterForDecisions(row, close), { ...note('bistro.openrouter-model-actions') }));
  if (row?.can_embed) actions.push(btn('Embeddings', () => { close?.(); openEmbeddingsDialog(row); }, { ...note('bistro.openrouter-model-actions') }));
  actions.push(btn(row?.pinned ? 'Unpin from Free Models' : 'Pin in Free Models', async () => {
    try {
      await api('/api/openrouter/pin', { id: row.id, pinned: !row.pinned });
      row.pinned = !row.pinned;
      toast({ kind: 'ok', text: row.pinned ? 'Pinned in the Free Models view.' : 'Removed from Free Models pins.' });
    } catch (e) { toast({ kind: 'err', text: String(e?.message || e) }); }
  }, { ...note('bistro.openrouter-pin') }));
  return h('div', { class: 'or-actions' }, ...actions);
}

function safeLink(url, label) {
  return typeof url === 'string' && /^https?:\/\//i.test(url)
    ? h('a', { class: 'or-link', href: url, target: '_blank', rel: 'noopener noreferrer' }, label) : h('span', null, label);
}

function providerSection(row) {
  const details = row?.provider_details?.length ? row.provider_details : (row?.providers || []).map(name => ({ name }));
  return h('section', { class: 'or-section', ...note('bistro.openrouter-zdr-filter') }, h('h4', null, 'PROVIDERS AND RETENTION'),
    h('div', { class: 'or-facts' },
      h('div', null, h('span', null, 'Zero data retention'), h('b', null, row?.retention_label || 'Not reported')),
      h('div', null, h('span', null, 'Providers'), h('b', null, (row?.providers || []).join(', ') || 'Varies'))),
    h('div', { class: 'or-links' }, ...details.map(p => h('span', { class: 'or-provider-link' },
      p.name || 'Provider', p.privacy_policy_url ? [' · ', safeLink(p.privacy_policy_url, 'Privacy policy')] : null))));
}

function endpointTable(row) {
  const rows = row?.endpoints || [];
  if (!rows.length) return h('div', { class: 'or-empty' }, 'Endpoint measurements are not available for this model.');
  return h('div', { class: 'or-table-wrap', ...note('bistro.openrouter-endpoint-metrics') },
    h('table', { class: 'or-table' },
      h('thead', null, h('tr', null, ...['Provider', 'Context', 'Quantization', 'Uptime 30m', 'TTFT 30m', 'Tokens/s', 'Cache'].map(x => h('th', { scope: 'col' }, x)))),
      h('tbody', null, ...rows.map(ep => h('tr', null,
        h('td', null, ep.provider_name || '—', ep.tag ? h('div', { class: 'or-dim' }, ep.tag) : null),
        h('td', null, context(ep.context_length)), h('td', null, ep.quantization || '—'),
        h('td', null, ep.uptime_last_30m == null ? '—' : `${Number(ep.uptime_last_30m).toFixed(2)}%`),
        h('td', null, ep.latency_last_30m == null ? '—' : `${Number(ep.latency_last_30m).toFixed(0)} ms`),
        h('td', null, ep.throughput_last_30m == null ? '—' : Number(ep.throughput_last_30m).toFixed(1)),
        h('td', null, ep.supports_implicit_caching ? 'Supported' : 'Not advertised'))))));
}

function detailPane(row, close) {
  const arch = row?.architecture || {};
  const pricing = row?.pricing || {};
  const limits = row?.per_request_limits;
  return h('div', { class: 'or-detail or-scroll', ...note('bistro.openrouter-model-page') },
    h('div', { class: 'or-detail-head' },
      h('div', null, h('h3', null, row?.name || row?.id || 'Model'), h('div', { class: 'or-id' }, row?.id || '')),
      h('span', { class: 'or-badge' }, row?.free ? 'Free' : 'Paid')),
    row?.description ? h('p', { class: 'or-prose' }, row.description) : null,
    actionBar(row, close),
    h('section', { class: 'or-section' }, h('h4', null, 'ARCHITECTURE'),
      h('div', { class: 'or-facts' },
        h('div', null, h('span', null, 'Modality'), h('b', null, arch.modality || modalities(row))),
        h('div', null, h('span', null, 'Input'), h('b', null, (row?.input_modalities || []).join(', ') || '—')),
        h('div', null, h('span', null, 'Output'), h('b', null, (row?.output_modalities || []).join(', ') || '—')),
        h('div', null, h('span', null, 'Tokenizer'), h('b', null, arch.tokenizer || '—')),
        h('div', null, h('span', null, 'Instruction type'), h('b', null, arch.instruct_type || '—')))),
    h('section', { class: 'or-section' }, h('h4', null, 'PRICING'),
      h('div', { class: 'or-dim' }, 'Token prices per million; request and media prices per unit.'),
      h('div', { class: 'or-table-wrap' }, h('table', { class: 'or-table' },
        h('thead', null, h('tr', null, h('th', null, 'Unit'), h('th', null, 'OpenRouter price'))),
        h('tbody', null, ...Object.entries(pricing).map(([key, value]) => h('tr', null,
          h('td', null, key.replaceAll('_', ' ')), h('td', null, priceValue(key, value)))))))),
    h('section', { class: 'or-section' }, h('h4', null, 'LIMITS'),
      h('div', { class: 'or-facts' },
        h('div', null, h('span', null, 'Context'), h('b', null, count(row?.context_length))),
        h('div', null, h('span', null, 'Max completion'), h('b', null, count(row?.max_completion_tokens))),
        h('div', null, h('span', null, 'Request limits'), h('b', null, limits && typeof limits === 'object'
          ? Object.entries(limits).map(([k, v]) => `${k.replaceAll('_', ' ')}: ${typeof v === 'object' ? Object.entries(v).map(([a, b]) => `${a.replaceAll('_', ' ')} ${b}`).join(', ') : v}`).join(' · ')
          : 'Not published'))),
      h('div', { class: 'or-chips' }, ...(row?.supported_parameters || []).map(x => h('span', { class: 'or-chip' }, x)))),
    providerSection(row),
    h('section', { class: 'or-section' }, h('h4', null, 'ENDPOINTS'), endpointTable(row)));
}

function resultRow(row, choose) {
  return h('button', { type: 'button', class: 'or-result', 'data-model': row.id, onclick: () => choose(row), ...note('bistro.openrouter-model-page') },
    h('span', { class: 'or-result-top' }, h('b', null, row.name), h('span', { class: row.free ? 'or-badge free' : 'or-badge' }, row.free ? 'Free' : 'Paid')),
    h('span', { class: 'or-id' }, row.id),
    h('span', { class: 'or-result-meta' }, `${context(row.context_length)} · ${price(row)}`),
    h('span', { class: 'or-dim' }, modalities(row)),
    h('span', { class: 'or-dim' }, providerNames(row)));
}

function modelsView(payload, state, draw, close) {
  const search = h('input', { type: 'search', class: 'in or-search', placeholder: 'Search name, id, description or provider', value: state.query, ...note('bistro.openrouter-catalog-search') });
  const free = select([['all', 'Free and paid'], ['free', 'Free only'], ['paid', 'Paid only'], ['free-pinned', 'Free Models view']], state.free,
    e => { state.free = e.target.value; draw(); }, note('bistro.openrouter-catalog-filters'));
  const kind = select([['', 'Every kind'], ['chat', 'Chat'], ['embeddings', 'Embeddings'], ['decisions', 'Decisions'], ['image', 'Image output'], ['audio', 'Audio'], ['video', 'Video'], ['rerank', 'Rerank']], state.kind,
    e => { state.kind = e.target.value; if (state.kind === 'embeddings') { state.sort = 'free'; sort.value = 'free'; } draw(); }, note('bistro.openrouter-catalog-filters'));
  const minContext = number(state.min_context, e => { state.min_context = e.target.value; draw(); }, { min: 0, step: 1024, ...note('bistro.openrouter-context-filter') });
  const maxPrompt = number(state.max_prompt_price, e => { state.max_prompt_price = e.target.value; draw(); }, { min: 0, step: .01, ...note('bistro.openrouter-price-filter') });
  const maxCompletion = number(state.max_completion_price, e => { state.max_completion_price = e.target.value; draw(); }, { min: 0, step: .01, ...note('bistro.openrouter-price-filter') });
  const provider = select([['', 'Every provider'], ...(payload.providers || []).map(p => [p.name, p.name])], state.provider,
    e => { state.provider = e.target.value; draw(); }, note('bistro.openrouter-provider-filter'));
  const zdr = select([['', 'Any retention'], ['yes', 'Has zero retention'], ['no', 'Not listed zero retention']], state.zdr,
    e => { state.zdr = e.target.value; draw(); }, note('bistro.openrouter-zdr-filter'));
  const minUptime = number(state.min_uptime, e => { state.min_uptime = e.target.value; draw(); }, { min: 0, max: 100, step: .1, ...note('bistro.openrouter-endpoint-metrics') });
  const minThroughput = number(state.min_throughput, e => { state.min_throughput = e.target.value; draw(); }, { min: 0, step: 1, ...note('bistro.openrouter-endpoint-metrics') });
  const sort = select([['name', 'Name'], ['free', 'Free first'], ['context', 'Longest context'], ['price', 'Lowest price'], ['uptime', 'Highest uptime'], ['throughput', 'Highest throughput']], state.sort,
    e => { state.sort = e.target.value; draw(); }, note('bistro.openrouter-catalog-filters'));
  const modalityBox = (label, key, values) => h('fieldset', { class: 'or-fieldset', ...note('bistro.openrouter-modality-filter') },
    h('legend', null, label), ...values.map(v => h('label', { class: 'or-inline' }, check(state[key].includes(v), e => {
      state[key] = e.target.checked ? [...state[key], v] : state[key].filter(x => x !== v); draw();
    }), v)));
  const params = h('fieldset', { class: 'or-fieldset', ...note('bistro.openrouter-parameter-filter') }, h('legend', null, 'Supported parameters'),
    ...['tools', 'structured_outputs', 'logprobs', 'reasoning'].map(v => h('label', { class: 'or-inline' }, check(state.supported_parameters.includes(v), e => {
      state.supported_parameters = e.target.checked ? [...state.supported_parameters, v] : state.supported_parameters.filter(x => x !== v); draw();
    }), v.replaceAll('_', ' '))));
  const refresh = btn('Refresh', () => draw(true), { ...note('bistro.openrouter-catalog-refresh') });
  const filters = h('aside', { class: 'or-filters or-scroll' },
    field('Search', 'bistro.openrouter-catalog-search', search), field('Catalog view', 'bistro.openrouter-catalog-filters', free),
    field('Kind', 'bistro.openrouter-catalog-filters', kind), field('Minimum context', 'bistro.openrouter-context-filter', minContext),
    field('Max input $ / million', 'bistro.openrouter-price-filter', maxPrompt), field('Max output $ / million', 'bistro.openrouter-price-filter', maxCompletion),
    modalityBox('Input modalities', 'input_modalities', ['text', 'image', 'audio', 'video', 'file']),
    modalityBox('Output modalities', 'output_modalities', ['text', 'image', 'audio', 'video', 'embeddings', 'decisions']),
    params, field('Provider', 'bistro.openrouter-provider-filter', provider), field('Zero data retention', 'bistro.openrouter-zdr-filter', zdr),
    field('Minimum uptime %', 'bistro.openrouter-endpoint-metrics', minUptime), field('Minimum tokens/s', 'bistro.openrouter-endpoint-metrics', minThroughput),
    field('Sort', 'bistro.openrouter-catalog-filters', sort), refresh);
  const results = h('div', { class: 'or-results or-scroll' });
  const detail = h('div', { class: 'or-detail-wrap' });
  const choose = async row => {
    detail.replaceChildren(h('div', { class: 'or-empty' }, 'Loading model endpoints…'));
    try {
      const full = await api('/api/openrouter/model?id=' + encodeURIComponent(row.id));
      detail.replaceChildren(detailPane(full, close));
    } catch (e) { detail.replaceChildren(h('div', { class: 'or-error' }, String(e?.message || e))); }
  };
  const drawResults = () => {
    const rows = payload.models || [];
    const shown = rows.slice(0, state.visible);
    results.replaceChildren(h('div', { class: 'or-result-count', ...note('bistro.openrouter-catalog-results') },
      `${rows.length.toLocaleString()} of ${(payload.catalog_total ?? payload.total ?? rows.length).toLocaleString()} models`
      + (shown.length < rows.length ? ` · showing ${shown.length}` : '')),
      ...shown.map(row => resultRow(row, choose)));
    if (!rows.length) results.append(h('div', { class: 'or-empty' }, 'No models match these filters.'));
    else if (shown.length < rows.length) results.append(btn('Show more', () => { state.visible += 100; drawResults(); },
      { ...note('bistro.openrouter-catalog-results') }));
    if (!detail.childNodes.length) detail.append(h('div', { class: 'or-empty' }, 'Choose a model to inspect its endpoints and actions.'));
  };
  drawResults();
  let timer = null;
  search.addEventListener('input', () => { state.query = search.value; clearTimeout(timer); timer = setTimeout(() => draw(), 250); });
  return h('div', { class: 'or-explorer' }, filters, results, detail);
}

function listEditor(label, key, values, add, remove) {
  const box = h('div', { class: 'or-list-edit' });
  const input = h('input', { class: 'in', placeholder: 'Add ' + label.toLowerCase(), ...note(key) });
  const append = () => {
    const value = input.value.trim();
    if (!value || values.includes(value)) return;
    values.push(value); add?.(values); input.value = ''; draw();
  };
  const draw = () => box.replaceChildren(...values.map((v, i) => h('div', { class: 'or-list-row' },
    h('span', null, v), btn('Remove', () => { values.splice(i, 1); remove?.(values); draw(); }, { class: 'quiet', ...note(key) }))),
    h('div', { class: 'or-list-add' }, input, btn('Add', append, { ...note(key) })));
  input.addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); append(); } });
  draw(); return box;
}

function accountView(close) {
  const host = h('div', { class: 'or-account or-scroll' });
  const load = async () => {
    host.replaceChildren(h('div', { class: 'or-empty' }, 'Loading account and routing settings…'));
    try {
      const [status, routing, generations] = await Promise.all([
        api('/api/openrouter/status?refresh=1'), api('/api/openrouter/routing'), api('/api/openrouter/generations')]);
      const credits = h('section', { class: 'or-section', ...note('bistro.openrouter-account') }, h('h4', null, 'CREDITS AND REQUESTS'),
        h('div', { class: 'or-facts' },
          h('div', null, h('span', null, 'Credit used'), h('b', null, status.usage == null ? '—' : `$${Number(status.usage).toFixed(2)}`)),
          h('div', null, h('span', null, 'Credit remaining'), h('b', null, status.remaining == null ? '—' : `$${Number(status.remaining).toFixed(2)}`)),
          h('div', null, h('span', null, 'Today / week / month'), h('b', null, [status.usage_daily, status.usage_weekly, status.usage_monthly].map(x => x == null ? '—' : `$${Number(x).toFixed(2)}`).join(' / '))),
          h('div', null, h('span', null, 'Free requests left'), h('b', null, count(status.free_remaining))),
          h('div', null, h('span', null, 'Free requests used / limit'), h('b', null, `${count(status.free_used)} / ${count(status.free_limit)}`)),
          h('div', null, h('span', null, 'Per-minute policy'), h('b', null, '20 requests')),
          h('div', null, h('span', null, 'Account tier'), h('b', null, status.free_tier ? 'Free tier' : 'Credit account'))),
        status.quota_error ? h('div', { class: 'or-error' }, status.quota_error) : null);
      const order = [...routing.provider_order], models = [...routing.models];
      const orderBox = listEditor('Provider', 'bistro.openrouter-routing-order', order);
      const modelBox = listEditor('Fallback model', 'bistro.openrouter-model-fallbacks', models);
      const fallbacks = check(routing.allow_fallbacks, null, { ...note('bistro.openrouter-routing-fallbacks') });
      const zdr = check(routing.zdr, null, { ...note('bistro.openrouter-routing-privacy') });
      const collection = select([['allow', 'Allow provider collection'], ['deny', 'Deny provider collection']], routing.data_collection, null, note('bistro.openrouter-routing-privacy'));
      const sort = select([['auto', 'Automatic balancing'], ['price', 'Lowest price'], ['latency', 'Lowest TTFT'], ['throughput', 'Highest throughput']], routing.sort, null, note('bistro.openrouter-routing-sort'));
      const save = btn('Save routing', async () => {
        try {
          const value = { provider_order: order, allow_fallbacks: fallbacks.checked, zdr: zdr.checked,
            data_collection: collection.value, sort: sort.value, models };
          await api('/api/openrouter/routing?save=1', value);
          toast({ kind: 'ok', text: 'OpenRouter routing preferences saved.' });
        } catch (e) { toast({ kind: 'err', text: String(e?.message || e) }); }
      }, { ...note('bistro.openrouter-routing') });
      const routingView = h('section', { class: 'or-section' }, h('h4', null, 'PROVIDER ROUTING AND MODEL FALLBACKS'),
        h('div', { class: 'or-form-grid' },
          field('Provider priority', 'bistro.openrouter-routing-order', orderBox),
          h('label', { class: 'or-field' }, h('span', { class: 'or-label', ...note('bistro.openrouter-routing-fallbacks') }, 'Provider fallbacks'), fallbacks),
          h('label', { class: 'or-field' }, h('span', { class: 'or-label', ...note('bistro.openrouter-routing-privacy') }, 'Require zero data retention'), zdr),
          field('Data collection', 'bistro.openrouter-routing-privacy', collection), field('Endpoint sort', 'bistro.openrouter-routing-sort', sort),
          field('Model fallbacks', 'bistro.openrouter-model-fallbacks', modelBox), save));
      const generationList = h('section', { class: 'or-section', ...note('bistro.openrouter-generations') }, h('h4', null, 'RECENT GENERATIONS'));
      const drawGenerations = rows => {
        if (!rows.length) { generationList.append(h('div', { class: 'or-empty' }, 'No completed OpenRouter calls have been recorded yet.')); return; }
        generationList.append(...rows.map(g => h('div', { class: 'or-generation' },
          h('div', null, h('b', null, g.model || 'Generation'), h('span', null, ` · ${g.provider || 'Provider varies'}`)),
          h('div', { class: 'or-dim' }, `${g.prompt_tokens || 0} prompt + ${g.completion_tokens || 0} completion tokens${g.reasoning_tokens ? ` · ${g.reasoning_tokens} reasoning` : ''}${g.cached_tokens ? ` · ${g.cached_tokens} cached` : ''}`),
          h('div', null, `${g.cost == null ? 'Cost unavailable' : money(g.cost)} · ${seconds(g.latency)}`),
          g.id ? h('a', { class: 'or-link', href: `https://openrouter.ai/activity?generation=${encodeURIComponent(g.id)}`, target: '_blank', rel: 'noopener noreferrer' }, 'Open generation receipt') : null)));
      };
      drawGenerations(generations.generations || []);
      host.replaceChildren(credits, routingView, generationList);
    } catch (e) { console.error('OpenRouter account view', e); host.replaceChildren(h('div', { class: 'or-error' }, String(e?.message || e))); }
  };
  load(); return host;
}

function generationsView() {
  const host = h('div', { class: 'or-generations or-scroll', ...note('bistro.openrouter-generations') });
  const input = h('input', { class: 'in', placeholder: 'gen-…', ...note('bistro.openrouter-generation-lookup') });
  const output = h('div', { class: 'or-generation-detail' });
  const lookup = btn('Look up', async () => {
    try {
      const row = await api('/api/openrouter/generation?id=' + encodeURIComponent(input.value.trim()));
      output.replaceChildren(h('h3', null, row.model || row.id),
        h('div', { class: 'or-facts' },
          h('div', null, h('span', null, 'Provider'), h('b', null, row.provider || '—')),
          h('div', null, h('span', null, 'Cost'), h('b', null, money(row.cost))),
          h('div', null, h('span', null, 'Latency'), h('b', null, seconds(row.latency))),
          h('div', null, h('span', null, 'Prompt / completion'), h('b', null, `${row.prompt_tokens} / ${row.completion_tokens}`)),
          h('div', null, h('span', null, 'Reasoning / cached'), h('b', null, `${row.reasoning_tokens} / ${row.cached_tokens}`)),
          h('div', null, h('span', null, 'Finish'), h('b', null, row.finish_reason || '—'))),
        h('a', { class: 'or-link', href: `https://openrouter.ai/activity?generation=${encodeURIComponent(row.id)}`, target: '_blank', rel: 'noopener noreferrer' }, 'Open on OpenRouter'));
    } catch (e) { output.replaceChildren(h('div', { class: 'or-error' }, String(e?.message || e))); }
  }, { ...note('bistro.openrouter-generation-lookup') });
  host.append(h('div', { class: 'or-bar' }, field('Generation id', 'bistro.openrouter-generation-lookup', input), lookup), output);
  api('/api/openrouter/generations').then(data => {
    output.replaceChildren(...(data.generations || []).map(g => h('button', { type: 'button', class: 'or-result', onclick: () => { input.value = g.id; lookup(); } },
      h('b', null, g.model || g.id), h('span', { class: 'or-dim' }, `${g.provider || 'Provider varies'} · ${money(g.cost)} · ${seconds(g.latency)}`))));
  }).catch(e => output.replaceChildren(h('div', { class: 'or-error' }, String(e?.message || e))));
  return host;
}

export function openEmbeddingsDialog(row) {
  ensureOpenRouterCSS();
  openDialog('nx-or-embeddings-dialog', {
    title: 'OpenRouter · Embeddings', build(body, sc, dlg, close) {
      dlg.style.setProperty('--dw', '52rem'); dlg.classList.add('fit');
      const texts = h('textarea', { class: 'ta or-textarea', rows: 9, placeholder: 'One text per line', ...note('bistro.openrouter-embeddings') });
      const batch = number(8, null, { min: 1, max: 64, ...note('bistro.openrouter-embedding-batch') });
      const dimensions = number('', null, { min: 1, step: 1, placeholder: 'Model default', ...note('bistro.openrouter-embedding-dimensions') });
      const output = h('div', { class: 'or-embed-output', ...note('bistro.openrouter-embedding-results') });
      const run = btn('Embed texts', async () => {
        const input = texts.value.split('\n').map(x => x.trim()).filter(Boolean);
        if (!input.length) { toast({ kind: 'err', text: 'Enter at least one text.' }); return; }
        run.disabled = true; output.textContent = 'Embedding…';
        try {
          const size = Math.max(1, Math.min(64, int(batch.value) || 8));
          let vectors = 0, width = 0, tokens = 0;
          for (let i = 0; i < input.length; i += size) {
            output.textContent = `Embedding ${Math.min(i + size, input.length)} of ${input.length} texts…`;
            const result = await api('/api/openrouter/embeddings', {
              model: row.id, input: input.slice(i, i + size), dimensions: dimensions.value ? int(dimensions.value) : undefined });
            vectors += result.embeddings.length; width = result.dimensions; tokens += result.usage.prompt_tokens;
          }
          output.replaceChildren(h('div', { class: 'or-facts' },
            h('div', null, h('span', null, 'Vectors'), h('b', null, vectors)),
            h('div', null, h('span', null, 'Dimensions'), h('b', null, width)),
            h('div', null, h('span', null, 'Prompt tokens'), h('b', null, tokens))),
            h('div', { class: 'or-dim' }, 'Vectors stay on the host. Use this model in Retrieval or Course vectors for searchable indexes.'));
        } catch (e) { output.replaceChildren(h('div', { class: 'or-error' }, String(e?.message || e))); }
        finally { run.disabled = false; }
      }, { ...note('bistro.openrouter-embeddings') });
      body.append(h('div', { class: 'or-embed-form' },
        h('div', null, h('h3', null, row.name), h('div', { class: 'or-id' }, row.id), modalities(row)),
        field('Texts', 'bistro.openrouter-embeddings', texts),
        h('div', { class: 'or-form-grid' }, field('Batch size', 'bistro.openrouter-embedding-batch', batch),
          field('Dimensions', 'bistro.openrouter-embedding-dimensions', dimensions), run), output),
        h('div', { class: 'or-actions' }, btn('Use in Retrieval / Courses', () => useOpenRouterForEmbeddings(row, close), { ...note('bistro.openrouter-embedding-use') })));
    },
  });
}
const int = value => Number.parseInt(value, 10);

// The catalog's model page and price line, for the model browser's OpenRouter scope: one implementation in both places.
export function openRouterDetail(row, close) { ensureOpenRouterCSS(); return detailPane(row, close); }
export const openRouterPrice = row => price(row);
export const openRouterModalities = row => modalities(row);

export function openCatalogDialog(options = {}) {
  ensureOpenRouterCSS();
  const state = { query: '', free: options.free ? 'free-pinned' : 'all', kind: options.kind || '', min_context: '',
    max_prompt_price: '', max_completion_price: '', provider: '', zdr: '', min_uptime: '', min_throughput: '', sort: 'name',
    input_modalities: [], output_modalities: [], supported_parameters: [], visible: 100 };
  openDialog('nx-or-catalog-dialog', {
    title: options.free ? 'OpenRouter · Free Models' : 'OpenRouter · Catalog and Account',
    build(body, sc, dlg, close) {
      dlg.style.setProperty('--dw', '92rem'); dlg.style.setProperty('--dh', '62rem'); dlg.classList.add('fit');
      const views = h('div', { class: 'or-tabs' });
      const content = h('div', { class: 'or-content' });
      let active = 'models', payload = null, busy = false, dead = false, controller = null;
      sc.add(() => { dead = true; controller?.abort(); });
      const show = key => {
        active = key;
        [...views.children].forEach(x => x.classList.toggle('sel', x.dataset.view === key));
        if (key === 'models') { content.replaceChildren(h('div', { class: 'or-empty' }, 'Loading catalog…')); draw(false); }
        else if (key === 'account') content.replaceChildren(accountView(close));
        else content.replaceChildren(generationsView());
      };
      for (const [key, label] of [['models', options.free ? 'Free Models' : 'Models'], ['account', 'Account and routing'], ['generations', 'Generations']]) {
        const b = btn(label, () => show(key), { class: key === active ? 'sel' : '', 'data-view': key, ...note('bistro.openrouter-catalog-tabs') });
        views.append(b);
      }
      const draw = async force => {
        if (busy) return; busy = true; state.visible = 100; controller?.abort(); controller = new AbortController();
        if (!payload || force) content.replaceChildren(h('div', { class: 'or-empty' }, 'Searching the OpenRouter catalog…'));
        const params = new URLSearchParams();
        for (const key of ['query', 'free', 'kind', 'min_context', 'max_prompt_price', 'max_completion_price', 'provider', 'zdr', 'min_uptime', 'min_throughput', 'sort']) {
          if (state[key] !== '') params.set(key, state[key]);
        }
        for (const key of ['input_modalities', 'output_modalities', 'supported_parameters']) if (state[key].length) params.set(key, state[key].join(','));
        if (force) params.set('refresh', '1');
        try {
          const data = await api('/api/openrouter/catalog?' + params.toString());
          if (dead) return; payload = data;
          content.replaceChildren(modelsView(payload, state, draw, close));
          if (options.model) content.querySelector(`.or-result[data-model="${CSS.escape(options.model)}"]`)?.click();
        } catch (e) { if (!dead) content.replaceChildren(h('div', { class: 'or-error' }, String(e?.message || e))); }
        finally { busy = false; }
      };
      body.append(views, content); show('models');
    },
  });
}

export function renderOpenRouterModelActions(host, { repo, sc } = {}) {
  const id = String(repo || '').startsWith('openrouter:') ? String(repo).slice('openrouter:'.length) : '';
  if (!id) return null;
  const box = h('div', { class: 'or-model-page-actions', ...note('bistro.openrouter-model-actions') }, 'OpenRouter model actions…');
  api('/api/openrouter/model?id=' + encodeURIComponent(id)).then(row => {
    box.replaceChildren(actionBar(row));
  }).catch(e => box.replaceChildren(h('div', { class: 'or-error' }, String(e?.message || e))));
  return box;
}
