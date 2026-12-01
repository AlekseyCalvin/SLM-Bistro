// SALON · EVALUATION. A run is set up in the order people decide it: what is evaluated → on which tasks → options → run, and
// the results are read beside it; finished runs can be compared. Written on signals: values live in fields.js panels, the task
// catalog, targets and training runs are signals, and a running evaluation is followed through the `jobs` state topic
// (the host publishes a job's event-file size whenever it grows), never by a timer.
import { S, get, api, store, esc } from './core.js';
import { signal, reactive, effect, topic, el, each, dispose } from './rx.js';
import { fieldSet } from './fields.js';
import { toast, UI, openDialog, closeDialog } from './ui.js';
import { glyph } from './sigils.js';
import { cardButton } from './card.js';

const LIVE = new Set(['queued', 'start', 'running', 'load', 'data', 'train', 'stopping', 'provisioning', 'uploading', 'setup', 'downloading']);
const METERS = ['iambic', 'trochaic', 'dactylic', 'amphibrachic', 'anapestic'];
const STAGES = [['what', 'Model', 'o', 'What is evaluated'], ['tasks', 'Tasks', 'm', 'On what: tasks, their rows and few-shot examples'],
                ['options', 'Options', 'z', 'Probes, samples, generation'], ['compare', 'Compare', '', 'Finished runs side by side'],
                ['verse', 'Verse', '', 'Scan lines of verse for metre']];
const NUM = { one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8 };
const f3 = v => (v == null || Number.isNaN(+v) ? '—' : (+v).toFixed(3));
const when = id => { const m = String(id).match(/^(\d{4})(\d\d)(\d\d)-(\d\d)(\d\d)/); return m ? `${m[3]}.${m[2]} ${m[4]}:${m[5]}` : ''; };
const clean = s => String(s || '').replace(/\x1b\[[0-9;]*m/g, '');
const METRIC_TIP = {
  'acc': 'Fraction of rows answered correctly',
  'acc_norm': 'Accuracy after normalizing each option by its length (characters)',
  'exact_match': 'Fraction of generated answers exactly matching the reference after the task filter',
  'contains': 'Fraction whose answer contains the reference text',
  'regex': 'Fraction whose answer matches the task pattern',
  'number': 'Fraction whose last number equals the reference',
  'metre': 'Fraction of scanned lines matching the asked metre and foot count',
  'll': 'Mean continuation log-likelihood',
};
const metricTip = m => METRIC_TIP[m] || `The task's ${m} metric, as defined in its metric_list`;

// ── shared state, kept for the life of the page ───────────────────────────────────────────────────────────────────
export const PRE = signal(null);   // { job, model, path, step }: set by ATELIER's "Evaluate…"
const cat = signal(null), targets = signal(null), CARD = new Map();
const loadCatalog = () => api('/api/evals/catalog').then(r => { cat.value = r; }, e => toast({ kind: 'err', text: String(e.message || e) }));
export function evaluateFrom(o) { PRE.value = { ...o, t: Date.now() }; UI.go('salon'); }

const menuModel = () => {
  const id = Object.keys(S.comps).find(k => S.comps[k].p?.elem_id === 'nx-model-chooser');
  const v = id != null ? get(+id) : '';
  return typeof v === 'string' && !/^(choose|—)/i.test(v) ? v : '';
};
const kindOf = t => ({ mlx: 'MLX', torch: 'PyTorch' }[t.framework] || t.framework);
const targetChoices = () => [['Auto', 'auto'], ...((targets.value?.local) || []).map(t => [`${kindOf(t)} · ${t.kind === 'mlx' ? 'GPU' : String(t.kind).toUpperCase()}`, t.id])];

// ── fields ───────────────────────────────────────────────────────────────────────────────────────────────────────
const taskCols = [
  { key: 'task', label: 'Task', type: 'label', width: 'minmax(0, 1.3fr)' },
  { key: 'limit', label: 'Rows', type: 'number', min: 1, step: 1, width: '4.5rem', placeholder: 'all' },
  { key: 'num_fewshot', label: 'Shots', type: 'number', min: 0, step: 1, width: '4rem', placeholder: 'own' },
  { key: 'args', label: 'Settings', type: 'text', width: 'minmax(0, 1fr)', placeholder: 'name=value',
    show: rows => rows.some(r => ((cat.value?.tasks || []).find(t => t.task === r.task)?.params || []).length) },
];
let P = null;
const FIELDS = [
  { key: 'model', label: 'Model', type: 'model', default: '', stage: 'what', wide: true, placeholder: 'org/model or /path/to/model',
    info: 'Hub repo id or a folder on this machine; defaults to the model in the Menu' },
  { key: 'run', label: 'Adapter from run', type: 'combo', default: '', stage: 'what', wide: true, choices: () => [['None', ''], ...trainRuns().map(r => [`${r.name || r.id} · ${when(r.id)}`, r.id])],
    info: 'A finished training run in ATELIER. Its final adapter, or any checkpoint of it, is evaluated on top of its base model.' },
  { key: 'adapter', label: 'Adapter', type: 'combo', default: '', stage: 'what', wide: true, placeholder: 'a path, or choose from the run',
    choices: () => runAdapters.value, info: 'An adapter folder or checkpoint file. It must come from the framework that runs the evaluation (MLX adapters on the Apple GPU, PEFT adapters on PyTorch).' },
  { key: 'target', label: 'Run on', type: 'select', default: 'auto', stage: 'what', choices: targetChoices, info: 'The device the model runs on' },
  { key: 'tasks', label: 'Selected tasks', type: 'rows', default: [], stage: 'tasks', columns: taskCols, addable: false, removable: true, empty: 'Select tasks beside this table',
    info: '**Rows** keeps a seeded sample of the split (blank runs every row). **Shots** is the number of worked examples in each prompt (blank uses the task\'s own).' },
  { key: 'probes', label: 'Probes', type: 'multi', default: [], stage: 'options', wide: true,
    choices: [['Calibration', 'calibration'], ['Depth · PyTorch only', 'depth']],
    info: '**Calibration** reads the answer probabilities of multiple-choice tasks: expected calibration error and margin. **Depth** applies the logit lens: the layer at which the right answer first outranks the others (PyTorch only).' },
  { key: 'samples', label: 'Samples per task', type: 'number', default: 3, stage: 'options', min: 0, step: 1, info: 'Rows kept in full (prompt, output, score) for inspection while the run goes' },
  { key: 'max_new_tokens', label: 'Generation length', type: 'number', default: 0, stage: 'options', min: 0, step: 16, info: 'Tokens a generated answer may take; 0 uses each task\'s own limit' },
  { key: 'temperature', label: 'Temperature', type: 'number', default: '', stage: 'options', min: 0, step: 0.1, placeholder: 'task',
    info: 'Blank uses each task\'s own setting; 0 picks the likeliest token every time' },
  { key: 'quant', label: 'Weights', type: 'select', default: 'none', stage: 'options',
    choices: [['As stored', 'none'], ['MLX dynamic 6-bit', 'mlx dyn6'], ['MLX 6-bit', 'mlx q6'], ['MLX 8-bit', 'mlx q8'],
              ['MLX dynamic 4-bit', 'mlx dyn4'], ['MLX 4-bit', 'mlx q4']],
    info: 'Quantize float weights while loading (MLX). **Dynamic** measures each block\'s cost at the low width and gives the most sensitive blocks the high one (6/8-bit at 6.75 bits per weight, or 4/6 at 4.75). The quantized copy is kept and reused; a source downloaded only for this is removed.' },
  { key: 'kv', label: 'KV cache', type: 'select', default: '', stage: 'options',
    choices: [['Full precision', ''], ['8-bit after 5,000 tokens', 'uniform:8:8:5000'], ['TurboQuant K8 · V4', 'turboquant:8:4:0'],
              ['TurboQuant K8 · V3', 'turboquant:8:3:0'], ['LFM3 800h rule (quality check)', 'kv800:2:1:0']],
    info: 'Attention cache compression for long answers (MLX). Keys keep more bits than values: softmax amplifies key error, values are averaged.' },
  { key: 'seed', label: 'Seed', type: 'number', default: 1234, stage: 'options', min: 0, step: 1, info: 'Fixes the sample of rows and the few-shot examples' },
  { key: 'name', label: 'Run name', type: 'text', default: '', stage: 'options', wide: true, placeholder: 'optional',
    note_key: 'salon.run-name', info: 'Blank names the run after the model and tasks' },
];

// training runs and their checkpoints (for the adapter choices)
const jobs = topic('jobs');
const evalRuns = () => (jobs.value || []).filter(j => j.kind === 'eval');
const trainRuns = reactive(() => (jobs.value || []).filter(j => j.kind !== 'eval' && ['done', 'stopped'].includes(j.state)));
const runAdapters = signal([]);

function parseArgs(t) {
  const o = {};
  for (const part of String(t || '').split(',')) {
    const i = part.indexOf('=');
    if (i > 0) { const v = part.slice(i + 1).trim(); o[part.slice(0, i).trim()] = /^-?\d+(\.\d+)?$/.test(v) ? +v : v; }
  }
  return o;
}
function kvSpec(code) {
  if (!code) return null;
  const [scheme, k, v, start] = String(code).split(':');
  return { scheme, key_bits: +k, value_bits: +v, start: +start };
}
function spec() {
  const v = P.values();
  const rows = (v.tasks || []).map(r => {
    const e = { task: r.task };
    if (String(r.limit ?? '') !== '') e.limit = +r.limit;
    if (String(r.num_fewshot ?? '') !== '') e.num_fewshot = +r.num_fewshot;
    const a = parseArgs(r.args);
    if (Object.keys(a).length) e.args = a;
    return e;
  });
  return { kind: 'eval', name: v.name, model: v.model || menuModel(), adapter: v.adapter, target: v.target, tasks: rows, probes: v.probes,
           samples: +v.samples, max_new_tokens: +v.max_new_tokens,
           temperature: String(v.temperature ?? '') === '' ? null : +v.temperature, seed: +v.seed,
           quant: v.quant || 'none', kv: kvSpec(v.kv) };
}

// ── charts ───────────────────────────────────────────────────────────────────────────────────────────────────────────
function depthChart(d) {
  const a = d.layer_acc || [];
  if (a.length < 2) return '';
  const W = 300, H = 120, P0 = 26, L = a.length - 1;
  const X = i => P0 + i / L * (W - P0 - 6), Y = v => H - 16 - v * (H - 30);
  let svg = `<svg viewBox="0 0 ${W} ${H}" class="at-chart"><text x="${P0}" y="11" class="at-ct">Accuracy by layer</text>`;
  svg += `<text x="2" y="${Y(1) + 4}" class="at-ax">1</text><text x="2" y="${Y(0)}" class="at-ax">0</text><text x="${W - 6}" y="${H - 2}" text-anchor="end" class="at-ax">layer ${L + 1}</text>`;
  svg += `<line x1="${P0}" y1="${H - 16}" x2="${W - 6}" y2="${H - 16}" class="at-axl"/>`;
  for (const [k, lab] of [['first', 'first'], ['settled', 'settled']]) {
    if (d[k] == null) continue;
    const x = X(d[k] * L).toFixed(1);
    svg += `<line x1="${x}" y1="15" x2="${x}" y2="${H - 16}" class="at-forkl"/><text x="${(+x + 3).toFixed(1)}" y="${k === 'first' ? 23 : 33}" class="at-ax">${lab}</text>`;
  }
  svg += `<path d="${a.map((v, i) => `${i ? 'L' : 'M'}${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join('')}" fill="none" stroke="var(--nx-teal)" stroke-width="1.6"/>`;
  return svg + '</svg>';
}

// ── the module ───────────────────────────────────────────────────────────────────────────────────────────────────────
export function mountSalon() {
  const stops = [], section = signal(store('salon.sec') || 'what');
  P = fieldSet(FIELDS, { name: 'salon', ctx: () => ({ fw: 'torch' }) });
  const cur = signal(null), ev = signal([]), status = signal(null), jobSpec = signal(null), res = signal(null);
  const checkResult = signal(null), starting = signal(false), cmpSel = signal([]), cmp = signal(null);
  let loadedFor = null, offset = 0, pulling = false, wanted = 0;

  if (!cat.value) loadCatalog();
  if (!targets.value) api('/api/train/targets').then(r => { targets.value = r; }, () => {});
  stops.push(effect(() => { store('salon.sec', section.value); }));

  // adapter choices follow the chosen run; choosing a run also names its base model
  stops.push(effect(() => {
    const id = P.get('run');
    if (!id) { runAdapters.value = []; return; }
    api(`/api/train/job?id=${encodeURIComponent(id)}&since=0`).then(r => {
      if (P.get('run') !== id) return;
      const evs = r.events || [], list = [];
      for (const e of evs) if (e.kind === 'artifact' && e.role === 'adapter') list.push(['Final adapter', e.path]);
      const seen = new Set();
      for (const e of evs) if (e.kind === 'checkpoint' && !seen.has(e.step)) { seen.add(e.step); list.push([`Checkpoint · step ${e.step}${e.optimizer ? '' : ' · weights only'}`, e.path]); }
      runAdapters.value = list;
      const have = P.get('adapter');
      if (list.length && !list.some(x => x[1] === have)) P.set('adapter', list[0][1]);
      if (r.spec?.model) P.set('model', r.spec.model);
    }, () => { runAdapters.value = []; });
  }));
  stops.push(effect(() => {   // "Evaluate…" in ATELIER
    const p = PRE.value;
    if (!p) return;
    PRE.value = null;
    P.set('model', p.model || '');
    P.set('run', p.job || '');
    P.set('adapter', p.path || '');
    section.value = 'what';
  }));

  // the spec as the backend would run it: errors in plain words, warnings
  stops.push(effect(() => {
    const s = spec();
    const t = setTimeout(() => api('/api/evals/check', { spec: s }).then(r => { checkResult.value = r; }, e => { checkResult.value = { errors: [String(e.message || e)], warnings: [] }; }), 300);
    return () => clearTimeout(t);
  }));

  // ── following a run through the `jobs` topic ──────────────────────────────────────────────────────────────────
  const pull = async id => {
    if (pulling) return;
    pulling = true;
    try {
      while (loadedFor === id && wanted > offset || (offset === 0 && loadedFor === id && !status.value)) {
        const r = await api(`/api/train/job?id=${encodeURIComponent(id)}&since=${offset}`);
        if (loadedFor !== id) return;
        wanted = Math.max(wanted, r.offset);
        offset = r.offset;
        if (r.events.length) ev.value = [...ev.value, ...r.events];
        status.value = r.status;
        if (r.spec) jobSpec.value = r.spec;
        if (!r.events.length) break;
      }
    } catch (e) { console.error("salon pull", e); }
    pulling = false;
  };
  const loadResults = id => api(`/api/evals/results?id=${encodeURIComponent(id)}&limit=1`).then(r => { if (loadedFor === id) res.value = r.results; status.value = r.status; }, () => {});
  stops.push(effect(() => {
    const id = cur.value, row = evalRuns().find(r => r.id === id);
    if (!id) return;
    if (loadedFor !== id) { loadedFor = id; offset = 0; wanted = 0; pulling = false; ev.value = []; res.value = null; status.value = null; jobSpec.value = null; loadResults(id); }
    wanted = Math.max(wanted, row?.ev || 0);
    if (row && row.ev > offset) pull(id);
    else if (!status.value) pull(id);
  }));
  stops.push(effect(() => {   // a finished task, or the end of the run: read results.json
    const n = ev.value.filter(e => ['metric', 'done', 'stopped', 'error'].includes(e.kind)).length;
    if (n && loadedFor) loadResults(loadedFor);
  }));
  stops.push(effect(() => { if (!cur.value && evalRuns().length) cur.value = evalRuns()[0].id; }));

  const progress = () => {
    const evs = ev.value, done = new Set();
    let ph = null, end = null, err = null;
    for (const e of evs) {
      if (e.kind === 'phase') ph = e; else if (e.kind === 'metric') done.add(e.task);
      else if (e.kind === 'done' || e.kind === 'stopped') end = e; else if (e.kind === 'error') err = e;
    }
    return { ph, done: done.size, end, err, samples: evs.filter(e => e.kind === 'sample').slice(-3) };
  };
  const live = () => LIVE.has((evalRuns().find(r => r.id === cur.value) || status.value || {}).state);
  const total = () => (jobSpec.value?.tasks || []).length || 1;
  const frac = () => {
    const p = progress(), part = p.ph?.total && p.ph.task ? p.ph.done / p.ph.total : 0;
    return p.end ? 1 : Math.min(1, (p.done + (live() ? part : 0)) / total());
  };

  const start = async () => {
    starting.value = true;
    try {
      const r = await api('/api/evals/start', { spec: spec() });
      if (r.errors?.length) toast({ kind: 'err', text: r.errors.join(' · ') });
      else { for (const w of r.warnings || []) toast({ kind: 'warn', text: w }); toast({ kind: 'ok', text: `Started ${r.job.name}` }); cur.value = r.job.id; }
    } catch (e) { toast({ kind: 'err', text: String(e.message || e) }); }
    starting.value = false;
  };
  const stop = () => cur.value && api('/api/train/stop', { id: cur.value }).catch(() => {});

  // ── pane: what is evaluated ────────────────────────────────────────────────────────────────────────────────────
  const whatPane = el('div', { class: 'at-stagebody' }, P.view('what'));
  const modelNode = whatPane.querySelector('.f-l');
  modelNode?.insertBefore(cardButton(() => P.get('model') || menuModel()), modelNode.querySelector('.f-reset'));

  // ── pane: tasks ─────────────────────────────────────────────────────────────────────────────────────────────────
  const selected = n => (P.get('tasks') || []).some(r => r.task === n);
  const toggle = (t, on) => {
    const rows = P.rowsOf('tasks');
    if (on && !selected(t.task)) P.addRow('tasks', { task: t.task, limit: '', num_fewshot: '', args: (t.params || []).map(p => `${p.key}=${p.default}`).join(', ') });
    if (!on) P.setRows('tasks', rows.filter(r => r.task !== t.task));
  };
  const groups = reactive(() => {
    const ts = cat.value?.tasks || [];
    const fetched = t => /lm-evaluation-harness/.test(t.source_url || '');
    return [['Built-in', ts.filter(t => t.source === 'builtin')], ['Mine', ts.filter(t => t.source === 'user' && !fetched(t))], ['Fetched', ts.filter(t => t.source === 'user' && fetched(t))]]
      .filter(([, l]) => l.length).map(([name, tasks]) => ({ name, tasks }));
  });
  const taskRow = ti => {
    const t = () => ti.value, bad = () => !!t().needs || (t().errors || []).length > 0;
    return el('tr', { class: () => 'sl-t' + (bad() ? ' off' : '') },
      el('td', null, el('input', { type: 'checkbox', '.checked': () => selected(t().task), '.disabled': bad,
        'aria-label': () => 'Select ' + t().task, onchange: e => toggle(t(), e.target.checked),
        'data-tip': () => t().needs ? `Needs ${t().needs}` : (t().errors || []).join(' · ') })),
      el('td', { class: 'sl-tn', 'data-tip': () => t().info || t().title }, () => t().task),
      el('td', null, () => t().output_type.replaceAll('_', ' ')),
      el('td', { class: 'p7-path' }, () => [t().dataset, t().config].filter(Boolean).join(' · ')),
      el('td', null, () => [t().scorer, ...(t().metrics || [])].filter(Boolean).join(' · ')),
      el('td', null, () => String(t().num_fewshot || 0)),
      el('td', null, () => t().source === 'user' ? el('button', { class: 'b sm quiet', onclick: () => editTask(t().task) }, 'Edit') : null));
  };
  const tasksPane = el('div', { class: 'at-stagebody p7-tasks' },
    el('div', { class: 'at-row' },
      el('button', { class: 'b sm open', 'data-tip': 'Pull a task by name from the lm-evaluation-harness repository, preview it, then add it to Mine', onclick: fetchDialog }, 'Fetch…'),
      el('button', { class: 'b sm open', 'data-tip': 'Define a task of your own: dataset, prompt, target, scorer', onclick: () => editTask('') }, 'New task…'),
      el('span', { class: 'p7-task-model' }, () => P.get('model') || menuModel() || 'Choose a model from the Menu'),
      el('button', { class: 'b sm run', '.disabled': () => starting.value || !(P.get('tasks') || []).length,
        'data-tip': 'Start this evaluation; it queues behind any running training or evaluation', onclick: start }, 'Evaluate')),
    el('div', { class: 'p7-task-split' },
      el('div', { class: 'p7-content' },
        el('table', { class: 'p7-table p7-task-table' },
          el('thead', null, el('tr', null, [['Select', 'Tick to add this task to the selected rows'], ['Task', 'The task id as the scorer and results record it'],
            ['Method', 'How answers are scored: generation, multiple-choice likelihood or likelihood of a target'],
            ['Dataset', 'The Hub dataset and configuration the rows come from'], ['Metrics', 'The task\'s metric names'], ['Shots', 'Worked examples included in each prompt'], ['', '']]
            .map(([x, tip]) => el('th', { 'data-tip': tip || null }, x)))),
          each(groups, g => g.name, (g, i, item) => el('tbody', null,
            el('tr', { class: 'p7-task-group' }, el('th', { colspan: 7 }, () => item.value.name)),
            each(() => item.value.tasks, t => t.task, (t, j, ti) => taskRow(ti))))),
        () => cat.value ? null : el('div', { class: 'at-muted' }, 'Reading tasks…')),
      el('div', { class: 'p7-task-selection' }, P.view('tasks'))));

  // ── dialogs: fetch, edit ────────────────────────────────────────────────────────────────────────────────────────
  function fetchDialog() {
    openDialog('sl-fetch', { title: 'Fetch a task', build: (body, sc, dlg) => {
      dlg.style.setProperty('--dw', '640px');
      const name = el('input', { class: 'in', placeholder: 'task name as the harness lists it, e.g. sciq' }), got = signal(null), busy = signal(false);
      const run = async save => {
        busy.value = true;
        try { got.value = await api('/api/evals/fetch', { name: name.value, save }); if (got.value.saved) { toast({ kind: 'ok', text: `Added ${got.value.saved.task} to Mine` }); loadCatalog(); } }
        catch (e) { got.value = { errors: [String(e.message || e)], warnings: [] }; }
        busy.value = false;
      };
      name.addEventListener('keydown', e => { if (e.key === 'Enter') run(false); });
      const view = () => {
        const g = got.value;
        if (!g) return null;
        const t = g.task || {}, b = t.bistro || {};
        return el('div', { class: 'sl-fetch' },
          (g.errors || []).map(x => el('div', { class: 'at-err' }, x)),
          t.task ? el('div', { class: 'at-kv' }, ...[['task', t.task], ['dataset', [t.dataset_path || b.local_file, t.dataset_name].filter(Boolean).join(' · ')], ['output', t.output_type], ['scorer', b.scorer]]
            .flatMap(([k, v]) => [el('span', null, k), el('b', null, v || '—')])) : null,
          t.needs ? el('div', { class: 'at-err' }, `It needs code from the lm-evaluation-harness (${t.needs} pack), so it cannot run here and cannot be added.`) : null,
          (g.warnings || []).filter(w => !t.needs).map(x => el('div', { class: 'at-warn' }, x)),
          t.task && !t.needs && !(g.errors || []).length ? el('div', { class: 'at-row' }, el('button', { class: 'b sm primary', onclick: () => run(true) }, 'Add to Mine')) : null);
      };
      body.append(el('div', { class: 'at-row' }, name, el('button', { class: 'b sm', '.disabled': () => busy.value || false, onclick: () => run(false) }, () => (busy.value ? 'Fetching…' : 'Fetch'))), view);
      sc.add(() => dispose(body));
      name.focus();
    } });
  }

  const EDIT = [
    { key: 'task', label: 'Name', type: 'text', default: '', stage: 'e', note_key: 'salon.task-name', info: 'The task id: letters, digits, `_`, `-` and `.`' },
    { key: 'dataset', label: 'Dataset', type: 'dataset', default: '', stage: 'e', wide: true, placeholder: 'org/dataset, or a local .jsonl / .json / .csv / .parquet file',
      info: 'A Hub dataset id, or a file on this computer (one row per line for .jsonl)' },
    { key: 'dataset_name', label: 'Config', type: 'text', default: '', stage: 'e', info: 'The dataset\'s configuration name, if it has several' },
    { key: 'test_split', label: 'Split', type: 'text', default: 'test', stage: 'e', info: 'Which split of a Hub dataset to evaluate' },
    { key: 'output_type', label: 'Output', type: 'select', default: 'generate_until', stage: 'e', info: 'Generate text and score it, choose among options by likelihood, or score the likelihood of the target',
      choices: [['Generate text', 'generate_until'], ['Choose among options', 'multiple_choice'], ['Likelihood of target', 'loglikelihood']] },
    { key: 'doc_to_text', label: 'Prompt', type: 'textarea', default: '{{question}}', stage: 'e', wide: true, lines: 3, info: 'A template over the dataset columns: `{{column}}` inserts one' },
    { key: 'doc_to_target', label: 'Target', type: 'text', default: 'answer', stage: 'e', wide: true, info: 'A column name or a template: the answer to compare with. For options, the right option\'s index or text.' },
    { key: 'doc_to_choice', label: 'Options', type: 'text', default: '', stage: 'e', wide: true, when: { output_type: ['multiple_choice'] },
      info: 'A column holding the options, a template, or a JSON list such as `["yes", "no"]`' },
    { key: 'scorer', label: 'Scorer', type: 'select', default: 'exact', stage: 'e', info: 'How an answer is scored: exact text, contains, regex group, last number, metre, or likelihood choice',
      choices: x => (x.get('output_type') === 'multiple_choice' ? [['Likelihood choice', 'choice'], ['Minimal pair', 'pair']] : [['Exact', 'exact'], ['Contains', 'contains'], ['Regex', 'regex'], ['Number', 'number'], ['Metre', 'meter']]) },
    { key: 'scorer_args', label: 'Scorer arguments', type: 'text', default: '', stage: 'e', placeholder: '{"pattern": "(\\\\d+)"}',
      info: 'JSON. `regex`: pattern, group. `meter`: meter, feet, lines (or the same as dataset columns). `exact`: ignore_case.' },
    { key: 'max_gen_toks', label: 'Max new tokens', type: 'number', default: 128, stage: 'e', min: 1, step: 16, when: { output_type: ['generate_until'] }, info: 'Length of a generated answer' },
  ];
  const fromTask = t => {
    const b = t.bistro || {}, c = t.doc_to_choice;
    return { task: t.task, dataset: b.local_file || t.dataset_path || '', dataset_name: t.dataset_name || '', test_split: t.test_split || t.validation_split || 'test',
             output_type: t.output_type, doc_to_text: t.doc_to_text, doc_to_target: t.doc_to_target, doc_to_choice: Array.isArray(c) ? JSON.stringify(c) : (c || ''),
             scorer: b.scorer, scorer_args: b.scorer_args && Object.keys(b.scorer_args).length ? JSON.stringify(b.scorer_args) : '', max_gen_toks: (t.generation_kwargs || {}).max_gen_toks || 128 };
  };
  const toTask = (v, base) => {
    const t = { ...base, task: v.task, output_type: v.output_type, doc_to_text: v.doc_to_text, doc_to_target: v.doc_to_target }, b = { ...(base.bistro || {}), scorer: v.scorer };
    for (const k of ['dataset_path', 'dataset_name', 'test_split', 'validation_split', 'doc_to_choice']) delete t[k];
    delete b.local_file; delete b.scorer_args;
    if (/^(\/|~|\.{1,2}\/)|\.(jsonl?|csv|tsv|parquet)$/i.test(v.dataset.trim())) b.local_file = v.dataset.trim();
    else { t.dataset_path = v.dataset.trim(); t.test_split = v.test_split; if (v.dataset_name) t.dataset_name = v.dataset_name; }
    if (v.scorer_args.trim()) b.scorer_args = JSON.parse(v.scorer_args);
    if (v.output_type === 'multiple_choice' && v.doc_to_choice.trim()) t.doc_to_choice = v.doc_to_choice.trim().startsWith('[') ? JSON.parse(v.doc_to_choice) : v.doc_to_choice.trim();
    if (v.output_type === 'generate_until') t.generation_kwargs = { ...(base.generation_kwargs || {}), max_gen_toks: +v.max_gen_toks || 128 };
    t.metadata = base.metadata || { title: v.task };
    t.bistro = b;
    return t;
  };
  async function editTask(name) {
    let base = {}, init = {};
    if (name) {
      try { const r = await api('/api/evals/task?name=' + encodeURIComponent(name)); base = r.task; init = fromTask(r.task); }
      catch (e) { toast({ kind: 'err', text: String(e.message || e) }); return; }
    }
    openDialog('sl-edit', { title: name ? 'Edit task' : 'New task', build: (body, sc, dlg, close) => {
      dlg.style.setProperty('--dw', '1040px');
      const E = fieldSet(EDIT, { name: 'salon-edit' });
      E.reset(init);
      const pv = signal(null), msg = signal('');
      const build = () => { try { msg.value = ''; return toTask(E.values(), base); } catch (e) { msg.value = 'Arguments are not valid JSON: ' + e.message.replace(/^JSON\.parse: /, ''); return null; } };
      const stopPv = effect(() => {   // validation and the first rendered row, from the backend
        const t = build();
        if (!t) { pv.value = null; return; }
        const timer = setTimeout(() => api('/api/evals/preview', { task: t }).then(r => { pv.value = r; }, e => { pv.value = { errors: [String(e.message || e)], warnings: [] }; }), 350);
        return () => clearTimeout(timer);
      });
      const save = async () => {
        const t = build();
        if (!t) return;
        try { const r = await api('/api/evals/task', { save: t }); cat.value = { ...cat.value, tasks: r.tasks }; toast({ kind: 'ok', text: `Saved ${r.saved.task}` }); close(); }
        catch (e) { pv.value = { ...(pv.value || {}), errors: [String(e.message || e)] }; }
      };
      const del = async () => { try { const r = await api('/api/evals/task', { delete: name }); cat.value = { ...cat.value, tasks: r.tasks }; P.setRows('tasks', P.rowsOf('tasks').filter(x => x.task !== name)); close(); } catch (e) { toast({ kind: 'err', text: String(e.message || e) }); } };
      const right = el('div', { class: 'sl-pv nx-scroll' },
        () => [msg.value ? el('div', { class: 'at-err' }, msg.value) : null, ...((pv.value?.errors) || []).map(x => el('div', { class: 'at-err' }, x)), ...((pv.value?.warnings) || []).map(x => el('div', { class: 'at-warn' }, x))],
        () => { const r = pv.value?.row; if (!r) return !pv.value && !msg.value ? el('div', { class: 'at-muted' }, 'Reading the first row…') : null;
          return el('div', { class: 'sl-row' }, el('div', { class: 'nx-page-t' }, `First row · ${pv.value.source || ''}${pv.value.total ? ' · ' + pv.value.total + ' rows' : ''}`),
            el('div', { class: 'at-sample' }, el('div', { class: 'at-sk' }, 'prompt'), el('div', { class: 'at-sv sl-full' }, r.prompt),
              ...(r.choices ? [el('div', { class: 'at-sk' }, 'options'), el('div', { class: 'at-sv sl-full' }, r.choices.map((c, i) => `${i === r.gold ? '✓' : '·'} ${c}`).join('\n'))] : []),
              el('div', { class: 'at-sk' }, 'target'), el('div', { class: 'at-sv sl-full' }, Array.isArray(r.target) ? r.target.join(' | ') : String(r.target)),
              el('div', { class: 'at-sk' }, 'columns'), el('div', { class: 'at-sv sl-full' }, r.columns.join(', ')))); });
      body.append(el('div', { class: 'sl-edit' }, el('div', { class: 'sl-ef nx-scroll' }, E.view('e')), right),
        el('div', { class: 'at-row sl-foot' }, el('button', { class: 'b sm primary', onclick: save }, 'Save'),
          name ? el('button', { class: 'b sm stop', onclick: del }, 'Delete') : null, el('button', { class: 'b sm ghost', onclick: close }, 'Cancel')));
      sc.add(() => { stopPv(); E.dispose(); dispose(body); });
    } });
  }

  // ── pane: options and the check ───────────────────────────────────────────────────────────────────────────────
  const optionsPane = el('div', { class: 'at-stagebody' }, P.view('options'));
  const note = el('div', { class: 'sl-chk' }, () => [...((checkResult.value?.errors) || []).map(x => el('div', { class: 'at-err' }, x)), ...((checkResult.value?.warnings) || []).map(x => el('div', { class: 'at-warn' }, x))]);

  // ── pane: compare ─────────────────────────────────────────────────────────────────────────────────────────────
  const finished = () => evalRuns().filter(r => !LIVE.has(r.state) && r.state !== 'error');
  const tick = id => cmpSel.update(a => (a.includes(id) ? a.filter(x => x !== id) : [...a, id]));
  stops.push(effect(() => {
    const ids = cmpSel.value;
    if (ids.length < 2) { cmp.value = null; return; }
    api('/api/evals/compare', { ids }).then(r => { if (cmpSel.value === ids) cmp.value = r; }, e => toast({ kind: 'err', text: String(e.message || e) }));
  }));
  const comparePane = el('div', { class: 'at-stagebody' },
    () => (finished().length ? null : el('div', { class: 'at-muted' }, 'No finished evaluations yet')),
    each(finished, r => r.id, (r, i, item) => el('label', { class: 'sl-pick' },
      el('input', { type: 'checkbox', '.checked': () => cmpSel.value.includes(item.value.id), onchange: () => tick(item.value.id) }),
      el('span', { class: 'sl-pn' }, () => item.value.name || item.value.id), el('span', { class: 'at-job-t' }, () => when(item.value.id)))),
    () => (cmpSel.value.length === 1 ? el('div', { class: 'at-muted' }, 'Tick one more run') : null));

  // ── pane: scan verse ──────────────────────────────────────────────────────────────────────────────────────────
  const V = fieldSet([
    { key: 'text', label: 'Lines', type: 'textarea', default: '', stage: 'v', wide: true, lines: 7, placeholder: 'one line of verse per line',
      info: 'Calliope-ts reads each line for its metre, number of feet and stress pattern, using the lines around it.' },
    { key: 'meter', label: 'Metre asked', type: 'select', default: '', stage: 'v', info: 'Optional: mark lines that scan as this metre with the feet below', choices: [['Any', ''], ...METERS.map(m => [m, m])] },
    { key: 'feet', label: 'Feet', type: 'number', default: 0, stage: 'v', min: 0, max: 8, step: 1, when: { meter: { not: [''] } } },
  ], { name: 'salon-verse' });
  const scanned = signal(null);
  const scan = async () => {
    const v = V.values();
    try { scanned.value = await api('/api/evals/scan', { text: v.text, meter: v.meter || undefined, feet: v.meter ? +v.feet : undefined }); }
    catch (e) { toast({ kind: 'err', text: String(e.message || e) }); }
  };
  const versePane = el('div', { class: 'at-stagebody' }, V.view('v'),
    el('div', { class: 'at-row' }, el('button', { class: 'b sm', 'data-tip': 'Scan the lines with Calliope-ts; nothing is sent to a model', onclick: scan }, 'Scan')),
    () => scanned.value ? el('div', { class: 'sl-scan' }, scanned.value.share != null ? el('div', { class: 'at-muted' }, `${Math.round(scanned.value.share * 100)}% of lines match`) : null,
      ...scanned.value.lines.map(l => scanLine(l))) : null);

  // ── the stage: the run, or the comparison ─────────────────────────────────────────────────────────────────────
  const taskCard = (tr, id) => {
    const ck = id + '|' + tr.key;
    if (!CARD.has(ck)) CARD.set(ck, { open: signal(false), items: signal(null), scans: signal({}) });
    const { open, items, scans } = CARD.get(ck);
    const loadItems = async () => {
      open.value = !open.value;
      if (!open.value || items.value) return;
      try {
        const r = await api(`/api/evals/results?id=${encodeURIComponent(id)}&task=${encodeURIComponent(tr.key)}&limit=20`);
        items.value = r.items;
        if (tr.scorer === 'meter') for (const it of r.items) {
          const m = String(it.prompt).match(/(\w+) meter with exactly (\w+) feet/i);
          api('/api/evals/scan', { text: it.output || '', meter: m?.[1]?.toLowerCase(), feet: m ? NUM[m[2].toLowerCase()] || +m[2] || undefined : undefined })
            .then(s => scans.update(o => ({ ...o, [it.i]: s })), () => {});
        }
      } catch (e) { toast({ kind: 'err', text: String(e.message || e) }); }
    };
    const cal = tr.probes?.calibration, dep = tr.probes?.depth;
    return el('div', { class: 'sl-card' },
      el('div', { class: 'at-row' }, el('span', { class: 'sl-tn' }, tr.key), el('span', { class: 'at-tag' }, tr.output_type.replace('_', ' ')),
        el('span', { class: 'at-tag', 'data-tip': tr.total_rows ? `${tr.n} of ${tr.total_rows} rows of ${tr.split}` : '' }, `${tr.n}${tr.total_rows ? ' / ' + tr.total_rows : ''} rows`),
        tr.num_fewshot ? el('span', { class: 'at-tag' }, `${tr.num_fewshot}-shot`) : null, tr.stopped ? el('span', { class: 'at-tag bad' }, 'stopped') : null,
        el('span', { class: 'at-job-t' }, `${tr.seconds} s`)),
      el('div', { class: 'sl-m' }, ...Object.entries(tr.metrics).flatMap(([m, v]) => [
        el('span', { 'data-tip': metricTip(m) }, m),
        el('b', { 'data-tip': 'Mean and standard error over the scored rows' }, `${f3(v.value)} ± ${f3(v.stderr)}`),
        el('i', { 'data-tip': 'Scored rows in this reading' }, `n ${v.n}`)])),
      cal ? el('div', { class: 'sl-m', 'data-tip': 'Calibration of the answer probabilities' },
        ...[['ECE', cal.ece, cal.ece_stderr, 'Expected calibration error: lower is better'], ['margin', cal.margin, cal.margin_stderr, 'Mean probability gap between the top two options'], ['confidence', cal.confidence, null, 'Mean probability of the chosen option']]
          .flatMap(([k, v, se, tip]) => [el('span', { 'data-tip': tip }, k), el('b', null, se != null ? `${f3(v)} ± ${f3(se)}` : f3(v)), el('i', null, `n ${cal.n}`)])) : null,
      dep && dep.first != null ? el('div', { class: 'sl-m' }, el('span', { 'data-tip': 'Mean share of depth at which the right answer first outranks the others' }, 'depth · first'), el('b', null, `${f3(dep.first)} ± ${f3(dep.first_stderr)}`), el('i', null, `n ${dep.n_resolved}`),
        el('span', { 'data-tip': 'Share of depth after which it stays ahead' }, 'depth · settled'), el('b', null, `${f3(dep.settled)} ± ${f3(dep.settled_stderr)}`), el('i', null, ''),
        el('span', { 'data-tip': 'Rows the final layer answers correctly' }, 'resolved'), el('b', null, f3(dep.resolved)), el('i', null, `n ${dep.n}`)) : null,
      dep && dep.layer_acc ? el('div', { html: depthChart(dep) }) : null,
      el('button', { class: 'b sm ghost sl-open', type: 'button', 'data-tip': 'Read the rows kept in full for this task: prompt, output, reference and score',
        onclick: loadItems }, () => (open.value ? 'Hide samples' : 'Samples')),
      () => (open.value ? el('div', { class: 'sl-items' }, items.value ? (items.value.length ? items.value.map(it => itemView(it, scans.value[it.i])) : el('div', { class: 'at-muted' }, 'No samples kept')) : el('div', { class: 'at-muted' }, 'Reading…')) : null));
  };
  const itemView = (it, sc) => el('div', { class: 'at-sample sl-it' },
    el('div', { class: 'at-sk' }, 'prompt'), el('div', { class: 'at-sv sl-full' }, it.prompt),
    el('div', { class: 'at-sk' }, 'output'), el('div', { class: 'at-sv sl-full' }, it.output ?? (it.choices ? `${it.choices[it.pred]}` : '')),
    el('div', { class: 'at-sk' }, it.choices ? 'gold' : 'reference'), el('div', { class: 'at-sv sl-full' }, it.choices ? String(it.choices[it.gold]) : Array.isArray(it.reference) ? it.reference.join(' | ') : String(it.reference ?? '')),
    el('div', { class: 'at-sk' }, 'score'), el('div', { class: 'at-sv' }, Object.entries(it).filter(([k]) => k === 'score' || k.startsWith('score_')).map(([k, v]) => `${k.replace('score_', '')} ${f3(v)}`).join(' · ')),
    ...(sc ? [el('div', { class: 'at-sk' }, 'scan'), el('div', { class: 'sl-scan' }, ...sc.lines.map(l => scanLine(l)))] : []));
  function scanLine(l) {
    return el('div', { class: 'sl-sl' }, el('span', { class: 'sl-sline' }, l.line || ' '),
      el('span', { class: 'at-tag' + (l.matches === true ? ' ok' : l.matches === false ? ' bad' : ' on'), 'data-tip': `${l.syllables} syllables${l.unknown?.length ? ' · guessed: ' + l.unknown.join(', ') : ''}${l.stress ? ' · ' + l.stress : ''}` },
        l.meter ? `${l.meter} · ${l.feet} ft` : `${l.syllables} syl`), el('span', { class: 'at-job-t', 'data-tip': 'How certain the scanner is of that reading (0 to 1)' }, f3(l.fit)));
  }

  const runView = el('div', { class: 'at-run' },
    el('div', { class: 'at-status' },
      el('span', { class: () => 'at-state ' + (status.value?.state || ''), 'data-tip': 'State from the evaluation job\'s own event stream' }, () => status.value?.state || ''),
      el('b', null, () => status.value?.name || ''),
      () => (progress().ph && live() ? el('span', { class: 'at-muted' }, clean(progress().ph.text)) : null),
      () => (progress().err ? el('div', { class: 'at-err at-wide' }, clean(progress().err.text)) : null)),
    () => (cur.value && (live() || progress().end) ? el('div', { class: 'sl-bar', 'data-tip': () => `${progress().done} of ${total()} tasks` }, el('i', { style: () => ({ width: Math.round(frac() * 100) + '%' }) })) : null),
    () => (live() && progress().samples.length ? el('div', { class: 'sl-live' }, progress().samples.map(s => el('div', { class: 'at-sample' }, el('div', { class: 'at-sk' }, s.task), el('div', { class: 'at-sv' }, `${String(s.output).slice(0, 160)}  →  ${f3(s.score)}`)))) : null),
    el('div', { class: 'sl-cards' }, each(() => Object.values(res.value?.tasks || {}), t => t.key, (t, i, item) => el('div', { class: 'sl-slot' }, () => taskCard(item.value, cur.value))),
      () => (!cur.value ? el('div', { class: 'at-muted' }, 'No evaluation run yet') : null)),
    el('div', { class: 'nx-pane-t' }, 'Runs'),
    el('div', { class: 'at-jobs' }, each(evalRuns, r => r.id, (r, i, item) => el('button', { type: 'button', class: () => 'at-job sl-job' + (item.value.id === cur.value ? ' on' : ''),
      'data-tip': () => `Evaluation job ${item.value.id} · ${item.value.state}${item.value.name ? ' · ' + item.value.name : ''}`, onclick: () => { cur.value = item.value.id; } },
      el('span', { class: () => 'at-state ' + (item.value.state || '') }, () => item.value.state || '?'), el('span', { class: 'at-job-n' }, () => item.value.name || item.value.id), el('span', { class: 'at-job-t' }, () => when(item.value.id)))),
      () => (evalRuns().length ? null : el('div', { class: 'at-muted' }, 'No runs yet'))));
  const cell = (c, base) => {
    if (!c) return el('span', { class: 'sl-c' }, '—');
    const d = base && c !== base ? c.value - base.value : null, se = Math.hypot(c.stderr || 0, base?.stderr || 0);
    const big = d != null && Math.abs(d) > 2 * se && Math.abs(d) > 1e-9;
    return el('span', { class: 'sl-c' + (big ? (d > 0 ? ' up' : ' dn') : '') }, `${f3(c.value)}`, c.stderr != null ? el('i', null, ` ±${f3(c.stderr)}`) : null,
      d != null ? el('em', { 'data-tip': big ? 'Differs from the first run by more than twice the combined standard error' : 'Within the combined standard error of the first run' }, ` ${big ? (d > 0 ? '▲' : '▼') : '≈'} ${d >= 0 ? '+' : ''}${f3(d)}`) : null);
  };
  const compareView = el('div', { class: 'sl-cmp nx-scroll' }, () => {
    const c = cmp.value;
    if (!c) return el('div', { class: 'at-muted' }, 'Tick two or more finished runs');
    const style = { gridTemplateColumns: `minmax(0, 1.4fr) ${c.runs.map(() => 'minmax(0, 1fr)').join(' ')}` };
    return el('div', { class: 'sl-ct' }, el('div', { class: 'sl-cr head', style }, el('span', null, 'Task · metric'), c.runs.map(r => el('span', { 'data-tip': `${r.model}${r.adapter ? ' + ' + r.adapter : ''} · ${r.target}` }, r.name || r.id))),
      c.rows.flatMap(row => Object.entries(row.metrics).map(([m, cells]) => el('div', { class: 'sl-cr', style }, el('span', { class: 'sl-cn' }, `${row.task} · ${m}`), c.runs.map((r, i) => cell(cells[r.id], i ? cells[c.runs[0].id] : null))))));
  });

  const startB = el('button', { class: 'b primary', '.disabled': () => starting.value || (checkResult.value?.errors || []).length > 0,
    'data-tip': () => ((checkResult.value?.errors || []).join(' · ') || 'Start this evaluation (it waits its turn if another run is using the device)') }, 'Evaluate ▶');
  startB.onclick = start;
  const stopB = el('button', { class: 'b stop', hidden: () => !live(), onclick: stop, 'data-tip': 'Stop after the current row; what is scored is kept' }, 'Stop ■');
  const stage = el('section', { class: 'nx-stage at-stage' },
    el('div', { class: 'nx-stage-h' }, el('div', { class: 'nx-stage-t' }, () => (section.value === 'compare' ? 'COMPARE' : 'EVALUATION')),
      el('div', { class: 'at-meta' }, () => { const s = spec(); return [s.model || 'no model', s.adapter ? '+ adapter' : '', `${s.tasks.length} task${s.tasks.length === 1 ? '' : 's'}`].filter(Boolean).join(' · '); }),
      el('div', { class: 'nx-insp-sp' }), stopB, startB),
    el('div', { class: 'nx-stage-b at-run' }, el('div', { class: () => (section.value === 'compare' ? 'off' : '') }, runView), el('div', { class: () => (section.value === 'compare' ? '' : 'off') }, compareView)));

  // ── frame: rail, inspector ────────────────────────────────────────────────────────────────────────────────────────
  const rail = el('nav', { class: 'nx-rail' }, STAGES.map(([k, label, g, hint]) => el('button', { class: 'nx-rail-i', 'data-sec': k, 'data-tip': hint, 'data-tiph': label,
    'aria-current': () => (section.value === k ? 'true' : 'false'), onclick: () => { section.value = k; } }, el('span', { class: 'nx-rail-g' }, glyph('al', g)), el('span', { class: 'nx-rail-l' }, label))), el('span', { class: 'nx-rail-sp' }));
  const panes = { what: whatPane, tasks: tasksPane, options: optionsPane, compare: comparePane, verse: versePane };
  const insp = el('section', { class: 'nx-insp at-insp' },
    el('div', { class: 'nx-insp-h' }, el('div', { class: 'nx-insp-t' }, () => STAGES.find(s => s[0] === section.value)[1]), el('div', { class: 'at-hint' }, () => STAGES.find(s => s[0] === section.value)[3])),
    el('div', { class: 'nx-insp-b at-body' }, ...Object.entries(panes).map(([k, p]) => el('div', { class: () => 'sl-pane' + (section.value === k ? '' : ' off') }, p)), note));
  const root = el('div', { class: () => 'nx-mod at' + (section.value === 'tasks' ? ' p7-salon-tasks' : ''), 'data-mod': 'salon' }, rail, insp, stage);
  return { root, sc: null, open: k => { if (panes[k]) section.value = k; }, toggle() {}, dispose() { stops.forEach(s => s()); P.dispose(); V.dispose(); dispose(root); loadedFor = null; } };
}
