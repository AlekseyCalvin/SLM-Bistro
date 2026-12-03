// ATELIER P4: one registry/spec, six stable sections, a run beside the decision being made.
import { S, h, get, set, apply, prop, api, esc, store, debounce, equal } from './core.js';
import { scope, field, displayText } from './controls.js';
import { toast, menu, popover, closePop, openDialog, UI } from './ui.js';
import { onDrop, reveal, pickPaths } from './native.js';
import { glyph as sigil } from './sigils.js';
import { iris, strata, lengths } from './instruments.js';
import { md, typeset } from './md.js';
import { effect, topic } from './rx.js';
import { evaluateFrom } from './salon.js';
import { runView } from './runviews.js';
import { tower, blockIndices, targetNames } from './atelier/tower.js';
import { schedule, scheduleStrip } from './atelier/schedule.js';
import { installStyle } from './atelier/style.js';
import { pages } from './atelier/pages.js';
import { arena } from './atelier/arena.js';
import { parameter } from './atelier/params.js';
import { requestLane } from './atelier/requests.js';
import { runCharts, memoryChart } from './atelier/run_charts.js';
import { machineButton, noteRestoredBackend, watchCompute } from './compute.js';
const BASE = 900000, A = { cat: null, ids: {}, F: {}, method: 'sft', view: null, pin: '', info: null, roles: null, jobs: [], ev: [], offset: 0, job: null, jobSpec: null, jobStatus: null, check: null, components: null, facts: null, budget: null, lengths: null, optimizers: [], curves: null };
const LIVE = new Set(['queued', 'start', 'running', 'load', 'data', 'train', 'stopping', 'provisioning', 'uploading', 'setup', 'downloading', 'preflight', 'validating']);
const SECTIONS = [['method', 'Method', 'S'], ['model', 'Model', 'o'], ['data', 'Data', 'm'], ['steps', 'Steps', 'z'], ['optimizer', 'Optimizer', 'h'], ['output', 'Output', 'n']];
const TYPE = { slider: 'slider', number: 'number', toggle: 'checkbox', select: 'dropdown', combo: 'dropdown', multi: 'checkboxgroup', text: 'textbox', model: 'textbox', dataset: 'textbox', path: 'textbox' };
const byId = id => A.cat?.methods.find(m => m.id === id), idOf = k => A.ids[k], val = k => get(idOf(k));
const put = (k, v) => set(idOf(k), v, { user: true });
const fail = e => String(e?.message || e);
const read = (s = '') => h('div', { class: 'a-read' }, s), values = s => h('div', { class: 'a-values' }, s);
const btn = (label, on, role = 'default', attrs = {}) => h('button', { type: 'button', class: 'b ' + role, 'data-role': role, onclick: on, ...attrs }, label);
const count = v => v == null ? 'unknown' : Number(v).toLocaleString();
const fmt = v => v == null ? 'unknown' : Math.abs(v) > 1e5 || Math.abs(v) < .001 && v ? Number(v).toExponential(2) : Number(v).toLocaleString(undefined, { maximumFractionDigits: 4 });
const copy = async (text, label = 'Copied') => { try {
    await navigator.clipboard.writeText(text);
    toast({ kind: 'ok', text: label });
}
catch {
    toast({ kind: 'err', text: 'Clipboard access was refused.' });
} };
let catalogRead;
function choicesFor(f, fw) { let c = f.choices; if (c && !Array.isArray(c) && typeof c === 'object')
    c = c[fw] || c.torch || Object.values(c)[0]; return typeof c === 'string' ? A.cat.named[c] || [] : c || []; }
function menuModel() { const id = Object.keys(S.comps).find(k => S.comps[k].p?.elem_id === 'nx-model-chooser'), v = id == null ? '' : get(+id); return typeof v === 'string' && !/^(choose|—)/i.test(v) ? v : ''; }
export function spec() {
    const s = { method: A.method };
    for (const f of A.cat?.fields || [])
        s[f.key] = val(f.key);
    s.model = A.pin || menuModel() || '';
    if (A.info?.kind)
        s.data_info = { kind: A.info.kind, roles: { ...A.info.roles, ...A.roles } };
    if (A.fork && s.resume === A.fork.resume)
        Object.assign(s, A.fork);
    return s;
}
function resolve(s) {
    const m = byId(s.method) || { backends: {} }, available = [...(A.cat.targets.local || []), ...(A.cat.targets.remote || []).map(t => ({ ...t, framework: 'torch' }))];
    const explicit = available.find(t => t.id === s.target), order = ['torch:cuda', 'mlx:gpu', 'torch:mps', 'torch:xpu', 'torch:cpu'];
    m.backends = m.backends || {};
    const t = explicit || available.filter(t => m.backends[t.framework]).sort((a, b) => (order.indexOf(a.id) < 0 ? 99 : order.indexOf(a.id)) - (order.indexOf(b.id) < 0 ? 99 : order.indexOf(b.id)))[0];
    return { t, fw: t?.framework || Object.keys(m.backends)[0] };
}
function describe(t) { return t ? `${t.framework === 'mlx' ? 'MLX' : 'PyTorch'} · ${t.remote || t.kind?.toUpperCase() || t.device || ''} · ${t.name || ''}` : 'Choose a supported device'; }
function unavailable(f, s, fw) {
    if (f.key === 'min_lr' && !['cosine', 'linear', ...(fw === 'torch' ? ['rex', 'poly', 'warmup_stable_decay', 'cosine_annealing_with_warmup', 'cosine_annealing_with_warm_restart'] : [])].includes(String(s.scheduler).split(' ')[0])) return 'This schedule has no editable decay floor; choose a decay schedule to set a minimum rate.';
    if (f.key === 'cuda_train_backend') {
        const t = resolve(s).t;
        const isCuda = t?.device === 'cuda' || String(s.target || '').startsWith('colab:') || String(s.target || '').startsWith('runpod:');
        if (!isCuda)
            return 'CUDA training kernels apply on a CUDA GPU (local CUDA, Colab, or RunPod). Choose a Colab or RunPod GPU in Runs on to select Hub kernels or Unsloth.';
    }
    if (f.key === 'keep_optimizer' && fw === 'mlx') return 'MLX saves optimizer state alongside its checkpoints; this switch applies to PyTorch.';
    if (f.fw && !f.fw.includes(fw))
        return `${f.label} runs with ${fw === 'mlx' ? 'PyTorch' : 'MLX'}, not ${fw === 'mlx' ? 'MLX' : 'PyTorch'}; the saved value stays for that backend.`;
    if (f.stage === 'objective' && !byId(s.method).objective.includes(f.key) && !(f.key === 'reward_file' && byId(s.method).objective.includes('rewards')))
        return `${f.label} is not part of ${byId(s.method).label}'s objective.`;
    for (const [k, c] of Object.entries(f.when || {})) {
        const v = k === 'method' ? s.method : s[k];
        if (Array.isArray(c) ? !c.some(x => equal(x, v)) : c.not?.includes(v))
            return `${f.label} does not apply to the current ${A.F[k]?.label || k} choice.`;
    }
    // P6/P1 admission notes: installed ORPO accepts this flag but does not use it.
    if (f.key === 'reward_scaling' && fw === 'mlx')
        return 'The installed MLX ORPO trainer accepts reward scaling but does not implement it.';
    if (['struct_d', 'struct_seed'].includes(f.key) && ['gaws', 'gaws_d'].includes(s.adapter))
        return 'This field controls GPart; the GAWS constructor uses its split setting instead.';
    const op = A.optimizers.find(o => o.id === s.optimizer), supports = op?.supports;
    if (supports && f.key === 'max_grad_norm' && !supports.clip)
        return supports.reason || 'This optimizer does not support external gradient clipping.';
    if (supports && f.key === 'grad_central' && !supports.centralize)
        return supports.reason || 'This optimizer does not support gradient centralisation.';
    if (supports && f.key === 'meta_wrapper' && !supports.wrappers?.length)
        return 'This optimizer does not support an external wrapper.';
    return '';
}
function register() {
    const saved = store('atelier.spec') || {};
    A.method = byId(saved.method) ? saved.method : 'sft';
    A.pin = '';   // the model is the Menu's: a model saved from an earlier session never comes back over it (owner, 2026-11-21)
    A.cat.fields.forEach((f, i) => {
        const id = BASE + i;
        A.ids[f.key] = id;
        A.F[f.key] = f;
        S.comps[id] = { t: TYPE[f.type] || 'textbox', p: { label: displayText(f.label), info: displayText(f.info || ''), value: f.default, interactive: true, visible: true, note_key: 'atelier.' + f.key, placeholder: f.placeholder || '', minimum: f.min, maximum: f.max, step: f.step, choices: choicesFor(f, 'torch'), allow_custom_value: f.type === 'combo', lines: 1 } };
        S.def[id] = f.default;
        if (S.val[id] === undefined)
            S.val[id] = f.key in saved ? saved[f.key] : f.default;
        if (['dataset', 'path', 'model'].includes(f.type))
            S.schema.pickers[id] = { mode: f.type === 'model' ? 'folder' : 'any' };
    });
}
export async function mountAtelier() {
    installStyle();
    const root = h('div', { class: 'nx-mod at4', 'data-mod': 'atelier' }), sc = scope();
    const rail = h('nav', { class: 'nx-rail', 'aria-label': 'Training sections' }), title = h('div', { class: 'nx-insp-t' }), pager = h('div', { class: 'nx-pager a-pager' }), body = h('div', { class: 'nx-insp-b a-page' });
    const budgetHost = h('div', { role: 'button', tabindex: 0, 'aria-label': 'Memory breakdown', 'data-tip': 'Memory parts and their sizes. Click for a full breakdown.' }), sentence = h('div', { class: 'at-sentence', 'aria-label': 'Run sentence' });
    const panel = h('section', { class: 'nx-insp' }, h('div', { class: 'at4-top' }, budgetHost, sentence), h('header', { class: 'nx-insp-h' }, title, pager), body);
    const grip = h('div', { class: 'a-grip', role: 'separator', 'aria-label': 'Settings and run divider', tabindex: 0 });
    const stage = h('section', { class: 'a-run' });
    root.append(rail, panel, grip, stage);
    try {
        if (!A.cat) {
            const catalog = await (catalogRead ||= api('/api/train/catalog'));
            if (!A.cat) { A.cat = catalog; register(); }
        }
    }
    catch (e) {
        catalogRead = null;
        body.append(read('Training core unavailable: ' + fail(e)));
        return { root, sc, dispose: () => sc.dispose(), open: () => { } };
    }
    let disposed = false, current = '', methodKey = '', methodOpen = false, optKey = '', updatingChoices = false;
    function lane(path, options) {
        const q = requestLane({ request: payload => api(path, payload), ...options });
        sc.add(() => q.dispose());
        return q;
    }
    const draftLane = lane('/api/train/draft', { wait: 300, start({ put }) { store('atelier.spec', put); } });
    function saveDraft() { const s = spec(); delete s.data_info; draftLane.set({ put: s }); }
    const fieldNodes = new Map(), sections = new Map(SECTIONS.map(([k]) => [k, []])), sectionButtons = new Map(), dynamic = {};
    const pageCtl = pages(body, pager);
    // A plot click edits a value. Documentation still pins when its prose or
    // label is clicked; the frame must not mistake a dragged SVG for prose.
    body.addEventListener('click', e => {
        if (e.target.closest('svg') && e.target.closest('.ins-tower,.ins-schedule,.ins-iris,.ins-len')) e.stopPropagation();
    });
    sc.add(() => pageCtl.destroy());
    const budget = strata(budgetHost, { compact: true });
    sc.add(() => budget.destroy());
    function unit(...nodes) { return h('div', { class: 'a-unit' }, ...nodes.filter(Boolean)); }
    function grid(keys) { return unit(h('div', { class: 'a-grid' + (keys.length === 1 ? ' a-grid-single' : '') }, ...keys.map(k => makeField(k)).filter(Boolean))); }
    function add(k, name, ...units) { units.forEach(n => { n.dataset.tab = name; }); sections.get(k).push(...units); }
    const named = (name, ...nodes) => { nodes.forEach(n => { n.dataset.tab = name; }); return nodes; };
    function makeField(k) {
        if (fieldNodes.has(k))
            return fieldNodes.get(k);
        const f = A.F[k];
        if (!f || !TYPE[f.type])
            return null;
        const n = field(idOf(k), sc, { wide: f.wide || ['model', 'path', 'dataset', 'multi'].includes(f.type) });
        if (!n)
            return null;
        n.dataset.field = k;
        n.setAttribute('data-note', 'atelier.' + k);
        fieldNodes.set(k, n);
        return n;
    }
    function drawTitle() {
        const secLabel = SECTIONS.find(x => x[0] === current)?.[1] || '';
        if (current !== 'method') {
            title.classList.remove('a-title-toggle');
            title.removeAttribute('role');
            title.removeAttribute('tabindex');
            title.removeAttribute('aria-expanded');
            delete title.dataset.tip;
            title.onclick = null;
            title.onkeydown = null;
            title.textContent = secLabel;
            return;
        }
        const m = byId(A.method);
        title.classList.add('a-title-toggle');
        title.setAttribute('role', 'button');
        title.tabIndex = 0;
        title.setAttribute('aria-expanded', String(methodOpen));
        title.dataset.tip = methodOpen ? 'Click or press Enter to fold the method grid.' : 'Click or press Enter to choose another training method.';
        const toggle = () => { methodOpen = !methodOpen; syncMethodFold(); if (methodOpen) pageCtl.set(sections.get('method'), false); };
        title.onclick = toggle;
        title.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); toggle(); } };
        if (methodOpen) {
            title.replaceChildren(h('span', null, secLabel));
        } else {
            title.replaceChildren(
                h('span', null, secLabel),
                h('span', { class: 'a-title-sep', 'aria-hidden': 'true' }, '·'),
                h('span', { class: 'a-title-method' }, m?.label || A.method),
            );
        }
    }
    function open(next) { next = ({ adapter: 'model', objective: 'method', optimize: 'steps', length: 'steps', run: 'output', memory: 'model', qat: 'model' })[next] || next; if (!sections.has(next))
        next = 'method'; current = next; store('atelier.rail', next); drawTitle(); sectionButtons.forEach((b, k) => b.setAttribute('aria-current', String(k === next))); pageCtl.set(sections.get(next)); }
    { const rh = h('div'); atelierRecipeHead(rh); rail.append(rh); }   // the recipe in use, at the head of the rail
    for (const [k, label, ch] of SECTIONS) {
        const mark = h('span', { class: 'at-mark' }, '○'), b = h('button', { class: 'nx-rail-i', 'data-sec': k, 'aria-current': 'false', onclick: () => open(k) }, h('span', { class: 'nx-rail-g' }, sigil('al', ch)), label, mark);
        rail.append(b);
        sectionButtons.set(k, b);
    }
    // METHOD: folds into the title once chosen; clicking the title or pressing Enter reopens the grid.
    const methodsHost = h('div', { class: 'a-methods' }), objectiveFields = h('div', { class: 'a-grid' });
    const methodGridUnit = named('Method', unit(methodsHost))[0];
    methodGridUnit.classList.add('a-methods-unit');
    const methodSummaryText = read('');
    const methodEmptyUnit = named('Method', unit(methodSummaryText))[0];
    methodEmptyUnit.classList.add('a-method-summary');
    function syncMethodFold() {
        methodGridUnit.classList.toggle('a-folded', !methodOpen);
        const hasDials = (sections.get('method') || []).some(u => u !== methodGridUnit && u !== methodEmptyUnit);
        methodEmptyUnit.classList.toggle('a-folded', methodOpen || hasDials);
        if (current === 'method') drawTitle();
    }
    function methods() {
        methodsHost.replaceChildren();
        for (const fam of A.cat.families) {
            const g = h('div', { class: 'a-family' }, h('div', { class: 'a-family-name', 'data-tip': fam.hint }, fam.label));
            for (const m of A.cat.methods.filter(m => m.family === fam.key)) {
                const b = h('button', { type: 'button', class: 'a-method', 'aria-pressed': String(m.id === A.method), 'data-note': 'atelier.method-' + m.id, 'data-tipmd': m.summary + '\n\nSource: ' + m.source, onclick: () => {
                    methodOpen = false;
                    if (m.id === A.method) { syncMethodFold(); return; }
                    A.method = m.id; A.info = null; methodKey = ''; refresh(); inspectSoon();
                } }, m.label);
                g.append(b);
            }
            methodsHost.append(g);
        }
    }
    function drawObjective(s) {
        if (methodKey === s.method) return;
        methodKey = s.method;
        methods();
        const m = byId(s.method);
        const fs = m.objective.filter(k => k !== 'packing');
        const sampling = ['group_size', 'max_completion', 'gen_temperature', 'importance_level', 'klpo_mc_samples', 'klpo_top_k', 'judge'];
        const rewards = ['rewards', 'reward_weights', 'reward_file'];
        if (fs.includes('rewards')) fs.push('reward_file');
        const objNodes = fs.filter(k => !sampling.includes(k) && !rewards.includes(k)).map(makeField).filter(Boolean);
        objectiveFields.replaceChildren(...objNodes);
        const units = [methodGridUnit];
        if (objNodes.length) {
            const u = unit(objectiveFields);
            u.classList.add('a-method-sub');
            units.push(...named('Method', u));
        }
        const sampleFields = fs.filter(k => sampling.includes(k));
        if (sampleFields.length) {
            const g = grid(sampleFields);
            g.classList.add('a-method-sub');
            g.prepend(h('div', { class: 'a-label' }, 'Sampling'));
            units.push(...named('Method', g));
        }
        const rewardFields = fs.filter(k => rewards.includes(k));
        if (rewardFields.length) {
            const g = grid(rewardFields);
            g.classList.add('a-method-sub');
            units.push(...named('Rewards', g));
        }
        methodSummaryText.textContent = `${m.summary}. No extra method settings — click the title above to switch methods.`;
        units.push(methodEmptyUnit);
        sections.set('method', units);
        syncMethodFold();
        if (current === 'method') pageCtl.set(units, true);
    }
    // MODEL: facts, runs-on choice, actual tower and iris, ordinary exact fields.
    const modelFacts = h('div', { class: 'a-read' }), runtimeFacts = h('div', { class: 'a-read' }), targets = h('div', { class: 'a-targets' });
    const targetMeta = h('div', { class: 'a-read a-target-meta', 'data-note': 'atelier.target_cost' });
    const targetUnit = unit(h('div', { class: 'a-label', 'data-note': 'atelier.target' }, 'Runs on'), targets, targetMeta);
    const twHost = h('div', { 'data-note': 'atelier.target_modules' }), irisHost = h('div', { 'data-note': 'atelier.lora_r' }), selectionRead = h('div', { class: 'a-values' }), selectionNotice = h('div', { class: 'a-note' });
    const tw = tower(twHost, { onInput: p => { for (const [k, v] of Object.entries(p))
            put(k, v); }, onNotice: t => toast({ kind: 'warn', text: t }) });
    sc.add(() => tw.destroy());
    let ir = null;
    const stopIris = () => { ir?.destroy(); ir = null; irisHost.replaceChildren(); };
    body.addEventListener('a-page-before', stopIris);
    body.addEventListener('a-page-after', () => { if (irisHost.getBoundingClientRect().width < 40)
        return; const s = spec(); ir = iris(irisHost, { value: { max: 256, alphaMax: 512, rank: s.lora_r, alpha: s.lora_alpha, dropout: s.lora_dropout, rs: A.fw === 'torch' && s.rslora }, onInput: p => { for (const [k, v] of Object.entries(p))
            put({ rank: 'lora_r', alpha: 'lora_alpha', dropout: 'lora_dropout', rs: 'rslora' }[k], v); } }); });
    sc.add(stopIris);
    const exactBlocks = h('div', { class: 'a-row' }), start = h('input', { class: 'in', type: 'number', min: 0, step: 1, 'aria-label': 'First block' }), end = h('input', { class: 'in', type: 'number', min: 1, step: 1, 'aria-label': 'Last block (excluded)' });
    const changeBlocks = () => { const n = A.components?.layers; if (n && +start.value >= 0 && +end.value > +start.value && +end.value <= n)
        put('layers', { start: +start.value, end: +end.value });
    else
        toast({ kind: 'warn', text: 'Choose a valid block interval; the end is excluded.' }); };
    start.onchange = end.onchange = changeBlocks;
    exactBlocks.append(h('label', { 'data-note': 'atelier.layers' }, 'Blocks from', start), h('label', { 'data-note': 'atelier.layers' }, 'up to (excluded)', end), btn('All blocks', () => put('layers', 'all'), 'tog'), btn('Top half', () => put('layers', 'top-half'), 'tog'), btn('All modules', () => put('target_modules', 'all-linear'), 'tog'));
    add('model', 'Loaded', unit(modelFacts, runtimeFacts), targetUnit, grid(['precision', 'cuda_train_backend', 'grad_checkpoint', 'seed']));
    const adaptation = grid(['adapter']);
    adaptation.firstChild.classList.remove('a-grid-single');
    adaptation.firstChild.append(btn('Reset exceptions', () => put('module_mask', []), 'quiet', { 'data-note': 'atelier.target_modules' }));
    add('model', 'What is trained', adaptation, unit(h('div', { class: 'a-tower-edit' }, twHost, exactBlocks), selectionRead, selectionNotice));
    add('model', 'Adapter', unit(h('div', { class: 'a-model-map' }, irisHost, h('div', { class: 'a-grid' }, ...['lora_r', 'lora_alpha', 'lora_dropout', 'rslora'].map(makeField)))),
        grid(['struct_d', 'struct_seed', 'struct_grouping', 'struct_isometric', 'struct_splits', 'struct_init']));
    add('model', 'Bias and head', grid(['lora_bias', 'train_embeddings', 'embedding_lr']), grid(['qat', 'qat_bits', 'qat_group', 'qat_start', 'qat_interval', 'long_context', 'chunk_size']));
    const extraModules = h('div', { class: 'a-row a-extra-modules' });
    add('model', 'Bias and head', unit(extraModules));
    // DATA: real choices, stable source fields, bounded row reader and honest length loss counts.
    const dataMeta = h('div', { class: 'a-read' }), roles = h('div', { class: 'a-grid' }), sample = h('div', { class: 'a-preview' }), sampleHead = h('div', { class: 'a-row' }), lenHost = h('div', { 'data-note': 'atelier.max_length' }), lenScope = h('div', { class: 'a-read' }), policies = h('div', { class: 'a-policies' });
    let sampleAt = 0;
    const len = lengths(lenHost, { onInput: n => put('max_length', n) });
    sc.add(() => len.destroy());
    add('data', 'Source', grid(['data']), unit(h('div', { class: 'a-row' }, btn('Find…', async () => { const paths = await pickPaths({ mode: 'any', message: 'Choose a dataset file or folder' }); if (paths[0]) put('data', paths[0]); }, 'open'), btn('Paste text…', pasteDialog, 'open'), btn('Re-read', () => inspectData(true), 'quiet')), dataMeta), grid(['data_subset', 'data_split']), unit(roles));
    add('data', 'Row and template', unit(sampleHead, sample), grid(['chat_template', 'template_repo', 'packing', 'responses_only', 'response_tag']));
    add('data', 'Length policy', grid(['max_length']), unit(lenHost, lenScope, policies));
    add('data', 'Validation & sampling', grid(['eval', 'eval_fraction', 'eval_split', 'val_batches', 'max_samples', 'shuffle', 'streaming', 'group_by_length']));
    // STEPS: effective batch, reciprocal epochs/updates, actual scheduler curves and cadence.
    const batchRead = h('div', { class: 'a-values' }), schHost = h('div', { 'data-note': 'atelier.scheduler' }), schStrip = h('div'), schRead = h('div', { class: 'a-read' });
    const epochInput = h('input', { class: 'in', type: 'number', min: .01, step: .1, 'aria-label': 'Epochs for current row count' });
    epochInput.onchange = () => { const per = stepsPerEpoch(); if (!per)
        return toast({ kind: 'warn', text: 'Read a dataset with a known row count first.' }); put('epochs', +epochInput.value); put('max_steps', Math.max(1, Math.ceil(per * +epochInput.value))); };
    const sch = schedule(schHost, { onInput: p => Object.entries(p).forEach(([k, v]) => put(k, v)) });
    sc.add(() => sch.destroy());
    let stripNames = '';
    const strips = scheduleStrip(schStrip, n => { const choices = choicesFor(A.F.scheduler, A.fw), v = choices.map(x => Array.isArray(x) ? x[1] : x).find(v => v.split(' ')[0].toLowerCase() === n); if (v)
        put('scheduler', v); });
    add('steps', 'Duration and batch', grid(['max_steps', 'batch_size', 'grad_accum']), unit(h('label', { class: 'a-label', 'data-note': 'atelier.epochs' }, 'Epochs at this batch', epochInput), batchRead), grid(['eval_every', 'eval_batch', 'save_every', 'log_every']));
    add('steps', 'Learning rate', grid(['learning_rate', 'min_lr', 'scheduler', 'warmup']), unit(schHost, schRead));
    add('steps', 'Schedules', unit(schStrip));
    // OPTIMIZER: family and constructor fields from installed metadata; keep fields for both backends.
    const family = h('select', { class: 'in', 'aria-label': 'Optimizer family' }), opInfo = h('div', { class: 'a-read' }), params = h('div', { class: 'a-page' }), extraParams = h('div', { class: 'a-page' }), arenaHost = h('div');
    family.onchange = () => filterOptimizers();
    const ar = arena(arenaHost);
    sc.add(() => ar.destroy());
    add('optimizer', 'Choice and protocol', unit(h('label', { class: 'a-label', 'data-note': 'atelier.optimizer' }, 'Family', family)), grid(['optimizer']), unit(opInfo));
    add('optimizer', 'Settings', unit(params));
    const extraParamsUnit = unit(extraParams);
    add('optimizer', 'Update details', extraParamsUnit);
    add('optimizer', 'Choice and protocol', grid(['weight_decay', 'max_grad_norm', 'meta_wrapper', 'grad_central', 'label_smoothing', 'also_pi_lr', 'also_pi_kl']));
    add('optimizer', 'Comparison', unit(arenaHost));
    // OUTPUT: filesystem and checkpoint identity, with all fields remaining ordinary controls.
    const outputPath = h('div', { class: 'a-values' }), timeline = h('div', { class: 'a-timeline' });
    add('output', 'Save', grid(['name']), grid(['merge_when_done', 'merged_precision']), unit(h('div', { class: 'a-label' }, 'Saved under'), outputPath, btn('Reveal folder', () => { const p = A.jobSpec?.output_dir || A.outputRoot; if (p)
        reveal(p);
    else
        toast({ text: 'The exact output directory appears when the run is created.' }); }, 'open')), grid(['keep_optimizer', 'resume']));
    add('output', 'Checkpoints', unit(h('div', { class: 'a-row' }, h('span', { class: 'a-label' }, 'Checkpoint timeline')), timeline));
    add('output', 'Publish', grid(['push', 'upload_mode', 'hub_repo', 'merged_repo', 'hub_private']));
    // Every remaining registry field remains reachable, including future fields, without an Advanced drawer.
    const assigned = new Set([...fieldNodes.keys(), 'model', 'target', 'target_modules', 'layers', 'optimizer_params', 'module_mask', 'epochs', 'truncation']);
    for (const f of A.cat.fields)
        if (!assigned.has(f.key) && f.stage !== 'objective')
            add(f.section || ({ model: 'model', data: 'data', optimize: 'optimizer', run: 'output' })[f.stage] || 'method', (f.section === 'method' ? 'Method' : f.section === 'data' ? 'Source' : f.section === 'model' ? 'Loaded' : f.section === 'output' ? 'Save' : 'Choice and protocol'), grid([f.key]));
    // RUN: stable bounded views, no auto scrolling. STOP is a direct host call independent of the run process.
    const runModel = h('div', { class: 'a-run-model' }), runMethod = h('div', { class: 'a-run-method' }), runDevice = h('div', { class: 'a-run-device' }), startB = btn('Train', startRun, 'run'), stopB = btn('Stop', stopRun, 'danger');
    stopB.hidden = true;
    const runHead = h('header', { class: 'a-run-head' }, runModel, runMethod, runDevice, h('div', { class: 'a-run-actions' }, startB, stopB));
    const runTabs = h('div', { class: 'a-run-tabs' }), runBody = h('div', { class: 'a-run-body' }), runPanes = new Map();
    let runTab = 'log';
    const status = h('div', { class: 'a-read' }), errors = h('div', { class: 'a-error' }), log = h('pre', { class: 'a-log', tabindex: 0 }, 'Nothing has run with this setup yet. Earlier runs are under RUNS.'), logPane = h('div', { class: 'a-run-pane' }, status, errors, log);
    runPanes.set('log', logPane);
    const signalPane = h('div', { class: 'a-run-pane' }), rv = runView(signalPane);
    sc.add(() => rv.dispose());
    runPanes.set('signals', signalPane);
    const chartsBox = h('div', { class: 'a-metrics a-scroll' }), memoryBox = h('div', { class: 'a-scroll' });
    runPanes.set('charts', chartsBox);
    runPanes.set('memory', memoryBox);
    const sheet = h('dl', { class: 'a-sheet' }), sheetPane = h('div', { class: 'a-run-pane' }, h('div', { class: 'a-row' }, btn('Copy spec', () => copy(JSON.stringify(A.jobSpec || spec(), null, 2), 'Spec copied'), 'quiet'), btn('Command line', commandDialog, 'open')), h('div', { class: 'a-scroll' }, sheet));
    runPanes.set('sheet', sheetPane);
    const jobsBox = h('div', { class: 'a-scroll' }), artifacts = h('div', { class: 'a-scroll' });
    runPanes.set('runs', jobsBox);
    runPanes.set('files', artifacts);
    for (const [k, label] of [['log', 'Log'], ['signals', 'Signals'], ['charts', 'Charts'], ['memory', 'Memory'], ['sheet', 'Sheet'], ['runs', 'Runs'], ['files', 'Files']])
        runTabs.append(btn(label, () => showRun(k), 'tog', { class: 'b tog nx-marble', 'data-run-tab': k, 'aria-pressed': String(k === runTab) }));
    runBody.append(...runPanes.values());
    const finishActions = h('div', { class: 'a-unit', 'data-r6-finish': '', hidden: true });
    stage.append(runHead, finishActions, runTabs, runBody);
    function spaceConfirmation(report, proceed) {
        openDialog('r6-space', { title: 'Merge with less than 20 GB free?', build(body, sc, dlg, close) {
            body.append(read('Merging and quantizing need temporary space. Confirm these drives for this run:'),
                ...report.volumes.filter(v => v.low).map(v => values(`${v.mount} · ${(v.free_bytes / 1e9).toFixed(2)} GB free`)),
                h('div', { class: 'a-row' }, btn('Cancel', close, 'quiet'), btn('Confirm and continue', () => { close(); proceed(); }, 'run')));
        } });
    }
    function showRun(k) { runTab = k; runPanes.forEach((n, j) => { n.hidden = j !== k; }); runTabs.querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.runTab === k))); }
    showRun(runTab);
    function problemSection(e) { return /dataset|split|sample|column|token|validation/i.test(e) ? 'data' : /optimizer|wrapper|clipp|central/i.test(e) ? 'optimizer' : /step|batch|epoch|warmup|rate|sched/i.test(e) ? 'steps' : /repo|push|name|resume|checkpoint/i.test(e) ? 'output' : /judge|reward|beta|method/i.test(e) ? 'method' : 'model'; }
    function needs() { const missing = {}; const s = spec(); if (!s.model)
        missing.model = 'Choose a model in the Menu.'; if (!s.data)
        missing.data = 'Choose a dataset.';
    else if (!A.info)
        missing.data = 'Read a compatible dataset before starting.'; if (!resolve(s).t)
        missing.model = 'Choose a supported device.'; if (A.info?.error || A.info && !A.info.kind) missing.data = A.info.error || 'Choose a readable dataset.';
        if (A.info?.fits && !A.info.fits[s.method])
        missing.data = 'The dataset does not feed ' + byId(s.method).label + '.'; for (const e of A.check?.errors || [])
        missing[problemSection(e)] = e; return missing; }
    function drawNeeds() { const n = needs(); for (const [k, b] of sectionButtons) {
        const m = b.querySelector('.at-mark');
        m.textContent = n[k] ? '◇' : '●';
        m.classList.toggle('need', !!n[k]);
        b.dataset.tip = n[k] || 'Ready';
    } const first = SECTIONS.find(([k]) => n[k]); startB.textContent = first ? 'Set ' + first[1] : A.check ? 'Train' : 'Checking…'; startB.disabled = !first && !A.check; startB.dataset.tip = first ? n[first[0]] : 'Start this run. Local jobs use the shared queue.'; }
    async function startRun(confirmed = false) { const n = needs(), next = SECTIONS.find(([k]) => n[k]); if (next) {
        open(next[0]);
        toast({ kind: 'warn', text: n[next[0]] });
        return;
    } startB.disabled = true; try {
        const r = await api('/api/train/start', { spec: spec(), confirm_low_space: confirmed === true });
        if (r.confirmation_required) { spaceConfirmation(r.space, () => startRun(true)); return; }
        if (r.errors?.length) {
            A.check = r;
            drawNeeds();
            errors.textContent = r.errors.join('\n');
            showRun('log');
            return;
        }
        await loadJobs();
        viewJob(r.job.id);
        showRun('log');
    }
    catch (e) {
        errors.textContent = fail(e);
        showRun('log');
    }
    finally {
        startB.disabled = false;
    } }
    async function stopRun() { if (!A.job)
        return; stopB.disabled = true; try {
        await api('/api/train/stop', { id: A.job });
        await poll();
    }
    catch (e) {
        toast({ kind: 'err', text: fail(e) });
    }
    finally {
        stopB.disabled = false;
    } }
    const formatClock = sec => {
        const s = Math.max(0, Math.round(Number(sec) || 0));
        const m = Math.floor(s / 60), r = s % 60;
        if (m < 60) return `${m}:${String(r).padStart(2, '0')}`;
        return `${Math.floor(m / 60)}h ${String(m % 60).padStart(2, '0')}m`;
    };
    const formatMoney = n => '$' + Number(n || 0).toFixed(3);
    const formatSpend = row => {
        if (!row) return '';
        if (row.units != null) return `${Number(row.units).toFixed(3)} CU · ${formatMoney(row.cost_usd)}`;
        if (row.cost_usd != null) return Number(row.cost_usd) > 0 ? formatMoney(row.cost_usd) : 'Free quota';
        return '';
    };
    const cudaBackendLabel = key => ({
        auto: 'Auto (Hub kernels)',
        hub_kernels: 'Hub kernels',
        unsloth: 'Unsloth',
        builtin: 'Built-in PyTorch',
    })[key] || String(key || 'Auto (Hub kernels)');
    function activeSessionFor(target) {
        if (!target || !String(target).includes(':session/')) return null;
        return budgetCompute?.sessions?.find(row => target === `${row.provider}:session/${row.id}` && row.state !== 'stopped') || null;
    }
    function formatCudaOptEvent(ev) {
        const stage = ev.stage || 'cuda_opt';
        if (stage === 'plan' && ev.plan) {
            const p = ev.plan;
            const ops = Object.entries(p.hub_ops || {}).filter(([, on]) => on).map(([k]) => k).join(', ');
            return [
                `CUDA plan (${p.device_name || 'CUDA'} · sm${p.sm || '?'})`,
                `backend ${p.backend}`,
                `precision ${p.precision}`,
                `quant ${p.quantization}`,
                `attention ${p.attn_implementation}`,
                `optimizer ${p.optimizer_mode}`,
                ops ? `ops: ${ops}` : '',
                p.backend_note || '',
                p.precision_note || '',
            ].filter(Boolean).join(' · ');
        }
        if (stage === 'hub_kernels' && ev.patched) {
            const counts = Object.entries(ev.patched).filter(([, n]) => n).map(([k, n]) => `${k}=${n}`).join(', ');
            return `CUDA Hub training kernels active: ${counts || 'none'}`;
        }
        if (stage === 'fused_ce') return `CUDA fused cross-entropy: ${ev.mode || 'active'}`;
        if (stage === 'unsloth_ready') return `Unsloth ready on ${ev.model || 'model'}`;
        if (stage === 'unsloth_fallback') return `Unsloth unavailable (${ev.error || 'fallback'}); continuing on Hub kernels`;
        return ev.text || ev.message || `CUDA ${stage}`;
    }
    function drawTargetMeta(s) {
        const sess = activeSessionFor(s.target);
        if (sess) {
            const hw = sess.hardware || {};
            const gpu = hw.gpu || sess.name;
            const cap = sess.unit_cap ? `cap ${Number(sess.unit_cap).toFixed(1)} CU` : '';
            const left = sess.seconds_left != null ? `Left ${formatClock(sess.seconds_left)}` : '';
            const spent = formatSpend(sess);
            const kernels = `Kernels: ${cudaBackendLabel(s.cuda_train_backend)}`;
            targetMeta.textContent = [gpu, left, spent ? `Spent ${spent}` : '', cap, kernels].filter(Boolean).join(' · ');
            targetMeta.dataset.tip = sess.cost_basis || 'Live session time remaining and estimated cost.';
            return;
        }
        const liveAny = budgetCompute?.sessions?.find(row => row.state !== 'stopped');
        if (liveAny) {
            const left = liveAny.seconds_left != null ? `${formatClock(liveAny.seconds_left)} left` : '';
            const spent = formatSpend(liveAny);
            targetMeta.textContent = `Running remote session: ${liveAny.name}${left ? ' · ' + left : ''}${spent ? ' · ' + spent : ''} — open ${liveAny.provider === 'colab' ? 'Colab…' : 'RunPod…'} to select or stop it.`;
            targetMeta.dataset.tip = liveAny.cost_basis || 'Active remote machine in Compute.';
            return;
        }
        const colab = budgetCompute?.providers?.find(p => p.id === 'colab');
        const caps = budgetCompute?.caps;
        if (colab?.connected && caps) {
            const bal = colab.paid_units ? `${Number(colab.paid_units).toFixed(2)} paid CU` :
                colab.free_quota?.remaining_tokens != null ? `${colab.free_quota.remaining_tokens} free quota tokens` : '0 paid CU';
            // caps are the person's own option (Compute settings), off unless they turned them on
            const capStr = caps.caps_enabled ? `session cap ${caps.max_minutes} min · ${formatMoney(caps.max_usd)}` : '';
            targetMeta.textContent = `Colab (${[colab.tier || 'connected', bal, capStr].filter(Boolean).join(' · ')}) — open Colab… to start a T4 or L4 and train with this exact RunSpec.`;
            targetMeta.dataset.tip = caps.caps_enabled ? 'Your session caps from Compute settings apply.' : 'Colab T4/L4 runs the same RunSpec as local training, with live time and cost.';
            return;
        }
        targetMeta.textContent = 'Open Colab… or RunPod… to start a remote GPU and run this exact RunSpec with live cost and time tracking.';
        targetMeta.dataset.tip = 'Colab T4/L4 and RunPod GPUs run the same RunSpec as local training.';
    }
    function runSentence(s) {
        const m = byId(s.method), rows = rawRows(), bits = A.components?.quant?.bits, rt = resolve(s).t;
        const machinePhrase = rt?.remote
            ? rt.name.replace(/ · connected$/, '') + (s.cuda_train_backend && s.cuda_train_backend !== 'auto' ? ' · ' + cudaBackendLabel(s.cuda_train_backend) : '')
            : (A.fw === 'mlx' ? 'MLX' : 'PyTorch');
        const phrases = [['model', `${(A.cat.adapter_frameworks[s.adapter] ? A.cat.fields.find(f => f.key === 'adapter').choices.find(c => c[1] === s.adapter)?.[0] : s.adapter) || s.adapter}${s.adapter !== 'full' ? ' r' + s.lora_r : ''} on ${s.model?.split('/').at(-1) || 'choose model'}${bits ? ', ' + bits + '-bit' : ''}`], ['method', ({ cpt: 'CPT', prm: 'PRM' })[m.id] || m.label], ['data', rows ? count(rows) + ' ' + (m.data.includes('preference') ? 'pairs' : 'rows') : 'choose data'], ['steps', count(totalSteps()) + ' updates'], ['model', machinePhrase]];
        sentence.replaceChildren(...phrases.flatMap(([k, t], i) => [i ? h('span', null, '·') : null, h('button', { onclick: () => open(k) }, t)].filter(Boolean)));
    }
    function rawRows() { const sub = A.splits?.subsets?.find(x => x.name === val('data_subset')) || A.splits?.subsets?.[0]; return A.info?.num_rows ?? sub?.splits?.find(x => x.name === val('data_split'))?.rows ?? null; }
    function stepsPerEpoch() { let n = rawRows(); if (!n)
        return null; n = Math.min(n, +val('max_samples') || n); const l = A.lengths; if (!val('max_samples') && l?.sample?.sampled === false && l.max_length === val('max_length'))
        n = Math.max(1, n - (l.policies?.[val('truncation')]?.rows_lost || 0)); if (val('eval') === 'holdout')
        n = Math.max(1, Math.floor(n * (1 - val('eval_fraction')))); return Math.ceil(Math.ceil(n / Math.max(1, val('batch_size'))) / Math.max(1, val('grad_accum'))); }
    function totalSteps() { return +val('max_steps') || Math.max(1, Math.ceil((stepsPerEpoch() || 1) * (+val('epochs') || 1))); }
    function syncFields(s) {
        for (const f of A.cat.fields) {
            const id = idOf(f.key), why = unavailable(f, s, A.fw);
            if (TYPE[f.type]) {
                const update = { visible: true, interactive: !why };
                if (['select', 'combo', 'multi'].includes(f.type)) {
                    let choices = choicesFor(f, A.fw);
                    if (['data_subset', 'data_split', 'eval_split'].includes(f.key))
                        choices = prop(id, 'choices') || [];
                    if (f.key === 'optimizer' && A.optimizers.length)
                        choices = filteredOptimizerChoices();
                    if (f.key === 'meta_wrapper' && A.optimizers.length) {
                        const wrappers = A.optimizers.find(o => o.id === s.optimizer)?.supports?.wrappers || [];
                        choices = choices.filter(c => { const v = Array.isArray(c) ? c[1] : c; return v === 'none' || wrappers.some(w => String(v).toLowerCase().includes(w.toLowerCase())); });
                    }
                    if (!equal(choices, prop(id, 'choices')))
                        update.choices = choices;
                }
                if (prop(id, 'interactive') !== update.interactive || update.choices)
                    apply(id, { __type__: 'update', ...update });
            }
            const n = fieldNodes.get(f.key);
            if (n) {
                n.classList.toggle('a-disabled', !!why);
                n.dataset.tip = why;
                n.querySelectorAll('input,button,select,textarea').forEach(x => { if (x.classList.contains('f-reset'))
                    x.disabled = !!why;
                else if (why)
                    x.disabled = true; });
                if (why) {
                    n.dataset.note = '';
                    n.dataset.tipmd = why;
                    n.style.pointerEvents = 'auto';
                }
                else {
                    n.dataset.note = 'atelier.' + f.key;
                    delete n.dataset.tipmd;
                }
            }
        }
    }
    function refresh() {
        if (disposed)
            return;
        const s = spec();
        A.fw = resolve(s).fw;
        drawObjective(s);
        syncFields(s);
        tw.set({ facts: A.components, targets: s.target_modules, blocks: s.layers, mask: s.module_mask, rank: s.lora_r, adapter: s.adapter, trainEmbeddings: s.train_embeddings, disabled: s.adapter === 'full' });
        ir?.set({ rank: s.lora_r, alpha: s.lora_alpha, dropout: s.lora_dropout, rs: A.fw === 'torch' && s.rslora });
        irisHost.style.pointerEvents = ['lora', 'dora', 'qlora4', 'qlora8'].includes(s.adapter) ? '' : 'none';
        irisHost.style.opacity = ['lora', 'dora', 'qlora4', 'qlora8'].includes(s.adapter) ? '1' : '.4';
        const blocks = blockIndices(s.layers, A.components?.layers || 0);
        if (document.activeElement !== start)
            start.value = blocks.length ? Math.min(...blocks) : 0;
        if (document.activeElement !== end)
            end.value = blocks.length ? Math.max(...blocks) + 1 : 0;
        selectionRead.textContent = A.budget?.trained_params != null ? `${count(A.budget.trained_params)} trainable · ${A.components?.totals.params ? (100 * A.budget.trained_params / A.components.totals.params).toFixed(2) + '%' : 'share unknown'} · adapter tensors ≈ ${(A.budget.trained_params * 4 / 1048576).toFixed(2)} MiB · scale ${s.rslora && A.fw === 'torch' ? 'α/√r' : 'α/r'} = ${(s.lora_alpha / (s.rslora && A.fw === 'torch' ? Math.sqrt(s.lora_r) : s.lora_r)).toFixed(3)}` : 'Trainable size follows the model headers and selected blocks.';
        const per = stepsPerEpoch();
        batchRead.textContent = `Effective batch ${s.batch_size * s.grad_accum} rows · ${per ? count(per) + ' updates / epoch (row-based estimate) · ' + (totalSteps() / per).toFixed(3) + ' epochs' : 'read row count to convert epochs'} `;
        if (document.activeElement !== epochInput)
            epochInput.value = per ? +(totalSteps() / per).toFixed(3) : s.epochs;
        drawTargets();
        drawModelFacts();
        drawLengths();
        drawSample();
        lengthsSoon();
        drawNeeds();
        runSentence(s);
        drawHeader();
        drawSheet();
        sch.set({ data: A.curves?.steps === totalSteps() && A.curves?.framework === A.fw && A.curves?.learning_rate === +s.learning_rate && A.curves?.warmup === +s.warmup && A.curves?.min_lr === +s.min_lr ? A.curves : null, name: s.scheduler, lr: +s.learning_rate, floor: +s.min_lr, warmup: +s.warmup, steps: totalSteps(), epochSteps: per, evalEvery: s.eval === 'none' ? 0 : s.eval_every, saveEvery: s.save_every });
        strips.set(A.curves, s.scheduler);
        schRead.textContent = scheduleError || (A.curves ? `${A.curves.floor_support?.[String(s.scheduler).split(' ')[0]] ? 'Minimum ' + fmt(s.min_lr) : 'No decay floor'} · last update ${fmt(A.curves.curves?.[String(s.scheduler).split(' ')[0]]?.at?.(-1))}. Epoch / validation / checkpoint marks.` : '');
        schRead.dataset.tip = 'Purple: epochs; green: validation; gold: checkpoints. The minimum is the decay floor; the last update may finish above it. Warm-up starts below the floor.';
        saveDraft();
        factsSoon();
        budgetSoon();
        checkSoon();
        scheduleSoon();
        optimizerSoon();
    }
    const refreshSoon = debounce(refresh, 40);
    function budgetSummary(b) {
        let room = `Available ${b.memory_kind} not reported`;
        if (b.total_gb != null && b.other_gb != null) {
            const free = b.total_gb - b.reserve_gb - b.other_gb - b.peak_gb;
            room = free >= 0 ? `${free.toFixed(2)} GiB free after` : `${Math.abs(free).toFixed(2)} GiB over`;
        } else if (b.total_gb != null) room = `${b.total_gb.toFixed(1)} GiB ${b.memory_kind} capacity · free unknown`;
        return [`${b.peak_gb.toFixed(2)} GiB run`, room, b.basis].join(' · ');
    }
    function openBudgetBreakdown() {
        const b = A.budget;
        const title = b?.machine ? `${b.machine} · ${b.memory_kind} breakdown` : 'Memory breakdown';
        if (!b || b.peak_gb == null) {
            popover(budgetHost, title, read('Choose a model with readable headers to inspect the memory breakdown.'), { width: 460 });
            return;
        }
        const dl = h('dl', { class: 'a-sheet' });
        for (const p of b.parts || [])
            dl.append(h('dt', null, p.label), h('dd', null, `${p.gb?.toFixed(3)} GiB${p.note ? ' · ' + p.note : ''}`));
        dl.append(
            h('dt', null, 'Everything else running'), h('dd', null, b.other_gb == null ? 'Not reported' : `${b.other_gb.toFixed(3)} GiB`),
            h('dt', null, b.machine ? 'Reserve' : 'OS reserve'), h('dd', null, `${(b.reserve_gb || 0).toFixed(3)} GiB`),
            h('dt', null, b.machine ? `Total ${b.memory_kind}` : 'Physical RAM'),
            h('dd', null, b.total_gb == null ? 'Not reported' : `${b.total_gb.toFixed(1)} GiB`),
        );
        const notes = [
            b.error_pct != null ? `Calibration-set maximum error ${b.error_pct.toFixed(1)}%. ${b.error_basis || ''}` : '',
            b.machine ? b.host_basis : '', b.offload_note || '',
            ...(b.warnings || []),
        ].filter(Boolean).join(' ');
        popover(budgetHost, title, h('div', { class: 'a-page' },
            values(budgetSummary(b)),
            h('div', { class: 'a-scroll', style: { maxHeight: '22rem' } }, dl),
            notes ? read(notes) : null,
        ), { width: 540 });
    }
    budgetHost.onclick = openBudgetBreakdown;
    budgetHost.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); openBudgetBreakdown(); } };
    const budgetRequest = lane('/api/train/budget', {
        wait: 120,
        success(b) {
            A.budget = b;
            if (b.peak_gb == null) {
                budgetHost.querySelector('.st-sum').textContent = 'Choose a model with readable headers to estimate the peak.';
                budgetHost.querySelector('.st-segs').replaceChildren();
                delete budgetHost.dataset.tipmd;
                return;
            }
            // Reference strata geometry expects the whole-machine peak; P2 supplies incremental run memory.
            if (b.total_gb != null) budget.set({ ...b, peak_gb: b.peak_gb + (b.other_gb || 0), error_pct: null, offload_gb: 0 });
            else budgetHost.querySelector('.st-segs').replaceChildren();
            budgetHost.querySelector('.st-sum').textContent = budgetSummary(b);
            const amounts = [...b.parts, { label: 'Everything else running', gb: b.other_gb }, { label: 'OS reserve', gb: b.reserve_gb }];
            const cal = [b.error_pct != null ? `Calibration max error ${b.error_pct.toFixed(1)}%. ${b.error_basis || ''}` : '', b.offload_note || '', ...(b.warnings || [])].filter(Boolean).join(' ');
            const quantity = gb => gb == null ? 'Not reported' : `${gb.toFixed(3)} GiB`;
            budgetHost.dataset.tipmd = amounts.map(p => `- **${p.label}**: ${quantity(p.gb)}${p.note ? ' · ' + p.note : ''}`).join('\n') + (cal ? '\n\n' + cal : '');
            budgetHost.dataset.tip = amounts.map(p => `${p.label}: ${quantity(p.gb)}`).join('\n');
            refreshSelection();
        },
        error(e) { budgetHost.querySelector('.st-sum').textContent = 'Budget unavailable: ' + fail(e); },
    });
    let budgetCompute = null, budgetTarget;
    function budgetSoon() {
        const s = spec();
        if (s.target !== budgetTarget) {
            budgetTarget = s.target;
            A.budget = null;
            budgetHost.querySelector('.st-sum').textContent = 'Estimating memory for the selected machine…';
            budgetHost.querySelector('.st-segs').replaceChildren();
            delete budgetHost.dataset.tipmd;
            budgetHost.dataset.tip = 'Memory parts and their sizes. Click for a full breakdown.';
        }
        // Measured lengths are an input to the estimate. Its own response is
        // not: a budget redraw must never schedule another identical budget.
        const lengths = A.lengths ? { tokens: A.lengths.tokens, sample: A.lengths.sample } : null;
        const session = budgetCompute?.sessions.find(row => s.target === `${row.provider}:session/${row.id}`);
        const offer = budgetCompute?.offers.find(row => row.id === (session?.target || s.target));
        const hw = session?.hardware;
        const sample = session || offer ? [session?.state, offer?.memory_gb, hw?.device_total_bytes,
            hw?.device_free_bytes, hw?.host_total_bytes, hw?.host_available_bytes] : null;
        budgetRequest.set(s.model ? { spec: { ...s, lengths }, sample } : null);
        if (!s.model) {
            A.budget = null;
            budgetHost.querySelector('.st-sum').textContent = 'Choose a model to estimate memory.';
            budgetHost.querySelector('.st-segs').replaceChildren();
            delete budgetHost.dataset.tipmd;
        }
    }
    function refreshSelection() { const s = spec(); selectionRead.textContent = A.budget?.trained_params != null ? `${count(A.budget.trained_params)} trainable · ${A.components?.totals.params ? (100 * A.budget.trained_params / A.components.totals.params).toFixed(2) + '%' : 'share unknown'} · adapter tensors ≈ ${(A.budget.trained_params * 4 / 1048576).toFixed(2)} MiB · scale ${s.rslora && A.fw === 'torch' ? 'α/√r' : 'α/r'} = ${(s.lora_alpha / (s.rslora && A.fw === 'torch' ? Math.sqrt(s.lora_r) : s.lora_r)).toFixed(3)}` : 'Trainable size unavailable.'; }
    const checkRequest = lane('/api/train/check', {
        success(c) { A.check = c; drawNeeds(); },
        error(e) { A.check = { errors: [fail(e)] }; drawNeeds(); },
    });
    function checkSoon() { checkRequest.set({ spec: spec() }); }
    const factsRequest = lane('', {
        wait: 120,
        request: model => Promise.allSettled([api('/api/model/components', { model }), api('/api/model/facts', { model })]),
        start() { A.components = null; A.facts = null; A.factError = ''; },
        success(got) {
            A.components = got[0].status === 'fulfilled' ? got[0].value : null;
            A.facts = got[1].status === 'fulfilled' ? got[1].value : null;
            A.factError = got.filter(r => r.status === 'rejected').map(r => fail(r.reason)).join(' · ');
            drawExtras();
            refresh();
        },
    });
    function factsSoon() {
        const model = spec().model;
        factsRequest.set(model || null);
        if (!model) { A.components = null; A.facts = null; A.factError = ''; }
    }
    function drawModelFacts() {
        const f = A.facts, c = A.components, s = spec();
        modelFacts.replaceChildren(h('div', { class: 'a-values' }, s.model || 'Choose a model in the Menu'), read(`${count(f?.parameters ?? c?.totals.params)} parameters · ${f?.weight_bytes || c?.totals.bytes ? ((f?.weight_bytes || c?.totals.bytes) / 1073741824).toFixed(3) + ' GiB checkpoint' : 'size unknown'} · ${f?.quantization?.scheme || c?.quant?.scheme || 'unquantized / unknown precision'} · context ${count(f?.context_length || c?.config?.max_position_embeddings)}`));
        runtimeFacts.textContent = (A.runtime?.repo ? `${A.runtime.status === 'training' ? 'Training' : 'Loaded'}: ${A.runtime.repo} · ${A.runtime.runtime} · ${A.runtime.phase}. ` : '') + (f?.fine_tune ? `${f.fine_tune.as_is === true ? 'Trains as loaded' : f.fine_tune.as_is === false ? 'Cannot train as loaded' : 'As-loaded training support unverified'} · ${f.fine_tune.reason || ''}` : A.factError || (s.model ? 'Reading checkpoint headers…' : 'No checkpoint selected.'));
    }
    function drawExtras() { extraModules.replaceChildren(); for (const p of A.components?.extras || []) {
        const b = h('span', { class: 'a-read', 'data-tip': `${p.name} · ${count(p.params)} parameters · ${p.in || '?'} × ${p.out || '?'}` }, p.name);
        extraModules.append(b);
    } }
    function drawTargets() {
        const s = spec(), m = byId(s.method);
        const entries = [{ id: 'auto', name: 'Auto → ' + describe(resolve({ ...s, target: 'auto' }).t), framework: null }, ...(A.cat.targets.local || []), ...(A.cat.targets.remote || []).map(t => ({ ...t, framework: 'torch' }))];
        for (const b of panel.querySelectorAll('[data-target]'))
            b.setAttribute('aria-pressed', String(b.dataset.target === s.target));
        const key = JSON.stringify([s.method, s.target, entries]);
        drawTargetMeta(s);
        if (targets.dataset.key === key)
            return;
        targets.dataset.key = key;
        const local = entries.filter(t => !t.remote);
        const remote = entries.filter(t => t.remote);
        const selectTarget = id => {
            const previous = get(idOf('target')) || 'auto';
            if (id.includes(':session/') && !previous.includes(':session/')) store('atelier.local-target', previous);
            put('target', id);
        };
        const targetBtn = t => {
            const why = t.framework && !m.backends[t.framework] ? `${m.label} does not run on ${t.framework}.` : '';
            const sess = t.remote ? activeSessionFor(t.id) : null;
            const extra = sess ? [sess.seconds_left != null ? formatClock(sess.seconds_left) + ' left' : '', formatSpend(sess)].filter(Boolean).join(' · ') : '';
            const label = t.id === 'auto' ? t.name : describe(t) + (extra ? ' · ' + extra : '');
            return btn(label, () => selectTarget(t.id), 'tog', {
                'data-target': t.id,
                'aria-pressed': String(s.target === t.id),
                disabled: !!why,
                'data-note': t.remote ? 'atelier.target_cost' : 'atelier.target',
                'data-tip': why || (sess?.cost_basis || t.name),
            });
        };
        targets.replaceChildren(...local.map(targetBtn), ...remote.map(targetBtn));
        const selected = remote.find(t => t.id === s.target);
        const select = session => selectTarget(`${session.provider}:session/${session.id}`);
        for (const provider of ['colab', 'runpod']) {
            const current = selected?.remote === provider;
            const running = remote.some(t => t.remote === provider);
            const choose = machineButton(select, { provider, selected: current,
                label: current ? (provider === 'colab' ? 'Colab · manage…' : 'RunPod · manage…') : running ? (provider === 'colab' ? 'Colab · switch or stop…' : 'RunPod · switch or stop…') : undefined,
                canUse: session => Boolean(m.backends.torch && session?.state === 'ready'),
                async estimate(offer) {
                    const s = spec();
                    if (!s.model) return '';
                    const b = await api('/api/train/budget', { spec: { ...s, target: offer.id } });
                    return b.peak_gb == null ? '' : budgetSummary(b);
                },
            });
            choose.classList.add('a-remote-target');
            choose.dataset.note = 'atelier.target';
            targets.append(choose);
        }
    }
    let splitsDataset = '';
    const splitsRequest = lane('/api/train/splits', {
        wait: 350,
        success(s, { dataset }) {
            A.splits = s;
            splitsDataset = dataset;
            const subs = s.subsets || [];
            updatingChoices = true;
            try {
                apply(idOf('data_subset'), { __type__: 'update', choices: subs.map(x => [x.name || 'default', x.name]) });
                if (!subs.some(x => x.name === val('data_subset')) && subs[0]) put('data_subset', subs[0].name);
                updateSplitChoices();
            } finally { updatingChoices = false; }
            inspectRows(true);
        },
        error(e) { A.info = { error: fail(e) }; drawData(); refresh(); },
    });
    function readSplits(force = false) { splitsRequest.set(val('data') ? { dataset: val('data') } : null, { force }); }
    function updateSplitChoices() { const sub = A.splits?.subsets?.find(x => x.name === val('data_subset')) || A.splits?.subsets?.[0]; if (!sub)
        return; const cs = sub.splits.map(x => [`${x.name} · ${x.rows == null ? 'rows unknown' : count(x.rows) + ' rows'}`, x.name]); for (const k of ['data_split', 'eval_split'])
        apply(idOf(k), { __type__: 'update', choices: cs }); if (!sub.splits.some(x => x.name === val('data_split')) && sub.splits[0])
        put('data_split', sub.splits[0].name); if (!sub.splits.some(x => x.name === val('eval_split'))) {
        const v = sub.splits.find(x => /val|test/i.test(x.name));
        if (v)
            put('eval_split', v.name);
    } }
    const inspectRequest = lane('/api/train/inspect', {
        wait: 350,
        start() { dataMeta.textContent = 'Reading dataset rows…'; },
        success(r) {
            A.info = r.error ? { ...r, error: r.error + ' ' + (r.action || 'Check the dataset and column choices, then choose Re-read.') } : r;
            sampleAt = 0; drawData(); refresh();
        },
        error(e) { A.info = { error: fail(e) }; drawData(); refresh(); },
    });
    function inspectRows(force = false) {
        inspectRequest.set({ data: val('data'), subset: val('data_subset'), split: val('data_split'), method: A.method, columns: A.roles, n: 6 }, { force });
    }
    function inspectData(force = false) {
        if (disposed) return;
        if (force) {
            A.info = null; A.lengths = null;
            inspectRequest.set(null);
            drawSample(); lengthsSoon();
        }
        if (!val('data')) {
            A.info = null; A.lengths = null;
            readSplits(); inspectRequest.set(null);
            dataMeta.textContent = 'Choose a Hub dataset, file or folder.';
            return;
        }
        if (splitsDataset !== val('data') || force) readSplits(force);
        else inspectRows();
    }
    const inspectSoon = inspectData;
    function drawData() { const i = A.info; if (!i)
        return; dataMeta.textContent = i.error || `${i.kind_label || i.kind || 'Unknown format'} · ${count(rawRows())} rows · ${i.split || val('data_split')}`; roles.replaceChildren(); for (const role of Object.keys(i.roles || {})) {
        const sel = h('select', { class: 'in', 'aria-label': 'Column for ' + role, 'data-note': 'atelier.data' }, ...i.columns.map(c => h('option', { value: c }, c)));
        sel.value = A.roles?.[role] || i.roles[role] || '';
        sel.onchange = () => { A.roles = { ...i.roles, ...A.roles, [role]: sel.value }; inspectData(true); };
        roles.append(h('label', { class: 'a-label' }, role, sel));
    } drawSample(); if (current === 'data')
        pageCtl.refresh(); }
    let rowTotal = 0;
    // The tokenizer readers depend on data preparation, never on unrelated run
    // settings (learning rate, optimizer, output path, or their API results).
    function readerSpec(s) {
        return Object.fromEntries(['model', 'data', 'data_subset', 'data_split', 'method', 'chat_template', 'template_repo', 'responses_only', 'response_tag', 'step_separator', 'max_length', 'truncation', 'packing', 'data_info'].map(k => [k, s[k]]));
    }
    function readerPayload() {
        const s = spec();
        return { spec: readerSpec(s), dataset: s.data, subset: s.data_subset, split: s.data_split, fw: resolve(s).fw, columns: A.roles };
    }
    const rowRequest = lane('/api/train/row', {
        wait: 250,
        start() { sample.textContent = 'Preparing this row with the training tokenizer…'; },
        success(r, payload) {
            rowTotal = r.total_rows;
            sampleAt = payload.row;
            const jump = h('input', { class: 'in a-row-index', type: 'number', min: 1, max: rowTotal, value: sampleAt + 1, 'aria-label': 'Dataset row' });
            jump.onchange = () => { sampleAt = Math.max(0, Math.min(rowTotal - 1, +jump.value - 1)); drawSample(); };
            sampleHead.replaceChildren(h('span', { class: 'a-label' }, 'What the method sees'), btn('Previous', () => { sampleAt--; drawSample(); }, 'quiet', { disabled: sampleAt === 0 }), jump, read('/ ' + count(rowTotal)), btn('Next', () => { sampleAt++; drawSample(); }, 'quiet', { disabled: sampleAt + 1 >= rowTotal }));
            sample.textContent = r.dropped ? 'This row is dropped by the selected length policy.' : r.formatted_text;
            sample.dataset.tip = `${r.basis}. ${r.tokens} tokens across ${r.items.length} prepared items. ${r.scope}`;
        },
        error(e) { sampleHead.replaceChildren(); sample.textContent = 'Row unavailable: ' + fail(e); },
    });
    const lengthsRequest = lane('/api/train/lengths', {
        wait: 450,
        start() { A.lengths = null; lenScope.textContent = 'Measuring token lengths…'; },
        success(l) { A.lengths = l; drawLengths(); refresh(); },
        error(e) { A.lengths = null; lenScope.textContent = 'Lengths unavailable: ' + fail(e); policies.replaceChildren(); },
    });
    function drawSample() {
        const s = spec(), ready = s.model && s.data && A.info && !A.info.error;
        rowRequest.set(ready ? { ...readerPayload(), row: sampleAt } : null);
        if (!ready) {
            sampleHead.replaceChildren(); delete sample.dataset.tip;
            sample.textContent = A.info?.error || (s.model && s.data ? 'Read the dataset source to prepare its rows.' : 'Choose a model and dataset to read the training tokens.');
        }
    }
    function lengthsSoon(force = false) {
        const s = spec(), ready = s.model && s.data && A.info && !A.info.error;
        lengthsRequest.set(ready ? { ...readerPayload(), sample_size: 512, max_length: s.max_length } : null, { force });
        if (!ready) {
            A.lengths = null; policies.replaceChildren(); delete lenScope.dataset.tip;
            lenScope.textContent = A.info?.error || 'Read a dataset with a model selected to measure its token lengths.';
        }
    }
    function drawLengths() {
        const l = A.lengths, s = spec();
        if (!l)
            return;
        len.set({ ...l, limit: s.max_length, policy: s.truncation === 'drop' ? 'drop' : 'truncate' });
        // Histogram bins do not identify the exact number of affected rows. Use P2's counted policy losses.
        lenHost.querySelector('.len-read').textContent = `p50 ${fmt(l.tokens?.p50)} · p90 ${fmt(l.tokens?.p90)} · p99 ${fmt(l.tokens?.p99)} · longest ${fmt(l.tokens?.max)} tokens`;
        lenScope.textContent = `p50 ${fmt(l.tokens?.p50)} · p90 ${fmt(l.tokens?.p90)} · p99 ${fmt(l.tokens?.p99)} · max ${fmt(l.tokens?.max)} tokens. ${count(l.sample?.rows_sampled ?? l.n)} measured rows of ${count(l.sample?.total_rows)} · ${l.sample?.sampled ? 'sample' : 'complete split'} · before cut`;
        lenScope.dataset.tip = (l.length_basis || '') + ' ' + (l.policy_scope || '');
        if (l.max_length !== s.max_length) {
            policies.replaceChildren(read('Counting row and token losses at the new cut…'));
            return;
        }
        policies.replaceChildren(...Object.entries(l.policies || {}).map(([k, p]) => btn(`${{ keep_start: 'Keep start', keep_end: 'Keep end', drop: 'Drop row' }[k]} · ${count(p.rows_affected)} affected · ${count(p.rows_lost)} rows / ${count(p.tokens_lost)} tokens lost`, () => put('truncation', k), 'tog', { 'aria-pressed': String(k === s.truncation), 'data-note': 'atelier.truncation', 'data-note-option': k })));
    }
    let scheduleError = '';
    const scheduleRequest = lane('/api/train/schedule', {
        wait: 220,
        start() { scheduleError = ''; },
        success(r) { A.curves = r; refresh(); },
        error(e) { scheduleError = fail(e); schRead.textContent = scheduleError; },
    });
    function scheduleSoon() { const s = spec(); scheduleRequest.set({ fw: A.fw, steps: totalSteps(), warmup: s.warmup, learning_rate: s.learning_rate, min_lr: s.min_lr }); }
    const optimizerRequest = lane('', {
        wait: 120,
        request: fw => api('/api/train/optimizers?fw=' + fw),
        success(r, fw) {
            A.optimizers = r;
            A.optimizerFW = fw;
            optKey = '';
            family.value = '';
            const fams = [...new Set(r.map(o => o.family || 'Other'))];
            family.replaceChildren(h('option', { value: '' }, 'All families'), ...fams.map(f => h('option', { value: f }, f)));
            filterOptimizers();
            drawOptimizer();
            refresh();
        },
        error(e) { opInfo.textContent = fail(e); },
    });
    function optimizerSoon() { optimizerRequest.set(A.fw); if (A.optimizerFW === A.fw) drawOptimizer(); }
    function filteredOptimizerChoices() { return A.optimizers.filter(o => !family.value || o.family === family.value).map(o => [o.label + (o.supports?.train === false ? ' · unavailable' : ''), o.id]); }
    function filterOptimizers() { apply(idOf('optimizer'), { __type__: 'update', choices: filteredOptimizerChoices() }); }
    function drawOptimizer() { const o = A.optimizers.find(o => o.id === val('optimizer')); if (!o) {
        opInfo.textContent = `${val('optimizer')} is not installed for ${A.fw === 'mlx' ? 'MLX' : 'PyTorch'}. Choose an installed optimizer.`;
        params.classList.add('a-disabled'); extraParams.classList.add('a-disabled');
        return;
    } params.classList.remove('a-disabled'); extraParams.classList.remove('a-disabled'); opInfo.textContent = o.label + (o.supports?.train === false ? ' · Requires a different update protocol.' : ' · Installed on ' + (A.fw === 'mlx' ? 'MLX' : 'PyTorch') + '.'); opInfo.dataset.tipmd = displayText(o.summary || '') + (o.supports?.reason ? '\n\n' + displayText(o.supports.reason) : ''); const key = A.fw + o.id; if (key === optKey) {
        ar.set(arenaSpec(o));
        return;
    } optKey = key; params.replaceChildren(); extraParams.replaceChildren(); const parameterNodes = []; for (const p of o.params || []) {
        if (['lr', 'learning_rate', 'weight_decay'].includes(p.key))
            continue;
        const cur = Object.hasOwn(val('optimizer_params') || {}, p.key) ? val('optimizer_params')[p.key] : p.default;
        parameterNodes.push(parameter(p, cur, v => { const next = { ...(val('optimizer_params') || {}) }; if (v === undefined)
            delete next[p.key];
        else
            next[p.key] = v; put('optimizer_params', next); }));
    } const split = parameterNodes.length > 10 ? Math.ceil(parameterNodes.length / 2) : parameterNodes.length;
        params.append(...parameterNodes.slice(0, split)); extraParams.append(...parameterNodes.slice(split));
        const units = sections.get('optimizer').filter(n => n !== extraParamsUnit);
        if (extraParams.childElementCount) units.splice(units.findIndex(n => n.dataset.tab === 'Comparison'), 0, extraParamsUnit);
        sections.set('optimizer', units);
        if (current === 'optimizer') pageCtl.set(units, true);
        ar.set(arenaSpec(o));
    }
    function arenaSpec(o) { const s = spec(); return { optimizer: o.id, fw: A.fw, lr: s.learning_rate, params: s.optimizer_params, supported: o.supports?.train !== false,
        spec: { ...s, max_grad_norm: A.fw === 'torch' ? s.max_grad_norm : 0, grad_central: A.fw === 'torch' && s.grad_central, meta_wrapper: A.fw === 'torch' ? s.meta_wrapper : 'none' } }; }
    function drawHeader() {
        const s = A.jobSpec || spec(), m = byId(s.method);
        runModel.textContent = s.model || 'Choose a model';
        runMethod.textContent = (m?.label || s.method || '') + (A.job ? ' · ' + (A.jobs.find(j => j.id === A.job)?.name || A.job) : '');
        const baseDevice = s.target_label || describe(resolve(s).t);
        const sess = activeSessionFor(s.target);
        const rem = A.jobStatus?.remote;
        const extra = [];
        if (sess) {
            if (sess.seconds_left != null) extra.push(`Left ${formatClock(sess.seconds_left)}`);
            const sp = formatSpend(sess);
            if (sp) extra.push(sp);
            if (s.cuda_train_backend) extra.push(cudaBackendLabel(s.cuda_train_backend));
            runDevice.dataset.note = 'atelier.target_cost';
            runDevice.dataset.tip = sess.cost_basis || 'Live remote machine time and estimated cost.';
        } else if (rem) {
            if (rem.elapsed_s != null) extra.push(`Elapsed ${formatClock(rem.elapsed_s)}`);
            const sp = formatSpend(rem);
            if (sp) extra.push(sp);
            if (rem.cuda_train_backend) extra.push(cudaBackendLabel(rem.cuda_train_backend));
            runDevice.dataset.note = 'atelier.target_cost';
            runDevice.dataset.tip = rem.cost_basis || 'Recorded remote run time and estimated cost.';
        } else {
            runDevice.dataset.note = 'atelier.target';
            delete runDevice.dataset.tip;
        }
        runDevice.textContent = [baseDevice, ...extra].filter(Boolean).join(' · ');
    }
    function displayValue(v) { if (typeof v === 'boolean')
        return v ? 'On' : 'Off'; if (v == null || v === '')
        return '—'; if (Array.isArray(v))
        return v.map(displayValue).join(', '); if (typeof v === 'object')
        return Object.entries(v).map(([k, v]) => `${k}: ${displayValue(v)}`).join(' · '); return displayText(String(v)); }
    function drawSheet() { const s = A.jobSpec || spec(), key = JSON.stringify(s); if (sheet.dataset.key === key)
        return; sheet.dataset.key = key; sheet.replaceChildren(h('dt', null, 'Method'), h('dd', null, byId(s.method)?.label || s.method)); for (const f of A.cat.fields) {
        const v = s[f.key];
        sheet.append(h('dt', null, f.label), h('dd', { class: equal(v, f.default) ? '' : 'changed', 'data-note': 'atelier.' + f.key }, displayValue(v)));
    } for (const [k, v] of Object.entries(s))
        if (!A.F[k] && k !== 'method')
            sheet.append(h('dt', null, k.replaceAll('_', ' ')), h('dd', null, displayValue(v))); }
    function commandDialog() {
        const s = A.jobSpec || spec(), payload = JSON.stringify(s, null, 2);
        const quote = x => "'" + x.replaceAll("'", "'\\''") + "'";
        const command = `cat > bistro-run-spec.json <<'BISTRO_SPEC'\n${payload}\nBISTRO_SPEC\npython -m bistro_local.train check bistro-run-spec.json\n# Start with the same RunSpec using the local page/API, or put it in a new job directory:\nmkdir bistro-run\ncp bistro-run-spec.json bistro-run/spec.json\npython -m bistro_local.train run bistro-run`;
        openDialog('at-command', { title: 'Command line', build: (b) => { b.append(read('Run from the kit environment. The command writes a new spec and a new run directory; choose an unused directory name.'), h('pre', { class: 'a-log', style: { maxHeight: '25rem', overflow: 'auto', fontSize: '1rem', whiteSpace: 'pre-wrap' } }, command), btn('Copy command', () => copy(command, 'Command copied'), 'quiet')); } });
    }
    async function loadJobs() { try {
        const r = await api('/api/train/jobs');
        if (disposed)
            return;
        A.jobs = (r.jobs || []).filter(j => (j.kind || 'train') !== 'eval');
        drawJobs();
    }
    catch (e) {
        if (!disposed)
            jobsBox.textContent = fail(e);
    } }
    function drawJobs() { jobsBox.replaceChildren(); if (!A.jobs.length) {
        jobsBox.append(read('No runs yet.'));
        return;
    } for (const j of A.jobs) {
        const rem = j.remote || null;
        const remMeta = rem ? [rem.elapsed_s != null ? formatClock(rem.elapsed_s) : '', formatSpend(rem)].filter(Boolean).join(' · ') : '';
        const line = h('div', { class: 'a-job' }, h('div', { class: 'a-job-name' }, j.name || j.id), read([byId(j.method)?.label || j.method, j.state, j.target_label || j.device || '', remMeta].filter(Boolean).join(' · ')), h('div', { class: 'a-row' }, btn('Open', () => { viewJob(j.id); showRun('log'); }, 'open'), btn('Delete', async () => { try {
            await api('/api/train/forget', { id: j.id });
            if (A.job === j.id) {
                A.job = null;
                A.jobSpec = null;
                A.jobStatus = null;
                A.ev = [];
                A.offset = 0;
                log.textContent = 'Nothing has run with this setup yet. Earlier runs are under RUNS.';
            }
            await loadJobs();
        }
        catch (e) {
            toast({ kind: 'err', text: fail(e) });
        } }, 'danger', { disabled: LIVE.has(j.state), 'data-tip': LIVE.has(j.state) ? 'Stop this run before deleting it.' : 'Deletes the selected run after confirmation.' })));
        if (j.parent)
            line.prepend(read(`Fork of ${j.parent} at update ${j.fork_step}`));
        jobsBox.append(line);
    } }
    let polling = false, pollAgain = false;
    async function viewJob(id) { A.job = id; A.ev = []; A.offset = 0; A.jobSpec = null; A.jobStatus = null; A.checkpoints = []; A.rel = { anc: [], kids: [] }; await poll(); readRelatives(id); }
    async function readRelatives(id) { const readJob = async (jid) => { try {
        const r = await api(`/api/train/job?id=${encodeURIComponent(jid)}&since=0`);
        return { status: r.status || {}, metrics: (r.events || []).filter(e => e.kind === 'metric') };
    }
    catch {
        return null;
    } }; const rel = { anc: [], kids: [] }; let cur = A.jobs.find(j => j.id === id); for (let n = 0; cur?.parent && n < 8; n++) {
        const r = await readJob(cur.parent);
        if (!r)
            break;
        rel.anc.push({ name: r.status.name || cur.parent, metrics: r.metrics.filter(e => e.step <= cur.fork_step) });
        cur = r.status;
    } for (const child of A.jobs.filter(j => j.parent === id).slice(0, 4)) {
        const r = await readJob(child.id);
        if (r)
            rel.kids.push({ name: child.name, metrics: r.metrics });
    } if (!disposed && A.job === id) {
        A.rel = rel;
        runCharts(chartsBox, A.ev.filter(e => e.kind === 'metric'), rel);
    } }
    async function poll() {
        if (disposed || !A.job)
            return;
        if (polling) {
            pollAgain = true;
            return;
        }
        polling = true;
        const id = A.job;
        try {
            const r = await api(`/api/train/job?id=${encodeURIComponent(id)}&since=${A.offset}`);
            if (disposed || id !== A.job)
                return;
            A.offset = r.offset;
            A.ev.push(...r.events || []);
            A.ev = A.ev.slice(-6000);
            if (r.spec) {
                A.jobSpec = r.spec;
                A.outputRoot = r.spec.output_dir || A.outputRoot;
                if (A.outputRoot)
                    outputPath.textContent = A.outputRoot;
            }
            const st = r.status || {}, live = LIVE.has(st.state);
            A.jobStatus = st;
            A.finish = r.finish || {};
            drawFinish(st);
            stopB.hidden = !live;
            const liveSess = st.remote?.session_id ? budgetCompute?.sessions?.find(row => row.id === st.remote.session_id) : null;
            const elapsedSec = st.remote?.elapsed_s != null ? st.remote.elapsed_s : (st.remote?.started_at ? Math.max(0, Date.now() / 1000 - st.remote.started_at) : null);
            const spendLabel = formatSpend(liveSess || st.remote);
            const statusBits = [st.state, st.phase, st.name];
            const last = [...A.ev].reverse().find(e => e.kind === 'metric' && e.step != null);
            if (last) statusBits.push(`update ${last.step} / ${last.max_steps || A.jobSpec?.max_steps || '?'}`);
            if (elapsedSec != null) statusBits.push(`elapsed ${formatClock(elapsedSec)}`);
            if (liveSess?.seconds_left != null && live) statusBits.push(`left ${formatClock(liveSess.seconds_left)}`);
            if (spendLabel) statusBits.push(spendLabel);
            status.textContent = statusBits.filter(Boolean).join(' · ');
            const error = [...A.ev].reverse().find(e => e.kind === 'error');
            errors.textContent = error ? [error.text, ...(error.tail || []).slice(-3)].filter(Boolean).join('\n') : '';
            const logs = A.ev.filter(e => ['log', 'phase', 'recovery', 'warning', 'stopped', 'done', 'cuda_opt'].includes(e.kind)).map(e => e.kind === 'cuda_opt' ? formatCudaOptEvent(e) : (e.text || e.message || '')).filter(Boolean);
            if (error?.tail)
                logs.push(...error.tail);
            if (error?.text)
                logs.push(error.text);
            const y = log.scrollTop;
            log.textContent = logs.join('\n') || 'The run has not emitted log lines yet.';
            log.scrollTop = y;
            const ms = A.ev.filter(e => e.kind === 'metric' && e.step != null);
            A.checkpoints = [...new Map(A.ev.filter(e => e.kind === 'checkpoint').map(e => [e.step, e])).values()].sort((a, b) => a.step - b.step);
            rv.update(ms, A.checkpoints);
            runCharts(chartsBox, ms, { ...A.rel, live });
            memoryChart(memoryBox, A.ev, A.budget);
            if (last)
                sch.set({ step: last.step });
            drawTimeline();
            drawArtifacts();
            drawHeader();
            drawSheet();
        }
        catch (e) {
            if (!disposed && id === A.job)
                errors.textContent = 'Could not read this run: ' + fail(e);
        }
        finally {
            polling = false;
            if (pollAgain) {
                pollAgain = false;
                poll();
            }
        }
    }
    function drawTimeline() { timeline.replaceChildren(); if (!A.checkpoints?.length) {
        timeline.append(read('Select a run to see its saved checkpoints.'));
        return;
    } for (const ck of A.checkpoints) {
        const b = btn('Update ' + ck.step, () => { popover(b, 'Checkpoint · ' + ck.step, h('div', { class: 'a-page' }, read(ck.optimizer ? 'Weights, optimizer and schedule saved.' : 'Weights saved; optimizer and schedule restart.'), values(ck.path), h('div', { class: 'a-row' }, btn('Resume', () => forkRun(ck.step, true), 'run'), btn('Fork with changes…', () => forkRun(ck.step, false), 'open'), btn('Evaluate…', () => { closePop(); evaluateFrom({ job: A.job, model: A.jobSpec?.model, path: ck.path, step: ck.step }); }, 'open'), btn('Reveal', () => reveal(ck.path), 'open'))), { width: 500 }); }, 'open', { 'data-note': 'atelier.resume' });
        timeline.append(b);
    } }
    async function forkRun(step, start) { closePop(); try {
        const r = await api('/api/train/fork', { id: A.job, step, start });
        if (r.errors?.length)
            throw Error(r.errors.join(' · '));
        if (start) {
            await loadJobs();
            viewJob(r.job.id);
            showRun('log');
        }
        else {
            A.fork = { parent: r.spec.parent, fork_step: r.spec.fork_step, fork_exact: r.spec.fork_exact, resume: r.spec.resume };
            applyRecipe({ name: 'Fork settings', spec: r.spec });
            A.jobSpec = null;
            open('output');
        }
    }
    catch (e) {
        toast({ kind: 'err', text: fail(e) });
    } }
    function drawArtifacts() { artifacts.replaceChildren(); const path = A.ev.findLast(e => e.kind === 'artifact')?.path; if (path)
        outputPath.textContent = path; for (const a of A.ev.filter(e => e.kind === 'artifact'))
        artifacts.append(unit(h('div', { class: 'a-label' }, a.role), values(a.path), h('div', { class: 'a-row' }, btn('Reveal', () => reveal(a.path), 'open'), btn('Copy path', () => copy(a.path), 'quiet'), a.role === 'adapter' ? btn('Evaluate…', () => evaluateFrom({ job: A.job, model: A.jobSpec?.model, path: a.path }), 'open') : null, A.jobSpec?.method === 'decision' && a.role === 'adapter' ? btn('Predict in BISTRO', () => predictIn(a.path), 'open') : null))); if (!artifacts.childNodes.length)
        artifacts.append(read('No saved artifacts for this run.')); }
    async function finishAction(op, confirmed = false) {
        try {
            const r = await api('/api/train/finish_run', { id: A.job, op, confirm_low_space: confirmed,
                ...(op === 'merge' ? { merged_precision: val('merged_precision') } : {}) });
            if (r.confirmation_required) { spaceConfirmation(r.space, () => finishAction(op, true)); return; }
            if (op === 'chat') {
                const cid = Object.keys(S.comps).find(k => S.comps[k].p?.elem_id === 'nx-model-chooser');
                if (cid != null) {
                    const choices = (prop(+cid, 'choices') || []).filter(c => (Array.isArray(c) ? c[1] : c) !== r.model);
                    apply(+cid, { __type__: 'update', choices: [...choices, [A.finish.name || r.model, r.model]], value: r.model });
                }
                A.pin = ''; UI.go('bistro'); toast({ kind: 'ok', text: 'Merged model loaded for chat' });
            }
            else await poll();
        } catch (e) { toast({ kind: 'err', text: fail(e) }); }
    }
    function drawFinish(st) {
        finishActions.replaceChildren();
        const f = A.finish;
        finishActions.hidden = st.state !== 'done' || !f.state;
        if (finishActions.hidden) return;
        if (f.state === 'needs_confirmation') {
            finishActions.append(read('Adapter saved. A drive has less than 20 GB free; merging awaits confirmation.'),
                btn('Review space and merge…', () => finishAction('merge'), 'open'));
        } else if (f.state === 'error') {
            finishActions.append(read('Training saved. ' + f.error), btn('Retry output preparation', () => finishAction('merge'), 'open'));
        } else if (f.state === 'ready') {
            finishActions.append(h('div', { class: 'a-label' }, `${f.name} · ${f.precision}`),
                read(f.recommendation.text), h('div', { class: 'a-row' },
                    btn('Chat with it', () => finishAction('chat'), 'run', { disabled: !f.registered }),
                    btn('Compare with the base', async () => {
                        evaluateFrom({ model: f.path });
                        const base = A.jobSpec?.model_id || A.jobSpec?.model;
                        let catalog;
                        try { catalog = await api('/api/evals/catalog'); }
                        catch (e) { toast({ kind: 'err', text: fail(e) }); return; }
                        openDialog('r6-compare', { title: 'Compare with the base', build(body, sc, dlg, close) {
                            const task = h('select', { class: 'in', 'aria-label': 'Comparison task' },
                                ...catalog.tasks.filter(t => !t.errors?.length).map(t => h('option', { value: t.task }, t.title || t.task)));
                            const rows = h('input', { class: 'in', type: 'number', min: 1, value: 16, 'aria-label': 'Comparison rows' });
                            const error = read();
                            body.append(read('SALON is set to the merged model. Compare both models on the same seeded rows, then select their results in SALON · Compare.'),
                                values('Merged · ' + f.path), values('Base · ' + base),
                                h('label', {}, 'Task', task), h('label', {}, 'Rows per model', rows), error,
                                btn('Run comparison', async () => {
                                    try {
                                        if (!Number.isInteger(+rows.value) || +rows.value < 1) throw Error('Choose at least one comparison row.');
                                        await api('/api/train/finish_run', { id: A.job, op: 'compare', tasks: [{ task: task.value, limit: +rows.value }] });
                                        close(); toast({ kind: 'ok', text: 'Base and merged evaluations queued in SALON' });
                                    } catch (e) { error.textContent = fail(e); }
                                }, 'run'),
                                h('div', { class: 'a-row' }, btn('Merged model', () => { close(); evaluateFrom({ model: f.path }); }, 'open'),
                                    btn('Base model', () => { close(); evaluateFrom({ model: base }); }, 'open')));
                        } });
                    }, 'open')));
        }
    }
    function pasteDialog() { openDialog('at-paste', { title: 'Text → dataset', build: (b, s, d, close) => { d.style.setProperty('--dw', '42rem'); const text = h('textarea', { class: 'ta', rows: 14, placeholder: 'Paste conversations, records, a table, or documents' }), name = h('input', { class: 'in', placeholder: 'Dataset name' }), result = read(); b.append(text, name, btn('Make dataset', async () => { try {
            const r = await api('/api/train/paste', { text: text.value, name: name.value });
            put('data', r.path);
            close();
            toast({ kind: 'ok', text: `${r.rows} rows · ${r.shape}` });
        }
        catch (e) {
            result.textContent = fail(e);
        } }, 'run'), result); } }); }
    // All field changes update existing controls. Method and optimizer changes replace only their own dials.
    for (const f of A.cat.fields) {
        let previous = val(f.key);
        sc.watch(idOf(f.key), kind => { if (kind !== 'value' || updatingChoices)
            return; const next = val(f.key); if (equal(previous, next)) return; previous = next;
            A.check = null; if (f.key === 'data') {
            A.roles = null;
            A.info = null;
            A.splits = null;
            A.lengths = null;
            splitsDataset = '';
            sampleAt = 0;
            inspectRequest.set(null);
        } if (f.key === 'data_subset')
            updateSplitChoices(); if (['data', 'data_subset', 'data_split'].includes(f.key)) {
            A.info = null; A.lengths = null; sampleAt = 0;
            inspectSoon();
        } if (['chat_template', 'template_repo', 'max_length', 'truncation', 'responses_only', 'response_tag', 'packing'].includes(f.key)) {
            lengthsSoon();
        } if (f.key === 'optimizer') {
            optKey = '';
            put('optimizer_params', {});
        } if (f.key === 'target') budgetSoon();
        drawSample(); refreshSoon(); });
    }
    const chooser = Object.keys(S.comps).find(k => S.comps[k].p?.elem_id === 'nx-model-chooser');
    let previousMenu = menuModel();
    if (chooser != null)
        sc.watch(+chooser, kind => { if (kind === 'value') {
            const now = menuModel();
            if (now !== previousMenu) {
                previousMenu = now;
                if (now)
                    A.pin = '';
                lengthsSoon();
                refreshSoon();
            }
        } });
    sc.add(onDrop(paths => { if (paths?.[0]) {
        put('data', paths[0]);
        open('data');
    } }));
    let draftVersion = null;
    sc.add(effect(() => { const jobs = topic('jobs').value; void jobs; if (!disposed) {
        // only a run in progress takes the panel on its own: otherwise it shows the setup the Menu's model makes now, and
        // finished runs wait under RUNS (owner, 2026-11-21: "These are old logs here")
        loadJobs().then(() => { const live = A.jobs.find(j => LIVE.has(j.state));
            if (!A.job && live)
                viewJob(live.id);
            else
                poll(); });
    } }));
    sc.add(effect(() => { const ws = topic('workspace').value, runtime = topic('runtime').value; A.runtime = runtime; runtimeFacts.dataset.runtime = runtime?.status || 'idle'; if (ws)
        A.workspace = ws; refreshSoon(); }));
    sc.add(watchCompute(compute => {
        if (disposed) return;
        budgetCompute = compute;
        A.cat.targets.remote = compute.targets;
        const target = get(idOf('target'));
        if (target?.includes(':session/') && compute.sessions.some(s => target === `${s.provider}:session/${s.id}` && s.state === 'stopped')) {
            const previous = (A.cat.targets.local || []).find(t => t.id === store('atelier.local-target') && byId(spec().method).backends[t.framework]);
            put('target', previous?.id || 'auto');
            const label = previous ? describe(previous) : 'Auto';
            noteRestoredBackend(target.split(':session/', 2)[1], label);
            toast({ kind: 'ok', text: 'Runs on restored to ' + label });
        }
        drawTargets();
        syncFields(spec());
        drawHeader();
        budgetSoon();
    }));
    api('/api/compute/status', {}).then(c => {
        if (disposed || !c || budgetCompute) return;
        budgetCompute = c;
        A.cat.targets.remote = c.targets || [];
        drawTargets();
        syncFields(spec());
        drawHeader();
    }).catch(() => {});
    // Draft changes have no state topic yet; the existing page/operator bridge remains isolated to this view.
    let followTimer, draftDelay = 250;
    async function followDraft() { if (disposed)
        return; try {
        const r = await api('/api/train/draft?v=' + (draftVersion ?? -1) + '&wait=20');
        draftDelay = 250;
        if (disposed)
            return;
        if (draftVersion == null) {
            draftVersion = r.v;
            // First poll: adopt the version number, but an agent's spec (e.g. the Prune tab's Heal button) set
            // while this page was closed must still be applied, or it is silently dropped.
            if (r.by !== 'page' && r.spec)
                applyRecipe({ name: 'Settings from an agent', spec: r.spec });
        }
        else if (r.v > draftVersion) {
            draftVersion = r.v;
            if (r.by !== 'page' && r.spec)
                applyRecipe({ name: 'Settings from an agent', spec: r.spec });
        }
    }
    catch { draftDelay = Math.min(15000, Math.max(2500, draftDelay * 2)); } if (!disposed)
        followTimer = setTimeout(followDraft, draftDelay); }
    const oldSplit = store('atelier.divider');
    if (oldSplit)
        root.style.gridTemplateColumns = `var(--rail) minmax(0,${oldSplit}fr) .35rem minmax(0,1fr)`;
    let divider = null;
    grip.onpointerdown = e => { divider = root.getBoundingClientRect(); grip.setPointerCapture(e.pointerId); };
    grip.onpointermove = e => { if (!divider)
        return; const width = divider.width - rail.clientWidth, r = Math.max(.8, Math.min(1.8, (e.clientX - divider.left - rail.clientWidth) / (width - (e.clientX - divider.left - rail.clientWidth)))); root.style.gridTemplateColumns = `var(--rail) minmax(0,${r}fr) .35rem minmax(0,1fr)`; store('atelier.divider', r); };
    grip.onpointerup = grip.onpointercancel = () => { divider = null; };
    grip.onkeydown = e => { if (!['ArrowLeft', 'ArrowRight'].includes(e.key))
        return; e.preventDefault(); const r = Math.max(.8, Math.min(1.8, (store('atelier.divider') || 1.12) + (e.key === 'ArrowRight' ? .05 : -.05))); root.style.gridTemplateColumns = `var(--rail) minmax(0,${r}fr) .35rem minmax(0,1fr)`; store('atelier.divider', r); };
    A.view = { sync: refresh, open, foldMethod: () => { methodOpen = false; syncMethodFold(); } };
    methods();
    refresh();
    open(SECTIONS.some(([k]) => k === store('atelier.rail')) ? store('atelier.rail') : 'method');
    if (val('data'))
        inspectSoon();
    followDraft();
    outputPath.textContent = 'The exact output directory appears when the run is created.';
    const startup = setTimeout(async () => { if (disposed || !A.cat.targets.probing)
        return; try {
        A.cat.targets = await api('/api/train/targets');
        refresh();
    }
    catch { } }, 3000);
    return { root, sc, open, toggle: () => { }, dispose() { disposed = true; clearTimeout(startup); clearTimeout(followTimer); sc.dispose(); A.view = null; } };
}
function applyRecipe(r) { store('atelier.recipe', r.name || null); window.dispatchEvent(new CustomEvent('atelier:recipe', { detail: { name: r.name } })); const s = r.spec || {}; if (s.method && byId(s.method))
    A.method = s.method; if (s.model)
    A.pin = s.model; for (const [k, v] of Object.entries(s))
    if (A.ids[k] != null && k !== 'model')
        put(k, v); A.view?.foldMethod?.(); A.view?.sync(); toast({ kind: 'ok', text: r.name || 'Settings applied' }); }
// the rail-head form (2026-11-19): RECIPE, the recipe in use as the chooser, + to save; same calls as the bar below
export function atelierRecipeHead(into) {
  into.classList.add('nx-rh');
  const pick = h('button', { type: 'button', class: 'nx-rh-pick', 'aria-haspopup': 'menu', 'data-tiph': 'Recipe',
    'data-tipmd': 'A recipe sets the whole training setup at once: method, data, weights, steps, optimizer and output. Published starting points come first, then the ones you saved.' });
  const label = () => pick.replaceChildren(h('span', null, store('atelier.recipe') || 'Defaults'), h('i', null, '▾'));
  label();
  window.addEventListener('atelier:recipe', label);
  pick.onclick = async () => {
    const r = await api('/api/train/recipes').catch(() => ({ recipes: A.cat?.recipes || [] }));
    const cur = store('atelier.recipe');
    menu(pick, [{ head: 'Starting points' }, ...r.recipes.filter(x => x.builtin).map(x => ({ label: x.name, key: x.name === cur ? 'active' : null, run: () => applyRecipe(x) })),
      ...(r.recipes.some(x => !x.builtin) ? ['-', { head: 'Saved' }, ...r.recipes.filter(x => !x.builtin).map(x => ({ label: x.name, key: x.name === cur ? 'active' : null, run: () => applyRecipe(x) })),
        '-', ...r.recipes.filter(x => !x.builtin).map(x => ({ label: 'Delete · ' + x.name, run: async () => { await api('/api/train/recipes', { delete: x.name }); toast({ text: 'Deleted ' + x.name }); } }))] : [])]);
  };
  const save = h('button', { type: 'button', class: 'nx-icon-btn nx-rh-save', 'aria-label': 'Save as a recipe', 'data-tip': 'Save the whole training setup as a recipe' }, '+');
  save.onclick = () => {
    const name = h('input', { class: 'in', placeholder: 'Recipe name' });
    const go = async () => { const n = name.value.trim(); if (!n) return; try { await api('/api/train/recipes', { save: { name: n, spec: spec() } }); store('atelier.recipe', n); label(); closePop(); toast({ kind: 'ok', text: 'Recipe saved · ' + n }); } catch (e) { toast({ kind: 'err', text: fail(e) }); } };
    name.addEventListener('keydown', e => { if (e.key === 'Enter') go(); });
    popover(save, 'Save recipe', h('div', { class: 'a-row' }, name, btn('Save', go, 'run')), { width: 400 });
    name.focus();
  };
  into.append(h('span', { class: 'nx-rh-w' }, 'Recipe'), pick, save);
}
export function atelierBar(into) { if (!into)
    return; if (!A.cat) {   // the catalogue arrives after the bars are first drawn: fill the RECIPE group in when it does
    const t0 = Date.now(), wait = setInterval(() => { if (!into.isConnected || Date.now() - t0 > 60000) return clearInterval(wait); if (A.cat) { clearInterval(wait); if (!into.querySelector('[data-recipe]')) atelierBar(into); } }, 250);
    return; } const pick = btn('Choose…', async () => { const r = await api('/api/train/recipes').catch(() => ({ recipes: A.cat.recipes || [] })); menu(pick, [{ head: 'Starting points' }, ...r.recipes.map(x => ({ label: x.name, run: () => applyRecipe(x) })), ...(r.recipes.some(x => !x.builtin) ? ['-', { head: 'Saved recipes' }, ...r.recipes.filter(x => !x.builtin).map(x => ({ label: 'Delete · ' + x.name, run: async () => { await api('/api/train/recipes', { delete: x.name }); toast({ text: 'Deleted ' + x.name }); } }))] : [])]); }, 'open', { 'data-tip': 'Published starting points and saved recipes' }), save = btn('Save…', () => { const name = h('input', { class: 'in', placeholder: 'Recipe name' }); popover(save, 'Save recipe', h('div', { class: 'a-row' }, name, btn('Save', async () => { try {
    await api('/api/train/recipes', { save: { name: name.value, spec: spec() } });
    closePop();
    toast({ kind: 'ok', text: 'Recipe saved' });
}
catch (e) {
    toast({ kind: 'err', text: fail(e) });
} }, 'run')), { width: 400 }); name.focus(); }, 'open'); into.append(h('span', { class: 'nx-bar-sep' }), h('span', { class: 'nx-bar-word' }, 'Recipe'), h('div', { class: 'nx-bar-grp', 'data-recipe': '' }, pick, save)); window.dispatchEvent(new Event('bistro:bars')); }
function predictIn(path) { UI.go('bistro', 'Guided Generation · Typed Workflows'); const timer = setTimeout(() => { const id = Object.keys(S.comps).find(k => S.comps[k].p?.label === 'Native Decision Request'); if (!id)
    return; let v = {}; try {
    v = JSON.parse(get(+id) || '{}');
}
catch { } set(+id, JSON.stringify({ ...v, model: path, backend: v.backend || 'auto' }, null, 2), { user: true }); }, 300); }
