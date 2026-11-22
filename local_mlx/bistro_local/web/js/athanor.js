// ATHANOR · MERGE & WEIGHTS. Merge whole models with MergeKit, or program the weights directly: by hand (the rule
// language of merge/wsl.py, after webWeightSpace) or by an external LLM that writes, scores and revises programs (after
// iWSP). Every run is a child job on the host; its outputs register in the library and open in BISTRO or SALON.
// MergeKit's method list and parameters come from MergeKit itself (/api/athanor/catalog), so fields follow its registry.
import { S, api, apply, prop, store } from './core.js';
import { signal, effect, el, each, dispose } from './rx.js';
import { fieldSet } from './fields.js';
import { toast, UI } from './ui.js';
import { glyph } from './sigils.js';
import { evaluateFrom } from './salon.js';

const STAGES = [['merge', 'Merge', 'o', 'Merge whole models with MergeKit'],
                ['program', 'Program', 'O', 'Edit the weights with a program'],
                ['agent', 'Agent', 'z', 'An LLM writes the program, reads the results and revises it'],
                ['map', 'Map', 'B', 'Every tensor of the base model, and what the program touches']];
const LLMS = [['OpenRouter · Claude Opus', 'openrouter:anthropic/claude-opus-5.5'], ['OpenRouter · GPT', 'openrouter:openai/gpt-6.1'],
              ['OpenRouter · Gemini', 'openrouter:google/gemini-4-pro'], ['Anthropic · Claude Opus', 'anthropic:claude-opus-5-5'],
              ['Ollama (local)', 'ollama:qwen3:8b']];
const cat = signal(null);
const loadCat = () => api('/api/athanor/catalog').then(r => { cat.value = r; }, e => toast({ kind: 'err', text: String(e.message || e) }));
const f3 = v => (v == null || Number.isNaN(+v) ? '—' : (+v).toFixed(3));
const lines = t => String(t || '').split('\n').map(s => s.trim()).filter(Boolean);
const fmtParams = n => (n >= 1e6 ? (n / 1e6).toFixed(1) + 'M' : n >= 1e3 ? (n / 1e3).toFixed(0) + 'K' : String(n));
const menuModel = () => {
  const id = Object.keys(S.comps).find(k => S.comps[k].p?.elem_id === 'nx-model-chooser');
  const v = id != null ? S.val[id] : '';
  return typeof v === 'string' && !/^(choose|—)/i.test(v) ? v : '';
};

function fields(c) {
  const methods = c.methods, has = (name, scope) => methods.filter(m => m.parameters.some(p => p.name === name && (!scope || p.scope.startsWith(scope)))).map(m => m.id);
  const perModel = [...new Set(methods.flatMap(m => m.parameters.filter(p => p.scope.startsWith('per model')).map(p => p.name)))];
  const shared = [...new Map(methods.flatMap(m => m.parameters.filter(p => p.scope === 'once').map(p => [p.name, p]))).values()];
  const methodOf = () => methods.find(m => m.id === P?.get('method')) || {};
  const colShown = name => () => (methodOf().parameters || []).some(p => p.name === name && p.scope.startsWith('per model'));
  return [
    { key: 'method', label: 'Method', type: 'select', default: 'slerp', stage: 'merge', choices: methods.map(m => [m.title, m.id]),
      info: 'How the weights are combined. Each method\'s parameters appear below it; its source is in the note.' },
    { key: 'base_model', label: 'Base model', type: 'model', default: '', stage: 'merge', placeholder: 'org/model or a folder',
      when: { method: methods.filter(m => ['required', 'optional'].includes(m.base)).map(m => m.id) },
      info: 'The model the others are measured against: task vectors are each model minus this one.' },
    { key: 'models', label: 'Models', type: 'rows', default: [{ _k: 'm1', model: '' }, { _k: 'm2', model: '' }], stage: 'merge', addable: true, removable: true,
      when: { method: { not: ['passthrough'] } }, empty: 'Add the models to merge',
      columns: [{ key: 'model', label: 'Model', type: 'text', width: 'minmax(0, 2fr)', placeholder: 'org/model or a folder' },
                ...perModel.map(n => ({ key: n, label: n, type: 'text', width: '6.2rem', placeholder: 'default', show: colShown(n) }))],
      info: 'Each row is one model. A value may be a single number, or a list such as `0, 0.5, 1` for a per-layer gradient (interpolated across the blocks).' },
    { key: 'slices', label: 'Layer ranges', type: 'rows', default: [{ _k: 's1', model: '', from: 0, to: 8 }], stage: 'merge', addable: true, removable: true,
      when: { method: ['passthrough'] }, empty: 'Add layer ranges in the order they are stacked',
      columns: [{ key: 'model', label: 'Model', type: 'text', width: 'minmax(0, 2fr)', placeholder: 'org/model' },
                { key: 'from', label: 'From', type: 'number', min: 0, step: 1, width: '4.5rem' }, { key: 'to', label: 'To', type: 'number', min: 1, step: 1, width: '4.5rem' }],
      info: 'Blocks [from, to) of each model, stacked top to bottom: a frankenmerge.' },
    ...shared.map(p => ({ key: 'p_' + p.name, label: p.name,
      type: p.type === 'boolean' ? 'toggle' : (p.type === 'integer' ? 'number' : 'text'),
      default: p.default ?? (p.type === 'boolean' ? false : ''),
      placeholder: p.type === 'boolean' ? '' : (p.required ? 'e.g. 0.5 or 0, 1' : 'default'),
      stage: 'merge', step: p.type === 'integer' ? 1 : 0.01, when: { method: has(p.name, 'once') }, info: p.about || '' })),
    { key: 'dtype', label: 'Precision', type: 'select', default: 'bfloat16', stage: 'merge', choices: [['bfloat16', 'bfloat16'], ['float16', 'float16'], ['float32', 'float32']] },
    { key: 'tokenizer_source', label: 'Tokenizer', type: 'select', default: '', stage: 'merge', choices: [['First model', ''], ['Base model', 'base'], ['Union of all', 'union']],
      info: 'Union builds a vocabulary holding every model\'s tokens; new embeddings are filled from the models that have them.' },
    // program
    { key: 'base', note_key: 'athanor.base', label: 'Base model', type: 'model', default: '', stage: 'program', placeholder: 'the Menu\'s model if blank',
      info: 'The model the program edits or inspects. It must have float weights (bf16, fp16 or fp32).' },
    { key: 'donor', label: 'Donor', type: 'model', default: '', stage: 'program', placeholder: 'for `mix` only',
      info: 'A model with the same shapes; `mix a` moves each selected tensor toward it.' },
    { key: 'preset', label: 'Start from', type: 'select', default: '', stage: 'program', choices: [['—', ''], ...c.presets.map(p => [p.name, p.name])],
      info: 'Examples of the language. Choosing one replaces the program and its concepts.' },
    { key: 'program', label: 'Program', type: 'textarea', lines: 4, default: '', stage: 'program', wide: true, placeholder: 'layers.10-13 steer topic 0.5',
      info: 'One rule per line: `<selector> <op> [args]`, applied in order.\n\n' + Object.entries(c.ops).map(([k, v]) => `**${k}** ${v}`).join('  \n') },
    { key: 'concepts', label: 'Concepts', type: 'rows', default: [], stage: 'program', addable: true, removable: true, empty: 'No concepts: add one for steer or ablate',
      columns: [{ key: 'name', label: 'Name', type: 'text', width: '7rem' }, { key: 'layer', label: 'Block', type: 'number', min: 0, step: 1, width: '4rem' },
                { key: 'positive', label: 'Carries it', type: 'text', width: 'minmax(0, 1fr)' },
                { key: 'negative', label: 'Does not', type: 'text', width: 'minmax(0, 1fr)' }],
      info: 'Examples are separated by `|`. A concept is a direction measured on the model: the mean state after the block on the first examples, minus the mean on the second. Near neighbours as the second set keep what is specific.' },
    { key: 'goal_prompts', label: 'Prompts to compare', type: 'textarea', lines: 2, default: '', stage: 'program', placeholder: 'one per line',
      info: 'Answered greedily by the base and the edited model, side by side, with the next-token KL between them.' },
    { key: 'keep_prompts', label: 'Prompts that should not change', type: 'textarea', lines: 2, default: '', stage: 'program', placeholder: 'one per line',
      info: 'Their KL says how much the edit disturbed what it should leave alone.' },
    { key: 'max_new_tokens', label: 'Answer length', type: 'number', default: 80, min: 8, max: 4096, step: 8, stage: 'program',
      info: 'Greedy tokens generated per comparison prompt (defaults to 80).' },
    { key: 'name', label: 'Output name', type: 'text', default: '', stage: 'out', placeholder: 'saved as athanor/<name>', info: 'The result is written to the library under athanor/<name>.' },
    // agent
    { key: 'llm', label: 'Model that programs', type: 'combo', default: 'openrouter:anthropic/claude-opus-5.5', stage: 'agent', choices: LLMS,
      info: 'Any remote id the app knows (openrouter:, openai:, anthropic:, ollama:). Keys come from the masthead sign-ins.' },
    { key: 'goal', label: 'Goal', type: 'textarea', lines: 3, default: '', stage: 'agent', wide: true, placeholder: 'What the edited model should do differently',
      info: 'Plain words. The LLM sees the goal, the weight map, the base answers and, each round, the edited answers and their KL.' },
    { key: 'rounds', label: 'Rounds', type: 'number', default: 6, min: 1, max: 30, step: 1, stage: 'agent', info: 'Each round is one program, one edit and one comparison.' },
  ];
}

let P = null;

function spec(kind) {
  const v = P.values();
  const num = x => {
    if (x === '' || x == null) return undefined;
    const s = String(x).trim();
    if (!s) return undefined;
    if (s.includes(',')) {
      return s.split(',').map(t => t.trim()).filter(Boolean).map(t => {
        const n = Number(t);
        return Number.isFinite(n) ? n : t;
      });
    }
    const n = Number(s);
    return Number.isFinite(n) ? n : s;
  };
  if (kind === 'merge') {
    const m = cat.value.methods.find(x => x.id === v.method) || {};
    const params = {};
    for (const p of m.parameters || []) {
      const val = v['p_' + p.name];
      if (p.scope === 'once' && val !== '' && val != null) params[p.name] = p.type === 'boolean' ? !!val : num(val);
    }
    const models = (v.models || []).filter(r => r.model).map(r => {
      const ps = {};
      for (const p of m.parameters || []) if (p.scope.startsWith('per model') && r[p.name] !== '' && r[p.name] != null) ps[p.name] = num(r[p.name]);
      return { model: r.model, parameters: ps };
    });
    const goal = lines(v.goal_prompts), keep = lines(v.keep_prompts);
    const out = {
      kind: 'merge',
      name: v.name,
      merge: {
        method: v.method,
        base_model: v.base_model || undefined,
        models,
        parameters: params,
        slices: (v.slices || []).filter(s => s.model).map(s => ({ model: s.model, from: +s.from, to: +s.to })),
        dtype: v.dtype,
        tokenizer_source: v.tokenizer_source || undefined,
      },
      goal_prompts: goal,
      keep_prompts: keep,
    };
    if (goal.length || keep.length) out.max_new_tokens = +v.max_new_tokens || 80;
    return out;
  }
  const concepts = Object.fromEntries((v.concepts || []).filter(c => c.name).map(c => [c.name, { layer: +c.layer || 0,
    positive: String(c.positive || '').split('|').map(s => s.trim()).filter(Boolean), negative: String(c.negative || '').split('|').map(s => s.trim()).filter(Boolean) }]));
  const common = { name: v.name, base: v.base || menuModel(), donors: v.donor ? [v.donor] : [], concepts,
                   goal_prompts: lines(v.goal_prompts), keep_prompts: lines(v.keep_prompts), max_new_tokens: +v.max_new_tokens || 80 };
  if (kind === 'edit') return { kind: 'edit', program: v.program, ...common };
  return { kind: 'agent', llm: v.llm, goal: v.goal, rounds: +v.rounds || 6, ...common };
}

export function mountAthanor() {
  const section = signal(store('athanor.sec') || 'merge');
  const root = el('div', { class: 'nx-mod at ath', 'data-mod': 'athanor' });
  const stops = [];
  let built = false, V = null;
  const build = () => {
    if (built || !cat.value) return;
    built = true;
    P = fieldSet(fields(cat.value), { name: 'athanor', ctx: () => ({ fw: 'torch' }) });
    const job = signal(null), ev = signal([]), info = signal(null), wm = signal(null), chk = signal(null), plan = signal(null), history = signal([]);
    const inspected = signal(null);
    let off = 0, timer = null;
    const refreshHistory = () => api('/api/athanor/history').then(r => { history.value = r.jobs; }, () => {});
    const follow = id => {
      clearInterval(timer); job.value = id; ev.value = []; off = 0;
      const pull = () => api(`/api/athanor/job?id=${encodeURIComponent(id)}&since=${off}`).then(r => {
        if (job.value !== id) return;
        off = r.offset; info.value = r; if (r.events.length) ev.value = [...ev.value, ...r.events];
        if (!r.running && !r.events.length) { clearInterval(timer); timer = null; refreshHistory(); }
      }, () => {});
      pull(); timer = setInterval(pull, 1000);   // only while a job is open; stops with it
    };
    stops.push(() => clearInterval(timer));
    refreshHistory();
    stops.push(effect(() => { store('athanor.sec', section.value); }));
    stops.push(effect(() => {   // a preset fills the program and its concepts
      const name = P.get('preset');
      const p = cat.value.presets.find(x => x.name === name);
      if (!p) return;
      P.set('program', p.program);
      const stamp = Date.now();
      P.setRows('concepts', Object.entries(p.concepts || {}).map(([k, c], i) => ({
        _k: `c_${stamp}_${i}`, name: k, layer: c.layer,
        positive: c.positive.join(' | '), negative: c.negative.join(' | '),
      })));
    }));
    let mapT = null, chkT = null, mapSeq = 0, chkSeq = 0;
    stops.push(effect(() => {   // the weight map & syntax check follow base and program (debounced)
      const base = P.get('base') || menuModel(), program = P.get('program');
      clearTimeout(mapT); clearTimeout(chkT);
      if (!base) { wm.value = null; chk.value = null; inspected.value = null; return; }
      const ms = ++mapSeq;
      mapT = setTimeout(() => api('/api/athanor/map', { base, program }).then(
        r => { if (ms === mapSeq) { wm.value = { ...r, _base: base }; inspected.value = null; } },
        e => { if (ms === mapSeq) wm.value = { error: String(e.message || e) }; }
      ), 450);
      if (program) {
        const cs = ++chkSeq;
        chkT = setTimeout(() => api('/api/athanor/check', { base, program }).then(
          r => { if (cs === chkSeq) chk.value = r; },
          () => {}
        ), 350);
      } else {
        chk.value = null;
      }
    }));
    let planT = null, planSeq = 0;
    const runPlan = (immediate = false) => {
      clearTimeout(planT);
      const m = spec('merge').merge;
      const hasInputs = m.method === 'passthrough' ? m.slices.length > 0 : (m.models.length > 0 || !!m.base_model);
      if (!hasInputs) { plan.value = null; return; }
      const seq = ++planSeq;
      const fire = () => {
        plan.value = { pending: true };
        api('/api/athanor/plan', { merge: m }).then(
          r => { if (seq === planSeq) plan.value = { ...r, summary: `${m.method} · ${m.method === 'passthrough' ? m.slices.length + ' slice' + (m.slices.length === 1 ? '' : 's') : (r.config?.models?.length ?? m.models.length) + ' models'} · ${m.dtype}` }; },
          e => { if (seq === planSeq) plan.value = { ok: false, error: String(e.message || e) }; }
        );
      };
      if (immediate) fire();
      else planT = setTimeout(fire, 500);
    };
    stops.push(() => { clearTimeout(mapT); clearTimeout(chkT); clearTimeout(planT); });
    stops.push(effect(() => {   // auto-validate the MergeKit plan when Merge fields change
      if (section.value !== 'merge') return;
      // Touch reactive fields used by spec('merge')
      P.get('method'); P.get('base_model'); P.get('models'); P.get('slices');
      P.get('dtype'); P.get('tokenizer_source');
      for (const p of (cat.value.methods.find(x => x.id === P.get('method'))?.parameters || [])) {
        if (p.scope === 'once') P.get('p_' + p.name);
      }
      runPlan(false);
    }));

    const kind = () => (section.value === 'merge' ? 'merge' : section.value === 'agent' ? 'agent' : 'edit');
    const start = async () => {
      const s = spec(kind());
      if (!s.name) { toast({ kind: 'err', text: 'Name the output first' }); return; }
      try { const r = await api('/api/athanor/start', s); follow(r.job); refreshHistory(); toast({ kind: 'ok', text: 'Started' }); }
      catch (e) { toast({ kind: 'err', text: String(e.message || e) }); }
    };
    const stop = () => job.value && api('/api/athanor/stop', { id: job.value }).then(() => toast({ text: 'Stopping' }));

    // ── the map: blocks × parts, shaded by size, outlined where the program writes ──
    const COLS = [
      ['q', /attn\.(q_proj|qkv_proj|c_attn)\.weight$/],
      ['k', /attn\.k_proj\.weight$/],
      ['v', /attn\.v_proj\.weight$/],
      ['o', /attn\.(o_proj|out_proj|c_proj|dense)\.weight$/],
      ['gate', /mlp\.(gate_proj|w1|gate_up_proj)\.weight$/],
      ['up', /mlp\.(up_proj|w3|c_fc)\.weight$/],
      ['down', /mlp\.(down_proj|w2|c_proj)\.weight$/],
      ['norms', /(norm|layernorm|ln_\d+)\.(weight|bias)$/],
    ];
    const GLOBALS = [['embed', 'embed'], ['norm', 'norm'], ['head', 'head']];
    const mapView = el('div', { class: 'ath-map' }, () => {
      const m = wm.value;
      if (!m) return el('div', { class: 'at-muted' }, 'Choose a base model (or load one in the Menu)');
      if (m.error) return el('div', { class: 'at-err' }, m.error);
      const touched = new Set((m.touched || []).flatMap(t => t.paths));
      const by = new Map();
      const globals = new Map();
      for (const t of m.tensors) {
        if (t.layer != null) { if (!by.has(t.layer)) by.set(t.layer, []); by.get(t.layer).push(t); }
        else globals.set(t.path, t);
      }
      const maxP = Math.max(1, ...m.tensors.filter(t => t.layer != null).map(t => t.params));
      const describe = hit => hit.length
        ? hit.map(t => `${t.path} (${t.shape.join('×')}, ${t.dtype}, ${fmtParams(t.params)})`).join(' · ')
        : 'none in this block';
      return el('div', { class: 'ath-map-in' },
        el('div', { class: 'at-meta ath-map-meta' },
          `${m._base ? m._base + ' · ' : ''}${m.model_type || 'model'} · ${m.layers} blocks · ${m.heads} heads (${m.kv_heads} kv) × ${m.head_dim} · width ${m.hidden}${m.float ? '' : ' · quantized (edits need float)'}`),
        el('div', { class: 'ath-map-bar' },
          el('div', { class: 'ath-legend' },
            el('span', { class: 'ath-leg' }, el('span', { class: 'ath-c ath-sw' }), 'weight'),
            el('span', { class: 'ath-leg' }, el('span', { class: 'ath-c on ath-sw' }), `edited (${touched.size})`),
            ...GLOBALS.filter(([k]) => globals.has(k)).map(([k, label]) => {
              const t = globals.get(k), on = touched.has(t.path);
              return el('button', { type: 'button', class: 'at-tag' + (on ? ' on' : ''),
                'data-tip': describe([t]), onmouseenter: () => { inspected.value = describe([t]); }, onclick: () => { inspected.value = describe([t]); } }, label);
            }))),
        el('div', { class: 'ath-map-scroll' },
          el('div', { class: 'ath-grid', style: { gridTemplateColumns: `2.8rem repeat(${COLS.length}, minmax(0, 1fr))` } },
            el('span', { class: 'ath-h' }, 'blk'), COLS.map(([n]) => el('span', { class: 'ath-h' }, n)),
            [...by.entries()].flatMap(([li, ts]) => [el('span', { class: 'ath-l' }, String(li)), ...COLS.map(([n, re]) => {
              const hit = ts.filter(t => re.test(t.path));
              const size = hit.reduce((a, t) => a + t.params, 0), on = hit.some(t => touched.has(t.path));
              const tip = hit.length ? hit.map(t => `${t.path} · ${t.shape.join('×')} · ${t.dtype}`).join('\n') : 'none';
              return el('button', { type: 'button', class: 'ath-c' + (on ? ' on' : '') + (hit.length ? '' : ' none'),
                style: { '--w': (Math.sqrt(size / maxP)).toFixed(3) },
                'data-tip': tip,
                onmouseenter: () => { inspected.value = describe(hit); },
                onclick: () => { inspected.value = describe(hit); } });
            })]))),
        el('div', { class: 'ath-map-inspect' }, () => inspected.value || 'Hover or click a cell to inspect tensor shape and dtype'));
    });

    // ── run view ──
    const last = k => [...ev.value].reverse().find(e => e.kind === k);
    const cmpView = rows => el('div', { class: 'ath-cmp' }, rows.map(r => {
      const same = r.text === r.base;
      return el('div', { class: 'ath-row' },
        el('div', { class: 'ath-row-h' },
          el('span', { class: 'at-tag' + (r.set === 'goal' ? ' on' : '') }, r.set || 'prompt'),
          el('span', { class: 'ath-q' }, r.prompt),
          el('span', { class: 'ath-kl' }, `KL ${f3(r.kl)}`, same ? ' · unchanged' : '')),
        el('div', { class: 'ath-pair' },
          el('div', { class: 'ath-col' }, el('div', { class: 'at-sk' }, 'BASE'), el('div', { class: 'ath-ans' }, r.base || '—')),
          el('div', { class: 'ath-col' + (same ? '' : ' changed') }, el('div', { class: 'at-sk' }, 'EDITED'), el('div', { class: 'ath-ans' }, r.text || '—'))));
    }));
    const chooserId = () => Object.keys(S.comps).find(k => S.comps[k].p?.elem_id === 'nx-model-chooser');
    const runView = el('div', { class: 'at-run' },
      el('div', { class: 'at-status' },
        el('span', { class: () => 'at-state ' + (info.value?.running ? 'running' : last('error') ? 'error' : last('stopped') ? 'stopped' : last('done') ? 'done' : (info.value?.state || '')) },
          () => (info.value ? (info.value.running ? 'running' : last('error') ? 'error' : last('stopped') ? 'stopped' : last('done') ? 'done' : (info.value.state || 'stopped')) : '')),
        el('b', null, () => info.value?.spec?.name || ''),
        () => (info.value?.running && last('stage') ? el('span', { class: 'at-muted' }, last('stage').text) : null),
        () => (last('error') ? el('div', { class: 'at-err at-wide' }, last('error').text) : null),
        () => (last('stopped') && last('stopped').text ? el('div', { class: 'at-warn at-wide' }, last('stopped').text) : null)),
      () => { const c = last('compare'); return c && c.rows?.length ? el('div', null, el('div', { class: 'nx-pane-t' }, `Compared · KL goal ${f3(c.kl_goal)} · keep ${f3(c.kl_keep)}`), cmpView(c.rows)) : null; },
      () => { const rs = ev.value.filter(e => e.kind === 'round' && e.program != null); return rs.length ? el('div', null, el('div', { class: 'nx-pane-t' }, 'Rounds'),
        rs.map(r => el('details', { class: 'ath-round' }, el('summary', null, `Round ${r.n}`, r.error ? ` · ${r.error}` : ` · KL goal ${f3(r.kl_goal)} · keep ${f3(r.kl_keep)}`,
          (() => { const s = ev.value.find(e => e.kind === 'round' && e.n === r.n && e.score != null); return s ? ` · score ${s.score}` : ''; })()),
          el('pre', { class: 'ath-prog' }, r.program || ''), r.note ? el('div', { class: 'at-muted' }, r.note) : null, r.rows ? cmpView(r.rows) : null))) : null; },
      () => {
        const a = last('artifact');
        if (!a) return null;
        const target = a.registered || a.path;
        return el('div', { class: 'ath-out' },
          el('div', { class: 'nx-pane-t' }, 'Result'),
          el('div', { class: 'at-kv' },
            a.registered ? el('span', null, 'Library id') : null,
            a.registered ? el('b', null, a.registered) : null,
            a.path && a.path !== a.registered ? el('span', null, 'Path') : null,
            a.path && a.path !== a.registered ? el('b', null, a.path) : null),
          el('div', { class: 'at-row' },
            el('button', { class: 'b open', type: 'button', onclick: () => {
              const id = chooserId();
              if (id != null) {
                const choices = (prop(+id, 'choices') || []).filter(c => (Array.isArray(c) ? c[1] : c) !== target);
                const label = target.split('/').pop() || target;
                apply(+id, { __type__: 'update', choices: [...choices, [label, target]], value: target });
              }
              S.hooks?.refreshMenu?.();
              UI.go('bistro');
            } }, 'Open in BISTRO'),
            el('button', { class: 'b open', type: 'button', onclick: () => evaluateFrom({ model: target }) }, 'Evaluate in SALON'),
            a.program ? el('button', { class: 'b ghost', type: 'button', onclick: () => { P.set('program', a.program); section.value = 'program'; } }, 'Edit this program') : null));
      },
      () => { const logs = ev.value.filter(e => e.kind === 'log').slice(-10); return logs.length ? el('pre', { class: 'at-log' }, logs.map(l => l.text).join('\n')) : null; },
      el('div', { class: 'nx-pane-t' }, 'Runs'),
      el('div', { class: 'at-jobs' }, each(() => history.value, j => j.job, (j, i, item) => el('button', { type: 'button', class: () => 'at-job' + (item.value.job === job.value ? ' on' : ''), onclick: () => follow(item.value.job) },
        el('span', { class: () => 'at-state ' + item.value.state }, () => item.value.state), el('span', { class: 'at-job-n' }, () => `${item.value.kind} · ${item.value.name}`), el('span', { class: 'at-job-t' }, () => item.value.job.slice(4, 13).replace('-', ' ')))),
        () => (history.value.length ? null : el('div', { class: 'at-muted' }, 'No runs yet'))));

    const startB = el('button', { class: 'b primary', type: 'button', onclick: start, '.disabled': () => !!(info.value?.running) },
      () => (section.value === 'merge' ? 'Merge ▶' : section.value === 'agent' ? 'Start agent ▶' : 'Run program ▶'));
    const stopB = el('button', { class: 'b stop', type: 'button', hidden: () => !info.value?.running, onclick: stop }, 'Stop ■');
    const planNote = el('div', { class: 'ath-plan' },
      el('button', { class: 'b sm ghost', type: 'button', onclick: () => runPlan(true) }, 'Check plan'),
      () => {
        const pl = plan.value;
        if (!pl) return el('span', { class: 'at-muted' }, 'Optional MergeKit dry-run validation before starting');
        if (pl.pending) return el('span', { class: 'at-muted' }, 'Checking MergeKit plan…');
        return pl.ok
          ? el('span', { class: 'at-tag ok' }, `Plan ok · ${pl.summary}`)
          : el('span', { class: 'at-err' }, pl.error || 'Invalid merge configuration');
      });
    const checkNote = el('div', { class: 'ath-check' }, () => {
      const c = chk.value;
      if (!c) return el('span', { class: 'at-muted' }, P.get('program') ? 'Checking rule syntax…' : 'Enter rules to validate selectors and tensor dtypes');
      return c.ok
        ? el('span', { class: 'at-tag ok' }, c.touched.map(t => `line ${t.line}: ${t.paths.length} tensor${t.paths.length === 1 ? '' : 's'}`).join(' · '))
        : el('span', { class: 'at-err' }, c.error);
    });

    const promptRow = (includeLen = false) => el('div', { class: 'ath-prompts' + (includeLen ? ' with-len' : '') },
      P.view(f => f.key === 'goal_prompts'),
      P.view(f => f.key === 'keep_prompts'),
      includeLen ? P.view(f => f.key === 'max_new_tokens') : null);

    const panes = {
      merge: el('div', { class: 'ath-sec ath-sec-merge' },
        P.view(f => f.key === 'method' || f.key === 'base_model'),
        el('div', { class: 'ath-rows-box' }, P.view(f => f.key === 'models' || f.key === 'slices')),
        el('div', { class: 'ath-shared-box' }, P.view(f => f.key.startsWith('p_'))),
        el('div', { class: 'ath-g3' }, P.view(f => ['dtype', 'tokenizer_source', 'name'].includes(f.key))),
        promptRow(true),
        planNote),
      program: el('div', { class: 'ath-sec ath-sec-program' },
        P.view(f => f.key === 'base' || f.key === 'donor'),
        el('div', { class: 'ath-g3' }, P.view(f => ['preset', 'max_new_tokens', 'name'].includes(f.key))),
        el('div', { class: 'ath-prog-box' }, P.view(f => f.key === 'program')),
        el('div', { class: 'ath-rows-box' }, P.view(f => f.key === 'concepts')),
        promptRow(false),
        checkNote),
      agent: el('div', { class: 'ath-sec ath-sec-agent' },
        P.view(f => f.key === 'base' || f.key === 'donor'),
        el('div', { class: 'ath-agent-top' },
          P.view(f => f.key === 'llm'),
          P.view(f => f.key === 'name')),
        el('div', { class: 'ath-agent-goal' },
          el('div', { class: 'ath-goal-box' }, P.view(f => f.key === 'goal')),
          el('div', { class: 'ath-agent-nums' }, P.view(f => f.key === 'rounds' || f.key === 'max_new_tokens'))),
        el('div', { class: 'ath-rows-box' }, P.view(f => f.key === 'concepts')),
        promptRow(false)),
      map: el('div', { class: 'ath-sec ath-sec-map' },
        P.view(f => f.key === 'base'),
        mapView),
    };
    const rail = el('nav', { class: 'nx-rail' }, STAGES.map(([k, label, g, hint]) => el('button', { class: 'nx-rail-i', 'data-sec': k, 'data-tip': hint, 'data-tiph': label,
      'aria-current': () => (section.value === k ? 'true' : 'false'), onclick: () => { section.value = k; } }, el('span', { class: 'nx-rail-g' }, glyph('al', g)), el('span', { class: 'nx-rail-l' }, label))), el('span', { class: 'nx-rail-sp' }));
    const insp = el('section', { class: 'nx-insp at-insp' },
      el('div', { class: 'nx-insp-h' }, el('div', { class: 'nx-insp-t' }, () => STAGES.find(s => s[0] === section.value)[1]), el('div', { class: 'at-hint' }, () => STAGES.find(s => s[0] === section.value)[3])),
      el('div', { class: 'nx-insp-b at-body' }, ...Object.entries(panes).map(([k, p]) => el('div', { class: () => 'sl-pane ath-pane-' + k + (section.value === k ? '' : ' off') }, p))));
    const stage = el('section', { class: 'nx-stage at-stage' },
      el('div', { class: 'nx-stage-h' }, el('div', { class: 'nx-stage-t' }, () => (section.value === 'merge' ? 'MERGE' : section.value === 'agent' ? 'AGENT' : section.value === 'map' ? 'WEIGHT MAP' : 'PROGRAM')),
        el('div', { class: 'at-meta' }, () => (cat.value.mergekit ? `MergeKit ${cat.value.mergekit}` : 'MergeKit is not installed: add it in MANAGER → Components')),
        el('div', { class: 'nx-insp-sp' }), stopB, startB),
      el('div', { class: 'nx-stage-b' }, runView));
    root.append(rail, insp, stage);
    V = { rail, insp, stage };
  };
  if (cat.value) build(); else loadCat().then(build);
  return { root, sc: null, open: k => { if (STAGES.some(s => s[0] === k)) section.value = k; }, toggle() {},
           dispose() { stops.forEach(s => s()); P?.dispose(); dispose(root); P = null; } };
}
