// ATHANOR · MERGE & WEIGHTS. Merge whole models with MergeKit, or program the weights directly: by hand (the rule
// language of merge/wsl.py, after webWeightSpace) or by an external LLM that writes, scores and revises programs (after
// iWSP). Every run is a child job on the host; its outputs register in the library and open in BISTRO or SALON.
// MergeKit's method list and parameters come from MergeKit itself (/api/athanor/catalog), so fields follow its registry.
import { S, api, apply, prop, store } from './core.js';
import { signal, effect, el, each, dispose } from './rx.js';
import { fieldSet } from './fields.js';
import { toast, UI, popover, closePop } from './ui.js';
import { glyph } from './sigils.js';
import { cardButton } from './card.js';
import { evaluateFrom } from './salon.js';

const STAGES = [['merge', 'Merge', 'o', 'Merge whole models with MergeKit'],
                ['adapters', 'Adapters', 'A', 'Merge one or more LoRA adapters into a float base model, locally or on Colab, and optionally publish privately to the Hub'],
                ['program', 'Program', 'O', 'Edit the weights with a program'],
                ['prune', 'Prune', 'X', 'Remove the blocks, weights or experts that matter least, then heal'],
                ['agent', 'Agent', 'z', 'An LLM writes the program, reads the results and revises it'],
                ['map', 'Map', 'B', 'Every tensor of the base model, and what the program touches']];
const LLMS = [['OpenRouter · Claude Opus', 'openrouter:anthropic/claude-opus-5.5'], ['OpenRouter · GPT', 'openrouter:openai/gpt-6.1'],
              ['OpenRouter · Gemini', 'openrouter:google/gemini-4-pro'], ['Anthropic · Claude Opus', 'anthropic:claude-opus-5-5'],
              ['Ollama (local)', 'ollama:qwen3:8b']];
const cat = signal(null);
const remoteTargets = signal({ remote: [], hf_user: '' });
const loadCat = () => api('/api/athanor/catalog').then(r => { cat.value = r; }, e => toast({ kind: 'err', text: String(e.message || e) }));
const loadTargets = () => api('/api/athanor/targets').then(r => { remoteTargets.value = r || { remote: [], hf_user: '' }; }, () => {});
const f3 = v => (v == null || Number.isNaN(+v) ? '—' : (+v).toFixed(3));
const lines = t => String(t || '').split('\n').map(s => s.trim()).filter(Boolean);
const fmtParams = n => (n >= 1e6 ? (n / 1e6).toFixed(1) + 'M' : n >= 1e3 ? (n / 1e3).toFixed(0) + 'K' : String(n));
const menuModel = () => {
  const id = Object.keys(S.comps).find(k => S.comps[k].p?.elem_id === 'nx-model-chooser');
  const v = id != null ? S.val[id] : '';
  return typeof v === 'string' && !/^(choose|—)/i.test(v) ? v : '';
};

// MergeKit's registry names are code, not labels. Readable words and stable note keys keep the hover documentation
// attached to the parameter, not to a label that changes when a method is renamed.
const PARAM = {
  weight: 'Weight', density: 'Density', lambda: 'λ', gamma: 'γ', epsilon: 'ε', scale: 'Scale',
  int8_mask: 'int8 mask', normalize: 'Normalize', normalize_weights: 'Normalize weights', rescale: 'Rescale',
  select_topk: 'Top-k', filter_wise: 'Filter-wise', max_iter: 'Iterations', tol: 'Tolerance', eps: 'Epsilon',
  nuslerp_row_wise: 'Row-wise', nuslerp_flatten: 'Flatten', r: 'Ratio', alpha: 'α',
};
const pname = n => PARAM[n] || n.replaceAll('_', ' ');
const pkey = n => 'athanor.param-' + ({ nuslerp_row_wise: 'row-wise', nuslerp_flatten: 'flatten' }[n] || n.replaceAll('_', '-'));
const groupOf = p => (/^per model/.test(p.scope) ? 'per model' : 'once');

function fields(c) {
  const methods = c.methods, has = (name, scope) => methods.filter(m => m.parameters.some(p => p.name === name && (!scope || p.scope.startsWith(scope)))).map(m => m.id);
  const perModel = [...new Set(methods.flatMap(m => m.parameters.filter(p => p.scope.startsWith('per model')).map(p => p.name)))];
  const shared = [...new Map(methods.flatMap(m => m.parameters.filter(p => p.scope === 'once').map(p => [p.name, p]))).values()];
  const methodOf = () => methods.find(m => m.id === P?.get('method')) || {};
  const colShown = name => () => (methodOf().parameters || []).some(p => p.name === name && p.scope.startsWith('per model'));
  return [
    { key: 'method', label: 'Method', type: 'select', default: 'slerp', stage: 'merge', choices: methods.map(m => [m.title, m.id]),
      note_key: 'athanor.method', info: 'How the weights are combined. Each method\'s parameters appear below it; its source is shown under the selector.' },
    { key: 'base_model', label: 'Base model', type: 'model', default: '', stage: 'merge', placeholder: 'org/model or a folder',
      note_key: 'athanor.base-model',
      when: { method: methods.filter(m => ['required', 'optional'].includes(m.base)).map(m => m.id) },
      info: 'The model the others are measured against: task vectors are each model minus this one.' },
    { key: 'models', label: 'Models', type: 'rows', default: [{ _k: 'm1', model: '' }, { _k: 'm2', model: '' }], stage: 'merge', addable: true, removable: true,
      note_key: 'athanor.models',
      when: { method: { not: ['passthrough'] } }, empty: 'Add the models to merge',
      columns: [{ key: 'model', label: 'Model', type: 'text', width: 'minmax(0, 2fr)', placeholder: 'org/model or a folder' },
                ...perModel.map(n => ({ key: n, label: pname(n), type: 'text', width: '6.2rem', placeholder: 'default', show: colShown(n) }))],
      info: 'Each row is one model. A value may be a single number, or a list such as `0, 0.5, 1` for a per-layer gradient (interpolated across the blocks).' },
    { key: 'slices', label: 'Layer ranges', type: 'rows', default: [{ _k: 's1', model: '', from: 0, to: 8 }], stage: 'merge', addable: true, removable: true,
      note_key: 'athanor.layer-ranges',
      when: { method: ['passthrough'] }, empty: 'Add layer ranges in the order they are stacked',
      columns: [{ key: 'model', label: 'Model', type: 'text', width: 'minmax(0, 2fr)', placeholder: 'org/model' },
                { key: 'from', label: 'From', type: 'number', min: 0, step: 1, width: '4.5rem' }, { key: 'to', label: 'To', type: 'number', min: 1, step: 1, width: '4.5rem' }],
      info: 'Blocks [from, to) of each model, stacked top to bottom: a frankenmerge.' },
    ...shared.map(p => ({ key: 'p_' + p.name, label: pname(p.name), note_key: pkey(p.name),
      type: p.type === 'boolean' ? 'toggle' : (p.type === 'integer' ? 'number' : 'text'),
      default: p.default ?? (p.type === 'boolean' ? false : ''),
      placeholder: p.type === 'boolean' ? '' : (p.required ? 'e.g. 0.5 or 0, 1' : 'default'),
      stage: 'merge', step: p.type === 'integer' ? 1 : 0.01, when: { method: has(p.name, 'once') }, info: p.about || '' })),
    { key: 'dtype', label: 'Precision', type: 'select', default: 'bfloat16', stage: 'merge', note_key: 'athanor.precision',
      choices: [['bfloat16', 'bfloat16'], ['float16', 'float16'], ['float32', 'float32']] },
    { key: 'tokenizer_source', label: 'Tokenizer', type: 'select', default: '', stage: 'merge', note_key: 'athanor.tokenizer',
      choices: [['First model', ''], ['Base model', 'base'], ['Union of all', 'union']],
      info: 'Union builds a vocabulary holding every model\'s tokens; new embeddings are filled from the models that have them.' },
    { key: 'device', label: 'Device', type: 'select', default: 'auto', stage: 'merge', note_key: 'athanor.device',
      choices: [['Automatic', 'auto'], ['CPU', 'cpu'], ['Apple GPU', 'mps'], ['CUDA', 'cuda']],
      info: 'MergeKit runs in its own child process. Automatic uses the CUDA GPU, else Apple GPU, else CPU; CUDA is refused where it is absent.' },
    { key: 'seed', label: 'Seed', type: 'number', default: '', stage: 'merge', note_key: 'athanor.seed', min: 0, step: 1,
      placeholder: 'random', info: 'Fixes MergeKit\'s sampling (DARE masks, near-swap choices); blank lets it use a random seed.' },
    { key: 'allow_crimes', label: 'Architecture mismatch', type: 'toggle', default: false, stage: 'merge', note_key: 'athanor.architecture-mismatch',
      info: 'MergeKit refuses models with different tensor layouts unless this is on. The result can be invalid: check it loads and answers before publishing.' },
    // program
    { key: 'base', note_key: 'athanor.program-base', label: 'Base model', type: 'model', default: '', stage: 'program', placeholder: 'the Menu\'s model if blank',
      info: 'The model the program edits or inspects. It must have float weights (bf16, fp16 or fp32).' },
    { key: 'donor', label: 'Donor', type: 'model', default: '', stage: 'program', note_key: 'athanor.donor', placeholder: 'for `mix` only',
      info: 'A model with the same shapes; `mix a` moves each selected tensor toward it.' },
    { key: 'preset', label: 'Start from', type: 'select', default: '', stage: 'program', note_key: 'athanor.start-from',
      choices: [['—', ''], ...c.presets.map(p => [p.name, p.name])],
      info: 'Examples of the language. Choosing one replaces the program and its concepts.' },
    { key: 'program', label: 'Program', type: 'textarea', lines: 4, default: '', stage: 'program', wide: true, note_key: 'athanor.program',
      placeholder: 'layers.10-13 steer topic 0.5',
      info: 'One rule per line: `<selector> <op> [args]`, applied in order.\n\n' + Object.entries(c.ops).map(([k, v]) => `**${k}** ${v}`).join('  \n') },
    { key: 'concepts', label: 'Concepts', type: 'rows', default: [], stage: 'program', addable: true, removable: true, note_key: 'athanor.concepts',
      empty: 'No concepts: add one for steer or ablate',
      columns: [{ key: 'name', label: 'Name', type: 'text', width: '7rem' }, { key: 'layer', label: 'Block', type: 'number', min: 0, step: 1, width: '4rem' },
                { key: 'positive', label: 'Carries it', type: 'text', width: 'minmax(0, 1fr)' },
                { key: 'negative', label: 'Does not', type: 'text', width: 'minmax(0, 1fr)' }],
      info: 'Examples are separated by `|`. A concept is a direction measured on the model: the mean state after the block on the first examples, minus the mean on the second. Near neighbours as the second set keep what is specific.' },
    { key: 'goal_prompts', label: 'Prompts to compare', type: 'textarea', lines: 2, default: '', stage: 'program', note_key: 'athanor.prompts-to-compare',
      placeholder: 'one per line',
      info: 'Answered greedily by the base and the edited model, side by side, with the next-token KL between them.' },
    { key: 'keep_prompts', label: 'Prompts that should not change', type: 'textarea', lines: 2, default: '', stage: 'program',
      note_key: 'athanor.prompts-that-should-not-change', placeholder: 'one per line',
      info: 'Their KL says how much the edit disturbed what it should leave alone.' },
    { key: 'max_new_tokens', label: 'Answer length', type: 'number', default: 80, min: 8, max: 4096, step: 8, stage: 'program',
      note_key: 'athanor.answer-length', info: 'Greedy tokens generated per comparison prompt (defaults to 80).' },
    { key: 'name', label: 'Output name', type: 'text', default: '', stage: 'out', placeholder: 'saved as athanor/<name>',
      note_key: 'athanor.output-name', info: 'The result is written to the library under athanor/<name>.' },
    // adapters merge (1+ PEFT LoRA adapters into a float base, local or remote Colab, optional private Hub upload)
    { key: 'am_base', label: 'Base model', type: 'model', default: '', stage: 'adapters', placeholder: 'e.g. Qwen/Qwen3-8B (float bf16/fp16)',
      note_key: 'athanor.adapters-base',
      info: 'Unquantized float base checkpoint into which the LoRA adapters are folded.' },
    { key: 'am_adapters', label: 'Adapters', type: 'rows', default: [{ _k: 'a1', path: '', weight: 1 }], stage: 'adapters', addable: true, removable: true,
      note_key: 'athanor.adapters-list', empty: 'Add one or more LoRA adapters (Hub repo or local folder)',
      columns: [{ key: 'path', label: 'Adapter', type: 'text', width: 'minmax(0, 2fr)', placeholder: 'owner/lora-adapter or local folder' },
                { key: 'weight', label: 'Weight', type: 'number', step: 0.05, width: '6rem' }],
      info: 'Each adapter is scaled by its weight and folded into the base sequentially (exact even for mixed ranks).' },
    { key: 'am_dtype', label: 'Precision', type: 'select', default: 'bfloat16', stage: 'adapters', note_key: 'athanor.precision',
      choices: [['bfloat16', 'bfloat16'], ['float16', 'float16'], ['float32', 'float32']] },
    { key: 'am_target', label: 'Compute target', type: 'select', default: 'auto', stage: 'adapters', note_key: 'athanor.adapters-target',
      choices: () => [['Automatic (local)', 'auto'], ['CPU (local)', 'cpu'], ['Apple GPU (local)', 'mps'], ['CUDA (local)', 'cuda'],
        ...((remoteTargets.value?.remote || []).map(t => [`${t.label}${t.gpu ? ' · ' + t.gpu : ''}`, t.id]))],
      info: 'Run locally or on any active Colab / remote compute session.' },
    { key: 'am_push', label: 'Upload to Hub', type: 'toggle', default: false, stage: 'adapters', note_key: 'athanor.adapters-push',
      info: 'Publish the merged checkpoint directly to your signed-in Hugging Face account.' },
    { key: 'am_hub_repo', label: 'Hub repository', type: 'text', default: '', stage: 'adapters', note_key: 'athanor.adapters-hub-repo',
      when: { am_push: [true] }, placeholder: 'owner/merged-model-name',
      info: 'Target Hugging Face repo (owner/name).' },
    { key: 'am_hub_private', label: 'Private repo', type: 'toggle', default: true, stage: 'adapters', note_key: 'athanor.adapters-hub-private',
      when: { am_push: [true] }, info: 'Keep the uploaded repository private to your account (recommended).' },
    { key: 'am_keep_local', label: 'Keep local copy', type: 'toggle', default: false, stage: 'adapters', note_key: 'athanor.adapters-keep-local',
      info: 'When merging on a remote GPU and uploading to the Hub, keep off to avoid downloading a large checkpoint to local disk.' },
    // prune
    { key: 'prune_method', label: 'Method', type: 'select', default: 'depth', stage: 'prune', note_key: 'athanor.prune-method',
      choices: (c.prune?.methods || []).map(m => [m.label, m.id]), info: 'What to remove. Each method\'s settings appear below it; its source is shown under the selector.' },
    { key: 'framework', label: 'Framework', type: 'select', default: 'auto', stage: 'prune', note_key: 'athanor.prune-framework',
      choices: [['Automatic', 'auto'], ['PyTorch', 'torch'], ['MLX', 'mlx']],
      info: 'Which runtime scores the model. Automatic uses the app\'s own choice for the checkpoint (MLX first on Apple silicon for float weights).' },
    { key: 'criterion', label: 'Criterion', type: 'select', default: 'block_influence', stage: 'prune',
      when: { prune_method: ['depth'] }, note_key: 'athanor.prune-criterion',
      choices: (c.prune?.methods || []).find(m => m.id === 'depth')?.criteria.map(x => [x[0], x[1]]) || [],
      info: 'How the blocks to remove are chosen, and what n means.' },
    { key: 'n', label: 'Blocks', type: 'number', default: 6, min: 1, max: 256, step: 1, stage: 'prune',
      when: { prune_method: ['depth'] }, note_key: 'athanor.prune-blocks',
      info: 'Blocks removed: the n lowest by influence, the best run of n, or the deepest n above the final block.' },
    { key: 'blocks', label: 'Choose blocks', type: 'text', default: '', stage: 'prune', when: { prune_method: ['depth'] },
      note_key: 'athanor.prune-choose', placeholder: 'e.g. 4,7 or 10-14',
      info: 'Exact block indexes to remove, overriding the criterion. Score the model first (Score only) to see which blocks are quiet.' },
    { key: 'sparsity', label: 'Sparsity', type: 'slider', default: 0.5, stage: 'prune', when: { prune_method: ['wanda'] },
      note_key: 'athanor.prune-sparsity', min: 0.1, max: 0.9, step: 0.05,
      info: 'Share of each weight matrix zeroed by Wanda; the paper\'s headline setting is 50%.' },
    { key: 'pattern', label: 'Pattern', type: 'select', default: 'unstructured', stage: 'prune', when: { prune_method: ['wanda'] },
      note_key: 'athanor.prune-pattern', choices: [['Unstructured', 'unstructured'], ['2:4', '2:4']],
      info: 'Unstructured keeps any weights; 2:4 keeps the two largest scores in each group of four consecutive inputs (hardware-accelerated on recent NVIDIA GPUs).' },
    { key: 'keep', label: 'Experts to keep', type: 'number', default: 32, min: 1, step: 1, stage: 'prune',
      when: { prune_method: ['expert'] }, note_key: 'athanor.prune-keep',
      info: 'How many experts survive per layer after dropping the least-used ones. At least the model\'s experts-per-token must stay.' },
    { key: 'samples', label: 'Calibration samples', type: 'number', default: 4, min: 1, max: 64, step: 1, stage: 'prune',
      note_key: 'athanor.prune-calibration',
      info: 'Windows of general text the scores are measured on; the papers used C4 (Wanda: 128 sequences of 2048 tokens).' },
    { key: 'tokens', label: 'Tokens per sample', type: 'number', default: 128, min: 32, max: 4096, step: 32, stage: 'prune',
      note_key: 'athanor.prune-calibration', info: 'Length of each calibration window, from the built-in general-text corpus.' },
    { key: 'score_only', label: 'Score only', type: 'toggle', default: false, stage: 'prune', note_key: 'athanor.prune-score-only',
      info: 'Measure and show the scores without writing a pruned checkpoint; then choose blocks yourself or run the real prune.' },
    // agent
    { key: 'llm', label: 'Model that programs', type: 'combo', default: 'openrouter:anthropic/claude-opus-5.5', stage: 'agent', choices: LLMS,
      note_key: 'athanor.model-that-programs',
      info: 'Any remote id the app knows (openrouter:, openai:, anthropic:, ollama:). Keys come from the masthead sign-ins.' },
    { key: 'goal', label: 'Goal', type: 'textarea', lines: 3, default: '', stage: 'agent', wide: true, note_key: 'athanor.goal',
      placeholder: 'What the edited model should do differently',
      info: 'Plain words. The LLM sees the goal, the weight map, the base answers and, each round, the edited answers and their KL.' },
    { key: 'rounds', label: 'Rounds', type: 'number', default: 6, min: 1, max: 30, step: 1, stage: 'agent', note_key: 'athanor.rounds',
      info: 'Each round is one program, one edit and one comparison.' },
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
        device: v.device || 'auto',
        allow_crimes: !!v.allow_crimes,
        ...(String(v.seed ?? '') !== '' ? { seed: +v.seed } : {}),
      },
      goal_prompts: goal,
      keep_prompts: keep,
    };
    if (goal.length || keep.length) out.max_new_tokens = +v.max_new_tokens || 80;
    return out;
  }
  if (kind === 'adapter_merge') {
    const adapters = (v.am_adapters || []).filter(r => String(r.path || '').trim()).map(r => ({
      path: String(r.path).trim(),
      weight: r.weight === '' || r.weight == null ? 1.0 : +r.weight,
    }));
    const tgt = String(v.am_target || 'auto');
    const isRemote = tgt.startsWith('remote:');
    return {
      kind: 'adapter_merge',
      name: v.name,
      base: String(v.am_base || menuModel()).trim(),
      adapters,
      dtype: v.am_dtype || 'bfloat16',
      device: isRemote ? 'cuda' : tgt,
      target: tgt,
      push: !!v.am_push,
      hub_repo: String(v.am_hub_repo || '').trim(),
      hub_private: v.am_hub_private !== false,
      keep_local: isRemote ? (v.am_push ? !!v.am_keep_local : true) : true,
    };
  }
  if (kind === 'prune') {
    const goal = lines(v.goal_prompts), keep = lines(v.keep_prompts);
    return {
      kind: 'prune', name: v.name, mode: v.score_only ? 'score' : 'run',
      base: v.base || menuModel(), framework: v.framework, device: v.device, method: v.prune_method,
      depth: { criterion: v.criterion, n: +v.n || 6, blocks: String(v.blocks || '').trim() },
      wanda: { sparsity: +v.sparsity || 0.5, pattern: v.pattern },
      expert: { keep: +v.keep || 32 },
      calibration: { samples: +v.samples || 4, tokens: +v.tokens || 128, seed: +v.seed || 0 },
      goal_prompts: goal, keep_prompts: keep,
      ...(goal.length || keep.length ? { max_new_tokens: +v.max_new_tokens || 80 } : {}),
    };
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
    const prefill = store('athanor.prune-model');   // a model the browser's fit note sent to the Prune stage
    if (prefill) { P.set('base', prefill); store('athanor.prune-model', null); }
    const addCard = (node, key, getId) => {
      const lab = node.querySelector(`[data-note-id="${P.ids[key]}"]`)?.closest('.f-l');
      if (lab) lab.insertBefore(cardButton(getId), lab.querySelector('.f-reset'));
      return node;
    };
    const held = () => P.get('base') || P.get('base_model') || menuModel();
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
    loadTargets();
    const targetTimer = setInterval(loadTargets, 10000);
    stops.push(() => clearInterval(targetTimer));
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

    const kind = () => (section.value === 'merge' ? 'merge' : section.value === 'adapters' ? 'adapter_merge' : section.value === 'agent' ? 'agent' : section.value === 'prune' ? 'prune' : 'edit');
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
        el('div', { class: 'at-meta ath-map-meta', 'data-tip': 'Read from the checkpoint\'s tensor headers; blocks, heads and width come from config.json. A quantized checkpoint cannot be edited in place.' },
          `${m._base ? m._base + ' · ' : ''}${m.model_type || 'model'} · ${m.layers} blocks · ${m.heads} heads (${m.kv_heads} kv) × ${m.head_dim} · width ${m.hidden}${m.float ? '' : ' · quantized (edits need float)'}`),
        el('div', { class: 'ath-map-bar' },
          el('div', { class: 'ath-legend' },
            el('span', { class: 'ath-leg', 'data-tip': 'Shade follows the square root of the block-part parameter count, so small tensors stay visible' },
              el('span', { class: 'ath-c ath-sw' }), 'weight'),
            el('span', { class: 'ath-leg', 'data-tip': 'The gold outline is a tensor one of the program\'s rules writes' },
              el('span', { class: 'ath-c on ath-sw' }), `edited (${touched.size})`),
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
                'aria-label': `block ${li} ${n}: ${hit.length} tensor${hit.length === 1 ? '' : 's'}`,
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
          el('span', { class: 'at-tag' + (r.set === 'goal' ? ' on' : ''), 'data-tip': r.set === 'goal' ? 'A prompt the edit should change' : r.set === 'keep' ? 'A prompt the edit should leave alone' : 'Comparison prompt' }, r.set || 'prompt'),
          el('span', { class: 'ath-q' }, r.prompt),
          el('span', { class: 'ath-kl', 'data-tip': 'Mean next-token KL divergence from the base model over this prompt, in nats; 0 means the distributions are identical' }, `KL ${f3(r.kl)}`, same ? ' · unchanged' : '')),
        el('div', { class: 'ath-pair' },
          el('div', { class: 'ath-col' }, el('div', { class: 'at-sk' }, 'BASE'), el('div', { class: 'ath-ans' }, r.base || '—')),
          el('div', { class: 'ath-col' + (same ? '' : ' changed') }, el('div', { class: 'at-sk' }, 'EDITED'), el('div', { class: 'ath-ans' }, r.text || '—'))));
    }));
    // ── prune: scores and the side-by-side comparison ──
    const scoresView = s => {
      if (s.method === 'depth' && (s.scores || []).length) {
        const removed = new Set(s.removed || []);
        const max = Math.max(...s.scores, 1e-9);
        return el('div', { class: 'ath-scores' },
          el('div', { class: 'nx-pane-t' }, `Block influence · the quietest ${(s.removed || []).length} are removed`),
          el('div', { class: 'ath-score-list' }, s.scores.map((v, i) => {
            const off = removed.has(i);
            return el('div', { class: 'ath-sb' + (off ? ' off' : ''), 'data-tip': `Block ${i}: influence ${f3(v)}${off ? ' · removed' : ''}`,
              'data-tiph': `Block ${i}` },
              el('span', { class: 'ath-sl' }, String(i)),
              el('span', { class: 'ath-bar' }, el('span', { class: 'ath-fill', style: { width: `${(v / max * 100).toFixed(1)}%` } })),
              el('span', { class: 'ath-sv' }, f3(v)));
          })));
      }
      if (s.method === 'depth' && (s.runs || []).length) {
        const removed = new Set(s.removed || []);
        const min = Math.min(...s.runs.map(r => r.distance));
        return el('div', { class: 'ath-scores' },
          el('div', { class: 'nx-pane-t' }, `Angular distance across each run of ${s.removed.length} blocks · the lowest is removed`),
          el('div', { class: 'ath-score-list' }, s.runs.map(r => {
            const off = removed.has(r.start);
            return el('div', { class: 'ath-sb' + (off ? ' off' : ''), 'data-tip': `Blocks ${r.start}–${r.end - 1}: distance ${f3(r.distance)}${off ? ' · removed' : ''}`,
              'data-tiph': `Run ${r.start}` },
              el('span', { class: 'ath-sl' }, `${r.start}–${r.end - 1}`),
              el('span', { class: 'ath-bar' }, el('span', { class: 'ath-fill', style: { width: `${(r.distance / min * 100).toFixed(1)}%` } })),
              el('span', { class: 'ath-sv' }, f3(r.distance)));
          })));
      }
      if (s.method === 'depth') {
        return el('div', { class: 'nx-pane-t' }, `Removed blocks ${(s.removed || []).join(', ')} (${s.criterion})`);
      }
      if (s.method === 'expert') {
        const drop = new Set(s.drop || []);
        const max = Math.max(...(s.usage || []), 1e-9);
        return el('div', { class: 'ath-scores' },
          el('div', { class: 'nx-pane-t' }, `Router-weighted expert use · dropped ${(s.drop || []).join(', ')} · ${s.keep} of ${s.experts} stay`),
          el('div', { class: 'ath-score-list' }, (s.usage || []).map((v, i) => {
            const off = drop.has(i);
            return el('div', { class: 'ath-sb' + (off ? ' off' : ''), 'data-tip': `Expert ${i}: ${(100 * (s.share?.[i] || 0)).toFixed(1)}% of routed use${off ? ' · dropped' : ''}`,
              'data-tiph': `Expert ${i}` },
              el('span', { class: 'ath-sl' }, String(i)),
              el('span', { class: 'ath-bar' }, el('span', { class: 'ath-fill', style: { width: `${(v / max * 100).toFixed(1)}%` } })),
              el('span', { class: 'ath-sv' }, `${(100 * (s.share?.[i] || 0)).toFixed(1)}%`));
          })));
      }
      if (s.method === 'wanda') {
        return el('div', { class: 'nx-pane-t' },
          `Wanda ${s.pattern} · ${(s.sparsity * 100).toFixed(0)}% of the transformer blocks\' weights zeroed`);
      }
      return null;
    };
    const pruneCmpView = c => {
      const mdls = c.models || [];
      return el('div', { class: 'ath-pcmp' },
        el('div', { class: 'nx-pane-t' },
          `Pruned vs original · ${mdls.map(m => `${m.label} ppl ${f3(m.perplexity)} · ${m.size_text}`).join(' · ')}`),
        el('div', { class: 'ath-phead' }, el('span', { class: 'ath-q' }, 'Prompt'), mdls.map(m => el('span', { class: 'ath-ph' }, m.label))),
        (c.rows || []).map(r => el('div', { class: 'ath-prow' },
          el('div', { class: 'ath-q' }, r.set === 'goal' ? el('span', { class: 'at-tag on' }, 'goal') : r.set === 'keep' ? el('span', { class: 'at-tag' }, 'keep') : null, ' ', r.prompt),
          mdls.map(m => {
            const v = r.models[m.label];
            if (!v) return el('div', { class: 'ath-pcol' });
            return el('div', { class: 'ath-pcol' + (m.label === 'original' ? '' : v.kl > 0.02 ? ' changed' : '') },
              el('div', { class: 'ath-ans' }, v.text || '—'),
              m.label !== 'original' ? el('div', { class: 'ath-kl', 'data-tip': 'Mean next-token KL from the original model over this prompt, in nats; 0 means identical distributions',
                'data-tiph': m.label }, `KL ${f3(v.kl)}`) : null);
          }))));
    };
    const chooserId = () => Object.keys(S.comps).find(k => S.comps[k].p?.elem_id === 'nx-model-chooser');
    const openHealCompare = (anchor, pruned) => {
      const input = el('input', { class: 'in', placeholder: 'org/model or a folder' });
      api('/api/train/jobs', { limit: 200 }).then(r => {
        const jobs = r.jobs || [];
        const mine = jobs.find(j => j.name === 'heal-' + (info.value?.spec?.name || ''));
        const any = jobs.find(j => j.registered_merged);
        input.value = (mine || any)?.registered_merged || '';
      }, () => {});
      popover(anchor, 'Compare pruned with healed',
        el('div', { class: 'at-pop' },
          el('div', { class: 'at-muted' }, 'The healed model from the ATELIER healing run (pre-filled when the app found it):'),
          input,
          el('div', { class: 'at-row' },
            el('button', { class: 'b sm primary', type: 'button', onclick: async () => {
              const healed = String(input.value || '').trim();
              if (!healed) { toast({ kind: 'err', text: 'Choose the healed model' }); return; }
              closePop();
              const s = info.value?.spec || {};
              try {
                const r = await api('/api/athanor/start', {
                  kind: 'prune', mode: 'compare', name: 'compare-' + (s.name || 'prune'),
                  base: s.base, models: [pruned, healed],
                  goal_prompts: s.goal_prompts || [], keep_prompts: s.keep_prompts || [],
                  max_new_tokens: s.max_new_tokens || 80, framework: s.framework, device: s.device,
                  calibration: s.calibration || {},
                });
                follow(r.job); refreshHistory(); toast({ kind: 'ok', text: 'Comparison started' });
              } catch (e) { toast({ kind: 'err', text: String(e.message || e) }); }
            } }, 'Start comparison'))));
    };
    const runView = el('div', { class: 'at-run' },
      el('div', { class: 'at-status' },
        el('span', { class: () => 'at-state ' + (info.value?.running ? 'running' : last('error') ? 'error' : last('stopped') ? 'stopped' : last('done') ? 'done' : (info.value?.state || '')),
          'data-tip': 'State from the job\'s own event stream: running, done, stopped or error' },
          () => (info.value ? (info.value.running ? 'running' : last('error') ? 'error' : last('stopped') ? 'stopped' : last('done') ? 'done' : (info.value.state || 'stopped')) : '')),
        el('b', null, () => info.value?.spec?.name || ''),
        () => (info.value?.running && last('stage') ? el('span', { class: 'at-muted' }, last('stage').text) : null),
        () => (last('error') ? el('div', { class: 'at-err at-wide' }, last('error').text) : null),
        () => (last('stopped') && last('stopped').text ? el('div', { class: 'at-warn at-wide' }, last('stopped').text) : null)),
      () => { const c = last('compare'); return c && c.rows?.length ? el('div', null, el('div', { class: 'nx-pane-t' }, `Compared · KL goal ${f3(c.kl_goal)} · keep ${f3(c.kl_keep)}`), cmpView(c.rows)) : null; },
      () => { const s = last('scores'); if (!s) return null; return scoresView(s); },
      () => { const c = last('prune-compare'); return c && c.rows?.length ? pruneCmpView(c) : null; },
      () => { const rs = ev.value.filter(e => e.kind === 'round' && e.program != null); return rs.length ? el('div', null, el('div', { class: 'nx-pane-t' }, 'Rounds'),
        rs.map(r => el('details', { class: 'ath-round' }, el('summary', null, `Round ${r.n}`, r.error ? ` · ${r.error}` : ` · KL goal ${f3(r.kl_goal)} · keep ${f3(r.kl_keep)}`,
          (() => { const s = ev.value.find(e => e.kind === 'round' && e.n === r.n && e.score != null);
            return s ? el('span', { 'data-tip': 'The programming model\'s own 0–10 judgement of the previous round; it is not an objective measurement' }, ` · score ${s.score}`) : ''; })()),
          el('pre', { class: 'ath-prog' }, r.program || ''), r.note ? el('div', { class: 'at-muted' }, r.note) : null, r.rows ? cmpView(r.rows) : null))) : null; },
      () => {
        const a = last('artifact');
        if (!a) return null;
        const up = last('uploaded');
        const del = last('deleted');
        const hubRepo = (del && del.hub_repo && del.hub_repo === (up?.repo || a.hub_repo)) ? '' : (up?.repo || a.hub_repo || '');
        const hubPrivate = up ? up.private !== false : (a.hub_private !== false);
        const localPath = (del && del.local && del.local === a.path) ? '' : (a.path || '');
        const target = hubRepo || a.registered || localPath;
        const openUploadPop = anchor => {
          const user = remoteTargets.value?.hf_user || '';
          const defRepo = user ? `${user}/${(info.value?.spec?.name || 'merged-model').replace(/[^A-Za-z0-9._-]+/g, '-')}` : '';
          const repoIn = el('input', { class: 'in', value: defRepo, placeholder: 'owner/repo-name' });
          const privIn = el('input', { type: 'checkbox', checked: true });
          popover(anchor, 'Upload to Hugging Face Hub',
            el('div', { class: 'at-pop' },
              el('div', { class: 'at-muted' }, 'Upload the merged safetensors checkpoint to your signed-in Hugging Face account:'),
              repoIn,
              el('label', { class: 'at-row' }, privIn, el('span', null, 'Private repository')),
              el('div', { class: 'at-row' },
                el('button', { class: 'b sm primary', type: 'button', onclick: async () => {
                  const rname = String(repoIn.value || '').trim();
                  if (!rname || !rname.includes('/')) { toast({ kind: 'err', text: 'Enter owner/repo-name' }); return; }
                  closePop();
                  toast({ text: `Uploading to ${rname}…` });
                  try {
                    await api('/api/athanor/upload', { id: job.value, hub_repo: rname, hub_private: !!privIn.checked });
                    toast({ kind: 'ok', text: `Uploaded to ${rname}` });
                    follow(job.value);
                  } catch (e) { toast({ kind: 'err', text: String(e.message || e) }); }
                } }, 'Upload'))));
        };
        const openDeletePop = anchor => {
          const chkLocal = el('input', { type: 'checkbox', checked: !!localPath, disabled: !localPath });
          const chkHub = el('input', { type: 'checkbox', checked: !!hubRepo, disabled: !hubRepo });
          popover(anchor, 'Delete merged copies',
            el('div', { class: 'at-pop' },
              el('div', { class: 'at-muted' }, 'Remove copies created by this merge run:'),
              localPath ? el('label', { class: 'at-row' }, chkLocal, el('span', null, `Local folder (${localPath.split('/').pop()})`)) : null,
              hubRepo ? el('label', { class: 'at-row' }, chkHub, el('span', null, `Hub repo (${hubRepo})`)) : null,
              el('div', { class: 'at-row' },
                el('button', { class: 'b sm stop', type: 'button', onclick: async () => {
                  if (!chkLocal.checked && !chkHub.checked) { toast({ kind: 'err', text: 'Select at least one copy' }); return; }
                  closePop();
                  try {
                    await api('/api/athanor/delete', { id: job.value, delete_local: !!chkLocal.checked, delete_hub: !!chkHub.checked, hub_repo: hubRepo });
                    toast({ kind: 'ok', text: 'Deleted selected copies' });
                    follow(job.value);
                  } catch (e) { toast({ kind: 'err', text: String(e.message || e) }); }
                } }, 'Delete'))));
        };
        return el('div', { class: 'ath-out' },
          el('div', { class: 'nx-pane-t' }, 'Result'),
          el('div', { class: 'at-kv' },
            hubRepo ? el('span', null, 'Hub repo') : null,
            hubRepo ? el('b', null, `${hubRepo} (${hubPrivate ? 'private' : 'public'})`) : null,
            a.registered && a.registered !== hubRepo ? el('span', null, 'Library id') : null,
            a.registered && a.registered !== hubRepo ? el('b', null, a.registered) : null,
            localPath && localPath !== a.registered ? el('span', null, 'Path') : null,
            localPath && localPath !== a.registered ? el('b', null, localPath) : null,
            del ? el('span', null, 'Cleaned up') : null,
            del ? el('b', null, [del.local && 'local copy', del.hub_repo && `Hub ${del.hub_repo}`].filter(Boolean).join(' · ') || 'yes') : null),
          el('div', { class: 'at-row' },
            target ? el('button', { class: 'b open', type: 'button', onclick: () => {
              const id = chooserId();
              if (id != null) {
                const choices = (prop(+id, 'choices') || []).filter(c => (Array.isArray(c) ? c[1] : c) !== target);
                const label = target.split('/').pop() || target;
                apply(+id, { __type__: 'update', choices: [...choices, [label, target]], value: target });
              }
              S.hooks?.refreshMenu?.();
              UI.go('bistro');
            } }, 'Open in BISTRO') : null,
            target ? el('button', { class: 'b open', type: 'button', onclick: () => evaluateFrom({ model: target }) }, 'Evaluate in SALON') : null,
            localPath && !hubRepo ? el('button', { class: 'b ghost', type: 'button', onclick: e => openUploadPop(e.currentTarget) }, 'Upload to Hub…') : null,
            (localPath || hubRepo) ? el('button', { class: 'b ghost', type: 'button', onclick: e => openDeletePop(e.currentTarget) }, 'Delete copy…') : null,
            info.value?.spec?.kind === 'prune' && info.value?.spec?.method === 'depth' && info.value?.spec?.mode !== 'score'
              ? el('button', { class: 'b open', type: 'button', 'data-tip': 'Fill ATELIER with the published healing recipe (QLoRA on general text, Gromov et al. 2024) on this pruned checkpoint; every setting is editable before the run',
                  'data-tiph': 'Heal in ATELIER', onclick: async () => {
                    try {
                      const rec = cat.value?.prune?.healing || {};
                      const healSpec = { ...(rec.spec || {}), model: target, name: 'heal-' + (info.value.spec.name || 'model') };
                      try {
                        const d = await api('/api/athanor/heal_data');
                        if (d?.data) {
                          healSpec.data = d.data;
                          if (d.data_subset != null) healSpec.data_subset = d.data_subset;
                          if (d.data_split != null) healSpec.data_split = d.data_split;
                          if (d.streaming != null) healSpec.streaming = d.streaming;
                        }
                      } catch { /* keep the built-in fallback */ }
                      await api('/api/train/draft', { set: healSpec, by: 'prune' });
                      toast({ kind: 'ok', text: 'Healing recipe filled in ATELIER · edit and run it' });
                      UI.go('atelier');
                    } catch (e) { toast({ kind: 'err', text: String(e.message || e) }); }
                  } }, 'Heal in ATELIER')
              : null,
            info.value?.spec?.kind === 'prune' && info.value?.spec?.mode !== 'score'
              ? el('button', { class: 'b ghost', type: 'button', 'data-tip': 'Load the original, the pruned and a healed model, and show their answers, KL and perplexity side by side',
                  'data-tiph': 'Compare with a healed model', onclick: e => openHealCompare(e.currentTarget, target) }, 'Compare with a healed model')
              : null,
            a.program ? el('button', { class: 'b ghost', type: 'button', onclick: () => { P.set('program', a.program); section.value = 'program'; } }, 'Edit this program') : null));
      },
      () => { const logs = ev.value.filter(e => e.kind === 'log').slice(-10); return logs.length ? el('pre', { class: 'at-log' }, logs.map(l => l.text).join('\n')) : null; },
      el('div', { class: 'nx-pane-t' }, 'Runs'),
      el('div', { class: 'at-jobs' }, each(() => history.value, j => j.job, (j, i, item) => el('button', { type: 'button', class: () => 'at-job' + (item.value.job === job.value ? ' on' : ''),
        'data-tip': () => `Job ${item.value.job} · ${item.value.kind} · ${item.value.state}${item.value.error ? ' · ' + item.value.error : ''}`,
        onclick: () => follow(item.value.job) },
        el('span', { class: () => 'at-state ' + item.value.state }, () => item.value.state), el('span', { class: 'at-job-n' }, () => `${item.value.kind} · ${item.value.name}`), el('span', { class: 'at-job-t' }, () => item.value.job.slice(4, 13).replace('-', ' ')))),
        () => (history.value.length ? null : el('div', { class: 'at-muted' }, 'No runs yet'))));

    const startB = el('button', { class: 'b primary', type: 'button', onclick: start, '.disabled': () => !!(info.value?.running),
      'data-tip': () => (section.value === 'merge' ? 'Run MergeKit in a child job; the result is registered in the library'
        : section.value === 'adapters' ? 'Fold one or more LoRA adapters into a float base model locally or on Colab, and optionally upload privately to the Hub'
        : section.value === 'agent' ? 'Let the chosen model write, score and revise programs on its own'
          : section.value === 'prune' ? 'Score the model and write the pruned checkpoint in a child job; Score only shows the scores without writing'
            : 'Write the edited checkpoint with this program and compare it with the base') },
      () => (section.value === 'merge' ? 'Merge ▶' : section.value === 'adapters' ? 'Merge adapters ▶' : section.value === 'agent' ? 'Start agent ▶' : section.value === 'prune' ? 'Prune ▶' : 'Run program ▶'));
    const stopB = el('button', { class: 'b stop', type: 'button', hidden: () => !info.value?.running, onclick: stop,
      'data-tip': 'Signal the child job and its own process group; a partial output is discarded' }, 'Stop ■');
    const planNote = el('div', { class: 'ath-plan' },
      el('button', { class: 'b sm ghost', type: 'button', onclick: () => runPlan(true),
        'data-tip': 'Validate the MergeKit configuration in a separate process without loading any weights' }, 'Check plan'),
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
        ? el('span', { class: 'at-tag ok', 'data-tip': 'Each rule was resolved against the weight map; the count is the tensors it would write' },
          c.touched.map(t => `line ${t.line}: ${t.paths.length} tensor${t.paths.length === 1 ? '' : 's'}`).join(' · '))
        : el('span', { class: 'at-err' }, c.error);
    });

    const promptRow = (includeLen = false) => el('div', { class: 'ath-prompts' + (includeLen ? ' with-len' : '') },
      P.view(f => f.key === 'goal_prompts'),
      P.view(f => f.key === 'keep_prompts'),
      includeLen ? P.view(f => f.key === 'max_new_tokens') : null);

    // ── prune: estimates before running ──
    const est = signal(null);
    let estT = null, estSeq = 0;
    stops.push(() => clearTimeout(estT));
    stops.push(effect(() => {
      if (section.value !== 'prune') return;
      const base = P.get('base') || menuModel();
      P.get('prune_method'); P.get('n'); P.get('sparsity'); P.get('keep'); P.get('criterion');
      if (!base) { est.value = null; return; }
      clearTimeout(estT);
      const seq = ++estSeq;
      const s = spec('prune');
      estT = setTimeout(() => {
        est.value = { pending: true };
        api('/api/athanor/prune_estimate', {
          base, depth_n: s.depth.n, wanda_sparsity: s.wanda.sparsity,
          expert_keep: s.expert.keep, depth_criterion: s.depth.criterion,
        }).then(r => { if (seq === estSeq) est.value = r; },
          e => { if (seq === estSeq) est.value = { error: String(e.message || e) }; });
      }, 450);
    }));
    const fmtB = n => n >= 1e9 ? (n / 1e9).toFixed(2) + ' GB' : n >= 1e6 ? (n / 1e6).toFixed(0) + ' MB' : n >= 1e3 ? (n / 1e3).toFixed(0) + ' KB' : n + ' B';
    const estView = el('div', { class: 'ath-est' }, () => {
      const e = est.value;
      if (!e) return el('div', { class: 'at-muted' }, 'Choose a base model to see the size after each pruning method.');
      if (e.error) return el('div', { class: 'at-err' }, e.error);
      if (e.pending) return el('div', { class: 'at-muted' }, 'Estimating sizes from the weight headers…');
      const m = P.get('prune_method');
      const line = (id, label, x) => {
        if (!x) return null;
        const fit = x.fits?.status === 'offload' ? 'may offload' : x.fits?.status === 'ok' ? 'fits this Mac' : '';
        const text = x.ok
          ? `${x.size_text}${x.range ? ' (≈ ' + x.range.lo + '–' + x.range.hi + ')' : ''}${fit ? ' · ' + fit : ''}`
          : x.error;
        return el('div', { class: 'ath-est-l' + (m === id ? ' on' : ''), 'data-tip': x.note || null,
          'data-tiph': label }, el('b', null, label), el('span', { class: x.ok ? '' : 'at-err' }, text));
      };
      return el('div', { class: 'ath-est-box' },
        el('div', { class: 'at-meta', 'data-tip': 'Counted from the checkpoint\'s tensor headers; the estimate for Wanda reports effective parameters — the saved file keeps its size because the zeroed weights are stored as zeros.',
          'data-tiph': 'Size estimates' },
          `Now: ${fmtB(e.total_bytes)} · ${(e.total_params / 1e6).toFixed(1)}M parameters`),
        line('depth', 'Depth', e.estimates.depth),
        line('wanda', 'Wanda', e.estimates.wanda),
        line('expert', 'Experts', e.estimates.expert));
    });

    const methodLine = el('div', { class: 'ath-src' }, () => {
      const m = cat.value.methods.find(x => x.id === P.get('method'));
      return m && m.source
        ? el('a', { href: m.source, target: '_blank', rel: 'noopener',
          'data-tip': `The method's reference implementation or paper · ${m.source}` }, 'REFERENCE ↗')
        : null;
    });
    const pruneMethodLine = el('div', { class: 'ath-src' }, () => {
      const m = (cat.value?.prune?.methods || []).find(x => x.id === P.get('prune_method'));
      if (!m) return null;
      return el('span', null, ...(m.links || []).map(l => el('a', { href: l[1], target: '_blank', rel: 'noopener',
        'data-tip': `${l[0]} · ${l[1]}`, 'data-tiph': 'Source' }, l[0] + ' ↗')));
    });
    const panes = {
      merge: el('div', { class: 'ath-sec ath-sec-merge' },
        addCard(P.view(f => f.key === 'method' || f.key === 'base_model'), 'base_model', () => P.get('base_model') || ''),
        methodLine,
        el('div', { class: 'ath-rows-box' }, P.view(f => f.key === 'models' || f.key === 'slices')),
        el('div', { class: 'ath-shared-box' }, P.view(f => f.key.startsWith('p_'))),
        el('div', { class: 'ath-g3' }, P.view(f => ['dtype', 'tokenizer_source', 'name'].includes(f.key))),
        el('div', { class: 'ath-g3' }, P.view(f => ['device', 'seed', 'allow_crimes'].includes(f.key))),
        promptRow(true),
        planNote),
      adapters: el('div', { class: 'ath-sec ath-sec-adapters' },
        addCard(P.view(f => f.key === 'am_base'), 'am_base', () => P.get('am_base') || held()),
        el('div', { class: 'ath-rows-box' }, P.view(f => f.key === 'am_adapters')),
        el('div', { class: 'ath-g3' }, P.view(f => ['am_dtype', 'am_target', 'name'].includes(f.key))),
        el('div', { class: 'ath-g3' }, P.view(f => ['am_push', 'am_hub_repo', 'am_hub_private'].includes(f.key))),
        el('div', { class: 'ath-g2' }, P.view(f => ['am_keep_local'].includes(f.key)))),
      program: el('div', { class: 'ath-sec ath-sec-program' },
        addCard(addCard(P.view(f => f.key === 'base' || f.key === 'donor'), 'base', held), 'donor', () => P.get('donor') || held()),
        el('div', { class: 'ath-g3' }, P.view(f => ['preset', 'max_new_tokens', 'name'].includes(f.key))),
        el('div', { class: 'ath-prog-box' }, P.view(f => f.key === 'program')),
        el('div', { class: 'ath-rows-box' }, P.view(f => f.key === 'concepts')),
        promptRow(false),
        checkNote),
      agent: el('div', { class: 'ath-sec ath-sec-agent' },
        addCard(addCard(P.view(f => f.key === 'base' || f.key === 'donor'), 'base', held), 'donor', () => P.get('donor') || held()),
        el('div', { class: 'ath-agent-top' },
          P.view(f => f.key === 'llm'),
          P.view(f => f.key === 'name')),
        el('div', { class: 'ath-agent-goal' },
          el('div', { class: 'ath-goal-box' }, P.view(f => f.key === 'goal')),
          el('div', { class: 'ath-agent-nums' }, P.view(f => f.key === 'rounds' || f.key === 'max_new_tokens'))),
        el('div', { class: 'ath-rows-box' }, P.view(f => f.key === 'concepts')),
        promptRow(false)),
      map: el('div', { class: 'ath-sec ath-sec-map' },
        addCard(P.view(f => f.key === 'base'), 'base', held),
        mapView),
      prune: el('div', { class: 'ath-sec ath-sec-prune' },
        addCard(P.view(f => f.key === 'base'), 'base', held),
        P.view(f => f.key === 'prune_method'),
        pruneMethodLine,
        el('div', { class: 'ath-g3' }, P.view(f => ['framework', 'device'].includes(f.key))),
        el('div', { class: 'ath-g3' }, P.view(f => ['criterion', 'n', 'blocks'].includes(f.key))),
        el('div', { class: 'ath-g3' }, P.view(f => ['sparsity', 'pattern', 'keep'].includes(f.key))),
        el('div', { class: 'ath-g3' }, P.view(f => ['samples', 'tokens', 'seed'].includes(f.key))),
        el('div', { class: 'ath-g2' }, P.view(f => ['score_only', 'name'].includes(f.key))),
        promptRow(true),
        estView),
    };
    const rail = el('nav', { class: 'nx-rail' }, STAGES.map(([k, label, g, hint]) => el('button', { class: 'nx-rail-i', 'data-sec': k, 'data-tip': hint, 'data-tiph': label,
      'aria-current': () => (section.value === k ? 'true' : 'false'), onclick: () => { section.value = k; } }, el('span', { class: 'nx-rail-g' }, glyph('al', g)), el('span', { class: 'nx-rail-l' }, label))), el('span', { class: 'nx-rail-sp' }));
    const insp = el('section', { class: 'nx-insp at-insp' },
      el('div', { class: 'nx-insp-h' }, el('div', { class: 'nx-insp-t' }, () => STAGES.find(s => s[0] === section.value)[1]), el('div', { class: 'at-hint' }, () => STAGES.find(s => s[0] === section.value)[3])),
      el('div', { class: 'nx-insp-b at-body' }, ...Object.entries(panes).map(([k, p]) => el('div', { class: () => 'sl-pane ath-pane-' + k + (section.value === k ? '' : ' off') }, p))));
    const stage = el('section', { class: 'nx-stage at-stage' },
      el('div', { class: 'nx-stage-h' }, el('div', { class: 'nx-stage-t' }, () => (section.value === 'merge' ? 'MERGE' : section.value === 'adapters' ? 'ADAPTER MERGE' : section.value === 'agent' ? 'AGENT' : section.value === 'map' ? 'WEIGHT MAP' : section.value === 'prune' ? 'PRUNE' : 'PROGRAM')),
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
