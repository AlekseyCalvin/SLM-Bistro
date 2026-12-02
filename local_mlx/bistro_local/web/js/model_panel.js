// The launch deck (2026-11-19, evening; WORKSPACE.md 2.2). It folds open under the model bar, pushing the work area
// down without covering it, and reads left to right in the order a person decides: what the model is, how its weights
// are held, how much context and cache, how fast, which adapters. Every choice redraws the consequence line at its foot:
// what the load will take from this machine's memory, whether it fits, and the name the result will carry.
// Choosing a model that is not loaded unfolds it by itself; a successful load folds it away. Every control comes from
// the engine's registry for this model and backend (engine.options / engine.facts); nothing names a part or a format the
// checkpoint does not have. Values are remembered per model (prefs 'model'); the backend is one choice for the app.
import { S, h, get, set, watch } from './core.js';
import { rpc } from './rpc.js';
import { prefs } from './prefs.js';
import { topic } from './rx.js';
import { dial, seg, toggle as onoff, row, stack, head, name, fmt, bytes } from './dials.js';
import { glyph } from './instruments.js';
import { menu } from './ui.js';
import { machineButton, noteRestoredBackend, watchCompute } from './compute.js';

const GB = 1024 ** 3;
function dflashStatus(chosen) {
  if (chosen?.rung !== 'dflash') return '';
  if (chosen.pending) return 'DFlash · fetching draft';
  return chosen.dflash_state === 'loaded' ? 'DFlash · draft loaded' : 'DFlash';
}
const count = n => (n == null ? '' : n >= 1e9 ? (n / 1e9).toFixed(n >= 1e10 ? 0 : 1) + 'B' : n >= 1e6 ? Math.round(n / 1e6) + 'M' : String(n));
const byElemId = eid => +Object.keys(S.comps).find(k => S.comps[k].p.elem_id === eid);
const POW2 = Array.from({ length: 24 }, (_, i) => 2 ** (i + 8));   // 256 … 2^31

// hover notes already written for these concepts (notes/*.md)
const NOTE = { backend: 'bistro.execution-backend', precision: 'bistro.on-load-quantization', context: 'bistro.max-input-context-tokens',
  attention: 'bistro.attention-kernel', compile: 'bistro.torch-compile', kernel_policy: 'bistro.kernels',
  'offload.gpu_layers': 'bistro.gpu-layers',
  trust_remote_code: 'bistro.trust-remote-code', gguf_file: 'bistro.gguf-file-optional',
  'kv.bits': 'bistro.kv-bits', 'kv.start': 'bistro.kv-quant-start', 'kv.window': 'bistro.rotating-kv-tokens',
  'kv.reuse': 'bistro.kv-tiers-ram-disk', 'kv.cold_gb': 'bistro.kv-tiers-ram-disk', 'kv.device_format': 'bistro.kv-format',
  'kv.group': 'bistro.kv-group-size', 'kv.format': 'bistro.kv-cache-format', 'kv.boundary_layers': 'bistro.kv-boundary-layers', 'kv.compression': 'bistro.kv-disk-compression',
  'speculative.mode': 'bistro.speculative-decoding', 'speculative.repo': 'bistro.draft-model-or-drafter-repo',
  'speculative.tokens': 'bistro.draft-tokens', 'offload.resident_blocks': 'bistro.resident-blocks',
  'offload.expert_slots': 'bistro.expert-slots', revision: 'bistro.model-revision',
  'precision_plan.attention': 'bistro.precision-part-attention', 'precision_plan.mlp': 'bistro.precision-part-mlp',
  'precision_plan.embeddings': 'bistro.precision-part-embeddings', 'precision_plan.other': 'bistro.precision-part-other' };
const note = k => NOTE[k] || 'model.' + k;

// precision families, in the order a person meets them (the owner asked for separate fields per kind of format)
const FAMILY = [['Stored', 'As stored'], ['Float', 'Float'], ['MLX affine', 'Affine'], ['Dynamic', 'Dynamic'], ['MLX mixed', 'Mixed'],
  ['MLX floating formats', 'FP4 · FP8'], ['Weight-only', 'Weight-only'], ['GGUF', 'GGUF'], ['Custom', 'Per part']];
const FIRST = { Float: 'bf16', 'MLX affine': 'mlx q4', 'MLX floating formats': 'mlx mxfp4' };
// what "stored" means for this checkpoint: the format its weight files hold (owner, 2026-11-21: "What does 'as stored'
// mean? What if a model is stored in two or three formats, some quantized?")
const DT = { bfloat16: 'BF16', float16: 'FP16', float32: 'FP32', bf16: 'BF16', f16: 'FP16', f32: 'FP32', BF16: 'BF16', F16: 'FP16', F32: 'FP32' };
function storedName(f) {
  const q = f?.quantized;
  if (q) return [q.scheme, q.bits ? q.bits + '-bit' : ''].filter(Boolean).join(' ');
  const d = String(f?.dtype_stored || '').split(' / ').map(x => DT[x] || x).filter(Boolean);
  return d.join(' / ') || '';
}
function storedStory(f, backend) {
  const name = storedName(f), gguf = (f?.has_gguf || []).length, tensors = (f?.files || []).some(x => /\.safetensors$/.test(x.name || x));
  const lines = [`The weight files hold ${name || 'their own format'}; loading them keeps that format, with no conversion. Any other format below is converted once on load, and the converted copy is saved and reused.`];
  if (gguf && tensors) lines.push(backend === 'llama.cpp'
    ? `This repository also holds safetensors weights: the other backends load those.`
    : `This repository also holds ${gguf} GGUF file${gguf > 1 ? 's' : ''}: with llama.cpp as the backend, each one is its own choice under GGUF and loads as it is.`);
  return lines.join(' ');
}
const stopLabel = c => String(c.label)
  .replace(/^BFloat16$/, 'BF16').replace(/^Float16$/, 'FP16').replace(/^Float32$/, 'FP32')
  .replace(/^MLX mixed\s*/i, '').replace(/^MLX\s+/, '').replace(/\s*dynamic$/i, '').replace(/^(Dynamic|Weight-only)\s+/, '')
  .replace(/^4-bit weights · group (\d+)$/, '4-bit · g$1');
const AFF = /^mlx q(\d)(?:-g(\d+))?$/;

export function mountModelPanel({ toast = () => {} } = {}) {
  const bars = document.getElementById('bars');
  const panel = h('section', { id: 'mpanel', class: 'dk', hidden: true, 'aria-label': 'Launch the model' });
  bars.after(panel);
  const chooser = () => byElemId('nx-model-chooser');
  const repo = () => String(get(chooser()) || '').trim();

  let open = false, pf = null, loading = null, drawing = 0;
  const modelPrefs = prefs('model').then(value => { pf = value; return value; });
  const D = { repo: '', rows: {}, list: [], facts: null, spec: {}, tele: null, plan: null, ctx: null, parts: null, remembered: false };   // what is drawn now
  // the engine's own plan for this setup (engine.plan): cache by architecture, sliding windows, runtime, the fit and its
  // route, the memory-safe context, requested against effective values. The page's estimate stands in until it answers.
  let planTimer = 0, planSeq = 0;
  function askPlan() {
    clearTimeout(planTimer);
    planTimer = setTimeout(async () => {
      const n = ++planSeq, r = D.repo, key = JSON.stringify(D.spec);
      const { backend, ...rest } = D.spec;
      try {
        const p = await rpc('engine.plan', { repo: r, spec: { ...nest(rest), backend } });
        if (n !== planSeq || r !== D.repo) return;
        D.plan = p; D.planKey = key; drawFoot(); D.ctx?.refresh(); D.parts?.(); D.speedReadout?.();
      } catch { /* the estimate stays */ }
    }, 220);
  }

  const stations = h('div', { class: 'dk-st' });
  const foot = h('div', { class: 'dk-foot' });
  const fold = h('button', { type: 'button', class: 'nx-icon-btn dk-fold', 'aria-label': 'Fold the launch deck', 'data-tip': 'Fold (Esc)' }, '▴');
  fold.onclick = () => toggle(false);
  panel.append(stations, foot, fold);

  const barAction = button => {
    const component = S.comps[button.dataset.cid]?.p;
    return component?.elem_id || (/^Model…?$/i.test(component?.value || '') ? 'nx-setup-action' : '');
  };
  const sync = () => {
    const button = [...bars.querySelectorAll('#bar-model button')].find(b => barAction(b) === 'nx-setup-action');
    if (!button) return;
    button.setAttribute('aria-expanded', String(open));
    button.setAttribute('aria-controls', panel.id);
    button.classList.toggle('mp-open', open);
    if (button.textContent.trim() === 'Model…') button.textContent = 'Setup';
  };

  const val = k => D.spec[k] ?? D.rows[k]?.default;
  const canUseMachine = s => s?.state === 'ready' || (s?.state === 'busy' && s.job === 'inference-' + s.id);
  const isRemote = backend => backend?.startsWith('remote:');
  // A session temporarily overrides the saved local backend. Older preferences
  // stored the session in the backend slot and have no previous choice to recover.
  const preferredBackend = () => pf.get('remote_backend') || pf.get('backend', 'auto');
  function saveChoices() {
    pf.flush().catch(e => toast({ kind: 'err', title: 'Could not save Setup', text: e.message }));
  }
  function chooseBackend(backend) {
    if (isRemote(backend)) pf.set('remote_backend', backend);
    else {
      pf.set('backend', backend);
      pf.set('remote_backend', null);
    }
  }
  const selectMachine = async s => {
    if (!pf) await modelPrefs;
    chooseBackend('remote:' + s.id);
    saveChoices();
    toggle(true);
  };
  function restoreReleasedBackend(compute, redraw = true) {
    if (!pf || !compute) return;
    const selected = preferredBackend();
    if (!isRemote(selected) || !compute.sessions.some(s => selected === 'remote:' + s.id && s.state === 'stopped')) return;
    const previous = pf.get('backend', 'auto');
    const restored = isRemote(previous) ? 'auto' : previous;
    chooseBackend(restored);
    saveChoices();
    if (D.spec.backend === selected) {
      D.spec.backend = restored;
      D.plan = null;
      planSeq++;
      clearTimeout(planTimer);
      D.backendControls?.replaceChildren(...backendControls());
      if (D.facts && open) drawFoot();
    }
    const label = D.rows.backend?.choices?.find(c => c.value === restored)?.label ||
      (restored === 'auto' ? 'Auto' : restored.replace(/^torch-/, 'Torch · ').replace(/(?:mps|cpu|cuda|xpu)$/, device => device.toUpperCase()));
    noteRestoredBackend(selected.slice('remote:'.length), restored === 'torch-mps' ? 'Torch' : label);
    toast({ kind: 'ok', text: 'Backend restored to ' + label });
    if (open && redraw) draw();
  }
  // a nested LoadSpec ({kv: {bits}, precision_plan: {mlp}}) as the deck's flat keys ('kv.bits', 'precision_plan.mlp')
  const flatSpec = o => { const flat = {}; const walk = (x, pre = '') => { for (const [k, v] of Object.entries(x || {})) { if (v && typeof v === 'object' && !Array.isArray(v)) walk(v, pre + k + '.'); else flat[pre + k] = v; } }; walk(o); return flat; };
  function restoreDraft(saved) {
    const { repo: _repo, backend: _backend, precision, ...rest } = saved || {};
    if (precision && typeof precision === 'object') {
      return flatSpec({ ...rest, precision: 'custom', precision_plan: precision });
    }
    return flatSpec(precision == null ? rest : { ...rest, precision });
  }
  const loadOptions = (r, backend) => rpc('engine.options', { repo: r, backend });
  const optionRows = rows => Object.fromEntries(rows.map(row => [row.key, row]));
  const routeChoices = ['precision', 'attention', 'kv.format', 'kv.bits', 'kv.device_format',
    'speculative.mode', 'compile', 'kernel_policy'];
  function readyDraft(saved, rows, backend) {
    const spec = { ...saved, backend };
    // An older implicit Off is Automatic. An explicit selection carries its pin.
    if (rows['speculative.mode']?.default === 'auto' && spec['speculative.mode'] === 'off' && !spec['speculative.pinned']) {
      delete spec['speculative.mode'];
    }
    for (const key of routeChoices) {
      const row = rows[key];
      if (!row) continue;
      if (spec[key] == null || !row.available || (row.choices.length && !row.choices.some(choice => choice.value === spec[key]))) {
        spec[key] = row.default;
      }
    }
    if (spec.kernel_policy === 'auto' && isRemote(backend)) spec.compile = false;
    return spec;
  }
  function rememberDraft(r, draft) {
    const { backend, ...rest } = draft;
    pf.set('spec:' + r, rest);
  }
  function setv(k, v, redraw) {
    if (D.repo !== repo()) return;
    D.remembered = false;
    if (k === 'backend') {
      chooseBackend(v);
      saveChoices();
      draw();
      return;
    }
    D.spec[k] = v;
    if (k === 'speculative.mode') D.spec['speculative.pinned'] = v !== 'auto';
    rememberDraft(D.repo, D.spec);
    saveChoices();
    if (redraw) paint(); else drawFoot();
    askPlan();
  }

  async function draw() {
    const r = repo();
    const n = ++drawing;
    if (!pf) await modelPrefs;
    restoreReleasedBackend(topic('compute').value, false);
    if (!r) {
      stations.inert = false;
      panel.classList.remove('loading');
      stations.replaceChildren(h('div', { class: 'dk-empty' }, 'Choose a model in the Menu, or add one from the Hub.',
        ' ', machineButton(selectMachine, { provider: 'colab', canUse: canUseMachine }),
        ' ', machineButton(selectMachine, { provider: 'runpod', canUse: canUseMachine })));
      foot.replaceChildren();
      return;
    }
    panel.classList.add('loading');
    stations.inert = true;
    if (D.repo !== r) foot.replaceChildren();
    const backend = preferredBackend();
    let rows, facts, tele, rem = null, storage = null;
    const saved = pf.get('spec:' + r, null);
    try {
      [rows, facts, tele, rem, storage] = await Promise.all([loadOptions(r, backend), rpc('engine.facts', { repo: r }),
        rpc('frame.telemetry').catch(() => null),
        saved && Object.keys(saved).length ? null : rpc('engine.remembered', { repo: r }).catch(() => null),
        rpc('engine.storage_destinations').catch(() => null)]);
    } catch (e) {
      if (n !== drawing || repo() !== r) return;
      stations.inert = false;
      panel.classList.remove('loading');
      stations.replaceChildren(h('div', { class: 'dk-empty err' }, String(e.message || e), e.action ? ' · ' + e.action : ''));
      foot.replaceChildren();
      return;
    }
    if (n !== drawing || repo() !== r) return;
    panel.classList.remove('loading');
    D.repo = r; D.facts = facts; D.tele = tele; D.list = rows; D.storage = storage;
    D.rows = optionRows(rows);
    D.rowsBackend = backend;
    D.remembered = false;
    if (rem && typeof rem === 'object') {
      const flat = restoreDraft(rem.spec || rem);
      if (Object.keys(flat).length) { pf.set('spec:' + r, flat); D.remembered = true; }
    }
    const stored = pf.get('spec:' + r, {}) || {};
    D.spec = readyDraft(stored, D.rows, backend);
    const { backend: _backend, ...normalized } = D.spec;
    if (JSON.stringify(stored) !== JSON.stringify(normalized)) {
      rememberDraft(r, D.spec);
    }
    saveChoices();
    stations.inert = false;
    D.plan = null;
    paint();
    askPlan();
  }

  // ── the stations ────────────────────────────────────────────────────────────────────────────────────────────
  function paint() {
    D.parts = null;
    stations.replaceChildren(modelStation(), weightsStation(), contextStation(), speedStation(), adaptersStation());
    for (const el of stations.children) if (!el.hasAttribute('data-more-watched')) { el.setAttribute('data-more-watched', ''); moreBelow(el); }
    drawFoot();
  }

  function modelStation() {
    const f = D.facts, q = f.quantized;
    const stored = (f.parts || []).reduce((a, p) => a + (p.bytes || 0), 0);
    const can = [f.reasoning && 'thinks', f.tool_format && 'calls tools', f.vision && 'reads images', f.audio && 'hears audio',
      (f.parts || []).some(p => p.key === 'experts') && 'mixture of experts'].filter(Boolean);
    const lines = [
      [f.family, f.params && count(f.params) + ' parameters', f.layers && f.layers + ' layers'],
      [q ? (q.scheme + (q.bits ? ' ' + q.bits + '-bit' : '')) : f.dtype_stored, stored && bytes(stored) + ' on disk'],
      [f.max_context && fmt(f.max_context) + ' context', f.vocab && fmt(f.vocab) + ' vocabulary'],
    ].map(l => l.filter(Boolean).join(' · ')).filter(Boolean);
    const card = Object.entries(f.defaults || {}).filter(([k, v]) => v && v.value != null && v.value !== '' && v.source
      && !/^bistro$/i.test(v.source) && ['temperature', 'top_p', 'top_k', 'min_p', 'repetition_penalty', 'presence_penalty', 'max_new_tokens'].includes(k));
    const st = h('div', { class: 'dk-s dk-model' },
      h('div', { class: 'dk-name', 'data-tip': D.repo }, f.short_name || D.repo.split('/').pop()),
      ...lines.map(l => h('div', { class: 'dk-fact' }, l)),
      can.length ? h('div', { class: 'dk-can' }, can.join(' · ')) : null);
    if (card.length) st.append(h('div', { class: 'dk-card has-info', 'data-tiph': 'From its own files',
      'data-tipmd': 'Values this checkpoint recommends, which the BISTRO dials start from:\n\n' + card.map(([k, v]) => `- **${k.replace(/_/g, ' ')}** ${v.value} · ${v.source}`).join('\n') },
      h('span', { class: 'dk-k' }, 'From its card'), ' ', card.map(([k, v]) => `${k.replace(/_p$/, '-p').replace(/_k$/, '-k').replace(/_/g, ' ')} ${v.value}`).join(' · ')));
    const trust = D.rows.trust_remote_code;
    if (trust && (f.files || []).some(x => /\.py$/.test(x.name || x)))
      st.append(onoff({ label: 'Trust its code', note: note('trust_remote_code'), value: val('trust_remote_code'), disabled: !trust.available, why: trust.why_not,
        onChange: v => setv('trust_remote_code', v) }).el);
    const gg = D.rows.gguf_file;
    if (gg?.available && (gg.choices || []).length > 1)
      st.append(row('GGUF file', note('gguf_file'), select(gg, v => setv('gguf_file', v))));
    st.append(...storageSwitches());
    return st;
  }
  // where new files go (owner, 2026-11-21): downloads and quantized copies, each to the internal disk or an external
  // one; the library sees and runs models from both, and datasets and adapters keep their external default
  function storageSwitches() {
    const S2 = D.storage;
    if (!S2) return [];
    const WHO = { models: ['Downloads', 'Where models downloaded from the Hub are saved. The library lists and runs models from every folder, so a change applies to new downloads only.'],
      quantized: ['Quantized copies', 'Where a converted copy is written when the weights are quantized on load. It is saved once and reused from there.'] };
    return Object.entries(WHO).filter(([k]) => S2[k]).map(([k, [label, tip]]) => {
      const d = S2[k], has = id => (d.choices || []).find(c => c.id === id)?.root;
      return stack(label, null, seg({ cls: 'dk-mini dk-wrap', label, value: d.selected,
        options: [['internal', 'Internal'], ['external', 'External']].map(([v, l]) => ({ value: v, label: l, disabled: !has(v),
          tipmd: has(v) ? tip + '\n\n`' + has(v) + '`' : 'No external drive is connected.' })),
        onPick: v => rpc('engine.set_storage_destination', { kind: k, destination: v }).then(r => { D.storage = r; }, e => toast({ kind: 'err', text: String(e.message || e) })) }).el);
    });
  }

  function weightsStation() {
    const r = D.rows.precision;
    const st = h('div', { class: 'dk-s dk-weights' }, head('Weights', note('precision'), glyph('carat', 'dk-orn')));
    if (!r) return st;
    const all = r.choices || [];
    const cur = String(val('precision') ?? 'keep');
    const curC = all.find(c => c.value === cur) || all[0];
    const famOf = c => c?.group || 'Stored';
    const fams = FAMILY.filter(([g]) => all.some(c => famOf(c) === g));
    const fam = famOf(curC);
    const storedB = (D.facts.parts || []).reduce((a, p) => a + (p.bytes || 0), 0) || all[0]?.size_bytes || 0;
    const frac = b => (b && storedB ? b / storedB : null);
    const pane = h('div', { class: 'dk-wpane' });
    st.append(h('div', { class: 'dk-wgrid' }, seg({ cls: 'dk-fam', label: 'Kind of format', value: fam,
      options: fams.map(([g, l]) => ({ value: g, label: g === 'Stored' && storedName(D.facts) ? storedName(D.facts) + ' · stored' : l })),
      onPick: g => { if (g === fam) return; const pick = all.find(c => c.value === FIRST[g] && famOf(c) === g) || all.find(c => famOf(c) === g); if (pick) setv('precision', pick.value, true); } }).el, pane));
    if (fam === 'MLX affine') {
      const m = AFF.exec(cur) || [, 4, 64];
      const bits = +m[1], group = +(m[2] || 64);
      const mk = (b, g) => `mlx q${b}` + (g !== 64 ? `-g${g}` : '');
      const stops = [8, 6, 5, 4, 3, 2].filter(b => all.some(c => c.value === mk(b, 64)));
      pane.append(seg({ cls: 'dk-stops', label: 'Bits per weight', value: bits,
        options: stops.map(b => { const c = all.find(x => x.value === mk(b, group)) || all.find(x => x.value === mk(b, 64)); return { value: b, label: b + '-bit', sub: bytes(c?.size_bytes), bar: frac(c?.size_bytes) }; }),
        onPick: b => setv('precision', mk(b, group), true) }).el,
        row('Group', 'bistro.kv-group-size', seg({ cls: 'dk-mini', label: 'Group size', value: group,
          options: [32, 64, 128].filter(g => all.some(c => c.value === mk(bits, g))).map(g => ({ value: g, label: String(g), tipmd: 'Weights share one scale and bias per group of this many values: smaller groups are more precise and slightly larger.' })),
          onPick: g => setv('precision', mk(bits, g), true) }).el));
    } else if (fam === 'Custom') {
      const parts = D.list.filter(x => String(x.key).startsWith('precision_plan.') && x.available !== false);
      const size = Object.fromEntries((D.facts.parts || []).map(p => [p.key, p.bytes]));
      // engine.plan sizes every part in every format (precisions[].part_bytes); the stored size stands in until it answers
      const inFormat = (v, key) => (D.plan?.precisions || []).find(c => c.value === v)?.part_bytes?.[key];
      const ladder = h('div', { class: 'dk-parts' });
      // one line per part: its name, the format chosen for it and the part's size in that format; the menu lists every
      // format with this part's size in it (the ladder), at the part's group size, with the other group sizes beside
      const labelOf = v => (D.rows[parts[0]?.key]?.choices || []).find(c => c.value === v)?.label || v;
      const short = v => v === 'keep' ? 'stored' : labelOf(v)
        .replace(/^MLX\s+/i, '').replace(/\s+affine/i, '').replace(/\s*·\s*group\s+64$/i, '').replace(/group\s+/i, 'g');
      const pick = (p, key, anchor) => {
        const cur = String(val(p.key) ?? 'keep'), g = +(/-g(\d+)$/.exec(cur)?.[1] || 64);
        const have = new Set((p.choices || []).map(c => c.value));
        const at = (b, gg) => `mlx q${b}` + (gg !== 64 ? `-g${gg}` : '');
        const item = v => ({ label: short(v), current: v === cur, key: bytes(inFormat(v, key)), run: () => setv(p.key, v) });
        const bitsAt = [8, 6, 5, 4, 3, 2].map(b => at(b, g)).filter(v => have.has(v));
        const floats = ['mlx mxfp8', 'mlx mxfp4', 'mlx nvfp4'].filter(v => have.has(v));
        const groups = [32, 64, 128].filter(gg => gg !== g && have.has(at(4, gg)));
        menu(anchor, [item('keep'), { head: 'Affine · group ' + g }, ...bitsAt.map(item),
          ...(floats.length ? [{ head: 'Floating' }, ...floats.map(item)] : []),
          ...(groups.length ? ['-', ...groups.map(gg => { const bb = +(/q(\d)/.exec(cur)?.[1] || 4), v2 = have.has(at(bb, gg)) ? at(bb, gg) : at(4, gg); return { label: `${bb}-bit · group ${gg}`, key: bytes(inFormat(v2, key)), run: () => setv(p.key, v2) }; })] : [])]);
      };
      const drawParts = () => ladder.replaceChildren(...parts.map(p => {
        const key = p.key.slice('precision_plan.'.length), v = String(val(p.key) ?? 'keep');
        const stored = size[key] ?? inFormat('keep', key), b = inFormat(v, key) ?? stored;
        const fill = stored && b ? Math.max(.02, Math.min(1, b / stored)) : 0;
        const btn = h('button', { type: 'button', class: 'dk-part', 'aria-haspopup': 'menu', 'aria-label': `${p.label}: ${short(v)}, ${bytes(b)}` },
          name(PART_NAME[key] || p.label, note(p.key)), h('span', { class: 'dk-pv' }, short(v)),
          h('span', { class: 'dl-bar' }, h('i', { style: { width: (fill * 100).toFixed(1) + '%' } })), h('span', { class: 'dk-ps' }, bytes(b)));
        btn.onclick = () => pick(p, key, btn);
        return btn;
      }));
      drawParts();
      D.parts = drawParts;
      pane.append(ladder);
    } else if (fam === 'Stored') {
      pane.append(h('div', { class: 'dk-asis' }, storedStory(D.facts, val('backend'))));
    } else {
      const inFam = all.filter(c => famOf(c) === fam);
      pane.append(seg({ cls: 'dk-stops', label: 'Format', value: cur,
        options: inFam.map(c => ({ value: c.value, label: stopLabel(c), sub: bytes(c.size_bytes), bar: frac(c.size_bytes), full: c.label, tipmd: [c.note, c.quality, c.speed, c.source && 'Source: ' + c.source].filter(Boolean).join('\n\n') })),
        onPick: v => setv('precision', v, true) }).el);
    }
    const facts = [curC?.value === 'keep' && storedName(D.facts) ? storedName(D.facts) + ', as the files hold it' : curC?.label, bytes(curC?.size_bytes), curC?.quality, curC?.speed].filter(Boolean).join(' · ');
    st.append(h('div', { class: 'dk-read has-info', 'data-tiph': curC?.label || 'Precision', 'data-tipmd': [curC?.note, curC?.source && 'Source: ' + curC.source].filter(Boolean).join('\n\n') || 'The weights as the checkpoint stores them.' }, facts));
    return st;
  }

  function contextStation() {
    const st = h('div', { class: 'dk-s dk-ctx' }, head('Context · cache', note('context')));
    const cr = D.rows.context, maxc = D.facts.max_context || cr?.max || 131072;
    const K = D.plan?.kv, pol = K?.policy;
    if (cr) {
      // the limit is how long a talk may grow; what stays in memory is the policy's business (owner, 2026-11-21)
      const d = dial({ label: 'Limit', note: note('context'), min: Math.min(256, maxc), max: maxc, step: 1, scale: 'log', snap: [...POW2.filter(x => x < maxc), maxc],
        value: Math.min(+(val('context') || maxc), maxc), mark: maxc,
        onInput: v => { D.spec.context = v; drawFoot(); }, onCommit: v => setv('context', v) });
      if (pol?.disk_at) d.marks([{ value: pol.disk_at, cls: 'safe', tip: 'From about ' + fmt(pol.disk_at) + ' tokens older cache blocks move to disk (engine plan)' }]);
      st.append(d.el);
    }
    // the plan answers after the deck is drawn: redraw this station when its cache story changes
    const drawn = JSON.stringify(K || null);
    D.ctx = { refresh: () => { if (JSON.stringify(D.plan?.kv || null) !== drawn && st.isConnected) st.replaceWith(contextStation()); } };
    const kf = D.rows['kv.format'];
    if (kf?.available && (kf.choices || []).length) {
      const cur = String(val('kv.format') ?? kf.default ?? 'auto');
      const pairs = (kf.choices || []).filter(c => (c.cache_format?.server_types || []).length === 2);
      if (pairs.length > 12) for (const r of typePair(pairs, cur)) st.append(r);
      else st.append(row('Format', note('kv.format'), formatList(kf, cur)));
      const c = cur === 'auto' ? ((K?.formats || []).find(f => !f.exact) || (K?.formats || [])[0])
        : (kf.choices || []).find(x => x.value === cur)?.cache_format;
      if (c) st.append(h('div', { class: 'dk-fact dk-kvf has-info', 'data-tiph': c.label,
        'data-note': cacheFormatNote(c.id), 'data-note-live': evidenceMd(c) },
        [cur === 'auto' ? c.label : '', c.exact ? 'exact' : /^K\s?\S/.test(c.label.replace(/^\w+ · /, '')) && cur === 'auto' ? '' : `K ${c.k_bits}-bit · V ${c.v_bits}-bit`, c.group > 1 && !c.exact ? 'group ' + c.group : '', evidenceLine(c)].filter(Boolean).join(' · ')));
      if (c && !c.exact && c.id !== 'lfm3-kv800') {
        const kb = D.rows['kv.boundary_layers'], ks = D.rows['kv.start'], kg = D.rows['kv.group'];
        if (kb?.available) st.append(dial({ label: 'Protect edges', note: note('kv.boundary_layers'), min: 0, max: Math.max(kb.max || 4, 1), step: 1,
          value: +(val('kv.boundary_layers') ?? kb.default ?? 2), mark: kb.default, format: x => x ? x + ' + ' + x + ' layers' : 'none', onCommit: v => setv('kv.boundary_layers', v) }).el);
        // under Automatic the plan picks the conversion point (only when the exact cache would stop fitting)
        if (ks?.available && c.id !== 'mlx-age-tiered' && !c.id.startsWith('mlx-turboquant-') && !(cur === 'auto' && D.spec['kv.start'] == null)) st.append(dial({ label: 'Compress from', note: note('kv.start'), min: 0, max: Math.max(ks.max || maxc, 1), step: 1, scale: 'log', snap: [0, ...POW2.filter(x => x < maxc)],
          value: +val('kv.start') || 0, neutral: 0, offLabel: 'first token', onCommit: v => setv('kv.start', v) }).el);
        if (kg?.available && c.group !== null) st.append(row('Group', note('kv.group'), seg({ cls: 'dk-mini', value: +val('kv.group') || 64,
          options: (kg.choices || []).map(x => ({ value: +x.value, label: x.label })), onPick: v => setv('kv.group', v) }).el));
      }
    } else {
      // an engine without the format registry: the older bit-width control
      const kb = D.rows['kv.bits'];
      if (kb?.available) st.append(row('KV bits', note('kv.bits'), seg({ cls: 'dk-mini', label: 'KV precision', value: +val('kv.bits') || 0,
        options: (kb.choices || []).map(c => ({ value: +c.value, label: +c.value ? String(c.value) : '16', tipmd: c.note || 'Full precision cache.' })).sort((a, b) => (b.value || 16) - (a.value || 16)),
        onPick: v => setv('kv.bits', v, true) }).el));
    }
    const kd = D.rows['kv.device_format'];
    if (kd?.available && (kd.choices || []).length > 1 && !kf?.available) st.append(row('KV format', note('kv.device_format'), seg({ cls: 'dk-mini', value: val('kv.device_format'),
      options: kd.choices.map(c => ({ value: c.value, label: c.label })), onPick: v => setv('kv.device_format', v) }).el));
    // Prompt prefix reuse is on by default; its switch lives with the other cache settings.
    const kw = D.rows['kv.window'];
    if (kw?.available && val('kv.format') !== 'lfm3-kv800') st.append(dial({ label: 'Rotating window', note: note('kv.window'), min: 0, max: Math.max(kw.max || maxc, 1), step: 1, scale: 'log',
      snap: [0, ...POW2.filter(x => x < maxc)], value: +val('kv.window') || 0, neutral: 0, offLabel: 'off', onCommit: v => setv('kv.window', v, true) }).el);
    if (K) st.append(...cacheStory(K));   // the readout after the controls it answers to
    if (D.ctx) { st.setAttribute('data-more-watched', ''); moreBelow(st); }   // a redraw after the plan answers
    return st;
  }
  // a station taller than its box fades at the edge it continues past
  function moreBelow(el) {
    const mark = () => { el.toggleAttribute('data-more', el.scrollTop + el.clientHeight < el.scrollHeight - 2); el.toggleAttribute('data-more-t', el.scrollTop > 2); };
    el.addEventListener('scroll', mark, { passive: true });
    new ResizeObserver(mark).observe(el);
  }
  // what the cache does as a talk grows: its growth per 1K tokens, the policy's steps and the projection (engine.plan)
  function cacheStory(K) {
    const pol = K.policy || {}, out = [];
    const cacheChoice = K.compression;
    if (cacheChoice?.reason) {
      const series = cacheChoice.decode ? [cacheChoice] : cacheChoice.comparisons || [];
      const measured = series.flatMap(arm => Object.entries(arm.decode || {}).map(([n, r]) =>
        Number.isFinite(r?.compressed) && Number.isFinite(r?.exact)
          ? fmt(Number(n)) + ' tokens · ' + fmtName(arm.format) + ' · ' +
            r.compressed.toFixed(1) + ' tok/s vs ' + r.exact.toFixed(1) + ' exact' : '')).filter(Boolean).join('\n\n');
      out.push(h('div', { class: 'dk-fact has-info', 'data-note': 'bistro.deck-cache-verdict', 'data-note-live': measured },
        cacheChoice.reason));
    }
    const gk = K.growth_k_bytes_per_1k, gv = K.growth_v_bytes_per_1k;
    if (gk != null || gv != null) out.push(h('div', { class: 'dk-kv has-info', 'data-tiph': 'Cache growth', 'data-tipmd': 'Bytes the cache adds for every 1,024 tokens of the talk, after its format, for this architecture' + (K.architecture ? ' (' + K.architecture + ')' : '') + '. ' + (K.basis || '') },
      '+' + bytes((gk || 0) + (gv || 0)) + ' per 1K tokens (K ' + bytes(gk || 0) + ' · V ' + bytes(gv || 0) + ')'));
    const at = n => fmt(n) + ' tokens';
    const STEP = {
      compress: sp => { const c = fmtOf(sp.format); return c && c.k_bits >= 16 && c.v_bits >= 16 ? fmtName(sp.format) + ' cache, uncompressed'
        : sp.tokens > 1 ? 'exact until ' + at(sp.tokens - 1) + ', then the whole cache converts to ' + fmtName(sp.format)
        : fmtName(sp.format) + ' from the first token'; },
      format: sp => fmtName(sp.format) + ' cache',
      age: sp => fmtName(sp.format) + ' ages older blocks from ' + at(sp.tokens),
      kv800_window: sp => 'Two layers keep the first 4 and newest ' + at(sp.tokens - 4),
      disk: sp => 'older blocks move to disk from ' + at(sp.tokens),
      disk_capacity: sp => 'past ' + at(sp.tokens) + ' the disk tier needs more free space',
      host: () => 'cache pages kept in system memory beside the GPU',
      resident_limit: sp => 'memory holds about ' + at(sp.tokens - 1) + '; longer talks need more memory',
      sliding: sp => 'sliding-window layers keep their last ' + at(sp.tokens),
      rotate: sp => 'keeps only the last ' + at(sp.tokens) + ' (older tokens are dropped)',
    };
    const steps = (pol.steps || []).map(sp => (STEP[sp.kind] || (x => x.kind + ' at ' + at(x.tokens)))(sp));
    if (pol.prefix_reuse) steps.push('prompt prefixes reused' + (pol.prefix_disk_budget_bytes ? ', up to ' + bytes(pol.prefix_disk_budget_bytes) + ' kept on disk' : ''));
    if (steps.length) out.push(h('div', { class: 'dk-pol' }, steps.map(t => h('div', null, t))));
    const P = K.projection || [];
    if (P.length) {
      const g = h('div', { class: 'dk-proj', role: 'table', 'aria-label': 'Cache as the talk grows' },
        h('span', { class: 'dk-ph' }, 'tokens'), h('span', { class: 'dk-ph' }, 'memory'), h('span', { class: 'dk-ph' }, 'disk'), h('span', { class: 'dk-ph' }, 'decode'));
      for (const r of P) {
        const dec = r.decode || {};
        g.append(h('span', null, fmt(r.tokens)), h('span', null, r.resident_bytes != null ? bytes(r.resident_bytes) : '—'), h('span', null, r.disk_bytes ? bytes(r.disk_bytes) : '—'),
          h('span', { class: 'has-info', 'data-tiph': 'Decode speed', 'data-tipmd': dec.basis || '' }, dec.tok_s != null ? (dec.kind === 'estimate' ? '≈' : '') + dec.tok_s.toFixed(1) + ' tok/s' : '—'));
      }
      out.push(g);
    }
    return out;
  }
  const fmtOf = id => (D.rows['kv.format']?.choices || []).find(x => x.value === id)?.cache_format || (D.plan?.kv?.formats || []).find(f => f.id === id);
  const fmtName = id => { const c = (D.rows['kv.format']?.choices || []).find(x => x.value === id); return c ? c.label : String(id || '').replace(/^mlx-affine-/, 'affine ').toUpperCase(); };
  function evidenceLine(c) {
    const e = (c.evidence || [])[0];
    if (!e) return '';
    const kl = e.kl ?? e.mean_kl ?? e.kl_mean;
    return kl != null ? 'KL ' + (+kl).toPrecision(2) + ' measured' : e.decode_tok_s != null ? e.decode_tok_s + ' tok/s measured' : '';
  }
  function evidenceMd(c) {
    const rows = (c.evidence || []).map(e => '- ' + Object.entries(e).filter(([, v]) => v != null && v !== '').map(([k, v]) => `**${k.replace(/_/g, ' ')}** ${typeof v === 'object' ? JSON.stringify(v) : v}`).join(' · '));
    return [c.label + (c.exact ? ' keeps every value exactly.' : ` stores keys at ${c.k_bits} bits and values at ${c.v_bits} bits${c.group ? ', one scale per ' + c.group + ' values' : ''}.`),
      rows.length ? 'Measurements (each names its model, backend and context):\n\n' + rows.join('\n') : 'No measurement for this format yet.'].join('\n\n');
  }
  // llama.cpp takes a key type and a value type: two short pickers instead of every pair in one list
  function typePair(pairs, cur) {
    const order = ['f32', 'f16', 'bf16', 'q8_0', 'q5_1', 'q5_0', 'q4_1', 'q4_0', 'iq4_nl'];
    const rank = t => (order.indexOf(t) + 1 || order.length + 1);
    const types = i => [...new Set(pairs.map(c => c.cache_format.server_types[i]))].sort((a, b) => rank(a) - rank(b) || a.localeCompare(b));
    const now = pairs.find(c => c.value === cur)?.cache_format.server_types;
    const ks = h('select', { class: 'in dk-sel', 'aria-label': 'Key cache type' }, h('option', { value: 'auto' }, 'Automatic'),
      ...types(0).map(t => h('option', { value: t }, t)));
    const vs = h('select', { class: 'in dk-sel', 'aria-label': 'Value cache type' }, ...types(1).map(t => h('option', { value: t }, t)));
    ks.value = now ? now[0] : 'auto';
    vs.value = now ? now[1] : ks.value !== 'auto' ? ks.value : 'f16';
    const pick = () => {
      if (ks.value === 'auto') return setv('kv.format', 'auto', true);
      const c = pairs.find(x => x.cache_format.server_types[0] === ks.value && x.cache_format.server_types[1] === vs.value)
        || pairs.find(x => x.cache_format.server_types[0] === ks.value);
      if (c) setv('kv.format', c.value, true);
    };
    ks.onchange = () => { if (!now) vs.value = ks.value; pick(); };
    vs.onchange = pick;
    const keys = row('Keys', note('kv.format'), ks), values = row('Values', note('kv.format'), vs);
    return now ? [keys, values] : [keys];
  }
  function cacheFormatNote(id) {
    if (id === 'lfm3-kv800') return 'bistro.kv-format-kv800';
    if (id === 'mlx-age-tiered') return 'bistro.kv-format-age';
    if (String(id).startsWith('mlx-turboquant-')) return 'bistro.kv-format-turbo';
    return 'bistro.kv-cache-format';
  }
  // the format list: grouped, since there are many (exact, affine pairs, rotated, fused kernels, server types)
  function formatList(r, cur) {
    const s = h('select', { class: 'in dk-sel', 'aria-label': r.label || 'Cache format' });
    const groups = new Map();
    const kind = c => { const f = c.cache_format || {}, t = c.value + ' ' + c.label;
      return c.value === 'auto' ? 'Automatic' : f.exact ? 'Exact' : c.value === 'lfm3-kv800' ? 'LFM3' : c.value === 'mlx-age-tiered' ? 'Age-tiered' : /^fused/i.test(c.value) ? 'Fused kernels'
        : (f.server_types || []).length ? 'Keys ' + f.server_types[0] : /turbo|polar|qjl|velox|rot|hadamard|codebook/i.test(t) ? 'Rotated and codebook' : 'Integer groups'; };
    for (const c of r.choices || []) { const k = kind(c); if (!groups.has(k)) groups.set(k, []); groups.get(k).push(c); }
    for (const [k, list] of groups) {
      const og = h('optgroup', { label: k });
      for (const c of list) og.append(h('option', { value: c.value }, c.label));
      s.append(og);
    }
    s.value = cur;
    s.onchange = () => setv('kv.format', s.value, true);
    return s;
  }

  function backendControls() {
    const choices = D.rows.backend?.choices || [], backend = val('backend') || 'auto';
    const selected = choices.find(c => c.value === backend && isRemote(c.value));
    const active = topic('compute').value?.sessions.find(s => 'remote:' + s.id === backend);
    return [stack('Backend', note('backend'), seg({ cls: 'dk-mini dk-names dk-wrap', label: 'Backend', value: backend,
      options: choices.filter(c => !isRemote(c.value)).map(c => ({ value: c.value,
        label: c.value === 'torch-mps' ? 'Torch' : c.label.replace(/^Torch · /, '') })), onPick: v => setv('backend', v) }).el),
      h('div', { class: 'nx-remote-actions' }, ['colab', 'runpod'].map(provider => machineButton(selectMachine, {
        provider, label: active?.provider === provider && selected ? selected.label + '…' : undefined,
        selected: active?.provider === provider, canUse: canUseMachine })))];
  }
  const PERF_LABELS = { bytes: 'Weight and cache bandwidth', compute: 'Compute', passes: 'Intermediate traffic',
    launches: 'Dispatch', syncs: 'Synchronization', io: 'Storage I/O', host: 'Host',
    prefill: 'Prefill', decode: 'Decode', verify: 'Verification' };
  const PERF_OUTCOMES = { kept: 'Kept', eligible: 'Eligible', pending: 'Within timing noise', excluded: 'Excluded',
    unresolved: 'Unresolved',
    budget_expired: 'Budget expired', failed: 'Failed', contract_violated: 'Oracle failed' };
  const perfRate = t => Number.isFinite(t) && t > 0
    ? `${(1 / t).toLocaleString(undefined, { maximumFractionDigits: 1 })} tok/s` : '—';
  const perfShare = (term, wall) => Number.isFinite(term) && wall > 0
    ? `${(100 * term / wall).toFixed(1)}%` : '—';
  function perfTable(label, before, after, estimated) {
    const bound = (a, b, estimate) => {
      const first = perfRate(a), second = perfRate(b);
      return before && after && first !== second ? `${first} → ${second}` : perfRate(b ?? a ?? estimate);
    };
    const measured = (fn) => [before, after].filter(Boolean).map(fn);
    const values = (name) => {
      const estimate = estimated?.terms_s?.[name];
      return [bound(before?.terms?.[name]?.bound_s_per_token, after?.terms?.[name]?.bound_s_per_token,
        estimate == null ? null : estimate / estimated.tokens),
      ...measured(side => perfShare(side.terms?.[name]?.measured_s_per_token, side.wall_s_per_token))];
    };
    const abbreviations = { launches: 'launches', syncs: 'fences', disk_bytes: 'disk bytes',
      page_cache_bytes: 'page-cache bytes', rollbacks: 'rollbacks', target_passes: 'target passes',
      draft_passes: 'draft passes', launched_tokens: 'evaluated tokens' };
    const counts = side => Object.entries(side?.counts || {}).filter(([, value]) => Number.isFinite(value))
      .map(([key, value]) => `${value} ${abbreviations[key] || key}`).join(' · ');
    const diagnostics = side => {
      const labels = { device_interval: 'GPU event span', host_completion_wait: 'completion wait' };
      return Object.entries(side?.observed_s || {}).filter(([key, secs]) => labels[key] && Number.isFinite(secs))
        .map(([key, secs]) => `${labels[key]} ${perfShare(secs / side.tokens, side.wall_s_per_token)}`).join(' · ');
    };
    const row = (name, cells) => cells.some(cell => cell !== '—')
      ? h('tr', {}, h('th', { scope: 'row' }, name), ...cells.map(s => h('td', {}, s))) : null;
    const rows = [
      ...Object.keys(PERF_LABELS).slice(0, 7).map(key => row(PERF_LABELS[key], values(key))),
      row('Unattributed', ['—', ...measured(side => perfShare(side.unattributed_s_per_token, side.wall_s_per_token))]),
      row('Whole step', [bound(before?.wall_floor_s_per_token, after?.wall_floor_s_per_token,
        estimated?.wall_floor_s == null ? null : estimated.wall_floor_s / estimated.tokens),
      ...measured(side => perfRate(side.wall_s_per_token))]),
      row('Gap to roofline', ['—', ...measured(side => perfShare(side.wall_gap_s_per_token, side.wall_s_per_token))]),
    ].filter(Boolean);
    if (!rows.length) return null;
    return h('div', { class: 'dk-perf-window' }, h('table', { class: 'dk-perf-table', 'aria-label': label },
      h('thead', {}, h('tr', {}, ...[label, 'Roofline', ...(before ? [after ? 'Before' : 'Measured'] : []),
        ...(after ? ['After'] : [])]
        .map(s => h('th', { scope: 'col' }, s)))),
      h('tbody', {}, ...rows)),
      counts(before) ? h('div', { class: 'dk-perf-meta' }, 'Before · ' + counts(before)) : null,
      counts(after) ? h('div', { class: 'dk-perf-meta' }, 'After · ' + counts(after)) : null,
      diagnostics(before) ? h('div', { class: 'dk-perf-meta' }, 'Overlapping before · ' + diagnostics(before)) : null,
      diagnostics(after) ? h('div', { class: 'dk-perf-meta' }, 'Overlapping after · ' + diagnostics(after)) : null);
  }

  function representativeCase(value) {
    const samples = value?.samples?.filter(sample => sample.performance) || [];
    samples.sort((a, b) => a.seconds - b.seconds);
    return samples[Math.floor(samples.length / 2)]?.performance || value?.first?.performance || {};
  }

  function speedReadout(live, choice, plan) {
    const attention = live?.execution?.attention_measurement;
    const base = choice?.rows?.find(arm => arm.id === 'builtin');
    const baseline = Object.entries(base?.cases || {}).flatMap(([name, value]) =>
      Object.entries(representativeCase(value)).map(([phase, before]) =>
        perfTable(`${PERF_LABELS[phase] || phase} · ${name}`, before))).filter(Boolean);
    const arms = (choice?.rows || []).filter(arm => arm.id !== 'builtin').map(arm => {
      const rows = Object.entries(arm.cases || {}).flatMap(([name, value]) => {
        const before = representativeCase(base?.cases?.[name]);
        return Object.entries(representativeCase(value)).map(([phase, after]) =>
          perfTable(`${PERF_LABELS[phase] || phase} · ${name}`, before[phase], after));
      });
      const gain = Number.isFinite(arm.worst_gain) ? `${arm.worst_gain.toFixed(2)}× across prompts` : '';
      const intervals = Object.entries(arm.cases || {}).flatMap(([name, c]) => {
        const ci = c.gain_interval;
        if (!ci) return [];
        const range = Number.isFinite(ci.low) ? `${ci.low.toFixed(2)}–${ci.high.toFixed(2)}×` : 'unresolved';
        return [h('div', { class: 'dk-perf-meta' }, `${name} · ${range} · ${ci.samples} pairs`)];
      });
      return h('details', {}, h('summary', {}, arm.label), h('div', { class: 'dk-perf-meta' },
        [PERF_OUTCOMES[arm.outcome], arm.reason, gain].filter(Boolean).join(' · ')), ...intervals, ...rows);
    });
    if (attention?.windows) arms.push(h('details', {}, h('summary', {}, `Attention · ${attention.label}`),
      ...Object.entries(attention.windows).map(([label, pair]) => perfTable(label, pair.before, pair.after))));
    const bounds = Object.entries(plan?.bounds || {}).map(([phase, bound]) =>
      perfTable(`${PERF_LABELS[phase] || phase} · ${bound.tokens} ${bound.tokens === 1 ? 'token' : 'tokens'}`,
        null, null, bound)).filter(Boolean);
    const machine = choice?.machine || attention?.machine || plan?.machine;
    const candidates = choice?.machine?.candidates || plan?.machine?.candidates || attention?.machine?.candidates || {};
    if (!baseline.length && !arms.length && !bounds.length && !Object.keys(candidates).length) return null;
    const headroom = machine?.memory?.available_bytes;
    const metal = Object.values(machine?.topology?.executors || {}).find(executor => typeof executor.unified === 'boolean');
    const deviceName = metal?.name || machine?.device?.replace(/^(mps|mlx|cpu|cuda):/, '');
    const device = [deviceName, metal ? (metal.unified ? 'Unified memory' : 'Dedicated GPU memory') : '',
      Number.isFinite(headroom) ? `${(headroom / GB).toFixed(1)} GiB headroom` : '']
      .filter(Boolean).join(' · ');
    return h('details', { class: 'dk-perf' }, h('summary', { 'data-tiph': 'Performance breakdown',
      'data-tipmd': 'Each roofline is the token rate implied by one resource limit. Measured terms are shares of the step. '
        + 'The gap is the share of elapsed time above the whole-step estimate. Overlapping observations can exceed '
        + 'the exclusive shares. A dash marks a quantity with no priced or measured value.' }, 'Performance breakdown'),
      h('div', { class: 'dk-perf-meta' }, device),
      ...Object.values(candidates).map(item =>
        h('div', { class: 'dk-perf-meta', 'data-tiph': item.label, 'data-tipmd': item.probe_detail || item.reason },
          [item.label, item.reason].filter(Boolean).join(' · '))),
      baseline.length ? h('details', {}, h('summary', {}, 'Built-in'), ...baseline) : null, ...arms,
      bounds.length ? h('details', {}, h('summary', {}, 'Checkpoint estimates'), ...bounds) : null);
  }

  function speedStation() {
    const st = h('div', { class: 'dk-s dk-speed' }, head('Speed', note('backend')));
    D.backendControls = D.rows.backend ? h('div', { class: 'dk-backend-options' }, backendControls()) : null;
    if (D.backendControls) st.append(D.backendControls);
    const a = D.rows.attention;
    if (a?.available && (a.choices || []).length > 1) st.append(stack('Attention', note('attention'), seg({ cls: 'dk-mini dk-names dk-wrap', label: 'Attention', value: val('attention') || 'auto',
      options: a.choices.map(c => ({ value: c.value, label: c.label })), onPick: v => setv('attention', v) }).el));
    // CUDA machines (a Compute session or a local NVIDIA GPU): decode graphs and the serving batch, read by vLLM
    const g = D.rows.cuda_graphs, mb = D.rows.max_batch;
    if (g?.available && (g.choices || []).length > 1) st.append(stack('CUDA graphs', 'bistro.deck-cuda-graphs', seg({ cls: 'dk-mini dk-names dk-wrap', label: 'CUDA graphs',
      value: val('cuda_graphs') || g.default || 'auto',
      options: g.choices.map(c => ({ value: c.value, label: c.label, note: 'bistro.deck-cuda-graphs', option: c.value })), onPick: v => setv('cuda_graphs', v) }).el));
    if (mb?.available) st.append(dial({ label: 'Batch size', note: 'bistro.deck-max-batch', min: mb.min || 1, max: mb.max || 32, step: mb.step || 1,
      value: +(val('max_batch') ?? mb.default ?? 8), mark: mb.default, format: x => x === 1 ? '1 request' : x + ' requests', onCommit: v => setv('max_batch', v) }).el);
    const c = D.rows.compile;
    const k = D.rows.kernel_policy, measuring = k?.available && val('kernel_policy') === 'auto';
    const state = topic('engine').value;
    const live = state?.repo === D.repo && (state?.backend === val('backend') || val('backend') === 'auto') ? state : null;
    const result = kernelReceipt(live);
    if (c) {
      const compile = onoff({ label: 'Compile', note: note('compile'), value: measuring ? false : val('compile'),
        disabled: !c.available || measuring, why: measuring ? 'Kernel measurement chooses the forward path.' : c.why_not,
        onChange: v => setv('compile', v) }).el;
      const m = live?.execution?.compile_measurement;
      if (m && ['queued', 'warming', 'ready', 'compiled', 'rejected', 'failed', 'foreground'].includes(m.status)) {
        const message = {
          queued: 'Chat starts eager. Compilation begins after the first chat request.',
          warming: 'Compile is preparing in the background. Chat runs slower until it finishes.',
          ready: 'Compile is ready for the next compatible chat request.',
          compiled: 'Compile switched between chat requests.',
          rejected: 'Chat stays eager. The background comparison fell outside the alignment bounds.',
          failed: 'Chat stays eager after background Compile failed.',
          foreground: 'The first chat request compiles before its first token.',
        }[m.status];
        const observed = [message, m.reason,
          Number.isFinite(m.eager_decode_tok_s) && `Eager chat measured ${m.eager_decode_tok_s.toFixed(1)} tok/s.`,
          Number.isFinite(m.compiled_decode_tok_s) && `Compiled chat measured ${m.compiled_decode_tok_s.toFixed(1)} tok/s.`,
          Number.isFinite(m.switch_s) && `Compiled chat began ${m.switch_s.toFixed(1)} s after the first request finished.`,
        ].filter(Boolean).join(' ');
        compile.querySelector('.dl-n').dataset.noteLive = observed;
        const button = compile.querySelector('button');
        button.dataset.tiph = 'Compile';
        button.dataset.note = note('compile');
        button.dataset.noteLive = observed;
      } else if (live?.execution?.compile === 'inductor' && m?.status === 'measured') {
        const timing = { cold: 'Cold first request', warm: 'First request with a matching cache' }[m.first_request_kind] || 'First request';
        const alignment = m.alignment;
        const comparison = alignment?.aligned === true ? 'Token probabilities align with eager decoding.'
          : alignment?.aligned === false ? 'Token probabilities fall outside the alignment bounds against eager decoding.' : '';
        const meanKL = Number.isFinite(alignment?.kl_mean) ? ` Mean KL ${alignment.kl_mean.toPrecision(3)}.` : '';
        const text = `**Loaded model** · ${timing} took ${m.first_request_s.toFixed(1)} s in a ${m.new_tokens}-token probe during load. `
          + `Steady decode reached ${m.steady_decode_tok_s.toFixed(1)} tok/s, versus ${m.eager_decode_tok_s.toFixed(1)} tok/s eager.`
          + (comparison ? ` ${comparison}${meanKL}` : '')
          + (Number.isFinite(m.cache_result_allocated_bytes) ? ` The worker cache used ${m.cache_allocated_bytes.toLocaleString('en-US')} allocated bytes before the probe and ${m.cache_result_allocated_bytes.toLocaleString('en-US')} after it.` : '');
        compile.querySelector('.dl-n').dataset.noteLive = text;
        const button = compile.querySelector('button');
        button.dataset.tiph = 'Compile';
        button.dataset.note = note('compile');
        button.dataset.noteLive = text;
      }
      st.append(compile);
    }
    if (k?.available) {
      const selector = seg({ cls: 'dk-mini dk-names dk-wrap', label: k.label, value: val('kernel_policy') || 'builtin',
        options: k.choices.map(c => ({ ...c, note: note('kernel_policy'), option: c.value })),
        onPick: v => setv('kernel_policy', v, true) }).el;
      st.append(stack(k.label, note('kernel_policy'), selector));
      if (measuring && result) {
        const elapsed = result.cached ? 'Saved measurement' : result.measurement_s != null ? result.measurement_s.toFixed(1) + ' s measured' : '';
        const timings = result.rows?.map(arm => {
          const setup = Object.entries(arm.setup_seconds || {}).map(([name, seconds]) => `${name} ${seconds.toFixed(2)} s`);
          const first = Object.entries(arm.cases || {}).map(([name, sample]) =>
            sample.first?.seconds != null ? `${name} first ${sample.first.seconds.toFixed(2)} s` : '').filter(Boolean);
          return [arm.label, arm.reason, ...setup, ...first].filter(Boolean).join(' · ');
        }) || [];
        st.append(h('span', { class: 'dk-note has-info', 'data-tiph': 'Kernel measurement',
          'data-tipmd': [result.reason, result.activation_error, ...timings].filter(Boolean).join('\n\n') },
          [result.label, elapsed].filter(Boolean).join(' · ')));
      }
    }
    const performance = h('div', { class: 'dk-perf-slot' });
    D.speedReadout = () => {
      const item = speedReadout(live, measuring ? result : null, D.planKey === JSON.stringify(D.spec) ? D.plan?.performance : null);
      if (item) item.open = performance.firstElementChild?.open || false;
      performance.replaceChildren(...(item ? [item] : []));
    };
    D.speedReadout();
    st.append(performance);
    const s = D.rows['speculative.mode'];
    if (s?.available) {
      const mode = val('speculative.mode') || 'off';
      st.append(stack('Speculative decoding', note('speculative.mode'), seg({ cls: 'dk-mini dk-names dk-wrap', label: 'Speculative decoding', value: mode,
        options: (s.choices || []).map(x => ({ value: x.value, label: x.label.replace(/^Self · /, 'Self ') })), onPick: v => setv('speculative.mode', v, true) }).el));
      if (mode !== 'off') {
        const dr = D.rows['speculative.repo'];
        if (dr?.available && /draft/.test(mode)) st.append(row('Draft model', note('speculative.repo'), text(dr, 'repo id or folder', v => setv('speculative.repo', v))));
        const dt = D.rows['speculative.tokens'];
        if (dt && mode !== 'prompt lookup') st.append(dial({ label: 'Draft tokens', note: note('speculative.tokens'), min: dt.min || 1, max: dt.max || 16, step: 1,
          value: +val('speculative.tokens') || 4, mark: dt.default, onCommit: v => setv('speculative.tokens', v) }).el);
      }
      const dflash = mode === 'auto' ? dflashStatus(live?.execution?.speculative) : '';
      if (dflash) st.append(h('div', { class: 'dk-note has-info', 'data-note': 'bistro.speculation-live' }, dflash));
    }
    for (const k of ['offload.gpu_layers', 'offload.resident_blocks', 'offload.expert_slots']) {
      const o = D.rows[k];
      if (!o?.available) continue;
      const hi = o.max ?? D.facts.layers ?? 64;
      st.append(dial({ label: o.label, note: note(k), min: o.min ?? 0, max: Math.max(hi, (o.min ?? 0) + 1), step: 1, value: +(val(k) ?? o.default),
        neutral: o.default === -1 ? -1 : undefined, offLabel: o.default === -1 ? 'auto' : undefined, onCommit: v => setv(k, v) }).el);
    }
    return st;
  }

  function adaptersStation() {
    const st = h('div', { class: 'dk-s dk-adapt' }, head('Adapters', 'bistro.peft-adapter'));
    const p0 = D.rows['adapters.0.path'];
    if (!p0) return st;
    if (!p0.available) { st.append(h('div', { class: 'dk-none has-info', 'data-tiph': 'Adapters', 'data-tipmd': p0.why_not }, 'Not on this backend')); return st; }
    const has = i => !!String(val(`adapters.${i}.path`) || '').trim();
    const slot = i => {
      const pr = D.rows[`adapters.${i}.path`], wr = D.rows[`adapters.${i}.weight`];
      return [text(pr, i ? 'a second, to mix in' : 'repo or folder', v => setv(`adapters.${i}.path`, v, !!v !== has(i))),
        has(i) ? adapterKind(String(val(`adapters.${i}.path`)).trim()) : null,
        has(i) && wr ? dial({ label: 'Weight', note: 'bistro.adapter-1-weight', min: -1, max: 2, step: .05, value: +(val(`adapters.${i}.weight`) ?? wr.default), mark: wr.default, onCommit: v => setv(`adapters.${i}.weight`, v) }).el : null];
    };
    st.append(...slot(0).filter(Boolean));
    if (has(0) && D.rows['adapters.1.path']) st.append(...slot(1).filter(Boolean));
    const mg = D.rows['adapters.merge'];
    if (mg && has(0)) st.append(onoff({ label: 'Merge into the base', note: 'bistro.merge-into-base-weights', value: val('adapters.merge'), disabled: !mg.available, why: mg.why_not, onChange: v => setv('adapters.merge', v) }).el);
    return st;
  }

  // the adapter's own type, read from its config (adapters.inspect through engine.adapter_info): every PEFT tuner type
  // loads on torch; weight-delta types merge into MLX weights; prompt types run on torch, and the line says so
  const KINDS = new Map();
  function adapterKind(path) {
    const line = h('div', { class: 'dk-fact dk-akind' });
    const fill = info => {
      if (!info?.label) return;
      const bits = [info.label, info.rank != null && 'rank ' + info.rank, info.alpha != null && 'α ' + info.alpha,
        info.base_model && 'for ' + String(info.base_model).split('/').pop(),
        /^llama/.test(String(D.plan?.effective?.backend || D.plan?.backend || '')) && info.type !== 'lora'
          ? 'llama.cpp runs LoRA adapters; load this one with Torch or MLX' : info.note].filter(Boolean);
      line.textContent = bits.join(' · ');
      line.className = 'dk-fact dk-akind has-info';
      line.dataset.tiph = info.label;
      line.dataset.tipmd = [info.targets?.length ? 'Targets: ' + info.targets.slice(0, 12).map(t => '`' + t + '`').join(', ') + (info.targets.length > 12 ? ' …' : '') : '',
        info.mergeable === false ? 'Its effect is not a change to weights, so it cannot be merged into the base.' : '', info.path ? '`' + info.path + '`' : ''].filter(Boolean).join('\n\n') || info.label;
    };
    if (KINDS.has(path)) fill(KINDS.get(path));
    else rpc('engine.adapter_info', { path }).then(info => { KINDS.set(path, info); fill(info); }, () => KINDS.set(path, null));
    return line;
  }

  // a native list for long choice sets (per-part precision, GGUF files): a dropdown is right when there are many
  function select(r, onPick, label = c => c.label) {
    const s = h('select', { class: 'in dk-sel', 'aria-label': r.label });
    for (const c of r.choices || []) s.append(h('option', { value: c.value, title: c.label }, label(c)));
    s.value = val(r.key) ?? r.default ?? '';
    s.onchange = () => onPick(s.value);
    return s;
  }
  // an identifier (a repository id or a folder): the one kind of value a person does type
  function text(r, placeholder, onSet) {
    const i = h('input', { class: 'in dk-in', value: val(r.key) || '', placeholder, spellcheck: 'false', 'aria-label': r.label });
    i.onchange = () => onSet(i.value.trim());
    return i;
  }

  // ── the consequence line ────────────────────────────────────────────────────────────────────────────────────
  function kvBytes(tokens) {
    const f = D.facts, ctx = tokens || +val('context') || f.max_context || 0;
    const pk = D.plan?.kv;
    if (pk && pk.growth_bytes_per_token != null && D.plan.precision === String(val('precision') ?? D.plan.precision)) {
      if (ctx === D.plan.context && pk.bytes != null) return pk.bytes;
      return (pk.fixed_bytes || 0) + (pk.sliding_bytes || 0) + pk.growth_bytes_per_token * ctx;
    }
    if (!f.layers || !f.kv_heads || !f.head_dim || !ctx) return 0;
    const bits = +val('kv.bits') || 0, g = +val('kv.group') || 64;
    const per = bits ? bits / 8 + 4 / g : 2;   // affine-quantized KV carries a scale and bias per group
    const win = +val('kv.window') || 0;
    return 2 * f.layers * f.kv_heads * f.head_dim * per * (win && !tokens ? Math.min(win, ctx) : ctx);
  }
  function weightBytes() {
    const cur = String(val('precision') ?? 'keep');
    const c = (D.rows.precision?.choices || []).find(x => x.value === cur);
    return c?.size_bytes || (D.facts.parts || []).reduce((a, p) => a + (p.bytes || 0), 0) || 0;
  }
  function budget() {
    const t = D.tele, total = (t?.ram_total || 0) * GB;
    const eng = topic('engine').value;
    const replacing = eng?.loaded ? (t?.app_mb || 0) * 1024 ** 2 : 0;   // loading frees what is loaded now
    const free = total ? Math.max(0, total - (t.ram_used || 0) * GB + replacing) : 0;
    const reserve = total ? Math.max(1.5 * GB, .08 * total) : 0;
    const w = weightBytes(), rt = .35 * GB + .04 * w;
    return { total, free, reserve, room: free - reserve, w, rt };
  }
  // the largest context whose cache still fits beside these weights (estimate)
  function safeContext() {
    if (D.plan?.memory_safe_context != null) return D.plan.memory_safe_context;
    const f = D.facts, B = budget(), perTok = kvBytes(1);
    if (!B.total || !perTok) return null;
    return Math.max(0, Math.floor((B.room - B.w - B.rt) / perTok));
  }
  // the engine's plan when it answers for what is set now, else the page's estimate
  const shown = (k, v) => k === 'precision' ? ((D.rows.precision?.choices || []).find(c => c.value === String(v))?.label || String(v))
    : k === 'context' ? fmt(+v) + ' tokens' : String(v);
  // the quantization groups by their plain names, so a narrow pane shows them whole (the note carries the full name)
  const PART_NAME = { embeddings: 'Embeddings', attention: 'Attention', mlp: 'MLP', experts: 'Experts', lm_head: 'Output head',
    per_layer: 'Per-layer embeddings', vision: 'Vision', audio: 'Audio', other: 'Other' };
  const planNow = () => (D.plan && D.planKey === JSON.stringify(D.spec) && D.plan.memory?.total_bytes ? D.plan : null);
  function drawFoot() {
    if (!D.facts) return;
    let { total, free, reserve, room, w, rt } = budget();
    const P = planNow();
    if (P) {
      total = P.memory.total_bytes; free = P.memory.available_bytes + (P.memory.reclaimable_loaded_weights_bytes || 0);
      reserve = P.memory.reserve_bytes; room = P.memory.budget_bytes;
      w = P.weights?.bytes ?? w; rt = P.runtime?.bytes ?? rt;
    }
    // the cache at start (the engine's runway); it grows from there by the policy, never sized at the whole context
    const kv = P ? (P.kv?.peak_bytes ?? P.kv?.bytes ?? 0) : kvBytes(Math.min(+val('context') || D.facts.max_context || 4096, 4096));
    const need = w + kv + rt;
    const part = (cls, b, label) => b > 0 && total ? h('span', { class: 'dk-m ' + cls, style: { width: Math.min(100, 100 * b / total).toFixed(2) + '%' }, 'data-tiph': label, 'data-tip': label + ' · ' + bytes(b) }) : null;
    const used = total ? Math.max(0, total - free) : 0;
    const bar = h('div', { class: 'dk-mem', role: 'img', 'aria-label': 'Memory after loading' },
      part('other', used, 'In use by everything else on this machine'), part('w', w, 'Weights'), part('kv', kv, 'KV cache at start (it grows as the talk does)'), part('rt', rt, 'Runtime'),
      total ? h('span', { class: 'dk-res', style: { width: (100 * reserve / total).toFixed(2) + '%' }, 'data-tip': 'The reserve the memory watchdog keeps free · ' + bytes(reserve) }) : null);
    let fits = !total || need <= room, tight = fits && total && need > .85 * room;
    let verdict = !total ? 'Memory unknown' : !fits ? `Over by ${bytes(need - room)} · the rest streams from disk, slower`
      : tight ? `Tight · ${bytes(room - need)} to spare` : `Fits · ${bytes(room - need)} to spare`;
    const st = P?.fit?.status;
    if (P && P.fit?.summary && st !== 'unknown') {   // the engine's verdict for exactly this setup, with its route and cache policy
      fits = st !== 'exceeds'; tight = st === 'streams' || st === 'backend_fit' || !!P.fit.tight;
      verdict = P.fit.summary;
    }
    const diff = P ? Object.entries({ precision: 'precision', backend: 'backend', context: 'context' })
      .filter(([k]) => P.requested?.[k] != null && P.requested[k] !== 'auto' && P.effective?.[k] != null && String(P.requested[k]) !== String(P.effective[k]))
      // a per-part request runs as its own plan: the same thing, not a difference; and no engine string with braces reaches the page
      .filter(([k]) => !(k === 'precision' && P.requested[k] === 'custom' && /^plan:/.test(P.effective[k])) && !/[{}]/.test(String(P.effective[k])))
      .map(([k, l]) => `${l} ${shown(k, P.requested[k])} runs as ${shown(k, P.effective[k])}`) : [];
    const notes = [...(D.remembered ? ['As you last loaded it'] : []), ...diff, ...(P?.warnings || [])];
    const prec = (D.rows.precision?.choices || []).find(x => x.value === String(val('precision') ?? 'keep'));
    const keep = !prec || prec.value === 'keep';
    const loadBtn = h('button', { type: 'button', class: 'b sm primary dk-load', onclick: () => load() }, loading ? [glyph('turn', 'orn-turn'), 'Loading…'] : 'Load');
    if (loading) loadBtn.disabled = true;
    const pub = h('button', { type: 'button', class: 'b sm', onclick: () => publish(pub), 'data-tip': 'Upload this folder to the Hugging Face Hub' }, 'Publish…');
    foot.replaceChildren(
      h('div', { class: 'dk-line' }, glyph('budget', 'dk-orn dk-purse'),
        h('span', { class: 'dk-v ' + (!fits ? 'warn' : tight ? 'tight' : 'ok'), 'data-tiph': 'Memory', 'data-tipmd': (P ? 'The engine\'s plan for exactly this setup (cache by architecture and window, runtime, route). ' : 'The page\'s estimate until the engine answers. ') + 'From the checkpoint\'s tensor sizes and this machine\'s memory now: weights, the KV cache at start, and runtime overhead, against what is free minus the reserve the memory watchdog keeps. The cache then grows by its policy (compressed, then older blocks to disk), shown under Context · cache. **Tight** means more than 85% of that room.' }, verdict),
        h('span', { class: 'dk-sum' }, [bytes(w) + ' weights', kv ? bytes(kv) + ' cache at start' : '', keep ? 'loads as stored' + (storedName(D.facts) ? ' (' + storedName(D.facts) + ')' : '') : prec?.on_load ? 'converted at each load' : (P?.saved_copies?.length ? 'a saved copy loads directly' : 'quantized once, then reused'),
          P?.disk?.expected_read_s >= 1 ? 'reads in ' + Math.round(P.disk.expected_read_s) + ' s' : '', P?.speed?.tok_s ? P.speed.tok_s.toFixed(1) + ' tok/s measured' : ''].filter(Boolean).join(' · ')),
        notes.length ? h('span', { class: 'dk-note has-info', 'data-tiph': 'What will differ', 'data-tipmd': notes.map(n => '- ' + n).join('\n') }, notes[0] + (notes.length > 1 ? ` · +${notes.length - 1}` : '')) : null,
        h('span', { class: 'dk-acts' }, pub, loadBtn)),
      bar);
  }

  // ── actions ─────────────────────────────────────────────────────────────────────────────────────────────────
  const nest = values => {
    const out = {};
    for (const [k, v] of Object.entries(values)) {
      const parts = k.split('.'); let o = out;
      parts.slice(0, -1).forEach(p => { o = o[p] = o[p] && typeof o[p] === 'object' ? o[p] : {}; });
      o[parts[parts.length - 1]] = v;
    }
    return out;
  };
  async function specFor(r) {
    if (!pf) await modelPrefs;
    restoreReleasedBackend(topic('compute').value);
    const backend = preferredBackend();
    const rows = D.repo === r && D.rowsBackend === backend ? D.rows : optionRows(await loadOptions(r, backend));
    let saved = pf.get('spec:' + r, null);
    if (!saved) {
      const remembered = await rpc('engine.remembered', { repo: r });
      saved = restoreDraft(remembered?.spec || remembered);
    }
    const next = readyDraft(saved, rows, backend);
    rememberDraft(r, next);
    await pf.flush();
    return { repo: r, ...nest(next) };
  }

  function kernelReceipt(state) {
    const result = state?.execution?.cuda_chooser || state?.execution?.kernel_choice;
    return result?.label ? result : null;
  }
  async function load(r = repo()) {
    if (!r) { toast({ kind: 'err', text: 'Choose a model in the Menu first.' }); return; }
    if (loading) return;
    loading = specFor(r).then(spec => rpc('engine.load', { spec }).then(state => ({ spec, state })));
    drawFoot();
    try {
      const { spec, state: st } = await loading;
      const measured = spec.kernel_policy === 'auto' && kernelReceipt(st);
      toast({ kind: 'ok', text: [`Loaded ${st?.name || r.split('/').pop()}`, st?.backend, measured?.label].filter(Boolean).join(' · ') });
      window.dispatchEvent(new Event('bistro:model'));
      toggle(false);
    } catch (e) {
      toast({ kind: 'err', title: 'Load failed', text: String(e.message || e) + (e.action ? ' — ' + e.action : '') });
    } finally { loading = null; drawFoot(); }
  }
  function publish(anchor) {
    const input = h('input', { class: 'in', value: D.repo.split('/').pop(), 'aria-label': 'Repository name' });
    const priv = h('input', { type: 'checkbox', checked: true });
    const go = h('button', { type: 'button', class: 'b sm primary' }, 'Upload');
    const status = h('span', { class: 'mp-pub-st' });
    const box = h('div', { class: 'mp-pub' }, name('Repository', 'model.publish'), input, h('label', { class: 'ck' }, priv, ' Private'), go, status);
    anchor.closest('.dk-line').after(box);
    go.onclick = async () => {
      go.disabled = true;
      try {
        const r = await rpc('engine.publish', { path: D.repo, repo_id: input.value.trim(), private: priv.checked },
          { onData: d => { status.textContent = d?.text || (d?.percent != null ? d.percent + ' %' : ''); } });
        toast({ kind: 'ok', text: 'Published ' + (r?.repo_id || input.value) }); box.remove();
      } catch (e) { status.textContent = String(e.message || e); go.disabled = false; }
    };
    input.addEventListener('keydown', e => { if (e.key === 'Escape') box.remove(); });
    input.focus();
  }
  function toggle(force) {
    open = force ?? !open;
    panel.hidden = !open;
    sync();
    if (open) draw();
  }
  async function unload() {
    // the telemetry line already reports "Model unloaded" from the engine's activity; a toast here said it twice
    try { await rpc('engine.unload'); window.dispatchEvent(new Event('bistro:model')); }
    catch (e) { toast({ kind: 'err', text: String(e.message || e) }); }
  }

  // the bar's SETUP folds the deck; LOAD MODEL and UNLOAD go through the engine (one load path)
  bars.addEventListener('click', e => {
    const b = e.target.closest('#bar-model button');
    if (!b) return;
    const act = { 'nx-setup-action': toggle, 'nx-load-action': load, 'nx-unload-action': unload }[barAction(b)];
    if (!act) return;
    e.preventDefault(); e.stopImmediatePropagation();
    act();
  }, true);
  window.addEventListener('bistro:backend', () => toggle(true));
  window.addEventListener('bistro:bars', sync);
  document.addEventListener('keydown', e => { if (e.key === 'Escape' && open && !e.defaultPrevented && !document.querySelector('.nx-list, .nx-pop, .nx-dlg') && !document.body.classList.contains('nx-dock-unfolded')) toggle(false); });
  watchCompute(compute => {
    if (pf) restoreReleasedBackend(compute);
    else modelPrefs.then(() => restoreReleasedBackend(compute));
  });
  // choosing a model that is not the loaded one puts its launch in front of you
  let lastRepo = repo();
  if (chooser()) watch(chooser(), () => {
    const r = repo(); if (r === lastRepo) return; lastRepo = r;
    const eng = topic('engine').value;
    if (r && !(eng?.loaded && eng.repo === r)) toggle(true); else if (open) draw();
  });
  sync();
  // a talk that ran on another model offers its setup: choose that model in the Menu, keep its settings, open the deck
  async function offer(spec) {
    if (!spec?.repo) return toggle(true);
    if (!pf) await modelPrefs;
    const { repo: r, backend } = spec;
    pf.set('spec:' + r, restoreDraft(spec));
    if (backend) chooseBackend(backend);
    saveChoices();
    set(chooser(), r);
    toggle(true);
  }
  // The Colab pop-up (colab_start.js) selects the machine it started, then calls load() as the deck's own button does.
  async function useMachine(sid) {
    if (!pf) await modelPrefs;
    chooseBackend('remote:' + sid);
    await pf.flush();
  }
  return { toggle, offer, close: () => toggle(false), load, unload, useMachine, isOpen: () => open, values: () => ({ ...D.spec }), repo: () => D.repo };
}
