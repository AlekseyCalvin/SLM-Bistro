// R5 · Model loading panel anchored beside the active model chooser in #bar-model.
import { S, h, get, set, prop, watch, run } from './core.js';
import { effect, topic } from './rx.js';
import { UI, closePop, closeDialog, toast } from './ui.js';
import { bytes, count, request, error, selectedModel } from './modules/common.js';

const GROUP_TITLES = [
  ['dynamic_cpu', 'Dynamic quantization (CPU / low-RAM first)'],
  ['weight_cpu', 'Weight-only CPU compression'],
  ['mlx', 'Apple Silicon MLX precision'],
  ['none', 'Unquantized / stored weights'],
];

const PART_LABELS = [
  ['attention', 'Attention projections'],
  ['mlp', 'MLP / feed-forward'],
  ['experts', 'MoE experts'],
  ['lm_head', 'Output head (lm_head)'],
  ['embeddings', 'Token embeddings'],
  ['per_layer_embeddings', 'Per-layer embeddings'],
  ['vision_audio', 'Vision / audio towers'],
  ['other', 'Other Linear (SSM, adapters, …)'],
];

const DEFAULT_PART_CHOICES = [
  'keep', 'q4', 'q8', 'bf16', 'fp16', 'int8', 'int4',
  'dynamic_int8', 'dynamic_int8_channel', 'dynamic_int4', 'dynamic_fp16',
];

const FIT_BADGE = {
  ok: ['Fits', 'ok'],
  tight: ['Tight fit', 'tight'],
  offload: ['Needs offload', 'offload'],
  unknown: ['Estimate unknown', ''],
};

let cssDone = false;
export function ensureModelsCss() {
  if (cssDone || typeof document === 'undefined') return;
  cssDone = true;
  if (!document.querySelector('link[data-r5-css="models"]')) {
    document.head.append(h('link', { rel: 'stylesheet', href: '/web/models.css', 'data-r5-css': 'models' }));
  }
}

function findCompId({ elemId = '', label = '' } = {}) {
  const comps = S.comps || {};
  for (const k of Object.keys(comps)) {
    const id = +k;
    if (elemId && prop(id, 'elem_id') === elemId) return id;
    if (label && prop(id, 'label') === label) return id;
  }
  return null;
}

export function resolveLoadingComps() {
  const loadDep = (S.schema?.deps || []).find(d => d.n === 'on_load_model');
  const planDep = (S.schema?.deps || []).find(d => d.n === 'on_plan_changed');
  const comps = {
    model: findCompId({ elemId: 'nx-model-chooser' }) ?? loadDep?.in?.[0] ?? null,
    customRepo: loadDep?.in?.[1] ?? findCompId({ label: 'Custom Repo ID' }),
    dtype: findCompId({ label: 'Weights Dtype' }) ?? loadDep?.in?.[2] ?? null,
    quantEffective: loadDep?.in?.[3] ?? planDep?.out?.[0] ?? null,
    quant: findCompId({ label: 'On-Load Quantization' }) ?? planDep?.in?.[0] ?? null,
    loadMode: findCompId({ label: 'Execution Backend' }) ?? loadDep?.in?.[4] ?? null,
    attn: findCompId({ label: 'Attention Kernel' }) ?? loadDep?.in?.[5] ?? null,
    ropeMode: findCompId({ label: 'RoPE Context Scaling' }) ?? loadDep?.in?.[6] ?? null,
    ropeFactor: findCompId({ label: 'RoPE Factor' }) ?? loadDep?.in?.[7] ?? null,
    usePlan: findCompId({ label: 'Use this plan instead of On-Load Quantization' }) ?? planDep?.in?.[1] ?? null,
    planAct: findCompId({ label: 'Activations (all quantized Linears)' }) ?? planDep?.in?.[2] ?? null,
    parts: Object.fromEntries(PART_LABELS.map(([k, lbl]) => [k, findCompId({ label: lbl })])),
    loadDep,
  };
  return comps;
}

export function readCurrentModelId() {
  const c = resolveLoadingComps();
  const choice = (c.model != null ? get(c.model) : '') || selectedModel();
  if (choice && String(choice).startsWith('__custom') && c.customRepo != null) {
    return String(get(c.customRepo) || '').trim();
  }
  const w = topic('workspace').value;
  return String(choice || w?.repo || w?.id || '').trim();
}

export function readPlanFromComps(c) {
  const out = {};
  for (const [k] of PART_LABELS) {
    const id = c.parts[k];
    if (id != null && S.comps?.[id]) out[k] = get(id) || 'keep';
  }
  if (c.planAct != null && S.comps?.[c.planAct]) out.act = get(c.planAct) || 'auto';
  return out;
}

export function writePlanToComps(c, plan, usePlan) {
  const p = plan || {};
  for (const [k] of PART_LABELS) {
    const id = c.parts[k];
    if (id != null && S.comps?.[id]) set(id, p[k] || 'keep', { fire: false });
  }
  if (c.planAct != null && S.comps?.[c.planAct]) set(c.planAct, p.act || 'auto', { fire: false });
  if (c.usePlan != null && S.comps?.[c.usePlan] && usePlan != null) set(c.usePlan, Boolean(usePlan), { fire: false });
  syncQuantEffective(c, p, usePlan);
}

export function syncQuantEffective(c, explicitPlan = null, explicitUsePlan = null) {
  const usePlan = explicitUsePlan != null ? Boolean(explicitUsePlan) : (c.usePlan != null ? Boolean(get(c.usePlan)) : false);
  const quantVal = c.quant != null ? (get(c.quant) || 'none') : 'none';
  if (c.quantEffective == null || !S.comps?.[c.quantEffective]) return;
  if (usePlan) {
    const plan = explicitPlan || readPlanFromComps(c);
    set(c.quantEffective, 'plan:' + JSON.stringify(plan), { fire: false });
  } else {
    set(c.quantEffective, quantVal, { fire: false });
  }
}

export function normalizeStoredFormat(part) {
  if (!part) return 'Not present';
  const fmts = (part.weight_formats || []).map(x => x.bits ? `${x.scheme} (${x.bits}-bit)` : x.scheme).filter(Boolean);
  if (fmts.length) return fmts.join(', ');
  if (part.dtypes?.length) return part.dtypes.join(', ');
  return part.bytes ? 'Checkpoint tensors' : 'Absent';
}

export function groupQuantizations(items) {
  const byGroup = new Map(GROUP_TITLES.map(([g, t]) => [g, { key: g, title: t, items: [] }]));
  for (const q of items || []) {
    const g = byGroup.has(q.group) ? q.group : 'none';
    byGroup.get(g).items.push(q);
  }
  return [...byGroup.values()].filter(g => g.items.length > 0);
}

export function pillSummaryText(data, comps) {
  const runtime = (comps.loadMode != null ? get(comps.loadMode) : '') || 'MLX (auto → torch)';
  const shortRt = runtime.includes('llama.cpp') ? 'llama.cpp'
    : runtime.includes('torch') ? 'torch'
    : runtime.includes('offload') ? 'offload'
    : runtime.includes('pipeline') ? 'transformers'
    : runtime.includes('MLX only') ? 'MLX'
    : 'MLX/auto';
  const usePlan = comps.usePlan != null ? Boolean(get(comps.usePlan)) : false;
  const q = comps.quant != null ? (get(comps.quant) || 'none') : 'none';
  const quantTag = data?.facts?.already_quantized ? (data.facts?.quantization?.scheme || 'pre-quantized')
    : usePlan ? 'mixed plan'
    : q === 'none' ? 'full precision'
    : q;
  const pred = data?.prediction;
  const mem = pred?.required_bytes != null ? bytes(pred.required_bytes) : '—';
  const fit = FIT_BADGE[pred?.status || 'unknown']?.[0] || 'Unknown';
  return `${shortRt} · ${quantTag} · ${mem} · ${fit}`;
}

let cachedModel = '';
let cachedData = null;
let autoFilledFor = '';
let fetchTicket = 0;

async function fetchLoadingState(override = {}) {
  const c = resolveLoadingComps();
  const model = override.model ?? readCurrentModelId();
  const runtime = override.runtime ?? (c.loadMode != null ? get(c.loadMode) : 'MLX (auto → torch)');
  const usePlan = override.usePlan ?? (c.usePlan != null ? Boolean(get(c.usePlan)) : false);
  const quant = override.quant ?? (usePlan ? ('plan:' + JSON.stringify(override.plan || readPlanFromComps(c))) : (c.quant != null ? get(c.quant) : 'none'));
  const dtype = override.dtype ?? (c.dtype != null ? get(c.dtype) : 'auto');

  const mine = ++fetchTicket;
  const planObj = usePlan ? (override.plan || readPlanFromComps(c)) : null;
  const data = await request('/api/model/loading', { model, runtime, quant, dtype, plan: planObj });
  if (mine !== fetchTicket) return null;

  cachedModel = model;
  cachedData = data;

  const facts = data?.facts;
  if (model && model !== autoFilledFor && facts) {
    autoFilledFor = model;
    const saved = topic('workspace').value?.runtime_options?.quant_choice;
    let initPlan = facts.quantization?.plan || data?.mixed_precision?.plan || null;
    let shouldEnablePlan = false;
    if (typeof saved === 'string' && saved.startsWith('plan:')) {
      try { initPlan = JSON.parse(saved.slice(5)); shouldEnablePlan = true; } catch {}
    } else if (facts.already_quantized) {
      if (c.quant != null && S.comps?.[c.quant]) set(c.quant, 'none', { fire: false });
      shouldEnablePlan = false;
    } else if (initPlan && Object.entries(initPlan).some(([k, v]) => k !== 'act' && v && v !== 'keep')) {
      shouldEnablePlan = true;
    }
    if (initPlan) writePlanToComps(c, initPlan, shouldEnablePlan);
  }
  updateBarPill();
  return data;
}

function updateBarPill() {
  const btn = document.getElementById('r5-model-pill');
  if (!btn) return;
  const c = resolveLoadingComps();
  const v = btn.querySelector('.r5-pill-v');
  if (v) v.textContent = pillSummaryText(cachedData, c);
}

function triggerLoad(closeFn) {
  const c = resolveLoadingComps();
  syncQuantEffective(c);
  closeFn?.();
  const loadKey = Object.keys(S.comps || {}).find(k => prop(+k, 'elem_id') === 'nx-load-action');
  const loadBtn = (loadKey != null ? document.querySelector(`[data-cid="${loadKey}"]`) : null)
    || document.querySelector('#bar-model button[data-button-role="run"]');
  if (loadBtn) {
    loadBtn.click();
    return;
  }
  if (c.loadDep) {
    run(c.loadDep).catch(error);
    return;
  }
  toast({ kind: 'err', text: 'Load action is not present in the current layout' });
}

export function renderLoadingWorkbench(host, sc, { close = null, initialData = null } = {}) {
  ensureModelsCss();
  let dead = false;
  let ticket = 0;
  let activeData = initialData || cachedData;
  sc.add(() => { dead = true; ticket++; });

  const headerTitle = h('h2', null, 'Model loading');
  const headerSub = h('div', { class: 'r5-load-sub' });
  const loadBtn = h('button', { type: 'button', class: 'b run', id: 'r5-load-go' }, 'Load model');
  const closeBtn = close ? h('button', { type: 'button', class: 'b quiet' }, 'Close') : null;
  if (closeBtn) closeBtn.onclick = close;
  loadBtn.onclick = () => triggerLoad(close);

  const head = h('div', { class: 'r5-load-head' },
    h('div', { class: 'r5-load-title' }, headerTitle, headerSub),
    h('div', { class: 'r5-load-head-act' }, loadBtn, closeBtn),
  );
  const body = h('div', { class: 'r5-load-body' });
  host.replaceChildren(head, body);

  const reloadData = async () => {
    const mine = ++ticket;
    try {
      const d = await fetchLoadingState();
      if (dead || mine !== ticket || !d) return;
      activeData = d;
      draw();
    } catch (e) {
      if (!dead && mine === ticket) error(e);
    }
  };

  function makeSelect(choices, value, onChange, aria) {
    const s = h('select', { class: 'in', 'aria-label': aria });
    for (const item of choices || []) {
      const [label, val] = Array.isArray(item) ? item : [item, item];
      s.append(h('option', { value: String(val) }, String(label)));
    }
    s.value = String(value ?? '');
    s.onchange = () => onChange(s.value);
    return s;
  }

  function draw() {
    if (dead) return;
    const c = resolveLoadingComps();
    const model = readCurrentModelId();
    const d = activeData || {};
    const facts = d.facts || null;
    const machine = d.machine || {};
    const pred = d.prediction || {};

    const ramTotalGb = machine.total_ram_bytes ? `${(machine.total_ram_bytes / (2 ** 30)).toFixed(1)} GiB RAM` : '';
    const gpuReady = machine.is_apple_silicon || (machine.devices || []).includes('mps') || (machine.devices || []).includes('cuda');
    headerTitle.textContent = model ? `Loading · ${model.split('/').pop()}` : 'Model loading';
    headerSub.replaceChildren(
      h('span', null, model || 'No model selected'),
      machine.arch ? h('span', null, [machine.arch, ramTotalGb, gpuReady ? 'GPU ready' : 'CPU execution'].filter(Boolean).join(' · ')) : null,
      (facts?.parameters || facts?.params) ? h('span', null, `${count(facts.parameters ?? facts.params)} params`) : null,
      facts?.weight_bytes ? h('span', null, `Stored ${bytes(facts.weight_bytes)} (${facts.format || 'unknown'})`) : null,
    );

    const nodes = [];

    // 1. Predicted memory & offload behaviour
    const memBox = h('div', { class: 'r5-mem-box' });
    const [fitLabel, fitCls] = FIT_BADGE[pred.status || 'unknown'] || FIT_BADGE.unknown;
    const pct = pred.budget_bytes > 0 && pred.required_bytes != null
      ? Math.min(100, Math.round((pred.required_bytes / pred.budget_bytes) * 100))
      : 0;
    const memStats = pred.required_bytes != null
      ? `Predicted memory: ${bytes(pred.required_bytes)} (${bytes(pred.weight_bytes)} weights + ${bytes(pred.kv_overhead_bytes)} KV / buffers) · Budget: ${bytes(pred.budget_bytes)}`
      : 'Select or register a model to estimate memory before loading.';

    memBox.append(
      h('div', { class: 'r5-mem-top' },
        h('span', { class: 'r5-mem-stats' }, memStats),
        h('span', { class: `r5-tag ${fitCls}` }, fitLabel),
      ),
      h('div', { class: 'r5-mem-bar' }, h('div', {
        class: `r5-mem-fill ${pred.status === 'offload' ? 'offload' : pred.status === 'tight' ? 'tight' : ''}`,
        style: `width:${pct}%`,
      })),
      h('div', { class: 'r5-mem-offload' }, pred.offload_behavior || 'Offload behaviour depends on runtime and predicted weight size.'),
    );
    nodes.push(memBox);

    // 2. Runtime choice
    const currentRt = (c.loadMode != null ? get(c.loadMode) : '') || (d.runtimes?.[0]?.id) || 'MLX (auto → torch)';
    const rtGrid = h('div', { class: 'r5-opt-grid' });
    for (const rt of d.runtimes || []) {
      const rtId = rt.id || rt.value || rt.label;
      const sel = rtId === currentRt;
      const card = h('button', {
        type: 'button',
        class: `r5-opt${sel ? ' sel' : ''}`,
        disabled: !rt.supported,
        'aria-pressed': String(sel),
      },
        h('div', { class: 'r5-opt-top' },
          h('span', { class: 'r5-opt-name' }, rt.label || rtId),
          h('div', { class: 'r5-opt-badges' },
            rt.fastest_here ? h('span', { class: 'r5-tag fast' }, 'Fastest here') : null,
            h('span', { class: `r5-tag ${rt.supported ? 'ok' : 'no'}` }, rt.supported ? 'Supported' : 'Unsupported'),
          ),
        ),
        (rt.reason || rt.note) ? h('div', { class: 'r5-opt-desc' }, rt.reason || rt.note) : null,
        rt.offload ? h('div', { class: 'r5-opt-cite' }, `Offload: ${rt.offload}`) : null,
        rt.citation ? h('div', { class: 'r5-opt-cite' }, rt.citation) : null,
      );
      card.onclick = () => {
        if (c.loadMode != null && S.comps?.[c.loadMode]) set(c.loadMode, rtId, { fire: true });
        reloadData();
      };
      rtGrid.append(card);
    }

    const execDials = h('div', { class: 'r5-exec-row' });
    if (c.dtype != null && S.comps?.[c.dtype]) {
      execDials.append(h('div', { class: 'r5-dial' }, h('label', null, 'Weights dtype'), makeSelect(prop(c.dtype, 'choices') || ['auto', 'float16', 'bfloat16', 'float32'], get(c.dtype) || 'auto', v => {
        set(c.dtype, v, { fire: true });
        reloadData();
      }, 'Weights Dtype')));
    }
    if (c.attn != null && S.comps?.[c.attn]) {
      execDials.append(h('div', { class: 'r5-dial' }, h('label', null, 'Attention kernel'), makeSelect(prop(c.attn, 'choices') || ['auto', 'sdpa', 'eager'], get(c.attn) || 'auto', v => {
        set(c.attn, v, { fire: true });
      }, 'Attention Kernel')));
    }
    if (c.ropeMode != null && S.comps?.[c.ropeMode]) {
      execDials.append(h('div', { class: 'r5-dial' }, h('label', null, 'RoPE scaling'), makeSelect(prop(c.ropeMode, 'choices') || ['none', 'linear', 'dynamic'], get(c.ropeMode) || 'none', v => {
        set(c.ropeMode, v, { fire: true });
      }, 'RoPE Context Scaling')));
    }
    if (c.ropeFactor != null && S.comps?.[c.ropeFactor]) {
      const rf = h('input', { class: 'in', type: 'number', step: '0.25', min: '0.5', max: '16', value: String(get(c.ropeFactor) ?? 1.0), 'aria-label': 'RoPE Factor' });
      rf.onchange = () => set(c.ropeFactor, Number(rf.value) || 1.0, { fire: true });
      execDials.append(h('div', { class: 'r5-dial' }, h('label', null, 'RoPE factor'), rf));
    }

    nodes.push(h('section', { class: 'r5-sec' },
      h('div', { class: 'r5-sec-bar' }, h('h3', null, 'Runtime choice'), h('span', { class: 'r5-sec-note' }, 'Execution backend for the next load')),
      rtGrid,
      execDials.childElementCount ? execDials : null,
    ));

    // 3. Quantization & Already-Quantized guard
    const alreadyQ = Boolean(facts?.already_quantized);
    const quantNotice = facts?.quantize_notice || '';
    const qSec = h('section', { class: 'r5-sec' },
      h('div', { class: 'r5-sec-bar' },
        h('h3', null, 'Quantization & precision'),
        h('span', { class: 'r5-sec-note' }, alreadyQ ? 'Pre-quantized checkpoint detected' : 'Dynamic quantization first · grounded in BENCHMARKS.md'),
      ),
    );

    if (alreadyQ || quantNotice) {
      const scheme = facts?.quantization?.scheme || facts?.format || 'quantized';
      qSec.append(h('div', { class: 'r5-alert', role: 'status' },
        h('strong', null, alreadyQ ? `Already quantized (${scheme}). ` : 'Checkpoint notice: '),
        quantNotice || `Weights are already stored in ${scheme}. Loading keeps the stored weights; requantizing on load is disabled to avoid double quantization error.`,
      ));
    }

    if (!alreadyQ) {
      const usePlan = c.usePlan != null ? Boolean(get(c.usePlan)) : false;
      const activeQ = !usePlan && c.quant != null ? (get(c.quant) || 'none') : (usePlan ? '' : 'none');

      for (const grp of groupQuantizations(d.quantizations)) {
        const gBox = h('div', { class: 'r5-qgroup' },
          h('div', { class: 'r5-qgroup-h' }, grp.title, grp.key === 'dynamic_cpu' ? h('span', { class: 'r5-tag dyn' }, 'Dynamic first') : null),
        );
        const grid = h('div', { class: 'r5-opt-grid' });
        for (const q of grp.items) {
          const qId = q.id || q.value;
          const sel = !usePlan && qId === activeQ;
          const [qFitLbl, qFitCls] = FIT_BADGE[q.prediction?.status || 'unknown'] || FIT_BADGE.unknown;
          const card = h('button', {
            type: 'button',
            class: `r5-opt${sel ? ' sel' : ''}`,
            disabled: !q.supported,
            'aria-pressed': String(sel),
          },
            h('div', { class: 'r5-opt-top' },
              h('span', { class: 'r5-opt-name' }, q.label || qId),
              h('div', { class: 'r5-opt-badges' },
                q.fastest_here ? h('span', { class: 'r5-tag fast' }, 'Fastest here') : null,
                q.fastest_cpu ? h('span', { class: 'r5-tag dyn' }, 'Fastest CPU') : null,
                h('span', { class: `r5-tag ${q.supported ? 'ok' : 'no'}` }, q.supported ? 'Supported' : 'Unsupported'),
              ),
            ),
            q.benchmark ? h('div', { class: 'r5-opt-bench' }, q.benchmark) : null,
            q.prediction?.required_bytes != null ? h('div', { class: 'r5-opt-mem' },
              `Est. ${bytes(q.prediction.required_bytes)} · `,
              h('span', { class: `r5-tag ${qFitCls}` }, qFitLbl),
            ) : null,
            !q.supported && q.support_reason ? h('div', { class: 'r5-opt-desc' }, q.support_reason) : null,
            q.citation ? h('div', { class: 'r5-opt-cite' }, q.citation) : null,
          );
          card.onclick = () => {
            if (c.usePlan != null && S.comps?.[c.usePlan]) set(c.usePlan, false, { fire: false });
            if (c.quant != null && S.comps?.[c.quant]) set(c.quant, qId, { fire: false });
            syncQuantEffective(c, null, false);
            reloadData();
          };
          grid.append(card);
        }
        gBox.append(grid);
        qSec.append(gBox);
      }
    }
    nodes.push(qSec);

    // 4. Per-part Mixed-Precision Plan (auto-filled from model facts)
    const mp = d.mixed_precision || {};
    const usePlanNow = c.usePlan != null ? Boolean(get(c.usePlan)) : false;
    const planChk = h('input', { type: 'checkbox', checked: usePlanNow, disabled: alreadyQ });
    planChk.onchange = () => {
      if (alreadyQ) return;
      if (c.usePlan != null && S.comps?.[c.usePlan]) set(c.usePlan, planChk.checked, { fire: false });
      syncQuantEffective(c, null, planChk.checked);
      reloadData();
    };

    const actChoices = (c.planAct != null ? prop(c.planAct, 'choices') : null) || mp.act_modes || ['auto', 'float32', 'bfloat16', 'int8 per-token', 'int8 per-tensor'];
    const actVal = (c.planAct != null ? get(c.planAct) : null) || 'auto';
    const actSel = makeSelect(actChoices, actVal, v => {
      if (c.planAct != null && S.comps?.[c.planAct]) set(c.planAct, v, { fire: false });
      syncQuantEffective(c);
      updateBarPill();
    }, 'Activations (all quantized Linears)');
    actSel.disabled = alreadyQ;

    const compByKey = new Map((facts?.composition || []).map(x => [x.key, x]));
    const factPlan = facts?.quantization?.plan || {};
    const mpGroups = mp.groups || PART_LABELS.map(([key, label]) => ({ key, label, formats: DEFAULT_PART_CHOICES }));

    const tbody = h('tbody', null, mpGroups.map(grp => {
      const comp = compByKey.get(grp.key) || {};
      const cid = c.parts[grp.key];
      const compVal = cid != null && S.comps?.[cid] ? get(cid) : null;
      const curVal = compVal || factPlan[grp.key] || 'keep';
      const choices = (cid != null ? prop(cid, 'choices') : null) || grp.formats || DEFAULT_PART_CHOICES;
      const sel = makeSelect(choices, curVal, v => {
        if (cid != null && S.comps?.[cid]) set(cid, v, { fire: false });
        if (!alreadyQ && v !== 'keep' && c.usePlan != null && !get(c.usePlan)) {
          set(c.usePlan, true, { fire: false });
        }
        syncQuantEffective(c);
        reloadData();
      }, grp.label);
      sel.disabled = alreadyQ;
      const b = comp.bytes || 0;
      return h('tr', { class: b === 0 ? 'absent' : '' },
        h('td', null, grp.label || grp.key),
        h('td', null, b ? `${bytes(b)} · ${count(comp.params)}` : 'Absent'),
        h('td', null, normalizeStoredFormat(comp)),
        h('td', null, sel),
      );
    }));

    const mpSec = h('section', { class: 'r5-sec' },
      h('div', { class: 'r5-sec-bar' },
        h('h3', null, 'Mixed-precision plan per module'),
        h('span', { class: 'r5-sec-note' }, facts?.composition_basis || mp.da8w4_note || 'Auto-filled from checkpoint headers'),
      ),
      h('div', { class: 'r5-plan-bar' },
        h('label', { class: 'r5-plan-toggle' }, planChk, 'Use per-part plan instead of single quantization'),
        h('div', { class: 'r5-dial' }, h('label', null, 'Activations'), actSel),
      ),
      h('div', { class: 'r5-parts-wrap' },
        h('table', { class: 'r5-parts-tbl' },
          h('thead', null, h('tr', null, ['Module part', 'Stored weights', 'Stored precision', 'Next load'].map(t => h('th', null, t)))),
          tbody,
        ),
      ),
    );
    nodes.push(mpSec);

    body.replaceChildren(...nodes);
    updateBarPill();
  }

  draw();
  if (!activeData || cachedModel !== readCurrentModelId()) reloadData();
}

let activePopover = null;

export function closeLoadingPanel() {
  if (!activePopover) return;
  activePopover.sc.dispose();
  activePopover.pop.remove();
  activePopover.scrim.remove();
  activePopover = null;
}

export function openLoadingPanel(anchor) {
  ensureModelsCss();
  if (activePopover) { closeLoadingPanel(); return; }
  closePop();
  const sc = { cleanups: [], add(f) { this.cleanups.push(f); }, dispose() { this.cleanups.forEach(f => { try { f(); } catch {} }); this.cleanups = []; } };
  const scrim = h('div', { class: 'r5-load-scrim' });
  const pop = h('div', { id: 'r5-load-panel', class: 'r5-load-pop', role: 'dialog', 'aria-modal': 'true', 'aria-label': 'Model loading panel' });

  const place = () => {
    if (!anchor || window.innerWidth <= 900) return;
    const r = anchor.getBoundingClientRect();
    const w = Math.min(1184, window.innerWidth - 24);
    const left = Math.max(12, Math.min(r.left, window.innerWidth - w - 12));
    const top = Math.max(12, Math.min(r.bottom + 8, window.innerHeight - 260));
    pop.style.left = `${left}px`;
    pop.style.top = `${top}px`;
    pop.style.width = `${w}px`;
  };

  scrim.onclick = closeLoadingPanel;
  const onKey = e => { if (e.key === 'Escape') closeLoadingPanel(); };
  window.addEventListener('keydown', onKey);
  window.addEventListener('resize', place);
  sc.add(() => window.removeEventListener('keydown', onKey));
  sc.add(() => window.removeEventListener('resize', place));

  document.body.append(scrim, pop);
  activePopover = { sc, scrim, pop };
  place();
  renderLoadingWorkbench(pop, sc, { close: closeLoadingPanel, initialData: cachedData });
}

export function modelDialog(body, sc, dlg) {
  ensureModelsCss();
  dlg.style.setProperty('--dw', '74rem');
  renderLoadingWorkbench(body, sc, { close: () => closeDialog('nx-model-dialog'), initialData: cachedData });
}

function findLegacyModelButton(bar) {
  for (const btn of bar.querySelectorAll('button')) {
    if (btn.id === 'r5-model-pill') return btn;
    if (btn.textContent.trim() === 'Model…') return btn;
  }
  return null;
}

function upgradeModelBar() {
  const bar = document.getElementById('bar-model');
  if (!bar) return;
  const btn = findLegacyModelButton(bar);
  if (!btn || btn.dataset.r5ModelBtn === '1') return;

  btn.id = 'r5-model-pill';
  btn.dataset.r5ModelBtn = '1';
  btn.title = 'Choose runtime, quantization, mixed-precision plan, and inspect memory fit';
  btn.replaceChildren(
    h('span', { class: 'r5-pill-k' }, 'Load plan'),
    h('span', { class: 'r5-pill-v' }, pillSummaryText(cachedData, resolveLoadingComps())),
    h('span', { 'aria-hidden': 'true' }, '▾'),
  );
  // Capture click ahead of core's modal openDialog handler so R5 opens anchored right beside #bar-model.
  btn.addEventListener('click', e => {
    e.preventDefault();
    e.stopImmediatePropagation();
    openLoadingPanel(btn);
  }, true);
}

let modelsInstalled = false;
export function installModels() {
  ensureModelsCss();
  UI.dialogBuilders = { ...(UI.dialogBuilders || {}), 'nx-model-dialog': modelDialog };
  upgradeModelBar();
  if (readCurrentModelId()) fetchLoadingState().catch(() => {});
  if (modelsInstalled || typeof document === 'undefined') return;
  modelsInstalled = true;

  const bar = document.getElementById('bar-model');
  if (bar && typeof MutationObserver !== 'undefined') {
    new MutationObserver(() => {
      upgradeModelBar();
      updateBarPill();
    }).observe(bar, { childList: true, subtree: true });
  }

  const c = resolveLoadingComps();
  if (c.model != null) {
    watch(c.model, () => { fetchLoadingState().catch(() => {}); });
  }
  window.addEventListener('r5:model-selected', () => {
    fetchLoadingState().catch(() => {});
  });
  effect(() => {
    const w = topic('workspace').value;
    if (w?.repo || w?.id) fetchLoadingState().catch(() => {});
  });
}

if (typeof window !== 'undefined' && typeof document !== 'undefined') {
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', installModels, { once: true });
  else installModels();
}
