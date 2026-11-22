// One per-part composer, shared by QUANTIZE and Model settings. Registration is metadata, never a load.
import { S, get, set, prop, type, h } from '../core.js';
import { field as legacyField, control } from '../controls.js';
import { effect, topic, signal } from '../rx.js';
import { UI, openDialog, pagedBody, confirmAction } from '../ui.js';
import { idFor, bytes, count, selectedModel, request, error, table, heading } from './common.js';
const GROUPS = ['attention', 'mlp', 'experts', 'lm_head', 'embeddings', 'per_layer_embeddings', 'vision_audio', 'other'];
const LABELS = ['Attention projections', 'MLP / feed-forward', 'MoE experts', 'Output head (lm_head)', 'Token embeddings', 'Per-layer embeddings', 'Vision / audio towers', 'Other Linear (SSM, adapters, …)'];
export const FACTS = signal(null);
const workspace = topic('workspace');
let forModel = '', generation = 0;
const qpIds = () => LABELS.map(x => idFor(x));
const storedFormat = row => (row?.weight_formats || []).map(x => x.scheme + (x.bits ? ` · ${x.bits} bit` : '')).join(', ') || row?.dtypes?.join(', ') || 'Unknown';

export function startPrecision() {
  return effect(() => {
    const w = workspace.value;
    const model = w?.repo || w?.id || selectedModel();
    if (!model) { FACTS.value = null; return; }
    const ticket = ++generation;
    const apply = f => {
      if (ticket !== generation) return;
      FACTS.value = f;
      if (model !== forModel) {
        forModel = model;
        let plan = f.quantization?.plan || {};
        const saved = w?.runtime_options?.quant_choice;
        if (typeof saved === 'string' && saved.startsWith('plan:')) { try { plan = JSON.parse(saved.slice(5)); } catch {} }
        qpIds().forEach((id, i) => { if (S.comps[id]) set(id, plan[GROUPS[i]] || 'keep', { fire: false }); });
        const act = idFor('Activations (all quantized Linears)'); if (S.comps[act]) set(act, plan.act || 'auto', { fire: false });
      }
    };
    if (w?.metadata?.facts) apply(w.metadata.facts);
    else request('/api/model/facts', { model }).then(apply, e => { if (ticket === generation) FACTS.value = { id: model, warnings: [e.message], composition: [] }; });
  });
}

export function precisionPanel(host, sc, { dialog = false } = {}) {
  host.classList.add('p7-precision');
  const notice = h('div', { class: 'p7-notice', role: 'status' });
  const act = idFor('Activations (all quantized Linears)'), on = idFor('Use this plan instead of On-Load Quantization');
  const top = h('div', { class: 'p7-row' }, control(on, sc), h('label', { class: 'p7-act' }, h('span', { class: 'f-n has-info', 'data-note-id': act }, 'Activations'), control(act, sc)));
  const tbody = h('tbody');
  const tbl = h('table', { class: 'p7-table p7-parts' }, h('thead', null, h('tr', null, ['Checkpoint part', 'Stored size', 'Stored format', 'Next load'].map(t => h('th', null, t)))), tbody);
  const rows = qpIds().map((id, i) => {
    const size = h('td'), format = h('td');
    const name = h('span', { 'data-note-id': id, class: 'has-info' }, LABELS[i].replace('Other Linear (SSM, adapters, …)', 'Other linear'));
    const tr = h('tr', null, h('td', null, name), size, format, h('td', null, control(id, sc))); tbody.append(tr);
    return { tr, size, format };
  });
  const basis = h('div', { class: 'p7-basis' });
  sc.add(effect(() => {
    const f = FACTS.value;
    notice.textContent = !f ? 'Choose a model to read its stored precision and checkpoint parts.' : f.already_quantized ? `Already quantized · ${f.quantization?.scheme || f.format}. Keep stored weights, or explicitly convert a new copy.` : 'Stored checkpoint precision below. An edited plan takes effect on the next load.';
    rows.forEach((r, i) => { const part = f?.composition?.find(p => p.key === GROUPS[i]); r.size.textContent = part ? `${bytes(part.bytes)} · ${count(part.params)}` : 'Not reported'; r.format.textContent = storedFormat(part); });
    basis.textContent = f ? (f.composition_basis || 'Checkpoint metadata') : '';
  }));
  const exportBtn = idFor('Quantize Loaded Model (and Push if checked)', 'button');
  const qscheme = idFor('Quantization Scheme');
  const save = h('button', { class: 'b', 'data-tipmd': 'Export the currently loaded model with its existing quantization. The per-part plan is applied on load; load it before exporting. Files use safetensors.' }, 'Save as loaded…');
  save.onclick = () => openDialog('p7-export', { title: 'Save loaded checkpoint', build(body, cs, dlg) {
    dlg.classList.add('fit'); dlg.style.setProperty('--dw', '48rem');
    const choice = (prop(qscheme, 'choices') || []).find(c => /as loaded/i.test(Array.isArray(c) ? c[1] : c));
    set(qscheme, Array.isArray(choice) ? choice[1] : choice, { user: true });
    body.append(h('div', { class: 'p7-grid' }, ['Push Quantized Model to Hub', 'Target Hub Repo ID', 'Private Repository'].map(t => legacyField(idFor(t), cs))), legacyField(exportBtn, cs), legacyField(idFor('Quantization Status'), cs));
  } });
  const conversions = h('button', { class: 'b quiet' }, 'Convert precision…');
  conversions.onclick = () => {
    const open = () => openDialog('p7-convert', { title: 'Convert a new checkpoint copy', build(body, cs, dlg) {
      dlg.style.setProperty('--dw', '65rem');
      body.append(h('div', { class: 'p7-notice' }, FACTS.value?.quantize_notice || 'Conversion changes precision. Original checkpoint files are retained.'));
      const section = S.schema.modules.find(m => m.key === 'bistro').sections.find(s => s.title === 'Quantize');
      const pager = h('div', { class: 'nx-pager' }); dlg.querySelector('.nx-dlg-h').insertBefore(pager, dlg.querySelector('.nx-dlg-h').lastChild);
      pagedBody(body, section.pages, cs, pager, { cols: 'c3', key: 'p7-convert' });
    } });
    if (FACTS.value?.already_quantized) confirmAction(conversions, open); else open();
  };
  host.append(notice, top, h('div', { class: 'p7-content' }, tbl), basis, h('div', { class: 'p7-row' }, save, conversions));
}

export function modelDialog(body, sc, dlg) {
  dlg.style.setProperty('--dw', '72rem'); dlg.classList.add('p7-model-dialog');
  const precision = h('div', { class: 'p7-fill' }), execution = h('div', { class: 'p7-fill', hidden: true });
  precisionPanel(precision, sc, { dialog: true });
  const pages = S.schema.globals.dialogs['nx-model-dialog'].pages;
  const ids = pages.flatMap(p => p.items).filter(id => !qpIds().includes(id) && ![idFor('Use this plan instead of On-Load Quantization'), idFor('Activations (all quantized Linears)')].includes(id) && !/Inspect checkpoint|^\s*<div class="nx-dialog-title/.test(String(get(id))) && type(id) !== 'dataframe');
  const pager = h('div', { class: 'nx-pager' });
  execution.append(pager); pagedBody(execution, [{ title: '', items: ids }], sc, pager, { cols: 'c3', key: 'p7-execution' });
  const tabs = h('div', { class: 'nx-pager p7-model-tabs' });
  for (const [title, node] of [['Mixed precision', precision], ['Execution', execution]]) {
    const b = h('button', { 'aria-pressed': node === precision ? 'true' : 'false', onclick: () => { precision.hidden = node !== precision; execution.hidden = node !== execution; tabs.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b))); } }, title); tabs.append(b);
  }
  body.append(tabs, precision, execution);
}
