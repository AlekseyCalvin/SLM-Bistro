// OR-B · live OpenRouter proxy progress in the BISTRO chat. State arrives through the shared topic relay.
import { api, h } from './core.js';
import { effect, topic } from './rx.js';

const STATE = {
  running: 'Running', paused: 'Paused', awaiting_approval: 'Waiting for approval',
  done: 'Finished', stopped: 'Stopped', error: 'Error',
};

function style() {
  if (document.getElementById('proxy-agent-style')) return;
  document.head.append(h('style', { id: 'proxy-agent-style' }, `
    #nx-proxy-agent { margin:0 0 .75rem; padding:.75rem .9rem; border:1px solid var(--nx-line2); border-left:3px solid var(--nx-gilt); background:var(--nx-panel2,#1b1c1f); color:var(--nx-ink); font:1rem var(--nx-text); }
    #nx-proxy-agent[hidden] { display:none; }
    #nx-proxy-agent .pa-head { display:flex; flex-wrap:wrap; align-items:baseline; gap:.45rem .75rem; }
    #nx-proxy-agent .pa-title { font:1.15rem var(--nx-bars); color:var(--nx-gilt); }
    #nx-proxy-agent .pa-state { color:var(--nx-ink-soft); }
    #nx-proxy-agent .pa-course { color:var(--nx-ink-soft); }
    #nx-proxy-agent .pa-activity { margin:.4rem 0; }
    #nx-proxy-agent .pa-action { border-top:1px solid var(--nx-line); padding-top:.55rem; margin-top:.55rem; }
    #nx-proxy-agent .pa-action strong { font:1.05rem var(--nx-bars); }
    #nx-proxy-agent .pa-objective, #nx-proxy-agent .pa-measures { color:var(--nx-ink-soft); white-space:pre-wrap; }
    #nx-proxy-agent .pa-details { margin-top:.55rem; }
    #nx-proxy-agent .pa-details summary { cursor:pointer; color:var(--nx-ink-soft); }
    #nx-proxy-agent .pa-details dl { display:grid; grid-template-columns:minmax(8rem, .8fr) minmax(0, 1.2fr); gap:.3rem .6rem; margin:.45rem 0 0; }
    #nx-proxy-agent .pa-details dt { color:var(--nx-ink-soft); overflow-wrap:anywhere; }
    #nx-proxy-agent .pa-details dd { margin:0; overflow-wrap:anywhere; white-space:pre-wrap; }
    #nx-proxy-agent .pa-row { display:flex; flex-wrap:wrap; gap:.45rem; align-items:center; margin-top:.55rem; }
    #nx-proxy-agent .pa-output { white-space:pre-wrap; overflow-wrap:anywhere; max-height:11rem; overflow:auto; margin:.6rem 0 0; padding:.55rem; background:var(--nx-void,#121315); border:1px solid var(--nx-line); }
    #nx-proxy-agent .pa-readings { display:flex; flex-wrap:wrap; gap:.4rem .75rem; margin-top:.55rem; }
    #nx-proxy-agent .pa-reading { color:var(--nx-ink-soft); }
    #nx-proxy-agent .pa-reading b { color:var(--nx-ink); font-weight:600; }
    #nx-proxy-agent .pa-jobs { display:flex; flex-wrap:wrap; gap:.35rem .6rem; margin-top:.55rem; color:var(--nx-ink-soft); }
    #nx-proxy-agent .pa-job { overflow-wrap:anywhere; }
    #nx-proxy-agent .pa-steps { margin-top:.55rem; color:var(--nx-ink-soft); }
    #nx-proxy-agent .pa-stop { display:flex; align-items:center; gap:.35rem; color:var(--nx-ink-soft); }
    #nx-proxy-agent .pa-stop input { width:auto; }
  `));
}

function summary(action) {
  const a = action?.action || {};
  if (a.type === 'op') {
    const spec = a.args?.spec || {};
    return [a.name, spec.method || spec.kind, spec.model, spec.target].filter(Boolean).join(' · ');
  }
  if (a.type === 'action') return a.callback ? `${a.callback} · page action ${a.action_id}` : `Page action ${a.action_id}`;
  if (a.type === 'request') return a.path;
  return 'Staged action';
}

function reading(value) {
  if (value === null || typeof value !== 'object') return String(value ?? '—');
  if (Array.isArray(value)) return `${value.length} values`;
  return Object.entries(value).filter(([, v]) => v === null || typeof v !== 'object')
    .slice(0, 6).map(([k, v]) => `${k}: ${String(v)}`).join(' · ') || 'Recorded';
}

function actionDetails(action) {
  const a = action?.action || {};
  const rows = [];
  const add = (label, value) => {
    if (value === null || value === undefined || value === '') return;
    rows.push([label, typeof value === 'object' ? reading(value) : String(value)]);
  };
  const flatten = (value, label, depth = 0) => {
    if (depth > 3 || rows.length > 40) return;
    if (value && typeof value === 'object' && !Array.isArray(value)) {
      for (const [key, item] of Object.entries(value)) flatten(item, label ? `${label} · ${key}` : key, depth + 1);
    } else if (Array.isArray(value) && value.some(item => item && typeof item === 'object')) {
      value.forEach((item, index) => flatten(item, `${label} ${index + 1}`, depth + 1));
    } else add(label, Array.isArray(value) ? value.join(', ') : value);
  };
  add('Kind', a.type);
  add('Operator', a.name);
  add('Callback', a.callback);
  add('Module', a.module);
  add('Route', a.path);
  add('Tool', a.name && a.type === 'tool' ? a.name : null);
  add('Tool source', a.source);
  if (a.inputs) {
    for (const [id, value] of Object.entries(a.inputs)) flatten(value, a.input_labels?.[id] || `Input ${id}`);
  }
  flatten(a.args, 'Arguments');
  flatten(a.body, 'Body');
  add('Approval hash', action.sha);
  return h('details', { class: 'pa-details' }, h('summary', null, 'Action details'),
    h('dl', null, ...rows.slice(0, 40).flatMap(([label, value]) => [h('dt', null, label), h('dd', null, value)])));
}

export function mountProxyProgress(chat, before = null) {
  style();
  const node = h('section', { id: 'nx-proxy-agent', hidden: true, 'aria-label': 'OpenRouter proxy agent', 'aria-live': 'polite' });
  if (before) chat.insertBefore(node, before); else chat.append(node);
  let current = null;
  const call = async (op, extra = {}) => {
    if (!current) return;
    try {
      const r = await api('/api/proxy-agent', { op, id: current.id, ...extra });
      if (r.session) current = r.session;
      draw(current);
    } catch (e) {
      // Keep progress independent of the frame's OpenRouter/ui.js import cycle.
      import('./ui.js').then(({ toast }) => toast({ kind: 'err', text: e.message })).catch(() => {});
    }
  };
  const draw = s => {
    current = s || null;
    node.hidden = !s;
    if (!s) { node.textContent = ''; return; }
    const pending = (s.actions || []).filter(a => a.state === 'pending');
    const action = pending[0] || (s.actions || []).at(-1);
    const live = ['running', 'paused', 'awaiting_approval'].includes(s.state);
    const stopJobs = h('label', { class: 'pa-stop' }, h('input', { type: 'checkbox' }), 'Stop its jobs too');
    const controls = h('div', { class: 'pa-row' },
      live && s.state === 'paused' ? h('button', { class: 'b sm open', onclick: () => call('resume') }, 'Resume') : null,
      live && s.state !== 'paused' ? h('button', { class: 'b sm ghost', onclick: () => call('pause') }, 'Pause') : null,
      pending.length ? h('button', { class: 'b sm open', onclick: () => call('approve', { action_id: pending[0].id }) }, 'Approve') : null,
      pending.length ? h('button', { class: 'b sm ghost', onclick: () => call('reject', { action_id: pending[0].id }) }, 'Reject') : null,
      live ? h('button', { class: 'b sm stop', onclick: () => call('stop', { stop_jobs: stopJobs.querySelector('input').checked }) }, 'Stop') : null,
      live ? stopJobs : null);
    const actionNode = action ? h('div', { class: 'pa-action' },
      h('strong', null, action.title), h('div', { class: 'pa-state' }, `${STATE[action.state] || action.state} · ${summary(action)}`),
      action.objective ? h('div', { class: 'pa-objective' }, action.objective) : null,
      action.measures?.length ? h('div', { class: 'pa-measures' }, `Measures: ${action.measures.join(', ')}`) : null,
      actionDetails(action),
      action.error ? h('div', { class: 'pa-objective' }, action.error) : null) : null;
    const readings = h('div', { class: 'pa-readings' }, ...(s.measurements || []).slice(-6).map(m =>
      h('span', { class: 'pa-reading' }, m.name + ' ', h('b', null, reading(m.value) + (m.unit ? ` ${m.unit}` : '')))));
    const jobs = h('div', { class: 'pa-jobs' }, ...(s.jobs || []).slice(-6).map(id =>
      h('span', { class: 'pa-job' }, `${s.job_kinds?.[id] === 'athanor' ? 'ATHANOR' : 'Job'} · ${id}`)));
    const steps = h('div', { class: 'pa-steps' }, s.required_steps?.length
      ? `Steps · ${Object.values(s.step_status || {}).filter(Boolean).length}/${s.required_steps.length}` : '');
    node.replaceChildren(...[
      h('div', { class: 'pa-head' },
        h('span', { class: 'pa-title' }, 'Proxy agent'), h('span', { class: 'pa-state' }, STATE[s.state] || s.state),
        h('span', { class: 'pa-course' }, s.course_title ? `Course · ${s.course_title}` : '')),
      h('div', { class: 'pa-activity' }, s.activity || ''), actionNode, steps, jobs, readings, controls,
      s.output ? h('pre', { class: 'pa-output' }, s.output) : null,
      s.error ? h('div', { class: 'pa-objective' }, s.error) : null,
    ].filter(Boolean));
  };
  const off = effect(() => { const value = topic('proxy_agent').value; if (value?.session) draw(value.session); });
  api('/api/proxy-agent', {}).then(r => { if (r.session) draw(r.session); }).catch(() => {});
  return () => { off(); node.remove(); };
}
