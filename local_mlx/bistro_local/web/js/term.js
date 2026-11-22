// The terminal drawer: what the app is doing, at four depths. Runs (each run's events, as the trainer reports them) ·
// Process (that run's raw output: the trainer's prints, pip on a remote machine) · Agents (who may operate the app
// through the operator API, and everything they ran) · Shell (a real login shell for sign-ins: RunPod, Colab).
// Opened with ⌃` or the ⌁ button beside the tabs; its height, view and open state are kept per window.
import { h, api, store, esc } from './core.js';
import { toast } from './ui.js';
import { topic, effect } from './rx.js';

const LIVE = /queued|start|running|load|data|train|stopping|provisioning|uploading|setup/;
const T = { el: null, view: store('term.view') || 'activity', open: false, job: null, jobs: [], timers: {}, sh: null,
            hist: store('term.hist') || [], hi: -1 };

// ── a small ANSI screen: \r, \b, colours, erase-in-line, cursor up/down/left/right/column ───────────────────────
const COL = ['#5c5c63', '#ff6b5e', '#3fd07f', '#f0a848', '#6aa9ff', '#b39df1', '#3ecfe0', '#e9e6dd'];
const BRIGHT = ['#8a8a92', '#ff8f84', '#7be6a6', '#ffc46e', '#92c0ff', '#cdbcff', '#7fe3ef', '#ffffff'];
export class Screen {
  constructor(box, max = 3000) { this.box = box; this.max = max; this.reset(); }
  reset() { this.lines = [[]]; this.y = 0; this.x = 0; this.st = ''; this.pend = ''; this.box.textContent = ''; this.nodes = []; this.dirty = new Set([0]); }
  sgr(params) {
    const p = params.length ? params.split(';').map(Number) : [0];
    let fg = /color:([^;]+)/.exec(this.st)?.[1] || '', b = /font-weight/.test(this.st), dim = /opacity/.test(this.st);
    for (let i = 0; i < p.length; i++) {
      const n = p[i];
      if (n === 0) { fg = ''; b = false; dim = false; }
      else if (n === 1) b = true;
      else if (n === 2) dim = true;
      else if (n === 22) { b = false; dim = false; }
      else if (n >= 30 && n <= 37) fg = COL[n - 30];
      else if (n >= 90 && n <= 97) fg = BRIGHT[n - 90];
      else if (n === 39) fg = '';
      else if (n === 38 && p[i + 1] === 5) { const c = p[i + 2]; fg = c < 8 ? COL[c] : c < 16 ? BRIGHT[c - 8] : ''; i += 2; }
      else if (n === 38 && p[i + 1] === 2) { fg = `rgb(${p[i + 2]},${p[i + 3]},${p[i + 4]})`; i += 4; }
    }
    this.st = (fg ? `color:${fg};` : '') + (b ? 'font-weight:700;' : '') + (dim ? 'opacity:.7;' : '');
  }
  line(y) { while (this.lines.length <= y) this.lines.push([]); this.dirty.add(y); return this.lines[y]; }
  write(text) {
    const s = this.pend + text; this.pend = '';
    for (let i = 0; i < s.length; i++) {
      const c = s[i];
      if (c === '\x1b') {
        const rest = s.slice(i);
        let m = /^\x1b\[([?>=]?)([\d;]*)([A-Za-z@`])/.exec(rest);
        if (m) { this.csi(m[1], m[2], m[3]); i += m[0].length - 1; continue; }
        m = /^\x1b\][^\x07\x1b]*(\x07|\x1b\\)/.exec(rest);
        if (m) { i += m[0].length - 1; continue; }
        if (/^\x1b[()][\dAB]/.test(rest)) { i += 2; continue; }
        if (rest.length < 24 && /^\x1b(\[[?>=]?[\d;]*|\][^\x07]*|[()]?)$/.test(rest)) { this.pend = rest; break; }
        i += 1; continue;
      }
      if (c === '\r') { this.x = 0; continue; }
      if (c === '\n') { this.y++; this.x = 0; this.line(this.y); continue; }
      if (c === '\b') { this.x = Math.max(0, this.x - 1); continue; }
      if (c === '\t') { const n = 8 - (this.x % 8); for (let k = 0; k < n; k++) this.put(' '); continue; }
      if (c < ' ' && c !== '\x1b') continue;
      this.put(c);
    }
    this.trim(); this.paint();
  }
  put(c) { const L = this.line(this.y); while (L.length < this.x) L.push([' ', '']); L[this.x] = [c, this.st]; this.x++; }
  csi(q, a, f) {
    const n = Math.max(1, parseInt(a || '1', 10) || 1);
    if (q) return;   // private modes (bracketed paste, cursor visibility)
    if (f === 'm') return this.sgr(a);
    if (f === 'K') { const L = this.line(this.y); if (a === '2') L.length = 0; else if (a === '1') for (let k = 0; k <= this.x && k < L.length; k++) L[k] = [' ', '']; else L.length = Math.min(L.length, this.x); return; }
    if (f === 'A') { this.y = Math.max(0, this.y - n); this.line(this.y); return; }
    if (f === 'B') { this.y += n; this.line(this.y); return; }
    if (f === 'C') { this.x += n; return; }
    if (f === 'D') { this.x = Math.max(0, this.x - n); return; }
    if (f === 'G') { this.x = n - 1; return; }
    if (f === 'J' && (a === '2' || a === '3')) { this.reset(); return; }
    if (f === 'J') { this.lines.length = this.y + 1; this.line(this.y).length = Math.min(this.line(this.y).length, this.x); return; }
    if (f === 'H' || f === 'f') { const [r] = (a || '1;1').split(';').map(Number); const top = Math.max(0, this.lines.length - 40); this.y = top + (r || 1) - 1; this.x = ((a || '').split(';')[1] || 1) - 1; this.line(this.y); }
  }
  trim() {
    const over = this.lines.length - this.max;
    if (over > 0) {
      this.lines.splice(0, over); this.y -= over;
      for (let k = 0; k < over && this.nodes.length; k++) this.nodes.shift()?.remove();
      this.dirty = new Set([...this.dirty].map(y => y - over).filter(y => y >= 0));
    }
  }
  paint() {
    const stick = this.box.scrollTop + this.box.clientHeight >= this.box.scrollHeight - 24;
    for (const y of [...this.dirty].sort((p, q) => p - q)) {
      while (this.nodes.length <= y) { const d = h('div', { class: 'tm-l' }); this.box.append(d); this.nodes.push(d); }
      const L = this.lines[y] || [];
      let html = '', cur = null, run = '';
      for (const [c, st] of L) { if (st !== cur) { if (run) html += cur ? `<span style="${cur}">${esc(run)}</span>` : esc(run); run = ''; cur = st; } run += c; }
      if (run) html += cur ? `<span style="${cur}">${esc(run)}</span>` : esc(run);
      this.nodes[y].innerHTML = html || '&#8203;';
    }
    while (this.nodes.length > this.lines.length) this.nodes.pop().remove();
    this.dirty.clear();
    if (stick) this.box.scrollTop = this.box.scrollHeight;
  }
}

// ── the drawer ────────────────────────────────────────────────────────────────────────────────────────────────
const VIEWS = [['activity', 'Activity', 'What the app is doing now: downloads, loads, quantization, generation, tool calls, warnings and errors'],
               ['runs', 'Runs', 'Each run’s events: phases, metrics, logs, outputs'],
               ['process', 'Process', 'The run’s raw output, as its process printed it'],
               ['agents', 'Agents', 'What outside agents may do through the operator API, and what they ran'],
               ['shell', 'Shell', 'A login shell for sign-ins (RunPod, Colab) and checks']];

export function mountTerm() {
  if (T.el) return;
  const bodies = {}, tabs = {};
  const head = h('div', { class: 'tm-head' });
  const grip = h('div', { class: 'tm-grip', 'data-tip': 'Drag to resize' });
  const jobSel = h('select', { class: 'tm-job', 'aria-label': 'Run' });
  const close = h('button', { class: 'b sm ghost', 'aria-label': 'Close the terminal', 'data-tip': 'Close · ⌃`' }, '✕');
  for (const [k, label, tip] of VIEWS) {
    tabs[k] = h('button', { class: 'tm-tab', 'data-tip': tip, onclick: () => show(k) }, label);
    bodies[k] = h('div', { class: 'tm-body', hidden: true });
  }
  head.append(h('span', { class: 'tm-mark' }, '⌁'), ...Object.values(tabs), h('span', { class: 'tm-gap' }), jobSel, close);
  T.el = h('section', { id: 'term', class: 'tm', role: 'region', 'aria-label': 'Terminal', hidden: true }, grip, head, ...Object.values(bodies));
  T.el.style.setProperty('--tm-h', (store('term.h') || 300) + 'px');
  document.body.append(T.el);
  T.bodies = bodies; T.tabs = tabs; T.jobSel = jobSel;
  close.onclick = () => toggle(false);
  jobSel.onchange = () => { T.job = jobSel.value; T.screens = {}; draw(); };
  grip.onpointerdown = e => {
    const y0 = e.clientY, h0 = T.el.offsetHeight;
    const mv = ev => { const v = Math.max(140, Math.min(window.innerHeight - 120, h0 + y0 - ev.clientY)); T.el.style.setProperty('--tm-h', v + 'px'); store('term.h', v); };
    const up = () => { removeEventListener('pointermove', mv); removeEventListener('pointerup', up); };
    addEventListener('pointermove', mv); addEventListener('pointerup', up);
  };
  document.addEventListener('keydown', e => { if (e.ctrlKey && e.key === '`') { e.preventDefault(); toggle(); } });
  // a masthead icon beside Keys and the gear (owner, 2026-11-14), not a tab: the module row is for modules
  const glyph = h('span', { class: 'nx-ico-g' });
  glyph.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="2.5" y="4" width="19" height="16" rx="2"/><path d="m6.5 9.5 3.5 2.5-3.5 2.5M12 15.5h5"/></svg>';
  const btn = h('button', { type: 'button', class: 'nx-ico nx-term-btn', 'data-tip': 'Terminal: activity, runs, raw output, agents, a shell · ⌃`', 'aria-label': 'Terminal', onclick: () => toggle() },
    glyph, h('span', { class: 'nx-ico-t' }, 'Terminal'));
  // The sign-in icons are redrawn by morphing (controls.js patchHTML), which would turn a button placed among them
  // into its neighbour, so the terminal gets its own one-icon row beside them.
  const slot = document.getElementById('nx-icon-slot');
  if (slot) {
    const line = h('div', { class: 'nx-icon-line' });
    slot.replaceWith(line);
    line.append(slot, h('div', { class: 'nx-ico-row nx-ico-extra' }, btn));
  } else document.getElementById('tabs')?.append(btn);
  if (store('term.open')) toggle(true);
}

export function toggle(on = !T.open) {
  T.open = on; store('term.open', on);
  T.el.hidden = !on;
  document.body.classList.toggle('tm-on', on);
  if (on) {
    show(T.view);
    T.stopRuns ||= effect(() => {
      const rows = topic('run_status').value;
      if (!Array.isArray(rows)) return;
      clearTimeout(T.timers.jobs);
      T.pushed = true;
      const selected = T.view === 'process' ? 'stdout' : 'events';
      const signature = JSON.stringify(T.jobs.map(j => [j.id, j.name, j.state]));
      const previous = T.jobs.find(j => j.id === T.job);
      T.jobs = rows;
      if (JSON.stringify(rows.map(j => [j.id, j.name, j.state])) !== signature || !T.job) updateJobMenu();
      const current = rows.find(j => j.id === T.job);
      if (['runs', 'process'].includes(T.view) &&
          (!previous || !current || previous.id !== current.id || previous.state !== current.state ||
           String(previous[selected]) !== String(current[selected]))) draw();
    });
    if (!T.pushed) T.timers.jobs = setTimeout(refreshJobs, 750);
  } else {
    T.stopRuns?.(); T.stopRuns = null;
    Object.values(T.timers).forEach(clearTimeout);
  }
}
export const openTerm = view => { toggle(true); if (view) show(view); };

function show(k) {
  T.view = k; store('term.view', k);
  for (const [v] of VIEWS) { T.bodies[v].hidden = v !== k; T.tabs[v].classList.toggle('on', v === k); }
  T.jobSel.hidden = !(k === 'runs' || k === 'process');
  draw();
}

async function refreshJobs() {
  try {
    const result = await api('/api/train/jobs?limit=60');
    if (T.pushed || !T.open) return;
    T.jobs = (result.jobs || []).filter(j => (j.kind || 'train') !== 'eval').slice(0, 30);
  } catch { if (T.pushed || !T.open) return; T.jobs = []; }
  updateJobMenu();
  draw();
}

function updateJobMenu() {
  const live = T.jobs.find(j => LIVE.test(j.state || ''));
  if (!T.job || !T.jobs.some(j => j.id === T.job)) T.job = (live || T.jobs[0])?.id || null;
  T.jobSel.textContent = '';
  for (const j of T.jobs) T.jobSel.append(h('option', { value: j.id, selected: j.id === T.job }, `${j.name || j.id} · ${j.state || ''}`));
  if (!T.jobs.length) T.jobSel.append(h('option', { value: '' }, 'no runs yet'));
}

function draw() {
  clearTimeout(T.timers.poll);
  if (!T.open) return;
  if (T.view === 'activity') activityView();
  else if (T.view === 'runs' || T.view === 'process') followRun(T.view);
  else if (T.view === 'agents') agentsView();
  else shellView();
}

// Activity (2026-11-19): the backend's `activity` topic as a live log. Lines are appended, never redrawn; the view
// follows the newest line only while it is scrolled to the bottom; the filter matches kind or text.
const ACT = { box: null, list: null, seen: new Set(), stop: null, filter: '' };
const ACT_KIND = { error: 'err', warning: 'warn', download: 'dl', load: 'load', quantize: 'q', generate: 'gen', tool: 'tool', unload: 'load' };
const MB = v => (v / 1048576 >= 1024 ? (v / 1073741824).toFixed(2) + ' GB' : (v / 1048576).toFixed(v < 1048576 * 10 ? 1 : 0) + ' MB');
function actDetail(e) {
  const out = [];
  const pair = (c, t, unit) => (unit === 'bytes' ? `${MB(c)} / ${MB(t)}` : `${c} / ${t}${unit && unit !== 'steps' ? ' ' + unit : ''}`);
  if (e.file && e.file_total) out.push(`${e.file} ${pair(e.file_completed || 0, e.file_total, 'bytes')}`);
  if (e.total) out.push(pair(e.completed || 0, e.total, e.unit) + ` · ${Math.round(100 * (e.completed || 0) / e.total)} %`);
  if (e.backend) out.push(String(e.backend));
  for (const k of ['tokens', 'tps', 'seconds', 'path', 'error', 'action'])
    if (e[k] != null && typeof e[k] !== 'object') out.push(k === 'tps' ? `${NUM(e[k])} tok/s` : k === 'seconds' ? `${NUM(e[k])} s` : String(e[k]));
  return out.join(' · ');
}
// a progress event updates the line of the same task instead of adding one
const actKey = e => [e.kind, e.job || '', e.file || '', e.model || ''].join('|');
function actLine(e) {
  const kind = String(e.kind || 'event'), lvl = e.level === 'error' || kind === 'error' ? 'err' : ACT_KIND[kind] || '';
  const extra = actDetail(e);
  const row = h('div', { class: 'ta-r ' + lvl, 'data-k': kind, 'data-key': actKey(e) },
    h('span', { class: 'ta-t' }, TS(e.time ?? e.t)), h('span', { class: 'ta-k' }, kind),
    h('span', { class: 'ta-x' }, String(e.text || ''), extra ? h('span', { class: 'ta-e' }, ' · ' + extra) : null));
  if (e.model) row.dataset.tip = String(e.model);
  if (e.trace || e.tail) row.append(h('pre', { class: 'ta-tr' }, String(e.trace || (e.tail || []).join('\n'))));
  return row;
}
function actMatch(row) { const q = ACT.filter; return !q || row.textContent.toLowerCase().includes(q); }
function activityView() {
  const body = T.bodies.activity;
  if (!ACT.box) {
    const filter = h('input', { class: 'in sm ta-f', placeholder: 'Filter', 'aria-label': 'Filter activity' });
    ACT.list = h('div', { class: 'ta-l', role: 'log', 'aria-live': 'polite' });
    ACT.box = h('div', { class: 'ta' }, h('div', { class: 'ta-h' }, filter), ACT.list);
    filter.oninput = () => { ACT.filter = filter.value.trim().toLowerCase(); for (const r of ACT.list.children) r.hidden = !actMatch(r); };
  }
  if (!body.contains(ACT.box)) body.replaceChildren(ACT.box);
  if (ACT.stop) return;
  ACT.stop = effect(() => {
    let ev = topic('activity').value;
    if (!ev) return;
    if (!Array.isArray(ev)) ev = [ev];
    const L = ACT.list, atEnd = L.scrollHeight - L.scrollTop - L.clientHeight < 24;
    for (const e of ev) {
      const id = e.id ?? `${e.time}|${e.kind}|${e.text}`;
      if (ACT.seen.has(id)) continue;
      ACT.seen.add(id);
      const r = actLine(e); r.hidden = !actMatch(r);
      const last = L.lastElementChild;
      if (last && last.dataset.key === r.dataset.key && (e.total || e.file_total)) last.replaceWith(r); else L.append(r);
    }
    while (L.children.length > 800) L.firstChild.remove();
    if (!L.children.length) L.append(h('div', { class: 'ta-r' }, h('span', { class: 'ta-x' }, 'Nothing yet. Loads, downloads, generations and tool calls appear here as they happen.')));
    if (atEnd) L.scrollTop = L.scrollHeight;
  });
}

// Runs: the job's events, one line each
const TS = t => new Date((t || 0) * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
const NUM = v => typeof v === 'number' ? (Math.abs(v) >= 1000 || Number.isInteger(v) ? String(v) : v.toPrecision(4)) : String(v);
function evLine(e) {
  const t = `\x1b[90m${TS(e.t)}\x1b[0m `;
  if (e.kind === 'metric') return t + '\x1b[36mstep ' + (e.step ?? '') + '\x1b[0m ' + Object.entries(e).filter(([k]) => !['kind', 't', 'step', 'max_steps'].includes(k)).map(([k, v]) => `${k} ${NUM(v)}`).join(' · ');
  if (e.kind === 'phase') return t + '\x1b[33m▸ ' + e.text + '\x1b[0m';
  if (e.kind === 'error') return t + '\x1b[31m✕ ' + e.text + '\x1b[0m' + (e.tail ? '\n' + e.tail.join('\n') : '');
  if (e.kind === 'done' || e.kind === 'stopped') return t + '\x1b[32m■ ' + e.kind + (e.text ? ' · ' + e.text : '') + '\x1b[0m';
  if (e.kind === 'checkpoint') return t + '\x1b[33m◆ checkpoint · step ' + e.step + (e.optimizer ? ' · optimizer state' : ' · weights only') + '\x1b[0m ' + e.path;
  if (e.kind === 'artifact') return t + '\x1b[32m⇣ ' + (e.role || 'output') + ' ' + e.path + '\x1b[0m';
  if (e.kind === 'log') return t + e.text;
  return t + `${e.kind} ` + JSON.stringify(Object.fromEntries(Object.entries(e).filter(([k]) => !['kind', 't'].includes(k))));
}
function screen(k) {
  T.screens = T.screens || {};
  const key = k + ':' + T.job;
  if (!T.screens[key]) {
    T.bodies[k].textContent = '';
    const box = h('div', { class: 'tm-out' });
    T.bodies[k].append(box);
    T.screens = { [key]: { sc: new Screen(box), off: 0 } };
  }
  return T.screens[key];
}
async function followRun(view) {
  const job = T.job;
  if (!job) {
    T.bodies[view].textContent = view === 'runs'
      ? 'No runs yet. Runs started in the ATELIER, by the CLI or by an agent appear here.' : 'No runs yet.';
    return;
  }
  const s = screen(view);
  if (s.reading) { s.again = true; return; }
  const events = view === 'runs';
  const endpoint = events ? 'job' : 'log';
  s.reading = true;
  try {
    do {
      s.again = false;
      const r = await api(`/api/train/${endpoint}?id=${encodeURIComponent(job)}&since=${s.off}`);
      if (!T.open || T.view !== view || T.job !== job || T.screens[view + ':' + job] !== s) return;
      const offset = s.off;
      s.off = r.offset;
      if (events) {
        if (offset === 0 && r.spec && !s.header) {
          s.header = true;
          s.sc.write(`\x1b[90m${r.spec.method} · ${r.spec.model} · ${r.spec.data} → ${r.spec.target_label || r.spec.target}\x1b[0m\n`);
        }
        if (r.events.length) s.sc.write(r.events.map(evLine).join('\n') + '\n');
        if (T.pushed && r.events.length >= 4000 && r.offset > offset) s.again = true;
      } else if (r.data) s.sc.write(r.data.replace(/\r?\n/g, '\n'));
      const st = (events ? r.status : T.jobs.find(j => j.id === job))?.state || '';
      if (!T.pushed && (LIVE.test(st) || (!events && r.data))) {
        T.timers.poll = setTimeout(draw, events ? 1200 : 1500);
      }
    } while (s.again);
  } catch (e) {
    s.sc.write(`\x1b[31m${e.message}\x1b[0m\n`);
  } finally { s.reading = false; }
}

// Agents: privilege level, folders, caps, how to connect, and the record of every run
const LEVEL_TIP = { off: 'Nothing answers', observe: 'Read methods, targets, datasets, runs, recipes; check settings',
  operate: 'Also start and stop local runs, write recipes and datasets, set the ATELIER’s settings',
  spend: 'Also paid remote machines, within the caps below', admin: 'Also Hub uploads and deleting runs and recipes' };
async function agentsView() {
  const B = T.bodies.agents;
  let c;
  try { c = await api('/api/ops/config', {}); } catch (e) { B.textContent = e.message; return; }
  const set = async patch => { try { c = await api('/api/ops/config', { set: patch }); paint(); } catch (e) { toast({ kind: 'err', text: e.message }); } };
  const paint = () => {
    B.textContent = '';
    const lv = h('div', { class: 'tm-levels', role: 'radiogroup', 'aria-label': 'Agent privilege' },
      ...c.levels.map(l => h('button', { class: 'tm-lv' + (l === c.level ? ' on' : ''), role: 'radio', 'aria-checked': String(l === c.level), 'data-tip': LEVEL_TIP[l], onclick: () => set({ level: l }) }, l)));
    const cap = (k, label, step) => h('label', { class: 'tm-cap' }, label, h('input', { type: 'number', value: c[k], step, min: 0, onchange: e => set({ [k]: +e.target.value }) }));
    const folders = h('div', { class: 'tm-folders' },
      ...c.folders.map((f, i) => h('div', { class: 'tm-frow' }, h('code', null, (i ? `/work${i + 1}` : '/work') + ' = ' + f.path),
        h('label', null, h('input', { type: 'checkbox', checked: f.write, onchange: e => set({ folders: c.folders.map((g, j) => j === i ? { ...g, write: e.target.checked } : g) }) }), ' writable'),
        h('button', { class: 'b sm ghost', onclick: () => set({ folders: c.folders.filter((_, j) => j !== i) }) }, 'Remove'))),
      h('div', { class: 'tm-frow' }, (() => { const inp = h('input', { class: 'tm-in', placeholder: '/path/to/folder an agent may use', 'aria-label': 'Folder' });
        return [inp, h('button', { class: 'b sm', onclick: () => inp.value.trim() && set({ folders: [...c.folders, { path: inp.value.trim(), write: false }] }) }, 'Add folder')]; })()));
    const mcp = JSON.stringify({ mcpServers: { 'slm-bistro': c.mcp } }, null, 1);
    const copy = (t, m) => navigator.clipboard?.writeText(t).then(() => toast({ kind: 'ok', text: m }));
    const log = h('div', { class: 'tm-log' }, ...(c.log || []).map(r => h('details', { class: 'tm-run' + (r.ok ? '' : ' bad') },
      h('summary', null, h('span', { class: 'tm-t' }, TS(r.t)), ` ${r.client} · ${r.level} · `, (r.calls || []).join(', ') || 'no calls', r.ok ? '' : ' · ' + String(r.error || '').split('\n').pop().slice(0, 140)),
      h('pre', null, r.code), r.output ? h('pre', { class: 'tm-o' }, r.output) : null)));
    B.append(
      h('div', { class: 'tm-agrid' },
        h('div', null, h('div', { class: 'tm-h' }, 'Privilege'), lv, h('div', { class: 'tm-note' }, LEVEL_TIP[c.level]),
          h('div', { class: 'tm-row' }, cap('max_hours', 'Hours per remote run', 0.5), cap('max_usd', 'Dollars per remote run', 0.5), cap('max_seconds', 'Seconds per call', 10)),
          h('div', { class: 'tm-h' }, 'Folders'), h('div', { class: 'tm-note' }, 'Mounted for agents beside /datasets, /artifacts and /jobs; read-only unless marked writable.'), folders),
        h('div', null, h('div', { class: 'tm-h' }, 'Connect an agent'),
          h('div', { class: 'tm-note' }, 'Agents send Python that runs in a Monty sandbox (no network, no shell); only the bistro module reaches the app. An agent that also has its own shell on this computer is outside any app’s control: give it only this tool.'),
          h('div', { class: 'tm-row' },
            h('button', { class: 'b sm', onclick: () => copy(mcp, 'MCP server config copied') }, 'Copy MCP config'),
            h('button', { class: 'b sm ghost', onclick: async () => { const r = await api('/api/ops/config', { reveal: true }); copy(r.token, 'Operator token copied'); } }, 'Copy token'),
            h('button', { class: 'b sm ghost', 'data-tip': 'Every agent holding the old token loses access', onclick: () => set({ new_token: true }) }, 'New token')),
          h('pre', { class: 'tm-o' }, 'python -m bistro_local.ops describe\npython -m bistro_local.ops run -c "import bistro; bistro.jobs(3)"'),
          h('div', { class: 'tm-h' }, 'What agents ran'), (c.log || []).length ? log : h('div', { class: 'tm-note' }, 'Nothing yet.'))));
  };
  paint();
}

// Shell: a real pty; the line is edited here, and a hidden-echo prompt (a password) masks the input
const SIGNIN = [['RunPod', 'python -m bistro_local.lean.signin runpod', 'Store a RunPod API key for runpodctl (typed hidden)'],
                ['Colab', 'python -m bistro_local.lean.signin colab', 'Sign in to Google Colab in the browser; shows your compute units'],
                ['Hugging Face', 'python -m bistro_local.lean.signin hf', 'Which Hugging Face account the terminal sees']];
function shellView() {
  const B = T.bodies.shell;
  if (T.sh && B.contains(T.sh.box)) return T.sh.input.focus();
  B.textContent = '';
  const box = h('div', { class: 'tm-out' });
  const input = h('input', { class: 'tm-in', spellcheck: 'false', autocomplete: 'off', 'aria-label': 'Shell input', placeholder: 'command' });
  const mask = h('span', { class: 'tm-mask', hidden: true }, 'hidden input');
  const bar = h('div', { class: 'tm-row' }, h('span', { class: 'tm-h' }, 'Sign in'),
    ...SIGNIN.map(([n, cmd, tip]) => h('button', { class: 'b sm ghost', 'data-tip': tip, onclick: () => send(cmd + '\n') }, n)),
    h('span', { class: 'tm-gap' }),
    h('button', { class: 'b sm ghost', 'data-tip': 'Refresh the remote machines the ATELIER offers', onclick: () => api('/api/train/targets?refresh=1').then(() => toast({ kind: 'ok', text: 'Remote machines refreshed' })) }, 'Refresh machines'),
    h('button', { class: 'b sm ghost', 'data-tip': 'Interrupt (⌃C)', onclick: () => api('/api/term/signal', { id: T.sh?.id, sig: 'int' }) }, '⌃C'),
    h('button', { class: 'b sm ghost', onclick: () => restart() }, 'New shell'));
  B.append(bar, box, h('div', { class: 'tm-inrow' }, h('span', { class: 'tm-ps' }, '›'), input, mask));
  const sc = new Screen(box, 4000);
  T.sh = { box, input, sc, id: null, off: 0, gen: 0 };
  const send = data => T.sh.id && api('/api/term/write', { id: T.sh.id, data }).catch(e => sc.write(`\x1b[31m${e.message}\x1b[0m\n`));
  input.onkeydown = e => {
    if (e.key === 'Enter') {
      const v = input.value; input.value = '';
      if (input.type !== 'password' && v.trim()) { T.hist = [...T.hist.filter(x => x !== v), v].slice(-200); store('term.hist', T.hist); }
      T.hi = -1; send(v + '\n');
    } else if (e.key === 'ArrowUp' && input.type !== 'password') { e.preventDefault(); T.hi = Math.min(T.hist.length - 1, T.hi + 1); input.value = T.hist[T.hist.length - 1 - T.hi] || ''; }
    else if (e.key === 'ArrowDown' && input.type !== 'password') { e.preventDefault(); T.hi = Math.max(-1, T.hi - 1); input.value = T.hi < 0 ? '' : T.hist[T.hist.length - 1 - T.hi]; }
    else if (e.ctrlKey && e.key === 'c' && !input.selectionEnd) { e.preventDefault(); api('/api/term/signal', { id: T.sh.id, sig: 'int' }); }
    else if (e.ctrlKey && e.key === 'd') { e.preventDefault(); send('\x04'); }
    else if (e.ctrlKey && e.key === 'l') { e.preventDefault(); sc.reset(); }
  };
  const restart = async () => {
    if (T.sh.id) api('/api/term/close', { id: T.sh.id }).catch(() => {});
    sc.reset(); T.sh.off = 0; const gen = ++T.sh.gen;
    try {
      const cols = Math.max(40, Math.floor(box.clientWidth / 7.4)), rows = Math.max(8, Math.floor(box.clientHeight / 16));
      T.sh.id = (await api('/api/term/open', { cols, rows })).id; store('term.sid', T.sh.id);
    } catch (e) { sc.write(`\x1b[31m${e.message}\x1b[0m\n`); return; }
    pump(gen);
  };
  const pump = async gen => {
    while (gen === T.sh.gen && T.sh.id) {
      let r;
      try { r = await api(`/api/term/read?id=${T.sh.id}&since=${T.sh.off}&wait=15`); }
      catch (e) { sc.write(`\x1b[31m${e.message}\x1b[0m\n`); T.sh.id = null; return; }
      if (gen !== T.sh.gen) return;
      if (r.lost) sc.write('\x1b[90m… earlier output dropped\x1b[0m\n');
      if (r.data) sc.write(r.data);
      T.sh.off = r.offset;
      const hide = r.alive && !r.echo;
      if ((input.type === 'password') !== hide) { input.type = hide ? 'password' : 'text'; mask.hidden = !hide; input.placeholder = hide ? 'typed hidden' : 'command'; }
      if (!r.alive) { sc.write(`\n\x1b[90m[${r.gone ? 'the shell was closed (the app restarted)' : 'the shell ended' + (r.code != null ? ' · code ' + r.code : '')} · New shell starts another]\x1b[0m\n`); T.sh.id = null; return; }
    }
  };
  // reattach to this window's shell after a reload, if it is still there
  const sid = store('term.sid');
  (async () => {
    if (sid) {
      try { const r = await api(`/api/term/read?id=${sid}&since=0&wait=0`); if (r.alive) { T.sh.id = sid; pump(T.sh.gen); input.focus(); return; } } catch {}
    }
    restart(); input.focus();
  })();
}
