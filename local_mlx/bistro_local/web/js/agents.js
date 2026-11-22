// R8 · Person-controlled external agents + rebuilt BISTRO Agent Persona Editor (2026-11-19).
import { S, api, h, apply, set } from './core.js';
import { effect, topic } from './rx.js';
import { UI, toast } from './ui.js';
import { rpc } from './rpc.js';
import { pickPaths } from './native.js';
import { AGENT_MARKS } from './sigils.js';

let computeMount = null, refreshOpen = null, started = false;
export function registerComputePanel(mount) { computeMount = mount; refreshOpen?.(); }
const TIP = {
  off: 'Disconnect agents and reject their calls.',
  observe: 'Inspect controls, methods, models and results. Changing values or starting work requires Operate.',
  operate: 'Set parameters and run local inference, training, analysis and merging. Unclassified actions require Admin.',
  spend: 'Also use remote compute within your dollar and time caps.',
  admin: 'Also publish, delete and run unclassified page actions. Account and permission settings stay yours.',
};

function style() {
  if (document.getElementById('r8-style')) return;
  document.head.append(h('style', { id: 'r8-style' }, `
    #r8-icon { background:transparent; color:var(--nx-ink-soft); border:0; cursor:pointer; padding:.12rem .45rem; font:1rem var(--nx-bars); }
    #r8-icon svg { width:1.65rem; height:1.65rem; display:block; margin:0 auto .1rem; }
    #r8-icon.active { color:var(--nx-teal); }
    #r8-dialog { width:min(66rem,calc(100vw - 2rem)); max-width:calc(100vw - 2rem); max-height:calc(100dvh - 2rem); margin:auto; padding:0; color:var(--nx-ink); background:var(--nx-panel,#17181b); border:1px solid var(--nx-line2); font:1rem var(--nx-text); }
    #r8-dialog::backdrop { background:rgba(0,0,0,.6); }
    #r8-dialog .r8-head { display:flex; align-items:center; justify-content:space-between; gap:1rem; padding:.7rem 1rem; border-bottom:1px solid var(--nx-line2); }
    #r8-dialog .r8-head h2 { font:1.7rem var(--nx-bars); margin:0; }
    #r8-dialog .r8-body { display:grid; grid-template-columns:minmax(0,1.2fr) minmax(0,1fr); gap:1.1rem; padding:1rem; overflow:auto; max-height:calc(100dvh - 7rem); }
    #r8-dialog section { min-width:0; }
    #r8-dialog h3 { font:1.35rem var(--nx-bars); color:var(--nx-gilt); margin:.1rem 0 .7rem; }
    #r8-dialog label { display:flex; flex-direction:column; gap:.3rem; margin:.65rem 0; }
    #r8-dialog label>span { font:1.05rem var(--nx-bars); color:var(--nx-ink-soft); }
    #r8-dialog .in { min-width:0; width:100%; box-sizing:border-box; }
    #r8-dialog textarea { min-height:5rem; max-height:13rem; resize:vertical; }
    #r8-dialog .r8-row { display:flex; flex-wrap:wrap; gap:.5rem; align-items:center; }
    #r8-dialog .r8-caps { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:.6rem; }
    #r8-dialog .r8-caps label { min-width:0; }
    #r8-dialog .r8-status { border-top:1px solid var(--nx-line); margin-top:1rem; padding-top:.75rem; }
    #r8-dialog .r8-session { border-bottom:1px solid var(--nx-line); padding:.65rem 0; overflow-wrap:anywhere; }
    #r8-dialog .r8-session strong { font:1.1rem var(--nx-bars); }
    #r8-dialog .r8-session p { margin:.3rem 0; }
    #r8-dialog .r8-output { white-space:pre-wrap; max-height:10rem; overflow:auto; font:1rem var(--nx-text); margin:.6rem 0; }
    #r8-dialog .r8-error { color:var(--nx-rubric,#e56565); white-space:pre-wrap; }
    #r8-dialog .r8-check { flex-direction:row; align-items:center; }
    #r8-dialog .r8-check input { width:auto; }
    #r8-dialog .r8-activity { max-height:12rem; overflow:auto; margin-top:.6rem; }
    #r8-dialog .r8-muted { color:var(--nx-ink-soft); }
    #r8-dialog .r8-msg { min-height:1.4rem; }
    @media(max-width:48rem) { #r8-dialog .r8-body { grid-template-columns:1fr; } #r8-dialog .r8-caps { grid-template-columns:1fr; gap:0; } }
  `));
}

function outputText(raw) {
  const lines = [];
  for (const line of (raw || '').split('\n')) {
    let j;
    try { j = JSON.parse(line); } catch { if (line.trim()) lines.push(line); continue; }
    if(j===null||typeof j!=='object'){if(j!==null)lines.push(String(j));continue;}
    if (typeof j.result === 'string') lines.push(j.result);
    else if (j.type === 'error') lines.push(j.message || j.error?.message || 'Agent error');
    else if (j.type === 'item.completed' && j.item?.text) lines.push(j.item.text);
    else if (j.type === 'text' && j.part?.text) lines.push(j.part.text);
    else if (j.message?.content) {
      for (const item of j.message.content) {
        if (item.type === 'text') lines.push(item.text);
        else if (item.type === 'tool_use') lines.push('Calling ' + item.name);
      }
    }
  }
  return [...new Set(lines)].join('\n').slice(-12_000);
}

async function copy(text, message) {
  if (navigator.clipboard?.writeText) await navigator.clipboard.writeText(text);
  else {
    const ta = h('textarea', { style: { position:'fixed', opacity:'0' } }, text);
    document.body.append(ta); ta.select();
    const ok = document.execCommand('copy'); ta.remove();
    if (!ok) throw new Error('Clipboard is unavailable in this browser');
  }
  toast({ text: message });
}

export async function openAgents() {
  if (document.getElementById('r8-dialog')) return;
  style();
  const dialog = h('dialog', { id:'r8-dialog', 'aria-labelledby':'r8-title' });
  const body = h('div', { class:'r8-body' });
  const agentHost = h('section', { 'aria-label':'Agents' });
  const computeHost = h('section', { id:'r8-compute', 'aria-label':'Remote compute' });
  let offCompute = null, stopped = false, refreshTimer = null;
  const close = () => { dialog.close(); dialog.remove(); stopped = true; clearTimeout(refreshTimer); if(typeof offCompute==='function')offCompute(); else offCompute?.dispose?.(); offTopic(); refreshOpen = null; };
  dialog.append(h('div', { class:'r8-head' }, h('h2', { id:'r8-title' }, 'Agents & Compute'),
    h('button', { class:'b quiet', 'aria-label':'Close Agents & Compute', onclick:close }, 'Close')), body);
  body.append(agentHost, computeHost);
  dialog.addEventListener('cancel', e => { e.preventDefault(); close(); });
  document.body.append(dialog); dialog.showModal();
  let state;
  const err = h('div', { class:'r8-error r8-msg', role:'status' });
  const perform = async fn => { try { err.textContent=''; return await fn(); } catch(e) { err.textContent=e.message; return null; } };
  const label = (name, input, tip='') => h('label', { 'data-tip':tip || undefined }, h('span', null, name), input);
  const select = h('select', { class:'in', id:'r8-provider', 'aria-label':'Agent' });
  const model = h('input', { class:'in', id:'r8-model', placeholder:'Use the CLI default', 'aria-label':'Agent model' });
  const task = h('textarea', { class:'in', id:'r8-task', 'aria-label':'Agent task', placeholder:'What should the agent do in this kit?' });
  const permission = h('select', { class:'in', id:'r8-level', 'aria-label':'Agent permission' });
  const sessions = h('div', { id:'r8-sessions', 'aria-live':'polite' });
  const history = h('div', { class:'r8-activity', id:'r8-history' });
  const stopJobs = h('input', { type:'checkbox', id:'r8-stop-jobs' });
  const connect = h('button', { class:'b run', id:'r8-connect', onclick:() => perform(async () => {
    connect.disabled=true;
    try {
      const result = await api('/api/agent-link', { op:'connect', provider:select.value, model:model.value.trim(), task:task.value });
      if (result.connection) {
        connect.dataset.connection=JSON.stringify(result.connection);
        toast({ text:'Connection ready. Copy its MCP connection into your agent.' });
      }
      await refresh();
    } finally { connect.disabled=false; }
  }) }, 'Connect');
  const copyConnection = h('button', { class:'b open', id:'r8-copy', onclick:() => perform(async () => {
    const text = connect.dataset.connection || (await api('/api/agent-link', { op:'connection', provider:select.value })).text;
    await copy(text, 'MCP connection copied');
  }), 'data-tip':'Copies the configuration for this agent. Paste it into its MCP settings; existing settings are preserved.' }, 'Copy MCP connection');
  select.addEventListener('change', () => {
    delete connect.dataset.connection;
    const p = state?.providers.find(x => x.id === select.value);
    const attach = p?.mode === 'attach';
    task.parentElement.hidden=attach; model.parentElement.hidden=attach;
    connect.textContent=attach ? 'Connect' : 'Start task';
    model.placeholder=select.value === 'openrouter' ? 'provider/model-name' : 'Use the CLI default';
    connect.disabled=!p?.installed;
  });
  permission.addEventListener('change', () => perform(async () => {
    await api('/api/agent-link', { op:'config', set:{level:permission.value} });
    permission.dataset.tip=TIP[permission.value];
    await refresh();
  }));
  const caps = h('div', { class:'r8-caps' });
  for (const [key, title, step, tip] of [
    ['max_seconds','Connection seconds',10,'The connection stops when this time expires. Each operator call is also bounded.'],
    ['max_usd','Compute dollars',.25,'Maximum compute spend per remote run. Claude also receives this as its task API budget; other CLI providers and OpenRouter bill through their own accounts.'],
    ['max_hours','Remote hours',.25,'Maximum duration of a remote training run.'],
  ]) {
    const inp = h('input', { class:'in', type:'number', step:String(step), min:'0', 'data-cap':key,
      'aria-label':title, onchange:() => perform(async () => {
        await api('/api/agent-link', {op:'config', set:{[key]:Number(inp.value)}}); await refresh();
      }) });
    caps.append(label(title, inp, tip));
  }
  const folderList = h('div', { id:'r8-folders' });
  const folder = h('input', { class:'in', 'aria-label':'Agent folder', placeholder:'/path/to/folder' });
  const addFolder = h('button', { class:'b open', onclick:() => perform(async () => {
    await api('/api/agent-link',{op:'config',set:{folders:[...state.config.folders,{path:folder.value,write:false}]}});
    folder.value=''; await refresh();
  }) }, 'Add folder');
  agentHost.append(h('h3', null, 'Agent access'), label('Permission',permission,TIP.off), caps,
    label('Agent',select,'Installed CLIs keep their existing sign-in. OpenRouter uses the key in this masthead. External MCP connects an agent already running elsewhere.'),
    label('Model',model,'Leave blank for the CLI default. OpenRouter requires a provider/model id and uses your account credit.'),
    label('Task',task,'Describe the task and its limits. The agent discovers the kit through MCP; its calls appear below.'),
    h('div',{class:'r8-row'},connect,copyConnection), err,
    h('div',{class:'r8-status'},h('h3',null,'In control'),sessions,
      h('label',{class:'r8-check','data-tip':'Stop also cancels the training/evaluation jobs started by this connection. Other work is left alone.'},stopJobs,'Stop its jobs too')),
    h('div',{class:'r8-status'},h('h3',null,'Folders'),folderList,
      label('Add folder',folder,'An existing folder exposed as /work, /work2 and so on. It starts read-only; enable Writable to allow changes.'),addFolder),
    h('div',{class:'r8-status'},h('h3',null,'Recent calls'),history));

  function drawSessions(list) {
    const prev = sessions.querySelector('.r8-output')?.scrollTop || 0;
    sessions.replaceChildren(...list.map(s => {
      const output=outputText(s.output);
      return h('div',{class:'r8-session','data-session':s.id},h('strong',null,s.name),
        h('p',null,[s.model,s.state,s.activity].filter(Boolean).join(' · ')),
        ['connecting','running','stopping'].includes(s.state) ? h('button',{class:'b stop','aria-label':'Stop '+s.name,onclick:() => perform(async () => {
          await api('/api/agent-link',{op:'stop',id:s.id,stop_jobs:stopJobs.checked}); await refresh();
        })},'Stop agent') : null,
        output ? h('div',{class:'r8-output'},output) : null,
        s.error ? h('p',{class:'r8-error'},s.error) : null);
    }));
    if (!list.length) sessions.append(h('p',{class:'r8-muted'},'No external agent connected'));
    const out = sessions.querySelector('.r8-output'); if(out) out.scrollTop=prev;
  }
  async function refresh() {
    if(stopped) return;
    const data=await api('/api/agent-link',{}); if(stopped) return;
    state=data;
    if(!select.options.length) {
      for(const p of data.providers) select.append(h('option',{value:p.id,disabled:!p.installed},p.name+(p.installed?'':' · unavailable')));
      select.value='external'; select.dispatchEvent(new Event('change'));
    }
    if(!permission.options.length) for(const lv of data.config.levels) permission.append(h('option',{value:lv},lv));
    permission.value=data.config.level; permission.dataset.tip=TIP[permission.value];
    for(const inp of caps.querySelectorAll('input')) if(document.activeElement!==inp) inp.value=data.config[inp.dataset.cap];
    drawSessions(data.sessions);
    folderList.replaceChildren(...data.config.folders.map((f,i) => h('div',{class:'r8-session'},h('div',null,f.path),
      h('label',{class:'r8-check'},h('input',{type:'checkbox',checked:f.write,onchange:e=>perform(async()=>{
        await api('/api/agent-link',{op:'config',set:{folders:data.config.folders.map((x,j)=>j===i?{...x,write:e.target.checked}:x)}}); await refresh();
      })}),'Writable'),h('button',{class:'b quiet',onclick:()=>perform(async()=>{
        await api('/api/agent-link',{op:'config',set:{folders:data.config.folders.filter((_,j)=>i!==j)}}); await refresh();
      })},'Remove'))));
    history.replaceChildren(...(data.config.log||[]).map(r=>h('div',{class:'r8-session'},
      h('strong',null,new Date(r.t*1000).toLocaleTimeString()+' · '+r.client),
      h('p',null,(r.calls||[]).join(' · ')||'No host calls'),r.ok?null:h('p',{class:'r8-error'},r.error))));
  }
  refreshOpen=refresh;
  const offTopic=effect(()=>{ const data=topic('agent_link').value; if(data?.sessions) drawSessions(data.sessions); });
  await perform(refresh);
  async function mountCompute() {
    try {
      if(!computeMount) {
        // R7 owns compute.js. Avoid a console/network error while that package is absent.
        const r=await fetch('/web/js/compute.js',{method:'HEAD'});
        if(r.ok) { const m=await import('./compute.js'); computeMount=m.mountCompute||m.mountComputePanel||m.default; }
      }
      if(stopped)return;
      if(computeMount) {
        offCompute=await computeMount(computeHost,{api,h,toast,refresh});
        if(stopped){if(typeof offCompute==='function')offCompute();else offCompute?.dispose?.();}
      }
      else computeHost.append(h('h3',null,'Remote compute'),h('p',{class:'r8-muted'},'Colab and RunPod will appear here when the compute connector is installed.'));
    } catch(e) { computeHost.append(h('h3',null,'Remote compute'),h('p',{class:'r8-error'},e.message)); }
  }
  await mountCompute();
  refreshTimer=setTimeout(function poll(){ if(stopped)return; perform(refresh).finally(()=>{if(!stopped)refreshTimer=setTimeout(poll,2000);}); },2000);
}

export function initAgents() {
  if(started) return;
  started=true; style();
  const button=h('button',{id:'r8-icon','aria-label':'Agents & Compute','data-tip':'Connect a CLI agent or OpenRouter model, review its activity, and stop it. Colab and RunPod share this menu.',onclick:()=>openAgents().catch(e=>toast({kind:'err',text:e.message}))},
    h('span',{html:'<svg viewBox="0 0 28 28" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.5"><circle cx="14" cy="6" r="3"/><circle cx="6" cy="21" r="3"/><circle cx="22" cy="21" r="3"/><path d="M12.4 8.5 7.5 18.4M15.6 8.5l4.9 9.9M9 21h10"/></svg>'}),h('span',null,'Agents'));
  const place=()=>{const slot=document.querySelector('#nx-icon-slot'); if(slot&&!slot.contains(button))slot.append(button);};
  place();
  const openFromCompute=()=>openAgents().catch(e=>toast({kind:'err',text:e.message}));
  document.addEventListener('bistro:agents-compute',openFromCompute);
  // Initialize R7's telemetry even before the menu is opened.
  fetch('/web/js/compute.js',{method:'HEAD'}).then(async r=>{
    if(r.ok){const m=await import('./compute.js');m.initCompute?.();computeMount=m.mountCompute||m.mountComputePanel||m.default;}
  }).catch(()=>{});
  const observer=new MutationObserver(place);
  const mast=document.getElementById('mast'); if(mast)observer.observe(mast,{childList:true,subtree:true});
  let seq=0;
  const revisions=new Map();
  const offControl=effect(()=>{
    const c=topic('control').value;
    if(!c||c.seq<=seq)return; seq=c.seq;
    for(const row of c.rows||[])if(S.comps[row.id]&&(row.revision||c.seq)>(revisions.get(row.id)||0)){
      revisions.set(row.id,row.revision||c.seq);
      // Operator writes must not invoke page callbacks with the person's privileges.
      // The agent invokes those explicitly through the permission-checked action() API.
      const v=row.value;
      if(v&&typeof v==='object'&&!Array.isArray(v)&&v.__type__==='update'){
        const {value,...props}=v;apply(row.id,props);
        if(Object.hasOwn(v,'value'))set(row.id,value,{fire:false});
      }else set(row.id,v,{fire:false});
    }
    if(c.navigate)UI.go?.(c.navigate);
  });
  const offPresence=effect(()=>{
    const p=topic('presence').value;
    button.classList.toggle('active',!!p?.agent);
    button.setAttribute('aria-label',p?.agent?`Agents & Compute · ${p.agent.name} in control`:'Agents & Compute');
    document.dispatchEvent(new CustomEvent('bistro:presence',{detail:p}));
  });
  // Preserve the person's current unsubmitted dials in the operator's desk session too.
  const pending=new Map();
  const mirror=e=>{
    const node=e.target.closest?.('[data-cid]');if(!node)return;
    const id=Number(node.dataset.cid);if(!S.comps[id])return;
    clearTimeout(pending.get(id));
    pending.set(id,setTimeout(()=>{
      pending.delete(id);api('/api/agent-link',{op:'page_values',patch:{[id]:S.val[id]}}).catch(()=>{});
    },120));
  };
  document.addEventListener('input',mirror);document.addEventListener('change',mirror);
  return ()=>{observer.disconnect();offControl();offPresence();button.remove();started=false;
    document.removeEventListener('bistro:agents-compute',openFromCompute);
    document.removeEventListener('input',mirror);document.removeEventListener('change',mirror);
    for(const timer of pending.values())clearTimeout(timer);
  };
}

// ── Rebuilt BISTRO Agent Editor (fixes screenshot 02: zero clipping/overlap, real tools, optional agents) ──────
const AGENT_COLORS = ['#c9a227', '#c1272d', '#3ecfe0', '#3fd07f', '#b39df1', '#f0a848', '#e9e6dd'];
const FALLBACK_TOOLS = [
  { name: 'list_dir', label: 'list dir', category: 'read', level: 'allow', summary: 'List files and folders (depth 1-3)' },
  { name: 'glob', label: 'glob', category: 'read', level: 'allow', summary: 'Find files matching a glob pattern' },
  { name: 'grep', label: 'grep', category: 'read', level: 'allow', summary: 'Search file contents by regex or text' },
  { name: 'read_file', label: 'read file', category: 'read', level: 'allow', summary: 'Read a line-numbered file slice' },
  { name: 'edit_file', label: 'edit file', category: 'write', level: 'ask', summary: 'Replace exact unique text snippets in a file' },
  { name: 'write_file', label: 'write file', category: 'write', level: 'ask', summary: 'Create or overwrite a file' },
  { name: 'run_shell', label: 'run shell', category: 'exec', level: 'ask', summary: 'Run a shell command in the workspace' },
  { name: 'web_search', label: 'web search', category: 'web', level: 'allow', summary: 'Search the web (no API key required)' },
  { name: 'fetch_url', label: 'fetch url', category: 'web', level: 'allow', summary: 'Fetch a public web page as Markdown' },
  { name: 'memory_search', label: 'memory search', category: 'memory', level: 'allow', summary: 'Search memory notes and past talks' },
  { name: 'memory_write', label: 'memory write', category: 'memory', level: 'allow', summary: 'Save a durable fact to memory' },
  { name: 'run_python', label: 'run python', category: 'exec', level: 'off', summary: 'Run Python in the Monty sandbox' },
];

function ensureHarnessCssLink() {
  if (document.getElementById('hx-harness-css')) return;
  const link = document.createElement('link');
  link.id = 'hx-harness-css';
  link.rel = 'stylesheet';
  link.href = '/web/harness.css';
  document.head.append(link);
}

function summarizeTools(agent) {
  const tp = agent?.tool_permissions || agent?.permissions || {};
  const active = Object.entries(tp).filter(([, v]) => v && v !== 'off').map(([k, v]) => k + (v === 'ask' ? '?' : ''));
  if (!active.length) return 'default tools';
  return active.slice(0, 4).join(' · ') + (active.length > 4 ? ` +${active.length - 4}` : '');
}

export async function agentEditor(id = '', { onSaved, rpcCall = rpc, agentsList = null } = {}) {
  ensureHarnessCssLink();
  document.getElementById('hx-agent-editor')?.remove();

  let agents = Array.isArray(agentsList) ? agentsList.map(a => JSON.parse(JSON.stringify(a))) : [];
  if (!Array.isArray(agentsList)) {
    try {
      const r = await api('/api/agents', { op: 'list' });
      agents = r.agents || [];
    } catch {
      agents = [];
    }
  }
  let toolCatalog = [];
  try {
    toolCatalog = (await rpcCall('harness.tools.list', {})) || [];
  } catch {
    toolCatalog = [];
  }
  if (!toolCatalog.length) toolCatalog = FALLBACK_TOOLS;

  const defaultToolPerms = () => Object.fromEntries(toolCatalog.map(t => [t.name, t.level || t.default_permission || 'ask']));

  const dlg = h('dialog', { id: 'hx-agent-editor', class: 'hx-ag-dlg', 'aria-labelledby': 'hx-ag-title' });
  const close = () => { dlg.close(); dlg.remove(); };
  dlg.addEventListener('cancel', e => { e.preventDefault(); close(); });

  const head = h('div', { class: 'hx-ag-head' },
    h('h2', { id: 'hx-ag-title' }, 'AGENTS'),
    h('button', { type: 'button', class: 'b sm quiet', 'aria-label': 'Close Agents', onclick: close }, 'Close'),
  );

  const side = h('aside', { class: 'hx-ag-side' });
  const main = h('div', { class: 'hx-ag-main' });
  const body = h('div', { class: 'hx-ag-body' }, side, main);
  dlg.append(head, body);
  document.body.append(dlg);
  dlg.showModal();

  let cur = null;

  const blankAgent = () => ({
    id: '',
    name: '',
    glyph: AGENT_MARKS[0] || '◇',
    color: '#c9a227',
    description: '',
    instructions: '',
    system: '',
    model: '',
    folders: [],
    tool_permissions: defaultToolPerms(),
    max_rounds: 32,
    context_files: true,
  });

  const normalizeAgent = raw => {
    const base = blankAgent();
    if (!raw) return base;
    const copy = JSON.parse(JSON.stringify(raw));
    const tp = { ...base.tool_permissions, ...(copy.tool_permissions || {}) };
    // Map legacy 4-key permissions if present without new per-tool map.
    if (!copy.tool_permissions && copy.permissions) {
      const p = copy.permissions;
      for (const k of ['list_dir', 'glob', 'grep', 'read_file']) if (p.read) tp[k] = p.read;
      for (const k of ['edit_file', 'write_file']) if (p.write) tp[k] = p.write;
      if (p.shell) tp.run_shell = p.shell;
      if (p.python) tp.run_python = p.python;
    }
    return {
      ...base,
      ...copy,
      instructions: copy.instructions || copy.system || '',
      system: copy.instructions || copy.system || '',
      folders: Array.isArray(copy.folders) ? copy.folders : [],
      tool_permissions: tp,
      max_rounds: Math.max(1, Number(copy.max_rounds || 32)),
    };
  };

  const drawSide = () => {
    side.textContent = '';
    side.append(h('div', { class: 'hx-ag-opt-note' },
      'Defining an agent is optional. Standard chat already includes workspace, shell, web, and memory tools.'));
    const list = h('div', { class: 'hx-ag-list' });
    if (!agents.length) {
      list.append(h('div', { class: 'hx-ag-item-sub', style: { padding: '.4rem .2rem' } }, 'No saved agents yet.'));
    }
    for (const a of agents) {
      const btn = h('button', {
        type: 'button',
        class: 'hx-ag-item',
        'aria-current': cur?.id && cur.id === a.id ? 'true' : 'false',
        onclick: () => edit(a),
      },
        h('span', { class: 'hx-ag-item-glyph', style: { color: a.color || '#c9a227' } }, a.glyph || '◇'),
        h('span', { style: { minWidth: 0 } },
          h('div', { class: 'hx-ag-item-name' }, a.name || 'Unnamed'),
          h('div', { class: 'hx-ag-item-sub' }, a.description || summarizeTools(a)),
        ),
      );
      list.append(btn);
    }
    side.append(list, h('button', { type: 'button', class: 'b sm', onclick: () => edit(null) }, 'New agent'));
  };

  const edit = raw => {
    cur = normalizeAgent(raw);
    renderMain();
  };

  const save = async activateAfter => {
    const name = (cur.name || '').trim();
    if (!name) {
      toast({ kind: 'err', text: 'Give this agent a name first.' });
      return;
    }
    const payload = {
      ...cur,
      name,
      system: cur.instructions || '',
      instructions: cur.instructions || '',
      max_rounds: Math.max(1, Number(cur.max_rounds || 32)),
    };
    try {
      const r = await api('/api/agents', { op: 'save', agent: payload });
      agents = r.agents || agents;
      cur = normalizeAgent(r.agent || payload);
      if (activateAfter && cur.id) {
        await api('/api/agents', { op: 'activate', id: cur.id }).catch(() => {});
      }
      toast({ kind: 'ok', text: `Saved ${cur.name}` });
      onSaved?.({ agent: cur, agents, activated: !!activateAfter });
      if (activateAfter) close();
      else drawSide();
    } catch (err) {
      toast({ kind: 'err', text: String(err?.message || err) });
    }
  };

  const renderMain = () => {
    drawSide();
    main.textContent = '';

    const scroll = h('div', { class: 'hx-ag-scroll' });

    const nameIn = h('input', { class: 'in', value: cur.name, placeholder: 'e.g. Archivist' });
    nameIn.oninput = () => { cur.name = nameIn.value; };

    const marks = h('div', { class: 'hx-ag-marks' });
    for (const g of AGENT_MARKS) {
      const b = h('button', {
        type: 'button',
        'aria-pressed': String(cur.glyph === g),
        style: { color: cur.color },
        onclick: () => { cur.glyph = g; renderMain(); },
      }, g);
      marks.append(b);
    }
    const swatches = h('div', { class: 'hx-ag-swatches' });
    for (const c of AGENT_COLORS) {
      const b = h('button', {
        type: 'button',
        'aria-pressed': String(cur.color === c),
        style: { background: c },
        'aria-label': 'Color ' + c,
        onclick: () => { cur.color = c; renderMain(); },
      });
      swatches.append(b);
    }

    const descIn = h('input', { class: 'in', value: cur.description || '', placeholder: 'Short description shown in the agent list' });
    descIn.oninput = () => { cur.description = descIn.value; };

    const instTa = h('textarea', { class: 'ta', rows: 6, placeholder: 'Instructions appended to the system prompt while this agent is active' });
    instTa.value = cur.instructions || '';
    instTa.oninput = () => { cur.instructions = instTa.value; cur.system = instTa.value; };

    const modelIn = h('input', { class: 'in', value: cur.model || '', placeholder: 'Current loaded model' });
    modelIn.oninput = () => { cur.model = modelIn.value; };

    const roundsIn = h('input', { class: 'in', type: 'number', min: '1', step: '1', value: String(cur.max_rounds || 32) });
    roundsIn.onchange = () => { cur.max_rounds = Math.max(1, Number(roundsIn.value) || 32); };

    const ctxChk = h('label', { class: 'hx-ag-chk' },
      h('input', { type: 'checkbox', checked: cur.context_files !== false, onchange: e => { cur.context_files = e.target.checked; } }),
      h('span', null, 'Read AGENTS.md / CLAUDE.md notes'),
    );

    const foldersWrap = h('div', { class: 'hx-ag-folders' });
    const drawFolders = () => {
      foldersWrap.textContent = '';
      cur.folders.forEach((f, idx) => {
        foldersWrap.append(h('div', { class: 'hx-ag-folder-row' },
          h('span', { title: f }, f),
          h('button', { type: 'button', class: 'b sm quiet', onclick: () => { cur.folders.splice(idx, 1); drawFolders(); } }, 'Remove'),
        ));
      });
      foldersWrap.append(h('div', null,
        h('button', {
          type: 'button',
          class: 'b sm',
          onclick: async () => {
            const picked = await pickPaths({ mode: 'folder', multiple: true, message: 'Attach workspace folders' }).catch(() => []);
            for (const p of (picked || [])) if (p && !cur.folders.includes(p)) cur.folders.push(p);
            drawFolders();
          },
        }, 'Add folder…'),
      ));
    };
    drawFolders();

    const toolTable = h('div', { class: 'hx-ag-tool-table' });
    for (const t of toolCatalog) {
      const lv = cur.tool_permissions[t.name] || t.level || 'ask';
      const seg = h('div', { class: 'hx-seg-3' });
      for (const opt of ['off', 'ask', 'allow']) {
        const b = h('button', {
          type: 'button',
          'aria-pressed': String(lv === opt),
          onclick: () => {
            cur.tool_permissions[t.name] = opt;
            seg.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x.textContent === opt)));
          },
        }, opt);
        seg.append(b);
      }
      toolTable.append(
        h('div', { style: { minWidth: 0 } },
          h('div', { class: 'hx-tool-row-name' }, t.name),
          h('div', { class: 'hx-tool-row-desc' }, t.summary || t.description || ''),
        ),
        seg,
      );
    }

    scroll.append(
      h('div', { class: 'hx-ag-row2' },
        h('div', { class: 'hx-ag-field' }, h('span', { class: 'hx-ag-label' }, 'NAME'), nameIn),
        h('div', { class: 'hx-ag-field' }, h('span', { class: 'hx-ag-label' }, 'MARK'), marks, swatches),
      ),
      h('div', { class: 'hx-ag-field' }, h('span', { class: 'hx-ag-label' }, 'DESCRIPTION'), descIn),
      h('div', { class: 'hx-ag-field' }, h('span', { class: 'hx-ag-label' }, 'INSTRUCTIONS'), instTa),
      h('div', { class: 'hx-ag-row3' },
        h('div', { class: 'hx-ag-field' }, h('span', { class: 'hx-ag-label' }, 'PREFERRED MODEL'), modelIn),
        h('div', { class: 'hx-ag-field' }, h('span', { class: 'hx-ag-label' }, 'PROJECT NOTES'), ctxChk),
        h('div', { class: 'hx-ag-field' }, h('span', { class: 'hx-ag-label' }, 'TOOL ROUNDS'), roundsIn),
      ),
      h('div', { class: 'hx-ag-field' }, h('span', { class: 'hx-ag-label' }, 'WORKSPACE FOLDERS'), foldersWrap),
      h('div', { class: 'hx-ag-field' }, h('span', { class: 'hx-ag-label' }, 'TOOLS & PERMISSIONS'), toolTable),
    );

    const foot = h('div', { class: 'hx-ag-foot' });
    if (cur.id) {
      foot.append(h('button', {
        type: 'button',
        class: 'b sm stop',
        onclick: async () => {
          const r = await api('/api/agents', { op: 'delete', id: cur.id }).catch(() => ({ agents }));
          agents = r.agents || agents.filter(x => x.id !== cur.id);
          onSaved?.({ agent: null, agents, deleted: cur.id });
          edit(null);
        },
      }, 'Delete'));
    }
    foot.append(
      h('span', { class: 'hx-sp' }),
      h('button', { type: 'button', class: 'b sm', onclick: () => save(false) }, 'Save'),
      h('button', { type: 'button', class: 'b sm primary', onclick: () => save(true) }, 'Save & use'),
    );

    main.append(scroll, foot);
  };

  edit(agents.find(a => a.id === id) || null);
  return { close, dialog: dlg };
}
