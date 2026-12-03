// BISTRO stage: the conversation, one composer, attachments of any kind, agents, tools and a "/" palette.
import { S, h, get, set, prop, type, trigger, watch, api, esc, store, ICON, equal, isRunning, debounce } from './core.js';
import { scope, field, control, choices, openList } from './controls.js';
import { md, typeset, hasMath } from './md.js';
import { pickPaths, fileData, fileUrl, onDrop, reveal } from './native.js';
import { UI, popover, closePop, menu, toast, openDialog, closeDialog, advice, shown } from './ui.js';
import { glyph, AGENT_MARKS } from './sigils.js';
import { agentEditor as _rebuiltAgentEditor } from './agents.js';
import { mountProxyProgress } from './proxy_agent.js';

const byLabel = (lab, t) => +Object.keys(S.comps).find(k => S.comps[k].p.label === lab && (!t || S.comps[k].t === t));
const btnByValue = v => +Object.keys(S.comps).find(k => S.comps[k].t === 'button' && S.comps[k].p.value === v);

export const CHAT = { att: [], agent: null, agents: [] };

export function chatStage(m, stage, sc) {
  const bot = m.stage.find(id => type(id) === 'chatbot');
  const msgBox = m.stage.find(id => type(id) === 'textbox');
  const send = m.stage.find(id => type(id) === 'button' && /^Send/.test(get(id)));
  const stop = m.stage.find(id => type(id) === 'button' && /^Stop/.test(get(id)));
  const clear = m.stage.find(id => type(id) === 'button' && /^Clear/.test(get(id)));
  const toData = m.stage.find(id => type(id) === 'button' && /dataset/.test(get(id)));
  const reasoning = m.stage.find(id => type(id) === 'radio');
  const showThink = m.stage.find(id => type(id) === 'checkbox');
  const media = Object.fromEntries((m.composer || []).map(id => [type(id), id]));
  const exportSec = m.sections.find(s => s.title === 'Export');

  const log = h('div', { class: 'nx-log' });
  const logIn = h('div', { class: 'nx-log-in' });
  log.append(logIn);
  const comp = h('div', { class: 'nx-comp' });
  const ci = h('div', { class: 'nx-comp-in' });
  comp.append(ci);
  const chat = h('div', { class: 'nx-chat' }, log, comp);
  stage.append(chat);
  sc.add(mountProxyProgress(chat, comp));
  advice(m, stage, sc);

  // ── transcript ──────────────────────────────────────────────────────────────────────────────────────────
  let follow = false;
  // Reading position is always the person's; generated text does not scroll the transcript.
  const nodes = [];
  const model = () => (get(byElemId('nx-model-chooser')) || '').split('/').pop() || 'Model';
  const draw = () => {
    const msgs = normalize(get(bot));
    if (!msgs.length) {
      nodes.length = 0;
      logIn.textContent = '';
      logIn.append(h('div', { class: 'nx-empty-chat' }, glyph('hm', '1'), h('b', null, 'BISTRO'), h('span', null, 'Choose a model in the Menu · attach files or folders below · / for agents, skills and commands')));
      return;
    }
    if (logIn.firstChild?.classList?.contains('nx-empty-chat')) logIn.textContent = '';
    const live = isRunning(d => d.n === 'on_chat_generate');
    msgs.forEach((mm, i) => {
      const sig = JSON.stringify(mm.content) + mm.role;
      let n = nodes[i];
      if (n && n.sig === sig && !(live && i === msgs.length - 1)) return;
      const el = message(mm, i === msgs.length - 1 && live && mm.role === 'assistant');
      if (n) { n.el.replaceWith(el); n.el = el; n.sig = sig; }
      else { logIn.append(el); nodes[i] = { el, sig }; }
    });
    for (let i = nodes.length - 1; i >= msgs.length; i--) { nodes[i].el.remove(); nodes.pop(); }
    if (follow) log.scrollTop = log.scrollHeight;
  };
  function message(mm, streaming) {
    const who = mm.role === 'user' ? 'You' : mm.role === 'tool' ? 'Tool' : model();
    const el = h('div', { class: 'msg ' + mm.role });
    const body = h('div', { class: 'msg-body' + (streaming ? ' caret' : '') });
    const tools = h('div', { class: 'msg-tools' }, h('button', { class: 'nx-icon-btn', html: ICON.copy, 'data-tip': 'Copy', onclick: () => navigator.clipboard?.writeText(plain(mm.content)) }));
    el.append(h('div', { class: 'msg-h' }, h('span', { class: 'msg-who' }, who), tools), body);
    renderContent(body, mm.content, mm.role);
    return el;
  }
  draw();
  sc.watch(bot, draw);


  // ── attachments ─────────────────────────────────────────────────────────────────────────────────────────
  const attRow = h('div', { class: 'att-row' });
  const drawAtt = () => {
    attRow.textContent = '';
    CHAT.att.forEach((a, i) => {
      const k = { image: 'IMG', audio: 'AUD', video: 'VID', document: 'DOC', code: 'CODE', data: 'DATA', text: 'TXT', folder: 'DIR', model: 'MODEL', binary: 'FILE' }[a.kind] || 'FILE';
      const extra = a.kind === 'folder' ? `${a.count} items` : a.kind === 'model' ? 'load as model' : a.lines ? `${a.lines} lines${a.truncated ? ' · cut' : ''}` : a.size;
      const chip = h('span', { class: 'att ' + a.kind, 'data-tip': a.path + (a.error ? '\n' + a.error : '') },
        a.kind === 'image' ? h('img', { src: fileUrl(a.path) }) : h('span', { class: 'k' }, k),
        h('span', { class: 'n' }, a.name), extra ? h('span', { class: 's' }, extra) : null,
        a.kind === 'model' ? h('button', { 'data-tip': 'Choose it in the Menu', onclick: () => useModel(a.path) }, '⏏') : null,
        h('button', { 'data-tip': 'Remove', onclick: () => { CHAT.att.splice(i, 1); syncMedia(); drawAtt(); } }, '×'));
      attRow.append(chip);
    });
  };
  const syncMedia = () => {
    for (const t of ['image', 'audio', 'video']) {
      if (!media[t]) continue;
      const a = CHAT.att.find(x => x.kind === t);
      const v = a ? (t === 'video' ? { video: fileData(a.path), subtitles: null } : fileData(a.path)) : null;
      if (!equal(get(media[t]), v)) set(media[t], v);
    }
  };
  async function attach(paths) {
    if (!paths?.length) return;
    const r = await api('/api/attach', { paths }).catch(e => { toast({ kind: 'err', text: String(e.message) }); return { items: [] }; });
    for (const it of r.items) {
      if (it.kind === 'missing') { toast({ kind: 'err', text: 'Not found: ' + it.path }); continue; }
      if (['image', 'audio', 'video'].includes(it.kind)) {
        const old = CHAT.att.findIndex(x => x.kind === it.kind);
        if (old >= 0) { toast({ text: `One ${it.kind} per message: ${CHAT.att[old].name} replaced by ${it.name}` }); CHAT.att.splice(old, 1); }
      }
      if (!CHAT.att.some(x => x.path === it.path)) CHAT.att.push(it);
    }
    syncMedia(); drawAtt();
    ta.focus();
  }
  CHAT.attach = attach;
  drawAtt();
  sc.add(onDrop(paths => { if (UI.mod === 'bistro') attach(paths); }));

  // ── composer ────────────────────────────────────────────────────────────────────────────────────────────
  const ta = h('textarea', { class: 'comp-ta', rows: 1, placeholder: 'Message · / for agents, skills, commands', spellcheck: 'true' });
  const box = h('div', { class: 'comp-box' }, ta);
  const grow = () => {}; // user-resizable; typing never moves the page or resets its chosen height
  ta.value = get(msgBox) || '';
  sc.watch(msgBox, (k, src) => { if (src !== ta && document.activeElement !== ta) { ta.value = get(msgBox) || ''; grow(); } });
  ta.addEventListener('input', () => { S.val[msgBox] = ta.value; grow(); palette(); });
  ta.addEventListener('keydown', e => {
    if (pal && palKey(e)) return;
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); submit(); }
  });
  const submit = () => {
    const text = ta.value.trim();
    if (!text && !CHAT.att.length) return;
    if (isRunning(d => d.n === 'on_chat_generate')) { toast({ text: 'Still answering · Stop first, or wait' }); return; }
    const docs = CHAT.att.filter(a => a.text);
    const folders = CHAT.att.filter(a => a.kind === 'folder');
    let full = text;
    if (docs.length) full += '\n\n' + docs.map(a => `<file name="${a.name}" path="${a.path}"${a.truncated ? ' truncated="true"' : ''}>\n${a.text}\n</file>`).join('\n\n');
    if (folders.length) full += '\n\n' + folders.map(a => `<folder path="${a.path}">${(a.sample || []).join(', ')}${a.count > 12 ? ', …' : ''}</folder>`).join('\n');
    set(msgBox, full, { fire: false, src: ta });
    syncMedia();
    trigger(send, 'click');
    ta.value = ''; grow();
    const keep = CHAT.att.filter(a => a.kind === 'folder');
    CHAT.att = keep; drawAtt();
    setTimeout(syncMediaClear, 400);
  };
  const syncMediaClear = () => { for (const t of ['image', 'audio', 'video']) if (media[t] && !CHAT.att.some(a => a.kind === t)) set(media[t], null, { fire: false }); };

  // bar: attach · agent · tools · reasoning · show thinking …… export · dataset · clear · stop · send
  const clip = h('button', { class: 'chip-btn', 'data-role': 'open', html: ICON.clip, 'data-tip': 'Attach files or folders · images, audio and video go to the model, documents travel as text, a folder becomes the agent’s workspace' });
  clip.onclick = async () => attach(await pickPaths({ mode: 'any', multiple: true, message: 'Attach files or folders' }));
  const agentBtn = h('button', { class: 'chip-btn', 'data-role': 'open', 'data-tip': 'Agent · instructions, folders, tools and permissions' });
  const toolsBtn = h('button', { class: 'chip-btn', 'data-role': 'open', html: ICON.tools, 'data-tip': 'Tools, skills and MCP servers for this chat' });
  const toolsCnt = h('span', { class: 'cnt' });
  toolsBtn.append(toolsCnt);
  const reasonSeg = h('div', { class: 'mini-seg', 'data-tipmd': prop(reasoning, 'info') || '', 'data-tiph': 'Reasoning' });
  const drawReason = () => {
    reasonSeg.textContent = '';
    reasonSeg.append(h('span', null, 'Think'));
    for (const c of choices(reasoning)) {
      const b = h('button', { 'aria-pressed': equal(get(reasoning), c.v) ? 'true' : 'false' }, c.l);
      b.onclick = () => set(reasoning, c.v, { user: true });
      reasonSeg.append(b);
    }
  };
  drawReason(); sc.watch(reasoning, drawReason);
  const showBtn = h('button', { class: 'chip-btn', 'data-role': 'tog', 'data-tipmd': prop(showThink, 'info') || 'Show or hide reasoning blocks in the chat view.', 'data-tiph': 'Reasoning in chat' });
  const drawShow = () => { showBtn.textContent = get(showThink) ? '◈ shown' : '◇ hidden'; showBtn.classList.toggle('on', !!get(showThink)); };
  showBtn.onclick = () => set(showThink, !get(showThink), { user: true });
  drawShow(); sc.watch(showThink, drawShow);
  const more = h('button', { class: 'chip-btn', 'data-role': 'open', 'data-tip': 'Export · conversation → dataset' }, '⋯');
  more.onclick = () => menu(more, [
    { head: 'Conversation' },
    exportSec ? { label: 'Export transcript…', run: () => UI.openSection('bistro', exportSec.key) } : null,
    toData ? { label: 'Conversation → dataset…', run: () => trigger(toData, 'click') } : null,
    { label: 'Copy as text', run: () => navigator.clipboard?.writeText(normalize(get(bot)).map(x => `${x.role}: ${plain(x.content)}`).join('\n\n')) },
  ].filter(Boolean));
  const bClear = control(clear, sc, { sm: true }), bStop = control(stop, sc, { sm: true });
  const sendBtn = h('button', { class: 'b sm primary', 'data-cid': send, onclick: submit }, 'Send ▶');
  const bar = h('div', { class: 'comp-bar' }, clip, agentBtn, toolsBtn, reasonSeg, showBtn, h('span', { class: 'sp' }), h('div', { class: 'p7-chat-actions' }, more, bClear, bStop, sendBtn));
  ci.append(attRow, box, bar);

  // live state: the send button reads STOP-able while answering
  let wasLive = false;
  const syncRun = () => {
    const live = isRunning(d => d.n === 'on_chat_generate' || d.n === 'on_user_submit');
    sendBtn.classList.toggle('busy', live);
    if (wasLive && !live && nodes.length) { nodes[nodes.length - 1].sig = null; draw(); }   // drop the streaming caret
    wasLive = live;
  };
  const iv = setInterval(syncRun, 400); sc.add(() => clearInterval(iv));

  // ── tools popover ───────────────────────────────────────────────────────────────────────────────────────
  const T = {
    builtins: byLabel('Built-in Tools', 'checkboxgroup'), auto: byLabel('Run Connected Tools Automatically', 'checkbox'), rounds: byLabel('Tool Rounds', 'slider'),
    status: byLabel('Tools', 'textbox'), skills: byLabel('Selected Skills', 'dropdown'), skillApply: btnByValue('Apply Selection'), skillFind: btnByValue('Find Installed Skills'),
    mcp: byLabel('MCP Server', 'dropdown'), mcpOn: btnByValue('Connect / Launch'), mcpOff: btnByValue('Disconnect'), mcpTools: byLabel('Enabled MCP Tools', 'checkboxgroup'), mcpApply: btnByValue('Apply Tool Selection'),
  };
  const countTools = () => {
    const n = (get(T.builtins) || []).length + (get(T.skills) || []).length + (get(T.mcpTools) || []).length;
    toolsCnt.textContent = n ? String(n) : '';
    toolsBtn.classList.toggle('on', n > 0);
  };
  [T.builtins, T.skills, T.mcpTools].forEach(id => id && sc.watch(id, countTools));
  countTools();
  toolsBtn.onclick = () => {
    const psc = scope();
    const g = h('div', { class: 'nx-grid c2' });
    const add = (id, o) => { if (!id) return; const f = field(id, psc, o); if (f) g.append(f); };
    // the field labels name each group; a rule separates them
    const rule = () => g.append(h('div', { style: { gridColumn: '1 / -1', borderTop: '1px solid var(--nx-line2)', margin: '2px 0' } }));
    add(T.builtins, { wide: true }); add(T.auto); add(T.rounds);
    rule(); add(T.skills, { wide: true });
    const sk = h('div', { class: 'f wide', style: { flexDirection: 'row', gap: '6px' } });
    [T.skillFind, T.skillApply].forEach(id => id && sk.append(control(id, psc, { sm: true })));
    g.append(sk);
    rule(); add(T.mcp, { wide: true });
    const mc = h('div', { class: 'f wide', style: { flexDirection: 'row', gap: '6px' } });
    [T.mcpOn, T.mcpOff, T.mcpApply].forEach(id => id && mc.append(control(id, psc, { sm: true })));
    g.append(mc);
    add(T.mcpTools, { wide: true });
    add(T.status, { wide: true, bare: true });   // the popover's title already says Tools
    g.append(h('button', { class: 'b ghost sm', style: { gridColumn: '1 / -1', justifyContent: 'flex-start' }, onclick: () => { closePop(); UI.go('manager', 'Skills'); } }, 'Compose skills · MCP configuration → MANAGER'));
    popover(toolsBtn, 'Tools', g, { width: 520, scope: psc });
  };

  // ── agents ──────────────────────────────────────────────────────────────────────────────────────────────
  const sysPrompt = byLabel('System Prompt', 'textbox');
  const drawAgent = () => {
    const a = CHAT.agents.find(x => x.id === CHAT.agent);
    agentBtn.textContent = '';
    agentBtn.append(h('span', { class: 'gl', style: { color: a ? a.color : '' } }, a ? a.glyph : '◇'), h('span', { class: 'p7-agent-name' }, a ? a.name : 'No agent'));
    agentBtn.classList.toggle('on', !!a);
  };
  drawAgent();
  UI.drawAgent = drawAgent;
  agentBtn.onclick = () => {
    const list = h('div', { class: 'ag-list' });
    const row = (a) => {
      const b = h('button', { class: 'ag-i', 'aria-current': (a ? a.id : '') === (CHAT.agent || '') ? 'true' : 'false' },
        h('span', { class: 'ag-g', style: { color: a ? a.color : 'var(--nx-sepia)' } }, a ? a.glyph : '◇'),
        h('span', null, h('div', { class: 'ag-n' }, a ? a.name : 'No agent'), h('div', { class: 'ag-d' }, a ? (a.description || summary(a)) : 'Plain chat · no tools beyond the ones selected')),
        a ? h('span', { class: 'nx-icon-btn', 'data-tip': 'Edit', onclick: e => { e.stopPropagation(); closePop(); agentEditor(a.id); } }, '✎') : h('span'));
      b.onclick = () => { closePop(); activate(a ? a.id : ''); };
      return b;
    };
    list.append(row(null));
    CHAT.agents.forEach(a => list.append(row(a)));
    list.append(h('button', { class: 'b sm', style: { marginTop: '6px' }, onclick: () => { closePop(); agentEditor(''); } }, 'New agent…'));
    popover(agentBtn, 'Agents', list, { width: 380 });
  };
  async function activate(id) {
    const prev = CHAT.agents.find(x => x.id === CHAT.agent);
    const r = await api('/api/agents', { op: 'activate', id });
    CHAT.agents = r.agents; CHAT.agent = r.agent;
    const a = CHAT.agents.find(x => x.id === CHAT.agent);
    if (a) {
      if (!prev) store('sys.before', get(sysPrompt));
      if (a.system) set(sysPrompt, a.system, { user: true });
      if (T.builtins) set(T.builtins, a.builtins || [], { user: true });
      if (T.rounds) set(T.rounds, a.max_rounds || 6, { user: true });
      if (T.auto) set(T.auto, true, { user: true });
      if (T.skills && a.skills?.length) { set(T.skills, a.skills, { user: true }); if (T.skillApply) trigger(T.skillApply, 'click'); }
      if (a.model) useModel(a.model, true);
      if (a.recipe) UI.applyRecipe?.('bistro', a.recipe);
      const folders = (a.folders || []).length;
      toast({ kind: 'ok', title: a.name, text: `${folders ? folders + ' folder' + (folders > 1 ? 's' : '') + ' · ' : ''}${summary(a)}` });
    } else if (prev) {
      const before = store('sys.before');
      if (before != null) set(sysPrompt, before, { user: true });
      if (T.builtins) set(T.builtins, [], { user: true });
    }
    drawAgent();
  }
  CHAT.activate = activate;

  // ── "/" palette: agents, skills, recipes, commands ──────────────────────────────────────────────────────
  let pal = null, palItems = [], palHl = 0;
  function palette() {
    const m2 = ta.value.match(/^\/(\S*)$/);
    if (!m2) { pal?.remove(); pal = null; return; }
    const q = m2[1].toLowerCase();
    const items = [];
    for (const a of CHAT.agents) items.push({ c: '/' + slug(a.name), d: 'agent · ' + (a.description || summary(a)), run: () => activate(a.id) });
    items.push({ c: '/plain', d: 'no agent', run: () => activate('') });
    for (const s of (choices(T.skills) || [])) items.push({ c: '/skill ' + s.l, d: 'select skill', run: () => { set(T.skills, [...new Set([...(get(T.skills) || []), s.v])], { user: true }); T.skillApply && trigger(T.skillApply, 'click'); } });
    const rec = S.schema.modules[0].bar.find(i => type(i) === 'dropdown');
    for (const r of choices(rec)) items.push({ c: '/recipe ' + r.l, d: 'apply BISTRO recipe', run: () => UI.applyRecipe?.('bistro', r.v) });
    items.push({ c: '/attach', d: 'files or folders', run: () => clip.click() });
    items.push({ c: '/clear', d: 'clear the conversation', run: () => trigger(clear, 'click') });
    items.push({ c: '/export', d: 'download the transcript', run: () => exportSec && UI.openSection('bistro', exportSec.key) });
    items.push({ c: '/dataset', d: 'conversation → training dataset', run: () => toData && trigger(toData, 'click') });
    items.push({ c: '/tools', d: 'tools, skills, MCP', run: () => toolsBtn.click() });
    items.push({ c: '/agent new', d: 'create an agent', run: () => agentEditor('') });
    palItems = items.filter(i => i.c.toLowerCase().includes(q) || i.d.toLowerCase().includes(q)).slice(0, 40);
    palHl = Math.min(palHl, Math.max(palItems.length - 1, 0));
    if (!pal) { pal = h('div', { class: 'palette' }); box.append(pal); }
    pal.textContent = '';
    if (!palItems.length) { pal.append(h('div', { class: 'mh' }, 'No match')); return; }
    palItems.forEach((it, i) => {
      const b = h('button', { class: i === palHl ? 'hl' : '' }, h('span', { class: 'c' }, it.c), h('span', { class: 'd' }, it.d));
      b.onmousedown = e => { e.preventDefault(); runPal(i); };
      pal.append(b);
    });
  }
  function runPal(i) { const it = palItems[i]; ta.value = ''; S.val[msgBox] = ''; pal?.remove(); pal = null; grow(); it?.run(); }
  function palKey(e) {
    if (e.key === 'ArrowDown') { palHl = Math.min(palHl + 1, palItems.length - 1); palette(); e.preventDefault(); return true; }
    if (e.key === 'ArrowUp') { palHl = Math.max(palHl - 1, 0); palette(); e.preventDefault(); return true; }
    if (e.key === 'Enter' || e.key === 'Tab') { e.preventDefault(); runPal(palHl); return true; }
    if (e.key === 'Escape') { pal.remove(); pal = null; return true; }
    return false;
  }
  setTimeout(() => ta.focus(), 50);
  return { attach };
}

function summary(a) {
  const p = a.permissions || {};
  const on = Object.entries(p).filter(([, v]) => v !== 'off').map(([k, v]) => k + (v === 'ask' ? '?' : ''));
  return on.length ? on.join(' · ') : 'no tools';
}
const slug = s => s.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
const byElemId = eid => +Object.keys(S.comps).find(k => S.comps[k].p.elem_id === eid);

function useModel(path, quiet) {
  const chooser = byElemId('nx-model-chooser');
  api('/api/remember', { path }).catch(() => {});
  set(chooser, path, { user: true });
  if (!quiet) toast({ text: 'Selected in the Menu · Load model to use it' });
}

// ── message content ───────────────────────────────────────────────────────────────────────────────────────────
function normalize(v) {
  if (!Array.isArray(v)) return [];
  const out = [];
  for (const m of v) {
    if (Array.isArray(m)) {   // tuples [user, bot]
      if (m[0] != null) out.push({ role: 'user', content: m[0] });
      if (m[1] != null) out.push({ role: 'assistant', content: m[1] });
    } else if (m && typeof m === 'object') out.push({ role: m.role || 'assistant', content: m.content ?? '', metadata: m.metadata });
  }
  return out;
}
function plain(c) {
  if (typeof c === 'string') return c.replace(/<details class="nx-think"[\s\S]*?<\/details>/g, '').replace(/<[^>]+>/g, '');
  if (c && c.path) return c.path;
  return JSON.stringify(c);
}
const unescape = s => { const t = document.createElement('textarea'); t.innerHTML = s; return t.value; };
const THINK = /<details class="nx-think"[^>]*>\s*<summary>([\s\S]*?)<\/summary>\s*<div class="nx-think-body">([\s\S]*?)<\/div>\s*<\/details>/g;

function renderContent(body, c, role) {
  if (c && typeof c === 'object' && !Array.isArray(c)) {
    const f = c.file || c;
    const p = f.path || f.url;
    if (p) {
      const src = f.path ? fileUrl(f.path) : f.url;
      const mime = f.mime_type || '';
      const ext = (p.split('.').pop() || '').toLowerCase();
      if (mime.startsWith('image') || ['png', 'jpg', 'jpeg', 'gif', 'webp', 'bmp'].includes(ext)) body.append(h('img', { src }));
      else if (mime.startsWith('audio') || ['wav', 'mp3', 'm4a', 'flac', 'ogg'].includes(ext)) body.append(h('audio', { src, controls: true }));
      else if (mime.startsWith('video') || ['mp4', 'mov', 'webm'].includes(ext)) body.append(h('video', { src, controls: true }));
      else body.append(h('a', { onclick: () => reveal(f.path || p) }, (f.orig_name || p.split('/').pop())));
      return;
    }
    body.textContent = JSON.stringify(c);
    return;
  }
  const text = String(c ?? '');
  if (role === 'user') {
    // attached files travel inside the message; show them as chips, not walls of text
    const files = [];
    const rest = text.replace(/<file name="([^"]+)" path="([^"]+)"[^>]*>[\s\S]*?<\/file>/g, (_, n, p) => { files.push({ n, p }); return ''; })
      .replace(/<folder path="([^"]+)">[\s\S]*?<\/folder>/g, (_, p) => { files.push({ n: p.split('/').pop() + '/', p }); return ''; }).trim();
    body.textContent = rest;
    if (files.length) {
      const row = h('div', { class: 'att-row', style: { marginTop: rest ? '6px' : '0' } });
      files.forEach(f => row.append(h('span', { class: 'att', 'data-tip': f.p }, h('span', { class: 'k' }, f.n.endsWith('/') ? 'DIR' : 'FILE'), h('span', { class: 'n' }, f.n))));
      body.append(row);
    }
    return;
  }
  let last = 0;
  const parts = [];
  text.replace(THINK, (all, sum, inner, off) => { parts.push({ t: text.slice(last, off) }); parts.push({ think: unescape(sum.replace(/<[^>]+>/g, '')), body: unescape(inner) }); last = off + all.length; return all; });
  parts.push({ t: text.slice(last) });
  for (const p of parts) {
    if (p.think != null) {
      const label = p.think.replace(/^[◈🛠\s]+/, '').replace(/\(streaming…\)/, '· live');
      const d = h('details', { class: 'think' }, h('summary', null, label), h('div', null, p.body));
      if (/live|TOOL CALL/.test(label)) d.open = true;
      body.append(d);
    } else if (p.t.trim()) {
      const div = h('div', { html: md(p.t) });
      body.append(...div.childNodes);
    }
  }
  if (hasMath(text)) typeset(body);
}

// ── agent editor: delegated to the rebuilt dialog in agents.js ─────────────────────────────────────────────────
export function agentEditor(id) {
  return _rebuiltAgentEditor(id, {
    agentsList: CHAT.agents,
    onSaved: ({ agent, agents, activated }) => {
      if (Array.isArray(agents)) CHAT.agents = agents;
      if (activated && agent?.id) CHAT.activate?.(agent.id);
      UI.drawAgent?.();
    },
  });
}
