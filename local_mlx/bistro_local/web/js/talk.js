// BISTRO conversation component (2026-11-19 redesign · NEON3):
// - mountConversation(host, { settings, apply, onOfferLoad, onChange, course, rpcCall })
//     -> { open(id), fresh(), send(text, attachments), stop(), setCourse(id), el, dispose() }
// - mountTalkList(host, opts) re-exported from ./talk_list.js
//
// Transcript: Markdown + KaTeX + sandboxed HTML/SVG/Mermaid artifacts + byte-exact Copy/Download per code block,
// raw-Markdown message Copy, per-turn Fork, compact collapsible tool/diff rows, inline permission approvals,
// and T3-Code-style auto-follow with "Jump to latest".
// Composer: one-line bottom bar `attach · agent · tools · THINK auto/on/off [eye] · … · SEND/STOP` (no TALK picker, no CLEAR).

import { h, api, ICON } from './core.js';
import { rpc } from './rpc.js';
import { effect, topic } from './rx.js';
import { md, typeset, hasMath } from './md.js';
import { enhanceCodeBlocks, copyTextExact } from './artifacts.js';
import { pickPaths } from './native.js';
import { UI, popover, closePop, menu, toast } from './ui.js';
import { agentEditor } from './agents.js';
import {
  mountTalkList,
  ensureHarnessCss,
  exportAndDownload,
  formatCompactTime,
  formatTalkDockMd,
} from './talk_list.js';

export { mountTalkList, ensureHarnessCss };

const IMAGE_EXT_RE = /\.(png|jpe?g|webp|gif|bmp|tiff?|heic|avif)$/i;
const AUDIO_EXT_RE = /\.(wav|mp3|m4a|flac|ogg|opus|aac|aiff?)$/i;

// ── Model page (H9) formatters & starter builders ────────────────────────────────────────────────────────────
function formatParamCount(n) {
  const v = Number(n);
  if (!Number.isFinite(v) || v <= 0) return '';
  if (v >= 1e9) return `${(v / 1e9).toFixed(v >= 1e10 ? 0 : 1).replace(/\.0$/, '')}B`;
  if (v >= 1e6) return `${Math.round(v / 1e6)}M`;
  return String(v);
}

function formatContextCount(n) {
  const v = Number(n);
  if (!Number.isFinite(v) || v <= 0) return '';
  if (v >= 1_000_000) return `${(v / 1_000_000).toFixed(v % 1_000_000 === 0 ? 0 : 1)}M`;
  if (v >= 1024) return `${Math.round(v / 1024)}K`;
  return String(v);
}

function dflashUsage(usage) {
  const stats = usage?.runtime?.dflash;
  return stats ? `DFlash accepted ${stats.accepted || 0}/${stats.drafted || 0} drafted` : (usage?.runtime?.dflash_fallback || '');
}

function formatFactsLine(facts, status) {
  if (!facts) return '';
  const bits = [];
  const p = formatParamCount(facts.params);
  if (p) bits.push(p);
  if (facts.layers) bits.push(`${facts.layers} layers`);
  const ctx = formatContextCount(facts.max_context);
  if (ctx) bits.push(`${ctx} max context`);
  if (status?.loaded && status.precision) bits.push(status.precision);
  else if (facts.quantized?.bits) bits.push(`${facts.quantized.bits}-bit ${facts.quantized.scheme || ''}`.trim());
  else if (facts.dtype_stored) bits.push(String(facts.dtype_stored));
  if (facts.family) bits.push(String(facts.family));
  return bits.join(' · ');
}

function buildCapabilitiesProse(facts) {
  if (!facts) {
    return 'Pick a model from the Menu above to inspect its capabilities, memory fit, and defaults before starting a talk.';
  }
  const sentences = [];
  if (facts.reasoning) sentences.push('Thinks through steps before answering.');
  if (facts.tools || facts.tool_format) sentences.push('Calls workspace, shell, web, and memory tools.');
  if (facts.vision && facts.audio) sentences.push('Reads images and listens to audio.');
  else if (facts.vision) sentences.push('Reads attached images alongside text.');
  else if (facts.audio) sentences.push('Accepts audio input alongside text.');
  if (!sentences.length) {
    sentences.push('Direct text conversation and writing with fast local replies.');
  }
  const ctx = formatContextCount(facts.max_context);
  if (ctx) {
    const art = /^[8]|^11\b|^18\b/.test(ctx) ? 'an' : 'a';
    sentences.push(`Handles up to ${art} ${ctx}-token context window.`);
  }
  return sentences.join(' ');
}

function buildActiveSettingsLine(ext, facts, state) {
  const gen = (ext && typeof ext.gen === 'object') ? ext.gen : {};
  const defs = (facts && typeof facts.defaults === 'object') ? facts.defaults : {};
  const parts = [];
  const sources = new Set();

  const pickVal = (key, fallback = undefined) => {
    if (gen[key] !== undefined && gen[key] !== null) return gen[key];
    if (defs[key]?.value !== undefined && defs[key]?.value !== null) return defs[key].value;
    return fallback;
  };
  const recordSrc = key => {
    const d = defs[key];
    if (d?.source) {
      if (gen[key] === undefined || gen[key] === null || gen[key] === d.value) {
        sources.add(String(d.source));
      } else {
        sources.add('your dials');
      }
    }
  };

  const temp = pickVal('temperature');
  if (typeof temp === 'number') { parts.push(`temp ${temp}`); recordSrc('temperature'); }
  const topP = pickVal('top_p');
  if (typeof topP === 'number' && topP < 1) { parts.push(`top-p ${topP}`); recordSrc('top_p'); }
  const minP = pickVal('min_p');
  if (typeof minP === 'number' && minP > 0) { parts.push(`min-p ${minP}`); recordSrc('min_p'); }
  const topK = pickVal('top_k');
  if (typeof topK === 'number' && topK > 0) { parts.push(`top-k ${topK}`); recordSrc('top_k'); }
  const maxTok = pickVal('max_new_tokens');
  if (typeof maxTok === 'number' && maxTok > 0) parts.push(`max ${maxTok.toLocaleString()} tok`);
  if (facts?.reasoning) parts.push(`think ${state.reasoning}`);
  if (facts?.tools || facts?.tool_format) {
    const merged = { ...(ext?.tools || {}), ...state.toolPerms };
    const n = state.toolsEnabled ? (Object.values(merged).filter(v => v && v !== 'off').length || 9) : 0;
    parts.push(state.toolsEnabled ? `${n} tools` : 'tools off');
  }

  let srcLabel = ext?.gen_source ? String(ext.gen_source) : '';
  if (!srcLabel && sources.size) srcLabel = [...sources].slice(0, 2).join(', ');
  if (!srcLabel) srcLabel = facts ? 'model defaults' : 'default setup';
  return {
    values: parts.length ? parts.join(' · ') : 'Defaults from the model card',
    source: srcLabel,
  };
}

function buildEmptyStarters({ facts, peek, courseTitle }) {
  const starters = [];
  const hasTools = Boolean(facts?.tools || facts?.tool_format);
  const folderName = peek?.name || '';
  const topEntries = (peek?.entries || []).slice(0, 4).map(e => e.name);

  if (folderName && topEntries.length) {
    starters.push({
      label: `Map ${courseTitle || folderName}`,
      prompt: `Inspect ${folderName} (${topEntries.join(', ')}) and map its main entrypoints and architecture.`,
    });
    if (peek?.hints?.has_tests) {
      starters.push({
        label: `Audit tests in ${folderName}`,
        prompt: `Find the test files in ${folderName}, summarize what they verify, and point out the sharpest uncovered edge cases.`,
      });
    } else if (peek?.hints?.has_readme) {
      starters.push({
        label: `Check README against ${folderName}`,
        prompt: `Compare README.md against the actual files in ${folderName} and list anything missing or out of date.`,
      });
    }
  }

  if (facts?.vision) {
    starters.push({
      label: 'Inspect an attached image',
      prompt: 'I am attaching an image. Break down its layout, typography, and any visual defects in plain terms.',
    });
  }
  if (facts?.reasoning) {
    starters.push({
      label: 'Work through a design trade-off',
      prompt: 'Compare two approaches for this problem, weigh their failure modes step by step, and recommend the simpler one.',
    });
  }
  if (hasTools && !folderName) {
    starters.push({
      label: 'Survey an attached folder',
      prompt: 'List the top-level files of an attached folder, find its entrypoints, and explain how the pieces connect.',
    });
  }
  if (starters.length < 4) {
    starters.push({
      label: 'Build a live HTML / SVG sketch',
      prompt: 'Create a self-contained HTML page with an inline SVG diagram that previews cleanly right inside this chat.',
    });
  }
  if (starters.length < 4) {
    starters.push({
      label: 'Distill notes into a checklist',
      prompt: 'Turn the notes I paste next into a tight, ordered checklist with clear verification steps.',
    });
  }
  if (starters.length < 4) {
    starters.push({
      label: 'Critique a draft line by line',
      prompt: 'Read the text I paste next and rewrite only the unclear or bloated passages, explaining each cut.',
    });
  }
  return starters.slice(0, 4);
}

function formatLoadStateLine(loadTopic, status, facts, chosenRepo) {
  if (loadTopic && (loadTopic.running || loadTopic.active || loadTopic.state === 'running')) {
    const pct = (loadTopic.total > 0 && loadTopic.completed >= 0)
      ? ` · ${Math.min(100, Math.round((loadTopic.completed / loadTopic.total) * 100))}%`
      : '';
    const file = loadTopic.file ? ` · ${loadTopic.file}` : (loadTopic.phase ? ` · ${loadTopic.phase}` : '');
    const who = loadTopic.name || loadTopic.repo || facts?.short_name || 'model';
    return { kind: 'loading', text: `Loading ${who}${pct}${file}` };
  }
  if (status?.loaded) {
    const bits = ['Loaded'];
    const backend = { mlx: 'MLX', 'mlx-vlm': 'MLX VLM', 'torch-mps': 'Torch · MPS',
      'torch-cpu': 'Torch · CPU', 'torch-cuda': 'Torch · CUDA' }[status.backend] || status.backend;
    const bk = status.remote?.label || (status.remote ? status.remote.device || 'Remote machine' : backend);
    if (bk) bits.push(bk);
    const ex = status.execution || {};
    if (ex.engine === 'vllm' || status.remote?.backend === 'vllm-cuda') bits.push('vLLM');
    if (status.dtype) bits.push(status.dtype);
    const quant = status.quantization;
    const label = { bitsandbytes_nf4: 'NF4', hqq_int4: 'HQQ INT4', hqq_int8: 'HQQ INT8',
      dynamic_int8: 'Dynamic INT8', fp8_per_channel: 'FP8' }[quant] || quant;
    if (quant && quant !== 'none') bits.push(label);
    else if (!status.dtype && status.precision) bits.push(status.precision);
    if (status.remote) {
      if (ex.attention && ex.attention !== 'auto') bits.push(ex.attention === 'TRITON_ATTN' ? 'Triton' : ex.attention);
      if (ex.kv_cache_dtype && ex.kv_cache_dtype !== 'auto') bits.push(`KV ${ex.kv_cache_dtype}`);
      const sp = ex.speculative || {};
      const sm = sp.method || (sp.mode && sp.mode !== 'off' ? sp.mode : '');
      if (sm && sm !== 'off') bits.push(`spec ${sm}${sp.tokens ? '(' + sp.tokens + ')' : ''}`);
      if (ex.cuda_graph && ex.cuda_graph !== 'NONE') bits.push('CUDA graphs');
      else if (ex.cuda_graph === 'NONE') bits.push('eager');
    }
    const ctx = formatContextCount(status.context);
    if (ctx) bits.push(`${ctx} context`);
    return { kind: 'loaded', text: bits.join(' · ') };
  }
  const chosenName = facts?.short_name || facts?.name || (chosenRepo ? String(chosenRepo).split('/').pop() : '');
  if (chosenName) {
    return { kind: 'idle', text: 'Selected in Menu · not loaded yet · configure and load in the deck above',
      short: 'Not loaded yet · load it in the deck above' };
  }
  return { kind: 'empty', text: 'No model selected · choose one from the Menu above', short: 'No model · choose one in the Menu' };
}

const EYE_OPEN_SVG = '<svg viewBox="0 0 20 20" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true"><path d="M1.8 10s3.2-5.4 8.2-5.4 8.2 5.4 8.2 5.4-3.2 5.4-8.2 5.4S1.8 10 1.8 10Z"/><circle cx="10" cy="10" r="2.4"/></svg>';
const EYE_OFF_SVG = '<svg viewBox="0 0 20 20" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true"><path d="M2.5 2.5 17.5 17.5M8.3 8.4a2.4 2.4 0 0 0 3.3 3.3M5.3 5.7C3.2 7.1 1.8 10 1.8 10s3.2 5.4 8.2 5.4c1.6 0 3-.4 4.2-1.1M11 4.7c3.9.4 7.2 5.3 7.2 5.3a14 14 0 0 1-2.4 2.9"/></svg>';
const TOOLS_SVG = '<svg viewBox="0 0 20 20" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true"><path d="M12.9 3.6a4 4 0 0 0-4.9 4.9L3.2 13.3a1.4 1.4 0 0 0 2 2l4.8-4.8a4 4 0 0 0 4.9-4.9l-2.3 2.3-1.9-.6-.6-1.9 2.8-1.8Z"/></svg>';

function formatShortTime(ts) {
  if (!ts) return '';
  const d = typeof ts === 'number' ? new Date(ts * 1000) : new Date(ts);
  if (Number.isNaN(d.getTime())) return '';
  return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
}

function renderDiffPre(text) {
  const pre = h('pre', { class: 'hx-tool-pre' });
  const lines = String(text || '').split('\n');
  for (const line of lines) {
    if (line.startsWith('+++') || line.startsWith('---') || line.startsWith('@@')) {
      pre.append(h('span', { class: 'hx-diff-hunk' }, line + '\n'));
    } else if (line.startsWith('+')) {
      pre.append(h('span', { class: 'hx-diff-add' }, line + '\n'));
    } else if (line.startsWith('-')) {
      pre.append(h('span', { class: 'hx-diff-del' }, line + '\n'));
    } else {
      pre.append(document.createTextNode(line + '\n'));
    }
  }
  return pre;
}

function summarizeToolArgs(args) {
  if (!args || typeof args !== 'object') return '';
  for (const k of ['path', 'pattern', 'query', 'url', 'command', 'content']) {
    if (typeof args[k] === 'string' && args[k].trim()) {
      const flat = args[k].trim().replace(/\s+/g, ' ');
      return flat.length > 64 ? flat.slice(0, 64) + '…' : flat;
    }
  }
  const s = JSON.stringify(args);
  return s.length > 64 ? s.slice(0, 64) + '…' : s;
}

function notifyTalkChanged(detail) {
  window.dispatchEvent(new CustomEvent('bistro:talk-changed', { detail }));
}

// ── mountConversation ─────────────────────────────────────────────────────────────────────────────────────────
export function mountConversation(host, {
  settings = () => ({}),
  apply = null,
  onOfferLoad = null,
  onChange = null,
  course = '',
  watchTopics = true,
  rpcCall = rpc,
} = {}) {
  ensureHarnessCss();

  const factsCache = new Map();
  let modelSyncSeq = 0;

  const state = {
    sessionId: null,
    title: '',
    records: [],
    attachments: [],
    running: false,
    abortCtrl: null,
    reasoning: 'auto',
    showThink: true,
    toolsEnabled: true,
    toolPerms: {},
    maxRounds: 32,
    agentId: null,
    agents: [],
    modelLabel: 'Assistant',
    modelStatus: null,    // { loaded, repo, name, backend, precision, context, kv, memory, spec }
    modelFacts: null,     // engine.facts(repo)
    loadTopic: null,      // live progress from topic('load')
    chosenRepo: '',
    course: course || '',
    courseTitle: '',
    courseFolder: '',
    disposed: false,
    emptyRenderSeq: 0,
    follow: { mode: 'following', atEnd: true },
  };

  // Root DOM
  const el = h('div', { class: 'hx-stage', 'data-show-think': 'true' });
  const log = h('div', { class: 'hx-log' });
  const logIn = h('div', { class: 'hx-log-in' });
  log.append(logIn);

  const jumpBtn = h('button', {
    type: 'button',
    class: 'b sm hx-jump',
    hidden: true,
    onclick: () => {
      state.follow.mode = 'following';
      state.follow.atEnd = true;
      log.scrollTop = log.scrollHeight;
      jumpBtn.hidden = true;
    },
  }, '↓ Jump to latest');

  const statusLine = h('div', { class: 'hx-status-line' });
  const attRow = h('div', { class: 'hx-att-row' });
  const ta = h('textarea', {
    class: 'hx-ta',
    rows: 2,
    placeholder: 'Message · Shift+Enter for newline · /new for a new talk',
    spellcheck: 'true',
  });
  const taBox = h('div', { class: 'hx-ta-box' }, ta);

  // One-line bottom bar: attach · agent · tools · THINK auto/on/off [eye] · [steering] · … · SEND/STOP
  const attachBtn = h('button', {
    type: 'button',
    class: 'chip-btn b hx-attach-btn',
    html: ICON.clip || 'Attach',
    'aria-label': 'Attach files or folders',
    'data-tiph': 'Attach',
    'data-tipmd': 'Attach files or folders. Image support adapts once a model is chosen.',
  });
  const agentBtn = h('button', {
    type: 'button',
    class: 'chip-btn b hx-agent-btn',
    'data-tiph': 'Agent',
    'data-tipmd': 'Optional agent persona and workspace folder permissions.',
  });
  const toolsBtn = h('button', {
    type: 'button',
    class: 'chip-btn b hx-tools-btn',
    'data-tiph': 'Tools',
    'data-tipmd': 'Open the **TOOLS** section in the rail to set permissions (`off` · `ask` · `allow`).',
  });
  const reasonSeg = h('div', {
    class: 'mini-seg hx-reason-seg',
    'data-tiph': 'Thinking',
    'data-tipmd': 'Reasoning mode (**auto** follows the template default, **on** / **off** override it) and transcript visibility toggle.\n\nChanging reasoning mode mid-talk may re-process earlier turns instead of reusing the prefix cache.',
  });
  const steerBtn = h('button', {
    type: 'button',
    class: 'chip-btn b hx-steer-btn on',
    hidden: true,
    'data-tiph': 'Steering',
    'data-tipmd': 'Active steering interventions applied to generation. Click to open **STEERING** in the rail.',
    onclick: () => UI.openSection?.('bistro', 'n-steering'),
  }, 'Steering');

  const moreBtn = h('button', {
    type: 'button',
    class: 'chip-btn b hx-more-btn',
    'aria-label': 'More talk actions',
    'data-tiph': 'Talk actions',
    'data-tipmd': 'Start a new talk, fork, export, or open the agent editor.',
  }, '⋯');
  const sendStopBtn = h('button', { type: 'button', class: 'b sm primary hx-send-btn', 'aria-label': 'Send message' }, 'SEND');

  const bar = h('div', { class: 'hx-bar' },
    attachBtn,
    agentBtn,
    toolsBtn,
    reasonSeg,
    steerBtn,
    h('span', { class: 'hx-sp' }),
    h('div', { class: 'hx-bar-actions' }, moreBtn, sendStopBtn),
  );

  const comp = h('div', { class: 'hx-comp' }, h('div', { class: 'hx-comp-in' }, attRow, statusLine, taBox, bar));
  el.append(log, jumpBtn, comp);
  host.replaceChildren(el);

  // ── Autoscroll-Follow state machine (ported from T3 Code timelineViewport.ts) ─────────────────────────────
  const isNearEnd = () => (log.scrollHeight - log.scrollTop - log.clientHeight) <= 28;
  const syncJumpBtn = () => { jumpBtn.hidden = state.follow.mode === 'following' || isNearEnd(); };
  const scrollIfFollowing = () => {
    if (state.follow.mode === 'following') {
      log.scrollTop = log.scrollHeight;
      jumpBtn.hidden = true;
    } else {
      syncJumpBtn();
    }
  };
  const releaseFollow = () => {
    if (!isNearEnd()) {
      state.follow.mode = 'released';
      state.follow.atEnd = false;
      syncJumpBtn();
    }
  };

  const onWheel = e => { if (e.deltaY < 0) releaseFollow(); };
  const onTouchMove = () => releaseFollow();
  const onKeyDownLog = e => {
    if (['PageUp', 'Home', 'ArrowUp'].includes(e.key)) releaseFollow();
  };
  const onScroll = () => {
    const end = isNearEnd();
    state.follow.atEnd = end;
    if (end && state.follow.mode === 'released') {
      state.follow.mode = 'following';
    }
    syncJumpBtn();
  };
  log.addEventListener('wheel', onWheel, { passive: true });
  log.addEventListener('touchmove', onTouchMove, { passive: true });
  log.addEventListener('keydown', onKeyDownLog);
  log.addEventListener('scroll', onScroll, { passive: true });
  // a fade on the log's bottom edge while more lies below, so the scroll edge never reads as a cut
  // a log squeezed by the open launch deck keeps the model page's status line only, never a cut card
  const markMore = () => { log.toggleAttribute('data-more', log.scrollTop + log.clientHeight < log.scrollHeight - 4);
    log.classList.toggle('is-short', log.clientHeight > 0 && log.clientHeight < 176); };
  log.addEventListener('scroll', markMore, { passive: true });
  const moreRo = new ResizeObserver(markMore); moreRo.observe(log); moreRo.observe(logIn);

  // ── UI chrome sync ───────────────────────────────────────────────────────────────────────────────────────
  const drawReason = () => {
    reasonSeg.textContent = '';
    reasonSeg.append(h('span', { class: 'hx-think-word' }, 'THINK'));
    for (const v of ['auto', 'on', 'off']) {
      const b = h('button', {
        type: 'button',
        class: 'b',
        'aria-pressed': String(state.reasoning === v),
        onclick: () => { state.reasoning = v; drawReason(); },
      }, v);
      reasonSeg.append(b);
    }
    const eyeBtn = h('button', {
      type: 'button',
      class: 'b hx-think-eye' + (state.showThink ? ' on' : ''),
      html: state.showThink ? EYE_OPEN_SVG : EYE_OFF_SVG,
      'aria-pressed': String(state.showThink),
      'aria-label': state.showThink ? 'Hide reasoning blocks' : 'Show reasoning blocks',
      'data-tip': state.showThink ? 'Reasoning shown · click to hide' : 'Reasoning hidden · click to show',
      onclick: () => {
        state.showThink = !state.showThink;
        el.setAttribute('data-show-think', String(state.showThink));
        drawReason();
      },
    });
    reasonSeg.append(eyeBtn);
  };
  drawReason();

  const drawAgentBtn = () => {
    const ag = state.agents.find(a => a.id === state.agentId);
    agentBtn.textContent = '';
    agentBtn.append(
      h('span', { class: 'hx-agent-glyph', style: { color: ag ? ag.color : 'var(--nx-sepia)' } }, ag ? ag.glyph : '◇'),
      h('span', { class: 'hx-agent-label' }, ag ? ag.name : 'Agent'),
    );
    agentBtn.classList.toggle('on', !!ag);
  };

  const drawToolsBtn = () => {
    const ext = settings() || {};
    const merged = { ...(ext.tools || {}), ...state.toolPerms };
    const entries = Object.values(merged);
    const enabledCount = state.toolsEnabled
      ? (entries.length ? entries.filter(v => v && v !== 'off').length : 9)
      : 0;
    toolsBtn.textContent = '';
    toolsBtn.append(
      h('span', { class: 'hx-tools-ico', html: TOOLS_SVG }),
      h('span', { class: 'hx-tools-word' }, 'Tools'),
      h('span', { class: 'hx-tools-cnt' }, state.toolsEnabled ? String(enabledCount) : 'off'),
    );
    toolsBtn.setAttribute('aria-label', state.toolsEnabled ? `Tools (${enabledCount} enabled)` : 'Tools off');
    toolsBtn.classList.toggle('on', state.toolsEnabled && enabledCount > 0);

    const fmt = state.modelFacts?.tool_format;
    const parts = [
      state.toolsEnabled ? `${enabledCount} tools active` : 'Tools switched off',
      fmt ? `format: ${fmt}` : null,
      state.courseFolder ? `folder: \`${state.courseFolder}\`` : null,
    ].filter(Boolean);
    toolsBtn.dataset.tiph = 'Tools';
    toolsBtn.dataset.tipmd = `${parts.join(' · ')}.\n\nClick to open the **TOOLS** section in the rail.`;
  };

  const adaptComposerToModel = () => {
    const facts = state.modelFacts;
    const status = state.modelStatus;
    const modelName = facts?.short_name || facts?.name || status?.name || (state.chosenRepo ? String(state.chosenRepo).split('/').pop() : '');

    // 1. Attach: media follows the selected model's advertised input modalities.
    const canVision = Boolean(facts?.vision);
    const canAudio = Boolean(facts?.audio);
    const media = [canVision ? 'images' : '', canAudio ? 'audio' : ''].filter(Boolean).join(' or ');
    attachBtn.dataset.vision = String(canVision);
    attachBtn.dataset.audio = String(canAudio);
    attachBtn.setAttribute('aria-label', media ? `Attach files, folders, or ${media}` : 'Attach text files or folders');
    attachBtn.dataset.tiph = 'Attach';
    if (facts && modelName) {
      attachBtn.dataset.tipmd = media
        ? `Attach text files, folders, or ${media}. **${modelName}** advertises the matching input modalities.`
        : 'Attach text files or folders. Image and audio input are disabled because this model does not advertise them.';
    } else {
      attachBtn.dataset.tipmd = 'Attach files or folders. Media support adapts once a model is chosen.';
    }

    // 2. THINK: appears only when the model's template can think.
    const canThink = facts ? Boolean(facts.reasoning) : false;
    reasonSeg.hidden = !canThink;

    // 3. TOOLS: appears only when the model can call tools.
    const canTools = facts ? Boolean(facts.tools || facts.tool_format) : false;
    toolsBtn.hidden = !canTools;

    // 4. STEERING chip: appears only while steering interventions are attached.
    const steerN = Number((settings() || {}).steering_count || 0);
    steerBtn.hidden = !(steerN > 0);
    if (steerN > 0) steerBtn.textContent = `Steer ${steerN}`;

    if (status?.loaded && modelName) state.modelLabel = modelName;
    drawToolsBtn();
  };

  const fetchFacts = async repo => {
    const key = String(repo || '').trim();
    if (!key) return null;
    if (factsCache.has(key)) return factsCache.get(key);
    try {
      const f = await rpcCall('engine.facts', { repo: key });
      if (f && typeof f === 'object') {
        factsCache.set(key, f);
        return f;
      }
    } catch { /* host optional */ }
    return null;
  };

  const syncModelCapabilities = async (override = null) => {
    const seq = ++modelSyncSeq;
    let st = override?.status || state.modelStatus;
    if (!override?.status) {
      try {
        const live = await rpcCall('engine.status', {});
        if (live && typeof live === 'object') st = live;
      } catch { /* keep prior status */ }
    }
    if (state.disposed || seq !== modelSyncSeq) return;
    state.modelStatus = st || null;

    const ext = settings() || {};
    const repo = override?.repo || (st?.loaded && st?.repo ? st.repo : '') || state.chosenRepo || ext.repo || '';
    if (override?.repo) state.chosenRepo = override.repo;
    else if (ext.repo && !state.chosenRepo) state.chosenRepo = ext.repo;

    const facts = repo ? await fetchFacts(repo) : null;
    if (state.disposed || seq !== modelSyncSeq) return;
    state.modelFacts = facts;
    adaptComposerToModel();
    if (!state.records.length && !state.sessionId) {
      renderEmpty();
    }
  };

  const drawAttachments = () => {
    attRow.textContent = '';
    state.attachments.forEach((a, idx) => {
      attRow.append(h('span', { class: 'hx-att-chip', title: a.path || a.name },
        h('span', { class: 'k' }, (a.kind || 'file').toUpperCase().slice(0, 4)),
        h('span', null, a.name || a.path),
        h('button', { type: 'button', 'aria-label': 'Remove', onclick: () => { state.attachments.splice(idx, 1); drawAttachments(); } }, '×'),
      ));
    });
  };

  const setRunning = on => {
    state.running = !!on;
    sendStopBtn.className = state.running ? 'b sm stop hx-send-btn' : 'b sm primary hx-send-btn';
    sendStopBtn.textContent = state.running ? 'STOP' : 'SEND';
    sendStopBtn.setAttribute('aria-label', state.running ? 'Stop generation' : 'Send message');
  };

  // Load agent list lightly (optional).
  api('/api/agents', { op: 'list' }).then(r => {
    state.agents = r?.agents || [];
    state.agentId = r?.agent || null;
    drawAgentBtn();
  }).catch(() => { drawAgentBtn(); });
  drawToolsBtn();

  // ── Empty view: the model's page (H9 · WORKSPACE 2.5, state line first, calm menu card) ──────────────────
  const fillComposerFromStarter = promptText => {
    ta.value = promptText;
    ta.focus();
    try { ta.setSelectionRange(ta.value.length, ta.value.length); } catch { /* noop */ }
  };

  const renderEmpty = () => {
    const seq = ++state.emptyRenderSeq;
    const facts = state.modelFacts;
    const status = state.modelStatus;
    const ext = settings() || {};
    const modelName = facts?.short_name || facts?.name || status?.name || (state.chosenRepo ? String(state.chosenRepo).split('/').pop() : 'BISTRO');
    const stateInfo = formatLoadStateLine(state.loadTopic, status, facts, state.chosenRepo);
    const factsLine = formatFactsLine(facts, status);
    const capsProse = buildCapabilitiesProse(facts);
    const setupInfo = buildActiveSettingsLine(ext, facts, state);

    const card = h('section', { class: 'hx-mc', 'aria-label': `${modelName} model page` });
    const watermark = h('div', { class: 'hx-mc-wm', 'aria-hidden': 'true' });

    // 1. State line FIRST across the top (loaded / loading + progress / chosen in Menu / none)
    const stateRow = h('div', { class: `hx-mc-state is-${stateInfo.kind}` },
      h('span', { class: 'hx-mc-state-dot', 'aria-hidden': 'true' }),
      h('span', { class: 'hx-mc-state-t' }, stateInfo.short
        ? [h('span', { class: 'hx-mc-long' }, stateInfo.text), h('span', { class: 'hx-mc-short' }, stateInfo.short)]
        : stateInfo.text),
    );

    // 2. Left column: Bebas model name, gilt hairline, facts, plain-word capabilities, active setup & source
    const leftCol = h('div', { class: 'hx-mc-left' },
      h('h1', { class: 'hx-mc-name' }, modelName),
      h('div', { class: 'hx-mc-rule', 'aria-hidden': 'true' }),
      factsLine ? h('div', { class: 'hx-mc-facts' }, factsLine) : null,
      h('p', { class: 'hx-mc-caps' }, capsProse),
      h('div', { class: 'hx-mc-setup' },
        h('div', { class: 'hx-mc-k' }, 'RUNNING WITH'),
        h('div', { class: 'hx-mc-setup-v' }, setupInfo.values),
        h('div', { class: 'hx-mc-setup-s' }, `Source: ${setupInfo.source}`),
      ),
    );

    // 3. Right column: Starters (tailored to capabilities & Course folder) + Recent talks with this model
    const startersList = h('div', { class: 'hx-mc-starters' });
    const startersSec = h('div', { class: 'hx-mc-sec' },
      h('div', { class: 'hx-mc-k' }, state.courseTitle ? `STARTERS · ${state.courseTitle.toUpperCase()}` : 'STARTERS'),
      startersList,
    );

    const recentTitle = h('div', { class: 'hx-mc-k' }, 'CONTINUE WITH THIS MODEL');
    const recentList = h('div', { class: 'hx-mc-recent' });
    const recentSec = h('div', { class: 'hx-mc-sec', hidden: true }, recentTitle, recentList);

    const rightCol = h('div', { class: 'hx-mc-right' }, startersSec, recentSec);

    const populateStarters = peek => {
      startersList.textContent = '';
      const starters = buildEmptyStarters({ facts, peek, courseTitle: state.courseTitle });
      for (const st of starters) {
        startersList.append(h('button', {
          type: 'button',
          class: 'hx-mc-starter',
          'data-tiph': st.label,
          'data-tipmd': `${st.prompt}\n\nClick to place in the composer without sending.`,
          onclick: () => fillComposerFromStarter(st.prompt),
        },
          h('span', { class: 'hx-mc-starter-t' }, st.label),
          h('span', { class: 'hx-mc-starter-p' }, st.prompt),
        ));
      }
    };
    populateStarters(null);

    const modelActions = UI.modelPageActions?.({ repo: state.chosenRepo, facts, status, sc });
    card.append(watermark, stateRow);
    if (modelActions) card.append(modelActions);
    card.append(h('div', { class: 'hx-mc-grid' }, leftCol, rightCol));
    logIn.textContent = '';
    logIn.append(card);

    // Enrich asynchronously with Course folder peek + recent talks for this model (no jump if still empty).
    const needPeek = !!(state.courseFolder || (state.course && state.course !== '_open'));
    const peekPromise = needPeek
      ? rpcCall('harness.workspace.peek', { folder: state.courseFolder, course: state.course }).catch(() => null)
      : Promise.resolve(null);
    const listPromise = rpcCall('harness.sessions.list', {
      module: 'bistro',
      course: state.course === '_open' ? '_open' : (state.course || ''),
      limit: 24,
    }).catch(() => []);

    Promise.all([peekPromise, listPromise]).then(([peek, sessions]) => {
      if (state.disposed || seq !== state.emptyRenderSeq || !card.isConnected) return;
      if (peek?.entries?.length) {
        populateStarters(peek);
      }
      const all = Array.isArray(sessions) ? sessions : [];
      const needle = String(facts?.short_name || facts?.name || status?.name || '').toLowerCase();
      const baseNeedle = String(facts?.name || '').toLowerCase();
      const matching = needle
        ? all.filter(s => {
            const sm = String(s.model || '').toLowerCase();
            return sm && (sm === needle || sm === baseNeedle || sm.includes(baseNeedle) || needle.includes(sm));
          })
        : [];
      const chosen = (matching.length ? matching : all).slice(0, 4);
      if (chosen.length) {
        recentTitle.textContent = matching.length ? 'CONTINUE WITH THIS MODEL' : 'RECENT TALKS';
        recentList.textContent = '';
        for (const s of chosen) {
          recentList.append(h('button', {
            type: 'button',
            class: 'hx-mc-talk',
            'data-tiph': s.title || 'Untitled talk',
            'data-tipmd': formatTalkDockMd(s),
            onclick: () => open(s.id),
          },
            h('span', { class: 'hx-mc-talk-t' }, s.title || 'Untitled talk'),
            h('span', { class: 'hx-mc-talk-time' }, formatCompactTime(s.updated || s.created)),
          ));
        }
        recentSec.hidden = false;
      }
    });
  };

  const buildToolRow = (call, result = null) => {
    const details = h('details', { class: 'hx-tool' + (result?.is_error ? ' err' : '') });
    const nameEl = h('span', { class: 'hx-tool-name' }, call.name || 'tool');
    const argEl = h('span', { class: 'hx-tool-arg' }, summarizeToolArgs(call.arguments));
    const statEl = h('span', { class: 'hx-tool-stat' },
      result ? `${result.is_error ? 'err' : 'ok'}${result.elapsed_ms != null ? ` · ${result.elapsed_ms} ms` : ''}` : 'running…');
    const summary = h('summary', null, nameEl, argEl, statEl);
    const body = h('div', { class: 'hx-tool-body' });

    const updateBody = res => {
      body.textContent = '';
      body.append(
        h('div', { class: 'hx-tool-sec-label' }, 'ARGUMENTS'),
        h('pre', { class: 'hx-tool-pre' }, JSON.stringify(call.arguments || {}, null, 2)),
      );
      if (res) {
        details.classList.toggle('err', !!res.is_error);
        statEl.textContent = `${res.is_error ? 'err' : 'ok'}${res.elapsed_ms != null ? ` · ${res.elapsed_ms} ms` : ''}`;
        if (res.diff) {
          body.append(h('div', { class: 'hx-tool-sec-label' }, 'DIFF'), renderDiffPre(res.diff));
        }
        body.append(
          h('div', { class: 'hx-tool-sec-label' }, res.is_error ? 'ERROR' : 'RESULT'),
          h('pre', { class: 'hx-tool-pre' }, String(res.content || '')),
        );
      }
    };
    updateBody(result);
    details.append(summary, body);
    return { el: details, updateResult: updateBody };
  };

  const renderMarkdownInto = (target, rawText, { streaming = false } = {}) => {
    const preserved = new Map();
    target.querySelectorAll('.hx-code[data-art-sig]').forEach(node => {
      const sig = node.dataset.artSig;
      if (sig) preserved.set(sig, node);
    });
    const blocks = [];
    target.innerHTML = md(rawText || '', { blocks });
    target.querySelectorAll('p, li, blockquote, h1, h2, h3, h4, h5, h6').forEach(node => {
      if (!node.getAttribute('dir')) node.setAttribute('dir', 'auto');
    });
    enhanceCodeBlocks(target, blocks, { streaming, preserved });
    if (hasMath(rawText)) typeset(target);
  };

  const buildMessageNode = ({ role, content, reasoning = '', entryId = '', ts = '', usage = null, tools = [] }) => {
    const msgEl = h('article', { class: 'hx-msg ' + role, 'data-entry-id': entryId || '' });
    const who = role === 'user' ? 'YOU' : (state.modelLabel || 'ASSISTANT');
    const metaParts = [formatShortTime(ts)];
    if (usage?.tps) metaParts.push(`${Number(usage.tps).toFixed(1)} tok/s`);
    if (dflashUsage(usage)) metaParts.push(dflashUsage(usage));
    if (usage?.completion_tokens) metaParts.push(`${usage.completion_tokens} tok`);

    let rawMarkdown = String(content || '');

    const copyBtn = h('button', {
      type: 'button',
      class: 'b sm quiet',
      'data-tip': 'Copy raw Markdown',
      onclick: async () => {
        await copyTextExact(rawMarkdown);
        copyBtn.textContent = 'Copied';
        setTimeout(() => { copyBtn.textContent = 'Copy'; }, 1200);
      },
    }, 'Copy');

    const acts = h('div', { class: 'hx-msg-actions' }, copyBtn);
    if (state.sessionId && entryId) {
      const forkBtn = h('button', {
        type: 'button',
        class: 'b sm quiet',
        'data-tiph': 'Fork from here',
        'data-tipmd': 'Branch a named talk from this turn. Both branches stay saved as independent talks.',
        onclick: () => {
          if (acts.querySelector('.hx-fork-in')) return;
          const defaultTitle = `${state.title || 'Untitled talk'} · branch`;
          const inp = h('input', {
            class: 'hx-fork-in',
            type: 'text',
            value: defaultTitle,
            placeholder: 'Name this branch…',
            'aria-label': 'Fork name',
          });
          let done = false;
          const finish = async save => {
            if (done) return;
            done = true;
            inp.remove();
            forkBtn.hidden = false;
            if (!save) return;
            const title = inp.value.trim() || defaultTitle;
            try {
              const forked = await rpcCall('harness.sessions.fork', { id: state.sessionId, entry_id: entryId, title });
              toast({ kind: 'ok', text: `Forked "${forked.title || title}" (both branches kept)` });
              await open(forked.id);
            } catch (err) {
              toast({ kind: 'err', text: String(err?.message || err) });
            }
          };
          inp.addEventListener('keydown', ev => {
            if (ev.key === 'Enter') { ev.preventDefault(); finish(true); }
            else if (ev.key === 'Escape') { ev.preventDefault(); finish(false); }
          });
          inp.addEventListener('blur', () => finish(false));
          forkBtn.hidden = true;
          acts.append(inp);
          inp.focus();
          inp.select();
        },
      }, 'Fork from here');
      acts.append(forkBtn);
    }

    const metaEl = h('span', { class: 'hx-msg-meta' }, metaParts.filter(Boolean).join(' · '));
    const providerUsage = UI.turnUsage?.(usage);
    if (providerUsage) metaEl.append(providerUsage);
    msgEl.append(h('div', { class: 'hx-msg-h' }, h('span', { class: 'hx-msg-who' }, who), metaEl, acts));

    // Reasoning foldout
    let thinkEl = null, thinkBody = null;
    const ensureThink = () => {
      if (!thinkEl) {
        thinkBody = h('div', { class: 'hx-think-body' });
        thinkEl = h('details', { class: 'hx-think' }, h('summary', null, 'REASONING'), thinkBody);
        msgEl.insertBefore(thinkEl, toolsWrap);
      }
      return thinkBody;
    };

    const toolsWrap = h('div', { class: 'hx-tools-wrap' });
    const bodyEl = h('div', { class: 'hx-msg-body', dir: 'auto' });
    msgEl.append(toolsWrap, bodyEl);

    if (reasoning) ensureThink().textContent = reasoning;
    for (const pair of tools) {
      toolsWrap.append(buildToolRow(pair.call, pair.result).el);
    }
    if (role === 'user') {
      bodyEl.textContent = rawMarkdown;
    } else if (rawMarkdown) {
      renderMarkdownInto(bodyEl, rawMarkdown, { streaming: false });
    }

    // In-place live updaters (zero layout flash / no unmount while streaming)
    const toolRows = new Map();
    let rafPending = false;
    let streamTextBuf = rawMarkdown;
    let streamReasonBuf = reasoning;

    const flushStream = () => {
      rafPending = false;
      rawMarkdown = streamTextBuf;
      renderMarkdownInto(bodyEl, streamTextBuf, { streaming: true });
      scrollIfFollowing();
    };

    const scheduleFlush = () => {
      if (rafPending) return;
      rafPending = true;
      if (typeof requestAnimationFrame === 'function' && !document.hidden) {
        requestAnimationFrame(flushStream);
      } else {
        setTimeout(flushStream, 16);
      }
    };

    return {
      el: msgEl,
      appendReasoning(delta) {
        streamReasonBuf += delta;
        ensureThink().textContent = streamReasonBuf;
        scrollIfFollowing();
      },
      appendText(delta) {
        streamTextBuf += delta;
        rawMarkdown = streamTextBuf;
        // Flush immediately when a closing artifact tag arrives so unfenced HTML/SVG renders without delay.
        if (/<\/(?:html|svg)\s*>/i.test(delta)) {
          flushStream();
        } else {
          scheduleFlush();
        }
      },
      addToolCall(call) {
        const row = buildToolRow(call, null);
        toolRows.set(call.id, row);
        toolsWrap.append(row.el);
        scrollIfFollowing();
      },
      setToolResult(res) {
        const row = toolRows.get(res.call_id);
        if (row) row.updateResult(res);
        else toolsWrap.append(buildToolRow({ id: res.call_id, name: res.name, arguments: {} }, res).el);
        scrollIfFollowing();
      },
      setUsage(u) {
        const parts = [formatShortTime(Date.now() / 1000)];
        if (u?.tps) parts.push(`${Number(u.tps).toFixed(1)} tok/s`);
        if (dflashUsage(u)) parts.push(dflashUsage(u));
        if (u?.completion_tokens) parts.push(`${u.completion_tokens} tok`);
        metaEl.textContent = parts.filter(Boolean).join(' · ');
        const providerUsage = UI.turnUsage?.(u);
        if (providerUsage) metaEl.append(providerUsage);
      },
      finalize(finalEntryId) {
        if (finalEntryId) msgEl.dataset.entryId = finalEntryId;
        rawMarkdown = streamTextBuf;
        renderMarkdownInto(bodyEl, streamTextBuf, { streaming: false });
        scrollIfFollowing();
      },
    };
  };

  // Render full transcript from session JSONL records.
  const renderRecords = records => {
    logIn.textContent = '';
    if (!records?.length) {
      renderEmpty();
      return;
    }
    let pendingReason = '';
    let pendingTools = [];
    const callById = new Map();

    const flushPendingAssistant = (rec = null) => {
      if (!rec && !pendingReason && !pendingTools.length) return;
      const node = buildMessageNode({
        role: 'assistant',
        content: rec ? (rec.content || '') : '',
        reasoning: pendingReason,
        entryId: rec?.id || '',
        ts: rec?.ts || '',
        usage: rec?.usage || null,
        tools: pendingTools,
      });
      logIn.append(node.el);
      pendingReason = '';
      pendingTools = [];
      callById.clear();
    };

    for (const r of records) {
      if (r.type === 'user') {
        flushPendingAssistant(null);
        const uNode = buildMessageNode({ role: 'user', content: r.content || '', entryId: r.id, ts: r.ts });
        logIn.append(uNode.el);
      } else if (r.type === 'reasoning') {
        pendingReason = pendingReason ? `${pendingReason}\n\n${r.content || ''}` : (r.content || '');
      } else if (r.type === 'tool_call') {
        const pair = { call: { id: r.call_id || r.id, name: r.name, arguments: r.arguments || {} }, result: null };
        pendingTools.push(pair);
        callById.set(pair.call.id, pair);
      } else if (r.type === 'tool_result') {
        const pair = callById.get(r.call_id);
        if (pair) pair.result = r;
        else pendingTools.push({ call: { id: r.call_id || r.id, name: r.name, arguments: {} }, result: r });
      } else if (r.type === 'assistant') {
        if (r.finish_reason === 'tool_calls' && !r.content) continue;
        flushPendingAssistant(r);
      } else if (r.type === 'compaction') {
        logIn.append(h('div', { class: 'hx-status-line' },
          `Context compacted (${r.tokens_before || '?'} → ${r.tokens_after || '?'} tokens)`));
      }
    }
    flushPendingAssistant(null);
    state.follow.mode = 'following';
    log.scrollTop = log.scrollHeight;
    syncJumpBtn();
  };

  // Inline permission prompt inside the transcript.
  const promptInlineApproval = ask => new Promise(resolve => {
    const box = h('div', { class: 'hx-ask', role: 'alertdialog', 'aria-label': ask.title || 'Permission request' });
    const btns = h('div', { class: 'hx-ask-btns' });
    const done = (allow, always, label) => {
      btns.replaceWith(h('div', { class: 'hx-ask-done' }, label));
      resolve({ allow, always });
    };
    btns.append(
      h('button', { type: 'button', class: 'b sm primary', onclick: () => done(true, false, 'Allowed once') }, 'Allow once'),
      h('button', { type: 'button', class: 'b sm', onclick: () => done(true, true, 'Allowed for this talk') }, 'Allow for this talk'),
      h('button', { type: 'button', class: 'b sm stop', onclick: () => done(false, false, 'Denied') }, 'Deny'),
    );
    box.append(
      h('div', { class: 'hx-ask-head' },
        h('span', { class: 'hx-ask-title' }, ask.title || 'PERMISSION REQUIRED'),
        h('span', { class: 'hx-ask-sum' }, ask.summary || ''),
      ),
      ask.detail ? (ask.tool === 'edit_file' ? renderDiffPre(ask.detail) : h('pre', { class: 'hx-ask-detail' }, ask.detail)) : null,
      btns,
    );
    logIn.append(box);
    scrollIfFollowing();
  });

  // ── Settings restore (shared by open(id) and "Use these settings") ───────────────────────────────────────
  const applySettings = (snapshot, modelSpec = null, sessionMeta = null) => {
    if (snapshot && typeof snapshot === 'object') {
      const gen = (snapshot.gen && typeof snapshot.gen === 'object') ? snapshot.gen : {};
      const nextReason = snapshot.reasoning ?? gen.reasoning;
      if (['auto', 'on', 'off'].includes(nextReason)) state.reasoning = nextReason;
      if (typeof snapshot.tools_enabled === 'boolean') state.toolsEnabled = snapshot.tools_enabled;
      if (snapshot.tools && typeof snapshot.tools === 'object') state.toolPerms = { ...snapshot.tools };
      if (Number(snapshot.max_rounds) > 0) state.maxRounds = Number(snapshot.max_rounds);
      if ('agent' in snapshot) state.agentId = snapshot.agent || null;
      drawReason();
      drawAgentBtn();
      drawToolsBtn();
      apply?.(snapshot, modelSpec, sessionMeta);
    }
  };

  const maybeRenderModelMismatchBar = modelSpec => {
    if (!modelSpec || typeof modelSpec !== 'object') return;
    const talkRepo = String(modelSpec.repo || modelSpec.repo_id || modelSpec.short_name || '').trim();
    const talkName = String(modelSpec.short_name || modelSpec.name || talkRepo.split('/').pop() || '').trim();
    if (!talkName) return;
    const loadedRepo = state.modelStatus?.loaded ? String(state.modelStatus.repo || '').trim() : '';
    const loadedName = state.modelStatus?.loaded ? String(state.modelStatus.name || loadedRepo.split('/').pop() || '').trim() : '';
    const sameModel = loadedRepo && (loadedRepo === talkRepo || loadedName === talkName);
    if (sameModel) return;

    const noteParts = [talkName];
    if (modelSpec.precision && modelSpec.precision !== 'keep') noteParts.push(modelSpec.precision);
    const barEl = h('div', { class: 'hx-restore-bar' },
      h('span', { class: 'hx-restore-t' }, `Ran on ${noteParts.join(' · ')}`),
      h('button', {
        type: 'button',
        class: 'b sm',
        onclick: () => {
          onOfferLoad?.(modelSpec);
          window.dispatchEvent(new CustomEvent('bistro:offer-load', { detail: { model_spec: modelSpec } }));
        },
      }, 'Load setup'),
      h('button', {
        type: 'button',
        class: 'hx-restore-x',
        'aria-label': 'Dismiss',
        onclick: () => barEl.remove(),
      }, '×'),
    );
    logIn.prepend(barEl);
  };

  // ── Public operations: open, fresh, send, stop ───────────────────────────────────────────────────────────
  async function open(id) {
    if (!id) return fresh();
    try {
      const data = await rpcCall('harness.sessions.read', { id });
      state.sessionId = data.id || id;
      state.title = data.title || 'Untitled talk';
      state.records = data.records || [];
      if (data.model_spec?.short_name) state.modelLabel = data.model_spec.short_name;
      if (data.settings && Object.keys(data.settings).length) {
        applySettings(data.settings, data.model_spec || null, data);
      }
      renderRecords(state.records);
      maybeRenderModelMismatchBar(data.model_spec);
      statusLine.textContent = '';
      notifyTalkChanged({ action: 'open', sessionId: state.sessionId, title: state.title });
      onChange?.({ action: 'open', sessionId: state.sessionId, title: state.title, settings: data.settings, model_spec: data.model_spec });
    } catch (err) {
      toast({ kind: 'err', text: String(err?.message || err) });
    }
  }

  function fresh() {
    if (state.running) stop();
    state.sessionId = null;
    state.title = '';
    state.records = [];
    statusLine.textContent = '';
    renderEmpty();
    notifyTalkChanged({ action: 'fresh', sessionId: null });
    onChange?.({ action: 'fresh', sessionId: null });
    ta.focus();
  }

  async function stop() {
    if (state.abortCtrl) {
      try { state.abortCtrl.abort(); } catch { /* noop */ }
      state.abortCtrl = null;
    }
    if (state.sessionId) {
      rpcCall('harness.chat.stop', { session_id: state.sessionId }).catch(() => {});
    } else {
      rpcCall('harness.chat.stop', {}).catch(() => {});
    }
    setRunning(false);
    statusLine.textContent = 'Stopped.';
  }

  async function send(textInput = null, attInput = null) {
    const rawText = (textInput !== null ? String(textInput) : ta.value).trim();
    const atts = Array.isArray(attInput) ? attInput : [...state.attachments];
    if (!rawText && !atts.length) return;
    if (rawText === '/new') {
      ta.value = '';
      fresh();
      return;
    }
    if (state.running) {
      toast({ text: 'Still answering · press STOP first' });
      return;
    }
    if (textInput === null) {
      ta.value = '';
      state.attachments = state.attachments.filter(a => a.kind === 'folder');
      drawAttachments();
    }

    if (logIn.firstChild?.classList?.contains('hx-mc') || logIn.firstChild?.classList?.contains('hx-empty')) {
      logIn.textContent = '';
    }

    // Re-arm follow on new user submit.
    state.follow.mode = 'following';
    state.follow.atEnd = true;
    jumpBtn.hidden = true;

    const ext = settings() || {};
    if (ext.repo) state.modelLabel = String(ext.repo).split('/').pop() || state.modelLabel;

    // Optimistic user bubble + live assistant bubble.
    const userNode = buildMessageNode({ role: 'user', content: rawText, ts: Date.now() / 1000 });
    const asstNode = buildMessageNode({ role: 'assistant', content: '', ts: Date.now() / 1000 });
    logIn.append(userNode.el, asstNode.el);
    scrollIfFollowing();

    const mergedTools = { ...(ext.tools || {}), ...state.toolPerms };
    const modelCanTools = state.modelFacts ? Boolean(state.modelFacts.tools || state.modelFacts.tool_format) : true;
    const turnSettings = {
      ...ext,
      reasoning: state.modelFacts && !state.modelFacts.reasoning ? 'off' : state.reasoning,
      tools: mergedTools,
      tools_enabled: modelCanTools ? state.toolsEnabled : false,
      max_rounds: state.maxRounds,
      agent: state.agentId || ext.agent || null,
      course: state.course && state.course !== '_open' ? state.course : (ext.course || ''),
      cwd: state.courseFolder || ext.cwd || '',
    };

    const ctrl = new AbortController();
    state.abortCtrl = ctrl;
    setRunning(true);
    statusLine.textContent = 'Thinking…';

    try {
      const res = await rpcCall('harness.chat.send', {
        session_id: state.sessionId,
        message: rawText,
        attachments: atts,
        settings: turnSettings,
      }, {
        signal: ctrl.signal,
        onAsk: ask => promptInlineApproval(ask),
        onData: ev => {
          if (!ev || typeof ev !== 'object') return;
          if (ev.type === 'session' && ev.id) {
            state.sessionId = ev.id;
            if (!state.title) state.title = rawText.slice(0, 56) || 'New talk';
            notifyTalkChanged({ action: 'session', sessionId: state.sessionId, title: state.title });
          } else if (ev.type === 'status') {
            statusLine.textContent = ev.text || '';
          } else if (ev.type === 'reasoning') {
            asstNode.appendReasoning(ev.delta || '');
          } else if (ev.type === 'text') {
            asstNode.appendText(ev.delta || '');
          } else if (ev.type === 'tool_call') {
            asstNode.addToolCall(ev.call);
            statusLine.textContent = `Running ${ev.call?.name || 'tool'}…`;
          } else if (ev.type === 'tool_result') {
            asstNode.setToolResult(ev.result);
          } else if (ev.type === 'candidates') {
            onChange?.({ action: 'candidates', candidates: ev });
            window.dispatchEvent(new CustomEvent('bistro:candidates', { detail: ev }));
          } else if (ev.type === 'usage') {
            asstNode.setUsage(ev);
            if (ev.tps) statusLine.textContent = [`${ev.completion_tokens || 0} tok`,
              `${Number(ev.tps).toFixed(1)} tok/s`, dflashUsage(ev)].filter(Boolean).join(' · ');
          }
        },
      });
      if (res?.session_id) state.sessionId = res.session_id;
      asstNode.finalize(res?.entry_id || '');
      notifyTalkChanged({ action: 'turn_end', sessionId: state.sessionId, entryId: res?.entry_id || '' });
      onChange?.({ action: 'turn_end', sessionId: state.sessionId, entryId: res?.entry_id || '' });
    } catch (err) {
      if (ctrl.signal.aborted) {
        asstNode.finalize('');
      } else {
        const msg = err?.message || String(err);
        const act = err?.action ? ` ${err.action}` : '';
        statusLine.textContent = msg + act;
        toast({ kind: 'err', text: msg + act });
      }
    } finally {
      if (state.abortCtrl === ctrl) state.abortCtrl = null;
      setRunning(false);
    }
  }

  // ── Composer bar interactions ────────────────────────────────────────────────────────────────────────────
  attachBtn.onclick = async () => {
    const canVision = Boolean(state.modelFacts?.vision);
    const canAudio = Boolean(state.modelFacts?.audio);
    const modelName = state.modelFacts?.short_name || state.modelFacts?.name || state.modelStatus?.name || 'This model';
    const media = [canVision ? 'images' : '', canAudio ? 'audio' : ''].filter(Boolean).join(' or ');
    const picked = await pickPaths({
      mode: 'any',
      multiple: true,
      message: media ? `Attach files, folders, or ${media}` : 'Attach text files or folders',
    }).catch(() => []);
    if (!picked?.length) return;

    const allowedPaths = [];
    let rejectedImages = 0, rejectedAudio = 0;
    for (const p of picked) {
      if (!canVision && IMAGE_EXT_RE.test(String(p || ''))) rejectedImages++;
      else if (!canAudio && AUDIO_EXT_RE.test(String(p || ''))) rejectedAudio++;
      else allowedPaths.push(p);
    }
    if (rejectedImages > 0) toast({ kind: 'err', text: `${modelName} does not read images — attach text files or folders instead.` });
    if (rejectedAudio > 0) toast({ kind: 'err', text: `${modelName} does not read audio — attach text files or folders instead.` });
    if (!allowedPaths.length) return;

    try {
      const r = await api('/api/attach', { paths: allowedPaths });
      let rejectedFromApi = 0;
      for (const it of (r?.items || [])) {
        if (it.kind === 'missing') continue;
        if (!canVision && (it.kind === 'image' || IMAGE_EXT_RE.test(String(it.path || it.name || '')))) {
          rejectedFromApi++; continue;
        }
        if (!canAudio && (it.kind === 'audio' || AUDIO_EXT_RE.test(String(it.path || it.name || '')))) {
          rejectedFromApi++; continue;
        }
        if (!state.attachments.some(x => x.path === it.path)) state.attachments.push(it);
      }
      if (rejectedFromApi > 0 && rejectedImages === 0 && rejectedAudio === 0) {
        toast({ kind: 'err', text: `${modelName} does not advertise that media input — attach text files or folders instead.` });
      }
      drawAttachments();
    } catch (err) {
      toast({ kind: 'err', text: String(err?.message || err) });
    }
  };

  agentBtn.onclick = () => {
    const list = h('div', { class: 'hx-ag-list', style: { width: '21rem' } });
    const addRow = a => {
      const active = (a ? a.id : null) === (state.agentId || null);
      const b = h('button', {
        type: 'button',
        class: 'hx-ag-item',
        'aria-current': String(active),
        onclick: async () => {
          closePop();
          state.agentId = a ? a.id : null;
          drawAgentBtn();
          api('/api/agents', { op: 'activate', id: state.agentId || '' }).catch(() => {});
        },
      },
        h('span', { class: 'hx-ag-item-glyph', style: { color: a ? a.color : 'var(--nx-sepia)' } }, a ? a.glyph : '◇'),
        h('span', { style: { minWidth: 0 } },
          h('div', { class: 'hx-ag-item-name' }, a ? a.name : 'No agent (default harness)'),
          h('div', { class: 'hx-ag-item-sub' }, a ? (a.description || 'Custom agent') : 'Built-in workspace, shell, web & memory tools'),
        ),
      );
      list.append(b);
    };
    addRow(null);
    state.agents.forEach(addRow);
    list.append(h('button', {
      type: 'button',
      class: 'b sm',
      style: { marginTop: '.35rem' },
      onclick: () => {
        closePop();
        agentEditor(state.agentId || '', {
          rpcCall,
          agentsList: state.agents,
          onSaved: ({ agent, agents, activated }) => {
            if (Array.isArray(agents)) state.agents = agents;
            if (activated && agent?.id) state.agentId = agent.id;
            drawAgentBtn();
          },
        });
      },
    }, 'Manage agents…'));
    popover(agentBtn, 'AGENTS', list, { width: 360 });
  };

  // Single home for tool permissions: opens the TOOLS section in BISTRO's rail (no duplicate menu).
  toolsBtn.onclick = () => {
    if (typeof UI.openSection === 'function') {
      UI.openSection('bistro', 'n-tools');
    } else {
      window.dispatchEvent(new CustomEvent('bistro:open-section', { detail: { module: 'bistro', section: 'n-tools' } }));
    }
  };

  moreBtn.onclick = () => {
    const sid = state.sessionId;
    menu(moreBtn, [
      { head: 'Talk' },
      { label: 'New talk', run: () => fresh() },
      sid ? { label: 'Export Markdown (.md)', run: () => exportAndDownload(rpcCall, sid, 'md') } : null,
      sid ? { label: 'Export HTML (.html)', run: () => exportAndDownload(rpcCall, sid, 'html') } : null,
      sid ? { label: 'Export JSONL (.jsonl)', run: () => exportAndDownload(rpcCall, sid, 'jsonl') } : null,
      sid ? { label: 'Fork this talk', run: async () => {
        const forked = await rpcCall('harness.sessions.fork', { id: sid }).catch(err => { toast({ kind: 'err', text: String(err?.message || err) }); return null; });
        if (forked?.id) open(forked.id);
      } } : null,
      { label: 'Open agent editor…', run: () => agentEditor(state.agentId || '', { rpcCall, agentsList: state.agents }) },
    ].filter(Boolean));
  };

  sendStopBtn.onclick = () => { if (state.running) stop(); else send(); };
  ta.addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      if (!state.running) send();
    }
  });

  // ── External event listeners & reactive model sync ───────────────────────────────────────────────────────
  const onExternalRenamed = ev => {
    if (ev?.detail?.id && ev.detail.id === state.sessionId) {
      state.title = ev.detail.title || state.title;
    }
  };
  const onExternalApply = ev => {
    const d = ev?.detail || {};
    if (d.settings) applySettings(d.settings, d.model_spec || null, d.session || null);
  };
  const onExternalModel = ev => {
    const repo = ev?.detail?.repo || ev?.detail?.id || '';
    syncModelCapabilities(repo ? { repo } : null);
  };
  const onExternalCourse = ev => {
    const d = ev?.detail || {};
    state.course = d.id || '';
    state.courseTitle = d.title || '';
    state.courseFolder = d.folder || '';
    drawToolsBtn();
    if (!state.records.length && !state.sessionId) renderEmpty();
  };

  window.addEventListener('bistro:talk-renamed', onExternalRenamed);
  window.addEventListener('bistro:apply-settings', onExternalApply);
  window.addEventListener('bistro:model', onExternalModel);
  window.addEventListener('bistro:course', onExternalCourse);

  let stopEngineEffect = null;
  if (watchTopics) {
    stopEngineEffect = effect(() => {
      const eng = topic('engine').value;
      const ws = topic('workspace').value;
      const ld = topic('load').value;
      state.loadTopic = ld && typeof ld === 'object' ? ld : null;
      const wsRepo = ws?.repo || ws?.id || '';
      if (wsRepo) state.chosenRepo = wsRepo;
      if (eng && typeof eng === 'object' && 'loaded' in eng) {
        syncModelCapabilities({ status: eng, repo: eng.loaded ? eng.repo : wsRepo });
      } else if (wsRepo) {
        syncModelCapabilities({ repo: wsRepo });
      } else if (!state.records.length && !state.sessionId) {
        renderEmpty();
      }
    });
  }

  adaptComposerToModel();
  renderEmpty();
  syncModelCapabilities();

  const setCourse = (id, folder = '', title = '') => {
    state.course = id || '';
    state.courseFolder = folder || '';
    state.courseTitle = title || '';
    drawToolsBtn();
    if (!state.records.length && !state.sessionId) renderEmpty();
  };

  const dispose = () => {
    state.disposed = true;
    stop();
    stopEngineEffect?.();
    log.removeEventListener('wheel', onWheel);
    log.removeEventListener('touchmove', onTouchMove);
    log.removeEventListener('keydown', onKeyDownLog);
    log.removeEventListener('scroll', onScroll);
    window.removeEventListener('bistro:talk-renamed', onExternalRenamed);
    window.removeEventListener('bistro:apply-settings', onExternalApply);
    window.removeEventListener('bistro:model', onExternalModel);
    window.removeEventListener('bistro:course', onExternalCourse);
  };

  return {
    open,
    fresh,
    send,
    stop,
    setCourse,
    applySettings,
    refreshModel: () => syncModelCapabilities(),
    el,
    dispose,
  };
}
