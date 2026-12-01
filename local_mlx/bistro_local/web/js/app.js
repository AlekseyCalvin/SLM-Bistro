// Boot: schema → store → frame → the open module. Only the open module is in the page; switching disposes the last.
import { S, index, indexContainers, startTimers, run, trigger, set, get, type, h, api, store, esc } from './core.js';
import './map.js';   // 3-D maps and the data-nx-send bridge for the interpretability instruments
import { UI, NATIVE, initTips, toast, mountFrame, selectTab, drawBars, mountModule, resultStage, openDialog, closeDialog, busy, closePop, applyView, VIEW, fitRail, attachSplitters, confirmAction } from './ui.js';
import { chatStage, CHAT } from './chat.js';
import { inShell, oldShell } from './native.js';
import { mountAtelier, atelierBar } from './atelier.js';
import { mountSalon } from './salon.js';
import { mountAthanor } from './athanor.js';
import { mountTerm } from './term.js';
import { mountComponents } from './components.js';
import { cardButton } from './card.js';
import { initRoles } from './roles.js';
import { mountLoading } from './loading.js';
import { installModules } from './modules.js';
import { atelierFrame } from './atelier_frame.js';
import { mountCalm } from './calm.js';
import { mountModelPanel } from './model_panel.js';
import { mountColabStart } from './colab_start.js';
import { installBistro } from './bistro.js';
import { installPicker } from './picker.js';
import { restoreValues, remember } from './remember.js';
import { mountMachineTelemetry } from './compute.js';

const $ = s => document.querySelector(s);
const sleep = ms => new Promise(r => setTimeout(r, ms));

async function ready() {
  const say = $('#boot span');
  for (let i = 0; ; i++) {
    try {
      const r = await (await fetch('/api/health')).json();
      if (r.ready) return;
      if (r.error) { say.textContent = r.error; say.classList.add('err'); }
      else if (i > 12) say.textContent = 'Reading the layout…';
    } catch { if (i > 20) say.textContent = 'Waiting for the host…'; }
    await sleep(i < 20 ? 150 : 400);
  }
}

let view = null;
function openModule(key, then) {
  const m = S.schema.modules.find(x => x.key === key) || S.schema.modules[0];
  if (UI.mod !== m.key || !view) {
    closePop();
    view?.dispose();
    UI.mod = m.key;
    store('mod', m.key);
    selectTab(m.key);
    drawBars(m.key);
    if (m.key === 'atelier') {   // drawn from the training registry, not from the Gradio layout
      const holder = h('div', { class: 'nx-mod' });
      const v0 = { root: holder, inner: null, dispose() { this.inner?.dispose(); }, open(k) { this.inner?.open(k); }, toggle() {} };
      view = v0;
      mountAtelier().then(v => { v0.inner = atelierFrame(v); if (view === v0 && holder.isConnected) { holder.replaceWith(v.root); v0.root = v.root; drawBars(m.key); attachSplitters(v.root, 'atelier'); fitRail(v.root); } });
    } else if (m.key === 'salon') { view = mountSalon(); drawBars(m.key); attachSplitters(view.root, 'salon');
    } else if (m.key === 'athanor') { view = mountAthanor(); drawBars(m.key); attachSplitters(view.root, 'athanor');
    } else view = mountModule(m.key, m.key === 'bistro' ? (UI.bistroStage || chatStage) : resultStage);
    $('#work').replaceChildren(view.root);
    attachSplitters(view.root, m.key, view.sc);
    fitRail(view.root);
    UI.view = view;
  }
  then?.(m, view);
}

UI.go = (mod, title) => openModule(mod, (m, v) => {
  if (!title) return;
  const s = m.sections.find(x => x.title === title || x.source === title);
  if (s) v.open(s.key);
});
UI.openSection = (mod, key) => openModule(mod, (m, v) => v.open(key));
UI.applyRecipe = (mod, name) => {
  const m = S.schema.modules.find(x => x.key === mod);
  const dd = m?.bar.find(i => type(i) === 'dropdown');
  const apply = m?.bar.find(i => type(i) === 'button' && get(i) === 'Apply');
  if (!dd || !apply) return;
  set(dd, name, { user: true });
  trigger(apply, 'click');
};

// the Menu's choices come from the library; after a path is remembered, rerun whatever fills it
function refreshMenu() {
  const menuId = +Object.keys(S.comps).find(k => S.comps[k].p.elem_id === 'nx-model-chooser');
  const fill = S.schema.deps.filter(d => d.out.includes(menuId) && d.back && d.tg.some(([t, ev]) => ev === 'tick' || ev === 'load'));
  for (const d of fill) run(d);
}

// a running agent asks before writing, running commands or Python; one card per request, wherever you are
function askCard(ask) {
  const box = h('div', { class: 'ask nx-askcard' });
  const answer = async (allow, always) => {
    box.remove();
    await api('/api/answer', { ask: ask.id, allow, always }).catch(e => toast({ kind: 'err', text: String(e.message) }));
  };
  box.append(
    h('div', { class: 'ask-h' }, (ask.agent ? ask.agent + ' · ' : '') + (ask.title || ask.tool || 'Permission')),
    ask.summary ? h('div', { class: 'ask-s' }, ask.summary) : null,
    ask.detail ? h('pre', null, ask.detail) : null,
    h('div', { class: 'ask-row' },
      h('button', { class: 'b sm primary', onclick: () => answer(true, false) }, 'Allow'),
      h('button', { class: 'b sm', onclick: () => answer(true, true), 'data-tip': `Allow ${ask.tool || 'this tool'} for the rest of this chat` }, 'Always'),
      h('span', { style: { flex: '1' } }),
      h('button', { class: 'b sm stop', onclick: () => answer(false, false) }, 'Deny')));
  $('#layer').append(box);
}

function keys() {
  document.addEventListener('keydown', e => {
    const mod = e.metaKey || e.ctrlKey;
    if (!mod) return;
    const n = +e.key;
    if (n >= 1 && n <= S.schema.modules.length && !e.shiftKey && !e.altKey) { e.preventDefault(); openModule(S.schema.modules[n - 1].key); return; }
    if (e.key === '\\') { e.preventDefault(); view?.toggle?.(); return; }
    if (e.key === ',') { e.preventDefault(); UI.go('manager'); return; }
    if (e.key === 'k') { e.preventDefault(); openModule('bistro', () => { const ta = document.querySelector('.comp-ta'); if (ta) { ta.value = '/'; ta.dispatchEvent(new Event('input')); ta.focus(); } }); }
  });
  // outside the app window a browser can't hand over real paths; keep it from navigating to the file
  document.addEventListener('dragover', e => { if (!inShell()) e.preventDefault(); });
  document.addEventListener('drop', e => {
    if (inShell()) return;
    e.preventDefault();
    toast({ text: oldShell() ? 'This SLM Bistro.app predates dropped files · rebuild it, or use Attach meanwhile'
                             : 'Dropped files reach the app only in the SLM Bistro window · use Attach here' });
  });
}

// the Space's component CSS, served once the host has read the layout; it sits between app.css and frame.css
function legacyCss() {
  const link = h('link', { rel: 'stylesheet', href: '/api/legacy.css' });
  document.querySelector('link[href="/web/frame.css"]').before(link);
  return new Promise(r => { link.onload = link.onerror = r; });
}

async function boot() {
  await ready();
  const css = legacyCss();
  const [schema, b] = await Promise.all([api('/api/schema'), api('/api/boot?session=' + S.session)]);
  index(schema);
  indexContainers();
  await restoreValues().catch(e => console.error('restore', e));   // remembered settings, then this session's live values
  for (const k in b.values || {}) if (S.comps[k]) S.val[+k] = b.values[k];
  CHAT.agents = b.agents || []; CHAT.agent = b.agent || null;
  if (b.view && Object.keys(b.view).length) { Object.assign(VIEW, b.view); }
  applyView();
  S.hooks = {
    toast, ask: askCard, busy, remember,
    open: eid => openDialog(eid), close: eid => closeDialog(eid),
    refreshMenu,
  };
  UI.atelierBar = into => atelierBar(into);
  UI.cardButton = cardButton;
  NATIVE.manager = [{ key: 'components', title: 'Components', before: 'Lifecycle', hint: 'Installed distributions and their sizes; optional packs to add or remove', build: mountComponents }];
  UI.bistro = await installBistro().catch(e => { console.error(e); return { native: false }; });
  UI.stopModules = installModules();
  if (UI.bistro?.native) {   // the page-drawn BISTRO rail replaces the Gradio one; modules.js keeps what it alone draws
    const mine = new Set(UI.bistro.sections.map(s => s.replace));
    NATIVE.bistro = [...UI.bistro.sections, ...(NATIVE.bistro || []).filter(n => !mine.has(n.replace))];
  }
  $('#bars').prepend($('#telem'));   // the band: telemetry over the model bar, the notes dock beside both
  initTips();
  initRoles(confirmAction);
  UI.picker = true;   // set before the first drawBars, which leaves out the two buttons the picker replaces
  mountFrame(k => openModule(k));
  UI.stopMachineTelemetry = mountMachineTelemetry($('#mast'));
  installPicker();
  mountTerm();
  UI.stopLoading = mountLoading();
  openModule(store('mod') || 'bistro');
  UI.modelPanel = mountModelPanel({ toast });
  mountColabStart();
  startTimers();
  mountCalm();
  for (const d of S.schema.deps) if (d.tg.some(([, ev]) => ev === 'load')) run(d);
  keys();
  // after the first painted frame; a background window gets no frames, so a timer stands in
  let done = false;
  const reveal = () => {
    if (done) return; done = true;
    document.documentElement.classList.add('nx-shown');
    const bt = $('#boot'); bt.classList.add('done'); setTimeout(() => bt.remove(), 400);
  };
  const shown = () => { requestAnimationFrame(() => requestAnimationFrame(reveal)); setTimeout(reveal, 160); };
  Promise.all([css, document.fonts?.ready]).then(shown);
}

boot().catch(e => {
  console.error(e);
  const say = $('#boot span');
  if (say) { say.textContent = String(e.message || e); say.classList.add('err'); }
});
