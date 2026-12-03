// The frame: masthead, telemetry, tabs, context bars, module workbenches, dialogs, popovers, hover text, toasts.
import { S, h, get, set, prop, type, watch, trigger, apply, run, api, esc, store, debounce, ICON, equal, shown } from './core.js';
import { scope, field, control, choices, isWide, label, patchHTML, shortLabel, openList, closeList, displayText, persistTaHeight } from './controls.js';
import { tipHTML, hasMath, typeset } from './md.js';
import { sectionSigil, glyph, DIALOG } from './sigils.js';
import { signal, el, bind, each, effect, topic } from './rx.js';
import { loadNotes, noteFor, shortcutKeys } from './notes.js';
import { NAMES } from './jsonform.js';
import { mountOpenRouterPopover } from './openrouter.js';

const $ = s => document.querySelector(s);
const textOf = html => { const d = document.createElement('div'); d.innerHTML = html || ''; return d.textContent.trim(); };
const byElem = eid => +Object.keys(S.comps).find(k => S.comps[k].p.elem_id === eid);
import { mountTelemetry } from './telemetry.js';
export const UI = { mod: null, views: {}, dialogs: new Map(), chat: null };
// sections drawn natively into a module's rail: { mod: [{ key, title, hint, before, build(host, scope) }] }
export const NATIVE = {};

export { indexContainers, shown } from './core.js';

// ── hover text ────────────────────────────────────────────────────────────────────────────────────────────────
let tipTimer = null, tipFor = null;
export function initTips() {
  const tip = $('#tip');
  let pinned = false;
  const hide = () => { clearTimeout(tipTimer); pinned = false; tipFor = null; tip.classList.remove('on', 'pin'); };
  const position = target => {
    const r = target.getBoundingClientRect(), tr = tip.getBoundingClientRect(), pad = 10;
    tip.style.left = Math.max(pad, Math.min(r.left, innerWidth - tr.width - pad)) + 'px';
    tip.style.top = Math.max(pad, Math.min(r.bottom + pad, innerHeight - tr.height - pad)) + 'px';
  };
  const show = target => {
    const note = noteFor(target), rawMd = note?.md || target.dataset.tipmd;
    const greek = { α: '\\alpha', β: '\\beta', Δ: '\\Delta', λ: '\\lambda', ρ: '\\rho' };
    const md = rawMd?.replace(/\*\*([A-Za-zαβΔλρ])\*\*/g, (_, v) => '$' + (greek[v] || v) + '$');
    const plain = target.dataset.tip || target.dataset.tip2, keys = shortcutKeys(target);
    if (!md && !plain && !keys.length) return false;
    const typical = note?.typical || target.dataset.tiprange;
    tip.innerHTML = (md ? tipHTML(md) : plain ? `<p>${esc(plain)}</p>` : '')
      + (typical ? `<div class="tt-range">${tipHTML(note?.typical && !/^Typical:/i.test(typical) ? 'Typical: ' + typical : typical)}</div>` : '')
      + (note?.source ? `<div class="tt-source">${tipHTML(/^Source:/i.test(note.source) ? note.source : 'Source: ' + note.source)}</div>` : '')
      + (keys.length ? `<div class="tt-keys">${keys.map(k => /^[A-Za-z0-9]$/.test(k) ? `<span class="kc">${esc(k)}</span>` : esc(k)).join(' ')}</div>` : '');
    tip.scrollTop = 0; tip.scrollLeft = 0;
    typeset(tip);
    tip.classList.add('on'); position(target);
    // KaTeX and fonts can change the card height after its first placement.
    loadNotes().then(() => { if (tipFor === target && tip.classList.contains('on')) position(target); });
    return true;
  };
  const targetOf = e => {
    let n = e.target.closest?.('[data-note],[data-note-id],[data-tipmd],[data-tip],[data-tip2],[data-keys],[title]');
    if (n?.hasAttribute('title') && !n.closest('.nx-list') && n.tagName !== 'IFRAME') {
      if (n.title) n.dataset.tip2 = n.title;
      n.removeAttribute('title');
    }
    if (n?.dataset.keys && !shortcutKeys(n).length && !n.dataset.tipmd && !n.dataset.tip && !n.dataset.note && !n.dataset.noteId) return null;
    return n;
  };
  document.addEventListener('mouseover', e => {
    if (pinned || tip.contains(e.target)) return;
    const n = targetOf(e);
    if (n === tipFor) return;
    clearTimeout(tipTimer); tip.classList.remove('on'); tipFor = n;
    if (n) tipTimer = setTimeout(() => show(n), n.closest('.nx-rail') ? 450 : 320);
  });
  document.addEventListener('click', e => {
    if (tip.contains(e.target)) { pinned = true; tip.classList.add('pin'); return; }
    const n = targetOf(e);
    if (pinned) { hide(); return; }
    if (n && !e.target.closest('button,a,input,select,textarea,summary,label')) {
      clearTimeout(tipTimer); tipFor = n;
      if (show(n)) { pinned = true; tip.classList.add('pin'); }
    } else hide();
  });
  document.addEventListener('keydown', e => { if (e.key === 'Escape') hide(); });
  document.addEventListener('scroll', () => { if (!pinned) hide(); }, true);
  loadNotes();
}

// ── toasts ────────────────────────────────────────────────────────────────────────────────────────────────────
// The stack is a signal; #toasts renders it through a keyed list, so adding or closing a toast touches only that node.
const toasts = signal([]);
let toastSeq = 0, toastsBound = false;
const closeToast = id => toasts.update(a => a.filter(t => t.id !== id));
export function toast({ kind = 'info', title = '', text = '', ms }) {
  if (!toastsBound) {
    toastsBound = true;
    bind($('#toasts'), each(() => toasts.value, t => t.id, t => el('div', { class: 'nx-toast ' + (t.kind === 'err' ? 'err' : t.kind === 'ok' ? 'ok' : '') },
      t.title ? el('b', null, t.title) : null, t.text, el('button', { html: '\u00d7', onclick: () => closeToast(t.id) }))));
  }
  const id = ++toastSeq;
  toasts.update(a => [...a, { id, kind, title, text }].slice(-4));
  setTimeout(() => closeToast(id), ms ?? (kind === 'err' ? 12000 : 5000));
}

// ── masthead, telemetry, tabs ─────────────────────────────────────────────────────────────────────────────────
export function mountFrame(onTab) {
  const mastId = +Object.keys(S.comps).find(k => (S.comps[k].p.elem_classes || []).includes('nx-mast-wrap'));
  const mast = $('#mast');
  mast.innerHTML = get(mastId) || '';
  const icons = byElem('nx-acct');
  const slot = () => mast.querySelector('#nx-icon-slot');
  const drawIcons = () => { const s = slot(); if (s) patchHTML(s, get(icons) || ''); };
  drawIcons(); watch(icons, drawIcons);
  mast.addEventListener('click', e => {
    const b = e.target.closest('[data-pop]');
    if (b) openPop(b.dataset.pop, b);
  });
  const tbox = $('#telem');
  UI.stopTelemetry = mountTelemetry(tbox, { onBackend: anchor => window.dispatchEvent(new CustomEvent('bistro:backend', { detail: { anchor } })) });
  tbox.addEventListener('click', () => openDialog('nx-monitor-dialog'));
  tbox.addEventListener('keydown', e => { if (['Enter', ' '].includes(e.key)) { e.preventDefault(); openDialog('nx-monitor-dialog'); } });
  // tabs: titles exactly as before
  const TAB_TITLES = {
    bistro: 'BISTRO · INFERENCE', atelier: 'ATELIER · TRAINING', salon: 'SALON · EVALUATION',
    sae: 'SAE · COANALYSIS', manifolds: 'MANIFOLDS · ⁿd 𝛭⨀n∂℮', nla: 'NLA · SHOW & TELL', athanor: 'ATHANOR · MERGE & WSP', manager: 'MANAGER',
  };
  const tabs = $('#tabs');
  for (const m of S.schema.modules) {
    const t = (m.title || TAB_TITLES[m.key] || m.key || '').replace(/^◉\s*/, '');
    const n = S.schema.modules.indexOf(m) + 1;
    const b = h('button', { class: 'nx-tab', role: 'tab', 'data-mod': m.key, 'aria-selected': 'false', 'data-keys': `⌘ ${n}` }, h('span', { class: 'nx-ring' }), t);
    b.onclick = () => onTab(m.key);
    tabs.append(b);
  }
  // the row scrolls only below ~1200 px: a fade marks the side that has more, so its edge never reads as a cut
  const edges = () => { const more = tabs.scrollWidth > tabs.clientWidth + 1;
    tabs.toggleAttribute('data-more-l', more && tabs.scrollLeft > 1);
    tabs.toggleAttribute('data-more-r', more && tabs.scrollLeft + tabs.clientWidth < tabs.scrollWidth - 1); };
  tabs.addEventListener('scroll', edges, { passive: true });
  const ro = new ResizeObserver(edges); ro.observe(tabs); tabs.querySelectorAll('.nx-tab').forEach(t => ro.observe(t));   // a tab narrows when its font arrives
  document.fonts?.addEventListener?.('loadingdone', edges);
}

const TAB_TITLES = {
  bistro: 'BISTRO · INFERENCE', atelier: 'ATELIER · TRAINING', salon: 'SALON · EVALUATION',
  sae: 'SAE · COANALYSIS', manifolds: 'MANIFOLDS · ⁿd 𝛭⨀n∂℮', nla: 'NLA · SHOW & TELL', athanor: 'ATHANOR · MERGE & WSP', manager: 'MANAGER',
};
export const moduleTitle = m => (m?.title || TAB_TITLES[m?.key] || m?.key || '').replace(/^◉\s*/, '');
export function selectTab(key) {
  document.querySelectorAll('.nx-tab').forEach(b => b.setAttribute('aria-selected', b.dataset.mod === key ? 'true' : 'false'));
  const row = document.getElementById('tabs'), on = row?.querySelector('.nx-tab[aria-selected="true"]');
  if (row && on && row.scrollWidth > row.clientWidth) {   // keep the selected tab inside the narrow-scrolling row
    const l = on.offsetLeft - row.offsetLeft, r = l + on.offsetWidth;
    if (l < row.scrollLeft) row.scrollLeft = l; else if (r > row.scrollLeft + row.clientWidth) row.scrollLeft = r - row.clientWidth;
  }
}

// ── context bars: Menu (model) · Course | Recipe ──────────────────────────────────────────────────────────────
const word = id => textOf(get(id)) || '';
let barScope = null;
export function drawBars(mod) {
  barScope?.dispose();
  barScope = scope();
  const sc = barScope;
  const m1 = $('#bar-model'), m2 = $('#bar-ctx');
  m1.textContent = ''; m2.textContent = '';
  const G = S.schema.globals;
  const modelId = G.model.find(i => prop(i, 'elem_id') === 'nx-model-chooser');
  sc.add(effect(() => { const w = topic('workspace').value; if (w?.repo || w?.id) set(modelId, w.repo || w.id, { fire: false }); }));
  const row = (ids, into) => {
    const grp = h('div', { class: 'nx-bar-grp' });
    for (const id of ids) {
      if (prop(id, 'elem_id') === 'nx-progress-action') continue; // Automatic helix replaces Activity.
      const t = type(id);
      if (t === 'html' && (prop(id, 'elem_classes') || []).includes('nx-context-word')) { into.append(h('span', { class: 'nx-bar-word' }, word(id))); continue; }
      if (t === 'button') {
        const eid = prop(id, 'elem_id') || '';
        // the picker (picker.js) carries ADD MODEL… and FILES… as its own entries (WORKSPACE 2.2.3)
        if (UI.picker && (eid === 'nx-search-action' || eid === 'nx-folder-action')) continue;
        const val = String(get(id) ?? prop(id, 'value') ?? '').trim();
        const marble = into === m1 && eid !== 'nx-load-action' && eid !== 'nx-unload-action' && (
          eid === 'nx-search-action' || eid === 'nx-folder-action' || eid === 'nx-setup-action' || /^(?:add model|find model|model|files)\b/i.test(val)
        );
        const b = control(id, sc, { sm: true, cls: marble ? 'nx-marble' : '' });
        if (eid === 'nx-load-action') {
          // Selecting in the picker can arrive as a workspace topic before the legacy change handler.
          const enableLoad = () => { b.disabled = !String(get(modelId) || '').trim(); };
          sc.watch(modelId, enableLoad);
          sc.watch(id, enableLoad);
          enableLoad();
        }
        grp.append(b);
      } else if (t === 'dropdown' || t === 'textbox') {
        const c = control(id, sc);
        const box = h('div', { class: 'nx-bar-ctl' + (t === 'dropdown' ? ' combo' : ''), 'data-cid': id }, c);
        const sync = () => { box.hidden = !shown(id); };
        sync(); sc.watch(id, sync);
        grp.append(box);
        if (prop(id, 'elem_id') === 'nx-model-chooser' && UI.cardButton) grp.append(UI.cardButton(() => get(id)));
        if (prop(id, 'elem_id') === 'nx-model-chooser') {
          const pill = h('span', { class: 'nx-model-state', hidden: true });
          c.append(pill);
          sc.add(effect(() => {
            const eng = topic('engine').value;   // the engine's receipt wins once it has spoken
            const runtime = eng && 'loaded' in eng ? (eng.loaded ? { repo: eng.repo, runtime: eng.backend, status: 'loaded' } : null) : topic('runtime').value;
            pill.hidden = !runtime?.repo;
            pill.textContent = runtime?.status === 'training' ? 'training' : runtime?.repo ? 'loaded' : '';
            pill.dataset.tip = [runtime?.repo, runtime?.runtime, runtime?.phase].filter(Boolean).join(' · ');
          }));
        }
      } else if (t !== 'markdown') {
        const c = control(id, sc);
        if (c) grp.append(c);
      }
    }
    into.append(grp);
    return grp;
  };
  row(G.model, m1);
  // 2026-11-19 (evening): no COURSE or PRESETS rows and no masthead slot. A Course scopes each module's record list
  // (BISTRO's talks); recipes sit at the head of each module's rail (railHead below).
  document.getElementById('nx-course-slot')?.remove();
  m2.hidden = !m2.childElementCount;
  window.dispatchEvent(new Event('bistro:bars'));
}

function courseSlot() {
  let slot = document.getElementById('nx-course-slot');
  const mast = document.querySelector('#mast .nx-mast'), tag = mast?.querySelector(':scope > .nx-tag');
  if (!slot && mast && tag) { slot = h('div', { id: 'nx-course-slot', class: 'nx-course-slot' }); mast.insertBefore(slot, tag); }
  return slot;
}

// shared RECIPE bar group: the word RECIPE, then CHOOSE… and SAVE… (same shape in every module)
export function recipeBar(into, { choose, save, tip = 'Starting points and saved recipes', compact = false, current = () => 'Defaults' } = {}) {
  if (compact) {   // the rail-head form: RECIPE, the current recipe's name as the chooser, + to save
    const pickBtn = h('button', { type: 'button', class: 'nx-rh-pick', 'aria-haspopup': 'menu', 'data-tiph': 'Recipe', 'data-tipmd': tip });
    const label = () => pickBtn.replaceChildren(h('span', null, current() || 'Defaults'), h('i', null, '▾'));
    pickBtn.onclick = () => choose(pickBtn);
    const saveBtn = h('button', { type: 'button', class: 'nx-icon-btn nx-rh-save', 'aria-label': 'Save as a recipe', 'data-tip': 'Save these settings as a recipe' }, '+');
    saveBtn.onclick = () => save(saveBtn);
    label();
    into.append(h('span', { class: 'nx-rh-w' }, 'Recipe'), pickBtn, saveBtn);
    return { pickBtn, saveBtn, label };
  }
  const b = (label, on, attrs = {}) => h('button', { type: 'button', class: 'b open', 'data-role': 'open', onclick: on, ...attrs }, label);
  const pickBtn = b('Choose…', () => choose(pickBtn), { 'data-tip': tip });
  const saveBtn = b('Save…', () => save(saveBtn), { 'data-tip': 'Save or save as a recipe' });
  into.append(h('span', { class: 'nx-bar-sep' }), h('span', { class: 'nx-bar-word' }, 'Recipe'), h('div', { class: 'nx-bar-grp' }, pickBtn, saveBtn));
  return { pickBtn, saveBtn };
}

function moduleRecipeBar(into, mod, m, { compact = false } = {}) {
  const dd = m.bar?.find(i => type(i) === 'dropdown');
  const applyBtn = m.bar?.find(i => type(i) === 'button' && get(i) === 'Apply');
  const feedbackId = m.bar.find(i => type(i) === 'markdown');
  if (!dd || !applyBtn) return;
  const applyDeps = S.trig.get(`${applyBtn}:click`) || [];
  const cids = applyDeps[0]?.out?.slice(1) || [];
  let cached = choices(dd).map(c => ({ name: c.v, builtin: c.v === 'Defaults' }));
  const syncDd = (res, nextVal) => {
    if (res?.recipes) cached = res.recipes;
    if (res?.choices) apply(dd, { __type__: 'update', choices: res.choices, ...(nextVal !== undefined ? { value: nextVal } : {}) });
    bar?.label?.();
  };
  let bar = null;
  const applyNamed = async name => {
    set(dd, name, { fire: false });
    await Promise.all(applyDeps.map(d => run(d)));
    const msg = feedbackId != null ? textOf(get(feedbackId) || '') : '';
    toast({ kind: 'ok', text: msg || `Applied ${name}` });
    bar?.label?.();
  };
  bar = recipeBar(into, {
    compact, current: () => String(get(dd) || 'Defaults'),
    choose: async pickBtn => {
      if (pickBtn.getAttribute('aria-expanded') === 'true') { closePop(); return; }
      const r = await api('/api/recipe', { module: mod }).catch(() => ({ recipes: cached }));
      syncDd(r);
      const list = r.recipes || cached;
      const cur = String(get(dd) || 'Defaults');
      const builtins = list.filter(x => x.builtin);
      const saved = list.filter(x => !x.builtin);
      menu(pickBtn, [
        { head: 'Starting points' },
        ...builtins.map(x => ({ label: x.name, key: x.name === cur ? 'active' : null, run: () => applyNamed(x.name) })),
        ...(saved.length ? [
          '-',
          { head: 'Saved recipes' },
          ...saved.map(x => ({ label: x.name, key: x.name === cur ? 'active' : null, run: () => applyNamed(x.name) })),
          '-',
          ...saved.map(x => ({
            label: 'Delete · ' + x.name,
            run: async () => {
              try {
                const d = await api('/api/recipe', { module: mod, delete: x.name });
                syncDd(d, get(dd) === x.name ? 'Defaults' : undefined);
                toast({ text: 'Deleted ' + x.name });
              } catch (e) {
                toast({ kind: 'err', text: String(e?.message || e).replace(/^ValueError:\s*/i, '') });
              }
            },
          })),
        ] : []),
      ]);
    },
    save: async saveBtn => {
      if (saveBtn.getAttribute('aria-expanded') === 'true') { closePop(); return; }
      const r = await api('/api/recipe', { module: mod }).catch(() => null);
      if (r) syncDd(r);
      const cur = String(get(dd) || 'Defaults');
      const activeSaved = cached.find(x => !x.builtin && x.name === cur);
      const nameIn = h('input', { class: 'in', placeholder: 'Recipe name' });
      const doSave = async rawName => {
        const nm = String(rawName || '').trim();
        if (!nm) { toast({ kind: 'err', text: 'Type a recipe name first.' }); nameIn.focus(); return; }
        const values = {};
        for (const cid of cids) values[cid] = get(cid);
        try {
          const res = await api('/api/recipe', { module: mod, save: { name: nm, values } });
          syncDd(res, res.name || nm);
          closePop();
          toast({ kind: 'ok', text: `Recipe saved · ${res.name || nm}` });
        } catch (e) {
          toast({ kind: 'err', text: String(e?.message || e).replace(/^ValueError:\s*/i, '') });
        }
      };
      const saveBtnCur = h('button', {
        type: 'button',
        class: activeSaved ? 'b run' : 'b',
        disabled: !activeSaved,
        'data-tip': activeSaved ? `Overwrite “${cur}” with current settings` : 'Built-in recipes cannot be overwritten — use Save as… below',
        onclick: () => activeSaved && doSave(cur),
      }, 'Save');
      const saveAsBtn = h('button', {
        type: 'button',
        class: activeSaved ? 'b' : 'b run',
        onclick: () => doSave(nameIn.value),
      }, 'Save as…');
      nameIn.addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); doSave(nameIn.value); } });
      const body = h('div', { style: { display: 'flex', flexDirection: 'column', gap: '8px' } },
        h('div', { class: 'at-row' },
          saveBtnCur,
          h('span', { class: 'rcp-msg', style: { margin: 0, flex: '1 1 auto' } },
            activeSaved ? h('span', null, 'Overwrite ', h('b', null, cur)) : h('span', null, 'Active: ', h('b', null, cur), ' (built-in)'))),
        h('div', { class: 'at-row' }, nameIn, saveAsBtn));
      popover(saveBtn, 'Save recipe', body, { width: 420 });
      nameIn.focus();
    },
  });
}

// ── popovers & menus ──────────────────────────────────────────────────────────────────────────────────────────
let popEl = null, popScope = null, popAnchor = null;
export function closePop() {
  popEl?.remove(); popEl = null; popScope?.dispose(); popScope = null;
  popAnchor?.setAttribute('aria-expanded', 'false'); popAnchor = null;
  document.removeEventListener('mousedown', popOutside, true);
}
function popOutside(e) { if (popEl && !popEl.contains(e.target) && !popAnchor?.contains(e.target) && !e.target.closest('.nx-list')) closePop(); }
export function popover(anchor, title, content, o = {}) {
  if (popAnchor === anchor) { closePop(); return; }
  closePop();
  popAnchor = anchor;
  anchor.setAttribute('aria-expanded', 'true');
  popScope = o.scope || null;
  // a popover lives in #layer, outside its page: one opened from ATELIER keeps the page's scope, so its `.at4 …`
  // rules (grids, scroll boxes) still apply; without them the memory breakdown's rows ran over each other
  const el = h('div', { class: 'nx-pop2' + (anchor.closest?.('.at4') ? ' at4' : '') }, title ? h('div', { class: 'nx-pop2-h' }, title) : null, content);
  if (o.width) el.style.width = `min(${o.width}px, 94vw)`;
  $('#layer').append(el);
  const r = anchor.getBoundingClientRect(), pr = el.getBoundingClientRect();
  let x = o.alignRight ? r.right - pr.width : r.left;
  x = Math.min(Math.max(8, x), window.innerWidth - pr.width - 8);
  let y = r.bottom + 6;
  if (y + pr.height > window.innerHeight - 8) y = Math.max(8, r.top - pr.height - 6);
  el.style.left = x + 'px'; el.style.top = y + 'px';
  popEl = el;
  setTimeout(() => document.addEventListener('mousedown', popOutside, true), 0);
  return el;
}
export function menu(anchor, items) {
  const box = h('div', { class: 'nx-menu2' });
  for (const it of items) {
    if (it === '-') { box.append(h('hr')); continue; }
    if (it.head) { box.append(h('div', { class: 'mh' }, it.head)); continue; }
    const b = h('button', { type: 'button', class: it.current ? 'cur' : null, 'aria-current': it.current ? 'true' : null }, it.glyph ? h('span', null, it.glyph) : null, it.label, it.key ? h('span', { class: 'k' }, it.key) : null);
    b.onclick = () => { closePop(); it.run(); };
    box.append(b);
  }
  return popover(anchor, '', box);
}

// account / preferences popovers drawn from the app's own groups
function openPop(name, anchor) {
  const pop = S.schema.globals.pops['nx-pop-' + name];
  if (!pop) return;
  const sc = scope();
  const ids = pop.pages.flatMap(p => p.items);
  const titleId = ids.find(i => type(i) === 'html' && /nx-pop-h/.test(get(i) || ''));
  const title = textOf((get(titleId) || '').match(/<div class="nx-pop-h">([\s\S]*?)<\/div>/)?.[1] || '') || name;
  const body = h('div', { class: 'nx-grid c1', style: { gap: '8px' } });
  if (name === 'prefs') body.append(viewPrefs());
  let row = null;
  for (const id of ids) {
    if (id === titleId) continue;
    const v = String(get(id) || '');
    if (type(id) === 'html') {
      if (/nx-pop-sec/.test(v)) { body.append(h('div', { class: 'nx-page-t' }, textOf(v.match(/nx-pop-sec">([^<]*)/)?.[1] || v))); continue; }
      if (/data-goto/.test(v)) {
        const lab = textOf(v);
        body.append(h('button', { class: 'b ghost sm', style: { justifyContent: 'flex-start' }, onclick: () => { closePop(); UI.go('manager'); } }, lab));
        continue;
      }
    }
    if (type(id) === 'button') {
      if (!row) { row = h('div', { style: { display: 'flex', gap: '6px', flexWrap: 'wrap' } }); body.append(row); }
      row.append(control(id, sc, { sm: true }));
      continue;
    }
    row = null;
    const f = field(id, sc, { wide: true });
    if (f) body.append(f);
  }
  if (name === 'or') mountOpenRouterPopover(body, sc);
  popover(anchor, title, body, { width: name === 'prefs' ? 440 : 400, alignRight: true, scope: sc });
}

// page-side view preferences (kept in this window's settings)
export const VIEW = Object.assign({ size: 1, motion: true }, store('view') || {});
export function applyView() {
  document.documentElement.style.setProperty('--nx-fs', VIEW.size);
  document.documentElement.classList.toggle('nx-still', !VIEW.motion);
}
function viewPrefs() {
  const advisor = byElem('nx-adv-mode');
  const seg = (lab, opts, cur, onpick, tip) => {
    const s = h('div', { class: 'seg' });
    for (const [l, v] of opts) {
      const b = h('button', { type: 'button', 'aria-pressed': equal(cur(), v) ? 'true' : 'false' }, l);
      b.onclick = () => { onpick(v); s.querySelectorAll('button').forEach((x, i) => x.setAttribute('aria-pressed', equal(opts[i][1], cur()) ? 'true' : 'false')); };
      s.append(b);
    }
    return h('div', { class: 'f' }, h('div', { class: 'f-l' }, h('span', { class: 'f-n has-info', 'data-tipmd': tip, 'data-tiph': lab }, lab)), s);
  };
  const save = () => { store('view', VIEW); applyView(); api('/api/view', VIEW).catch(() => {}); };
  return h('div', { class: 'nx-grid', style: { gridTemplateColumns: '1fr 1fr' } },
    seg('Text size', [['S', .88], ['M', 1], ['L', 1.12], ['XL', 1.25], ['XXL', 1.4]], () => VIEW.size, v => { VIEW.size = v; save(); }, 'Scale of every label, control and message in this window.'),
    seg('Motion', [['on', true], ['off', false]], () => VIEW.motion, v => { VIEW.motion = v; save(); }, 'Banner and sigil animations. Off also stops every transition.'),
    h('div', { class: 'f wide' }, seg('Tuning advisor', [['off', 'off'], ['advise', 'advise'], ['auto', 'auto']], () => (get(advisor) || 'advise').split('~')[0],
      v => { set(advisor, v, { user: true }); }, 'Advice on coupled dials as you change them: **advise** shows a dismissible note, **auto** also sets the coupled dials (never one you just edited), **off** hides it.')));
}

// ── dialogs ───────────────────────────────────────────────────────────────────────────────────────────────────
const TITLE_FIX = { 'Live system monitor': 'System monitor' };
export function openDialog(eid, o = {}) {
  if (eid === 'nx-operation-dialog') return;
  if (!o.build && UI.dialogBuilders?.[eid]) o = { ...o, build: UI.dialogBuilders[eid] };
  if (UI.dialogs.has(eid)) return;
  const d = S.schema.globals.dialogs[eid];
  if (!d && !o.build) return;
  closeList(); closePop();
  const sc = scope();
  const scrim = h('div', { class: 'nx-scrim' });
  const dlg = h('div', { class: 'nx-dlg', 'data-eid': eid, role: 'dialog', 'aria-modal': 'true' });
  const close = () => closeDialog(eid);
  scrim.onclick = close;
  let title = o.title || '';
  let pages = d ? d.pages.map(p => ({ ...p, items: [...p.items] })) : [];
  if (d) {
    const first = pages[0]?.items[0];
    if (first != null && type(first) === 'html' && /nx-dialog-title/.test(get(first) || '')) {
      title = textOf((get(first) || '').match(/nx-dialog-title">([\s\S]*?)<\/div>/)?.[1] || '');
      pages[0].items.shift();
    }
    title = TITLE_FIX[title] || title;
  }
  const dg = DIALOG[eid];
  const hd = h('div', { class: 'nx-dlg-h' }, h('div', { class: 'nx-dlg-t' }, dg ? glyph(dg[0], dg[1]) : null, title), h('div', { class: 'nx-insp-sp' }));
  const pager = h('div', { class: 'nx-pager' });
  hd.append(pager, h('button', { class: 'nx-icon-btn', html: ICON.close, 'aria-label': 'Close', onclick: close }));
  const body = h('div', { class: 'nx-dlg-b' });
  dlg.append(hd, body);
  if (o.build) o.build(body, sc, dlg, close);
  else {
    const n = pages.reduce((a, p) => a + p.items.length, 0);
    const cols = eid === 'nx-monitor-dialog' ? 'c1' : n > 14 ? 'c3' : 'c2';
    dlg.style.setProperty('--dw', eid === 'nx-monitor-dialog' ? '63rem' : n > 14 ? '59.5rem' : '43.5rem');
    if (n <= 10 && eid !== 'nx-monitor-dialog') dlg.classList.add('fit');
    pagedBody(body, pages, sc, pager, { cols, key: 'dlg.' + eid, fit: dlg.classList.contains('fit') ? null : dlg });
  }
  $('#layer').append(scrim, dlg);
  UI.dialogs.set(eid, { dlg, scrim, sc });
  if (eid === 'nx-monitor-dialog') { const t = Object.keys(S.comps).find(k => S.comps[k].t === 'timer' && S.trig.has(`${k}:tick`) && S.schema.deps.some(x => x.js && String(x.js).includes('nx-monitor-dialog') && x.tg.some(t2 => t2[0] == k))); if (t) trigger(+t, 'tick'); }
}
export function closeDialog(eid) {
  const d = UI.dialogs.get(eid);
  if (!d) return;
  d.sc.dispose(); d.dlg.remove(); d.scrim.remove();
  UI.dialogs.delete(eid);
}
document.addEventListener('keydown', e => {
  if (e.key !== 'Escape') return;
  if (popEl) { closePop(); return; }
  const last = [...UI.dialogs.keys()].pop();
  if (last) closeDialog(last);
});

// ── paged bodies: pages never scroll; long pages split where they would overflow ─────────────────────────────
export function pagedBody(body, pages, sc, pager, o = {}) {
  let disposed = false;
  sc.add(() => { disposed = true; });
  const inner = h('div', { class: 'nx-pages', style: { height: '100%', minHeight: 0, display: 'flex', flexDirection: 'column', overflowY: 'auto', overscrollBehavior: 'contain' } });
  body.append(inner);
  const state = { page: store(o.key + '.p') || 0 };
  const build = () => {
    inner.textContent = '';
    const grid = h('div', { class: 'nx-grid ' + (o.cols || 'c2') });
    inner.append(grid);
    const parts = [];   // [{title, nodes:[]}]
    for (const p of pages) {
      const part = { title: p.title, nodes: [] };
      for (const id of p.items) {
        const f = field(id, sc, { wide: o.cols === 'c1' ? true : undefined });
        if (!f) continue;
        part.nodes.push(f);
        grid.append(f);
      }
      if (part.nodes.length) parts.push(part);
    }
    return { grid, parts };
  };
  const { grid, parts } = build();
  const all = parts.flatMap(p => p.nodes);
  const split = () => {
    grid.querySelectorAll('.nx-page-t').forEach(n => n.remove());
    all.forEach(n => n.classList.remove('off'));
    grid.querySelectorAll('.in, .nx-combo-btn').forEach(n => n._bistroFitLine?.());
    const padding = getComputedStyle(body);
    const H = body.clientHeight - parseFloat(padding.paddingTop) - parseFloat(padding.paddingBottom) - 4;
    // Long documents, structured requests and result tables are content, in their own bounded boxes.
    all.forEach(n => {
      const content = n.querySelector(':scope > .jf');
      if (content) { content.style.maxHeight = Math.max(160, H - 65) + 'px'; content.style.overflow = 'auto'; }
      if (n.matches('.f-html,.f-markdown,.f-dataframe')) {
        n.style.maxHeight = Math.max(80, H - 65) + 'px'; n.style.overflow = 'auto';
      }
    });
    // owner, 2026-11-19: a section's authored pages stay whole (no "Folders 1–4", "Workflow 1, 2"); a long page
    // scrolls inside the panel instead of being cut into numbered pieces
    const out = parts.map(part => ({ title: part.title, nodes: part.nodes, h: Math.max(0, ...part.nodes.map(n => n.offsetHeight)) }));
    const heading = { remove() {} };
    heading.remove();
    return out.filter(p => p.nodes.some(n => !n.classList.contains('hide')) || out.length === 1);
  };
  let split_ = [];
  let fitted = !o.fit;
  const show = () => {
    if (disposed) return;
    split_ = split();
    if (!fitted) {
      // a dialog keeps the height of its tallest page, so it never shows a tall empty panel
      fitted = true;
      const tallest = Math.max(0, ...split_.map(p => p.h || 0)) + (split_.length > 1 ? 30 : 0);
      const want = o.fit.offsetHeight - body.clientHeight + tallest + 40;
      if (tallest && want < o.fit.offsetHeight - 24) { o.fit.style.height = want + 'px'; return; }   // the resize re-runs show
    }
    if (state.page >= split_.length) state.page = 0;
    all.forEach(n => n.classList.add('off'));
    const pg = split_[state.page];
    if (pg) {
      pg.nodes.forEach(n => n.classList.remove('off'));
      if (split_.length > 1 && pg.title) grid.prepend(h('div', { class: 'nx-page-t', style: { gridColumn: '1 / -1' } }, (NAMES[pg.title] || pg.title) + (pg.cont ? ' ·' : '')));
    }
    if (pager) {
      pager.textContent = '';
      if (split_.length > 1) split_.forEach((p, i) => {
        const lab = p.title ? (p.cont ? p.title.split(' ')[0] + ' ·' : p.title) : String(i + 1);
        const b = h('button', { 'aria-pressed': i === state.page ? 'true' : 'false', title: p.title || '' }, pageName(p, i, split_));
        b.onclick = () => { state.page = i; store(o.key + '.p', i); show(); };
        pager.append(b);
      });
    }
  };
  requestAnimationFrame(show);
  document.fonts?.ready.then(show);
  const re = debounce(show, 120);
  const ro = new ResizeObserver(re);
  ro.observe(body);
  ro.observe(grid); // Wrapping choices and repo values can finish sizing after the first split.
  sc.add(() => ro.disconnect());
  for (const p of pages) for (const id of p.items) sc.watch(id, k => { if (k === 'props') re(); });
  return { refresh: show };
}
// a page is named by its title, else by its first labelled control; a title that spans pages is numbered
function pageName(p, i, all) {
  let t = p.title ? (NAMES[p.title] || p.title) : '';
  if (!t) for (const n of p.nodes) { const l = n.dataset?.cid && label(+n.dataset.cid); if (l) { t = l; break; } }
  if (!t) return String(i + 1);
  const same = all.filter(q => q.title === p.title && p.title);
  if (same.length > 1 && same.indexOf(p) > 0) return (PAGE_NAMES[t] || displayText(t)) + ' ' + (same.indexOf(p) + 1);
  return (PAGE_NAMES[t] || displayText(t)) + (same.length > 1 ? ' ' + (same.indexOf(p) + 1) : '');
}
const PAGE_NAMES = { 'System Preset': 'System', 'Template Preset': 'Template', 'Add Generation Prompt': 'Template', 'Input Text': 'Text', 'Second Text': 'Compare', 'Third Text': 'Third text', 'Sampling Temperature': 'Sampling' };
const short = t => t.length > 16 ? t.split(/[ ·(]/)[0] : t;
const style = document.createElement('style');
style.textContent = '.f.off{display:none!important}';
document.head.append(style);

// ── module workbench ──────────────────────────────────────────────────────────────────────────────────────────

export function mountModule(mod, stageBuilder) {
  const m = S.schema.modules.find(x => x.key === mod);
  const sc = scope();
  const key = 'mod.' + mod;
  const st = Object.assign({ sec: null, insp: true, wide: false }, store(key) || {});
  const hidden = UI.hideSections?.[mod];   // sections that moved elsewhere (bistro.js)
  const sections = m.sections.filter(s => !hidden?.has(s.title));
  for (const n of NATIVE[mod] || []) {
    if (hidden?.has(n.replace) || hidden?.has(n.title)) continue;
    let at = sections.findIndex(s => s.title === n.replace);
    if (at >= 0) sections.splice(at, 1);
    else at = sections.findIndex(s => s.title === n.before);
    sections.splice(at < 0 ? sections.length : at, 0, { ...n, pages: [], outputs: [], native: true });
  }
  const root = h('div', { class: 'nx-mod' + (m.kind === 'console' ? ' console' : ''), 'data-mod': mod });
  const rail = h('nav', { class: 'nx-rail' });
  root.append(rail);
  let secScope = null;
  const insp = h('section', { class: m.kind === 'console' ? 'nx-console' : 'nx-insp' });
  const ih = h('div', { class: 'nx-insp-h' });
  const ititle = h('div', { class: 'nx-insp-t' });
  const pager = h('div', { class: 'nx-pager' });
  const ib = h('div', { class: 'nx-insp-b' });
  ih.append(ititle, h('div', { class: 'nx-insp-sp' }), pager);
  if (m.kind !== 'console') {
    ih.append(h('button', { class: 'nx-icon-btn', 'data-role': 'tog', html: ICON.wide, 'data-tip': 'Wider panel', onclick: () => { st.wide = !st.wide; save(); layout(); } }),
      h('button', { class: 'nx-icon-btn', 'data-role': 'tog', html: ICON.collapse, 'data-tip': 'Hide panel', 'data-keys': '⌘ \\', onclick: () => { st.insp = false; save(); layout(); } }));
  }
  insp.append(ih, ib);
  root.append(insp);
  const save = () => store(key, st);
  const splitKey = 'split.' + mod;
  let autoInspPx = 0;
  const rootFs = () => parseFloat(getComputedStyle(document.documentElement).fontSize) || 17.5;
  const layout = () => {
    root.classList.toggle('no-insp', m.kind !== 'console' && !st.insp);
    const sp = store(splitKey) || {};
    const fs = rootFs();
    if (window.innerWidth > 768) {
      if (sp.inspPx) {
        const clamped = clampInspPx(root, sp.inspPx);
        root.style.setProperty('--insp', (clamped / fs).toFixed(3) + 'rem', 'important');
      } else if (autoInspPx > 0) {
        const clamped = clampInspPx(root, autoInspPx);
        root.style.setProperty('--insp', (clamped / fs).toFixed(3) + 'rem', 'important');
      } else {
        root.style.setProperty('--insp', st.wide ? 'min(40rem, 52vw)' : 'min(26.5rem, 38vw)');
      }
      if (sp.railPx) root.style.setProperty('--rail', (clampRailPx(sp.railPx) / fs).toFixed(3) + 'rem');
    } else {
      root.style.removeProperty('--insp');
      root.style.removeProperty('--rail');
    }
    rail.querySelectorAll('.nx-rail-i').forEach(b => b.setAttribute('aria-current', st.insp && b.dataset.sec === st.sec ? 'true' : 'false'));
  };
  insp.addEventListener('bistro:fitwidth', e => {
    if (window.innerWidth <= 768 || m.kind === 'console') return;
    if ((store(splitKey) || {}).inspPx) return;
    const need = e.detail?.needPx || 0;
    if (need <= 0) return;
    const cur = insp.getBoundingClientRect().width;
    const next = clampInspPx(root, cur + need + 20);
    if (next > cur + 2 && next > autoInspPx) {
      autoInspPx = next;
      const fs = rootFs();
      root.style.setProperty('--insp', (next / fs).toFixed(3) + 'rem', 'important');
    }
  });
  insp.addEventListener('bistro:resetwidth', () => {
    autoInspPx = 0;
    st.insp = true;
    save();
    layout();
    requestAnimationFrame(() => root.querySelectorAll('.in, .nx-combo-btn').forEach(el => el._bistroFitLine?.()));
  });
  const open = (sid, toggle) => {
    if (toggle && st.sec === sid && st.insp && m.kind !== 'console') { st.insp = false; save(); layout(); return; }
    st.sec = sid; st.insp = true; autoInspPx = 0; save();
    const s = sections.find(x => x.key === sid) || sections[0];
    if (!s) return;
    secScope?.dispose();
    secScope = scope();
    ititle.textContent = displayText(s.title);
    ititle.dataset.tip = s.hint;
    ib.textContent = '';
    pager.textContent = '';
    root.classList.toggle('p7-wide', !!s.full);
    ib.classList.remove('one');
    if (s.native) {
      ib.classList.add('one');
      const hostEl = h('div', { class: 'cp-host' });
      ib.append(hostEl);
      s.build(hostEl, secScope);
    } else if (m.kind === 'console') {
      const left = h('div', { style: { minHeight: 0, position: 'relative' } });
      ib.append(left);
      ib.classList.toggle('one', !s.outputs.length);
      pagedBody(left, s.pages, secScope, pager, { cols: s.outputs.length ? 'c2' : 'c3', key: 'sec.' + s.key });
      if (s.outputs.length) {
        const right = h('div', { class: 'nx-con-out' });
        for (const id of s.outputs) { const f = field(id, secScope, { wide: true }); if (f) right.append(f); }
        ib.append(right);
      }
      applyConsoleSplit(ib, mod);
      bindConsoleSplitter(ib, mod);
    } else {
      pagedBody(ib, s.pages, secScope, pager, { cols: st.wide || s.full ? 'c3' : 'c2', key: 'sec.' + s.key });
      UI.stageOutputs?.(mod, s, secScope);
    }
    layout();
    requestAnimationFrame(() => fitRail(root));
  };
  // the rail's head: the module's recipe line (its own when the module draws one, else the Gradio recipe bar compacted)
  const headFn = UI.railHead?.[mod];
  if (headFn || m.bar?.length) {
    const hd = h('div', { class: 'nx-rh' });
    if (headFn) headFn(hd, sc); else moduleRecipeBar(hd, mod, m, { compact: true });
    if (hd.childElementCount) rail.append(hd);
  }
  const used = new Set();
  sections.forEach(s => {
    const sg = sectionSigil(mod, s.title, used);
    const b = h('button', { class: 'nx-rail-i', 'data-sec': s.key, 'data-tip': s.hint, 'data-tiph': s.title, 'data-tipsign': `${sg.f}|${sg.c}|${sg.name}` },
      h('span', { class: 'nx-rail-g' }, glyph(sg.f, sg.c)), s.title);
    b.onclick = () => open(s.key, true);
    rail.append(b);
    if (s.native) return;
    // a section whose controls are all hidden stays out of the rail
    const ids = s.pages.flatMap(p => p.items).concat(s.outputs);
    const sync = () => {
      b.hidden = !ids.some(id => shown(id) && type(id) !== 'state');
      const changed = ids.some(id => 'value' in (S.comps[id]?.p || {}) && !['button', 'html', 'markdown', 'dataframe', 'file'].includes(type(id))
        && prop(id, 'interactive') !== false && !equal(get(id), S.def[id]));
      b.querySelector('.dot')?.remove();
      if (changed) b.append(h('span', { class: 'dot' }));
    };
    sync();
    const re = debounce(sync, 200);
    ids.forEach(id => sc.watch(id, re));
  });
  // the rail's foot: the module's records (BISTRO's talks) fill the rest of the column; else a spacer
  const footFn = UI.railFoot?.[mod];
  if (footFn) { const ft = h('div', { class: 'nx-rail-foot' }); rail.append(ft); root.classList.add('has-foot'); footFn(ft, sc); }
  else rail.append(h('span', { class: 'nx-rail-sp' }));
  if (m.kind !== 'console') {
    const tog = h('button', { class: 'nx-rail-tool', html: ICON.expand, 'data-tip': 'Show or hide the panel', 'data-keys': '⌘ \\' });
    tog.onclick = () => { st.insp = !st.insp; save(); layout(); if (st.insp && !ib.childNodes.length) open(st.sec || sections[0]?.key); };
    rail.append(tog);
  }
  const stage = m.kind === 'console' ? null : h('section', { class: 'nx-stage' });
  if (stage) { root.append(stage); stageBuilder(m, stage, sc); }
  const live = k => { const b = rail.querySelector(`[data-sec="${k}"]`); return b && !b.hidden; };
  const first = live(st.sec) ? st.sec : sections.find(s => live(s.key))?.key;
  if (first && (st.insp || m.kind === 'console')) open(first);
  else { st.sec = first; layout(); }
  attachSplitters(root, mod, sc);
  if (mod === 'bistro') {
    requestAnimationFrame(() => {
      const ta = root.querySelector('.comp-ta');
      if (ta && !ta.dataset.nxPersist) { ta.dataset.nxPersist = '1'; persistTaHeight(ta, 'composer', sc); }
    });
  }
  return { root, sc, open: k => open(k), dispose: () => { secScope?.dispose(); sc.dispose(); }, toggle: () => { st.insp = !st.insp; save(); layout(); if (st.insp && !ib.childNodes.length) open(st.sec); } };
}

const getRootFs = () => parseFloat(getComputedStyle(document.documentElement).fontSize) || 17.5;
const clampRailPx = px => {
  const fs = getRootFs();
  return Math.max(6.2 * fs, Math.min(18 * fs, window.innerWidth * 0.3, px));
};
const clampInspPx = (root, px) => {
  const fs = getRootFs();
  const rw = root.querySelector('.nx-rail')?.getBoundingClientRect().width || 8.5 * fs;
  const avail = (root.clientWidth || window.innerWidth) - rw - 16 * fs;
  const maxPx = Math.max(22 * fs, avail);
  return Math.max(17 * fs, Math.min(maxPx, px));
};
function applyConsoleSplit(ib, mod) {
  if (!ib || ib.classList.contains('one') || window.innerWidth <= 768) {
    if (ib) ib.style.removeProperty('grid-template-columns');
    return;
  }
  const sp = store('split.' + mod) || {};
  const fs = getRootFs();
  if (sp.conPx) {
    const px = Math.max(15 * fs, Math.min((ib.clientWidth || 1200) - 15 * fs, sp.conPx));
    ib.style.gridTemplateColumns = `minmax(14rem, ${(px / fs).toFixed(3)}rem) minmax(14rem, 1fr)`;
  }
}

function makeGrip(host, kind, labelText, onDelta, onReset, measureEl = host, extraCls = '') {
  if (!host || host.querySelector(`:scope > .nx-split[data-split="${kind}"]`)) return;
  const grip = h('div', {
    class: ('nx-split ' + extraCls).trim(),
    'data-split': kind,
    role: 'separator',
    'aria-orientation': 'vertical',
    'aria-label': labelText,
    tabindex: '0',
    'data-tip': `${labelText} · drag to resize, double-click to reset`,
  });
  host.append(grip);
  let dragging = false, startX = 0, startW = 0;
  const fs = () => getRootFs();
  grip.addEventListener('pointerdown', e => {
    if (e.button !== 0 || window.innerWidth <= 768) return;
    e.preventDefault(); e.stopPropagation();
    dragging = true; startX = e.clientX; startW = measureEl.getBoundingClientRect().width;
    grip.classList.add('on');
    document.body.classList.add('nx-resizing');
    grip.setPointerCapture?.(e.pointerId);
  });
  grip.addEventListener('pointermove', e => {
    if (!dragging) return;
    onDelta(startW + (e.clientX - startX), false);
  });
  const finish = e => {
    if (!dragging) return;
    dragging = false;
    grip.classList.remove('on');
    document.body.classList.remove('nx-resizing');
    onDelta(startW + (e.clientX - startX), true);
  };
  grip.addEventListener('pointerup', finish);
  grip.addEventListener('pointercancel', finish);
  grip.addEventListener('dblclick', e => {
    e.preventDefault(); e.stopPropagation();
    onReset();
  });
  grip.addEventListener('keydown', e => {
    if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
    e.preventDefault();
    const step = (e.key === 'ArrowRight' ? 1 : -1) * fs();
    onDelta(measureEl.getBoundingClientRect().width + step, true);
  });
}

function bindConsoleSplitter(con, mod) {
  if (!con || con.classList.contains('one')) return;
  const left = con.firstElementChild;
  if (!left) return;
  const key = 'split.' + mod;
  const load = () => store(key) || {};
  const save = next => store(key, Object.assign(load(), next));
  makeGrip(left, 'con', 'Resize output split', (w, done) => {
    const fs = getRootFs();
    const px = Math.max(15 * fs, Math.min((con.clientWidth || 1200) - 15 * fs, w));
    con.style.gridTemplateColumns = `minmax(14rem, ${(px / fs).toFixed(3)}rem) minmax(14rem, 1fr)`;
    if (done) save({ conPx: Math.round(px) });
  }, () => {
    const sp = load(); delete sp.conPx; store(key, sp);
    con.style.removeProperty('grid-template-columns');
  });
}

export function attachSplitters(root, mod, sc) {
  if (!root || root.dataset.nxSplitBound === mod) return;
  root.dataset.nxSplitBound = mod;
  const key = 'split.' + mod;
  const load = () => store(key) || {};
  const save = next => store(key, Object.assign(load(), next));
  const apply = () => {
    const fs = getRootFs();
    const sp = load();
    if (window.innerWidth <= 768) {
      root.style.removeProperty('--rail');
      if (!root.classList.contains('at4')) root.style.removeProperty('--insp');
      applyConsoleSplit(root.querySelector('.nx-console .nx-insp-b'), mod);
      return;
    }
    if (sp.railPx) root.style.setProperty('--rail', (clampRailPx(sp.railPx) / fs).toFixed(3) + 'rem');
    if (sp.inspPx && !root.classList.contains('at4')) {
      root.style.setProperty('--insp', (clampInspPx(root, sp.inspPx) / fs).toFixed(3) + 'rem', 'important');
    }
    applyConsoleSplit(root.querySelector('.nx-console .nx-insp-b'), mod);
  };
  apply();
  if (!root.isConnected) requestAnimationFrame(() => root.isConnected && apply());

  const rail = root.querySelector('.nx-rail');
  if (rail) {
    makeGrip(rail, 'rail', 'Resize navigation rail', (w, done) => {
      const px = clampRailPx(w), fs = getRootFs();
      root.style.setProperty('--rail', (px / fs).toFixed(3) + 'rem');
      if (done) save({ railPx: Math.round(px) });
      fitRail(root);
    }, () => {
      const sp = load(); delete sp.railPx; store(key, sp);
      root.style.removeProperty('--rail');
      fitRail(root);
    });
  }

  const insp = root.querySelector('.nx-insp');
  const stage = root.querySelector('.nx-stage');
  if (insp && stage && !root.classList.contains('at4')) {
    const onInspDelta = (w, done) => {
      const px = clampInspPx(root, w), fs = getRootFs();
      root.style.setProperty('--insp', (px / fs).toFixed(3) + 'rem', 'important');
      if (done) save({ inspPx: Math.round(px) });
    };
    const onInspReset = () => {
      const sp = load(); delete sp.inspPx; store(key, sp);
      root.style.removeProperty('--insp');
      insp.dispatchEvent(new CustomEvent('bistro:resetwidth'));
    };
    makeGrip(insp, 'insp', 'Resize settings panel', onInspDelta, onInspReset, insp);
    makeGrip(stage, 'insp-stage', 'Resize settings panel', onInspDelta, onInspReset, insp, 'left-edge');
  }

  bindConsoleSplitter(root.querySelector('.nx-console .nx-insp-b'), mod);

  const onResize = debounce(() => {
    if (!root.isConnected) { window.removeEventListener('resize', onResize); return; }
    apply();
    fitRail(root);
    root.querySelectorAll('.in, .nx-combo-btn').forEach(el => el._bistroFitLine?.());
  }, 80);
  window.addEventListener('resize', onResize);
  sc?.add(() => window.removeEventListener('resize', onResize));
}

// Dynamic rail fitting (pre-overhaul fit1 -> fit2 -> fit3, .9rem floor) + gentle auto-widen when unpinned.
export function fitRail(root) {
  if (!root || !root.isConnected) return;
  const btns = [...root.querySelectorAll('.nx-rail-i')].filter(b => !b.hidden);
  btns.forEach(b => b.classList.remove('fit1', 'fit2', 'fit3'));
  if (window.innerWidth <= 768) return;
  const mod = root.dataset.mod || (root.classList.contains('at4') ? 'atelier' : root.classList.contains('at') ? 'salon' : '');
  const pinned = !!(mod && (store('split.' + mod) || {}).railPx);
  const fits = b => b.scrollWidth <= b.clientWidth + 1;
  for (const b of btns) {
    if (fits(b)) continue;
    b.classList.add('fit1');
    if (fits(b)) continue;
    b.classList.add('fit2');
    if (fits(b)) continue;
    b.classList.add('fit3');
  }
  if (!pinned && btns.some(b => !fits(b))) {
    const fs = getRootFs();
    const curW = root.querySelector('.nx-rail')?.getBoundingClientRect().width || 8.5 * fs;
    const maxW = Math.max(curW, 12.2 * fs);
    const need = Math.max(...btns.map(b => b.scrollWidth - b.clientWidth));
    if (need > 1 && curW < maxW) {
      const next = Math.min(maxW, curW + need + 4);
      root.style.setProperty('--rail', (next / fs).toFixed(3) + 'rem');
      btns.forEach(b => {
        b.classList.remove('fit1', 'fit2', 'fit3');
        if (!fits(b)) { b.classList.add('fit1'); if (!fits(b)) { b.classList.add('fit2'); if (!fits(b)) b.classList.add('fit3'); } }
      });
    }
  }
}

// generic stage for analysis modules: primary actions in the header, result panes in a grid
export function resultStage(m, stage, sc) {
  const hd = h('div', { class: 'nx-stage-h' }, h('div', { class: 'nx-stage-t' }, moduleTitle(m).split('·')[0].trim()), h('div', { class: 'nx-insp-sp' }));
  for (const id of m.primary) {
    const t = type(id);
    if (t === 'button') hd.append(control(id, sc));
    else { const f = control(id, sc); if (f) { const box = h('div', { style: { minWidth: '12.5rem' } }, f); const sync = () => { box.hidden = !shown(id); }; sync(); sc.watch(id, sync); hd.append(box); } }
  }
  const body = h('div', { class: 'nx-stage-b cols' });
  const secBox = h('div', { class: 'nx-pane wide', hidden: true });
  body.append(secBox);
  for (const id of m.stage) {
    const f = field(id, sc, { wide: true });
    if (!f) continue;
    const pane = h('div', { class: 'nx-pane' + (['html', 'dataframe', 'gallery'].includes(type(id)) && m.stage.length < 4 ? ' wide' : '') }, f);
    const sync = () => { pane.hidden = !shown(id) || (['html', 'markdown'].includes(type(id)) && !get(id)); };
    sync(); sc.watch(id, sync);
    body.append(pane);
  }
  stage.append(hd, body);
  advice(m, stage, sc);
  UI.stageOutputs = UI.stageOutputs || ((mod, s, ssc) => {
    const box = document.querySelector(`.nx-mod[data-mod="${mod}"] .nx-stage-b > .nx-pane.wide[data-secout], .nx-mod[data-mod="${mod}"] .nx-stage-b > .nx-pane.wide:first-child`);
    if (!box) return;
    box.textContent = '';
    box.dataset.secout = '1';
    box.hidden = !s.outputs.length;
    if (!s.outputs.length) return;
    box.append(h('div', { class: 'nx-pane-t' }, s.title));
    const g = h('div', { class: 'nx-grid c2' });
    for (const id of s.outputs) { const f = field(id, ssc, { wide: s.outputs.length === 1 || ['html', 'dataframe'].includes(type(id)) }); if (f) g.append(f); }
    box.append(g);
  });
}

// advisor notes float over the stage and can be dismissed
export function advice(m, stage, sc) {
  if (!m.advice?.length) return;
  const col = h('div', { class: 'nx-advice-col' });   // one column at the stage's top-right, clear of the composer
  stage.append(col);
  for (const id of m.advice) {
    let dismissed = '';
    const note = h('div', { class: 'nx-advice', hidden: true });
    const body = h('div');
    note.append(body, h('button', { html: '×', 'data-tip': 'Dismiss', onclick: () => { dismissed = String(get(id) || ''); note.hidden = true; } }));
    const sync = () => {
      const v = String(get(id) || '');
      const empty = !textOf(v);
      note.hidden = empty || v === dismissed;
      if (empty) return;
      // the advisor sends a whole note (its own box and ×, wired by the Space's theme script): keep only its content
      const tmp = document.createElement('div'); tmp.innerHTML = v;
      const inner = tmp.querySelector('.nx-advice');
      if (inner) { inner.querySelector('.nx-adv-x')?.remove(); patchHTML(body, inner.innerHTML); } else patchHTML(body, v);
    };
    sync(); sc.watch(id, sync);
    col.append(note);
  }
}

// busy marks on the buttons that started a handler
export function busy(d, on) {
  for (const [t, ev] of d.tg) {
    if (ev !== 'click' || t == null) continue;
    document.querySelectorAll(`.b[data-cid="${t}"]`).forEach(b => b.classList.toggle('busy', on));
  }
}

// Destructive actions show the object and replay the original handler only after an explicit choice.
export function confirmAction(button, proceed) {
  const label = button.textContent.trim() || button.getAttribute('aria-label') || 'Remove';
  openDialog('p3-confirm', { title: label, build(body, sc, dlg, close) {
    dlg.classList.add('fit'); dlg.style.setProperty('--dw', '30rem');
    body.append(h('p', { class: 't-prose' }, `Continue with “${label}”?`),
      h('div', { class: 'nx-context-actions' },
        h('button', { class: 'b quiet', onclick: close }, 'Cancel'),
        h('button', { class: 'b danger', 'data-confirmed': 'true', onclick: () => { close(); proceed(); } }, label)));
  } });
}
