// Section-0 frame adapter. Keeps the registry module's controls, scopes and callbacks intact.
// P4 can replace this adapter when its section-based page lands.
import { h, store } from './core.js';
import { glyph } from './sigils.js';

const SECTIONS = [
  ['method', 'Method', 'S'], ['data', 'Data', 'm'], ['adapter', 'Weights', 'o'],
  ['objective', 'Objective', '\ue012'], ['length', 'Steps & batch', 'z'],
  ['optimizer', 'Optimizer', 'h'], ['memory', 'Memory', 'd'], ['qat', 'Quantize', 'v'],
  ['run', 'Run', 'n'],
];

export function atelierFrame(view) {
  const { root } = view;
  const index = root.querySelector('.at-idx'), main = root.querySelector('.at-main');
  if (!index || !main) return view;
  const sections = new Map([...root.querySelectorAll('.at-sec')].map(n => [n.dataset.k, n]));
  const stage = root.querySelector('.at-stage');
  const rail = h('nav', { class: 'nx-rail', 'aria-label': 'Training sections' });
  const title = h('div', { class: 'nx-insp-t' });
  const pager = h('div', { class: 'nx-pager' });
  const body = h('div', { class: 'nx-insp-b p3-at-body' });
  const panel = h('section', { class: 'nx-insp' }, h('header', { class: 'nx-insp-h' }, title, pager), body);
  const methods = h('section', { class: 'p3-at-methods' }, index);
  body.append(methods, ...sections.values());
  root.classList.add('p3-at-frame');
  root.replaceChildren(rail, panel, stage);
  let key = store('atelier.rail') || 'method', page = 0, pages = [], pending = 0, measuring = false;
  const buttons = new Map();
  const visible = n => !n.hidden && getComputedStyle(n).display !== 'none';
  const active = () => key === 'method' ? methods : sections.get(key);

  // Page actual DOM nodes, preserving all listeners and live registry updates. Long previews/logs
  // remain bounded content boxes; settings pages themselves do not scroll.
  function units(section) {
    if (section === methods) return [...index.querySelectorAll('.at-fam')];
    const out = [];
    for (const n of section.querySelector('.at-sec-f')?.children || []) {
      if (n.matches('.at-group')) {
        for (const child of n.children) {
          if (child.matches('.at-grid')) out.push(...child.children);
          else out.push(child);
        }
      } else if (n.matches('.at-targets')) out.push(...n.children);
      else out.push(n);
    }
    // Instruments remain beside their section's fields, in the existing plate container.
    const plate = section.querySelector('.at-plate');
    if (plate && !plate.hidden) out.push(plate);
    return out;
  }
  function showPage() {
    const all = pages.flat();
    const chosen = new Set(pages[page] || []);
    all.forEach(n => n.classList.toggle('p3-page-hidden', !chosen.has(n)));
    pager.replaceChildren(...pages.map((_, i) => h('button', {
      type: 'button', 'aria-pressed': String(page === i),
      'aria-label': `Page ${i + 1} of ${pages.length}`, onclick: () => { page = i; showPage(); },
    }, pages.length === 1 ? '1' : String(i + 1))));
    pager.hidden = pages.length <= 1;
  }
  function paginate() {
    pending = 0;
    if (!root.isConnected || measuring) return;
    measuring = true;
    const section = active();
    if (!section) { measuring = false; return; }
    const candidates = units(section);
    candidates.forEach(n => n.classList.remove('p3-page-hidden'));
    const nodes = candidates.filter(n => n.getClientRects().length && !n.hidden);
    nodes.forEach(n => n.classList.add('p3-page-hidden'));
    pages = [[]];
    for (const n of nodes) {
      n.classList.remove('p3-page-hidden');
      const limit = body.getBoundingClientRect().bottom - parseFloat(getComputedStyle(body).paddingBottom) - 4;
      if (section.getBoundingClientRect().bottom > limit && pages.at(-1).length) {
        pages.at(-1).forEach(x => x.classList.add('p3-page-hidden'));
        pages.push([]);
      }
      pages.at(-1).push(n);
    }
    page = Math.min(page, pages.length - 1);
    showPage();
    measuring = false;
  }
  const schedule = () => { if (!pending) pending = requestAnimationFrame(paginate); };
  function open(next) {
    const aliases = { model: 'adapter', optimize: 'length' };
    next = aliases[next] || next;
    if (next !== 'method' && (!sections.has(next) || sections.get(next).hidden)) next = 'method';
    key = next; page = 0; store('atelier.rail', key);
    methods.classList.toggle('p3-section-hidden', key !== 'method');
    sections.forEach((n, k) => {
      n.classList.toggle('p3-section-hidden', k !== key);
      n.classList.remove('fold');
    });
    title.textContent = SECTIONS.find(x => x[0] === key)?.[1] || key;
    buttons.forEach((b, k) => b.setAttribute('aria-current', String(k === key)));
    schedule();
  }
  for (const [k, label, mark] of SECTIONS) {
    const b = h('button', { class: 'nx-rail-i', 'data-sec': k, 'aria-current': 'false', onclick: () => open(k) },
      h('span', { class: 'nx-rail-g' }, glyph('al', mark)), label);
    buttons.set(k, b); rail.append(b);
    const head = sections.get(k)?.querySelector('.at-sec-h');
    if (head) { head.draggable = false; head.onclick = null; head.removeAttribute('data-tip'); }
  }
  function sync() {
    sections.forEach((n, k) => { buttons.get(k).hidden = n.hidden; });
    if (active()?.hidden) open('method');
    schedule();
  }
  const observer = new MutationObserver(sync);
  observer.observe(body, { childList: true, subtree: true, attributes: true, attributeFilter: ['hidden'] });
  const resize = new ResizeObserver(schedule); resize.observe(body);
  const originalOpen = view.open, originalDispose = view.dispose;
  // Internal registry navigation uses scrollIntoView; redirect its section target to the rail.
  const restore = [];
  sections.forEach((n, k) => {
    const old = n.scrollIntoView;
    n.scrollIntoView = () => open(k);
    restore.push(() => { n.scrollIntoView = old; });
  });
  view.open = next => { originalOpen(next); open(next); };
  view.dispose = () => { observer.disconnect(); resize.disconnect(); cancelAnimationFrame(pending); restore.forEach(f => f()); originalDispose(); };
  sync(); open(key);
  return view;
}
