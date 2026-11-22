// Model cards: an info button beside a model field opens the repo's README (front matter as a compact header) and
// config.json. Nothing from the card loads or navigates inside the app: images stay text, links copy their URL.
import { api } from './core.js';
import { el, signal } from './rx.js';
import { md } from './md.js';
import { openDialog, toast } from './ui.js';

const INFO = '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"><circle cx="8" cy="8" r="6.2"/><path d="M8 7.2v4M8 4.8v.1"/></svg>';
export const repoOf = v => {
  v = String(v ?? '').trim();
  return /^[A-Za-z0-9][\w.-]*\/[\w.-]+$/.test(v) || /^(\/|~|\.\.?\/)/.test(v) ? v : '';
};
const copy = (t, msg) => navigator.clipboard?.writeText(t).then(() => toast({ kind: 'ok', text: msg }));
const unq = s => s.trim().replace(/^["']|["']$/g, '').replace(/^\[|\]$/g, '');

function split(text) {
  const m = String(text || '').match(/^---\r?\n([\s\S]*?)\r?\n---[ \t]*(\r?\n|$)/);
  if (!m) return { meta: [], body: text || '' };
  const meta = [];
  let cur = null;
  for (const line of m[1].split(/\r?\n/)) {
    const t = line.trim();
    if (!t || t[0] === '#') continue;
    const k = !/^\s/.test(line) && line.match(/^([\w.-]+):\s*(.*)$/);
    if (k) { cur = [k[1], k[2] ? [unq(k[2])] : [], 0]; meta.push(cur); continue; }
    if (!cur) continue;
    const it = t.replace(/^-\s+/, '');
    if (/^[\w.-]+:(\s|$)/.test(it)) cur[2]++; else if (!cur[2]) cur[1].push(unq(it));
  }
  return { meta: meta.map(([k, v, n]) => [k, v.join(', ') + (n ? `${v.length ? ' · ' : ''}${n} nested fields` : '')]), body: text.slice(m[0].length) };
}
const pretty = t => { try { return JSON.stringify(JSON.parse(t), null, 2); } catch { return t; } };

export function openCard(repo) {
  openDialog('nx-card', { title: 'Model card', build: (body, sc, dlg) => {
    dlg.style.setProperty('--dw', '860px');
    const data = signal({ loading: true });
    api('/api/card', { repo }).then(r => { data.value = r; }, e => { data.value = { error: String(e.message || e) }; });
    const page = () => {
      const d = data.value;
      if (d.loading) return el('div', { class: 'at-muted' }, 'Reading the card…');
      const head = el('div', { class: 'at-row' }, el('code', { class: 'cd-id' }, d.repo || repo),
        d.source ? el('span', { class: 'at-tag' }, d.source === 'hub' ? 'Hub' : 'local') : null,
        d.url ? el('button', { class: 'b sm ghost', 'data-tip': d.url, onclick: () => copy(d.url, 'Link copied') }, 'Copy link') : null);
      if (d.error && d.readme == null && d.config == null) return [head, el('div', { class: 'at-err' }, d.error)];
      const { meta, body: text } = split(d.readme);
      const doc = el('div', { class: 'md cd-md', html: md(text, { safe: true }) });
      doc.addEventListener('click', e => { const u = e.target.closest('.nx-url'); if (u) copy(u.dataset.url, 'Link copied'); });
      doc.addEventListener('keydown', e => { const u = e.target.closest?.('.nx-url'); if (u && e.key === 'Enter') copy(u.dataset.url, 'Link copied'); });
      doc.querySelectorAll('.nx-url').forEach(u => { u.dataset.tip = u.dataset.url; });
      return [head,
        meta.length ? el('div', { class: 'at-kv cd-fm' }, meta.flatMap(([k, v]) => [el('span', null, k), el('b', null, v)])) : null,
        d.readme == null ? el('div', { class: 'at-muted' }, 'No README.md') : doc,
        d.config != null ? el('details', { class: 'cd-cfg' }, el('summary', null, 'config.json'), el('pre', null, pretty(d.config))) : null];
    };
    body.append(el('div', { class: 'cd-body nx-scroll' }, page));
  } });
}

export function cardButton(getRepo) {
  return el('button', { type: 'button', class: 'nx-icon-btn cd-info', html: INFO,
    disabled: () => !repoOf(getRepo()), 'data-tip': () => (repoOf(getRepo()) ? 'Model card' : 'Choose a model first'),
    onclick: () => { const r = repoOf(getRepo()); if (r) openCard(r); } });
}
