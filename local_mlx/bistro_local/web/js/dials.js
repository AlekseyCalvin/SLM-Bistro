// Settings drawn as instruments (2026-11-19, evening; WORKSPACE.md 2.4). A number is never typed: it is a track you
// drag, and its value is a readout you can scrub (drag sideways, arrow keys, wheel). Ranges come from the model and from
// evidence; the model's own recommendation is a gold tick on the track and a double-click on the name returns to it.
// Plain DOM: each maker returns { el, set(v), get() }. Labels carry the info-dock attributes, so hovering one shows its
// note; nothing is printed as a caption.
import { h } from './core.js';

const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const decimals = step => { const s = String(step ?? 1); return s.includes('e-') ? +s.split('e-')[1] : (s.split('.')[1] || '').length; };

// 1048576 → 1M · 32768 → 32K · 1536 → 1.5K · 0.95 → 0.95
export function fmt(v, step = 1, { unit = '', compact = true } = {}) {
  if (v == null || Number.isNaN(+v)) return '—';
  const n = +v, a = Math.abs(n);
  if (compact && Number.isInteger(n) && a >= 10000) {
    const [d, s] = a >= 1048576 ? [1048576, 'M'] : [1024, 'K'];
    const q = n / d;
    return (Number.isInteger(q) ? q : +q.toFixed(q >= 100 ? 0 : 1)) + s + unit;
  }
  if (Number.isInteger(n) && decimals(step) === 0) return n.toLocaleString('en-US') + unit;
  return (+n.toFixed(Math.max(decimals(step), 0))).toString() + unit;
}
export const bytes = b => (b == null ? '' : b >= 1024 ** 3 ? (b / 1024 ** 3).toFixed(b >= 10 * 1024 ** 3 ? 0 : 1) + ' GB' : Math.max(1, Math.round(b / 1024 ** 2)) + ' MB');

// a label that the info dock reads; double-click is offered to the caller (reset to the recommendation)
export function name(text, note, { tipmd, ondblclick } = {}) {
  const a = { class: 'dl-n has-info', 'data-tiph': text };
  if (note) a['data-note'] = note;
  if (tipmd) a['data-tipmd'] = tipmd;
  const el = h('span', a, text);
  if (ondblclick) el.addEventListener('dblclick', ondblclick);
  return el;
}

function mapper({ min, max, scale }) {
  if (scale === 'log' && max > min) {
    if (min > 0) return { to: v => Math.log(v / min) / Math.log(max / min), from: p => min * Math.pow(max / min, p) };
    return { to: v => Math.log1p(v - min) / Math.log1p(max - min), from: p => min + Math.expm1(p * Math.log1p(max - min)) };
  }
  return { to: v => (v - min) / ((max - min) || 1), from: p => min + p * (max - min) };
}

// o: { label, note, tipmd, min, max, value, step, scale, snap:[…], mark, neutral, offLabel, unit, format, onInput,
//      onCommit, disabled, why, compact }
export function dial(o) {
  let { min = 0, max = 1, step = 0.01 } = o;
  if (!(max > min)) max = min + (step || 1);
  let value = clamp(+(o.value ?? o.mark ?? min), min, max);
  let M = mapper({ min, max, scale: o.scale });
  const fill = h('span', { class: 'dl-fill' });
  const thumb = h('span', { class: 'dl-thumb' });
  const markEl = h('span', { class: 'dl-mark', hidden: true });
  const neutralEl = h('span', { class: 'dl-zero', hidden: true });
  const extra = h('span', { class: 'dl-extra' });   // further marks: o.marks = [{ value, cls, tip }]
  const track = h('div', { class: 'dl-track', role: 'slider', tabindex: o.disabled ? -1 : 0, 'aria-label': o.label, 'data-note': o.note },
    h('span', { class: 'dl-rail' }), fill, neutralEl, extra, markEl, thumb);
  const out = h('span', { class: 'dl-v', tabindex: -1, 'data-note': o.note });
  const label = name(o.label, o.note, { tipmd: o.tipmd, ondblclick: () => { if (o.mark != null) commit(o.mark, true); } });
  const el = h('div', { class: 'dl' + (o.disabled ? ' dis' : '') + (o.compact ? ' compact' : '') }, label, track, out);
  if (o.why) el.dataset.why = o.why;

  const quantize = v => {
    if (o.snap?.length) {
      const pv = M.to(v);
      let best = o.snap[0], bd = Infinity;
      for (const s of o.snap) { const d = Math.abs(M.to(clamp(s, min, max)) - pv); if (d < bd) { bd = d; best = s; } }
      return clamp(best, min, max);
    }
    const st = step || 0;
    v = st ? Math.round((v - min) / st) * st + min : v;
    return clamp(+v.toFixed(Math.max(decimals(st), 0)), min, max);
  };
  const show = () => {
    const p = clamp(M.to(value), 0, 1) * 100;
    fill.style.width = p + '%';
    thumb.style.left = p + '%';
    const isOff = o.neutral != null && value === o.neutral && o.offLabel;
    out.textContent = isOff ? o.offLabel : (o.format ? o.format(value) : fmt(value, step, { unit: o.unit || '' }));
    out.classList.toggle('off', !!isOff);
    track.setAttribute('aria-valuenow', String(value));
    track.setAttribute('aria-valuetext', out.textContent);
    if (o.mark != null) { markEl.hidden = false; markEl.style.left = clamp(M.to(o.mark), 0, 1) * 100 + '%'; markEl.dataset.on = String(value === o.mark); }
    if (o.neutral != null && o.neutral !== o.mark) { neutralEl.hidden = false; neutralEl.style.left = clamp(M.to(o.neutral), 0, 1) * 100 + '%'; }
    extra.replaceChildren(...(o.marks || []).filter(m => m.value != null && m.value >= min && m.value <= max)
      .map(m => h('span', { class: 'dl-mark2 ' + (m.cls || ''), style: { left: clamp(M.to(m.value), 0, 1) * 100 + '%' }, 'data-tip': m.tip || '' })));
  };
  const commit = (v, final) => {
    const q = quantize(v);
    if (q === value && !final) return;
    value = q; show();
    o.onInput?.(value);
    if (final) o.onCommit?.(value);
  };
  const atX = x => { const r = track.getBoundingClientRect(); return M.from(clamp((x - r.left) / (r.width || 1), 0, 1)); };
  const nudge = (k, e) => {
    if (o.snap?.length) {
      const i = o.snap.findIndex(s => s >= value - 1e-9);
      const at = i < 0 ? o.snap.length - 1 : i;
      return o.snap[clamp(at + k * (e.shiftKey ? 3 : 1), 0, o.snap.length - 1)];
    }
    if (o.scale === 'log') return M.from(clamp(M.to(value) + k * (e.shiftKey ? .1 : .02), 0, 1));
    return value + k * (step || (max - min) / 100) * (e.shiftKey ? 10 : 1);
  };
  if (!o.disabled) {
    track.addEventListener('pointerdown', e => {
      track.setPointerCapture(e.pointerId); track.focus(); commit(atX(e.clientX));
      const mv = ev => commit(atX(ev.clientX));
      const up = () => { track.removeEventListener('pointermove', mv); commit(value, true); };
      track.addEventListener('pointermove', mv);
      track.addEventListener('pointerup', up, { once: true });
      track.addEventListener('pointercancel', up, { once: true });
    });
    track.addEventListener('keydown', e => {
      const k = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 }[e.key];
      if (k) { e.preventDefault(); commit(nudge(k, e), true); }
      else if (e.key === 'Home') { e.preventDefault(); commit(min, true); }
      else if (e.key === 'End') { e.preventDefault(); commit(max, true); }
    });
    // the readout scrubs: drag sideways across it as if it were the track
    out.addEventListener('pointerdown', e => {
      out.setPointerCapture(e.pointerId);
      const r = track.getBoundingClientRect(), p0 = M.to(value), x0 = e.clientX;
      const mv = ev => commit(M.from(clamp(p0 + (ev.clientX - x0) / (r.width || 1), 0, 1)));
      const up = () => { out.removeEventListener('pointermove', mv); commit(value, true); };
      out.addEventListener('pointermove', mv);
      out.addEventListener('pointerup', up, { once: true });
    });
    el.addEventListener('wheel', e => {
      if (!e.altKey && !el.matches(':focus-within')) return;   // the panel keeps scrolling unless the dial is focused
      e.preventDefault(); commit(nudge(e.deltaY < 0 ? 1 : -1, e), true);
    }, { passive: false });
  }
  show();
  return {
    el,
    get: () => value,
    set(v) { value = clamp(+v, min, max); show(); },
    marks(list) { o.marks = list; show(); },
    range(lo, hi, mark) { min = lo; max = hi > lo ? hi : lo + (step || 1); if (mark !== undefined) o.mark = mark; M = mapper({ min, max, scale: o.scale }); value = clamp(value, min, max); show(); },
  };
}

// a joined switch of a few choices. options: [{ value, label, sub, note, tipmd, disabled, why, mark }]
export function seg(o) {
  let value = o.value;
  const box = h('div', { class: 'dl-seg' + (o.cls ? ' ' + o.cls : ''), role: 'radiogroup', 'aria-label': o.label || '' });
  const draw = () => {
    box.replaceChildren(...o.options.map(c => {
      const a = { type: 'button', class: 'dl-sb' + (c.sub ? ' two' : '') + (c.mark ? ' marked' : ''), role: 'radio',
        'aria-checked': String(c.value === value), disabled: c.disabled || undefined };
      if (c.note) { a['data-note'] = c.note; if (c.option) a['data-note-option'] = c.option; }
      if (c.live) a['data-note-live'] = c.live;
      if (c.note) { a['data-tiph'] = c.full || c.label; a.class += ' has-info'; }
      if (c.tipmd || c.why) { a['data-tipmd'] = c.why ? c.why : c.tipmd; a['data-tiph'] = c.full || c.label; a.class += ' has-info'; }
      const b = h('button', a, h('span', { class: 'dl-sl' }, c.label), c.sub ? h('span', { class: 'dl-ss' }, c.sub) : null,
        c.bar != null ? h('span', { class: 'dl-bar' }, h('i', { style: { width: Math.max(2, Math.min(100, c.bar * 100)).toFixed(1) + '%' } })) : null);
      b.onclick = () => { if (c.disabled) return; value = c.value; draw(); o.onPick?.(c.value, c); };
      return b;
    }));
  };
  draw();
  return { el: box, get: () => value, set(v) { value = v; draw(); }, options(list) { o.options = list; draw(); } };
}

// a labelled row: name on the left, the control(s) on the right
export function row(label, note, ...content) {
  return h('div', { class: 'dl-row', 'data-note': note }, typeof label === 'string' ? name(label, note) : label, h('div', { class: 'dl-c' }, ...content));
}
// the same with the control under its name, for a switch too wide to share a line
export function stack(label, note, ...content) {
  const r = row(label, note, ...content); r.classList.add('stack'); return r;
}

// an on/off switch with its name; why = the reason it cannot be changed here (shown in the note, never as a caption)
export function toggle(o) {
  let value = !!o.value;
  const b = h('button', { type: 'button', class: 'dl-tog', role: 'switch', 'aria-checked': String(value), disabled: o.disabled || undefined, 'aria-label': o.label, 'data-note': o.note, 'data-note-live': o.why });
  const label = name(o.label, o.note, { tipmd: o.why || o.tipmd });
  const el = h('div', { class: 'dl-row dl-switch' + (o.disabled ? ' dis' : '') }, label, h('div', { class: 'dl-c' }, b));
  b.onclick = () => { if (o.disabled) return; value = !value; b.setAttribute('aria-checked', String(value)); o.onChange?.(value); };
  return { el, get: () => value, set(v) { value = !!v; b.setAttribute('aria-checked', String(value)); } };
}

// a small head for a group of instruments
export const head = (text, note, ...extra) => h('div', { class: 'dl-h' }, name(text, note), ...extra);
