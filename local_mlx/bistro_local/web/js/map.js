// The 3-D map (feature atlas, activation/behaviour manifolds) and the click bridge for HTML instruments.
//
// Ported from `bistro/ui/viz.py:MAP_JS` (NEURONAUT's ManifoldView): the page draws every `.nx-mv` whose payload sits in
// its inert `script.nx-mv-data`; the same head script in the Gradio host used to draw them. The lean page renders the
// HTML itself, so it needs this module. Point/legend/chip clicks write the same JSON payload into the component's
// value in the store (the pick boxes are not laid out, but their Gradio change dependencies are registered), so Python
// receives exactly what a Gradio textbox change would have sent. No per-frame work runs unless a map is being dragged,
// resized or spun.
import { S, set } from './core.js';

const PAL = ['#3ecfe0', '#f0a848', '#b39df1', '#3fd07f', '#ff6b5e', '#c9a227', '#e9e6dd', '#5aa9ff', '#e07ab8', '#9fd356'];
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

function componentOf(elemId) {
  if (!elemId) return null;
  for (const k in S.comps) if (S.comps[k].p && S.comps[k].p.elem_id === elemId) return +k;
  return null;
}

function send(target, payload) {
  const id = componentOf(target);
  if (id == null) return false;
  set(id, JSON.stringify({ ...payload, t: Date.now() }));
  return true;
}

function build(root) {
  const dataEl = root.querySelector('script.nx-mv-data');
  if (!dataEl) return;
  const raw = dataEl.textContent || '{}';
  if (root.__nxRaw === raw) return;
  root.__nxRaw = raw;
  if (root.__nxDispose) root.__nxDispose();
  let v;
  try { v = JSON.parse(raw); } catch { return; }
  const $ = s => root.querySelector(s);
  const canvas = $('canvas');
  if (!canvas) return;
  const TIPS = {
    '.mv-search': 'Filter points by feature id or hover text',
    '.mv-lat': 'Show or hide the fitted lattice or curve through the centroids',
    '.mv-spin': 'Rotate the view continuously; the motion stops when the pointer drags',
    '.mv-fit': 'Return to the first orientation and zoom',
    '.mv-out': 'Zoom out',
    '.mv-in': 'Zoom in',
  };
  for (const [sel, text] of Object.entries(TIPS)) {
    const node = $(sel);
    if (node && !node.getAttribute('data-tip')) node.setAttribute('data-tip', text);
  }
  const ctx = canvas.getContext('2d');
  const abort = new AbortController();
  const on = (node, event, fn, opts) => node && node.addEventListener(event, fn, { ...(opts || {}), signal: abort.signal });
  let pts = [], nodes = [], rows = v.rows | 0, cols = v.cols | 0, sel = null, hov = null, gesture = null, mouse = null;
  let frame = 0, dead = false, showLat = true, spin = !!v.spin, last = 0, W = 1, H = 300, dpr = 1;
  let yaw = .7, pitch = -.32, zoom = 1, center = [0, 0, 0], radius = 1, proj = [], nproj = [], query = '';

  const req = () => { if (!dead && !frame) frame = requestAnimationFrame(draw); };
  const local = e => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
  const rot = a => {
    const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    const x = cy * a[0] + sy * a[2], z = -sy * a[0] + cy * a[2];
    return [x, cp * a[1] - sp * z, sp * a[1] + cp * z];
  };
  const P = a => {
    const q = rot([a[0] - center[0], a[1] - center[1], a[2] - center[2]]);
    const s = Math.min(W, H) * .40 * zoom / radius;
    return [W / 2 + q[0] * s, H / 2 - q[1] * s, q[2]];
  };
  const hexrgb = h => { h = h.replace('#', ''); return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)]; };
  const hue = a => {
    const n = Math.hypot(a[0] - center[0], a[1] - center[1], a[2] - center[2]) || 1;
    return [0, 1, 2].map(i => Math.round(255 * clamp(.5 + .5 * (a[i] - center[i]) / n, 0, 1)));
  };
  const resize = () => {
    if (dead) return;
    const r = $('.mv-stage').getBoundingClientRect();
    W = Math.max(1, r.width); H = Math.max(1, r.height); dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
    req();
  };
  const reset = () => { yaw = .7; pitch = -.32; zoom = 1; req(); };
  const visible = p => !query || (p.t || '').toLowerCase().includes(query) || String(p.i) === query;
  const nearest = (x, y) => {
    let best = null, d0 = 144, d;
    if (showLat) for (let i = 0; i < nproj.length; i++) {
      const n = nproj[i];
      d = (n.s[0] - x) ** 2 + (n.s[1] - y) ** 2;
      if (d < d0) { d0 = d; best = { kind: 'node', index: n.k }; }
    }
    if (best) return best;
    d0 = 100;
    for (let i = proj.length - 1; i >= 0; i--) {
      const p = proj[i];
      if (!visible(p)) continue;
      d = (p.s[0] - x) ** 2 + (p.s[1] - y) ** 2;
      if (d < d0) { d0 = d; best = { kind: 'point', index: p.i }; }
    }
    return best;
  };
  const say = t => { $('.mv-hint').textContent = t; };
  const describe = h => {
    if (!h) return v.hint || 'Hover or tap a point.';
    if (h.kind === 'node') {
      const r = Math.floor(h.index / Math.max(1, cols)), c = h.index % Math.max(1, cols);
      return `Waypoint ${h.index} · lattice row ${r + 1}, column ${c + 1}`;
    }
    const p = pts.find(x => x.i === h.index);
    if (!p) return '';
    return (p.t || ('#' + p.i)) + (p.info ? '\n' + p.info : '');
  };
  const choose = h => {
    if (!h) return;
    sel = h;
    say(describe(h));
    req();
    if (v.target) send(v.target, { key: v.key || '', kind: h.kind, index: h.index });
  };
  function draw(t) {
    frame = 0;
    if (dead) return;
    if (spin && !gesture) { yaw += Math.min(50, (t || 0) - last || 16) * .00035; frame = requestAnimationFrame(draw); }
    last = t || 0;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    if (!pts.length) {
      ctx.fillStyle = '#94917f'; ctx.font = '13px system-ui'; ctx.textAlign = 'center';
      ctx.fillText(String(v.message || 'Nothing to map yet'), W / 2, H / 2);
      return;
    }
    let ymin = Infinity, xs = [Infinity, -Infinity], zs = [Infinity, -Infinity], i;
    for (i = 0; i < pts.length; i++) {
      const a = pts[i].xyz;
      ymin = Math.min(ymin, a[1]); xs = [Math.min(xs[0], a[0]), Math.max(xs[1], a[0])]; zs = [Math.min(zs[0], a[2]), Math.max(zs[1], a[2])];
    }
    const fy = ymin - .35 * radius, pad = .08 * radius;
    const corners = [[xs[0] - pad, fy, zs[0] - pad], [xs[1] + pad, fy, zs[0] - pad], [xs[1] + pad, fy, zs[1] + pad], [xs[0] - pad, fy, zs[1] + pad]].map(P);
    ctx.fillStyle = 'rgba(233,230,221,.045)'; ctx.strokeStyle = 'rgba(233,230,221,.10)';
    ctx.beginPath(); corners.forEach((c, j) => { j ? ctx.lineTo(c[0], c[1]) : ctx.moveTo(c[0], c[1]); }); ctx.closePath(); ctx.fill(); ctx.stroke();
    ctx.fillStyle = 'rgba(0,0,0,.5)';
    for (i = 0; i < pts.length; i++) { const s = P([pts[i].xyz[0], fy, pts[i].xyz[2]]); ctx.globalAlpha = .10 * pts[i].n + .02; ctx.fillRect(s[0] - 1, s[1] - 1, 2, 2); }
    ctx.globalAlpha = 1;
    proj = pts.map(p => ({ ...p, s: P(p.xyz) })).sort((a, b) => a.s[2] - b.s[2]);
    if (v.edges && v.edges.length) {
      ctx.strokeStyle = 'rgba(201,162,39,.35)'; ctx.lineWidth = 1; ctx.beginPath();
      const idx = {}; proj.forEach(p => { idx[p.i] = p; });
      v.edges.forEach(e => { const a = idx[e[0]], b = idx[e[1]]; if (a && b) { ctx.moveTo(a.s[0], a.s[1]); ctx.lineTo(b.s[0], b.s[1]); } });
      ctx.stroke();
    }
    for (i = 0; i < proj.length; i++) {
      const p = proj[i], c = p.c, on_ = visible(p), al = on_ ? 1 : .12, rad = p.r || 2.1;
      ctx.fillStyle = `rgba(${c[0]},${c[1]},${c[2]},${(.08 * p.n + .02) * al})`;
      ctx.beginPath(); ctx.arc(p.s[0], p.s[1], rad * 2.4, 0, 6.283); ctx.fill();
      ctx.fillStyle = `rgba(${c[0]},${c[1]},${c[2]},${(.25 + .75 * p.n) * al})`;
      ctx.beginPath(); ctx.arc(p.s[0], p.s[1], rad, 0, 6.283); ctx.fill();
    }
    if (v.labels) {
      ctx.font = '11px "IBM Plex Mono",monospace'; ctx.fillStyle = 'rgba(233,230,221,.78)';
      for (i = 0; i < proj.length; i++) { const q = proj[i]; if (q.lab && visible(q)) ctx.fillText(q.lab, q.s[0] + 5, q.s[1] - 4); }
    }
    nproj = nodes.map(n => ({ ...n, s: P(n.xyz) }));
    if (showLat && nproj.length) {
      ctx.strokeStyle = 'rgba(201,162,39,.75)'; ctx.lineWidth = 1.3; ctx.beginPath();
      if (rows > 0 && cols > 0) {
        nproj.forEach(n => { const r = Math.floor(n.k / cols), c = n.k % cols; [[r, c + 1], [r + 1, c]].forEach(m => {
          if (m[0] < rows && m[1] < cols) { const o = nproj[m[0] * cols + m[1]]; if (o) { ctx.moveTo(n.s[0], n.s[1]); ctx.lineTo(o.s[0], o.s[1]); } }
        }); });
      } else {
        for (i = 1; i < nproj.length; i++) { ctx.moveTo(nproj[i - 1].s[0], nproj[i - 1].s[1]); ctx.lineTo(nproj[i].s[0], nproj[i].s[1]); }
      }
      ctx.stroke();
      nproj.forEach(n => {
        const c = n.c; ctx.fillStyle = `rgb(${c[0]},${c[1]},${c[2]})`; ctx.strokeStyle = '#c9a227'; ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.arc(n.s[0], n.s[1], 5, 0, 6.283); ctx.fill(); ctx.stroke();
      });
    }
    function mark(h, c) {
      if (!h) return;
      let s = null;
      if (h.kind === 'node') { const n = nproj.find(x => x.k === h.index); if (n) s = n.s; }
      else { const p = proj.find(x => x.i === h.index); if (p) s = p.s; }
      if (s) { ctx.strokeStyle = c; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(s[0], s[1], 9, 0, 6.283); ctx.stroke(); }
    }
    if (mouse && !gesture) { const hh = nearest(mouse[0], mouse[1]); if (JSON.stringify(hh) !== JSON.stringify(hov)) { hov = hh; say(describe(hh || sel)); } }
    mark(sel, '#ff6b5e'); mark(hov, '#e9e6dd');
    const o = P(center); ctx.font = '11px system-ui'; ctx.lineWidth = 1;
    const ax = v.axes || ['u1', 'u2', 'u3'];
    [[0, ax[0], '#3ecfe0'], [1, ax[1], '#b39df1'], [2, ax[2], '#f0a848']].forEach(z => {
      const w = center.slice(); w[z[0]] += radius * .28; const q = P(w);
      ctx.strokeStyle = z[2] + '88'; ctx.beginPath(); ctx.moveTo(o[0], o[1]); ctx.lineTo(q[0], q[1]); ctx.stroke();
      ctx.fillStyle = z[2]; ctx.fillText(z[1], q[0] + 3, q[1] - 3);
    });
  }
  function update() {
    pts = [];
    (v.points || []).forEach(p => { if (Array.isArray(p.xyz) && p.xyz.length === 3 && p.xyz.every(Number.isFinite)) pts.push(p); });
    let frame_ = pts;
    if (v.fit === 'nodes') {
      const fn = (v.nodes || []).filter(n => Array.isArray(n.xyz) && n.xyz.every(Number.isFinite));
      if (fn.length > 1) frame_ = fn;
    }
    center = frame_.length ? [0, 1, 2].map(i => frame_.reduce((a, p) => a + p.xyz[i], 0) / frame_.length) : [0, 0, 0];
    const ds = frame_.map(p => Math.hypot(p.xyz[0] - center[0], p.xyz[1] - center[1], p.xyz[2] - center[2])).sort((a, b) => a - b);
    radius = Math.max(1e-6, ds.length ? ds[Math.floor(ds.length * .98)] : 1) * (v.fit === 'nodes' ? 1.25 : 1);
    pts.forEach(p => { p.n = (typeof p.n === 'number') ? p.n : 1; p.c = p.col ? hexrgb(p.col) : (typeof p.g === 'number' ? hexrgb(PAL[p.g % PAL.length]) : hue(p.xyz)); });
    nodes = (v.nodes || []).filter(n => Array.isArray(n.xyz) && n.xyz.every(Number.isFinite)).map(n => ({ ...n, c: hue(n.xyz) }));
    $('.mv-title').textContent = v.title || 'Manifold';
    $('.mv-sub').textContent = v.subtitle || '';
    $('.mv-count').textContent = pts.length ? `${pts.length} shown${v.total ? ' / ' + v.total : ''} ${v.unit || 'points'}` : '';
    const lg = $('.mv-legend');
    if (lg) {
      lg.innerHTML = '';
      (v.legend || []).forEach((L, i) => {
        const s = document.createElement('span'), dot = document.createElement('i');
        dot.style.background = L.col || PAL[(L.g == null ? i : L.g) % PAL.length];
        s.appendChild(dot); s.appendChild(document.createTextNode(L.t)); lg.appendChild(s);
      });
    }
    if (!nodes.length && $('.mv-lat')) $('.mv-lat').style.display = 'none';
    say(describe(sel));
    req();
  }
  on($('.mv-fit'), 'click', reset);
  on($('.mv-in'), 'click', () => { zoom = Math.min(8, zoom * 1.4); req(); });
  on($('.mv-out'), 'click', () => { zoom = Math.max(.25, zoom / 1.4); req(); });
  on($('.mv-lat'), 'click', e => { showLat = !showLat; e.currentTarget.setAttribute('aria-pressed', showLat); req(); });
  on($('.mv-spin'), 'click', e => { spin = !spin; e.currentTarget.setAttribute('aria-pressed', spin); req(); });
  const sb = $('.mv-search');
  on(sb, 'input', () => { query = (sb.value || '').trim().toLowerCase(); req(); });
  on(canvas, 'wheel', e => { e.preventDefault(); e.stopPropagation(); zoom = clamp(zoom * Math.exp(-e.deltaY * .001), .25, 8); req(); }, { passive: false });
  on(canvas, 'pointerdown', e => {
    if (e.pointerType === 'mouse' && e.button !== 0) return;
    if (gesture) return;
    const l = local(e);
    gesture = { id: e.pointerId, x: l[0], y: l[1], lx: l[0], ly: l[1], moved: false };
    canvas.setPointerCapture(e.pointerId);
  });
  on(canvas, 'pointermove', e => {
    const [x, y] = local(e);
    if (gesture) {
      if (gesture.id !== e.pointerId) return;
      if (!gesture.moved && Math.hypot(x - gesture.x, y - gesture.y) < 5) return;
      yaw += (x - gesture.lx) * .008; pitch = clamp(pitch + (y - gesture.ly) * .008, -1.5, 1.5);
      gesture.moved = true; gesture.lx = x; gesture.ly = y;
    } else mouse = [x, y];
    req();
  });
  function end(e, cancel) {
    if (!gesture || gesture.id !== e.pointerId) return;
    const click = !cancel && !gesture.moved;
    gesture = null;
    if (canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
    if (click) { const l = local(e); choose(nearest(l[0], l[1])); }
    req();
  }
  on(canvas, 'pointerup', e => end(e, false));
  on(canvas, 'pointercancel', e => end(e, true));
  on(canvas, 'lostpointercapture', () => { gesture = null; });
  on(canvas, 'pointerleave', () => { mouse = null; hov = null; say(describe(sel)); req(); });
  on(canvas, 'keydown', e => {
    const k = e.key;
    if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', '+', '-', 'Home', 'Enter'].includes(k)) return;
    e.preventDefault();
    if (k === 'ArrowLeft') yaw -= .15;
    if (k === 'ArrowRight') yaw += .15;
    if (k === 'ArrowUp') pitch = Math.max(-1.5, pitch - .15);
    if (k === 'ArrowDown') pitch = Math.min(1.5, pitch + .15);
    if (k === '+') zoom = Math.min(8, zoom * 1.4);
    if (k === '-') zoom = Math.max(.25, zoom / 1.4);
    if (k === 'Home') reset();
    if (k === 'Enter' && hov) choose(hov);
    req();
  });
  const ob = new ResizeObserver(resize);
  ob.observe($('.mv-stage'));
  root.__nxDispose = () => { if (dead) return; dead = true; abort.abort(); ob.disconnect(); cancelAnimationFrame(frame); };
  resize();
  update();
}

function scan() {
  document.querySelectorAll('.nx-mv').forEach(root => {
    try { build(root); } catch (e) { console.warn('nx-mv', e); }
  });
}

// One delegated handler for every instrument that carries data-nx-send (map points, chips, coloured tokens). Gradio's
// own hidden pick boxes are not in the lean layout, so the payload goes into the component value in the store and its
// registered change dependency runs exactly as a textbox edit would.
function bridge(e) {
  const el = e.target && e.target.closest ? e.target.closest('[data-nx-send]') : null;
  if (!el) return;
  let payload;
  try { payload = JSON.parse(el.getAttribute('data-nx-send')); } catch { return; }
  if (!send(el.getAttribute('data-nx-target'), payload)) return;
  e.preventDefault();
  e.stopPropagation();
}

if (!window.__nxMapBooted) {
  window.__nxMapBooted = true;
  let queued = false;
  new MutationObserver(() => {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => { queued = false; scan(); });
  }).observe(document.documentElement, { childList: true, subtree: true, characterData: true });
  document.addEventListener('DOMContentLoaded', scan);
  document.addEventListener('click', bridge, true);
  scan();
}
