// Drawn controls · Claude, 2026-11-12. The reference for how instruments in this kit look and move
// (contract: local_mlx/docs/plans/2026-11-12-overhaul.md → Design language). Plain DOM, no framework: each maker takes a
// host element and returns { set(values), destroy() }; call set() from an effect. A control is drawn from its value and
// is itself what you drag; exact numbers stay in ordinary fields beside it. One shared animation loop, paused for
// instruments that are off screen, for a hidden page, and for html.nx-still (which still gets a static frame).
const TAU = Math.PI * 2;
export const SPECTRUM = ['#c1272d', '#e0567a', '#f0a848', '#c9a227', '#3fd07f', '#3ecfe0', '#b39df1'];   // the sigil's petals
const RGB = SPECTRUM.map(h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16)));
export function spectrum(t, a = 1) {
  t = Math.min(1, Math.max(0, t)) * (RGB.length - 1);
  const i = Math.min(RGB.length - 2, Math.floor(t)), f = t - i, c = RGB[i].map((v, k) => Math.round(v + (RGB[i + 1][k] - v) * f));
  return `rgba(${c[0]},${c[1]},${c[2]},${a})`;
}

// Ornaments, by meaning. Fantasy Clipart contributes these three glyphs and no others (owner's choice).
export const GLYPH = {
  budget: ['Fantasy Clipart', '9'],   // the purse: what a run costs in memory
  resume: ['Fantasy Clipart', 'I'],   // the phoenix: resume or fork from a checkpoint
  remove: ['Fantasy Clipart', 'C'],   // skull and raven: deleting, and its confirmation
  aim: ['Lovemarks', 'b'],            // bow and arrow: target modules, Find a model
  bloom: ['Lovemarks', '0'],          // the rose: a run that finished
  bouquet: ['Lovemarks', 'y'],        // SALON results
  carat: ['Lovemarks', '2'],          // the diamond ring: precision, quantization
  letter: ['Lovemarks', 'i'],         // a message; the empty chat
  post: ['Lovemarks', 'j'],
  gift: ['Lovemarks', 'a'],           // push to the Hub, export
  turn: ['Alchemy', 'B'],             // work in progress: turns slowly while a load or job runs (owner-approved, 2026-11-14)
};
export const NLA_RAIL = { load: 'e', read: "'", variance: ')', scan: 'm', rewrite: '', oracle: 'B' };   // in the 'Alchemy' face
export function glyph(name, cls = '') {
  const [family, ch] = GLYPH[name], s = document.createElement('span');
  s.className = ('gl ' + cls).trim(); s.style.fontFamily = `'${family}'`; s.textContent = ch; s.setAttribute('aria-hidden', 'true');
  return s;
}

// ── shared loop ──
const LIVE = new Set();
let raf = 0;
const still = () => document.hidden || document.documentElement.classList.contains('nx-still') || document.documentElement.classList.contains('nx-calm');
function tick(now) {
  raf = 0;
  for (const it of LIVE) {
    if (it.host.isConnected) it.was = true; else if (it.was || ++it.orphan > 900) { it.stop(); continue; }
    if (it.was && it.seen && (!still() || it.dirty)) { it.dirty = false; it.draw(now / 1000); }
  }
  if (LIVE.size && (!still() || [...LIVE].some(it => it.dirty))) raf = requestAnimationFrame(tick);
}
window.addEventListener('bistro:wake', () => { if (LIVE.size && !raf) raf = requestAnimationFrame(tick); });
document.addEventListener('visibilitychange', () => { if (!document.hidden && LIVE.size && !raf) raf = requestAnimationFrame(tick); });
const kick = () => { if (!raf && LIVE.size) raf = requestAnimationFrame(tick); };
function animate(host, draw) {
  const it = { host, draw, seen: true, dirty: true, was: false, orphan: 0 };
  const io = new IntersectionObserver(es => { it.seen = es[es.length - 1].isIntersecting; it.dirty = true; kick(); });
  io.observe(host);
  it.stop = () => { LIVE.delete(it); io.disconnect(); };
  LIVE.add(it);
  if (!raf) raf = requestAnimationFrame(tick);
  return it;
}
function canvas(host) {
  const c = document.createElement('canvas'), g = c.getContext('2d');
  host.append(c);
  const fit = () => {
    const r = c.getBoundingClientRect(), d = Math.min(2, window.devicePixelRatio || 1), w = Math.max(1, Math.round(r.width * d)), h = Math.max(1, Math.round(r.height * d));
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    g.setTransform(d, 0, 0, d, 0, 0); g.clearRect(0, 0, r.width, r.height);
    return [r.width, r.height];
  };
  return [c, g, fit];
}
const esc = s => String(s ?? '').replace(/[&<>"]/g, m => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[m]));
const gb = v => (v >= 10 ? v.toFixed(0) : v.toFixed(1));
const hash = (i, k) => { let x = Math.imul(i + 1, 374761393) ^ Math.imul(k + 7, 668265263); x = Math.imul(x ^ (x >>> 13), 1274126177); return ((x ^ (x >>> 16)) >>> 0) / 4294967296; };

// ── iris: the adapter ──
// Rank is how many independent directions the adapter may move the weights in: that many petals open from the centre,
// in up to three counter-turning rings. Their light is the effective scale (α/r, or α/√r when rank-stabilised). Dropout
// puts that share of petals out, a different set each beat. The outer ticks are the frozen weights; the arc on the rim
// is α. Drag a petal tip to set the rank, the rim to set α; arrow keys step the rank, with Shift α.
//   iris(host, { value: { rank, alpha, dropout, rs, max, alphaMax }, onInput: patch => … })
export const RANKS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512];
export function iris(host, o = {}) {
  const S = { rank: 16, alpha: 32, dropout: 0, rs: false, max: 512, alphaMax: 1024, ...(o.value || {}) };
  host.classList.add('ins-iris'); host.tabIndex = 0; host.setAttribute('role', 'slider'); host.setAttribute('aria-label', 'Adapter rank');
  const [c, g, fit] = canvas(host);
  const scale = () => (S.rs ? S.alpha / Math.sqrt(S.rank) : S.alpha / S.rank);
  const aria = () => { host.setAttribute('aria-valuenow', S.rank); host.setAttribute('aria-valuetext', `rank ${S.rank}, alpha ${S.alpha}, scale ${scale().toFixed(2)}`); };
  const emit = p => { Object.assign(S, p); it.dirty = true; kick(); aria(); o.onInput?.(p); };
  const geo = (w, h) => { const R = Math.min(w, h) / 2 - 15; return [w / 2, h / 2, R, R * .27]; };
  const openOf = r => .12 + .88 * Math.log2(Math.max(1, r)) / Math.log2(S.max);

  const it = animate(host, t => {
    const [w, h] = fit(), [cx, cy, R, r0] = geo(w, h), reach = R * .9;
    g.save(); g.translate(cx, cy); g.rotate(t * .03); g.lineWidth = 1;                           // the frozen lattice
    for (let i = 0; i < 96; i++) {
      const a = i / 96 * TAU, l = i % 8 ? 4 : 10;
      g.strokeStyle = `rgba(233,230,221,${i % 8 ? .17 : .4})`;
      g.beginPath(); g.moveTo(Math.cos(a) * (R - l), Math.sin(a) * (R - l)); g.lineTo(Math.cos(a) * R, Math.sin(a) * R); g.stroke();
    }
    g.restore();
    const light = Math.min(1, .3 + .3 * Math.log2(1 + scale())), beat = Math.floor(t / .7), open = openOf(S.rank);
    const rings = [[Math.min(S.rank, 64), 1, .05], [Math.min(Math.max(S.rank - 64, 0), 64), .76, -.08], [Math.min(Math.round(Math.max(S.rank - 128, 0) / 6), 64), .52, .12]];
    g.globalCompositeOperation = 'lighter';
    rings.forEach(([n, ext, turn], k) => {
      if (!n) return;
      const r1 = r0 + (reach - r0) * open * ext, half = Math.PI / n * .88, belly = r0 + (r1 - r0) * .62;
      for (let i = 0; i < n; i++) {
        const a = i / n * TAU + t * turn + k * .41, out = hash(i + k * 97, beat) < S.dropout;
        const p = (r, q) => [cx + Math.cos(q) * r, cy + Math.sin(q) * r], [x0, y0] = p(r0, a), [x1, y1] = p(r1, a);
        g.beginPath(); g.moveTo(x0, y0); g.quadraticCurveTo(...p(belly, a - half), x1, y1); g.quadraticCurveTo(...p(belly, a + half), x0, y0);
        const fill = g.createLinearGradient(x0, y0, x1, y1), hue = (i / n + k * .17) % 1, al = out ? .05 : light * (k ? .5 : .78);
        fill.addColorStop(0, spectrum(hue, al * .35)); fill.addColorStop(1, spectrum(hue, al));
        g.fillStyle = fill; g.fill();
      }
    });
    g.globalCompositeOperation = 'source-over';
    const sweep = Math.max(.02, Math.log2(Math.max(1, S.alpha)) / Math.log2(S.alphaMax)) * TAU * .998, a0 = -Math.PI / 2;   // α on the rim
    g.lineWidth = 3.5; g.lineCap = 'round';
    g.strokeStyle = 'rgba(233,230,221,.1)'; g.beginPath(); g.arc(cx, cy, R + 8, 0, TAU); g.stroke();
    const rim = g.createConicGradient ? g.createConicGradient(a0, cx, cy) : null;
    if (rim) SPECTRUM.forEach((col, i) => rim.addColorStop(i / (SPECTRUM.length - 1) * .98, col));
    g.strokeStyle = rim || '#c9a227'; g.beginPath(); g.arc(cx, cy, R + 8, a0, a0 + sweep); g.stroke();
    const kx = cx + Math.cos(a0 + sweep) * (R + 8), ky = cy + Math.sin(a0 + sweep) * (R + 8);
    g.fillStyle = '#f0e7cd'; g.strokeStyle = '#121315'; g.lineWidth = 2; g.beginPath(); g.arc(kx, ky, 6, 0, TAU); g.fill(); g.stroke();
    g.fillStyle = 'rgba(14,15,17,.9)'; g.beginPath(); g.arc(cx, cy, r0 - 2, 0, TAU); g.fill();                                 // the pupil carries the number
    g.strokeStyle = 'rgba(233,230,221,.3)'; g.lineWidth = 1; g.stroke();
    g.fillStyle = '#f0e7cd'; g.textAlign = 'center'; g.textBaseline = 'middle';
    g.font = `800 ${Math.max(16, r0 * (S.rank > 99 ? .78 : .95))}px Krong, sans-serif`; g.fillText(String(S.rank), cx, cy + 1);
  });

  const at = e => { const r = c.getBoundingClientRect(), x = e.clientX - r.left - r.width / 2, y = e.clientY - r.top - r.height / 2; return [Math.hypot(x, y), Math.atan2(y, x), ...geo(r.width, r.height).slice(2)]; };
  let mode = null, lastU = 0;
  const move = e => {
    const [dist, ang, R, r0] = at(e);
    if (mode === 'alpha') {
      const u = ((ang + Math.PI / 2 + TAU) % TAU) / TAU;
      if (Math.abs(u - lastU) > .5) return;                       // no jump across the top
      lastU = u;
      const a = Math.max(1, Math.round(2 ** (u * Math.log2(S.alphaMax))));
      if (a !== S.alpha) emit({ alpha: a });
    } else {
      const u = Math.min(1, Math.max(0, ((dist - r0) / (R * .9 - r0) - .12) / .88)), want = 2 ** (u * Math.log2(S.max));
      const r = RANKS.filter(v => v <= S.max).reduce((b, v) => (Math.abs(Math.log(v / want)) < Math.abs(Math.log(b / want)) ? v : b));
      if (r !== S.rank) emit({ rank: r });
    }
  };
  c.addEventListener('pointerdown', e => {
    const [dist, , R] = at(e);
    mode = dist > R - 2 ? 'alpha' : 'rank'; lastU = Math.log2(Math.max(1, S.alpha)) / Math.log2(S.alphaMax);
    c.setPointerCapture(e.pointerId); host.focus(); move(e);
  });
  c.addEventListener('pointermove', e => { if (mode) move(e); });
  const end = () => { mode = null; };
  c.addEventListener('pointerup', end); c.addEventListener('pointercancel', end);
  host.addEventListener('keydown', e => {
    const d = { ArrowUp: 1, ArrowRight: 1, ArrowDown: -1, ArrowLeft: -1 }[e.key];
    if (!d) return;
    e.preventDefault();
    if (e.shiftKey) return emit({ alpha: Math.min(S.alphaMax, Math.max(1, d > 0 ? S.alpha * 2 : Math.round(S.alpha / 2))) });
    const list = RANKS.filter(v => v <= S.max), i = list.findIndex(v => v >= S.rank);
    emit({ rank: list[Math.min(list.length - 1, Math.max(0, (i < 0 ? list.length - 1 : i) + d))] });
  });
  aria();
  return { set(p) { Object.assign(S, p); it.dirty = true; kick(); aria(); }, scale, destroy: it.stop };
}

// ── helix: something is being brought in ──
// Two strands turn about each other; the rungs between them light from left to right as the work completes
// (frac 0…1). With no known total (frac null) a band of light travels instead: never a made-up percentage.
//   helix(host).set({ frac, state: 'run' | 'done' | 'fail' | 'idle' })
export function helix(host) {
  const S = { frac: null, state: 'idle' };
  host.classList.add('ins-helix');
  const [, g, fit] = canvas(host);
  let shown = 0;
  const it = animate(host, t => {
    const [w, h] = fit(), n = Math.max(16, Math.round(w / 22)), pad = 12, dx = (w - pad * 2) / (n - 1), cy = h / 2, A = h / 2 - 9;
    const turn = S.state === 'fail' ? 2 : t * (S.state === 'run' ? 1.5 : .35), pulse = (t * 9) % n;
    shown += ((S.state === 'done' ? 1 : S.frac ?? 0) - shown) * .14;
    const lit = x => (S.state === 'idle' ? false : S.state === 'done' || S.state === 'fail' ? x <= shown * (n - 1) + .01 || S.state === 'done'
      : S.frac == null ? Math.min(Math.abs(x - pulse), n - Math.abs(x - pulse)) < 3.2 : x <= shown * (n - 1));
    const col = (x, a) => (S.state === 'fail' ? `rgba(255,107,94,${a})` : spectrum(.14 + .86 * x / (n - 1), a));
    const ph = x => x * .56 - turn;
    for (let i = 0; i < n; i++) {                                                             // rungs
      const s = Math.sin(ph(i)), x = pad + i * dx, on = lit(i);
      g.strokeStyle = on ? col(i, .8) : 'rgba(233,230,221,.11)'; g.lineWidth = on ? 2.2 : 1;
      g.beginPath(); g.moveTo(x, cy + A * s); g.lineTo(x, cy - A * s); g.stroke();
    }
    const sub = 5;
    for (const front of [false, true]) for (const sign of [1, -1]) for (let j = 0; j < (n - 1) * sub; j++) {   // far strand first, then the near one
      const xa = j / sub, xb = (j + 1) / sub, z = sign * Math.cos(ph((xa + xb) / 2));
      if (z >= 0 !== front) continue;
      const near = (z + 1) / 2, on = lit(xa);
      g.strokeStyle = on ? col(xa, .35 + .65 * near) : `rgba(233,230,221,${.1 + .22 * near})`; g.lineWidth = 1.1 + 2.6 * near; g.lineCap = 'round';
      g.shadowBlur = on && front ? 9 : 0; g.shadowColor = on ? col(xa, .9) : 'transparent';
      g.beginPath(); g.moveTo(pad + xa * dx, cy + sign * A * Math.sin(ph(xa))); g.lineTo(pad + xb * dx, cy + sign * A * Math.sin(ph(xb))); g.stroke();
    }
    g.shadowBlur = 0;
  });
  return { set(p) { Object.assign(S, p); it.dirty = true; kick(); }, destroy: it.stop };
}

// The whole progress panel: helix, what is happening, and the stages with their real counts.
//   loadPanel(host).set({ title, source, elapsed, stages: [{ label, state: 'wait'|'run'|'done'|'fail', detail, frac }], error, fix })
export function loadPanel(host) {
  host.classList.add('ins-load');
  host.innerHTML = '<div class="ld-head"><span class="ld-title"></span><span class="ld-sub"></span><span class="ld-time"></span></div><div class="ld-helix"></div><ol class="ld-stages"></ol><div class="ld-err" hidden></div>';
  const q = s => host.querySelector(s), hx = helix(q('.ld-helix'));
  return {
    set(p) {
      q('.ld-title').textContent = p.title || ''; q('.ld-sub').textContent = p.source || '';
      q('.ld-time').textContent = p.elapsed != null ? `${p.elapsed.toFixed(p.elapsed < 10 ? 1 : 0)} s` : '';
      const st = p.stages || [], run = st.find(s => s.state === 'run'), failed = !!p.error || st.some(s => s.state === 'fail');
      const done = st.length > 0 && st.every(s => s.state === 'done');
      hx.set({ state: failed ? 'fail' : done ? 'done' : run ? 'run' : 'idle', frac: done ? 1 : run?.frac ?? null });
      q('.ld-stages').innerHTML = st.map(s => {
        const duration = s.duration;
        const elapsed = duration < .1 ? `${Math.round(duration * 1000)} ms` : `${duration?.toFixed(duration < 10 ? 1 : 0)} s`;
        const time = Number.isFinite(duration) ? `<span class="ld-stage-time">${elapsed}</span>` : '';
        const count = s.state === 'run' && s.frac != null
          ? `<progress class="ld-stage-progress" max="1" value="${s.frac}" aria-label="${esc(s.label)}"></progress>` : '';
        return `<li data-s="${esc(s.state)}"><span class="ld-stage-name"><span>${esc(s.label)}</span>${time}</span>${s.detail ? `<small>${esc(s.detail)}</small>` : ''}${count}</li>`;
      }).join('');
      const err = q('.ld-err'); err.hidden = !p.error;
      err.innerHTML = p.error ? esc(p.error) + (p.fix ? `<b>${esc(p.fix)}</b>` : '') : '';
    },
    destroy: hx.destroy,
  };
}

// ── strata: the memory a run needs, against what the machine has ──
//   strata(host).set(budget)   budget = { total_gb, reserve_gb, other_gb, parts: [{ key, label, gb, note }], peak_gb, fits, offload_gb, basis, error_pct }
// The bar spans the larger of the machine and the need; the bright line is physical memory, the hatching before it the
// reserve kept for the system. What crosses the line would go to swap or offload.
export function strata(host, o = {}) {
  host.classList.add('ins-strata');
  const compact = !!o.compact;
  if (compact) host.classList.add('st-compact');
  host.innerHTML = compact
    ? '<div class="st-bar"><div class="st-segs"></div><i class="st-reserve"></i><i class="st-total"></i></div><div class="st-sum"></div>'
    : '<div class="st-head"><b class="st-title"></b><span class="st-sum"></span></div><div class="st-bar"><div class="st-segs"></div><i class="st-reserve"></i><i class="st-total"></i></div><div class="st-key"></div>';
  const q = s => host.querySelector(s), segs = q('.st-segs'), nodes = new Map();
  // a label is printed inside its segment only when it fits there; the key below always carries it
  const fitLabels = () => { if (compact) return; for (const n of nodes.values()) n.firstChild.style.visibility = n.firstChild.offsetWidth + 6 <= n.dataset.share * segs.clientWidth ? '' : 'hidden'; };
  const ro = new ResizeObserver(fitLabels); if (!compact) ro.observe(segs);
  if (!compact) document.fonts?.ready.then(fitLabels);
  const titleEl = q('.st-title');
  if (titleEl) titleEl.textContent = o.title || 'Memory this run needs';
  return {
    set(b) {
      const parts = [{ key: 'other', label: 'Everything else running', gb: b.other_gb || 0 }, ...(b.parts || [])].filter(p => p.gb > 0.005);
      const need = parts.reduce((s, p) => s + p.gb, 0), span = Math.max(b.total_gb, b.peak_gb ?? need) * 1.03, pct = v => `${(v / span * 100).toFixed(2)}%`;
      host.dataset.fit = b.fits || 'ok';
      if (!compact) {
        q('.st-sum').textContent = `${gb(b.peak_gb ?? need)} of ${gb(b.total_gb)} GB at the peak · ` + (b.basis === 'measured' ? 'measured' : `estimate, ±${Math.round(b.error_pct ?? 15)}%`)
          + (b.offload_gb > 0.05 ? ` · ${gb(b.offload_gb)} GB would be offloaded` : '');
      } else {
        const free = (b.total_gb || 0) - (b.reserve_gb || 0) - (b.peak_gb ?? need);
        const runGb = Math.max(0, (b.peak_gb ?? need) - (b.other_gb || 0));
        q('.st-sum').textContent = `${gb(runGb)} GiB run · ${free >= 0 ? gb(free) + ' GiB free after' : gb(-free) + ' GiB over'} · ${b.basis || 'estimate'}`;
      }
      const seen = new Set();
      parts.forEach((p, i) => {
        let n = nodes.get(p.key);
        if (!n) { n = document.createElement('i'); n.className = 'st-seg'; n.append(document.createElement('span')); nodes.set(p.key, n); }
        segs.append(n); seen.add(p.key);
        n.style.setProperty('--c', p.key === 'other' ? '#5d5e66' : spectrum(parts.length > 2 ? (i - 1) / (parts.length - 2) : .5));
        n.style.width = pct(p.gb); n.firstChild.textContent = p.label; n.dataset.share = p.gb / span;
        n.dataset.tip = `${p.label} · ${gb(p.gb)} GB${p.note ? ' · ' + p.note : ''}`;
      });
      for (const [k, n] of nodes) if (!seen.has(k)) { n.remove(); nodes.delete(k); }
      q('.st-total').style.left = pct(b.total_gb);
      const res = q('.st-reserve'); res.style.left = pct(b.total_gb - (b.reserve_gb || 0)); res.style.width = pct(b.reserve_gb || 0);
      fitLabels();
      const keyEl = q('.st-key');
      if (keyEl) keyEl.innerHTML = parts.map((p, i) => `<span><i style="--c:${p.key === 'other' ? '#5d5e66' : spectrum(parts.length > 2 ? (i - 1) / (parts.length - 2) : .5)}"></i>${esc(p.label)} <b>${gb(p.gb)}</b></span>`).join('');
    },
    destroy() { ro.disconnect(); },
  };
}

// ── lengths: the real token lengths of the split, and where the cut falls ──
//   lengths(host, { onInput: limit => … }).set({ hist: { edges, counts }, tokens: { p50, p90, p99, max }, n, limit, policy: 'truncate' | 'drop' })
// Bar heights are square-rooted so the long tail stays visible. Drag anywhere to move the cut.
export function lengths(host, o = {}) {
  const S = { hist: null, tokens: null, n: 0, limit: 2048, policy: 'truncate', step: 16 };
  host.classList.add('ins-len');
  host.innerHTML = '<svg></svg><div class="len-read"></div>';
  const svg = host.firstChild, read = host.lastChild;
  let W = 600, span = [0, 1];
  const H = 168, base = 138;
  function render() {
    if (!S.hist?.counts?.length) { svg.innerHTML = ''; read.textContent = 'Choose a dataset to see how long its rows are.'; return; }
    W = Math.max(240, svg.clientWidth || 600); svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    const { edges, counts } = S.hist, lo = edges[0], hi = Math.max(edges[edges.length - 1], S.limit * 1.04), top = Math.max(...counts, 1);
    span = [lo, hi];
    const X = v => 6 + (v - lo) / (hi - lo) * (W - 12), Y = c => base - Math.sqrt(c / top) * (base - 22);
    let s = '<defs><pattern id="len-h" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="6" height="6" fill="rgba(240,168,72,.16)"/><rect width="2" height="6" fill="rgba(240,168,72,.85)"/></pattern></defs>';
    let over = 0;
    counts.forEach((c, i) => {
      const a = edges[i], b = edges[i + 1], x0 = X(a), x1 = X(b), y = Y(c), cutIn = S.limit > a && S.limit < b;
      const share = b <= S.limit ? 0 : a >= S.limit ? 1 : (b - S.limit) / (b - a);
      over += c * share;
      const rect = (xa, xb, fill) => (xb - xa > .2 && c ? `<rect x="${xa.toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(.6, xb - xa - 1).toFixed(1)}" height="${(base - y).toFixed(1)}" fill="${fill}"/>` : '');
      const inC = spectrum(i / Math.max(1, counts.length - 1), .9), outC = S.policy === 'drop' ? 'rgba(193,39,45,.3)' : 'url(#len-h)';
      s += cutIn ? rect(x0, X(S.limit), inC) + rect(X(S.limit), x1, outC) : rect(x0, x1, share ? outC : inC);
    });
    s += `<line x1="6" x2="${W - 6}" y1="${base}" y2="${base}" stroke="rgba(233,230,221,.3)"/>`;
    let free = Infinity;                                     // right to left, so the longest row always keeps its label
    for (const [k, lab] of [['max', 'longest'], ['p99', '99%'], ['p90', '90%'], ['p50', 'half']]) {
      const v = S.tokens?.[k];
      if (v == null) continue;
      const x = X(v), text = `${lab} ${v}`, tw = text.length * 8.6, end = x + tw / 2 > W - 4, right = end ? x : x + tw / 2;
      s += `<line x1="${x}" x2="${x}" y1="${base}" y2="${base + 6}" stroke="#ab9f84"/>`;
      if (right + 10 > free) continue;
      free = right - tw;
      s += `<text x="${x}" y="${base + 22}" text-anchor="${end ? 'end' : 'middle'}">${text}</text>`;
    }
    const cx = X(S.limit), right = cx > W - 120;
    s += `<line x1="${cx}" x2="${cx}" y1="14" y2="${base}" stroke="#f0e7cd" stroke-width="2"/><path d="M${cx - 7} 4h14l-7 11z" fill="#f0e7cd"/>`
      + `<text class="len-cut-t" x="${cx + (right ? -12 : 12)}" y="15" text-anchor="${right ? 'end' : 'start'}">cut at ${S.limit}</text>`;
    svg.innerHTML = s;
    const rows = Math.round(over), pc = S.n ? (over / S.n * 100) : 0;
    read.innerHTML = rows ? `<b>${rows.toLocaleString()}</b> of <b>${S.n.toLocaleString()}</b> rows are longer than the cut (<b>${pc.toFixed(pc < 10 ? 1 : 0)}%</b>): ${S.policy === 'drop' ? 'they are left out of training' : 'their overflow is cut away'}.`
      : `All <b>${S.n.toLocaleString()}</b> rows fit under the cut.`;
  }
  let drag = false;
  const put = e => {
    const r = svg.getBoundingClientRect(), u = Math.min(1, Math.max(0, (e.clientX - r.left - 6) / (r.width - 12)));
    const v = Math.max(S.step, Math.round((span[0] + u * (span[1] - span[0])) / S.step) * S.step);
    if (v !== S.limit) { S.limit = v; render(); o.onInput?.(v); }
  };
  svg.addEventListener('pointerdown', e => { if (!S.hist) return; drag = true; svg.setPointerCapture(e.pointerId); put(e); });
  svg.addEventListener('pointermove', e => { if (drag) put(e); });
  const end = () => { drag = false; };
  svg.addEventListener('pointerup', end); svg.addEventListener('pointercancel', end);
  const ro = new ResizeObserver(render); ro.observe(svg);
  return { set(p) { Object.assign(S, p); render(); }, destroy() { ro.disconnect(); } };
}
