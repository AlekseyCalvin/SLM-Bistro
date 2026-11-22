// A small 3D canvas: lines, points and labels inside the unit cube, turned by dragging. No library.
// items: {t:'line', pts:[[x,y,z]…], c:'gilt'|[r,g,b], c2:[r,g,b] (gradient end), w, a} · {t:'pt', p, c, r, a} · {t:'text', p, s, c}
const RGB = { gilt: [201, 162, 39], teal: [62, 207, 224], verm: [226, 62, 58], ink: [233, 230, 221], sepia: [148, 145, 127], viri: [63, 208, 127], helio: [179, 157, 241] };
const rgb = c => Array.isArray(c) ? c : RGB[c] || RGB.ink;

export function scene(host, o = {}) {
  const cv = document.createElement('canvas');
  cv.className = 'sc3';
  host.append(cv);
  const g = cv.getContext('2d');
  const home = { yaw: o.yaw ?? -0.6, pitch: o.pitch ?? 0.38, zoom: 1 };
  let items = [], { yaw, pitch, zoom } = home, spin = !!o.spin, raf = 0, W = 0, H = 0, drag = null, last = 0, dirty = true, seen = true;

  function fit() {
    const r = cv.getBoundingClientRect(), d = Math.min(2, window.devicePixelRatio || 1);
    if (!r.width || !r.height) return false;
    const w = Math.round(r.width * d), hh = Math.round(r.height * d);
    if (cv.width !== w || cv.height !== hh) { cv.width = w; cv.height = hh; }
    W = r.width; H = r.height;
    g.setTransform(d, 0, 0, d, 0, 0);
    return true;
  }
  function proj(p) {
    const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    const x = p[0] * cy + p[2] * sy, z = -p[0] * sy + p[2] * cy;
    const y = p[1] * cp - z * sp, d = p[1] * sp + z * cp;   // d: distance into the screen
    const f = 4 / (4 + d);
    const s = Math.min(W * 0.6, H) * 0.31 * zoom * f;
    return [W / 2 + x * s, H / 2 - y * s, d, f];
  }
  const fade = d => 0.3 + 0.7 * Math.max(0, Math.min(1, (1.75 - d) / 3.5));

  function draw() {
    dirty = false;
    if (!fit()) return;
    g.clearRect(0, 0, W, H);
    const ops = [];
    for (const it of items) {
      if (it.t === 'line') {
        const P = it.pts.map(proj), n = P.length - 1, c0 = rgb(it.c), c1 = it.c2 ? rgb(it.c2) : null;
        for (let i = 1; i <= n; i++) {
          const k = c1 ? i / n : 0;
          ops.push([(P[i][2] + P[i - 1][2]) / 2, 0, P[i - 1], P[i], c1 ? c0.map((v, j) => v + (c1[j] - v) * k) : c0, it.w || 1.3, it.a ?? 1]);
        }
      } else if (it.t === 'pt') { const P = proj(it.p); ops.push([P[2], 1, P, it.r || 3, rgb(it.c), it.a ?? 1, it.ring]); }
      else if (it.t === 'text') { const P = proj(it.p); ops.push([P[2] - 9, 2, P, it.s, rgb(it.c || 'sepia'), it.al || 'left']); }
    }
    ops.sort((a, b) => b[0] - a[0]);
    const px = parseFloat(getComputedStyle(document.documentElement).fontSize) || 16;
    g.lineCap = 'round';
    for (const q of ops) {
      const f = fade(q[0]);
      if (q[1] === 0) {
        g.strokeStyle = `rgba(${q[4].map(Math.round).join(',')},${(q[6] * f).toFixed(3)})`;
        g.lineWidth = q[5] * (0.6 + 0.4 * q[2][3]);
        g.beginPath(); g.moveTo(q[2][0], q[2][1]); g.lineTo(q[3][0], q[3][1]); g.stroke();
      } else if (q[1] === 1) {
        const col = `rgba(${q[4].join(',')},${(q[5] * f).toFixed(3)})`;
        g.beginPath(); g.arc(q[2][0], q[2][1], q[3] * q[2][3], 0, 6.2832);
        if (q[6]) { g.strokeStyle = col; g.lineWidth = 1.6; g.stroke(); } else { g.fillStyle = col; g.fill(); }
      } else {
        g.font = `${px.toFixed(1)}px "IBM Plex Mono", ui-monospace, monospace`;
        g.textAlign = q[5]; g.textBaseline = 'middle';
        g.fillStyle = `rgba(${q[4].join(',')},.95)`;
        g.fillText(q[3], q[2][0], q[2][1]);
      }
    }
  }
  function tick(t) {
    raf = 0;
    if (!cv.isConnected) return;
    const moving = spin && seen && !document.hidden && !document.documentElement.classList.contains('nx-still');
    if (moving && !drag) { yaw += Math.min(0.05, (t - last) / 1000 * 0.12); dirty = true; }
    last = t;
    if (dirty && seen) draw();
    if (moving) raf = requestAnimationFrame(tick);
  }
  const kick = () => { dirty = true; if (!raf) raf = requestAnimationFrame(tick); };

  cv.addEventListener('pointerdown', e => { drag = [e.clientX, e.clientY, yaw, pitch]; cv.setPointerCapture(e.pointerId); });
  cv.addEventListener('pointermove', e => {
    if (!drag) return;
    yaw = drag[2] + (e.clientX - drag[0]) * 0.008;
    pitch = Math.max(-1.45, Math.min(1.45, drag[3] + (e.clientY - drag[1]) * 0.008));
    kick();
  });
  const up = () => { drag = null; };
  cv.addEventListener('pointerup', up); cv.addEventListener('pointercancel', up);
  const ro = new ResizeObserver(kick);
  ro.observe(cv);
  const io = new IntersectionObserver(es => { seen = es.at(-1).isIntersecting; if(seen)kick(); }); io.observe(cv);
  const resume = () => { if(!document.hidden)kick(); }; document.addEventListener('visibilitychange',resume);
  const mo = new MutationObserver(kick); mo.observe(document.documentElement,{attributes:true,attributeFilter:['class']});

  return {
    el: cv,
    set(list) { items = list || []; kick(); },
    spin(v) { spin = v ?? !spin; last = performance.now(); kick(); return spin; },
    zoom(f) { zoom = Math.max(0.4, Math.min(3, zoom * f)); kick(); },
    reset() { ({ yaw, pitch, zoom } = home); kick(); },
    dispose() { ro.disconnect(); io.disconnect(); mo.disconnect(); document.removeEventListener('visibilitychange',resume); cancelAnimationFrame(raf); cv.remove(); },
  };
}
