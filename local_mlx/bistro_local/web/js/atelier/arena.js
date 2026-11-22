import { h, api } from '../core.js';
import { spectrum } from '../instruments.js';
import { requestLane } from './requests.js';
// The host returns identified numeric trajectories at the current, applicable settings.
// The relief is the analytic Rosenbrock surface sampled here; it is not the language model's loss surface.
export function arena(host) {
    const title = h('div', { class: 'a-label' }, 'Optimizer arena'), canvas = h('canvas', { class: 'a-arena' }), legend = h('div', { class: 'a-read' }), notice = h('div', { class: 'a-read' });
    const surface = h('select', { class: 'in', 'aria-label': 'Arena surface' }, ...['rosenbrock', 'rastrigin', 'beale', 'saddle_valley'].map(k => h('option', { value: k }, k.replaceAll('_', ' '))));
    surface.onchange = () => { key = ''; update(); };
    notice.hidden = true;
    host.append(title, surface, canvas, legend, notice);
    const g = canvas.getContext('2d');
    let S = {}, paths = [], key = '';
    const domain = () => surface.value === 'rastrigin' ? [-2.2, 2.2, -2.2, 2.2, 0, 0] : surface.value === 'beale' ? [-1.5, 4, -1.5, 2, 3, .5] : surface.value === 'saddle_valley' ? [-1.5, 2.5, -2, 2, 1, Math.sqrt(.35 / .3)] : [-1.8, 1.8, -.8, 2.2, 1, 1];
    const loss = (x, y) => surface.value === 'rastrigin' ? 20 + x * x - 10 * Math.cos(2 * Math.PI * x) + y * y - 10 * Math.cos(2 * Math.PI * y) : surface.value === 'beale' ? (1.5 - x + x * y) ** 2 + (2.25 - x + x * y * y) ** 2 + (2.625 - x + x * y * y * y) ** 2 : surface.value === 'saddle_valley' ? .4 * (x - 1) ** 2 - .35 * y * y + .15 * ((x - 1) ** 4 + y ** 4) + 1 : (1 - x) ** 2 + 50 * (y - x * x) ** 2;
    function draw() {
        const W = canvas.clientWidth, H = canvas.clientHeight || 240, d = Math.min(2, devicePixelRatio || 1);
        canvas.width = W * d;
        canvas.height = H * d;
        g.setTransform(d, 0, 0, d, 0, 0);
        g.clearRect(0, 0, W, H);
        if (!W)
            return;
        const [x0, x1, y0, y1, mx, my] = domain(), dx = x1 - x0, dy = y1 - y0;
        const project = (x, y, z) => [W * .5 + ((x - (x0 + x1) / 2) / dx - (y - (y0 + y1) / 2) / dy * .5) * W * .85, H * .7 - ((y - y0) / dy + Math.log10(1 + Math.max(0, z)) * .25) * H * .45];
        for (let j = 27; j >= 0; j--)
            for (let i = 0; i < 32; i++) {
                const x = x0 + i / 32 * (x1 - x0), y = y0 + j / 28 * (y1 - y0), dx = (x1 - x0) / 32, dy = (y1 - y0) / 28, v = loss(x, y), P = [[x, y], [x + dx, y], [x + dx, y + dy], [x, y + dy]].map(([a, b]) => project(a, b, loss(a, b)));
                g.beginPath();
                P.forEach((p, k) => k ? g.lineTo(...p) : g.moveTo(...p));
                g.closePath();
                g.fillStyle = spectrum(.12 + .8 * (1 - Math.min(1, Math.log10(1 + v) / 3.3)), .42);
                g.fill();
                g.strokeStyle = 'rgba(233,230,221,.06)';
                g.lineWidth = .4;
                g.stroke();
            }
        paths.forEach((p, i) => { g.strokeStyle = i ? '#3ecfe0' : '#ff8a80'; g.lineWidth = 2.5; g.beginPath(); p.forEach(([x, y], j) => { const P = project(x, y, loss(x, y)); j ? g.lineTo(...P) : g.moveTo(...P); }); g.stroke(); });
        const minima = surface.value === 'saddle_valley' ? [[mx, my], [mx, -my]] : [[mx, my]];
        for (const [mx, my] of minima) {
        const [x, y] = project(mx, my, loss(mx, my));
        g.strokeStyle = '#f0e7cd';
        g.lineWidth = 2;
        g.beginPath();
        g.arc(x, y, 5, 0, Math.PI * 2);
        g.stroke();
        g.font = `${parseFloat(getComputedStyle(document.documentElement).fontSize)}px 'IBM Plex Mono'`;
        g.fillStyle = '#f0e7cd';
        g.fillText('min ' + loss(mx, my).toFixed(2), Math.max(4, Math.min(W - 80, x + 10)), y + 8);
        }
    }
    let timer;
    async function update() {
        if (!canvas.clientWidth) return;
        const k = JSON.stringify([S, surface.value]);
        if (key === k)
            return;
        key = k;
        paths = [];
        draw();
        if (S.supported === false) {
            comparison.set(null);
            notice.textContent = 'This optimizer cannot run in the current training protocol. The constructor catalog explains the requirement.';
            legend.textContent = 'Rosenbrock analytic relief · minimum (1, 1)';
            return;
        }
        notice.textContent = `${surface.value.replaceAll('_', ' ')} · ${S.fw === 'mlx' ? 'MLX' : 'PyTorch'} on CPU · current constructor settings, weight decay and supported protocol · 90 constant-rate updates`;
        title.dataset.tip = notice.textContent;
        legend.textContent = 'Computing actual optimizer paths…';
        comparison.set({ spec: S.spec, fw: S.fw, surface: surface.value, steps: 90 });
    }
    const comparison = requestLane({
        wait: 500,
        request: payload => api('/api/train/arena', payload),
        success(r, payload) {
            paths = r.trajectories.map(t => t.points);
            legend.textContent = `${r.framework === 'mlx' ? 'MLX' : 'PyTorch'} · lr ${payload.spec.learning_rate} · shared protocol · AdamW baseline\n` + r.trajectories.map((t, i) => `${i ? 'Cyan' : 'Red'}: ${t.label} · loss ${t.initial_loss.toPrecision(4)} → ${t.final_loss.toPrecision(4)} · ${t.updates} updates · distance ${t.distance_to_minimum.toPrecision(3)}${t.termination ? ' · ' + t.termination : ''}`).join('\n');
            legend.dataset.tip = r.trajectories.map(t => t.class + ' · ' + t.summary).join('\n') + '\n' + r.basis;
            draw();
        },
        error(e) { legend.textContent = 'Comparison unavailable: ' + e.message; },
    });
    const ro = new ResizeObserver(() => { draw(); update(); });
    ro.observe(canvas);
    return { set(s) { S = s; clearTimeout(timer); timer = setTimeout(update, 500); }, destroy() { comparison.dispose(); clearTimeout(timer); ro.disconnect(); } };
}
