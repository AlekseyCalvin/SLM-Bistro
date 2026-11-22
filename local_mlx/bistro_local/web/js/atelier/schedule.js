import { h, esc } from '../core.js';
import { spectrum } from '../instruments.js';
const key = s => String(s || '').split(' ')[0].toLowerCase();
export function schedule(host, o = {}) {
    host.classList.add('ins-schedule');
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    host.append(svg);
    let S = { data: null, name: 'cosine', lr: .0002, warmup: .05, steps: 60, epochSteps: 0, evalEvery: 0, saveEvery: 0, step: null }, geo, drag = null, peakStart = 0;
    function render() {
        const W = Math.max(260, host.clientWidth), H = host.clientHeight || 230, px = parseFloat(getComputedStyle(document.documentElement).fontSize), P = px * 3.6, b = H - px * 1.5, t = px * 1.4;
        svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
        const ys = S.data?.curves?.[key(S.name)];
        if (!Array.isArray(ys) || !ys.length) {
            svg.innerHTML = `<text x="8" y="30">${esc(S.data?.errors?.[key(S.name)] || 'Reading the real schedule…')}</text>`;
            return;
        }
        const max = Math.max(S.lr, ...ys, 1e-12), X = v => P + v / Math.max(1, S.steps - 1) * (W - P - 10), Y = v => b - v / max * (b - t), ii = S.data.indices;
        geo = { W, H, P, b, t, max };
        let s = `<defs><linearGradient id="sch-line"><stop stop-color="#e0567a"/><stop offset=".5" stop-color="#c9a227"/><stop offset="1" stop-color="#3ecfe0"/></linearGradient></defs>`;
        for (let j = 0; j <= 3; j++) {
            const y = t + (b - t) * j / 3, v = max * (1 - j / 3);
            s += `<path d="M${P},${y}H${W - 8}" stroke="rgba(233,230,221,.09)"/><text x="${P - 8}" y="${y + 4}" text-anchor="end">${v.toExponential(1)}</text>`;
        }
        const marks = (every, col, dash) => { if (!(every > 0))
            return; const count = Math.ceil(S.steps / every), skip = Math.max(1, Math.ceil(count / 24)); for (let n = 1; n <= count; n += skip) {
            const i = Math.round(n * every);
            if (i >= S.steps)
                continue;
            s += `<path d="M${X(i)},${t}V${b}" stroke="${col}" stroke-dasharray="${dash}" opacity=".35"/>`;
        } };
        marks(S.epochSteps, '#b39df1', '2 6');
        marks(S.evalEvery, '#3fd07f', '3 4');
        marks(S.saveEvery, '#c9a227', '6 5');
        let d = '';
        ys.forEach((v, i) => { d += i ? `H${X(ii[i])}V${Y(v)}` : `M${X(ii[i])},${Y(v)}`; });
        s += `<path d="${d}" fill="none" stroke="url(#sch-line)" stroke-width="2.8"/>`;
        const warm = Math.min(S.steps - 1, Math.round(S.warmup * S.steps)), x = X(warm), y = Y(S.lr);
        s += `<circle data-handle="peak" tabindex="0" role="slider" aria-label="Learning rate" cx="${x}" cy="${y}" r="7" fill="#f0e7cd" stroke="#121315" stroke-width="2"/><path data-handle="warmup" d="M${x - 8},${b + 2}h16l-8,-10z" fill="#f0a848"/>`;
        const canFloor = S.data.floor_support?.[key(S.name)];
        s += `<circle ${canFloor ? 'data-handle="floor" tabindex="0" role="slider" aria-label="Minimum learning rate"' : ''} cx="${X(S.steps - 1)}" cy="${Y(canFloor ? S.floor || 0 : ys.at(-1))}" r="7" fill="#b39df1"><title>${canFloor ? 'Drag the decay floor. Warm-up may start below it; the last update may remain above it.' : 'Last update rate. This schedule has no editable decay floor.'}</title></circle>`;
        s += `<text x="${P}" y="${H - 2}">0</text><text x="${W - 8}" y="${H - 2}" text-anchor="end">${S.steps} updates</text>`;
        if (S.step != null) {
            const i = ii.reduce((best, v, j) => Math.abs(v - S.step) < Math.abs(ii[best] - S.step) ? j : best, 0);
            s += `<circle cx="${X(ii[i])}" cy="${Y(ys[i])}" r="6" fill="#3ecfe0" stroke="#f0e7cd"/>`;
        }
        svg.innerHTML = s;
    }
    const move = e => { if (!drag || !geo)
        return; const r = svg.getBoundingClientRect(); if (drag === 'peak') {
        S.lr = +Math.max(S.floor || 0, 1e-9, geo.max * (geo.b - (e.clientY - r.top)) / (geo.b - geo.t)).toPrecision(4);
        o.onInput?.({ learning_rate: S.lr });
    }
    else if (drag === 'floor') {
        S.floor = +Math.max(0, Math.min(S.lr, geo.max * (geo.b - (e.clientY - r.top)) / (geo.b - geo.t))).toPrecision(4);
        o.onInput?.({ min_lr: S.floor });
    } else {
        S.warmup = +Math.max(0, Math.min(.3, (e.clientX - r.left - geo.P) / (geo.W - geo.P - 10))).toFixed(3);
        o.onInput?.({ warmup: S.warmup });
    } render(); };
    svg.addEventListener('pointerdown', e => { drag = e.target.dataset.handle; if (!drag)
        return; peakStart = S.lr; svg.setPointerCapture(e.pointerId); e.preventDefault(); move(e); });
    svg.addEventListener('pointermove', move);
    const end = () => { drag = null; };
    svg.addEventListener('pointerup', end);
    svg.addEventListener('pointercancel', end);
    svg.addEventListener('keydown', e => { if (!['peak', 'floor'].includes(e.target.dataset.handle) || !['ArrowUp', 'ArrowDown'].includes(e.key))
        return; e.preventDefault(); if (e.target.dataset.handle === 'floor') { S.floor = Math.max(0, Math.min(S.lr, (S.floor || 0) + S.lr * (e.key === 'ArrowUp' ? .01 : -.01))); o.onInput?.({ min_lr: +S.floor.toPrecision(4) }); }
        else { S.lr *= e.key === 'ArrowUp' ? 1.1 : 1 / 1.1; o.onInput?.({ learning_rate: +S.lr.toPrecision(4) }); } render(); });
    const ro = new ResizeObserver(render);
    ro.observe(host);
    return { set(p) { Object.assign(S, p); render(); }, destroy() { ro.disconnect(); } };
}
export function scheduleStrip(host, onSelect) {
    host.classList.add('a-sched-strip');
    let signature = '';
    const buttons = new Map();
    return { set(data, current) {
            const list = () => Object.keys(data?.curves || {}).map(n => buttons.get(n)).filter(Boolean);
            const next = JSON.stringify([data, current]);
            if (next === signature)
                return list();
            signature = next;
            Object.entries(data?.curves || {}).forEach(([name, ys], i) => {
                const ok = Array.isArray(ys), max = ok ? Math.max(...ys, 1e-12) : 1;
                const points = ok ? ys.map((v, j) => `${j / Math.max(1, ys.length - 1) * 100},${29 - v / max * 27}`).join(' ') : '';
                let b = buttons.get(name);
                if (!b) {
                    b = h('button', { class: 'b tog', 'aria-pressed': String(key(current) === name), 'data-note': 'atelier.scheduler', 'data-note-option': name,
                        'data-tip': data.errors?.[name] || data.classes?.[name] || '', disabled: !ok, onclick: () => onSelect(name) }, name.replaceAll('_', ' '));
                    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
                    svg.setAttribute('viewBox', '0 0 100 32');
                    b.prepend(svg);
                    buttons.set(name, b);
                    host.append(b);
                }
                b.disabled = !ok;
                b.setAttribute('aria-pressed', String(key(current) === name));
                b.querySelector('svg').innerHTML = `<polyline points="${points}" fill="none" stroke="${spectrum(i / Math.max(1, Object.keys(data.curves).length - 1))}" stroke-width="2"/>`;
            });
            return list();
        } };
}
