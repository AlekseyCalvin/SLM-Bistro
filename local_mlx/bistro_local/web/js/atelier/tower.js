import { spectrum } from '../instruments.js';
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
export function blockIndices(value, n) {
    if (Array.isArray(value))
        return value;
    if (value && typeof value === 'object')
        return Array.from({ length: Math.max(0, value.end - value.start) }, (_, i) => i + value.start);
    const start = value === 'top-half' ? Math.floor(n / 2) : value === 'top-quarter' ? Math.floor(n * 3 / 4) : 0;
    return Array.from({ length: n - start }, (_, i) => start + i);
}
export function targetNames(value) {
    if (Array.isArray(value))
        return value;
    return !value || value === 'all-linear' ? [] : String(value).split('(')[0].split(',').map(x => x.trim()).filter(Boolean);
}
const hue = { attn: .14, mlp: .72, conv: .95, norm: .45, other: .38 };
// A real header map. Module columns, ascending blocks, a draggable interval and exact cell identities.
// Cell exceptions override the module columns / block interval in both runners and the budget.
export function tower(host, o = {}) {
    host.classList.add('ins-tower');
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    host.append(svg);
    let S = { facts: null, targets: 'all-linear', blocks: 'all', mask: [], rank: 16, adapter: 'lora', trainEmbeddings: false, disabled: false }, drag = null, geo = null;
    const namesOf = () => [...new Set([...S.facts.pattern].sort((a, b) => (hue[a.kind] ?? .38) - (hue[b.kind] ?? .38)).map(p => p.name))];
    const baseOn = (i, name) => blockIndices(S.blocks, S.facts.layers).includes(i) && (!targetNames(S.targets).length || targetNames(S.targets).some(t => name === t || name.endsWith('.' + t)));
    const isOn = (i, name) => S.mask?.find(r => r.block === i && r.module === name)?.train ?? baseOn(i, name);
    function render() {
        const focused = svg.contains(document.activeElement) ? document.activeElement.dataset : null;
        const focusCell = focused?.cell, focusColumn = focused?.col;
        const f = S.facts;
        if (!f?.pattern?.length) {
            svg.innerHTML = '<text x="8" y="32">Choose a model to read its blocks.</text>';
            return;
        }
        const W = Math.max(220, host.clientWidth), H = host.clientHeight || 270, left = 40, top = 72, bottom = H - 28;
        svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
        const patterns = [...f.pattern].sort((a, b) => (hue[a.kind] ?? .38) - (hue[b.kind] ?? .38));
        const names = [...new Set(patterns.map(p => p.name))];
        const cols = names.length || 1, cw = (W - left - 8) / cols, n = f.layers, rh = (bottom - top) / Math.max(1, n), targets = targetNames(S.targets), blocks = blockIndices(S.blocks, n);
        geo = { top, bottom, n, rh };
        let s = `<defs><linearGradient id="tw-roof"><stop stop-color="#c1272d"/><stop offset=".5" stop-color="#c9a227"/><stop offset="1" stop-color="#3ecfe0"/></linearGradient></defs>`;
        s += `<path d="M${left - 4},${top - 8}L${left + (W - left) / 2},${top - 28}L${W - 5},${top - 8}Z" fill="url(#tw-roof)" opacity="${S.adapter === 'full' || S.trainEmbeddings ? .95 : .18}"/>`;
        s += `<text x="${W / 2}" y="18" text-anchor="middle">head</text>`;
        const kindLabel = k => ({ attn: 'attention', mlp: 'MLP', conv: 'conv', other: 'other' }[k] || k);
        names.forEach((name, j) => {
            const ps = patterns.filter(p => p.name === name), p = ps[0], x = left + j * cw;
            const short = name.split('.').at(-1).replace(/_proj$/, '').replace(/_projection$/, '').replace(/input_layernorm/, 'in').replace(/post_attention_layernorm/, 'post');
            s += `<text class="tw-head" data-col="${j}" tabindex="0" role="button" aria-label="Toggle ${esc(name)}" x="${x + cw / 2}" y="${top - 32}" text-anchor="middle" fill="${spectrum(hue[p.kind] ?? .38)}"><title>${esc(kindLabel(p.kind) + ' · ' + name)}</title>${esc(short)}</text>`;
            for (let i = 0; i < n; i++) {
                const actual = ps.find(p => (p.layers || []).includes(i));
                if (!actual)
                    continue;
                const on = S.adapter === 'full' || actual.kind !== 'norm' && actual.in != null && isOn(i, name);
                const y = bottom - (i + 1) * rh, light = .3 + .65 * Math.min(1, Math.log2(S.rank + 1) / 8);
                const w = Math.max(1, cw - 3), h = Math.max(1, rh - 1);
                const shape = f.quant ? `<path d="M${x + 1},${y + h}V${y + 2}H${x + 4}V${y}H${x + w}V${y + h - 2}H${x + w - 3}V${y + h}Z"` : `<rect x="${x + 1}" y="${y}" width="${w}" height="${h}"`;
                s += `${shape} class="tw-cell" data-cell="${i}:${j}" tabindex="0" role="checkbox" aria-label="${esc('Block ' + i + ' ' + name)}" aria-checked="${on}" fill="${on ? spectrum(hue[p.kind] ?? .38, light) : 'rgba(233,230,221,.07)'}" stroke="${on ? 'rgba(240,231,205,.25)' : 'rgba(233,230,221,.1)'}" stroke-width=".4"><title>${esc('block ' + i + ' · ' + name + (on ? ' · trained' : ' · frozen') + (f.quant ? ' · ' + f.quant.scheme : ''))}</title></${f.quant ? 'path' : 'rect'}>`;
            }
        });
        const a = blocks.length ? Math.min(...blocks) : 0, b = blocks.length ? Math.max(...blocks) + 1 : 0;
        s += `<rect class="tw-range" data-gutter="1" x="6" y="${top}" width="28" height="${bottom - top}" fill="rgba(233,230,221,.04)"/>`;
        s += `<path data-gutter="1" class="tw-range" d="M34,${bottom - a * rh}H29V${bottom - b * rh}H34" fill="none" stroke="#f0e7cd" stroke-width="2"/>`;
        for (const i of [0, Math.floor(n / 2), n - 1])
            s += `<text data-gutter="1" class="tw-range" x="5" y="${bottom - (i + .2) * rh}" style="font-size:.9rem">${i}</text>`;
        s += `<path d="M${left - 3},${bottom + 5}H${W - 6}L${W - 14},${bottom + 11}H${left - 11}Z" fill="#c9a227" opacity="${S.adapter === 'full' || S.trainEmbeddings ? .95 : .18}"/><text x="${W / 2}" y="${H - 1}" text-anchor="middle">embeddings</text>`;
        svg.innerHTML = s;
        if (focusCell != null) svg.querySelector(`[data-cell="${focusCell}"]`)?.focus({ preventScroll: true });
        else if (focusColumn != null) svg.querySelector(`[data-col="${focusColumn}"]`)?.focus({ preventScroll: true });
        svg.style.opacity = S.disabled ? '.45' : '1';
    }
    const col = j => {
        if (S.disabled)
            return;
        const names = [...new Set([...S.facts.pattern].sort((a, b) => (hue[a.kind] ?? .38) - (hue[b.kind] ?? .38)).map(p => p.name))], allowed = names.filter(n => S.facts.pattern.some(p => p.name === n && p.kind !== 'norm' && p.in != null));
        const name = names[j];
        if (!allowed.includes(name)) {
            o.onNotice?.('Normalisation and vector modules remain frozen with adapters. Full fine-tuning trains their parameters.');
            return;
        }
        let ts = targetNames(S.targets);
        if (!ts.length)
            ts = allowed;
        const on = ts.some(t => name === t || name.endsWith('.' + t));
        ts = on ? allowed.filter(n => n !== name && ts.some(t => n === t || n.endsWith('.' + t))) : [...ts, name];
        if (!ts.length) {
            o.onNotice?.('Keep at least one module column selected.');
            return;
        }
        S.targets = ts;
        render();
        o.onInput?.({ target_modules: ts });
    };
    const block = e => Math.max(0, Math.min(geo.n - 1, Math.floor((geo.bottom - (e.clientY - svg.getBoundingClientRect().top)) / geo.rh)));
    svg.addEventListener('pointerdown', e => {
        const c = e.target.closest('[data-col]');
        if (c)
            return col(+c.dataset.col);
        const cell = e.target.closest('[data-cell]');
        if (cell) return toggleCell(cell.dataset.cell);
        if (!e.target.closest('[data-gutter]') || S.disabled || !geo)
            return;
        drag = block(e);
        svg.setPointerCapture(e.pointerId);
        e.preventDefault();
    });
    svg.addEventListener('pointermove', e => { if (drag === null)
        return; const b = block(e), v = { start: Math.min(drag, b), end: Math.max(drag, b) + 1 }; S.blocks = v; render(); o.onInput?.({ layers: v }); });
    const end = () => { drag = null; };
    svg.addEventListener('pointerup', end);
    svg.addEventListener('pointercancel', end);
    svg.addEventListener('keydown', e => { if (['Enter', ' '].includes(e.key) && e.target.dataset.col != null) {
        e.preventDefault();
        col(+e.target.dataset.col);
    } });
    svg.addEventListener('keydown', e => { if (['Enter', ' '].includes(e.key) && e.target.dataset.cell) {
        e.preventDefault(); toggleCell(e.target.dataset.cell);
    } });
    function toggleCell(id) {
        if (S.disabled) return;
        if (['gpart', 'gaws', 'gaws_d'].includes(S.adapter)) {
            o.onNotice?.('This structured-adapter checkpoint format restores module columns and block ranges. Choose LoRA, DoRA or IA3 for individual cell exceptions.'); return;
        }
        const [block, col] = id.split(':').map(Number), module = namesOf()[col];
        if (!S.facts.pattern.some(p => p.name === module && p.kind !== 'norm' && p.in != null)) {
            o.onNotice?.('Only adaptable matrix modules have cell exceptions.'); return;
        }
        const train = !isOn(block, module);
        S.mask = (S.mask || []).filter(r => r.block !== block || r.module !== module);
        if (train !== baseOn(block, module)) S.mask.push({ block, module, train });
        render(); o.onInput?.({ module_mask: S.mask });
    }
    const ro = new ResizeObserver(render);
    ro.observe(host);
    return { set(p) { Object.assign(S, p); render(); }, destroy() { ro.disconnect(); } };
}
