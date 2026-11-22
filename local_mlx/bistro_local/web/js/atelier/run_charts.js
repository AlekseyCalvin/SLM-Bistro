import { h } from '../core.js';
import { spectrum } from '../instruments.js';
// Keep first/last and each bucket’s extrema; measured spikes survive thinning.
export function decimate(points, cap=240) {
    const p=points.filter(p=>p.every(Number.isFinite)).sort((a,b)=>a[0]-b[0]);
    if(p.length<=cap)return p;
    const out=[p[0]], buckets=Math.floor((cap-2)/2), span=(p.length-2)/buckets;
    for(let i=0;i<buckets;i++){const a=p.slice(1+Math.floor(i*span),1+Math.floor((i+1)*span));if(!a.length)continue;
        let lo=0,hi=0;for(let j=1;j<a.length;j++){if(a[j][1]<a[lo][1])lo=j;if(a[j][1]>a[hi][1])hi=j;}
        out.push(...(lo===hi?[a[lo]]:lo<hi?[a[lo],a[hi]]:[a[hi],a[lo]]));}
    out.push(p.at(-1));return out;
}
const fmt = v => Math.abs(v) > 1e4 || Math.abs(v) < .001 && v ? Number(v).toExponential(2) : Number(v).toPrecision(4);
// The residual-stream river behind the loss (approved 2026-11-14): faint teal threads at the hermetic glyphs' line
// weight, drifting with the learning rate and thickening as the loss falls. One CSS transform per chart, no per-frame
// script; still when the run is not live and under calm, still and reduced motion (cast.css).
const RIVER_PERIOD = 150;
let riverId = 0;
function river(events, live) {
    const loss = events.filter(e => Number.isFinite(e.loss)).map(e => e.loss);
    if (loss.length < 2) return '';
    const head = loss.slice(0, 3).sort((a, b) => a - b)[Math.min(1, loss.length - 1)], tail = loss.slice(-5).reduce((a, b) => a + b, 0) / Math.min(5, loss.length);
    const fall = head > 0 ? Math.max(0, Math.min(1, (head - tail) / head)) : 0;
    const lrOf = e => [e.learning_rate, e.lr, e.effective_lr].find(Number.isFinite);
    const lrs = events.map(lrOf).filter(Number.isFinite), lr = lrs.at(-1), peak = Math.max(0, ...lrs);
    const dur = lr != null && peak > 0 ? 14 + 46 * (1 - Math.min(1, lr / peak)) : 32;   // seconds per period: faster at the peak rate
    const width = (.45 + 1.35 * fall).toFixed(2), n = 5, pts = [];
    for (let i = 0; i < n; i++) {
        const y0 = 26 + (i + .5) * (92 / n), amp = 3.2 + 2.4 * ((i * 7) % 3) / 2, ph = i * 1.3, line = [];
        for (let x = -RIVER_PERIOD; x <= 300 + RIVER_PERIOD; x += 5) line.push(`${x},${(y0 + amp * Math.sin(2 * Math.PI * x / RIVER_PERIOD + ph) + 1.6 * Math.sin(2 * Math.PI * x / (RIVER_PERIOD / 2) + ph * 2)).toFixed(1)}`);
        pts.push(`<polyline points="${line.join(' ')}" stroke-width="${width}" opacity="${(.12 + .05 * (i % 2)).toFixed(2)}"/>`);
    }
    const delay = -((performance.now() / 1000) % dur);   // a redraw keeps the phase instead of restarting the drift
    const id = 'rv-clip-' + (++riverId);
    return `<clipPath id="${id}"><rect x="6" y="4" width="290" height="126"/></clipPath><g clip-path="url(#${id})">`
        + `<g class="a-river${live ? ' live' : ''}" style="animation-duration:${dur.toFixed(1)}s;animation-delay:${delay.toFixed(2)}s" fill="none" stroke="var(--nx-teal)" stroke-linecap="round">${pts.join('')}</g></g>`;
}
export function trace(title, series, opt = {}) {
    series=series.map(s=>({...s,points:decimate(s.points)})).filter(s=>s.points.length);
    const box = h('div', { class: 'a-chart' }, h('div', { class: 'a-label' }, title));
    const pts = series.flatMap(s => s.points).filter(p => p.every(Number.isFinite));
    if (!pts.length)
        return box;
    const x0 = Math.min(...pts.map(p => p[0])), x1 = Math.max(x0 + 1, ...pts.map(p => p[0])), y0 = Math.min(...pts.map(p => p[1])), y1 = Math.max(y0 + 1e-9, ...pts.map(p => p[1]));
    const X = x => 6 + (x - x0) / (x1 - x0) * 288, Y = y => 130 - (y - y0) / (y1 - y0) * 120;
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('viewBox', '0 0 300 140');
    svg.setAttribute('aria-label', title + ' by update');
    svg.innerHTML = (opt.river || '') + '<path d="M6 4V130H296" fill="none" stroke="#6e6236"/>' + series.map((s, i) => `<polyline points="${s.points.map(([x, y]) => `${X(x)},${Y(y)}`).join(' ')}" stroke="${spectrum(i / Math.max(1, series.length - 1))}" stroke-width="${s.ghost ? 1 : 2}" ${s.ghost ? 'stroke-dasharray="4 4" opacity=".45"' : ''} fill="none"/>`).join('');
    box.append(svg, h('div', { class: 'a-chart-nums' }, `${fmt(y0)} → ${fmt(y1)} · updates ${x0}–${x1}`), ...series.map((s, i) => h('div', { class: 'a-read', style: { color: spectrum(i / Math.max(1, series.length - 1)) } }, `${s.label}: ${fmt(s.points.at(-1)?.[1])}`)));
    return box;
}
export function runCharts(host, events, rel = {}) {
    const old=host.scrollTop;
    host.replaceChildren();
    events=events.map(e=>({...e,...Object.fromEntries(['update_to_weight','effective_lr','descent_alignment'].filter(k=>Number.isFinite(e.instruments?.optimizer?.[k])).map(k=>[k,e.instruments.optimizer[k]]))}));
    for (const [title, keys] of [['Loss', ['loss', 'eval_loss']], ['Reward', ['reward', 'rewards_mean', 'mean_reward']], ['Preference margin', ['rewards_margins', 'margin', 'val_margin']], ['Accuracy', ['rewards_accuracies', 'acc', 'accuracy', 'val_accuracy', 'mean_token_accuracy']], ['KL', ['kl', 'objective_kl']], ['Answer length', ['completions_mean_length', 'avg_tokens']], ['Learning rate', ['learning_rate', 'lr']], ['Gradient norm', ['grad_norm']], ['Update / weight', ['update_to_weight']], ['Effective learning rate', ['effective_lr']], ['Descent alignment', ['descent_alignment']]]) {
        const series = keys.map(k => ({ label: k.replaceAll('_', ' '), points: events.filter(e => Number.isFinite(e[k])).map(e => [e.step, e[k]]) })).filter(s => s.points.length);
        if (series.length) {
            const k = keys.find(k => events.some(e => Number.isFinite(e[k])));
            for (const a of [...(rel.anc || []), ...(rel.kids || [])]) {
                const points = a.metrics.filter(e => Number.isFinite(e[k])).map(e => [e.step, e[k]]);
                if (points.length)
                    series.push({ label: a.name + ' · ' + k.replaceAll('_', ' '), points, ghost: true });
            }
            host.append(trace(title, series, title === 'Loss' ? { river: river(events, !!rel.live) } : {}));
        }
    }
    if (!host.childNodes.length)
        host.append(h('div', { class: 'a-read' }, 'Charts use the run’s logged metrics. No metrics yet.'));
    host.scrollTop=old;
}
// The stack is the run's budget estimate. The observed curves are separate,
// overlapping measures, never stacked or added to one another.
export function memoryChart(host, events, budget) {
    const rows = [...new Map(events.filter(e=>e.memory && Number.isFinite(e.step)).map(e=>[e.step,e])).values()].sort((a,b)=>a.step-b.step);
    const reading=events.findLast(e=>e.instruments?.memory_budget)?.instruments?.memory_budget;
    const parts=(reading?.parts||[]).filter(p=>Number.isFinite(p.gb)&&p.gb>0);
    const series=['rss_bytes','active_bytes','peak_bytes','cache_bytes','swap_delta_bytes'].map(k=>({label:k.replace('_bytes','').replaceAll('_',' '),points:rows.filter(e=>Number.isFinite(e.memory[k])).map(e=>[e.step,e.memory[k]/1073741824])})).filter(s=>s.points.length);
    const old=host.scrollTop;
    host.replaceChildren(h('div',{class:'a-read'},'GiB · budget layers are estimates from this run’s spec. RSS and allocator readings overlap; their curves are never added.'));
    if(parts.length && rows.length) {
        const box=h('div',{class:'a-chart'},h('div',{class:'a-label'},'Budget strata against measured use'));
        const total=parts.reduce((s,p)=>s+p.gb,0), max=series.reduce((m,s)=>s.points.reduce((m,p)=>Math.max(m,p[1]),m),total)*1.05||1;
        const x0=rows[0].step,x1=Math.max(x0+1,rows.at(-1).step),X=x=>6+(x-x0)/(x1-x0)*288,Y=y=>130-y/max*120;
        const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');svg.setAttribute('viewBox','0 0 300 140');svg.setAttribute('aria-label','Run budget estimates stacked behind measured memory curves');
        let base=0;
        for(let i=0;i<parts.length;i++) {const p=parts[i],top=base+p.gb,r=document.createElementNS(svg.namespaceURI,'path');r.setAttribute('d',`M6 ${Y(base)}H294V${Y(top)}H6Z`);r.setAttribute('fill',spectrum(i/Math.max(1,parts.length-1),.33));svg.append(r);base=top;}
        const colors=['#e9e6dd','#3ecfe0','#e0567a','#c9a227','#b39df1'];
        for(let i=0;i<series.length;i++){const path=document.createElementNS(svg.namespaceURI,'polyline');path.setAttribute('points',decimate(series[i].points).map(([x,y])=>`${X(x)},${Y(y)}`).join(' '));path.setAttribute('fill','none');path.setAttribute('stroke',colors[i]);path.setAttribute('stroke-width','2');svg.append(path);}
        box.append(svg,h('div',{class:'a-chart-nums'},`0 → ${fmt(max)} GiB · updates ${x0}–${rows.at(-1).step}`));
        for(let i=0;i<parts.length;i++)box.append(h('div',{class:'a-read',style:{color:spectrum(i/Math.max(1,parts.length-1))},'data-tip':parts[i].note},`${parts[i].label}: ${fmt(parts[i].gb)} GiB estimated`));
        for(let i=0;i<series.length;i++)box.append(h('div',{class:'a-read',style:{color:colors[i]}},`${series[i].label}: ${fmt(series[i].points.at(-1)[1])} GiB measured`));
        host.append(box);
    } else if(series.length) host.append(trace('Measured memory',series));
    else host.append(h('div',{class:'a-read'},'Waiting for measured preflight / per-step memory events.'));
    const pre=events.findLast(e=>e.kind==='preflight');
    if(pre)host.append(h('div',{class:'a-values'},`Preflight: ${pre.longest_tokens??'?'} tokens · RSS ${Number.isFinite(pre.memory?.rss_bytes)?fmt(pre.memory.rss_bytes/1073741824):'unavailable'} GiB`));
    if(!parts.length && budget?.parts?.length) {
        host.append(h('div',{class:'a-label'},'Current draft budget · estimates'));
        const dl=h('dl',{class:'a-sheet'});for(const p of budget.parts)dl.append(h('dt',null,p.label),h('dd',{'data-tip':p.note},fmt(p.gb)+' GiB'));host.append(dl);
    }
    if(rows.at(-1)?.memory?.peak_basis)host.append(h('div',{class:'a-read'},rows.at(-1).memory.peak_basis));
    host.scrollTop=old;
}
