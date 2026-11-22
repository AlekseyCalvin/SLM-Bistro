// P9: readings from the child, never illustrative training data.
import { h, api } from '../core.js';
import { spectrum } from '../instruments.js';
export const finite = v => typeof v === 'number' && Number.isFinite(v);
export const fmt = v => !finite(v) ? 'unavailable' : (Math.abs(v) && (Math.abs(v) < .001 || Math.abs(v) > 1e4)) ? v.toExponential(3) : String(+v.toPrecision(5));
let styled = false;
function style() {
  if (styled) return; styled = true;
  document.head.append(h('style', {}, `
.p9 { min-height:0; min-width:0; display:flex; flex-direction:column; gap:.5rem; color:var(--nx-ink-soft); font:1rem var(--nx-ui); font-size-adjust:.5; }
.at4 .rv { gap:.25rem; }
.at4 .rv[data-view=terrain] .rv-stage { min-height:4.75rem; }
.rv-axes { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); width:100%; gap:.4rem; }
.rv-axis { display:flex; flex-direction:column; min-width:0; gap:.2rem; }
.at4 .rv-axis .rv-ax { margin:0; }
.at4 .rv-sel { white-space:normal; overflow-wrap:anywhere; min-width:0; width:100%; font:1rem var(--nx-bars); text-align:left; line-height:1.25; }
.rv-gestures { display:flex; width:auto; margin-left:auto; gap:.25rem; flex-wrap:wrap; align-items:center; }
.p9:not(.reading) { flex:none; }
.p9[hidden] { display:none; } .p9.reading { flex:1; overflow:auto; overscroll-behavior:contain; }
.p9-row { display:flex; gap:.5rem; flex-wrap:wrap; align-items:center; flex:none; }
.p9 label { display:flex; gap:.35rem; align-items:center; flex-wrap:wrap; font:1rem var(--nx-bars); }
.p9 input,.p9 select { font:1rem var(--nx-mono); width:5rem; min-width:0; }
.p9 .p9-status { overflow-wrap:anywhere; line-height:1.4; } .p9 .p9-status:empty { display:none; }
.p9:not(.reading) .p9-body { flex:none; overflow:visible; }
.p9-body { min-height:0; overflow:auto; overscroll-behavior:contain; padding:.35rem; }
.p9-sample { white-space:pre-wrap; overflow-wrap:anywhere; line-height:1.85; font:1rem/1.85 var(--nx-mono); }
.p9-token { border-bottom:2px solid transparent; } .p9-token:focus { outline:1px solid var(--nx-gilt); }
.p9-legend { display:flex; gap:.6rem; flex-wrap:wrap; font:1rem var(--nx-mono); }
.p9 table { width:100%; border-collapse:collapse; font:1rem var(--nx-mono); }
.p9 th,.p9 td { padding:.35rem; text-align:left; border-bottom:1px solid var(--nx-line); overflow-wrap:anywhere; }
.p9 th { font:1rem var(--nx-bars); } .p9-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(12rem,1fr)); gap:.5rem; }
.p9-meter { border:1px solid var(--nx-line); padding:.5rem; } .p9-meter strong { display:block; font:1.25rem var(--nx-mono); color:var(--nx-parch); }
.p9-flow-svg { width:100%; height:15rem; display:block; }
.p9 .p9-flow-light { animation:p9-rise 4s linear infinite; }
.p9 .p9-flow-back { animation:p9-return 4s linear infinite; }
.p9.paused .p9-flow-light,.p9.paused .p9-flow-back { animation-play-state:paused; }
html.nx-still .p9 .p9-flow-light,html.nx-still .p9 .p9-flow-back { animation:none; }
@keyframes p9-rise { 0%,100% { opacity:.3; transform:translateY(0); } 50% { opacity:1; transform:translateY(-7rem); } }
@keyframes p9-return { 0%,100% { opacity:.3; transform:translateY(0); } 50% { opacity:1; transform:translateY(7rem); } }
`));
}
const line = text => h('div', { class:'p9-status' }, text);
export const RUN_NOTES = {
 sample: String.raw`A **token** is a piece of text consumed by the tokenizer. This reader takes one row from the batch the trainer actually consumed, then evaluates its next-token predictions at the logged weights. It records **negative log likelihood** in nats:

$$\ell_t=-\log p_\theta(x_t\mid x_{<t}).$$

Here $x_t$ is the target token, $x_{<t}$ is its preceding context, and $\theta$ is the model's current weights. A larger $\ell_t$ means the model assigned that token a smaller probability. Colour runs from low loss to the largest loss in this displayed row; its numeric range is shown beside the text. Colours from different rows therefore need their numbers for comparison.

**Untinted context** has no scored target under the available training mask. Where a trainer exposes only an attention mask, the reader explicitly says that its diagnostic includes the prompt. Preference and reinforcement methods optimise other objectives: this token reading is a language-model diagnostic, not a decomposition of their objective.

- Lower the cadence to follow more batches, at the cost of extra short forward passes.
- The token cap limits displayed text. Evaluation uses at most 256 target tokens and keeps the preceding context within that window.
- Byte-continuation pieces retain their ids and losses while the decoded text remains readable.

Typical: one row every 10 updates, 128 displayed tokens. Source: the consumed batch; PyTorch / MLX cross-entropy evaluation in the training child.`,
 flow: String.raw`The tower arranges the model's recorded **blocks** from bottom to top. Columns are the actual trained modules, such as an attention query projection. Dim cells have no gradient reading in this sample; they are not assigned invented values. The table below retains every recorded cell, including parameters outside numbered blocks.

Each bright cell reports the **L2 norm** of the gradient tensors assigned to that block and module:

$$G_{b,m}=\sqrt{\sum_{p\in(b,m)}\sum_i g_{p,i}^{\,2}}.$$

Here $b$ names a block, $m$ names a module, $p$ is one of its trained parameter tensors, and $g_{p,i}$ is an element of the gradient actually supplied to the optimizer. Adapter A and B are grouped into their parent module. Gradient accumulation has already combined the micro-batches; on the PyTorch path this measurement follows clipping.

**Brightness** uses a logarithmic scale relative to the largest norm in this reading, so smaller active cells remain visible. Compare the numeric norms across updates rather than treating equal brightness as an absolute amount.

- The upward arrow explains the forward direction; the downward arrow explains the returning gradient.
- Their motion is an explanatory cycle, not measured execution timing.
- A drawing with more than 48 blocks is decimated; the table keeps all recorded values. Still mode pauses the motion.

Typical: one reading at each logging update. Source: the trainer's accumulated gradients and actual parameter names.`,
 optimizer: String.raw`An optimizer can rescale, rotate, accumulate or otherwise transform a gradient before changing a weight. These readouts compare the **actual parameter update** with the weights and gradients at that update; they do not infer movement by multiplying the displayed learning rate by a gradient norm.

$$r=\frac{\lVert\Delta\theta\rVert_2}{\lVert\theta\rVert_2},\qquad \eta_{\rm eff}=\frac{\lVert\Delta\theta\rVert_2}{\lVert g\rVert_2},\qquad a=\frac{-\Delta\theta\cdot g}{\lVert\Delta\theta\rVert_2\lVert g\rVert_2}.$$

Here $\theta$ is the trained parameter vector before the update, $\Delta\theta$ is its measured change, and $g$ is the gradient supplied to the optimizer. The **update / weight ratio** $r$ gives relative movement. The **effective learning rate** $\eta_{\rm eff}$ is a magnitude ratio, not a replacement for the optimizer's scheduled rate. **Descent alignment** $a$ is +1 for a change directly along gradient descent, zero for an orthogonal change and −1 for a change directly against descent.

Momentum can alter alignment; weight decay and wrappers also contribute to the observed change. These numbers cannot isolate momentum as the only cause.

- Zero denominators are shown as unavailable.
- Exact PyTorch snapshots are bounded to 32 MiB; an oversized reading is explicitly unavailable.
- Group rates come from the optimizer's own parameter groups; MLX records its current schedule value in compiled reduction state.

Typical: compare trends across several logging updates. Source: before/after trained parameters, accumulated gradients and optimizer rate state.`,
 terrain: String.raw`This is a **measured two-dimensional slice** of diagnostic next-token loss on one fixed row actually consumed by this run. Its context and score mask stay fixed between grid points. Preference and reinforcement runs retain the explicit diagnostic NLL label: this is not their full training objective.

$$L(\alpha,\beta)=L_{\rm NLL}(\theta+\alpha d_1+\beta d_2;B),\qquad d_{k,j}\leftarrow d_{k,j}\frac{\lVert\theta_j\rVert_2}{\lVert d_{k,j}\rVert_2}.$$

Here $\theta$ is the current trained parameter vector, $B$ is the fixed diagnostic row, $d_1,d_2$ are seeded Gaussian directions, and $j$ is an output filter (a matrix row). The coordinates $\alpha,\beta$ range over the chosen radius. Frozen tensors and biases remain fixed; zero-norm filters also remain fixed. For LoRA this is a plane in the adapter tensor coordinates, not in a merged dense weight matrix.

Each grid point requires a real extra forward pass. The displayed cost gives that count and the token/snapshot bounds; any time forecast is estimated from the last row probe. Weights, training mode and RNG are restored even when evaluation fails.

- Start with 5 × 5 points and a radius of 0.1.
- Flat or multiple low regions are displayed only if sampled; this small slice cannot establish global topology or generalisation.
- The white ring is the centre; teal marks the lowest sampled value. Numeric ranges remain outside the rotating drawing.

Typical: request occasionally while a local training job is active. Source: [Li et al., 2018, Visualizing the Loss Landscape of Neural Nets](https://arxiv.org/abs/1712.09913).`
};
const help=RUN_NOTES;

export function instrumentPanel(host) {
  style();
  const box=h('div',{class:'p9',hidden:true}), controls=h('div',{class:'p9-row'}), status=line(''), body=h('div',{class:'p9-body'});
  box.append(controls,status,body); host.append(box);
  const observer=new IntersectionObserver(es=>box.classList.toggle('paused',!es.at(-1).isIntersecting));observer.observe(box);
  const visibility=()=>box.classList.toggle('paused',document.hidden||!box.getClientRects().length);document.addEventListener('visibilitychange',visibility);
  let data=null, mode='', signature='', sampleEvery=10, cap=128, grid=5, radius=.1, request=null, observed='';
  function input(label,value,min,max,on,step=1) {
    const n=h('input',{class:'in',type:'number',value,min,max,step,'aria-label':label});
    n.onchange=()=>on(Number(n.value)); return h('label',{},h('span',{'data-tipmd':help[mode]},label),n);
  }
  async function send(op) {
    if(!data?.job) return;
    status.textContent='Queuing at the next logged update…';
    try { const r=await api('/api/train/instruments',{id:data.job,op,sample_every:sampleEvery,token_cap:cap,grid,radius});
      request=r.queued; status.textContent=op==='terrain'?`Queued ${r.forwards} extra forwards; at most ${r.token_cap} tokens per row.`:'Reading cadence queued.';
    } catch(e) { status.textContent=e.message; }
  }
  function buttons() {
    controls.replaceChildren();
    if(mode==='sample') controls.append(input('Read every',sampleEvery,1,1000,v=>sampleEvery=v),h('span',{},'updates'), input('Token cap',cap,16,256,v=>cap=v),h('button',{class:'b',disabled:!data?.job,onclick:()=>send('configure'),'data-tipmd':help.sample},'Apply reading'));
    if(mode==='terrain') {
      const sel=h('select',{class:'in','aria-label':'Terrain grid'},...[5,7,9].map(n=>h('option',{value:n,selected:grid===n},`${n} × ${n}`)));
      sel.onchange=()=>{grid=Number(sel.value); cost();};
      controls.append(h('label',{},h('span',{'data-tipmd':help.terrain},'Grid'),sel),input('Radius',radius,.001,1,v=>radius=v,.01),h('button',{class:'b run',disabled:!data?.job,onclick:()=>send('terrain'),'data-tipmd':help.terrain},'Measure terrain'));
    }
  }
  function cost() {
    if(mode!=='terrain') return;
    const sec=data?.terrain_cost?.estimated_seconds;
    body.replaceChildren(line(`${grid*grid} extra forwards · fixed row ≤256 tokens · snapshots ≤32 MiB${finite(sec)?` · estimated ${fmt(sec*grid*grid/25)} s from last probe`:''}`));
  }
  function renderSample() {
    const s=data?.sample;
    if(!s?.tokens) { body.replaceChildren(line(s?.unavailable||'Waiting for a consumed training row.')); return; }
    const losses=s.tokens.map(t=>t.loss).filter(finite), max=Math.max(1,...losses);
    const prose=h('div',{class:'p9-sample',tabindex:0,'aria-label':'Current training batch row'});
    for(const t of s.tokens) {
      const color=finite(t.loss)?spectrum(Math.min(1,t.loss/max)):null;
      prose.append(h('span',{class:'p9-token',tabindex:0,'data-tip':`Token ${t.id} · ${finite(t.loss)?fmt(t.loss)+' nats':'unscored context'}`,style:color?{borderColor:color,background:color.replace(',1)',',.18)')}:{}},t.text));
    }
    body.replaceChildren(line(`Update ${s.step} · ${s.row} · ${s.shown_tokens} / ${s.total_tokens} tokens${s.truncated?' · capped':''}`),
      h('div',{class:'p9-legend'},h('span',{style:{color:spectrum(0)}},'low 0'),h('span',{style:{color:spectrum(1)}},`high ${fmt(max)} nats`),h('span',{},'unscored context: untinted')),prose);
  }
  function renderOptimizer() {
    const o=data?.optimizer;
    if(!o || o.unavailable) { body.replaceChildren(line(o?.unavailable||'Waiting for an observed optimizer update.')); return; }
    const meters=h('div',{class:'p9-grid'});
    for(const [k,title] of [['update_to_weight','Update / weight'],['effective_lr','Effective learning rate'],['descent_alignment','Descent alignment'],['update_norm','Update norm'],['weight_norm','Weight norm'],['gradient_norm','Gradient norm']])
      meters.append(h('div',{class:'p9-meter','data-tipmd':help.optimizer},h('span',{},title),h('strong',{},fmt(o[k]))));
    const groups=o.groups?.map((g,i)=>`Group ${i+1}: ${fmt(g.lr)} · ${g.parameters.toLocaleString()} parameters`).join(' · ');
    body.replaceChildren(line(`Update ${o.step} · observed parameter change`),meters,line(groups||`Scheduled rate ${fmt(o.scheduled_lr)}`));
  }
  function renderFlow() {
    const flow=data?.flow, cells=flow?.cells;
    if(!cells?.length) {body.replaceChildren(line('Waiting for per-block gradients.'));return;}
    const modules=[...new Set(cells.map(c=>c.module))], blocks=[...new Set([...(flow.blocks||[]),...cells.map(c=>c.block)])].sort((a,b)=>b-a), hi=Math.max(1e-20,...cells.map(c=>c.norm));
    const table=h('table',{},h('thead',{},h('tr',{},h('th',{},'Block'),h('th',{},'Module'),h('th',{},'Gradient norm')))),tbody=h('tbody');
    // SVG geometry has no tiny labels; all values and module names stay in the table.
    const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');svg.setAttribute('viewBox','0 0 500 270');svg.setAttribute('class','p9-flow-svg');svg.setAttribute('aria-label','Gradient flow through trained blocks');
    const ns='http://www.w3.org/2000/svg';
    const path=(d,color,width=1)=>{const p=document.createElementNS(ns,'path');p.setAttribute('d',d);p.setAttribute('stroke',color);p.setAttribute('stroke-width',width);p.setAttribute('fill','none');svg.append(p);return p;};
    path('M22 248V24L15 34M22 24L29 34',spectrum(.8),2);path('M478 24V248L471 238M478 248L485 238',spectrum(.05),2);
    const maxBlocks=Math.min(48,blocks.length), selected=Array.from({length:maxBlocks},(_,i)=>blocks[Math.round(i*(blocks.length-1)/Math.max(1,maxBlocks-1))]);
    const drawing=selected.flatMap(block=>modules.map(module=>cells.find(c=>c.block===block&&c.module===module)||{block,module,norm:null}));
    for(const c of drawing) {
      const row=selected.indexOf(c.block);if(row<0)continue;
      const col=modules.indexOf(c.module), w=300/modules.length, height=210/maxBlocks, light=c.norm===null?.08:.15+.85*Math.log1p(c.norm/hi*999)/Math.log(1000);
      const rect=document.createElementNS(ns,'rect');rect.setAttribute('x',String(100+col*w));rect.setAttribute('y',String(26+row*height));rect.setAttribute('width',String(Math.max(1,w-2)));rect.setAttribute('height',String(Math.max(1,height-1)));rect.setAttribute('rx','2');rect.setAttribute('fill',spectrum(col/Math.max(1,modules.length-1),light));
      const title=document.createElementNS(ns,'title');title.textContent=`Block ${c.block}: ${c.module}: ${fmt(c.norm)}`;rect.append(title);svg.append(rect);
    }
    const bead=document.createElementNS(ns,'circle');bead.setAttribute('cx','22');bead.setAttribute('cy','155');bead.setAttribute('r','5');bead.setAttribute('fill',spectrum(.8));bead.setAttribute('class','p9-flow-light');svg.append(bead);
    const back=bead.cloneNode();back.setAttribute('cx','478');back.setAttribute('cy','90');back.setAttribute('fill',spectrum(.05));back.setAttribute('class','p9-flow-back');svg.append(back);
    for(const c of cells) tbody.append(h('tr',{},h('td',{},c.block<0?'outside blocks':String(c.block)),h('td',{},c.module),h('td',{},fmt(c.norm))));
    table.append(tbody);body.replaceChildren(line(`Update ${flow.step} · forward ↑ · gradient ↓ · ${cells.length} cells${blocks.length>48?' · drawing decimated to 48 blocks':''}`),svg,table);
  }
  return {el:box,
    set(nextMode,nextData) {
      const changed=mode!==nextMode, jobChanged=data?.job!==nextData?.job;data=nextData||null; mode=nextMode;
      box.hidden=!['sample','flow','optimizer','terrain'].includes(mode);if(box.hidden)return;
      box.classList.toggle('reading',mode!=='terrain');
      if(changed||jobChanged) {status.textContent=''; signature=''; if(jobChanged){request=null; observed='';} buttons();}
      const value=mode==='sample'?data?.sample:mode==='flow'?data?.flow:mode==='optimizer'?data?.optimizer:data?.terrain;
      const sig=JSON.stringify(value);if(sig===signature&&!changed)return;signature=sig;
      const y=body.scrollTop;
      if(mode==='sample')renderSample();if(mode==='flow')renderFlow();if(mode==='optimizer')renderOptimizer();if(mode==='terrain') {
        cost();const terrain=data?.terrain;
        if(terrain?.request && observed!==terrain.request){observed=terrain.request;status.textContent=terrain.error?terrain.error:`Measured ${terrain.forwards} forwards in ${fmt(terrain.seconds)} s at update ${terrain.step}.`;}
        else if(terrain?.error)status.textContent=terrain.error;
      }
      body.scrollTop=y;
    }, dispose(){observer.disconnect();document.removeEventListener('visibilitychange',visibility);box.remove();}
  };
}
export function terrainScene(data) {
  const t=data?.terrain;
  if(!t?.loss||t.error)return null;
  const vals=t.loss.flat().filter(finite), lo=Math.min(...vals),hi=Math.max(...vals), n=t.x.length,m=t.y.length;
  if(!vals.length)return null;
  const P=(i,j)=>[2*i/(n-1)-1,hi===lo?0:2*(t.loss[j][i]-lo)/(hi-lo)-1,2*j/(m-1)-1], items=[];
  for(let j=0;j<m;j++)items.push({t:'line',pts:t.x.map((_,i)=>P(i,j)),c:'gilt',a:.65,w:1.2});
  for(let i=0;i<n;i++)items.push({t:'line',pts:t.y.map((_,j)=>P(i,j)),c:'gilt',a:.4,w:1});
  for(let j=0;j<m;j++)for(let i=0;i<n;i++)items.push({t:'pt',p:P(i,j),c:t.loss[j][i]===lo?'teal':'verm',r:t.loss[j][i]===lo?5:2,a:.8});
  items.push({t:'pt',p:P((n-1)/2,(m-1)/2),c:'ink',r:5,ring:true});
  return {items,note:`Measured NLL ${lo.toPrecision(9)} → ${hi.toPrecision(9)} nats · update ${t.step} · plane ±${fmt(t.x.at(-1))} · ${n} × ${m} · teal minimum · ring centre`};
}
