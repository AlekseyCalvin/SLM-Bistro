"""Shared frame geometry, original module identity, accessible dialogs and stable telemetry."""
CSS = """
@font-face{font-family:BistroFradley;src:url('/gradio_api/file=__FONT_ROOT__/fradle_b.ttf') format('truetype');font-display:swap}
@font-face{font-family:BistroMyra;src:url('/gradio_api/file=__FONT_ROOT__/Myra_4F_Caps_Bold.ttf') format('truetype');font-display:swap}
.gradio-container{max-width:none!important;padding:10px 24px!important;--background-fill-secondary:#171215;--block-background-fill:#171215;--input-background-fill:#21191b;--block-label-text-color:#e2ccb0;--block-title-text-color:#e2ccb0}
.gradio-container .wrap.hide{display:none!important}
.nx-mast-local{min-height:80px!important;padding:4px 10px!important;align-items:center!important}
.nx-brand-cluster{max-width:720px!important;height:76px!important}.nx-brand-cluster>svg{width:72px!important;height:72px!important}
.nx-wide-banner{max-width:590px!important;height:76px!important}.nx-wide-banner svg{height:76px!important}
.nx-icon-slot{gap:10px!important}.nx-ico{padding:4px!important}.nx-ico-t{font-size:.7rem!important}
.nx-tag{gap:4px!important}.nx-voyage{font-size:.94rem!important}
.nx-submast-note{display:none!important}
#nx-main-tabs{gap:0!important;margin:0!important;padding:0!important}#nx-shared-anchor,#nx-shared-anchor>.styler{display:contents!important}#nx-shared-anchor:has(>.styler:empty){display:none!important}
#nx-main-tabs>.tab-wrapper{height:auto!important;min-height:0!important;margin:0!important;padding:0!important;border-bottom:1px solid #634630}
#nx-main-tabs>.tab-nav,#nx-main-tabs .tab-container[role=tablist]{display:flex!important;flex-wrap:nowrap!important;overflow-x:auto!important;overflow-y:hidden!important;white-space:nowrap!important;gap:0!important;min-height:0!important;padding:0!important;margin:0!important;scrollbar-width:thin}
#nx-main-tabs .tab-container.visually-hidden{display:none!important}
#nx-main-tabs button[role=tab]{font-family:var(--nx-ui)!important;font-size:clamp(1rem,1.2vw,1.16rem)!important;letter-spacing:.07em!important;font-weight:700!important;white-space:nowrap!important;flex:0 0 auto!important;padding:.48rem 1rem!important;min-height:42px!important;color:#c5b398!important}
#nx-main-tabs button[role=tab][aria-selected=true]{color:#f2dbc0!important;background:linear-gradient(120deg,#6b222344,#2d1c2433)!important;border-bottom:3px solid #e94943!important}
#nx-main-tabs>.tabitem{padding:8px 0!important;border:0!important}
#nx-shared-model{margin:8px 0!important;gap:5px!important;padding:8px 10px!important;border:1px solid #58402e!important;border-left:3px solid #c9a227!important;background:linear-gradient(110deg,#2c161a8c,#161219)!important}
#nx-shared-model>.row,#nx-shared-model>.styler>.row{align-items:center!important;gap:7px!important}
#nx-shared-model .html-container{padding:0!important;background:transparent!important}
#nx-shared-model .block,#nx-shared-model>.styler{background:transparent!important}
.nx-context-word.block{min-width:70px!important;max-width:76px!important;flex:0 0 72px!important;overflow:visible!important;padding:0!important;border:0!important}.nx-context-word .prose{padding:0!important;overflow:visible!important}.nx-context-label{font:1.35rem BistroFradley,serif;letter-spacing:.02em;color:#e7c977;white-space:nowrap}
#nx-model-chooser{min-width:240px!important;flex:1!important}#nx-model-chooser label{display:none!important}
#nx-model-chooser input{font-size:1rem!important;color:#f0dfc4!important;background:#251a1e!important}#nx-model-chooser input::placeholder{color:#cbbca5!important;opacity:1}
#nx-shared-model button{min-height:34px!important;padding:5px 12px!important;font-family:var(--nx-ui)!important;font-size:.96rem!important;letter-spacing:.02em!important;white-space:nowrap!important;border-color:#89682e!important;border-radius:2px!important}
#nx-shared-model #nx-load-action{background:#ad242c!important;color:#fff0d8!important;border-color:#ce4843!important}
#nx-shared-model .nx-course-context{border-top:1px solid #79563055;padding-top:5px!important;gap:8px!important}
.nx-course-context .form{min-width:180px!important}
.nx-recipe-row{flex-wrap:nowrap!important;align-items:center!important;gap:5px!important;padding:5px 8px!important;background:#201619!important;border:1px solid #684330!important;border-left:2px solid #b5874a!important}
.nx-recipe-row button,.nx-recipe-save button{font-family:var(--nx-ui)!important;font-size:.9rem!important;letter-spacing:.02em!important;min-height:30px!important;padding:4px 9px!important;white-space:nowrap!important}
.nx-recipe-row>.block:not(.nx-context-word){min-width:110px!important;flex:1!important}.nx-recipe-feedback:empty{display:none!important}.nx-recipe-feedback{font-size:.8rem!important;color:#d6c3a6!important}
.nx-icon-action{min-width:100px!important;max-width:none!important;flex:0 0 auto!important}
.nx-icon-action button,button.nx-icon-action{font-size:.95rem!important;padding:7px 12px!important}
#nx-telem-live{cursor:pointer;margin:3px 0 5px!important;min-height:0!important}#nx-telem-live>.html-container{padding:0!important}
#nx-telem-live .nx-telem-bar{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;min-height:26px!important;padding:4px 9px!important;font-size:.76rem!important;background:#141015!important;border-color:#62442e!important}
#nx-telem-live:focus-visible{outline:1px solid #3ecfe0;outline-offset:2px}
.gradio-container>.main,.gradio-container>.main>.wrap,.gradio-container>.main>.wrap>.contain{gap:5px!important}
.nx-dialog:not(.nx-open){display:none!important}.nx-dialog.nx-open{display:block!important}
.nx-dialog{position:fixed!important;z-index:1200;inset:7vh 5vw auto!important;width:90vw!important;max-height:86vh!important;overflow:auto!important;padding:22px!important;background:linear-gradient(130deg,#24141c,#120f16 70%)!important;border:1px solid #ba8c42!important;box-shadow:0 0 0 100vmax #08050bbb,0 18px 80px #000a!important;gap:12px!important;color:#f1ddbf!important}
.nx-dialog>.styler{display:flex!important;flex-direction:column!important;overflow:visible!important;flex:none!important;gap:12px!important}.nx-dialog>.styler>*{flex-shrink:0!important}.nx-dialog .html-container{overflow:visible!important}.nx-dialog>.styler,.nx-dialog .html-container,.nx-dialog .padded,.nx-dialog .block{background:transparent!important}
.nx-dialog .row,.nx-dialog .form{background:transparent!important}
.nx-dialog h2,.nx-dialog-title{font-family:BistroMyra,var(--nx-ui),sans-serif!important;font-size:1.25rem!important;letter-spacing:.055em!important;color:#efd08a!important;font-weight:400!important}
.nx-dialog-title{padding-right:40px;margin-bottom:8px}.nx-dialog-close{position:absolute;right:12px;top:8px;border:1px solid #b08a5355;background:#24151a;color:#f1ddbf;font-size:24px;line-height:26px;cursor:pointer;padding:3px 9px}
.nx-dialog p{color:#ddcdb6!important;line-height:1.55!important}.nx-dialog code{overflow-wrap:anywhere;white-space:normal}
#nx-operation-dialog{inset:12vh auto auto 50%!important;transform:translateX(-50%);width:min(760px,92vw)!important}
.nx-operation-heading{display:flex;align-items:baseline;justify-content:space-between;gap:20px;font:1.2rem BistroFradley,serif;color:#f6e3c3}
.nx-operation-heading strong{color:#7cdbdb;white-space:nowrap}.nx-operation-subject{font:1rem var(--nx-ui);color:#f0d6a0;margin:10px 0;overflow-wrap:anywhere}
.nx-operation dl{display:grid;grid-template-columns:88px minmax(0,1fr);gap:6px 12px;margin:10px 0;font:.86rem 'IBM Plex Mono',monospace;line-height:1.5}
.nx-operation dt{color:#cfae67}.nx-operation dd{margin:0;color:#ead8bd;overflow-wrap:anywhere}
.nx-operation-meta{font:.92rem 'IBM Plex Mono',monospace;color:#e4c778;display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap}
.nx-operation p{font:.86rem 'IBM Plex Mono',monospace;color:#dbc8af!important;white-space:pre-wrap;max-height:140px;overflow:auto}
.nx-progress-track{height:12px;border:1px solid #b08a53;background:#100d14;overflow:hidden;margin:8px 0}.nx-progress-fill{height:100%;background:linear-gradient(90deg,#b82d38,#d8aa52 55%,#67cecf);transition:width .25s linear}
.nx-progress-track.nx-indeterminate .nx-progress-fill{width:25%;animation:nx-track 1.8s ease-in-out infinite}
@keyframes nx-track{from{transform:translateX(-110%)}to{transform:translateX(510%)}}
.nx-helix{width:100%;height:46px;overflow:hidden}.nx-strand-a{stroke-dasharray:18 2;animation:nx-helix-shift 2s linear infinite}.nx-strand-b{stroke-dasharray:2 6;animation:nx-helix-shift 2s linear infinite reverse}.nx-helix-rung{animation:nx-rung 2s ease-in-out infinite;transform-box:fill-box;transform-origin:center}
@keyframes nx-helix-shift{to{stroke-dashoffset:-80}}@keyframes nx-rung{0%,100%{transform:scaleY(.15);opacity:.25}50%{transform:scaleY(1);opacity:.9}}
[data-status=done] .nx-helix *,[data-status=error] .nx-helix *,[data-status=done] .nx-progress-fill{animation-play-state:paused}
.nx-param-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:10px}.nx-param-grid label{padding:10px;border:1px solid #664430;color:#eddabe;font:.9rem 'IBM Plex Mono',monospace}.nx-param-grid input,.nx-param-grid select{width:100%;padding:7px;margin-top:7px;background:#21151c;color:#f4e4cb;border:1px solid #987342}.nx-param-grid input[type=range]{padding:0;accent-color:#c9a227;border:0;height:14px}.nx-param-grid small{display:block;color:#c1ad94;font-size:.74rem;margin-top:5px;overflow-wrap:anywhere}.nx-model-evidence{font:.82rem 'IBM Plex Mono',monospace;color:#c6b398;line-height:1.5}
.nx-course-summary table{width:100%;border-collapse:collapse}.nx-course-summary th,.nx-course-summary td{text-align:left;padding:7px 10px;border-bottom:1px solid #79563055}.nx-course-summary h3{margin:0 0 7px!important;font:1.6rem BistroFradley,serif;color:#efd08a}.nx-course-hits article{padding:10px 0;border-bottom:1px solid #79563055}.nx-course-hits p{white-space:pre-wrap}
.nx-monitor{color:#eedcc0;line-height:1.5;font:14px/1.55 var(--nx-ui),sans-serif}
.nx-mon-section{border-top:1px solid #9b713f70;padding:17px 0 12px;min-width:0}.nx-mon-section:first-child{border-top:0;padding-top:0}
.nx-mon-section h3{font:1.18rem BistroMyra,var(--nx-ui),sans-serif!important;letter-spacing:.035em;color:#eed08d!important;margin:0 0 8px!important}
.nx-monitor p{margin:8px 0!important;max-width:110ch}.nx-mon-note,.nx-mon-units{font-size:.85rem;color:#cbbba6!important}
.nx-mon-overview{display:grid;grid-template-columns:minmax(230px,.8fr) minmax(220px,1.6fr);gap:20px;align-items:center;padding:12px 17px;border:1px solid #826039;background:linear-gradient(110deg,#46212960,#181319);border-left:3px solid #d2ab61}
.nx-mon-primary,.nx-mon-context{display:flex;flex-direction:column;gap:3px}.nx-mon-primary>strong{font:2.3rem/1.2 'IBM Plex Mono',monospace;color:#f4d695;letter-spacing:-.04em}.nx-mon-primary>span,.nx-mon-context>small{color:#cab9a4;font-size:.85rem}.nx-mon-primary svg{width:220px;max-width:100%;height:28px;margin-top:4px}.nx-mon-context>b{font-size:1.06rem;color:#f5dfbd;overflow-wrap:anywhere}.nx-mon-context>span{color:#dfcbb0}.nx-mon-context>small{margin-top:8px}
.nx-mon-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}.nx-mon-metric{padding:11px 13px;border:1px solid #79563388;background:#2c1a2044;display:flex;flex-direction:column;align-items:flex-start;gap:5px;min-width:0}.nx-mon-metric>strong{font:1.12rem/1.5 'IBM Plex Mono',monospace;color:#f1d28f;overflow-wrap:anywhere}.nx-mon-metric small{font-size:.8rem;color:#c9bda9}.nx-mon-metric svg{max-width:100%;height:28px}
.nx-mon-breakdown{display:flex;flex-wrap:wrap;gap:8px 22px;margin:12px 0}.nx-mon-breakdown>span{display:flex;flex-wrap:wrap;gap:5px 9px;align-items:baseline}.nx-mon-breakdown b{font:.88rem 'IBM Plex Mono',monospace;color:#e5d3b9}
.nx-mon-table-scroll{overflow-x:auto;overflow-y:visible;padding:2px 0}.nx-mon-table{width:100%;border:1px solid #79563366!important;border-collapse:collapse;font-size:.88rem}.nx-mon-table th,.nx-mon-table td{text-align:left!important;padding:9px 12px!important;border:0!important;border-bottom:1px solid #73523866!important;vertical-align:top!important;color:#eedcc0!important;background:transparent!important}.nx-mon-table th{font-weight:500!important}.nx-mon-table thead th{color:#d8b978!important;font-size:.82rem;white-space:nowrap}.nx-mon-table tbody td{font-family:'IBM Plex Mono',monospace;font-size:.82rem;white-space:nowrap}.nx-mon-table th:first-child{padding-left:2px!important;min-width:175px}.nx-mon-table small{display:block;font:12px/1.5 var(--nx-ui),sans-serif;color:#bda98e;white-space:normal}.nx-mon-table th:nth-child(n+3) .nx-mon-tip{left:auto;right:0}
.nx-mon-help{position:relative;cursor:help;outline:none;text-decoration:underline;text-decoration-style:dotted;text-decoration-color:#cda15d77;text-underline-offset:4px}.nx-mon-question{display:inline-block;box-sizing:border-box;width:14px;height:14px;line-height:12px;text-align:center;border:1px solid #ad874f;border-radius:50%;margin-left:5px;font:11px/12px 'IBM Plex Mono',monospace;color:#dcbb7a;vertical-align:1px}.nx-mon-help:focus-visible{outline:1px solid #72cbce;outline-offset:4px}.nx-mon-tip{display:none;position:fixed;z-index:1600;left:var(--nx-tip-x,12px)!important;right:auto!important;top:var(--nx-tip-y,12px);width:330px;max-width:72vw;padding:10px 13px;background:#251820;color:#f3e0c4;border:1px solid #c19b5a;box-shadow:0 7px 22px #0009;font:14px/1.55 var(--nx-ui),sans-serif;white-space:normal;text-align:left;letter-spacing:normal;font-weight:400;text-transform:none;pointer-events:none;overflow-wrap:anywhere}.nx-mon-help:hover>.nx-mon-tip,.nx-mon-help:focus>.nx-mon-tip{display:block}
.nx-mon-details{margin:12px 0 3px;border-left:2px solid #97713e;background:#20161b55}.nx-mon-details>summary{cursor:pointer;padding:7px 11px;color:#e2c589;font-weight:500}.nx-mon-details>summary:focus-visible{outline:1px solid #72cbce}.nx-mon-detail-body{padding:1px 14px 10px;color:#ddccb5}.nx-mon-detail-body ul{padding-left:21px;margin:8px 0}.nx-mon-definitions{display:grid;grid-template-columns:minmax(180px,1.7fr) minmax(90px,1fr);gap:10px 18px;margin:12px 0}.nx-mon-definitions dt{color:#d3bf9c}.nx-mon-definitions dd{margin:0;font-family:'IBM Plex Mono',monospace;color:#efd6ab}
.nx-mon-storage-grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}.nx-mon-storage{border:1px solid #79563388;border-left:2px solid #a88849;padding:10px 14px;background:#2b1a2033;min-width:0}.nx-mon-storage h4{font:1rem var(--nx-ui),sans-serif!important;color:#e8c788!important;margin:0 0 6px!important}.nx-mon-storage code{display:block;background:#140f16!important;color:#8cd3ce!important;font-size:.79rem;line-height:1.65;padding:5px 8px;border:0;overflow-wrap:anywhere}.nx-mon-storage p{font-size:.86rem}.nx-mon-units{border-top:1px solid #9b713f70;padding-top:10px!important;margin-bottom:0!important}
@media(max-width:850px){.nx-mon-grid{grid-template-columns:1fr}.nx-mon-overview,.nx-mon-storage-grid{grid-template-columns:1fr}.nx-mon-table{min-width:710px}.nx-mon-tip{width:270px}.nx-mon-primary>strong{font-size:2rem}.nx-mon-definitions{grid-template-columns:1fr auto}}
.nx-hidden,.nx-no-layout{display:none!important}
#nx-chat-canvas{height:clamp(140px,calc(100dvh - 650px),600px)!important;min-height:140px!important}
@media(max-width:1100px){.nx-chat-split>.nx-out{grid-row:1!important}.nx-chat-split>.nx-ctl{grid-row:2!important}}
@media(max-width:1000px){.nx-mast-local{flex-wrap:nowrap!important}.nx-brand-cluster{min-width:220px!important;flex:1 1 auto!important}.nx-tag{flex:0 0 260px!important;max-width:260px!important}.gradio-container{padding:7px 12px!important}.nx-voyage{font-size:.82rem!important}.nx-brand-cluster{max-width:500px!important}.nx-wide-banner{max-width:370px!important}#nx-shared-model>.row{flex-wrap:wrap!important}#nx-model-chooser{min-width:220px!important}#nx-main-tabs button[role=tab]{font-size:1rem!important;padding:.48rem .8rem!important}}
@media(prefers-reduced-motion:reduce){.nx-helix *,.nx-progress-fill{animation:none!important;transition:none!important}}
"""
from pathlib import Path as _Path
CSS=CSS.replace('__FONT_ROOT__',str(_Path(__file__).resolve().parents[3]/'fonts'))

JS = r"""
(() => {
 if(window.__bistroFrame) return; window.__bistroFrame=true;
 let lastFocus=null,lastJob='',closedJob='',automaticJob='',closingJob='';
 // Help stays inside the viewport even in a horizontally scrolling metric table.
 function placeMonitorHelp(help){
  if(!help)return;const tip=help.querySelector('.nx-mon-tip');if(!tip)return;
  const r=help.getBoundingClientRect(),t=tip.getBoundingClientRect();
  const x=Math.max(12,Math.min(r.left,innerWidth-t.width-12));
  const y=r.bottom+t.height+12<innerHeight?r.bottom+7:Math.max(12,r.top-t.height-7);
  tip.style.setProperty('--nx-tip-x',x+'px');tip.style.setProperty('--nx-tip-y',y+'px');
 }
 document.addEventListener('pointerover',e=>placeMonitorHelp(e.target.closest('.nx-mon-help')));
 document.addEventListener('focusin',e=>placeMonitorHelp(e.target.closest('.nx-mon-help')));
 document.addEventListener('scroll',()=>placeMonitorHelp(document.querySelector('.nx-mon-help:hover,.nx-mon-help:focus')),true);

 function open(id){const el=document.getElementById(id);if(!el||el.classList.contains('nx-open'))return;lastFocus=document.activeElement;el.classList.add('nx-open');el.setAttribute('role','dialog');el.setAttribute('aria-modal','true');el.querySelector('input,button,select,textarea')?.focus();}
 function close(el){el.classList.remove('nx-open');if(el.id==='nx-operation-dialog')closedJob=lastJob;lastFocus?.focus();}
 function value(id,text){const el=document.querySelector('#'+id+' textarea,#'+id+' input');if(!el)return;const proto=el.tagName==='TEXTAREA'?HTMLTextAreaElement.prototype:HTMLInputElement.prototype;Object.getOwnPropertyDescriptor(proto,'value').set.call(el,text);el.dispatchEvent(new Event('input',{bubbles:true}));}
 document.addEventListener('click',e=>{
  const show=e.target.closest('[data-nx-open]');if(show){open(show.dataset.nxOpen);return;}
  const shut=e.target.closest('[data-nx-close]');if(shut){const el=shut.closest('.nx-dialog');if(el)close(el);return;}
  if(e.target.closest('#nx-telem-live'))open('nx-monitor-dialog');
 });
 document.addEventListener('keydown',e=>{if(e.key==='Escape')document.querySelectorAll('.nx-dialog.nx-open').forEach(close);if((e.key==='Enter'||e.key===' ')&&e.target.id==='nx-telem-live'){e.preventDefault();open('nx-monitor-dialog');}});
 window.addEventListener('beforeunload',e=>{if(document.querySelector('#nx-course-dirty textarea,#nx-course-dirty input')?.value==='1'){e.preventDefault();e.returnValue='';}});
 document.addEventListener('input',e=>{if(e.target.matches('[data-param-range]')){const n=document.querySelector('input[type=number][data-model-param="'+CSS.escape(e.target.dataset.paramRange)+'"]');if(n){n.value=e.target.value;n.dispatchEvent(new Event('input',{bubbles:true}));}return;}if(!e.target.matches('[data-model-param]'))return;const r=document.querySelector('[data-param-range="'+CSS.escape(e.target.dataset.modelParam)+'"]');if(r)r.value=e.target.value;let vals={};document.querySelectorAll('[data-model-param]').forEach(el=>{let v=el.type==='checkbox'?el.checked:el.type==='number'?Number(el.value):el.value;vals[el.dataset.modelParam]=v;});value('nx-model-parameters',JSON.stringify(vals));});
 const labels={'nx-load-action':'Load selected model','nx-unload-action':'Unload model and release runtime','nx-search-action':'Find models and datasets','nx-folder-action':'Open storage folder','nx-save-action':'Add to local library without downloading','nx-data-action':'Convert conversation to training data','nx-progress-action':'Show operation progress'};
 function mount(){
  const tabs=document.getElementById('nx-main-tabs'),shared=document.getElementById('nx-shared-model');const nav=tabs?.querySelector(':scope > .tab-wrapper')||tabs?.querySelector(':scope > .tab-nav');if(nav&&shared&&nav.nextElementSibling!==shared)nav.after(shared);
  const menu=document.querySelector('#nx-model-chooser input');if(menu){menu.placeholder='Select a local or Hub model from the Menu';menu.setAttribute('aria-label','Menu · select a local or Hub model');}
  const course=document.querySelector('.nx-course-context input');if(course)course.placeholder='No Course · choose or create a project';
  const strip=document.getElementById('nx-telem-live');if(strip){strip.tabIndex=0;strip.setAttribute('role','button');strip.setAttribute('aria-label','Open live system monitor');strip.title='Open live system monitor';}
  for(const [id,label] of Object.entries(labels)){const b=document.querySelector('button#'+id+',#'+id+' button');if(b){b.title=label;b.setAttribute('aria-label',label);}}
  const op=document.querySelector('#nx-operation-live .nx-operation');if(op){lastJob=op.dataset.job;if(op.dataset.status==='running'&&op.dataset.foreground==='true'&&Date.now()/1000-Number(op.dataset.started)>.65&&lastJob&&lastJob!==closedJob){if(!document.getElementById('nx-operation-dialog')?.classList.contains('nx-open')){automaticJob=lastJob;open('nx-operation-dialog');}else if(automaticJob){automaticJob=lastJob;}}if(op.dataset.status==='done'&&automaticJob===lastJob&&closingJob!==lastJob){closingJob=lastJob;const job=lastJob;setTimeout(()=>{if(lastJob===job&&document.querySelector('#nx-operation-live .nx-operation')?.dataset.status==='done'){const el=document.getElementById('nx-operation-dialog');if(el?.classList.contains('nx-open'))close(el);}},900);}}
  const del=document.querySelector('#nx-quant-delete-pending [data-pending-delete]');if(del)open('nx-quant-delete-dialog');
 }
 let queued=false;new MutationObserver(()=>{if(!queued){queued=true;requestAnimationFrame(()=>{queued=false;mount();});}}).observe(document.documentElement,{childList:true,subtree:true});
 window.bistroOpen=(id)=>{if(id==='nx-operation-dialog')automaticJob='';open(id);};window.bistroClose=id=>{const el=document.getElementById(id);if(el)close(el);};mount();
})();
"""

COMPACT_UPDATE = r"""(html) => {
 const root=document.getElementById('nx-telem-live');if(!root||!html)return;
 const fresh=new DOMParser().parseFromString(html,'text/html').body;
 function patch(a,b){if(a.isEqualNode(b))return;if(a.nodeType!==b.nodeType||a.nodeName!==b.nodeName){a.replaceWith(b.cloneNode(true));return;}if(a.nodeType===3){a.nodeValue=b.nodeValue;return;}if(a.nodeType!==1)return;for(const x of [...a.attributes])if(!b.hasAttribute(x.name))a.removeAttribute(x.name);for(const x of [...b.attributes])if(a.getAttribute(x.name)!==x.value)a.setAttribute(x.name,x.value);const old=[...a.childNodes],next=[...b.childNodes];for(let i=0;i<Math.max(old.length,next.length);i++){if(!old[i])a.appendChild(next[i].cloneNode(true));else if(!next[i])old[i].remove();else patch(old[i],next[i]);}}
 const old=root.querySelector('.nx-telem-bar'),next=fresh.querySelector('.nx-telem-bar');if(old&&next)patch(old,next);else if(next)root.appendChild(next.cloneNode(true));
}"""
