"""Interactive visual instruments for the interpretability tabs (Gradio-5 compatible, no external JS).

- `map_html(payload)`: 3-D manifold / atlas viewer, ported from NEURONAUT's ManifoldView (hue = direction from
  the cloud's centre, opacity = presence, optional Kohonen lattice of steering waypoints). The payload travels
  as inert JSON inside the HTML; a head script (`MAP_JS`) draws every `.nx-mv` it finds on a canvas. Selecting a
  point writes `{key, kind, index}` into a hidden Textbox (`target`) so Python can react.
- `tokens_html(...)`: CircuitsVis-style coloured tokens with per-token hover readings.
- `bars_svg(...)`, `hist_svg(...)`: small inline SVG charts (logit effects, activation densities)."""
import html as _html
import json
import math

MAP_CSS = """
.nx-mv{box-sizing:border-box;color:var(--nx-ink);background:var(--nx-panel);border:1px solid var(--nx-line);border-radius:6px;padding:10px;font:14px var(--nx-text);min-width:0}
.nx-mv header,.nx-mv .mv-tools,.nx-mv .mv-foot{display:flex;align-items:center;gap:8px}
.nx-mv header{justify-content:space-between;margin-bottom:8px;flex-wrap:wrap}
.nx-mv .mv-title{font:400 1.08rem var(--nx-bars);letter-spacing:.1em;color:var(--nx-label)}
.nx-mv small{display:block;color:var(--nx-sepia);font:12px var(--nx-mono)}
.nx-mv .mv-tools{flex-wrap:wrap}
.nx-mv button{font:13px var(--nx-text);color:var(--nx-ink);background:var(--nx-void);border:1px solid #45464b;border-radius:3px;padding:5px 9px;cursor:pointer}
.nx-mv button:hover{border-color:var(--nx-teal);color:var(--nx-teal)}
.nx-mv button[aria-pressed="true"]{border-color:var(--nx-gilt);color:var(--nx-gilt)}
.nx-mv .mv-stage{height:clamp(300px,48vh,540px);min-width:0;overflow:hidden;background:radial-gradient(120% 90% at 50% 40%,#1c1d21,#111214);border:1px solid var(--nx-line);border-radius:3px;position:relative}
.nx-mv canvas{display:block;width:100%;height:100%;touch-action:none;cursor:grab}
.nx-mv canvas:active{cursor:grabbing}
.nx-mv .mv-foot{justify-content:space-between;min-height:34px;padding-top:6px;gap:12px;align-items:flex-start}
.nx-mv .mv-hint{font:13px var(--nx-text);color:var(--nx-ink-soft);white-space:pre-line;overflow-wrap:anywhere}
.nx-mv .mv-hint a{color:var(--nx-gilt)}
.nx-mv .mv-count{text-align:right;flex:0 0 auto}
.nx-mv .mv-search{flex:1 1 160px;min-width:120px;font:13px var(--nx-mono);color:var(--nx-ink);background:var(--nx-void);border:1px solid #45464b;border-radius:3px;padding:5px 8px}
.nx-mv .mv-legend{display:flex;flex-wrap:wrap;gap:4px 10px;font:12px var(--nx-mono);color:var(--nx-sepia);margin-top:4px}
.nx-mv .mv-legend i{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:4px;vertical-align:middle}
@media(max-width:680px){.nx-mv{padding:7px}.nx-mv .mv-stage{height:340px}.nx-mv .mv-count{max-width:42%}}
.nx-hidden,.block.nx-hidden{display:none !important}
.nx-tokens{font:calc(.92rem * var(--nx-fs)) var(--nx-mono);line-height:1.95;white-space:pre-wrap;word-break:break-word;background:#141216;border:1px solid var(--nx-line);border-left:3px solid var(--nx-teal);padding:.55rem .75rem;border-radius:2px}
.nx-tokens span.t{border-radius:2px;padding:1px 0;cursor:help}
.nx-tokens span.t:hover{outline:1px solid var(--nx-gilt)}
.nx-tokens .nx-tok-sel{outline:1.5px solid var(--nx-rubric)}
.nx-pos{display:inline-block;margin:1px;padding:0 3px;border:1px solid var(--nx-line);border-radius:2px;color:var(--nx-sepia)}
.nx-pos sub{font-size:9px;color:var(--nx-sepia);margin-right:2px}
.nx-pos.on{background:rgba(193,39,45,.28);border-color:var(--nx-vermilion);color:var(--nx-ink)}
.nx-pcs{font:calc(.92rem * var(--nx-fs)) var(--nx-mono);line-height:2.05;white-space:pre-wrap;word-break:break-word;background:#141216;border:1px solid var(--nx-line);padding:.5rem .7rem;border-radius:2px}
.nx-pc{position:relative;border-radius:2px;padding:1px 0;cursor:help;outline:none}
.nx-pc:hover,.nx-pc:focus{outline:1px solid var(--nx-gilt)}
.nx-pc-pop{display:none;position:absolute;left:0;top:1.7em;z-index:30;min-width:13rem;background:#0f1012;border:1px solid var(--nx-gilt);padding:.3rem .45rem;font:11px var(--nx-mono);color:var(--nx-ink-soft);white-space:nowrap;box-shadow:0 4px 14px rgba(0,0,0,.5)}
.nx-pc:hover .nx-pc-pop,.nx-pc:focus .nx-pc-pop{display:block}
.nx-pc-pop table{border-collapse:collapse}.nx-pc-pop td{padding:0 .4rem 0 0}.nx-pc-pop tr.on td{color:var(--nx-gilt)}
details.nx-cmp{border:1px solid var(--nx-line);border-left:3px solid var(--nx-teal);margin:.3rem 0;padding:.25rem .55rem;background:#141216}
details.nx-cmp summary{cursor:pointer;font:12px var(--nx-mono);color:var(--nx-ink-soft)}
details.nx-cmp summary b{color:var(--nx-gilt)}
.nx-card{background:#141216;border:1px solid var(--nx-line);border-left:3px solid var(--nx-gilt);padding:.6rem .8rem;margin:.35rem 0;border-radius:2px;font:calc(.9rem * var(--nx-fs)) var(--nx-text);color:var(--nx-ink-soft)}
.nx-card h4{margin:.1rem 0 .35rem;font:400 1.08rem var(--nx-bars);letter-spacing:.1em;color:var(--nx-label)}
.nx-card .nx-kv{display:flex;flex-wrap:wrap;gap:.2rem .9rem;font:12px var(--nx-mono);color:var(--nx-sepia)}
.nx-card .nx-kv b{color:var(--nx-gilt);font-weight:600}
.nx-card a{color:var(--nx-gilt)}
.nx-grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:.5rem}
.nx-table{width:100%;border-collapse:collapse;font:12.5px var(--nx-mono)}
.nx-table td,.nx-table th{border-bottom:1px solid #2c2d31;padding:2px 6px;text-align:left;vertical-align:top}
.nx-table th{color:var(--nx-sepia);font-weight:500}
.nx-table td.num{text-align:right;color:var(--nx-teal)}
.nx-table tr.nx-click{cursor:pointer}.nx-table tr.nx-click:hover td{background:rgba(201,162,39,.08)}
[data-nx-send]{cursor:pointer}.nx-chip{display:inline-block;font:12px var(--nx-mono);color:var(--nx-gilt);border:1px solid #45464b;border-radius:3px;padding:1px 6px;margin:2px 3px 2px 0}
.nx-chip:hover{border-color:var(--nx-teal);color:var(--nx-teal)}
.nx-metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(118px,1fr));gap:.4rem;margin:.3rem 0}
.nx-metrics div{background:var(--nx-void);border:1px solid #2c2d31;border-radius:2px;padding:.3rem .5rem}
.nx-metrics b{display:block;font:600 1.05rem var(--nx-mono);color:var(--nx-teal)}
.nx-metrics span{font:11px var(--nx-mono);color:var(--nx-sepia);text-transform:uppercase;letter-spacing:.06em}
.nx-expl{font:italic calc(1rem * var(--nx-fs)) 'Murena', var(--nx-text);color:var(--nx-ink);margin:.2rem 0 .4rem}
.nx-ctx{font:12.5px var(--nx-mono);line-height:1.75;white-space:pre-wrap;word-break:break-word;border-bottom:1px dashed #2c2d31;padding:.2rem 0}
.nx-ctx .nx-tok-sel{outline:1.5px solid var(--nx-rubric);border-radius:2px}.nx-ctx b{color:var(--nx-gilt);font-weight:600}
.nx-expl.nx-pre{white-space:pre-wrap;word-break:break-word}
.nx-rank{border-top:1px dashed #2c2d31;padding:.35rem 0 .1rem}.nx-rank:first-of-type{border-top:0}
.nx-rank.nx-best .nx-kv span:first-child b{color:var(--nx-teal)}
.nx-chips{display:flex;flex-wrap:wrap;margin:.15rem 0 .35rem}.nx-chips .nx-chip{cursor:default}
.nx-dim,.nx-ctx.nx-dim{color:var(--nx-sepia)}
.nx-advice{font:12.5px var(--nx-mono);color:var(--nx-ink-soft);border-left:3px solid var(--nx-teal);background:#141216;padding:.3rem .6rem;margin:.25rem 0;white-space:pre-wrap}
.nx-advice b{color:var(--nx-gilt);font-weight:600}
.block.nx-adv-float{position:fixed!important;right:16px;bottom:16px;z-index:60;width:min(440px,calc(100vw - 32px))!important;min-width:0!important;max-height:42vh;overflow:auto;padding:0!important;margin:0!important;background:none!important;border:0!important;box-shadow:none!important}
.block.nx-adv-float:not(:has(.nx-advice:not(.nx-gone))){display:none!important}
.block.nx-adv-float .html-container{padding:0!important}
.nx-adv-float .nx-advice{position:relative;margin:0;padding:.5rem 1.8rem .55rem .7rem;white-space:normal;line-height:1.5;font-size:12px;background:var(--nx-panel2);border:1px solid var(--nx-line);border-left:3px solid var(--nx-gilt);box-shadow:0 8px 28px rgba(0,0,0,.6)}
.nx-adv-float .nx-gone{display:none}
.nx-adv-h{display:block;font:10px var(--nx-mono);letter-spacing:.14em;text-transform:uppercase;color:var(--nx-sepia);margin-bottom:.2rem}
.nx-adv-x{all:unset;position:absolute;top:.15rem;right:.45rem;cursor:pointer;font:15px/1 var(--nx-mono);color:var(--nx-sepia);padding:.15rem}
.nx-adv-x:hover,.nx-adv-x:focus-visible{color:var(--nx-vermilion)}
.nx-sources{columns:2 380px;column-gap:2rem;font:12.5px var(--nx-mono);color:var(--nx-ink-soft)}
.nx-sources h4{font:600 13px var(--nx-mono);letter-spacing:.06em;color:var(--nx-gilt);margin:.6rem 0 .25rem;break-after:avoid}
.nx-sources ul{margin:0 0 .4rem;padding-left:1rem}.nx-sources li{margin:.12rem 0;break-inside:avoid}
.nx-sources a{color:var(--nx-ink);text-decoration:none;border-bottom:1px dotted var(--nx-sepia)}.nx-sources a:hover{color:var(--nx-teal)}
"""

MAP_JS = r"""
(function(){
  if (window.__nxMapBooted) return; window.__nxMapBooted = true;
  function build(root){
    var dataEl = root.querySelector('script.nx-mv-data'); if(!dataEl) return;
    var raw = dataEl.textContent || '{}'; if (root.__nxRaw === raw) return; root.__nxRaw = raw;
    if (root.__nxDispose) root.__nxDispose();
    var v; try { v = JSON.parse(raw); } catch(e) { return; }
    var $ = function(s){ return root.querySelector(s); };
    var canvas = $('canvas'), ctx = canvas.getContext('2d');
    var abort = new AbortController(), on = function(n,e,f,o){ n.addEventListener(e,f,Object.assign({},o||{},{signal:abort.signal})); };
    var pts = [], nodes = [], rows = v.rows|0, cols = v.cols|0, sel = null, hov = null, gesture = null, mouse = null, frame = 0, dead = false;
    var showLat = true, spin = !!v.spin, last = 0, W=1, H=300, dpr=1, yaw=.7, pitch=-.32, zoom=1, center=[0,0,0], radius=1, proj=[], nproj=[], query='';
    var PAL = ['#3ecfe0','#f0a848','#b39df1','#3fd07f','#ff6b5e','#c9a227','#e9e6dd','#5aa9ff','#e07ab8','#9fd356'];
    function req(){ if(!dead && !frame) frame = requestAnimationFrame(draw); }
    function local(e){ var r = canvas.getBoundingClientRect(); return [e.clientX-r.left, e.clientY-r.top]; }
    function rot(a){ var cy=Math.cos(yaw), sy=Math.sin(yaw), cp=Math.cos(pitch), sp=Math.sin(pitch); var x=cy*a[0]+sy*a[2], z=-sy*a[0]+cy*a[2]; return [x, cp*a[1]-sp*z, sp*a[1]+cp*z]; }
    function P(a){ var q = rot([a[0]-center[0], a[1]-center[1], a[2]-center[2]]), s = Math.min(W,H)*.40*zoom/radius; return [W/2+q[0]*s, H/2-q[1]*s, q[2]]; }
    function hexrgb(h){ h=h.replace('#',''); return [parseInt(h.slice(0,2),16), parseInt(h.slice(2,4),16), parseInt(h.slice(4,6),16)]; }
    function hue(a){ var n = Math.hypot(a[0]-center[0], a[1]-center[1], a[2]-center[2]) || 1; return [0,1,2].map(function(i){ return Math.round(255*Math.min(1, Math.max(0, .5+.5*(a[i]-center[i])/n))); }); }
    function resize(){ if(dead) return; var r = $('.mv-stage').getBoundingClientRect(); W=Math.max(1,r.width); H=Math.max(1,r.height); dpr=Math.min(2, window.devicePixelRatio||1); canvas.width=Math.round(W*dpr); canvas.height=Math.round(H*dpr); req(); }
    function reset(){ yaw=.7; pitch=-.32; zoom=1; req(); }
    function visible(p){ return !query || (p.t||'').toLowerCase().indexOf(query) >= 0 || String(p.i) === query; }
    function nearest(x,y){ var best=null, d0=144, i, d;
      if (showLat) for (i=0;i<nproj.length;i++){ var n=nproj[i]; d=(n.s[0]-x)*(n.s[0]-x)+(n.s[1]-y)*(n.s[1]-y); if(d<d0){ d0=d; best={kind:'node', index:n.k}; } }
      if (best) return best; d0 = 100;
      for (i=proj.length-1;i>=0;i--){ var p=proj[i]; if(!visible(p)) continue; d=(p.s[0]-x)*(p.s[0]-x)+(p.s[1]-y)*(p.s[1]-y); if(d<d0){ d0=d; best={kind:'point', index:p.i}; } }
      return best; }
    function say(t){ $('.mv-hint').textContent = t; }
    function describe(h){ if(!h) return v.hint || 'Hover or tap a point.';
      if (h.kind==='node'){ var r=Math.floor(h.index/Math.max(1,cols)), c=h.index%Math.max(1,cols); return 'Waypoint '+h.index+' · lattice row '+(r+1)+', column '+(c+1); }
      var p = null; for (var i=0;i<pts.length;i++) if (pts[i].i===h.index){ p=pts[i]; break; }
      if (!p) return ''; return (p.t || ('#'+p.i)) + (p.info ? '\n'+p.info : ''); }
    function choose(h){ if(!h) return; sel=h; say(describe(h)); req();
      if (v.target){ var box = document.querySelector('#'+v.target+' textarea, #'+v.target+' input'); if (box){
        var setter = Object.getOwnPropertyDescriptor(box.tagName==='TEXTAREA'?HTMLTextAreaElement.prototype:HTMLInputElement.prototype,'value').set;
        setter.call(box, JSON.stringify({key:v.key||'', kind:h.kind, index:h.index, t:Date.now()}));
        box.dispatchEvent(new Event('input', {bubbles:true})); box.dispatchEvent(new Event('change', {bubbles:true})); } } }
    function draw(t){ frame=0; if(dead) return; if(spin && !gesture){ yaw += Math.min(50,(t||0)-last||16)*.00035; frame=requestAnimationFrame(draw); } last=t||0;
      ctx.setTransform(dpr,0,0,dpr,0,0); ctx.clearRect(0,0,W,H);
      if(!pts.length){ ctx.fillStyle='#94917f'; ctx.font='13px system-ui'; ctx.textAlign='center'; ctx.fillText(String(v.message||'Nothing to map yet'), W/2, H/2); return; }
      var ymin=Infinity, xs=[Infinity,-Infinity], zs=[Infinity,-Infinity], i;
      for(i=0;i<pts.length;i++){ var a=pts[i].xyz; ymin=Math.min(ymin,a[1]); xs=[Math.min(xs[0],a[0]),Math.max(xs[1],a[0])]; zs=[Math.min(zs[0],a[2]),Math.max(zs[1],a[2])]; }
      var fy=ymin-.35*radius, pad=.08*radius, corners=[[xs[0]-pad,fy,zs[0]-pad],[xs[1]+pad,fy,zs[0]-pad],[xs[1]+pad,fy,zs[1]+pad],[xs[0]-pad,fy,zs[1]+pad]].map(P);
      ctx.fillStyle='rgba(233,230,221,.045)'; ctx.strokeStyle='rgba(233,230,221,.10)'; ctx.beginPath(); corners.forEach(function(c,i){ i?ctx.lineTo(c[0],c[1]):ctx.moveTo(c[0],c[1]); }); ctx.closePath(); ctx.fill(); ctx.stroke();
      ctx.fillStyle='rgba(0,0,0,.5)'; for(i=0;i<pts.length;i++){ var s=P([pts[i].xyz[0],fy,pts[i].xyz[2]]); ctx.globalAlpha=.10*pts[i].n+.02; ctx.fillRect(s[0]-1,s[1]-1,2,2); } ctx.globalAlpha=1;
      proj = pts.map(function(p){ return Object.assign({}, p, {s:P(p.xyz)}); }).sort(function(a,b){ return a.s[2]-b.s[2]; });
      if (v.edges && v.edges.length){ ctx.strokeStyle='rgba(201,162,39,.35)'; ctx.lineWidth=1; ctx.beginPath(); var idx={}; proj.forEach(function(p){ idx[p.i]=p; });
        v.edges.forEach(function(e){ var a=idx[e[0]], b=idx[e[1]]; if(a&&b){ ctx.moveTo(a.s[0],a.s[1]); ctx.lineTo(b.s[0],b.s[1]); } }); ctx.stroke(); }
      for(i=0;i<proj.length;i++){ var p=proj[i], c=p.c, on_=visible(p), al=on_?1:.12, rad=p.r||2.1;
        ctx.fillStyle='rgba('+c[0]+','+c[1]+','+c[2]+','+((.08*p.n+.02)*al)+')'; ctx.beginPath(); ctx.arc(p.s[0],p.s[1],rad*2.4,0,6.283); ctx.fill();
        ctx.fillStyle='rgba('+c[0]+','+c[1]+','+c[2]+','+((.25+.75*p.n)*al)+')'; ctx.beginPath(); ctx.arc(p.s[0],p.s[1],rad,0,6.283); ctx.fill(); }
      if (v.labels){ ctx.font='11px "IBM Plex Mono",monospace'; ctx.fillStyle='rgba(233,230,221,.78)'; for(i=0;i<proj.length;i++){ var q=proj[i]; if(q.lab && visible(q)) ctx.fillText(q.lab, q.s[0]+5, q.s[1]-4); } }
      nproj = nodes.map(function(n){ return Object.assign({}, n, {s:P(n.xyz)}); });
      if(showLat && nproj.length){ ctx.strokeStyle='rgba(201,162,39,.75)'; ctx.lineWidth=1.3; ctx.beginPath();
        if (rows>0 && cols>0) { nproj.forEach(function(n){ var r=Math.floor(n.k/cols), c=n.k%cols; [[r,c+1],[r+1,c]].forEach(function(m){ if(m[0]<rows&&m[1]<cols){ var o=nproj[m[0]*cols+m[1]]; if(o){ ctx.moveTo(n.s[0],n.s[1]); ctx.lineTo(o.s[0],o.s[1]); } } }); }); }
        else { for (i=1;i<nproj.length;i++){ ctx.moveTo(nproj[i-1].s[0],nproj[i-1].s[1]); ctx.lineTo(nproj[i].s[0],nproj[i].s[1]); } }
        ctx.stroke();
        nproj.forEach(function(n){ var c=n.c; ctx.fillStyle='rgb('+c[0]+','+c[1]+','+c[2]+')'; ctx.strokeStyle='#c9a227'; ctx.lineWidth=1.5; ctx.beginPath(); ctx.arc(n.s[0],n.s[1],5,0,6.283); ctx.fill(); ctx.stroke(); }); }
      function mark(h,c){ if(!h) return; var s=null, j; if(h.kind==='node'){ for(j=0;j<nproj.length;j++) if(nproj[j].k===h.index) s=nproj[j].s; } else { for(j=0;j<proj.length;j++) if(proj[j].i===h.index) s=proj[j].s; }
        if(s){ ctx.strokeStyle=c; ctx.lineWidth=2; ctx.beginPath(); ctx.arc(s[0],s[1],9,0,6.283); ctx.stroke(); } }
      if(mouse && !gesture){ var hh=nearest(mouse[0],mouse[1]); if(JSON.stringify(hh)!==JSON.stringify(hov)){ hov=hh; say(describe(hh||sel)); } }
      mark(sel,'#ff6b5e'); mark(hov,'#e9e6dd');
      var o=P(center); ctx.font='11px system-ui'; ctx.lineWidth=1;
      var ax = v.axes || ['u1','u2','u3'];
      [[0,ax[0],'#3ecfe0'],[1,ax[1],'#b39df1'],[2,ax[2],'#f0a848']].forEach(function(z){ var w=center.slice(); w[z[0]]+=radius*.28; var q=P(w); ctx.strokeStyle=z[2]+'88'; ctx.beginPath(); ctx.moveTo(o[0],o[1]); ctx.lineTo(q[0],q[1]); ctx.stroke(); ctx.fillStyle=z[2]; ctx.fillText(z[1], q[0]+3, q[1]-3); });
    }
    function update(){
      pts=[]; (v.points||[]).forEach(function(p){ if(Array.isArray(p.xyz)&&p.xyz.length===3&&p.xyz.every(isFinite)) pts.push(p); });
      var frame_ = pts; if (v.fit==='nodes'){ var fn=(v.nodes||[]).filter(function(n){ return Array.isArray(n.xyz)&&n.xyz.every(isFinite); }); if (fn.length>1) frame_ = fn; }
      center = frame_.length ? [0,1,2].map(function(i){ return frame_.reduce(function(a,p){ return a+p.xyz[i]; },0)/frame_.length; }) : [0,0,0];
      var ds = frame_.map(function(p){ return Math.hypot(p.xyz[0]-center[0], p.xyz[1]-center[1], p.xyz[2]-center[2]); }).sort(function(a,b){ return a-b; });
      radius = Math.max(1e-6, ds.length ? ds[Math.floor(ds.length*.98)] : 1) * (v.fit==='nodes' ? 1.25 : 1);
      pts.forEach(function(p){ p.n = (typeof p.n === 'number') ? p.n : 1; p.c = p.col ? hexrgb(p.col) : (typeof p.g === 'number' ? hexrgb(PAL[p.g % PAL.length]) : hue(p.xyz)); });
      nodes = (v.nodes||[]).filter(function(n){ return Array.isArray(n.xyz) && n.xyz.every(isFinite); }).map(function(n){ return Object.assign({}, n, {c:hue(n.xyz)}); });
      $('.mv-title').textContent = v.title || 'Manifold'; $('.mv-sub').textContent = v.subtitle || '';
      $('.mv-count').textContent = pts.length ? (pts.length + ' shown' + (v.total ? ' / '+v.total : '') + ' ' + (v.unit||'points')) : '';
      var lg = $('.mv-legend'); if (lg){ lg.innerHTML=''; (v.legend||[]).forEach(function(L, i){ var s=document.createElement('span'); var dot=document.createElement('i'); dot.style.background = L.col || PAL[(L.g==null?i:L.g)%PAL.length]; s.appendChild(dot); s.appendChild(document.createTextNode(L.t)); lg.appendChild(s); }); }
      if (!nodes.length) $('.mv-lat').style.display='none';
      say(describe(sel)); req(); }
    on($('.mv-fit'),'click',reset); on($('.mv-in'),'click',function(){ zoom=Math.min(8,zoom*1.4); req(); }); on($('.mv-out'),'click',function(){ zoom=Math.max(.25,zoom/1.4); req(); });
    on($('.mv-lat'),'click',function(e){ showLat=!showLat; e.currentTarget.setAttribute('aria-pressed',showLat); req(); });
    on($('.mv-spin'),'click',function(e){ spin=!spin; e.currentTarget.setAttribute('aria-pressed',spin); req(); });
    var sb=$('.mv-search'); if (sb) on(sb,'input',function(){ query=(sb.value||'').trim().toLowerCase(); req(); });
    on(canvas,'wheel',function(e){ e.preventDefault(); e.stopPropagation(); zoom=Math.max(.25,Math.min(8,zoom*Math.exp(-e.deltaY*.001))); req(); },{passive:false});
    on(canvas,'pointerdown',function(e){ if(e.pointerType==='mouse'&&e.button!==0) return; if(gesture) return; var l=local(e); gesture={id:e.pointerId,x:l[0],y:l[1],lx:l[0],ly:l[1],moved:false}; canvas.setPointerCapture(e.pointerId); });
    on(canvas,'pointermove',function(e){ var l=local(e), x=l[0], y=l[1]; if(gesture){ if(gesture.id!==e.pointerId) return; if(!gesture.moved && Math.hypot(x-gesture.x,y-gesture.y)<5) return;
      yaw+=(x-gesture.lx)*.008; pitch=Math.max(-1.5,Math.min(1.5,pitch+(y-gesture.ly)*.008)); gesture.moved=true; gesture.lx=x; gesture.ly=y; } else mouse=[x,y]; req(); });
    function end(e,cancel){ if(!gesture||gesture.id!==e.pointerId) return; var click=!cancel&&!gesture.moved; gesture=null; if(canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId); if(click){ var l=local(e); choose(nearest(l[0],l[1])); } req(); }
    on(canvas,'pointerup',function(e){ end(e,false); }); on(canvas,'pointercancel',function(e){ end(e,true); }); on(canvas,'lostpointercapture',function(){ gesture=null; });
    on(canvas,'pointerleave',function(){ mouse=null; hov=null; say(describe(sel)); req(); });
    on(canvas,'keydown',function(e){ var k=e.key; if(['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','+','-','Home','Enter'].indexOf(k)<0) return; e.preventDefault();
      if(k==='ArrowLeft') yaw-=.15; if(k==='ArrowRight') yaw+=.15; if(k==='ArrowUp') pitch=Math.max(-1.5,pitch-.15); if(k==='ArrowDown') pitch=Math.min(1.5,pitch+.15);
      if(k==='+') zoom=Math.min(8,zoom*1.4); if(k==='-') zoom=Math.max(.25,zoom/1.4); if(k==='Home') reset(); if(k==='Enter'&&hov) choose(hov); req(); });
    var ob = new ResizeObserver(resize); ob.observe($('.mv-stage'));
    root.__nxDispose = function(){ if(dead) return; dead=true; abort.abort(); ob.disconnect(); cancelAnimationFrame(frame); };
    resize(); update();
  }
  function scan(){ document.querySelectorAll('.nx-mv').forEach(function(r){ try { build(r); } catch(e) { console.warn('nx-mv', e); } }); }
  var queued=false;
  new MutationObserver(function(){ if(!queued){ queued=true; requestAnimationFrame(function(){ queued=false; scan(); }); } })
    .observe(document.documentElement, {childList:true, subtree:true, characterData:true});
  document.addEventListener('DOMContentLoaded', scan);
  // Any element with data-nx-send='{"…"}' and data-nx-target="<elem_id>" posts its JSON into that hidden Textbox
  document.addEventListener('click', function(e){
    var el = e.target && e.target.closest ? e.target.closest('[data-nx-send]') : null; if(!el) return;
    var box = document.querySelector('#'+el.getAttribute('data-nx-target')+' textarea, #'+el.getAttribute('data-nx-target')+' input'); if(!box) return;
    var obj; try { obj = JSON.parse(el.getAttribute('data-nx-send')); } catch(x) { return; } obj.t = Date.now();
    var setter = Object.getOwnPropertyDescriptor(box.tagName==='TEXTAREA'?HTMLTextAreaElement.prototype:HTMLInputElement.prototype,'value').set;
    setter.call(box, JSON.stringify(obj)); box.dispatchEvent(new Event('input', {bubbles:true})); box.dispatchEvent(new Event('change', {bubbles:true}));
  }, true);
})();
"""


def _js_safe_json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")


def map_html(payload: dict, search: bool = True) -> str:
    """A self-drawing 3-D map. Payload keys: key, title, subtitle, points[{i,xyz,n,t,info,g|col,lab,r}],
    nodes[{k,xyz}], rows, cols, edges[[i,j]], legend[{t,g|col}], axes, unit, total, hint, target, labels, spin,
    fit ('nodes' frames the view on the lattice / curve instead of the point cloud)."""
    help_txt = _html.escape(payload.get("help", "Drag to rotate · wheel or −/+ to zoom · hover for readings · click to select."))
    srch = '<input class="mv-search" type="search" placeholder="filter: id or text…" aria-label="Filter points">' if search else ""
    return (
        '<section class="nx-mv">'
        f'<script type="application/json" class="nx-mv-data">{_js_safe_json(payload)}</script>'
        '<header><div><strong class="mv-title"></strong><small class="mv-sub"></small></div>'
        f'<div class="mv-tools">{srch}<button class="mv-lat" type="button" aria-pressed="true">Lattice</button>'
        f'<button class="mv-spin" type="button" aria-pressed="{str(bool(payload.get("spin"))).lower()}">Spin</button>'
        '<button class="mv-fit" type="button">Reset</button><button class="mv-out" type="button" aria-label="Zoom out">−</button>'
        f'<button class="mv-in" type="button" aria-label="Zoom in">+</button><button type="button" title="{help_txt}">ⓘ</button></div></header>'
        '<div class="mv-stage"><canvas tabindex="0" aria-label="Three-dimensional map; drag or arrow keys to rotate"></canvas></div>'
        '<div class="mv-legend"></div>'
        '<div class="mv-foot" aria-live="polite"><span class="mv-hint"></span><small class="mv-count"></small></div>'
        '</section>'
    )


def empty_html(title: str, line: str) -> str:
    return f'<div class="nx-empty"><b>{_html.escape(title)}</b><span>{_html.escape(line)}</span></div>'


def _rgba(v: float, vmax: float, pos=(62, 207, 224), neg=(255, 107, 94)) -> str:
    if vmax <= 0 or not math.isfinite(v):
        return "transparent"
    a = max(0.0, min(1.0, abs(v) / vmax))
    c = pos if v >= 0 else neg
    return f"rgba({c[0]},{c[1]},{c[2]},{0.08 + 0.72 * a:.3f})"


def tokens_html(tokens: list[str], values: list[float], hover: list[str] | None = None, vmax: float | None = None,
                selected: int | None = None, title: str = "", send_target: str = "") -> str:
    """Coloured tokens (CircuitsVis ColoredTokens): background alpha ∝ |value|, teal positive / red negative.
    With `send_target`, clicking token i posts {"kind": "pos", "index": i} into that hidden Textbox."""
    vm = vmax if vmax is not None else max([abs(x) for x in values] + [1e-9])
    spans = []
    for i, (t, v) in enumerate(zip(tokens, values)):
        tip = _html.escape(hover[i] if hover and i < len(hover) else f"{t!r}: {v:.3f}", quote=True)
        cls = "t nx-tok-sel" if selected is not None and i == selected else "t"
        send = (f' data-nx-target="{_html.escape(send_target, quote=True)}" data-nx-send=\'{{"kind":"pos","index":{i}}}\''
                if send_target else "")
        spans.append(f'<span class="{cls}" style="background:{_rgba(v, vm)}" title="{tip}"{send}>{_html.escape(t)}</span>')
    head = f"<h4>{_html.escape(title)}</h4>" if title else ""
    return f'<div class="nx-card">{head}<div class="nx-tokens">{"".join(spans)}</div></div>'


def bars_svg(items: list[tuple[str, float]], title: str = "", width: int = 300, pos_col: str = "#3ecfe0", neg_col: str = "#ff6b5e") -> str:
    """Horizontal bar list (sae_vis logit table)."""
    if not items:
        return ""
    vm = max(abs(v) for _, v in items) or 1.0
    rh, lab_w = 17, 110
    h = rh * len(items) + (22 if title else 6)
    y0 = 18 if title else 4
    parts = [f'<svg viewBox="0 0 {width} {h}" width="100%" style="max-width:{width}px" xmlns="http://www.w3.org/2000/svg">']
    if title:
        parts.append(f'<text x="0" y="12" fill="#ddd0b3" font-family="Bebas Neue, sans-serif" font-size="13" letter-spacing="1.5">{_html.escape(title)}</text>')
    for j, (lab, v) in enumerate(items):
        y = y0 + j * rh
        w = (width - lab_w - 50) * abs(v) / vm
        col = pos_col if v >= 0 else neg_col
        parts.append(f'<text x="{lab_w - 4}" y="{y + 12}" text-anchor="end" fill="#cac6ba" font-family="IBM Plex Mono, monospace" font-size="11">{_html.escape(lab[:18])}</text>')
        parts.append(f'<rect x="{lab_w}" y="{y + 3}" width="{max(1.0, w):.1f}" height="{rh - 6}" fill="{col}" opacity=".78"/>')
        parts.append(f'<text x="{lab_w + w + 4:.1f}" y="{y + 12}" fill="#94917f" font-family="IBM Plex Mono, monospace" font-size="10">{v:+.3f}</text>')
    parts.append("</svg>")
    return "".join(parts)


def hist_svg(values: list[float], bins: int = 40, title: str = "", width: int = 300, height: int = 96, log_y: bool = False, col: str = "#c9a227") -> str:
    """Activation density histogram (sae_vis feature card)."""
    vals = [v for v in values if math.isfinite(v)]
    if not vals:
        return ""
    lo, hi = min(vals), max(vals)
    if hi <= lo:
        hi = lo + 1e-6
    counts = [0] * bins
    for v in vals:
        counts[min(bins - 1, int((v - lo) / (hi - lo) * bins))] += 1
    cm = [math.log1p(c) for c in counts] if log_y else counts
    m = max(cm) or 1
    top = 16 if title else 2
    bw = width / bins
    parts = [f'<svg viewBox="0 0 {width} {height + top + 14}" width="100%" style="max-width:{width}px" xmlns="http://www.w3.org/2000/svg">']
    if title:
        parts.append(f'<text x="0" y="11" fill="#ddd0b3" font-family="Bebas Neue, sans-serif" font-size="13" letter-spacing="1.5">{_html.escape(title)}</text>')
    for i, c in enumerate(cm):
        bh = height * c / m
        parts.append(f'<rect x="{i * bw:.1f}" y="{top + height - bh:.1f}" width="{max(0.8, bw - 1):.1f}" height="{bh:.1f}" fill="{col}" opacity=".8"/>')
    parts.append(f'<text x="0" y="{top + height + 12}" fill="#94917f" font-family="IBM Plex Mono, monospace" font-size="10">{lo:.3g}</text>')
    parts.append(f'<text x="{width}" y="{top + height + 12}" text-anchor="end" fill="#94917f" font-family="IBM Plex Mono, monospace" font-size="10">{hi:.3g}</text>')
    parts.append("</svg>")
    return "".join(parts)


def line_svg(series: list[tuple[str, list[float], str]], title: str = "", width: int = 520, height: int = 150, xlabel: str = "",
             ylim: tuple[float, float] | None = None) -> str:
    """Multi-series line chart: each series normalised to its own range (labelled at its end), or all on one shared
    axis when `ylim` is given (ticks at its ends)."""
    if not series or not any(s[1] for s in series):
        return ""
    top, L, R, B = (18 if title else 4), 34, 92, 16
    pw, ph = width - L - R, height - top - B
    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" xmlns="http://www.w3.org/2000/svg">']
    if title:
        parts.append(f'<text x="0" y="12" fill="#ddd0b3" font-family="Bebas Neue, sans-serif" font-size="13" letter-spacing="1.5">{_html.escape(title)}</text>')
    parts.append(f'<rect x="{L}" y="{top}" width="{pw}" height="{ph}" fill="none" stroke="#2c2d31"/>')
    if ylim is not None:
        for v, yy in ((ylim[1], top + 4), (ylim[0], top + ph)):
            parts.append(f'<text x="{L - 4}" y="{yy:.1f}" text-anchor="end" fill="#94917f" font-family="IBM Plex Mono, monospace" font-size="9">{v:.3g}</text>')
    for name, ys, col in series:
        ys = [y for y in ys if y is not None and math.isfinite(y)]
        if len(ys) < 2:
            continue
        lo, hi = (min(ys), max(ys)) if ylim is None else ylim
        span = (hi - lo) or 1.0
        pts = " ".join(f"{L + pw * i / (len(ys) - 1):.1f},{top + ph - ph * (y - lo) / span:.1f}" for i, y in enumerate(ys))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="1.6"/>')
        parts.append(f'<text x="{L + pw + 4}" y="{top + ph - ph * (ys[-1] - lo) / span + 4:.1f}" fill="{col}" font-family="IBM Plex Mono, monospace" font-size="10">{_html.escape(name)} {ys[-1]:.3g}</text>')
    if xlabel:
        parts.append(f'<text x="{L}" y="{height - 3}" fill="#94917f" font-family="IBM Plex Mono, monospace" font-size="10">{_html.escape(xlabel)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def heat_svg(rows: list[list[float]], row_labels: list[str], col_labels: list[str], title: str = "", width: int = 520,
             vmax: float | None = None, col: tuple[int, int, int] = (201, 162, 39), cell_h: int = 12) -> str:
    """Matrix heat map (values ≥ 0), row labels left, sparse column labels below."""
    if not rows or not rows[0]:
        return ""
    nr, nc = len(rows), len(rows[0])
    vm = vmax if vmax is not None else max(max(r) for r in rows) or 1.0
    top, L = (18 if title else 4), 92
    cw = (width - L - 6) / nc
    h = top + nr * cell_h + 16
    parts = [f'<svg viewBox="0 0 {width} {h}" width="100%" xmlns="http://www.w3.org/2000/svg">']
    if title:
        parts.append(f'<text x="0" y="12" fill="#ddd0b3" font-family="Bebas Neue, sans-serif" font-size="13" letter-spacing="1.5">{_html.escape(title)}</text>')
    for i, r in enumerate(rows):
        y = top + i * cell_h
        parts.append(f'<text x="{L - 4}" y="{y + cell_h - 3}" text-anchor="end" fill="#cac6ba" font-family="IBM Plex Mono, monospace" font-size="9">{_html.escape(str(row_labels[i])[:16])}</text>')
        for j, v in enumerate(r):
            a = max(0.0, min(1.0, float(v) / vm)) if math.isfinite(v) else 0.0
            parts.append(f'<rect x="{L + j * cw:.1f}" y="{y}" width="{cw + 0.4:.1f}" height="{cell_h - 1}" fill="rgba({col[0]},{col[1]},{col[2]},{0.04 + 0.92 * a:.3f})"/>')
    step = max(1, nc // 8)
    for j in range(0, nc, step):
        parts.append(f'<text x="{L + (j + 0.5) * cw:.1f}" y="{h - 3}" text-anchor="middle" fill="#94917f" font-family="IBM Plex Mono, monospace" font-size="9">{_html.escape(str(col_labels[j])[:10])}</text>')
    parts.append("</svg>")
    return "".join(parts)
