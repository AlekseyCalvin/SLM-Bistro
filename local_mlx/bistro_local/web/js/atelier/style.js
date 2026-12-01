// P4 owns its presentation. The surrounding frame and its chosen type roles stay in P3.
export function installStyle() {
    if (document.getElementById('atelier-p4-style'))
        return;
    const s = document.createElement('style');
    s.id = 'atelier-p4-style';
    s.textContent = `
.nx-mod.at4 { --rail:9rem; grid-template-columns: var(--rail) minmax(0,1.12fr) .35rem minmax(0,1fr); gap:.45rem; }
.at4 .nx-insp { display:flex; flex-direction:column; min-width:0; min-height:0; overflow:hidden; }
.at4 .nx-insp-h { padding:.45rem .6rem; gap:.35rem; }
.at4 .nx-insp-t { font-family:var(--nx-bars); font-size:1.5rem; letter-spacing:.12em; }
.at4 .nx-insp-b { padding:.55rem .65rem; display:block; overflow-x:hidden; overflow-y:auto; min-height:0; flex:1; scrollbar-width:thin; }
.at4 .nx-rail { min-width:0; }
.at4 .nx-rail-i { position:relative; }
.at4 .at-mark { margin-left:auto; font:1rem var(--nx-mono); color:var(--nx-viridian); }
.at4 .at-mark.need { color:var(--nx-amber); }
.at4 .at4-top { flex:none; padding:.3rem .65rem; border-bottom:1px solid var(--nx-line); background:linear-gradient(100deg,#201717,#15181b); }
.at4 .ins-strata.st-compact { gap:.18rem; cursor:pointer; }
.at4 .ins-strata.st-compact:focus-visible { outline:1px solid var(--nx-teal); outline-offset:2px; }
.at4 .st-compact .st-bar { height:.52rem; }
.at4 .st-compact .st-seg span { display:none; }
.at4 .st-title { font:1.05rem var(--nx-bars); letter-spacing:.06em; }
.at4 .st-sum { font:1rem/1.2 var(--nx-ui); font-size-adjust:.5; white-space:nowrap; overflow-x:auto; scrollbar-width:none; }
.at4 .st-sum::-webkit-scrollbar { display:none; }
.at4 .st-key { display:none; }
.at4 .st-bar { height:1.4rem; }
.at4 .st-seg span { font-weight:400; }
.at4 .at-sentence { display:flex; flex-wrap:wrap; align-items:baseline; gap:0 .35rem; margin-top:.18rem; font:1rem/1.2 var(--nx-ui); font-size-adjust:.5; }
.at4 .at-sentence button { all:unset; cursor:pointer; color:var(--nx-parch); border-bottom:1px dotted var(--nx-gilt-dim); overflow-wrap:anywhere; }
.at4 .at-sentence button:focus-visible { outline:1px solid var(--nx-teal); }
.at4 .a-page { display:flex; flex-direction:column; gap:.55rem; min-height:0; }
.at4 .a-unit { min-width:0; flex:none; }
.at4 .a-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:.5rem .7rem; align-items:start; }
.at4 .a-grid .wide { grid-column:1/-1; }
.at4 .f { min-width:0; margin:0; }
.at4 .f-n { font:1.05rem var(--nx-bars); letter-spacing:.07em; }
.at4 .a-label { font:1.08rem var(--nx-bars); letter-spacing:.08em; color:var(--nx-label); }
.at4 .a-title { font:1.3rem var(--nx-bars); letter-spacing:.1em; color:var(--nx-gilt); }
.at4 .a-read { font:1rem var(--nx-ui); font-size-adjust:.5; color:var(--nx-ink-soft); line-height:1.35; overflow-wrap:anywhere; }
.at4 .a-values { font:1rem var(--nx-mono); color:var(--nx-parch); overflow-wrap:anywhere; }
.at4 .a-row { display:flex; flex-wrap:wrap; gap:.4rem; align-items:center; min-width:0; }
.at4 .a-row > .in { flex:1 1 8rem; min-width:0; }
.at4 .a-note { min-height:1.3rem; font:1rem var(--nx-ui); font-size-adjust:.5; color:var(--nx-amber); overflow-wrap:anywhere; }
.at4 .a-note:empty { display:none; }
.at4 .a-disabled { opacity:.5; }
.at4 .a-disabled .in { cursor:not-allowed; }
.at4 .a-disabled > * { pointer-events:none; }
.at4 .a-param input[type=checkbox] { width:1.25rem; height:1.25rem; }
.at4 .a-methods { display:grid; gap:.45rem .65rem; grid-template-columns:repeat(auto-fit,minmax(min(100%,10.5rem),1fr)); align-items:start; }
.at4 .a-family { min-width:0; }
.at4 .a-family-name { font:1.3rem var(--nx-bars); letter-spacing:.1em; color:var(--nx-gilt); margin-bottom:.25rem; }
.at4 .a-method { display:block; width:100%; text-align:left; font:1.08rem/1.15 var(--nx-bars); letter-spacing:.06em; border:0; border-left:2px solid transparent; padding:.2rem 1rem .2rem .5rem; background:transparent; cursor:pointer; white-space:normal; overflow-wrap:break-word; }
.at4 .a-method[aria-pressed=true] { background:linear-gradient(105deg,var(--nx-vermilion),#6e1f1a); color:var(--nx-parch); clip-path:polygon(0 0,100% 0,calc(100% - .65rem) 100%,0 100%); }
.at4 .a-method:hover { border-left-color:var(--nx-gilt); }
.at4 .a-methods-unit:not(.a-folded) ~ .a-method-sub, .at4 .a-method-sub ~ .a-method-sub { padding-top:.45rem; border-top:1px solid var(--nx-line2); }
.at4 .a-folded { display:none; }
.at4 .nx-insp-t.a-title-toggle { display:inline-flex; flex-wrap:wrap; align-items:baseline; gap:.38rem; cursor:pointer; }
.at4 .nx-insp-t.a-title-toggle:focus-visible { outline:2px solid var(--nx-teal); outline-offset:2px; }
.at4 .a-title-sep { color:var(--nx-sepia); text-shadow:none; font-size:1.15rem; }
.at4 .a-title-method { font:1.12rem/1 var(--nx-bars); letter-spacing:.06em; color:var(--nx-parch); text-shadow:none; border-bottom:1px dotted var(--nx-gilt-dim); }
.at4 .nx-insp-t.a-title-toggle:hover .a-title-method { color:var(--nx-gilt); border-bottom-color:var(--nx-gilt); }
.at4 .a-targets { display:flex; flex-direction:column; gap:.15rem; }
.at4 .a-targets button { justify-content:flex-start; font-size:1rem; min-height:1.8rem; text-align:left; }
.at4 .a-model-map { display:grid; grid-template-columns:minmax(0,1.25fr) minmax(0,1fr); gap:.6rem; align-items:center; }
.at4 .ins-iris { max-width:12rem; margin:auto; }
.at4 .a-preview { overflow:auto; height:14rem; min-height:14rem; border:1px solid var(--nx-line); padding:.6rem; background:var(--nx-well); font:1rem var(--nx-ui); font-size-adjust:.5; white-space:pre-wrap; overflow-wrap:anywhere; line-height:1.45; }
.at4 .a-preview b { font:1.05rem var(--nx-bars); color:var(--nx-gilt); letter-spacing:.07em; }
.at4 .ins-len svg { height:9rem; }
.at4 .ins-len .len-read { display:none; }
.at4 .a-policies { display:grid; gap:.25rem; }
.at4 .a-policies button { display:flex; justify-content:space-between; text-transform:none; font:1rem var(--nx-ui); font-size-adjust:.5; letter-spacing:normal; }
.at4 .a-grip { cursor:col-resize; border-left:1px solid var(--nx-line); touch-action:none; }
.at4 .a-run { display:flex; flex-direction:column; min-height:0; border:1px solid var(--nx-line); overflow:hidden; background:var(--nx-panel); }
.at4 .a-run-head { padding:.55rem .65rem; display:grid; grid-template-columns:minmax(0,1fr) auto; gap:.25rem .5rem; border-bottom:1px solid var(--nx-line); }
.at4 .a-run-model { font:1.1rem var(--nx-mono); overflow-wrap:anywhere; }
.at4 .a-run-method { font:1.2rem var(--nx-bars); letter-spacing:.08em; color:var(--nx-gilt); }
.at4 .a-run-device { font:1rem var(--nx-ui); font-size-adjust:.5; }
.at4 .a-run-actions { grid-column:2; grid-row:1/4; display:flex; flex-direction:column; gap:.3rem; align-self:center; }
.at4 .a-run-tabs { display:flex; flex-wrap:wrap; gap:.2rem; padding:.35rem .6rem; flex:none; }
.at4 .a-run-tabs .b { padding:.2rem .5rem; }
.at4 .a-run-body { padding:.5rem .65rem; min-height:0; flex:1; overflow:hidden; display:flex; flex-direction:column; gap:.5rem; }
.at4 .a-run-pane { display:flex; flex-direction:column; gap:.45rem; min-height:0; height:100%; }
.at4 .a-error:empty,.at4 .a-run-pane > .a-read:empty { display:none; }
.at4 .a-log { font:1rem/1.35 var(--nx-mono); white-space:pre-wrap; overflow-wrap:anywhere; overflow:auto; background:var(--nx-well); border:1px solid var(--nx-line); padding:.6rem; min-height:20.5rem; flex:1; margin:0; }
.at4 .a-error { color:#ffb9b1; font:1rem var(--nx-ui); font-size-adjust:.5; white-space:pre-wrap; overflow-wrap:anywhere; max-height:7rem; overflow:auto; }
.at4 .a-scroll { flex:1; min-height:0; overflow:auto; scrollbar-width:thin; }
.at4 .a-sheet { display:grid; grid-template-columns:minmax(6rem,.8fr) minmax(0,1.2fr); gap:.35rem .7rem; font:1rem var(--nx-ui); font-size-adjust:.5; }
.at4 .a-sheet dt { color:var(--nx-label); }
.at4 .a-sheet dd { margin:0; overflow-wrap:anywhere; font:1rem var(--nx-mono); font-size-adjust:none; }
.at4 .a-sheet dd.changed { color:var(--nx-teal); }
.at4 .a-job { border-bottom:1px solid var(--nx-line); padding:.5rem 0; display:grid; gap:.3rem; }
.at4 .a-job-name { font:1rem var(--nx-ui); font-size-adjust:.5; overflow-wrap:anywhere; }
.at4 .a-timeline { display:flex; flex-wrap:wrap; gap:.3rem; max-height:14rem; overflow:auto; }
.at4 .rv { display:flex; flex-direction:column; gap:.4rem; min-height:0; flex:1; }
.at4 .rv-stage { flex:1; min-height:6rem; height:auto; }
.at4 .rv-tab { font:1.05rem var(--nx-bars); letter-spacing:.08em; }
.at4 .rv-bar { flex-wrap:wrap; gap:.25rem; }
.at4 .rv-note { font:1rem var(--nx-ui); font-size-adjust:.5; line-height:1.35; }
.at4 .rv-sel { max-width:100%; font-size:1rem; }
.at4 .rv-ax { font:1rem var(--nx-bars); }
.at4 .a-metrics { display:grid; gap:.5rem; grid-template-columns:repeat(2,minmax(0,1fr)); overflow:auto; }
.at4 .a-chart { min-width:0; padding:.4rem; border:1px solid var(--nx-line); }
.at4 .a-chart svg { width:100%; height:8rem; display:block; }
.at4 .a-chart text { font:1rem var(--nx-mono); fill:var(--nx-ink-soft); }
.at4 .a-chart-nums { font:1rem var(--nx-mono); color:var(--nx-ink-soft); }
.at4 .a-arena { height:9rem; width:100%; }
.at4 .a-param { display:grid; grid-template-columns:1fr minmax(6rem,1fr); gap:.4rem; align-items:center; }
.at4 .a-param input { min-width:0; width:100%; }
.at4 .a-param .a-row { flex-wrap:nowrap; }
.at4 .a-unit > .a-param + .a-param { margin-top:.5rem; }
.at4 .a-arena + .a-read { white-space:pre-wrap; }
.at4 .a-param-title { overflow-wrap:anywhere; }
.at4 .a-pager { display:flex; flex-wrap:wrap; gap:.2rem; }
.ins-tower { min-height:14rem; height:15rem; position:relative; }
.ins-tower svg,.ins-schedule svg { width:100%; height:100%; display:block; overflow:visible; touch-action:none; }
.ins-tower text,.ins-schedule text { font:1rem var(--nx-mono); fill:var(--nx-ink-soft); }
.ins-tower .tw-head { font:1rem var(--nx-bars); letter-spacing:.04em; cursor:pointer; }
.ins-tower .tw-cell { cursor:pointer; }
.ins-tower .tw-range { cursor:ns-resize; }
.ins-tower .tw-cell:focus-visible,.ins-tower .tw-head:focus-visible { outline:2px solid var(--nx-parch); }
.ins-schedule { height:13rem; position:relative; }
.ins-schedule [data-handle] { cursor:ns-resize; }
.ins-schedule [data-handle=warmup] { cursor:ew-resize; }
.a-sched-strip { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:.3rem; }
.a-sched-strip button { display:grid; padding:.25rem; font:1rem var(--nx-bars); letter-spacing:.03em; overflow-wrap:anywhere; }
.a-sched-strip svg { width:100%; height:2rem; }

/* P4b: stable named pills; settings fill the panel without numbered pages. */
.at4 .nx-insp-h { flex-wrap:wrap; flex:none; }
.at4 .a-pager { width:100%; }
.at4 .nx-insp .a-read { font:1rem/1.35 var(--nx-ui); font-size-adjust:.5; }
.at4 .a-page { gap:.4rem; }
.at4 .a-grid { gap:.3rem .65rem; }
.at4 .a-model-map { grid-template-columns:minmax(0,.7fr) minmax(0,1.3fr); }
.at4 .a-model-map .a-grid { grid-template-columns:1fr; }
.at4 .ins-iris { max-width:9rem; }
.at4 .ins-tower { min-height:10rem; height:12rem; }
.at4 .a-extra-modules { max-height:4rem; overflow:auto; }
.at4 .a-preview { height:9.5rem; min-height:8rem; }
.at4 .a-row-index { width:4rem; flex:0 0 4rem; }
.at4 .a-row label { min-width:0; flex:1 1 8rem; font:1rem var(--nx-bars); }
.at4 .a-row label input { width:100%; }
.at4 .ins-schedule { height:11rem; }
.at4 .a-sched-strip { grid-template-columns:repeat(4,minmax(0,1fr)); gap:.35rem; }
.at4 .a-sched-strip button { font:1rem var(--nx-bars); }
.at4 .a-sched-strip svg { height:1.2rem; }
.at4 .a-page > .a-unit > .a-page { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:.45rem .7rem; }
.at4 .a-page .a-param { display:flex; flex-direction:column; align-items:stretch; gap:.1rem; }
.at4 .a-unit > .a-param + .a-param { margin-top:0; }
.at4 .a-arena { height:12rem; }

.at4 .nx-insp .f { display:grid; grid-template-columns:minmax(0,.85fr) minmax(0,1.15fr); align-items:center; gap:.25rem; }
.at4 .nx-insp .f-checkbox > * { grid-column:1/-1; }
.at4 .nx-insp .f-l { min-width:0; }
.at4 .nx-insp .sl { min-width:0; }
.at4 .nx-insp .sl .rng { min-width:1rem; }
.at4 .a-targets { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:.2rem; }
.at4 .a-targets .a-remote-target { grid-column:1/-1; }
.at4 .a-target-meta { margin-top:.3rem; color:var(--nx-parch); font:1rem/1.35 var(--nx-ui); font-size-adjust:.5; }
.at4 .a-tower-edit { display:grid; grid-template-columns:minmax(0,1.7fr) minmax(0,1fr); gap:.5rem; }
.at4 .a-tower-edit .ins-tower { height:13rem; }
.at4 .a-tower-edit .a-row { display:flex; flex-direction:column; gap:.2rem; align-items:stretch; }
.at4 .a-tower-edit .a-row label { flex:none; }
.at4 .a-tower-edit .a-row .b { min-height:1.5rem; padding:.13rem .4rem; }
.at4 .nx-insp .f { grid-template-columns:minmax(0,.65fr) minmax(0,1.35fr); }
.at4 .a-tower-edit .ins-tower { height:12rem; }
.at4 .a-preview { height:8rem; }
.at4 .a-row > .a-row-index { flex:0 0 4rem; width:4rem; }
.at4 .ins-len svg { height:6rem; }
.at4 .a-policies button { padding:.15rem .45rem; min-height:1.7rem; }
.at4 .a-arena { height:9rem; }
.at4 .ins-schedule { height:10.5rem; }
.at4 .a-methods .a-family-name { font-size:1.15rem; }
.at4 .nx-insp .a-page .a-param { display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1fr); align-items:center; gap:.25rem; }
.at4 .nx-insp .a-page .a-param-tuple { grid-column:1/-1; grid-template-columns:minmax(0,.65fr) minmax(0,1.35fr); }
.at4 .a-grid-single { grid-template-columns:minmax(0,1fr); }
.at4 .a-method-sub .f.f-checkboxgroup { grid-template-columns:minmax(0,1fr); align-items:start; gap:.2rem; }
.at4 .a-method-sub .f.f-checkboxgroup .chips { gap:.22rem; }
.at4 .a-method-sub .f.f-checkboxgroup .chips button { padding:.12rem .42rem; min-height:1.45rem; }
.at4 .nx-insp-t.a-title-toggle:focus:not(:focus-visible) { outline:none; }
@media (max-width:768px) { .at4 .st-sum { white-space:normal; } }
/* 2026-11-21 (owner's third review: labels split, the reset glyph sat on ACCUMULATE and CHECKPOINT EVERY). Each label
   column is as wide as its longest label on one line, aligned down the column through a subgrid; the reset glyph has
   its own slot after the label; inputs take what is left. */
.at4 .nx-insp .a-grid { grid-template-columns:max-content minmax(5.5rem,1fr) max-content minmax(5.5rem,1fr); column-gap:.55rem; }
.at4 .nx-insp .a-grid.a-grid-single, .at4 .nx-insp .a-model-map .a-grid { grid-template-columns:max-content minmax(5.5rem,1fr); }
.at4 .nx-insp .a-grid > .f { grid-column:span 2; grid-template-columns:subgrid; }
.at4 .nx-insp .a-grid > .f.wide { grid-column:1/-1; }
.at4 .nx-insp .a-grid > .f.wide > :not(.f-l) { grid-column:2/-1; }
.at4 .nx-insp .a-grid > .f-checkbox > *, .at4 .nx-insp .a-grid > .f:not(:has(> .f-l)) > * { grid-column:1/-1; }
.at4 .nx-insp .f-l { white-space:nowrap; gap:.3rem; }
.at4 .nx-insp .f-l .f-sp { display:none; }
.at4 .nx-insp .f-reset { display:grid; visibility:hidden; flex:none; }
.at4 .nx-insp .f.changed .f-reset { visibility:visible; }
.at4 .nx-insp .a-grid > .f > * { min-width:0; }
.at4 .nx-insp-b { container-type:inline-size; }
@container (max-width:36rem) {
  .at4 .nx-insp .a-grid { grid-template-columns:max-content minmax(5.5rem,1fr); }
}
`;
    document.head.append(s);
}
