// P9 browser replay. Start an isolated lean host (default 7877); run instruments_replay.py first.
// P9_SNAP=1 requests final images; otherwise checks DOM/geometry/interactions.
const{chromium}=require('/Users/SOON/.codex/skills/playwright-skill/node_modules/playwright');
const fs=require('fs'),assert=require('assert');
console.log('START P9 browser');
const URL=process.env.P9_URL||'http://127.0.0.1:7877';const OUT='/tmp/bistro-p9-review';fs.mkdirSync(OUT,{recursive:true});
const source='/tmp/p9-real-mlx-sft-drop-events.json';const events=JSON.parse(fs.readFileSync(source));
fs.mkdirSync('/tmp/bistro-p9-host',{recursive:true});
const spec={model:'HuggingFaceTB/SmolLM2-135M',data:'/tmp/bistro-p9-host/data.jsonl',target:'torch:cpu',method:'sft',max_length:64,lora_r:4,max_steps:6};
fs.writeFileSync(spec.data,JSON.stringify({text:'A small workshop reads a row of prose.'})+'\n');
(async()=>{const browser=await chromium.launch({headless:false,args:['--disable-gpu']});const errors=[],checks=[],audit=[];try{
 const page=await browser.newPage({viewport:{width:1440,height:900}});const cdp=await page.context().newCDPSession(page);const snap=async name=>{if(process.env.P9_SNAP!=='1')return;await page.bringToFront();const r=await cdp.send('Page.captureScreenshot',{format:'png',captureBeyondViewport:false,fromSurface:true});fs.writeFileSync(OUT+'/'+name+'.png',Buffer.from(r.data,'base64'));};page.on('pageerror',e=>errors.push(e.message));
 await page.addInitScript(s=>{localStorage.setItem('nx.atelier.spec',JSON.stringify(s));localStorage.setItem('nx.atelier.view3d',JSON.stringify({spin:false}));},spec);
 await page.route('**/api/train/jobs',r=>r.fulfill({json:{jobs:[{id:'p9-real-record',name:'P9 measured MLX SFT',state:'done',method:'sft',framework:'mlx',device:'gpu',max_steps:6}]}}));
 await page.route('**/api/train/job?*',r=>r.fulfill({json:{status:{id:'p9-real-record',name:'P9 measured MLX SFT',state:'done',method:'sft',framework:'mlx',device:'gpu'},events:new globalThis.URL(r.request().url()).searchParams.get('since')==='0'?events:[],offset:1234,spec}}));
 await page.goto(URL);await page.waitForFunction(()=>!document.querySelector('#boot'),null,{timeout:120000});await page.locator('.nx-tab[data-mod=atelier]').click();await page.waitForSelector('.at4');console.log('MOUNTED P9 ATELIER');await page.waitForTimeout(3000);await page.evaluate(()=>document.documentElement.classList.add('nx-still'));
 await page.keyboard.press('Escape');await page.mouse.move(5,5);await page.locator('[data-run-tab=runs]').click();await page.locator('.a-job button').filter({hasText:'Open'}).first().click();await page.locator('[data-run-tab=signals]').click();await page.waitForSelector('.rv-bar');
 for(const mode of ['Sample','Flow','Optimizer','Terrain','Path','Relief']) {
   await page.keyboard.press('Escape');await page.locator('.rv-bar button').filter({hasText:new RegExp('^'+mode+'$')}).click();await page.waitForTimeout(120);
   const text=await page.locator('.rv').innerText();
   if(mode==='Sample')assert(text.includes('tokens')&&await page.locator('.p9-token').count()>0);
   if(mode==='Flow')assert(text.includes('Gradient norm')&&text.includes('q_proj'));
   if(mode==='Optimizer')assert(text.includes('Update / weight')&&text.includes('Descent alignment'));
   if(mode==='Terrain')assert(text.includes('25 extra forwards')&&text.includes('Measured NLL'));
   await page.mouse.move(5,5);await page.keyboard.press('Escape');await snap(mode.toLowerCase());
   const r=await page.evaluate(()=>{const n=document.querySelector('.a-run-body'),r=n.getBoundingClientRect();return {bodyOverflow:document.documentElement.scrollHeight>innerHeight+2,overflow:n.scrollHeight>n.clientHeight+2,nodes:[...n.querySelectorAll('.rv-bar,.rv-stage,.rv-note,.p9')].filter(n=>n.getClientRects().length).map(n=>({cls:n.className,right:n.getBoundingClientRect().right-r.right,bottom:n.getBoundingClientRect().bottom-r.bottom}))};});
   assert(!r.bodyOverflow,mode+' page scroll');assert(!r.overflow,mode+' panel overflow');assert(r.nodes.every(n=>n.right<2&&n.bottom<2),mode+' clips '+JSON.stringify(r));audit.push({mode,...r});checks.push(mode+' real event rendering');
 }
 await page.locator('[data-run-tab=memory]').click();await page.waitForTimeout(100);assert((await page.locator('.a-run-body').innerText()).includes('Budget strata against measured use'));await snap('memory');checks.push('memory run-spec stack with measured overlays');
 // Direct numerical module checks: bounded extrema and no invented gradient proxy.
 const modules=await page.evaluate(async()=>{const c=await import('/web/js/atelier/run_charts.js'),r=await import('/web/js/runviews.js');const points=Array.from({length:100000},(_,i)=>[i,i===12345?1e6:i%10]);const d=c.decimate(points);return {count:d.length,spike:d.some(p=>p[1]===1e6),proxy:r.rowsOf([{step:1,lr:.1,loss:2},{step:2,lr:.1,loss:1}]).some(r=>'moved'in r)};});assert(modules.count<=240&&modules.spike&&!modules.proxy);checks.push('100k points bounded; extrema retained; no missing-gradient proxy');

 // New controls use the same request route, without launching work in this browser replay.
 const requests=[];await page.route('**/api/train/instruments',async r=>{requests.push(r.request().postDataJSON());await r.fulfill({json:{queued:'browser-only-request',forwards:25,token_cap:256}});});
 await page.keyboard.press('Escape');await page.locator('[data-run-tab=signals]').click();
 await page.locator('.rv-bar button').filter({hasText:/^Sample$/}).click();
 await page.getByLabel('Read every',{exact:true}).fill('2');await page.getByLabel('Token cap',{exact:true}).fill('16');await page.keyboard.press('Escape');await page.locator('.p9 button').filter({hasText:'Apply reading'}).click();await page.waitForTimeout(80);
 assert.equal(requests.at(-1).sample_every,2);assert.equal(requests.at(-1).token_cap,16);
 await page.keyboard.press('Escape');await page.locator('.rv-bar button').filter({hasText:/^Terrain$/}).click();await page.keyboard.press('Escape');await page.locator('.p9 button').filter({hasText:'Measure terrain'}).click();await page.waitForTimeout(80);
 assert.equal(requests.at(-1).id,events.find(e=>e.instruments).instruments.job);assert.equal(requests.at(-1).op,'terrain');assert.equal(requests.at(-1).grid,5);checks.push('sample cadence/token cap and terrain request payloads (intercepted)');
 await page.keyboard.press('Escape');const flow=page.locator('.rv-bar button').filter({hasText:/^Flow$/});await flow.click();await page.mouse.move(5,5);await flow.hover();await page.waitForTimeout(600);
 assert((await page.locator('#tip').innerText()).includes('L2 norm'));assert(await page.locator('#tip .katex-display').count()>0);assert.equal(await page.locator('#tip .katex-error').count(),0);checks.push('detailed hover note with display mathematics');
 await page.keyboard.press('Escape');assert.equal(await page.locator('.p9-flow-light').evaluate(n=>getComputedStyle(n).animationName),'none');checks.push('Still mode pauses flow motion');
 await page.mouse.move(5,5);
 const held=await page.evaluate(async events=>{const {runCharts}=await import('/web/js/atelier/run_charts.js');const n=document.createElement('div');Object.assign(n.style,{position:'fixed',left:'-10000px',height:'100px',width:'400px',overflow:'auto'});document.body.append(n);runCharts(n,events);n.scrollTop=60;const old=n.scrollTop;runCharts(n,events);const result={old,now:n.scrollTop};n.remove();return result;},events);assert(held.old>0&&held.old===held.now);checks.push('chart updates retain the reader’s scroll position');
 // Legacy missing readings remain explicit, no fake row or surface.
 await page.evaluate(async()=>{const{runView}=await import('/web/js/runviews.js');const host=document.createElement('div');host.id='p9-legacy';document.body.append(host);window.p9legacy=runView(host);window.p9legacy.update([],[]);});
 const legacy=page.locator('#p9-legacy');await legacy.locator('button').filter({hasText:/^Sample$/}).click();assert((await legacy.innerText()).includes('Waiting for a consumed'));await page.evaluate(()=>{p9legacy.dispose();document.querySelector('#p9-legacy').remove();});checks.push('legacy unavailable values remain empty');
 assert.deepEqual(errors,[]);fs.writeFileSync(OUT+'/browser.json',JSON.stringify({checks,errors,audit,source},null,2));console.log('PASS P9 browser:',checks.length,'checks; six modes; errors 0; clipping 0');
}catch(e){console.error(e);fs.writeFileSync(OUT+'/failure.json',JSON.stringify({message:e.message,errors,checks,audit},null,2));process.exitCode=1;}finally{await browser.close();}})();
