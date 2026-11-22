const {chromium}=require('/Users/SOON/.codex/skills/playwright-skill/node_modules/playwright');
const fs=require('fs'), path=require('path'), assert=require('assert/strict');
const URL=process.env.R12_URL, BASE=process.env.R12_BASE, DATA=process.env.R12_DATA;
const HOLDOUT=!!process.env.R12_HOLDOUT;
const RECEIPT=process.env.R12_RECEIPT||(process.env.R12_DIAGNOSE?'charge_calibration.json':HOLDOUT?'holdout.json':'real.json');
const delay=ms=>new Promise(r=>setTimeout(r,ms));
(async()=>{
 const browser=await chromium.launch({headless:false});
 const page=await browser.newPage({viewport:{width:1440,height:900}});
 const errors=[], results=[]; page.on('pageerror',e=>errors.push(e.message));
 const call=async(p,data)=>{const r=data?await page.request.post(URL+p,{data}):await page.request.get(URL+p);const v=await r.json();if(!r.ok())throw Error(p+' '+JSON.stringify(v));return v;};
 const until=async(fn,seconds=180)=>{const end=Date.now()+seconds*1000;while(Date.now()<end){const v=await fn();if(v)return v;await delay(500);}throw Error('R12 timed out');};
 const dismissLoad=async()=>{const b=page.getByRole('button',{name:'Dismiss load progress',exact:true});if(await b.isVisible().catch(()=>false))await b.click();};
 try{
  await page.goto(URL);await page.waitForFunction(()=>document.querySelector('#tabs')?.textContent.includes('ATELIER'),{timeout:90000});
  await call('/api/model/register',{model:BASE,name:'R12 SmolLM2-135M'});
  await page.evaluate(async()=>{await (await import('/web/js/ui.js')).UI.go('atelier');});
  await page.locator('.at4 .nx-rail-i[data-sec="output"]').waitFor({timeout:90000});
  await until(async()=>{const t=await call('/api/train/targets');return t.local.some(x=>x.id==='mlx:gpu')&&t.local.some(x=>x.id==='torch:mps');});
  const cases=process.env.R12_QUICK ? [['mlx','qlora4'],['torch','qlora4']] : [['mlx','lora'],['mlx','qlora4'],['mlx','qlora8'],['torch','lora'],['torch','qlora4'],['torch','qlora8']];
  for(const [fw,adapter] of cases){
   console.log('CASE R12',fw,adapter);await dismissLoad();
   const spec={method:'sft',model:BASE,data:DATA,target:fw==='mlx'?'mlx:gpu':'torch:mps',adapter,
    name:`r12-${fw}-${adapter}-${Date.now()}`,max_steps:3,batch_size:1,grad_accum:1,max_length:HOLDOUT?128:64,
    lora_r:HOLDOUT?8:4,lora_alpha:HOLDOUT?16:8,lora_dropout:0,target_modules:['self_attn.q_proj','self_attn.v_proj'],
    layers:{start:28,end:30},learning_rate:1e-4,optimizer:'adamw',optimizer_params:{},precision:'bfloat16',
    eval:'none',save_every:0,log_every:1,keep_optimizer:true,shuffle:false,responses_only:false,
    merge_when_done:false,push:false,instrument_every:1000};
   await call('/api/train/draft',{set:spec,by:'R12 replay'});
   await until(async()=>await page.evaluate(async name=>(await import('/web/js/atelier.js')).spec().name===name,spec.name),30);
   await until(async()=>{const t=await page.locator('.at4 .st-sum').innerText();return /GiB run/.test(t);},60);
   const pageSpec=await page.evaluate(async()=>(await import('/web/js/atelier.js')).spec());
   const before=await call('/api/train/budget',{spec:pageSpec});
   await until(async()=>await page.locator('.at4 .st-sum').innerText().then(t=>t.includes(before.peak_gb.toFixed(2))),30);
   const visible=await page.locator('.at4 .st-sum').innerText();
   assert(visible.includes(before.peak_gb.toFixed(2)),JSON.stringify({visible,before}));
   await dismissLoad();
   await page.getByRole('button',{name:'Memory breakdown',exact:true}).click();
   await page.locator('.nx-pop2').getByText('Weights as loaded',{exact:true}).waitFor({state:'visible'});
   await delay(250); // Capture the finished CSS fade, not its transparent first frame.
   const popover=await page.locator('.nx-pop2').evaluate(el=>{const r=el.getBoundingClientRect();return{x:r.x,y:r.y,w:r.width,h:r.height,scrollHeight:el.scrollHeight,clientHeight:el.clientHeight,opacity:getComputedStyle(el).opacity};});
   await page.screenshot({path:path.join(__dirname,`${fw}-${adapter}-budget.png`)});
   await page.keyboard.press('Escape');
   if(process.env.R12_METADATA){
    results.push({framework:fw,adapter,spec:pageSpec,budget:before,visible,popover});
    console.log('PASS R12 visible budget',fw,adapter,visible);
    continue;
   }
   await page.locator('.at4 .nx-rail-i[data-sec="output"]').click();
   const train=page.locator('.a-run-actions button').filter({hasText:/^Train$/i});
   await until(()=>train.isEnabled(),60); await train.click();
   const job=await until(async()=>(await call('/api/train/jobs')).jobs.find(j=>j.name===spec.name),30);
   console.log('START R12',fw,adapter,job.id);
   const final=await until(async()=>{const j=await call('/api/train/job?id='+job.id);if(j.status.state==='error')throw Error(JSON.stringify(j));return j.status.host_finished?j:null;},300);
   assert.equal(final.status.state,'done');
   const memory=final.events.filter(e=>e.memory).map(e=>({kind:e.kind,basis:e.basis,step:e.step,memory:e.memory,longest_tokens:e.longest_tokens}));
   assert(memory.some(e=>e.basis==='measured'));assert(final.events.filter(e=>e.kind==='metric'&&e.loss!=null).length>=3);
   const observed=Math.max(...memory.map(e=>Math.max(e.memory.rss_bytes||0,(e.memory.peak_bytes||0)+(e.memory.cache_bytes||0))));
   const charged=Math.max(...memory.map(e=>e.memory.footprint_bytes||0));
   const chargeEnvelope=Math.max(charged,...memory.map(e=>(e.memory.peak_bytes||0)+(e.memory.cache_bytes||0)));
   results.push({framework:fw,adapter,spec:pageSpec,before,visible,observed_gb:observed/2**30,charged_gb:charged/2**30,charge_envelope_gb:chargeEnvelope/2**30,memory,job:job.id,
    quantization:final.events.filter(e=>e.kind==='log'&&/quantiz|precision/i.test(e.text||''))});
   fs.writeFileSync(path.join(__dirname,RECEIPT),JSON.stringify({results,errors},null,2));
   if((HOLDOUT||process.env.R12_VALIDATE)&&!process.env.R12_DIAGNOSE){
    assert(charged>0,'Physical footprint measurement missing');
    const error=100*(before.peak_gb/(chargeEnvelope/2**30)-1);
    assert.equal(before.basis,'calibrated');assert(error>=0&&error<=15,`${fw} ${adapter} held-out error ${error}%`);
    console.log('PASS R12 held-out prediction',fw,adapter,'charge envelope',chargeEnvelope/2**30,'error_pct',error);
   }
   console.log('PASS R12',fw,adapter,'3 updates; RSS envelope',observed/2**30,'charge envelope',chargeEnvelope/2**30,'forecast',before.peak_gb);
   await dismissLoad();
  }
  if(process.env.R12_METADATA)fs.writeFileSync(path.join(__dirname,'page.json'),JSON.stringify({results,errors},null,2));
  assert.deepEqual(errors,[]);console.log('PASS R12 '+(process.env.R12_METADATA?'metadata page':'page/GPU')+' battery',results.length,'runs; page errors 0');
 }catch(e){await page.screenshot({path:path.join(__dirname,'failure.png')}).catch(()=>{});console.error((await page.locator('body').innerText().catch(()=>'')).slice(-8000));throw e;}
 finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
