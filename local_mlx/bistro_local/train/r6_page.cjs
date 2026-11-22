const {chromium} = require('/Users/SOON/.codex/skills/playwright-skill/node_modules/playwright');
const fs = require('fs'), assert=require('assert/strict'), path=require('path');
const URL=process.env.R6_URL, BASE=process.env.R6_BASE, DATA=process.env.R6_DATA;
const EVIDENCE=path.join(__dirname,'r6-evidence'); fs.mkdirSync(EVIDENCE,{recursive:true});
const fixtureRoot=path.dirname(DATA);fs.mkdirSync(path.join(fixtureRoot,'evals/tasks'),{recursive:true});
const pairs=path.join(fixtureRoot,'pairs.jsonl');fs.writeFileSync(pairs,[{good:'The cat is sleeping.',bad:'The cat are sleeping.'},{good:'She has a book.',bad:'She have a book.'}].map(x=>JSON.stringify(x)).join('\n')+'\n');
fs.writeFileSync(path.join(fixtureRoot,'evals/tasks/r6_pair.yaml'),`task: r6_pair
metadata:
  title: R6 local grammatical pairs
output_type: multiple_choice
test_split: test
doc_to_text: ""
doc_to_choice: "{{[good, bad]}}"
doc_to_target: 0
num_fewshot: 0
metric_list:
  - {metric: acc, aggregation: mean, higher_is_better: true}
bistro:
  scorer: pair
  local_file: ${pairs}
`);
const delay=ms=>new Promise(r=>setTimeout(r,ms));
(async()=>{
 const browser=await chromium.launch({headless:false});
 const page=await browser.newPage({viewport:{width:1440,height:900}});
 const wanted=(process.env.R6_FRAMEWORKS||'mlx,torch').split(',');const errors=[], results=[];let stopSpec; page.on('pageerror',e=>errors.push(e.message));
 const call=async(p,data)=>{const r=data?await page.request.post(URL+p,{data}):await page.request.get(URL+p);const v=await r.json();if(!r.ok())throw Error(p+' '+JSON.stringify(v));return v};
 const until=async(fn,seconds=240)=>{const end=Date.now()+seconds*1000;let v;while(Date.now()<end){v=await fn();if(v)return v;await delay(500);}throw Error('Timed out waiting for R6 condition');};
 const dismissLoad=async()=>{for(const b of await page.getByRole('button',{name:/^Dismiss/i}).all()){if(await b.isVisible())await b.click();}};
 const go=async(name)=>{const ready=name==='atelier'?page.waitForResponse(r=>r.url().includes('/api/train/draft?v=-1&')&&r.request().method()==='GET',{timeout:90000}):null;await page.evaluate(async name=>(await import('/web/js/ui.js')).UI.go(name),name);if(ready){await(await ready).finished();await page.evaluate(()=>new Promise(requestAnimationFrame));}};
 try {
  await page.goto(URL);await page.waitForFunction(()=>document.querySelector('#tabs')?.textContent.includes('ATELIER'),{timeout:90000});
  await call('/api/model/register',{model:BASE,name:'R6 · SmolLM2-135M'});
  await go('atelier'); await page.locator('.at4 .nx-rail-i[data-sec="output"]').waitFor({timeout:90000});
  await until(async()=>{const t=await call('/api/train/targets');return t.local.some(x=>x.id==='mlx:gpu')&&t.local.some(x=>x.id==='torch:mps')},120);
  console.log('PASS R6 real MLX and MPS targets');
  if(wanted.length===1&&fs.existsSync(path.join(EVIDENCE,'results-partial.json'))){const old=JSON.parse(fs.readFileSync(path.join(EVIDENCE,'results-partial.json'),'utf8'));results.push(...old.results.filter(r=>!wanted.includes(r.framework)));}
  for(const fw of wanted){
   const spec={method:'sft',model:BASE,data:DATA,target:fw==='mlx'?'mlx:gpu':'torch:mps',adapter:fw==='mlx'?'qlora8':'lora',
    name:'r6-'+fw+'-'+Date.now(),max_steps:2,batch_size:1,grad_accum:1,max_length:64,lora_r:4,lora_alpha:8,
    target_modules:['self_attn.q_proj','self_attn.v_proj'],layers:{start:28,end:30},learning_rate:1e-4,
    optimizer:'adamw',optimizer_params:{},precision:'bfloat16',eval:'holdout',eval_fraction:.2,eval_every:1,
    save_every:1,log_every:1,keep_optimizer:true,shuffle:false,responses_only:false,merge_when_done:true,merged_precision:'trained',push:false};
   stopSpec=spec;const hadSubject=await page.evaluate(async()=>(await import('/web/js/rx.js')).topic('runtime').value?.status==='loaded');
   await page.evaluate(async spec=>{const {api}=await import('/web/js/core.js');await api('/api/train/draft',{set:spec,by:'R6 replay'});},spec);
   await until(async()=>await page.evaluate(async name=>(await import('/web/js/atelier.js')).spec().name===name,spec.name),30);
   await dismissLoad();await page.locator('.at4 .nx-rail-i[data-sec="output"]').click();
   await page.screenshot({path:path.join(EVIDENCE,fw+'-output.png')});
   await page.locator('.at4 .a-subtab').filter({hasText:/^Publish$/i}).click();
   await page.locator('[data-field="push"] input[type="checkbox"]').check();
   const uploadChoice=page.locator('[data-field="upload_mode"] .nx-combo-btn');
   if(!(await uploadChoice.innerText()).includes('Adapter and merged model')){await uploadChoice.click();await page.getByRole('option',{name:'Adapter and merged model',exact:true}).click();}
   assert(await page.locator('[data-field="merged_repo"]').isVisible());
   assert(await page.locator('[data-field="hub_repo"]').isVisible());
   await page.screenshot({path:path.join(EVIDENCE,fw+'-publish.png')});
   await page.locator('[data-field="push"] input[type="checkbox"]').uncheck();
   await page.locator('.at4 .a-subtab').filter({hasText:/^Save$/i}).click();

   const train=page.locator('.a-run-actions button').filter({hasText:/^Train$/i});
   await train.waitFor({timeout:60000});await until(()=>train.isEnabled(),60);
   await train.click();
   await page.getByRole('button',{name:'Confirm and continue',exact:true}).waitFor({timeout:20000});
   await page.screenshot({path:path.join(EVIDENCE,fw+'-space.png')});
   await page.getByRole('button',{name:'Confirm and continue',exact:true}).click();
   const job=await until(async()=>{const j=(await call('/api/train/jobs')).jobs.find(j=>j.name===spec.name);return j},30);
   console.log('START R6',fw,job.id);
   const final=await until(async()=>{const j=await call('/api/train/job?id='+job.id);if(j.status.state==='error')throw Error(JSON.stringify(j));return j.status.host_finished?j:null},420);
   fs.writeFileSync(path.join('/tmp','r6-'+fw+'-job.json'),JSON.stringify(final,null,2));
   assert.equal(final.status.state,'done');if(hadSubject)assert.equal(final.status.subject_restored,true,JSON.stringify(final.status));assert.equal(final.finish.state,'ready',JSON.stringify(final.finish));
   assert.equal(final.finish.precision,fw==='mlx'?'q8':'bfloat16'); assert(final.status.registered_merged);
   assert(final.events.some(e=>e.kind==='preflight'));
   const metrics=final.events.filter(e=>e.kind==='metric'&&Number.isFinite(e.loss));assert(metrics.length>=2);
   const config=JSON.parse(fs.readFileSync(path.join(final.finish.path,'config.json'),'utf8'));
   if(fw==='mlx')assert.equal((config.quantization||config.quantization_config).bits,8);
   else {const file=fs.readdirSync(final.finish.path).find(n=>/^model.*safetensors$/.test(n));const fd=fs.openSync(path.join(final.finish.path,file),'r');const len=Buffer.alloc(8);fs.readSync(fd,len,0,8,0);const bytes=Buffer.alloc(Number(len.readBigUInt64LE()));fs.readSync(fd,bytes,0,bytes.length,8);fs.closeSync(fd);const header=JSON.parse(bytes);const floating=Object.entries(header).filter(([k,v])=>k!=='__metadata__'&&/^F|BF/.test(v.dtype));assert(floating.length);assert(floating.every(([k,v])=>v.dtype==='BF16'));}

   await until(async()=>await page.locator('[data-r6-finish] button').filter({hasText:'Chat with it'}).isEnabled(),30);
   await dismissLoad();await page.screenshot({path:path.join(EVIDENCE,fw+'-finished.png')});
   console.log('PASS R6',fw,'finish, best checkpoint, trained precision and library registration',final.finish.precision);
   const loadResponse=page.waitForResponse(r=>r.url().endsWith('/api/train/finish_run')&&r.request().method()==='POST',{timeout:180000});
   await page.locator('[data-r6-finish] button').filter({hasText:'Chat with it'}).click();
   const loaded=await loadResponse;const body=await loaded.json();assert(loaded.ok(),JSON.stringify(body));
   assert.equal(body.runtime.status,'loaded');
   await page.locator('.comp-ta').waitFor({timeout:20000});await dismissLoad();
   await page.evaluate(async()=>{const {S,set}=await import('/web/js/core.js');for(const [id,c]of Object.entries(S.comps)){if(c.p?.label==='Max New Tokens')set(+id,16,{user:true});}});
   await page.locator('.comp-ta').fill('A brief greeting: Hello');
   await page.locator('button').filter({hasText:/^Send ▶$/}).click();
   await until(async()=>await page.locator('.msg.assistant .msg-body').last().textContent().catch(()=>''),120);
   await until(async()=>await page.evaluate(async()=>!(await import('/web/js/core.js')).isRunning(d=>d.n==='on_chat_generate'||d.n==='on_user_submit')),120);
   const chat=await page.locator('.msg.assistant .msg-body').last().textContent();assert(chat.trim());
   await page.screenshot({path:path.join(EVIDENCE,fw+'-chat.png')});
   console.log('PASS R6',fw,'merged model chat',chat.slice(0,80));
   await go('atelier');await page.locator('[data-r6-finish] button').filter({hasText:'Compare with the base'}).click();
   await page.getByLabel('Comparison task',{exact:true}).selectOption('r6_pair');
   await page.getByLabel('Comparison rows',{exact:true}).fill('2');
   const compareResponse=page.waitForResponse(r=>r.url().endsWith('/api/train/finish_run')&&r.request().method()==='POST',{timeout:60000});
   await page.getByRole('button',{name:'Run comparison',exact:true}).click();
   const compared=await compareResponse;const pair=await compared.json();assert(compared.ok(),JSON.stringify(pair));assert.equal(pair.jobs.length,2);
   for(const id of pair.jobs){await until(async()=>{const j=await call('/api/train/job?id='+id);if(j.status.state==='error')throw Error(JSON.stringify(j));return j.status.host_finished},240);}
   await page.locator('.nx-mod[data-mod="salon"] .nx-rail-i[data-sec="compare"]').click();
   for(const label of ['base','merged'])await page.locator('.sl-pick').filter({hasText:spec.name+' · '+label}).locator('input').check();
   await until(async()=>await page.locator('.sl-cr:not(.head)').count()>0,30);
   const comparison=await call('/api/evals/compare',{ids:pair.jobs});assert.equal(comparison.runs.length,2);assert.equal(comparison.rows[0].task,'r6_pair');assert(Object.values(comparison.rows[0].metrics.acc).every(c=>c.n===2&&Number.isFinite(c.value)));
   await dismissLoad();await page.screenshot({path:path.join(EVIDENCE,fw+'-salon.png')});
   console.log('PASS R6',fw,'real SALON base/merged comparison',JSON.stringify(comparison.rows[0].metrics));
   results.push({framework:fw,status:final.status,finish:final.finish,chat,comparison,checkpoint:final.events.find(e=>e.kind==='selected_checkpoint')});
   fs.writeFileSync(path.join(EVIDENCE,'results-partial.json'),JSON.stringify({results,errors},null,2));
   await go('atelier');
  }
  const stopRun={...stopSpec,name:'r6-stopped-'+Date.now(),max_steps:60,eval:'none',save_every:0};
  await page.evaluate(async spec=>(await import('/web/js/core.js')).api('/api/train/draft',{set:spec,by:'R6 STOP replay'}),stopRun);
  await until(async()=>await page.evaluate(async name=>(await import('/web/js/atelier.js')).spec().name===name,stopRun.name),30);
  await dismissLoad();await page.locator('.a-run-actions button').filter({hasText:/^Train$/i}).click();
  await page.getByRole('button',{name:'Confirm and continue',exact:true}).click();
  const stopping=await until(async()=>(await call('/api/train/jobs')).jobs.find(j=>j.name===stopRun.name),30);
  await until(async()=>{const j=await call('/api/train/job?id='+stopping.id);if(j.status.state==='error')throw Error(JSON.stringify(j));return j.events.some(e=>e.kind==='metric'&&e.step>0)},180);
  await dismissLoad();await page.locator('.a-run-actions button').filter({hasText:/^Stop$/i}).click();
  const stopped=await until(async()=>{const j=await call('/api/train/job?id='+stopping.id);return j.status.host_finished?j:null},60);
  assert.equal(stopped.status.state,'stopped');assert(!stopped.events.some(e=>e.kind==='artifact'&&e.role==='merged'));
  assert(!stopped.finish.state);assert.equal(stopped.status.subject_restored,true,JSON.stringify(stopped.status));console.log('PASS R6 real STOP keeps checkpoint and skips auto-merge');
  assert.deepEqual(errors,[]);
  fs.writeFileSync(path.join(EVIDENCE,'results.json'),JSON.stringify({results,stopped:stopped.status,errors},null,2));
  fs.writeFileSync('/tmp/bistro-r6-settings/r6-pass','ok');
  console.log('PASS R6 page battery: MLX q8 + MPS BF16 finish → merge → chat → SALON comparison');
 } catch(e){await page.screenshot({path:'/tmp/r6-failure.png'}).catch(()=>{});console.error('PAGE TEXT',await page.locator('body').innerText().catch(()=>''));throw e;}
 finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1});
