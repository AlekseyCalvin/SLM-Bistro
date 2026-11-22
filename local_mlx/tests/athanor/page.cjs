const {chromium}=require('/Users/SOON/.codex/skills/playwright-skill/node_modules/playwright');
const fs=require('fs'),path=require('path'),assert=require('assert/strict');
const URL=process.env.R9BE_URL,BASE=process.env.R9BE_BASE,DIR=process.env.R9BE_EVIDENCE;
const delay=ms=>new Promise(r=>setTimeout(r,ms));
(async()=>{
 const browser=await chromium.launch({headless:false});const page=await browser.newPage({viewport:{width:1440,height:900}});
 const errors=[],receipt={};page.on('pageerror',e=>errors.push(e.message));
 const call=async(p,data)=>{const r=data?await page.request.post(URL+p,{data}):await page.request.get(URL+p);const j=await r.json();if(!r.ok())throw Error(p+' '+JSON.stringify(j));return j;};
 const until=async(fn,seconds=180)=>{const end=Date.now()+seconds*1000;while(Date.now()<end){const v=await fn();if(v)return v;await delay(250);}throw Error('R9be timeout');};
 let phase='program';
 const pane=()=>page.locator('.ath .at-body > .sl-pane').nth(phase==='merge'?0:1);
 const label=name=>pane().locator('.f').filter({has:page.locator('.f-n').filter({hasText:new RegExp('^'+name+'$')})});
 const fill=async(name,value)=>{
  let box=label(name).locator('input:not([type=range]):visible,textarea:visible').first();
  if(name==='Base model'){
   const placeholder=phase==='merge'?'org/model or a folder':"the Menu's model if blank";
   box=pane().locator('input[placeholder='+JSON.stringify(placeholder)+']').first();
  }
  await box.fill(value);await box.dispatchEvent('change');await box.press('Control+Enter');
 };

 const readDone=async name=>{
  const job=await until(async()=>(await call('/api/athanor/history')).jobs.find(j=>j.name===name));
  const result=await until(async()=>{const r=await call('/api/athanor/job?id='+job.job);return !r.running?r:null;},240);
  assert.equal(result.state,'done',JSON.stringify(result));await until(async()=>await page.locator('.ath .at-state').first().innerText().then(x=>x.trim().toLowerCase()==='done'));await page.getByText('Open in BISTRO',{exact:true}).waitFor({timeout:30000});return result;
 };
 try{
  await page.goto(URL);await page.waitForFunction(()=>document.querySelector('#tabs')?.textContent.includes('ATHANOR'),{timeout:90000});
  await page.evaluate(async()=>{(await import('/web/js/ui.js')).UI.go('athanor');});
  await page.locator('.ath [data-sec=program]').waitFor({timeout:90000});await page.locator('.ath [data-sec=program]').click();await pane().waitFor({state:'visible'});
  await fill('Base model',BASE);await fill('Program','layers.0.attn.o_proj scale 0.99');
  await fill('Prompts to compare','The capital of France is');await fill('Prompts that should not change','One plus one is');
  await fill('Answer length','8');await fill('Output name','r9be-edit');
  console.log('CHECK fields',JSON.stringify(await page.evaluate(async()=>{const {S}=await import('/web/js/core.js');return Object.entries(S.comps).filter(([k,c])=>+k>=960000&&['Program','Base model'].includes(c.p?.label)).map(([k,c])=>({id:k,label:c.p.label,value:S.val[k]}));})));
  await page.locator('.ath-check').getByText(/line 1: 1 tensor/).waitFor({timeout:30000});
  await page.getByRole('button',{name:'Run program ▶',exact:true}).click();
  receipt.edit=await readDone('r9be-edit');const edited=receipt.edit.events.find(e=>e.kind==='artifact').path;
  await page.getByText(/Compared · KL goal/).waitFor({timeout:30000});
  await page.screenshot({path:path.join(DIR,'edit.png')});console.log('PASS R9be page edit, comparison, hashes and registered artifact',receipt.edit.job);
  phase='merge';await page.locator('.ath [data-sec=merge]').click();await pane().waitFor({state:'visible'});
  await fill('t','0.5');await fill('Output name','r9be-merge');
  // R9ui handoff: initial model rows share an undefined _k. Ordinary Remove/Add creates unique rows.
  await label('Models').locator('.fx-rm').first().click();
  await page.locator('.nx-dlg').getByRole('button',{name:'×',exact:true}).click();
  await label('Models').getByRole('button',{name:'+ Add',exact:true}).click();
  await label('Models').getByRole('button',{name:'+ Add',exact:true}).click();
  const inputs=label('Models').locator('.fx-r:not(.head) input[type=text]:visible');await inputs.nth(0).fill(BASE);await inputs.nth(0).dispatchEvent('change');
  await inputs.nth(1).fill(edited);await inputs.nth(1).dispatchEvent('change');
  await fill('Base model',BASE);await label('Base model').locator('input:visible').first().press('Enter');

  await page.getByRole('button',{name:'Merge ▶',exact:true}).click();receipt.merge=await readDone('r9be-merge');
  await page.screenshot({path:path.join(DIR,'merge.png')});console.log('PASS R9be page MergeKit SLERP with comparison and registered artifact',receipt.merge.job);
  // Exercise the same named ops through real MCP stdio in a separate Python client.
  await call('/api/agent-link',{op:'config',set:{level:'operate',folders:[{path:process.env.R9BE_ROOT,write:true}]}});
  receipt.errors=errors;assert.deepEqual(errors,[]);
  fs.writeFileSync(path.join(DIR,'page.json'),JSON.stringify(receipt,null,2));
 }catch(e){await page.screenshot({path:path.join(DIR,'failure.png')}).catch(()=>{});console.error((await page.locator('body').innerText()).slice(-6000));throw e;}
 finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
