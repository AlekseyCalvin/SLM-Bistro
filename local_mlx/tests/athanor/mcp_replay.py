import asyncio,json,os,subprocess,sys,time
from pathlib import Path
from mcp import ClientSession,StdioServerParameters
from mcp.client.stdio import stdio_client
from bistro_local import ops

async def main():
    # This config belongs only to the replay's private settings. No provider is connected.
    ops.set_config({'level':'operate','folders':[{'path':os.environ['R9BE_BASE'],'write':False},{'path':str(Path(os.environ['R9BE_ROOT'])/'models'),'write':True}]})
    entry=ops.mcp_entry();params=StdioServerParameters(command=entry['command'],args=entry['args'],env={**os.environ,**entry['env']})
    async with stdio_client(params) as (reader,writer):
        async with ClientSession(reader,writer) as client:
            await client.initialize()
            async def run(code):
                r=await client.call_tool('bistro_run',{'code':code});v=json.loads(r.content[0].text)
                assert v['ok'],v;return v['result']
            cat=await run('import bistro; bistro.athanor_catalog()');assert len(cat['methods'])==20
            m=await run('import bistro; bistro.athanor_map("/work")')
            assert len(m['tensors'])>0
            ck=await run('import bistro; bistro.athanor_check("/work","layers.0 scale 0.99")');assert ck['ok']
            plan=await run('import bistro; bistro.athanor_plan({"method":"linear","models":[{"model":"/work","parameters":{"weight":1}}]})');assert plan['ok'],plan
            job=await run('import bistro; bistro.athanor_start({"kind":"edit","name":"r9be-mcp","base":"/work","program":"layers.0.attn.o_proj scale .999"})')
            for _ in range(120):
                result=await run(f'import bistro; bistro.athanor_job({job["job"]!r})')
                if not result['running']:break
                await asyncio.sleep(.25)
            assert result['state']=='done',result
            history=await run('import bistro; bistro.athanor_history()');assert any(x['job']==job['job'] for x in history['jobs'])
            await run(f'import bistro; bistro.athanor_stop({job["job"]!r})')
            denied=await client.call_tool('bistro_run',{'code':'import bistro; bistro.athanor_start({"kind":"agent","name":"no-paid","base":"/work"})'})
            assert not json.loads(denied.content[0].text)['ok']
            receipt={'tools':[x.name for x in (await client.list_tools()).tools],'mapped_tensors':len(m['tensors']),
                     'check':ck['ok'],'plan':plan['ok'],'job':job['job'],'state':result['state'],'agent_spend_denied':True}
            Path(os.environ['R9BE_EVIDENCE'],'mcp.json').write_text(json.dumps(receipt,indent=2))
    command=[sys.executable,'-B','-m','bistro_local.ops','run','-c','import bistro; bistro.athanor_history()']
    p=subprocess.run(command,capture_output=True,text=True);assert p.returncode==0,p.stderr
    print('PASS R9be real MCP: eight named ops, edit lifecycle, MergeKit plan, paid-loop denial; CLI history',flush=True)

asyncio.run(main())
