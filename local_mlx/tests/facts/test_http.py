"""P2 endpoints served by the real lean HTTP router, on an isolated loopback port."""
import asyncio
import json
import sys
import unittest
from pathlib import Path
import tempfile
from unittest.mock import patch

from test_facts import ROOT,checkpoint,tokenizer
from bistro_local import paths
from bistro_local.train import api

class Http(unittest.TestCase):
    def test_actual_routes(self):
        from bistro_local.lean import server as S
        S.STATE['ready']=True
        ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            p=Path(tmp);m=checkpoint(p/'m');tokenizer().save_pretrained(m)
            data=p/'train.jsonl';data.write_text(json.dumps({'messages':[{'role':'user','content':'hello'},{'role':'assistant','content':'answer'}]})+'\n')
            async def run():
                server=await asyncio.start_server(S.handle,'127.0.0.1',7878)
                async def request(method,url,body=None):
                    r,w=await asyncio.open_connection('127.0.0.1',7878)
                    raw=json.dumps(body or {}).encode()
                    header=f'{method} {url} HTTP/1.1\r\nHost: localhost:7878\r\nContent-Length: {len(raw)}\r\nConnection: close\r\n\r\n'.encode()
                    w.write(header+raw);await w.drain();got=await r.read();w.close();await w.wait_closed()
                    h,_,b=got.partition(b'\r\n\r\n')
                    self.assertEqual(int(h.split()[1]),200,b.decode()[:1000])
                    return json.loads(b)
                try:
                    f=await request('POST','/api/model/components',{'model':str(m)})
                    self.assertEqual(f['layers'],2)
                    b=await request('POST','/api/train/budget',{'spec':{'model':str(m),'framework':'mlx'}})
                    self.assertIn('parts',b);self.assertEqual(b['unit'],'GiB')
                    splits=await request('POST','/api/train/splits',{'dataset':str(data)})
                    self.assertEqual(splits['subsets'][0]['splits'][0]['rows'],1)
                    lens=await request('POST','/api/train/lengths',{'dataset':str(data),'model':str(m),'method':'sft','fw':'mlx'})
                    self.assertEqual(lens['n'],1);self.assertGreater(lens['tokens']['max'],0)
                    op=await request('GET','/api/train/optimizers?fw=mlx')
                    self.assertEqual(len(op),10)
                    sched=await request('POST','/api/train/schedule',{'fw':'mlx','steps':17,'warmup':.1,'learning_rate':.0002})
                    self.assertEqual(sched['framework'],'mlx');self.assertEqual(sched['steps'],17)
                finally:
                    server.close();await server.wait_closed()
            asyncio.run(run())
        print('PASS six P2 HTTP routes through lean.server on 7878',flush=True)

if __name__=='__main__':unittest.main(verbosity=2)
