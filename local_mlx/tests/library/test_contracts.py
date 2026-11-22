"""Cross-process state and HTTP contracts; imports the isolated root fixture, never real library paths."""
from __future__ import annotations
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import test_library as fixture
from test_library import TEST_ROOT, safe, L, P, R, W, paths, state, statefiles


class ContractTests(unittest.TestCase):
    setUp=fixture.LibraryTests.setUp
    api=fixture.LibraryTests.api
    download=fixture.LibraryTests.download

    def test_loader_forces_permission_promotes_and_reports_failure(self):
        seen=[]
        def original(repo,trust_remote_code=False):
            seen.append((repo,trust_remote_code));return NS(repo_id=repo,runtime='torch · CPU',model=None)
        load=L.wrap_loader(original)
        with patch('huggingface_hub.HfApi') as api,patch('huggingface_hub.snapshot_download',side_effect=self.download):
            api.return_value.repo_info.return_value=self.api()
            b=load('owner/model',trust_remote_code=False)
        self.assertTrue(seen[0][1]);self.assertEqual(b.repo_id,str(L.target('owner/model')))
        self.assertEqual(W.runtime_state()['repo'],'owner/model')
        def bad(repo):raise ValueError('unsupported architecture')
        with patch('huggingface_hub.HfApi') as api,patch('huggingface_hub.snapshot_download',side_effect=self.download):
            api.return_value.repo_info.return_value=self.api()
            with self.assertRaises(ValueError):L.wrap_loader(bad)('owner/bad')
        self.assertFalse(L.target('owner/bad').exists());self.assertIn('runtime',P.current()['error']['action'])

    def test_nested_remote_base_gets_its_own_transaction(self):
        def base(repo):return NS(repo_id=repo,runtime='torch',model=None)
        base_load=L.wrap_loader(base)
        def adapter(repo):
            self.assertTrue(Path(repo).is_dir())
            return base_load('owner/base')
        with patch('huggingface_hub.HfApi') as api,patch('huggingface_hub.snapshot_download',side_effect=self.download):
            api.return_value.repo_info.return_value=self.api()
            b=L.wrap_loader(adapter)('owner/adapter')
        self.assertTrue(L.target('owner/base').is_dir())
        self.assertTrue(L.target('owner/adapter').is_dir())
        self.assertEqual(b._library_id,'owner/adapter')

    def test_migration_detects_unreferenced_downloads(self):
        repo,_=fixture.LibraryTests.cache(self)
        (repo/'blobs').mkdir();(repo/'blobs'/'unique').write_bytes(b'not in a snapshot')
        r=L.migrate(execute=True)
        self.assertEqual(r['items'][0]['status'],'retained');self.assertTrue((repo/'blobs'/'unique').exists())

    def test_failed_legacy_download_without_snapshot_is_visible(self):
        d=paths.HUB/'models--owner--failed'/'blobs';d.mkdir(parents=True)
        (d/'download.incomplete').write_bytes(b'partial')
        rows=L.inventory()['items']
        self.assertTrue(any(x['path']==str(d.parent) for x in rows))
        self.assertEqual(L.migrate(execute=True)['items'][0]['status'],'retained')
        L.delete(str(d.parent),trash=False);self.assertFalse(d.parent.exists())

    def test_dataset_and_adapter_destinations(self):
        self.assertEqual(L.target('org/name','dataset'),paths.ROOT/'datasets'/'org'/'name')
        self.assertEqual(L.target('org/name','adapter'),paths.ROOT/'adapters'/'org'/'name')
        for invalid in ('../outside','/org/name','org/../name','org/name/extra'):
            with self.assertRaises(ValueError):L.target(invalid)

    def test_never_lease_survives_reload_then_is_cleaned(self):
        L.policy('never')
        previous=[None]
        def loader(repo):
            if previous[0] is not None:L.release(previous[0])
            self.assertTrue((Path(repo)/'model.safetensors').is_file())
            previous[0]=NS(repo_id=repo,runtime='torch',model=None)
            return previous[0]
        load=L.wrap_loader(loader)
        with patch('huggingface_hub.HfApi') as api,patch('huggingface_hub.snapshot_download',side_effect=self.download) as download:
            api.return_value.repo_info.return_value=self.api()
            first=load('owner/model');folder=Path(first._library_path)
            second=load('owner/model')
            self.assertEqual(download.call_count,1);self.assertTrue(folder.exists())
        L.release(second);self.assertFalse(folder.exists())

    def test_index_updates_from_host_and_worker_do_not_lose_entries(self):
        code="""import sys
from bistro_local import library as L
for i in range(20):
    key=sys.argv[1]+str(i)
    L._record({'id':key,'path':'/test/'+key,'kind':'model','status':'kept'})
"""
        children=[subprocess.Popen([sys.executable,'-B','-c',code,prefix],env=os.environ) for prefix in ('host','worker')]
        for child in children:self.assertEqual(child.wait(),0)
        self.assertEqual(len(L._entries()),40)

    def test_worker_pipe_reaches_host_topic_without_polling(self):
        script='''import json
from bistro_local import progress as P
P.SINK=lambda topic,value:print(json.dumps({'topic':topic,'value':value}),flush=True)
P.start('Load model',model='test/pipe')
P.stage('weights',completed=3,total=5,unit='blocks')
'''
        v=state.read(['load'])['v'];seen=[]
        t=threading.Thread(target=lambda:seen.append(state.read(['load'],v,3)));t.start()
        child=subprocess.Popen([sys.executable,'-B','-c',script],stdout=subprocess.PIPE,text=True,env=os.environ)
        for line in child.stdout:
            item=json.loads(line);P.receive(item['topic'],item['value'])
        self.assertEqual(child.wait(),0);child.stdout.close();t.join(4)
        self.assertFalse(t.is_alive());self.assertIn('load',seen[0]['topics'])
        self.assertEqual(P.current()['completed'],3);self.assertEqual(P.current()['total'],5)

    def test_http_library_registration_state_and_methods(self):
        from bistro_local.lean import server as S
        S.STATE['ready']=True
        model=safe(paths.ROOT/'models'/'org'/'small')
        async def run():
            service=await asyncio.start_server(S.handle,'127.0.0.1',7879)
            async def request(method,url,body=None):
                reader,writer=await asyncio.open_connection('127.0.0.1',7879)
                raw=json.dumps(body or {}).encode()
                head=f'{method} {url} HTTP/1.1\r\nHost: 127.0.0.1:7879\r\nCookie: nx-page={S._page_key()}\r\nContent-Length: {len(raw)}\r\nConnection: close\r\n\r\n'.encode()
                # Use the server's actual page-cookie name/value, without assumptions about it.
                cookie=S.PAGE_COOKIE.split(';')[0]
                head=head.replace(f'nx-page={S._page_key()}'.encode(),cookie.encode())
                writer.write(head+raw);await writer.drain()
                result=await reader.read();writer.close();await writer.wait_closed()
                header,_,data=result.partition(b'\r\n\r\n')
                return int(header.split()[1]),json.loads(data)
            try:
                status,listed=await request('GET','/api/library')
                self.assertEqual(status,200);self.assertIn('items',listed)
                status,registered=await request('POST','/api/model/register',{'model':str(model)})
                self.assertEqual(status,200);self.assertIn('composition',registered['facts'])
                P.start('Load model',model='org/small');P.stage('weights',completed=1,total=2,unit='blocks')
                status,topic=await request('GET','/api/state?topics=load&since=-1&wait=0')
                self.assertEqual(status,200);self.assertEqual(topic['topics']['load']['total'],2)
                status,error=await request('GET','/api/library/delete',{'path':str(model)})
                self.assertEqual(status,400);self.assertTrue(model.exists())
            finally:
                service.close();await service.wait_closed()
        asyncio.run(run())
        self.assertFalse(any(x in sys.modules for x in ('torch','transformers','mlx.core','scipy','trl')))


if __name__=='__main__':unittest.main(verbosity=2)
