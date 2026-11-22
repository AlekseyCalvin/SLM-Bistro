"""Real page edit + MergeKit merge; cached inputs only. Holds the Ground-rule-5 lease."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
ROOT=Path('/Volumes/soonRICO/bistro_local/_test/r9be')
SETTINGS=Path('/tmp/bistro-r9be-settings')
PORT=int(os.environ.get('R9BE_PORT','7873'))

def remove(p):
    def missing(fn,path,exc):
        if not isinstance(exc,FileNotFoundError):raise exc
    if p.exists():shutil.rmtree(p,onexc=missing)

def main():
    from bistro_local.train.process import _gpu_lease
    print('WAIT R9be shared GPU lease',flush=True)
    with _gpu_lease() as owned_inode:
        print('ACQUIRED R9be shared GPU lease',flush=True)
        with socket.socket() as s:s.bind(('127.0.0.1',PORT))
        if ROOT.exists() or SETTINGS.exists():raise RuntimeError('Inspect existing R9be scratch before replay')
        ROOT.mkdir(parents=True);SETTINGS.mkdir()
        cache=Path('/Users/SOON/.cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-135M/snapshots')
        source=next(cache.glob('*/model.safetensors')).parent
        def hashes():
            return {f.name:hashlib.file_digest(f.open('rb'),'sha256').hexdigest() for f in source.iterdir() if f.is_file()}
        before=hashes();base=ROOT/'base';base.mkdir()
        for f in source.iterdir():
            if f.is_file():(base/f.name).symlink_to(f.resolve())
        env={**os.environ,'PYTHONPATH':str(REPO/'local_mlx'),'BISTRO_SETTINGS_DIR':str(SETTINGS),
             'BISTRO_LOCAL_ROOT':str(ROOT),'BISTRO_FAST_DIR':str(SETTINGS/'fast'),'BISTRO_WORK_DIR':str(ROOT/'work'),
             'BISTRO_P1_GPU_LOCK_HELD':'1','BISTRO_ATHANOR_DEVICE':'mps','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1',
             'PORT':str(PORT),'BISTRO_OPEN_BROWSER':'0','TOKENIZERS_PARALLELISM':'false','R9BE_URL':f'http://127.0.0.1:{PORT}',
             'R9BE_BASE':str(base),'R9BE_ROOT':str(ROOT),'R9BE_EVIDENCE':str(HERE)}
        host=None
        try:
            with (HERE/'server.log').open('w') as log:
                host=subprocess.Popen([sys.executable,'-B',str(HERE/'launch.py')],cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                for _ in range(150):
                    if host.poll() is not None:raise RuntimeError((HERE/'server.log').read_text()[-4000:])
                    try:
                        with urllib.request.urlopen(env['R9BE_URL']+'/api/schema',timeout=2) as r:
                            if r.status==200:break
                    except Exception:time.sleep(.5)
                else:raise RuntimeError('Page did not start')
                # The skill's runner receives a temporary script; receipts remain in this owned test folder.
                script=Path('/tmp/playwright-test-r9be.cjs');script.write_text((HERE/'page.cjs').read_text())
                subprocess.run(['node',str(script)],cwd=REPO,env=env,check=True,timeout=600)
                subprocess.run([sys.executable,'-B',str(HERE/'verify_artifacts.py')],cwd=REPO,env=env,check=True,timeout=300)
                subprocess.run([sys.executable,'-B',str(HERE/'mcp_replay.py')],cwd=REPO,env=env,check=True,timeout=150)
            assert hashes()==before,'Cached source changed'
            (HERE/'source.json').write_text(json.dumps({'model':str(source),'sha256':before,'unchanged':True},indent=2))
            print('PASS R9be cached source hashes unchanged',flush=True)
        finally:
            if host:
                host.terminate()
                try:host.wait(timeout=12)
                except subprocess.TimeoutExpired:os.killpg(host.pid,signal.SIGKILL);host.wait()
            # Own children only; a browser failure can leave one job active.
            import psutil
            for d in (ROOT/'work/athanor').glob('*/pid'):
                try:
                    birth=float(d.with_name('birth').read_text());p=psutil.Process(int(d.read_text()))
                    if p.create_time()==birth:
                        p.terminate()
                        try:p.wait(timeout=4)
                        except psutil.TimeoutExpired:p.kill();p.wait(timeout=3)
                except (OSError,psutil.Error):pass
            remove(ROOT);remove(SETTINGS)
            print('CLEANED R9be host, model jobs and scratch state',flush=True)
    assert not Path('/tmp/bistro-gpu.lock').exists() or Path('/tmp/bistro-gpu.lock').stat().st_ino != owned_inode
    with socket.socket() as s:assert s.connect_ex(('127.0.0.1',PORT))!=0
    print('PASS R9be page/GPU replay; port closed and shared lease released',flush=True)

if __name__=='__main__':main()
