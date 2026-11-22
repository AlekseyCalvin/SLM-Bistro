"""200 real-header budget calls; no framework/model load, isolated scratch only."""
from pathlib import Path
import json
import os
import shutil
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=Path('/Volumes/soonRICO/bistro_local/_test/p2-latency')
os.environ.update(BISTRO_LOCAL_ROOT=str(ROOT),BISTRO_SETTINGS_DIR=str(ROOT/'settings'))
from bistro_local.train import api
from bistro_local import model_facts as MF


def main():
    receipt=json.loads((HERE/'real_results.json').read_text())
    model='HuggingFaceTB/SmolLM2-135M'
    MF._CACHE[(model,None)]=(time.monotonic(),receipt['model_facts'])
    times=[]
    try:
        for i in range(200):
            t=time.perf_counter()
            api.budget({}, {'spec':{'model':model,'framework':'mlx','batch_size':i%8+1,'max_length':64+i%5*64}})
            times.append((time.perf_counter()-t)*1000)
        assert max(times)<150,max(times)
        assert not any(n in sys.modules for n in ('torch','mlx.core','transformers','trl'))
        result={'n':len(times),'min_ms':min(times),'mean_ms':sum(times)/len(times),'max_ms':max(times),
                'basis':'cached real SmolLM2-135M headers; actual api.budget; physical host-memory snapshot; 200 dial changes'}
        (HERE/'latency_results.json').write_text(json.dumps(result,indent=2)+'\n')
        print('PASS cached budget latency',json.dumps(result),flush=True)
    finally:
        def error(fn,path,exc):
            if not isinstance(exc,FileNotFoundError):raise exc
        shutil.rmtree(ROOT,onexc=error)

if __name__=='__main__':main()
