"""Replay the P1 proof battery, then remove only P1's isolated test tree."""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import shutil
import subprocess
import sys
from p1_matrix import lock

ROOT = Path(__file__).resolve().parents[3]
checks = [('p1_blockers.py', []), ('p1_matrix.py', ['--keep']), ('p1_extended.py', ['--keep']),
          ('p1_recovery.py', []), ('p1_host.py', [])]
results=[]
for name, args in checks:
    p=subprocess.run([sys.executable, '-B', str(Path(__file__).with_name(name)), *args], cwd=ROOT)
    results.append({'check':name,'exit_code':p.returncode})
    if p.returncode:
        print('FAIL P1 final battery:',name,flush=True)
        sys.exit(p.returncode)
paths=[*ROOT.glob('local_mlx/bistro_local/train/*.py'),ROOT/'local_mlx/bistro_local/headroom.py',ROOT/'bistro/trainer.py',ROOT/'bistro/optimizers.py']
receipt={'checks':results, 'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
         'versions':{p:importlib.metadata.version(p) for p in ('torch','mlx','mlx-lm','mlx-lm-lora','trl','peft','optimum-quanto')}}
Path(__file__).with_name('p1_final_results.json').write_text(json.dumps(receipt,indent=2))
lease=lock()
def missing_ok(fn, path, error):
    if not isinstance(error, FileNotFoundError):
        raise error
try:
    shutil.rmtree('/Volumes/soonRICO/bistro_local/_test/p1-training', onexc=missing_ok)
finally:
    lease.rmdir()
print('PASS P1 final battery; removed P1 test downloads and outputs',flush=True)
