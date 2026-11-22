"""Isolated page/GPU R6 replay. Uses only its own test subtree and the cached 135M source."""
from pathlib import Path
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request

REPO = Path(__file__).resolve().parents[3]
ROOT = Path('/Volumes/soonRICO/bistro_local/_test/r6')
SETTINGS = Path('/tmp/bistro-r6-settings')
SCRIPT = Path(__file__).with_name('r6_page.cjs')
PORT = 7873


def remove_test_tree(folder):
    def missing(function, path, error):
        # ExFAT may retire an AppleDouble twin together with its data file.
        if not isinstance(error, FileNotFoundError): raise error
    if folder.exists(): shutil.rmtree(folder, onexc=missing)


def main():
    from bistro_local.train.process import _gpu_lease
    print('WAIT R6 shared GPU lease', flush=True)
    with _gpu_lease():
        print('ACQUIRED R6 shared GPU lease', flush=True)
        source = next(Path('/Users/SOON/.cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-135M/snapshots').glob('*/config.json')).parent
        ROOT.mkdir(parents=True, exist_ok=True)
        SETTINGS.mkdir(parents=True, exist_ok=True)
        base = ROOT / 'SmolLM2-135M'
        base.mkdir(exist_ok=True)
        for f in source.iterdir():
            if f.is_file() and not (base / f.name).exists(): (base / f.name).symlink_to(f.resolve())
        data = ROOT / 'data.jsonl'
        data.write_text(''.join(json.dumps({'prompt': f'Count {i}.', 'completion': f'The count is {i}.'})+'\n' for i in range(12)))
        pairs = ROOT / 'pairs.jsonl'
        pairs.write_text(''.join(json.dumps({'good': text, 'bad': bad})+'\n' for text, bad in
                         [('The cat is sleeping.', 'The cat are sleeping.'), ('She has a book.', 'She have a book.')]))
        tasks = ROOT / 'evals' / 'tasks'
        tasks.mkdir(parents=True, exist_ok=True)
        (tasks / 'r6_pair.yaml').write_text('''task: r6_pair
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
  local_file: '''+str(pairs)+'\n')
        env = dict(os.environ, PYTHONPATH=str(REPO / 'local_mlx'), BISTRO_P1_GPU_LOCK_HELD='1',
                   BISTRO_SETTINGS_DIR=str(SETTINGS), BISTRO_LOCAL_ROOT=str(ROOT), BISTRO_FAST_DIR=str(SETTINGS/'fast'),
                   BISTRO_WORK_DIR=str(ROOT/'work'), HF_HUB_CACHE='/Users/SOON/.cache/huggingface/hub',
                   PORT=str(PORT), BISTRO_OPEN_BROWSER='0', TOKENIZERS_PARALLELISM='false',
                   R6_URL=f'http://127.0.0.1:{PORT}', R6_BASE=str(base), R6_DATA=str(data))
        server = None
        log = open('/tmp/bistro-r6-server.log', 'w')
        try:
            server = subprocess.Popen([sys.executable, '-B', '-m', 'bistro_local.lean.server'], cwd=REPO, env=env,
                                      stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            for _ in range(180):
                if server.poll() is not None: raise RuntimeError(Path(log.name).read_text()[-5000:])
                try:
                    with urllib.request.urlopen(env['R6_URL']+'/api/schema', timeout=2) as response:
                        if response.status == 200: break
                except Exception: time.sleep(1)
            else: raise RuntimeError('R6 host failed to become ready')
            print('READY R6 host', flush=True)
            check = subprocess.run(['node', str(SCRIPT)], env=env, cwd=REPO, timeout=1200)
            return check.returncode
        finally:
            if server:
                if server.poll() is None:
                    key = (SETTINGS / 'page.key').read_text().strip()
                    for d in (SETTINGS / 'jobs').glob('*'):
                        if not d.is_dir(): continue
                        status = json.loads((d / 'status.json').read_text())
                        if status.get('state') in ('queued', 'start', 'running', 'stopping'):
                            try:
                                req = urllib.request.Request(env['R6_URL']+'/api/train/stop',
                                    data=json.dumps({'id': d.name}).encode(),
                                    headers={'Cookie': 'bistro_page='+key, 'Content-Type': 'application/json'})
                                urllib.request.urlopen(req, timeout=10).close()
                            except Exception as exc: print('CLEANUP R6 stop:', exc, flush=True)
                    time.sleep(5)
                try:
                    os.killpg(server.pid, signal.SIGTERM); server.wait(timeout=15)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    try: os.killpg(server.pid, signal.SIGKILL)
                    except ProcessLookupError: pass
            log.close()
            # Keep failed test outputs for diagnosis; successful page replay removes only its own files.
            if (SETTINGS / 'r6-pass').exists():
                remove_test_tree(ROOT); remove_test_tree(SETTINGS)
                print('CLEANED R6 server, test models, outputs and settings', flush=True)


if __name__ == '__main__': sys.exit(main())
