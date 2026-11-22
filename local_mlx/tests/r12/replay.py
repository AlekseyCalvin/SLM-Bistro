"""R12 real page/memory replay. Run with Metal access; leases the GPU itself.

Only _test/r12 and /tmp/bistro-r12-settings are temporary. Existing model files
are linked read-only. Receipts stay here; every process is stopped in finally.
"""
from pathlib import Path
from contextlib import nullcontext
import json
import hashlib
import importlib.metadata
import platform
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ROOT = Path('/Volumes/soonRICO/bistro_local/_test/r12')
SETTINGS = Path('/tmp/bistro-r12-settings')
PORT = int(os.environ.get('R12_PORT', '7879'))


def remove_scratch(p):
    # exFAT may remove an AppleDouble twin together with its data file.
    def missing_ok(fn, path, exc):
        if not isinstance(exc, FileNotFoundError): raise exc
    shutil.rmtree(p, onexc=missing_ok)


def main():
    from bistro_local.train.process import _gpu_lease
    metadata = '--metadata' in sys.argv
    print('R12 metadata-only check' if metadata else 'WAIT R12 GPU lease', flush=True)
    with nullcontext() if metadata else _gpu_lease():
        if not metadata: print('ACQUIRED R12 GPU lease', flush=True)
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(('127.0.0.1', PORT))
        if ROOT.exists() or SETTINGS.exists():
            raise RuntimeError('Inspect existing R12 scratch before replaying.')
        ROOT.mkdir(parents=True)
        SETTINGS.mkdir(parents=True)
        source = next(Path('/Users/SOON/.cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-135M/snapshots').glob('*/config.json')).parent
        def source_hashes():
            hashes = {}
            for f in source.iterdir():
                if f.is_file() and f.suffix in ('.json', '.safetensors'):
                    with f.open('rb') as stream: hashes[f.name] = hashlib.file_digest(stream, 'sha256').hexdigest()
            return hashes
        original_hashes = source_hashes()
        (HERE/'environment.json').write_text(json.dumps({
            'system':platform.system(), 'machine':platform.machine(), 'python':sys.version,
            'packages':{p:importlib.metadata.version(p) for p in ('torch','mlx','trl','mlx-lm','mlx-lm-lora','transformers','optimum-quanto')},
            'source_model_sha256':original_hashes}, indent=2))
        base = ROOT / 'SmolLM2-135M'
        base.mkdir()
        for f in source.iterdir():
            if f.is_file(): (base / f.name).symlink_to(f.resolve())
        data = ROOT / 'data.jsonl'
        data.write_text(''.join(json.dumps({'prompt': 'Count ' + str(i) + '.',
                                          'completion': 'The answer is ' + 'one two three four ' * (64 if os.environ.get('R12_HOLDOUT') else 16)})+'\n' for i in range(8)))
        env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(HERE/'probe'), str(REPO/'local_mlx'))),
                   R12_MEMORY_PROBE='1', BISTRO_P1_GPU_LOCK_HELD='0' if metadata else '1',
                   BISTRO_SETTINGS_DIR=str(SETTINGS), BISTRO_LOCAL_ROOT=str(ROOT),
                   BISTRO_FAST_DIR=str(SETTINGS/'fast'), BISTRO_WORK_DIR=str(ROOT/'work'),
                   HF_DATASETS_CACHE=str(SETTINGS/'arrow'),
                   HF_HUB_CACHE='/Users/SOON/.cache/huggingface/hub', PORT=str(PORT), BISTRO_OPEN_BROWSER='0',
                   TOKENIZERS_PARALLELISM='false', R12_URL=f'http://127.0.0.1:{PORT}',
                   R12_BASE=str(base), R12_DATA=str(data), R12_SETTINGS=str(SETTINGS), R12_METADATA='1' if metadata else '')
        server = None
        with (HERE / 'server.log').open('w') as log:
            try:
                server = subprocess.Popen([sys.executable, '-B', '-m', 'bistro_local.lean.server'],
                                          cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT,
                                          start_new_session=True)
                for _ in range(150):
                    if server.poll() is not None: raise RuntimeError((HERE/'server.log').read_text()[-4000:])
                    try:
                        with urllib.request.urlopen(env['R12_URL']+'/api/schema', timeout=2) as r:
                            if r.status == 200: break
                    except Exception: time.sleep(1)
                else: raise RuntimeError('R12 host did not become ready')
                result = subprocess.run(['node', str(HERE/'page.cjs')], env=env, cwd=REPO, timeout=1200)
                # Preserve the complete real samples and specs in the receipt,
                # then remove test job data rather than leaving duplicate trees.
                return result.returncode
            finally:
                if server:
                    # Training children have their own process group. Stop only
                    # this scratch host's jobs before stopping the host itself.
                    for job in (SETTINGS/'jobs').glob('*/status.json'):
                        status = json.loads(job.read_text())
                        if status.get('state') in ('queued', 'start', 'running', 'stopping'):
                            try:
                                key = (SETTINGS/'page.key').read_text().strip()
                                req = urllib.request.Request(env['R12_URL']+'/api/train/stop',
                                    data=json.dumps({'id':job.parent.name}).encode(),
                                    headers={'Cookie':'bistro_page='+key, 'Content-Type':'application/json'})
                                urllib.request.urlopen(req, timeout=10).close()
                            except Exception as exc: print('R12 cleanup stop:', exc, flush=True)
                    time.sleep(4)
                    try: os.killpg(server.pid, signal.SIGTERM); server.wait(timeout=12)
                    except (ProcessLookupError, subprocess.TimeoutExpired):
                        try: os.killpg(server.pid, signal.SIGKILL); server.wait(timeout=5)
                        except ProcessLookupError: pass
                remove_scratch(ROOT)
                remove_scratch(SETTINGS)
                assert source_hashes() == original_hashes, 'R12 source model changed'
                print('CLEANED R12 server, test root and settings', flush=True)


if __name__ == '__main__':
    sys.exit(main())
