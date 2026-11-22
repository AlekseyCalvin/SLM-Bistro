"""Training process ownership and the cross-session accelerator lease (stdlib only)."""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import threading
import time
import sys


# The accelerator has two locks that must agree. `LOCK` is a plain file that model loads (`engine.rpc`) and the GPU
# test scripts flock; `LEASE` is a directory a training or merge job creates, so its host can release it by inode
# when the job is stopped. A job holds both: the lease against other jobs, the flock against loads and tests.
LOCK = Path('/tmp/bistro-gpu.lock')
LEASE = Path('/tmp/bistro-gpu.lease')


def _flock_wait(stop_waiting):
    """Hold the shared file lock, polling so a stopped job is not stuck behind a load."""
    import fcntl
    if LOCK.is_dir():   # an older build's directory lease at this path: free it once its holder has gone quiet
        try:
            if time.time() - LOCK.stat().st_mtime > 40 * 60: LOCK.rmdir()
        except OSError: pass
    while True:
        try:
            fd = open(LOCK, 'a', encoding='utf-8')
        except IsADirectoryError:
            time.sleep(20); continue
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except BlockingIOError:
            fd.close()
            if stop_waiting(): return None
            time.sleep(5)


@contextmanager
def _gpu_lease():
    if os.environ.get('BISTRO_P1_GPU_LOCK_HELD') == '1':
        yield None
        return
    lock = LEASE
    while True:
        try:
            lock.mkdir()
            break
        except FileExistsError:
            try:
                if time.time() - lock.stat().st_mtime > 40 * 60:
                    lock.rmdir()
                    continue
            except FileNotFoundError:
                continue
            except OSError:   # not a directory: nothing of ours, so clear it
                try: lock.unlink()
                except OSError: pass
                continue
            time.sleep(20)
    done = threading.Event()
    def heartbeat():
        while not done.wait(15):
            try:
                lock.touch()
            except OSError:
                return
    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    lease_inode = lock.stat().st_ino
    def released():
        try: return lock.stat().st_ino != lease_inode
        except FileNotFoundError: return True
    held = _flock_wait(released)
    try:
        yield lease_inode
    finally:
        done.set()
        thread.join(timeout=1)
        if held: held.close()
        try:
            if lock.stat().st_ino == lease_inode:lock.rmdir()
        except FileNotFoundError:pass


@contextmanager
def gpu_lease():
    """The runner's shared boundary: CLI and host jobs get the same input lifecycle."""
    with _gpu_lease() as inode:
        runner = sys.modules.get('bistro_local.train.runner')
        spec = getattr(runner,'_SPEC',{})
        job = getattr(runner,'_OUT',{}).get('dir')
        if not spec or not job:
            yield inode
            return
        if inode:
            # Downloads happen before this context yields to runner.main. STOP
            # must be able to release our accelerator lease during those too.
            from ..statefiles import read, write
            write(Path(job)/'status.json',{**read(Path(job)/'status.json'),'gpu_lease_inode':inode})
        from .. import library, progress as P
        os.environ['BISTRO_JOB'] = Path(job).name
        inputs = library.TrainingInputs(spec,job)
        original_emit, sink = runner.emit,P.SINK
        P.SINK = lambda topic,value: original_emit('topic',topic=topic,value=value)
        def emit(kind,**kw):
            if kind == 'preflight':inputs.ready()
            return original_emit(kind,**kw)
        runner.emit = emit
        try:
            # Apply saved credentials before the input leases need Hub access.
            try:
                from .. import account
                account.apply()
            except Exception:pass
            inputs.prepare()
            prepare_data = runner.prepare_mlx_data
            def prepared(s,out):
                if not s.get('mlx_prepared_data'):return prepare_data(s,out)
                import shutil
                out.mkdir(parents=True,exist_ok=True)
                counts=[]
                for name in ('train','valid'):
                    source=Path(s['data'])/(name+'.jsonl')
                    shutil.copyfile(source,out/source.name)
                    counts.append(sum(1 for line in source.open() if line.strip()))
                return *counts, f'{counts[0]} train · {counts[1]} validation rows (prepared data)'
            runner.prepare_mlx_data=prepared
            from . import spec as SP
            torch_kwargs,mlx_config = SP.torch_kwargs,SP.mlx_config
            def kwargs(s):
                values = torch_kwargs(s)
                if s.get('legacy_kwargs'):
                    values.update(s['legacy_kwargs'])
                    values.update(custom_repo=s['model'],model_choice='',hub_dataset_id=s['data'],
                                  clone_template_repo=s.get('template_repo') or '',
                                  output_dir=str(s.get('output_dir') or library.paths.ADAPTERS/s['name']))
                    values['method_params'] = {**(values.get('method_params') or {}),**SP.method_params(s)}
                    from bistro import trainer as T
                    original = T.run_cpu_training
                    def stream(**kw):
                        for svg,log,archive,telemetry in original(**kw):
                            runner.emit('legacy_view',svg=svg,archive=archive)
                            yield svg,log,archive,telemetry
                    T.run_cpu_training = stream
                return values
            def config(*a,**kw):
                cfg,cli=mlx_config(*a,**kw)
                if spec.get('mlx_num_layers') is not None:cfg['num_layers']=int(spec['mlx_num_layers'])
                if spec.get('mlx_lora_scale') is not None:cfg['lora_parameters']['scale']=float(spec['mlx_lora_scale'])
                return cfg,cli
            SP.torch_kwargs,SP.mlx_config = kwargs,config
            try:yield inode
            finally:
                runner.prepare_mlx_data = prepare_data
                SP.torch_kwargs,SP.mlx_config = torch_kwargs,mlx_config
        except BaseException as exc:
            P.failure(exc)
            raise
        finally:
            try:inputs.close()
            finally:
                runner.emit,P.SINK = original_emit,sink
                spec.clear();spec.update(inputs.original)
