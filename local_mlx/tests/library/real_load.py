"""P5 real-load proof. Own fresh _test/p5-live-* files only; serializes model memory with /tmp/bistro-gpu.lock.
PYTHONPATH=local_mlx local_mlx/.venv/bin/python -B local_mlx/tests/library/real_load.py --backend mlx
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

parser=argparse.ArgumentParser();parser.add_argument('--backend',choices=['mlx','torch'],default='mlx');parser.add_argument('--repo');args=parser.parse_args()
lock=Path('/tmp/bistro-gpu.lock')
while True:
    try:lock.mkdir();break
    except FileExistsError:
        if time.time()-lock.stat().st_mtime>2400:
            # Ground rule 5 permits removing only this stale, empty lock directory.
            try:lock.rmdir()
            except OSError:pass
        print('WAIT GPU lock',flush=True);time.sleep(20)
root=None
try:
    parent=Path('/Volumes/soonRICO/bistro_local/_test');parent.mkdir(parents=True,exist_ok=True)
    root=Path(tempfile.mkdtemp(prefix='p5-live-',dir=parent))
    os.environ.update(BISTRO_LOCAL_ROOT=str(root/'data'),BISTRO_SETTINGS_DIR=str(root/'settings'),HF_HUB_CACHE=str(root/'data'/'hub'),
                      HF_DATASETS_CACHE=str(root/'data'/'datasets'),HF_XET_CACHE=str(root/'xet'),BISTRO_FAST_DIR=str(root/'fast'),BISTRO_NO_MLX='0' if args.backend=='mlx' else '1')
    from bistro_local import paths, library as L, progress as P, registration as R, workspace as W
    paths.DEFAULT_HF_HUB=root/'unused'
    events=[];P.SINK=lambda topic,value:events.append((topic,json.loads(json.dumps(value))))
    repo=args.repo or ('Irfanuruchi/SmolLM2-135M-Instruct-MLX-4bit' if args.backend=='mlx' else 'HuggingFaceTB/SmolLM2-135M')
    facts=R.resolve(repo)
    assert facts['weight_bytes']>0 and facts['composition_basis']=='weight headers',facts
    print('PASS Hub registration: format=%s runtime=%s quant=%s bytes=%s context=%s' %
          (facts['format'],facts['runtime'],facts['quantization'],facts['weight_bytes'],facts['context_length']),flush=True)
    from bistro_local.dual import DUAL
    from bistro_local.remote_code import install
    install()
    from transformers.dynamic_module_utils import resolve_trust_remote_code
    assert resolve_trust_remote_code(False,'custom-checkpoint',False,True) is True
    print('PASS remote-code policy overrides false without prompting',flush=True)
    fallback=root/'fallback-config';fallback.mkdir()
    (fallback/'config.json').write_text(json.dumps({'model_type':'llama','auto_map':{'AutoConfig':'missing.Config'}}))
    from bistro.arch_bridge import load_config_with_fallbacks
    recovered,permission=load_config_with_fallbacks(str(fallback),None)
    assert recovered.model_type=='llama' and permission is False
    print('PASS broken remote config retains registered-class fallback',flush=True)
    b=DUAL.load(model_choice=repo,load_mode='MLX only' if args.backend=='mlx' else 'torch · CPU',trust_remote_code=False)
    dst=L.target(repo)
    assert dst.is_dir() and b._library_path==str(dst),(dst,b._library_path)
    assert not any(p.is_symlink() for p in dst.rglob('*'))
    assert not list((paths.ROOT/'.staging').glob('[!._]*'))
    assert W.runtime_state()['repo']==repo,W.runtime_state()
    if args.backend=='mlx':
        import mlx.core as mx
        from bistro_local.mlx_engine import on_mlx
        def forward():
            ids=mx.array([[1,2]])
            logits=b.model(ids);mx.eval(logits)
            return tuple(logits.shape)
        shape=on_mlx(forward)
    else:
        import torch
        with torch.inference_mode():shape=tuple(b.model(input_ids=torch.tensor([[1,2]])).logits.shape)
    assert shape[1]==2,shape
    print('PASS successful load promotes real files; forward after staging rename: '+str(shape),flush=True)
    loaded=[v for topic,v in events if topic=='load']
    assert any(v.get('stage')=='download' for v in loaded)
    assert any(v.get('stage')=='weights' and (v.get('completed') or 0)>0 and v.get('total') for v in loaded),loaded[-5:]
    print('PASS live stages: '+', '.join(dict.fromkeys(v.get('stage','') for v in loaded)),flush=True)
    DUAL.unload_all();del b
    __import__("gc").collect()
    # Reuse succeeds with network download disabled.
    from unittest.mock import patch
    with patch('huggingface_hub.snapshot_download',side_effect=AssertionError('redownloaded')):
        b=DUAL.load(model_choice=repo,load_mode='MLX only' if args.backend=='mlx' else 'torch · CPU')
    print('PASS second load reuses the file library',flush=True)
    DUAL.unload_all();del b
    __import__("gc").collect()
    # Real reader lifecycle under never: force a reload on the same staging files, then unload and remove them.
    L.policy('never')
    from types import SimpleNamespace as NS
    manifest=L._files(dst)
    def copy_download(*a,**kw):
        out=Path(kw['local_dir']);out.mkdir(parents=True,exist_ok=True)
        for name in manifest:
            (out/name).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(dst/name,out/name)
        return str(out)
    with patch('huggingface_hub.HfApi') as api,patch('huggingface_hub.snapshot_download',side_effect=copy_download):
        api.return_value.repo_info.return_value=NS(sha='test-never',siblings=[NS(rfilename=n,size=size) for n,size in manifest.items()])
        b=DUAL.load(model_choice='p5-test/never',load_mode='MLX only' if args.backend=='mlx' else 'torch · CPU')
        temporary=Path(b._library_path);assert temporary.is_dir();del b
        b=DUAL.load(model_choice='p5-test/never',load_mode='MLX only' if args.backend=='mlx' else 'torch · CPU',force_reload=True)
        assert temporary.is_dir() and b._library_path==str(temporary)
        DUAL.unload_all();del b
        __import__('gc').collect()
        assert not temporary.exists(),temporary
    L.policy('after_success')
    print('PASS never-kept source survives force reload and is removed after unload',flush=True)
    if args.backend=='mlx':
        # Reproduce screenshot 12 using the real weights plus an in-test custom architecture file.
        cfg=json.loads((dst/'config.json').read_text());cfg['model_file']='custom_model.py'
        (dst/'config.json').write_text(json.dumps(cfg))
        (dst/'custom_model.py').write_text('from mlx_lm.models.llama import Model, ModelArgs\n')
        b=DUAL.load(model_choice=str(dst),load_mode='MLX only',trust_remote_code=False,force_reload=True)
        print('PASS MLX custom model_file loads with remote code always allowed',flush=True)
        DUAL.unload_all();del b
        __import__("gc").collect()
    print('PASS P5 real '+args.backend+' lifecycle',flush=True)
finally:
    if root is not None:
        try:
            from bistro_local import library as L
            P.close_writer()
            L._remove_tree(root)
            print('PASS isolated live-test root removed',flush=True)
        except Exception as e:
            print('FAIL test cleanup: '+str(e),flush=True)
    lock.rmdir()
