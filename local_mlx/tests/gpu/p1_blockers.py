"""P1 launch fixes: real framework checks; no downloaded models."""
import os
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[3])]
os.environ['PATH'] = '/usr/bin:/bin'
from p1_matrix import lock
import atexit
lease = lock()
atexit.register(lease.rmdir)
import torch
from bistro_local.train.compat import install_quanto_unpack
install_quanto_unpack()
assert torch.ops.quanto.unpack(torch.tensor([0x21,0x43],dtype=torch.uint8),4).tolist() == [1,3,2,4]
print('PASS Quanto unpack without Ninja or compiler', flush=True)
from bistro_local.train.mlx_entry import install
install()
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models import cache as C
from mlx_lm_lora.trainer.sft_trainer import reset_prompt_cache
caches = [C.KVCache(), C.RotatingKVCache(64,keep=4), C.QuantizedKVCache(32,4), C.ChunkedKVCache(32), C.ArraysCache(2), C.BatchKVCache([0]), C.BatchRotatingKVCache(64,[0])]
for c in caches:
    reset_prompt_cache(c)
    if hasattr(c,'keys'): assert c.keys is None
    if isinstance(c,C.RotatingKVCache): assert c.max_size==64 and c.keep==4
reset_prompt_cache(C.CacheList(*caches))
print('PASS all seven installed cache types and nested CacheList reset in place', flush=True)
from bistro_local.train.optimizers import catalog, build
for row in catalog():
    m = nn.Linear(4,4,bias=False)
    opt = build(row['id'], 1e-3)
    _, g = nn.value_and_grad(m, lambda m: mx.sum(m(mx.ones((1,4)))**2))(m)
    opt.update(m,g); mx.eval(m.parameters(), opt.state)
    print('PASS optimizer', row['id'], 'step', int(opt.step.item()), flush=True)
import mlx_lm_lora.train as t
assert '_bistro_build_optimizer' in t.train_model.__code__.co_names
assert t.load.__module__ == 'bistro_local.train.mlx_entry'
print('PASS trainer factory uses installed optimizer builder and remote-code load wrapper', flush=True)
