"""Read-only reproductions of the four launch blockers; no model downloads."""
import ast
import inspect
import os
from pathlib import Path
import shutil
import sys

import torch
from optimum.quanto.library.unpack import unpack

os.environ['PATH'] = '/usr/bin:/bin'
try:
    torch.ops.quanto.unpack(torch.tensor([0x21], dtype=torch.uint8), 4)
except RuntimeError as e:
    assert 'Ninja is required' in str(e), str(e)
    print('REPRO Ninja:', e, flush=True)
else:
    print('NOT REPRO Ninja (extension already available)', flush=True)

import mlx.core as mx
import mlx.optimizers as optim
import mlx_lm_lora.train as t
from mlx_lm.models.cache import RotatingKVCache
from mlx_lm_lora.trainer.sft_trainer import reset_prompt_cache
try:
    {'adam': optim.Adam, 'adamw': optim.AdamW, 'muon': optim.Muon}['qhadam']
except KeyError as e:
    print('REPRO optimizer:', repr(e), flush=True)
try:
    reset_prompt_cache([RotatingKVCache(64)])
except TypeError as e:
    print('REPRO rotating reset:', e, flush=True)
for mod in (t, __import__('mlx_lm_lora.utils', fromlist=[''])):
    tree = ast.parse(inspect.getsource(mod))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ('load', 'load_tokenizer')]
    missing = [n.lineno for n in calls if not any(k.arg in ('tokenizer_config', 'trust_remote_code') for k in n.keywords)]
    print('REPRO remote-code omitted:', mod.__name__, missing, flush=True)
