"""Bounded measurements for P9. Importing this module never imports a tensor framework.

The terrain is diagnostic next-token NLL on one fixed, actually consumed row, in
an output-filter-normalised plane of the *trainable* tensors. It is not the
preference/RL objective, a projection of the whole model, or a global landscape.
Li et al. 2018: https://arxiv.org/abs/1712.09913 . Zero-norm filters stay fixed.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import time

SOURCE = 'https://arxiv.org/abs/1712.09913'
SNAPSHOT_LIMIT = 32 << 20


def location(name):
    """Keep the actual block and relative module; adapter A/B belong to one cell."""
    m = re.search(r'(?:layers|blocks|h)\.(\d+)\.(.*)', name)
    block, tail = (int(m[1]), m[2]) if m else (-1, name)
    tail = re.split(r'\.(?:lora_[ABab]|weight|bias)(?:\.|$)', tail)[0]
    tail = re.sub(r'\.(?:base_layer|default)$', '', tail)
    return block, tail


def norms(items):
    """items = (parameter name, sum of squared gradient) pairs."""
    cells = {}
    for name, square in items:
        key = location(name)
        cells[key] = cells.get(key, 0.) + max(0., float(square))
    return [{'block': b, 'module': m, 'norm': math.sqrt(v)} for (b, m), v in sorted(cells.items())]


def ratios(weight2, update2, grad2, dot, lr=None):
    w, u, g = (math.sqrt(max(0., float(x))) for x in (weight2, update2, grad2))
    return {'weight_norm': w, 'update_norm': u, 'gradient_norm': g,
            'update_to_weight': u / w if w else None,
            'effective_lr': u / g if g else None,
            'descent_alignment': -float(dot) / (u * g) if u and g else None,
            'scheduled_lr': float(lr) if lr is not None else None,
            'basis': 'actual parameter delta; gradient supplied to optimizer; includes decay and wrappers'}


def row_record(ids, losses, mask, tokenizer, *, step, cap, side='batch row 0'):
    count = min(len(ids), cap)
    tokens = []
    def decode(values):
        try:
            return tokenizer.decode(values, clean_up_tokenization_spaces=False)
        except TypeError:
            return tokenizer.decode(values)
    # Decode cumulative prefixes so byte-fallback tokens do not turn Russian
    # or other multi-byte text into replacement characters. Zero-width byte
    # continuations retain their own ids/losses in the token record.
    full = decode(list(map(int, ids[:count])))
    boundary = 0
    for i in range(count):
        loss = float(losses[i]) if i < len(losses) and mask[i] and math.isfinite(float(losses[i])) else None
        prefix = decode(list(map(int, ids[:i+1])))
        end = 0
        while end < min(len(prefix), len(full)) and prefix[end] == full[end]:
            end += 1
        end = max(boundary, end)
        tokens.append({'id': int(ids[i]), 'text': full[boundary:end], 'loss': loss})
        boundary = end
    identity = hashlib.sha256(json.dumps([list(map(int, ids)), list(map(bool, mask))]).encode()).hexdigest()[:16]
    return {'step': step, 'row': side, 'tokens': tokens, 'total_tokens': len(ids), 'shown_tokens': count,
            'truncated': len(ids) > cap, 'batch_key': identity,
            'basis': 'next-token negative log likelihood (nats); unscored context is untinted'}


def directions(arrays, seed):
    """Local NumPy generator, output rows as filters, no process RNG changes."""
    import numpy as np
    rng = np.random.default_rng(seed)
    planes = []
    for _ in range(2):
        plane = []
        for a in arrays:
            a = np.asarray(a, dtype=np.float32)
            d = rng.standard_normal(a.shape).astype(np.float32)
            if a.ndim < 2:
                d.fill(0)
            else:
                shape = (a.shape[0], -1)
                wn = np.linalg.norm(a.reshape(shape), axis=1)
                dn = np.linalg.norm(d.reshape(shape), axis=1)
                d *= (wn / np.maximum(dn, 1e-30)).reshape((-1,) + (1,) * (a.ndim - 1))
            plane.append(d)
        planes.append(plane)
    return planes


class Readings:
    def __init__(self, spec, job=None):
        self.spec, self.job = spec or {}, Path(job) if job else None
        self.every, self.cap = 10, 128
        self.sample, self.terrain, self.flow, self.update = None, None, None, None
        self.pending = None
        self.fixed = None
        self.last_sample = -1
        self.row_ms = None
        try:
            from .facts import budget
            value = budget(self.spec)
            self.budget = {'parts': value.get('parts', []), 'basis': 'run-spec estimate', 'peak_gb': value.get('peak_gb')}
        except Exception:
            self.budget = {'parts': [], 'basis': 'run budget unavailable'}

    def requests(self):
        file = self.job / 'instruments-request.json' if self.job else None
        if file and file.is_file():
            try:
                value = json.loads(file.read_text())
                file.unlink()
                if value.get('op') == 'configure':
                    self.every = max(1, min(1000, int(value.get('sample_every', self.every))))
                    self.cap = max(16, min(256, int(value.get('token_cap', self.cap))))
                elif value.get('op') == 'terrain':
                    self.pending = value
            except (OSError, ValueError, TypeError):
                pass

    def due(self, step):
        return self.last_sample < 0 or step - self.last_sample >= self.every

    def payload(self, step):
        return {'version': 1, 'job': self.job.name if self.job else None, 'step': step,
                'sample_every': self.every, 'token_cap': self.cap,
                'sample': self.sample, 'flow': self.flow, 'optimizer': self.update,
                'terrain': self.terrain, 'memory_budget': self.budget,
                'terrain_cost': {'forwards': 25, 'tokens': 256, 'snapshot_limit_bytes': SNAPSHOT_LIMIT,
                                 'estimated_seconds': (self.row_ms * 25 / 1000) if self.row_ms else None}}

    def measure_terrain(self, arrays, assign, evaluate, restore, *, step, batch_key):
        """Always restore even after OOM/STOP; evaluate never updates an optimizer."""
        request, self.pending = self.pending, None
        if not request:
            return
        start = time.monotonic()
        n, radius = int(request['grid']), float(request['radius'])
        try:
            if sum(a.nbytes for a in arrays) * 3 > SNAPSHOT_LIMIT:
                raise ValueError('The parameter snapshot and two directions exceed the 32 MiB diagnostic limit.')
            axes = [radius * (2 * i / (n - 1) - 1) for i in range(n)]
            plane = directions(arrays, int(request['seed']))
            values = []
            for y in axes:
                row = []
                for x in axes:
                    assign([w + x * a + y * b for w, a, b in zip(arrays, *plane)])
                    loss = float(evaluate())
                    if not math.isfinite(loss):
                        raise ValueError('A sampled loss was not finite; reduce the radius.')
                    row.append(loss)
                values.append(row)
            self.terrain = {'request': request['id'], 'step': step, 'x': axes, 'y': axes, 'loss': values,
                            'batch_key': batch_key, 'forwards': n * n, 'seed': request['seed'],
                            'basis': 'fixed diagnostic row NLL; trainable tensors; row-normalised Gaussian directions',
                            'source': SOURCE, 'zero_filters': 'unchanged', 'biases': 'unchanged'}
        except Exception as e:
            self.terrain = {'request': request['id'], 'step': step, 'error': str(e)}
        finally:
            restore()
            self.terrain['seconds'] = time.monotonic() - start
