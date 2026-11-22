"""P9 compiled MLX reductions. No host import of MLX, no changes to site-packages.

The reduction dictionary participates in the trainer's compile outputs. Python
observers are never called from a compiled graph; only its scalar arrays cross
into the log callback. Array references before/after update give the actual delta.
"""
from __future__ import annotations

import ast
import time
from .instruments import Readings, SNAPSHOT_LIMIT, location, norms, ratios, row_record


def instrument(tree, module):
    """Extend an upstream training function's state without changing its returns."""
    fn = tree.body[0]
    fn.args.kwonlyargs.append(ast.arg(arg='bistro_instrument'))
    fn.args.kw_defaults.append(ast.Constant(None))
    class Observe(ast.NodeTransformer):
        def visit_Call(self, node):
            self.generic_visit(node)
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == 'optimizer' and node.func.attr == 'update':
                return ast.copy_location(ast.Call(func=ast.Name(id='_bistro_observe_update', ctx=ast.Load()),
                    args=[ast.Name(id='bistro_instrument', ctx=ast.Load()), ast.Name(id='optimizer', ctx=ast.Load()), *node.args], keywords=node.keywords), node)
            return node
        def visit_Assign(self, node):
            self.generic_visit(node)
            if any(isinstance(n, ast.Name) and n.id == 'state' for n in node.targets) and isinstance(node.value, ast.List):
                return [node, ast.parse('if bistro_instrument is not None:\n    state.append(bistro_instrument.state)').body[0]]
            return node
    Observe().visit(tree)
    module._bistro_observe_update = lambda probe, optimizer, model, grad: probe.apply(optimizer, model, grad) if probe else optimizer.update(model, grad)
    return tree


class MLXReadings(Readings):
    def __init__(self, spec, job, model, tokenizer):
        super().__init__(spec, job)
        import mlx.core as mx
        from mlx.utils import tree_flatten
        self.model, self.tokenizer = model, tokenizer
        self.names = [n for n, _ in tree_flatten(model.trainable_parameters())]
        self.blocks = sorted({location(n)[0] for n, _ in tree_flatten(model.parameters()) if location(n)[0] >= 0})
        self.state = {'cells': mx.zeros((len(self.names),)), 'totals': mx.zeros((4,)), 'lr': mx.array(0.)}
        self.batch, self.side = None, 'batch row 0'

    def apply(self, optimizer, model, grad):
        import mlx.core as mx
        from mlx.utils import tree_flatten
        weights = dict(tree_flatten(model.trainable_parameters()))
        grads = dict(tree_flatten(grad))
        before = {n: weights[n].astype(mx.float32) for n in self.names}
        gs = {n: grads[n].astype(mx.float32) if n in grads else mx.zeros_like(before[n]) for n in self.names}
        lr = optimizer.learning_rate
        optimizer.update(model, grad)
        after = dict(tree_flatten(model.trainable_parameters()))
        delta = {n: after[n].astype(mx.float32) - before[n] for n in self.names}
        self.state['cells'] = mx.stack([mx.sum(gs[n]**2) for n in self.names])
        self.state['totals'] = mx.stack([sum(mx.sum(before[n]**2) for n in self.names),
                                       sum(mx.sum(delta[n]**2) for n in self.names),
                                       sum(mx.sum(gs[n]**2) for n in self.names),
                                       sum(mx.sum(delta[n] * gs[n]) for n in self.names)])
        self.state['lr'] = lr

    def consumed(self, batch):
        """Upstream SFT has (tokens,lengths); pairs have chosen/rejected/masks."""
        import mlx.core as mx
        if not isinstance(batch, (list, tuple)) or not batch or not isinstance(batch[0], mx.array) or batch[0].ndim != 2:
            self.batch = None
            return
        ids = batch[0][:1, :257]
        if ids.shape[1] < 2:
            self.batch = None
            return
        mask = mx.ones((1, ids.shape[1]-1), dtype=mx.bool_)
        side = 'batch row 0; diagnostic includes prompt'
        if len(batch) >= 4 and isinstance(batch[2], mx.array) and batch[2].shape == batch[0].shape:
            mask = batch[2][:1, 1:ids.shape[1]].astype(mx.bool_)
            side = 'chosen row 0; training target mask'
        elif len(batch) >= 2 and isinstance(batch[1], mx.array) and batch[1].ndim == 2 and batch[1].shape[1] == 2:
            steps = mx.arange(1, ids.shape[1])
            mask = (steps >= batch[1][:1, 0:1]) & (steps <= batch[1][:1, 1:2])
            side = 'batch row 0; training target mask'
        self.batch = (ids, mask, int(batch[0].shape[1]))
        self.side = side

    def diagnostic(self, batch):
        import mlx.core as mx
        import mlx.nn as nn
        ids, mask, _ = batch
        if not int(mask.sum().item()):
            raise ValueError('This diagnostic row has no scored target tokens inside the 256-token window.')
        logits = self.model(ids[:, :-1]).astype(mx.float32)
        loss = nn.losses.cross_entropy(logits, ids[:, 1:], reduction='none')
        return mx.sum(loss * mask) / mx.maximum(mask.sum(), 1), loss[0]

    def report(self, step):
        import mlx.core as mx
        import numpy as np
        from mlx.utils import tree_flatten, tree_unflatten
        mx.eval(self.state)
        self.flow = {'step': step, 'cells': norms(zip(self.names, self.state['cells'].tolist())), 'blocks': self.blocks,
                     'basis': 'gradient supplied to optimizer (after accumulation)'}
        self.update = {'step': step, **ratios(*self.state['totals'].tolist(), self.state['lr'].item())}
        self.requests()
        if self.batch is None:
            self.sample = {'step': step, 'unavailable': 'This trainer did not expose a text-token batch.'}
            if self.pending:
                self.terrain = {'step': step, 'error': 'This trainer did not expose a text-token batch.'}
                self.pending = None
            return self.payload(step)
        if self.fixed is None:
            self.fixed = self.batch
        mode, rng = self.model.training, list(mx.random.state)
        try:
            self.model.eval()
            if self.due(step):
                start = time.monotonic()
                _, loss = self.diagnostic(self.batch)
                mx.eval(loss)
                ids, mask, total = self.batch
                self.sample = row_record(ids[0].tolist(), [None] + loss.tolist(), [False] + mask[0].tolist(), self.tokenizer,
                                         step=step, cap=self.cap, side=self.side)
                self.sample['total_tokens'] = total
                self.sample['truncated'] = total > self.sample['shown_tokens']
                self.sample['basis'] += '; diagnostic at logged weights on the current consumed batch'
                self.row_ms = (time.monotonic() - start) * 1000
                self.last_sample = step
            if self.pending:
                params = tree_flatten(self.model.trainable_parameters())
                if sum(p.size * 4 for _, p in params) * 3 > SNAPSHOT_LIMIT:
                    self.terrain = {'step': step, 'error': 'The parameter snapshot and two directions exceed the 32 MiB diagnostic limit.'}
                    self.pending = None
                else:
                    originals = [np.array(p.astype(mx.float32)) for _, p in params]
                    def assign(values):
                        self.model.update(tree_unflatten([(n, mx.array(a).astype(p.dtype)) for (n,p),a in zip(params,values)]))
                    def restore():
                        self.model.update(tree_unflatten(params))
                        mx.eval(self.model.trainable_parameters())
                    ids, mask, _ = self.fixed
                    key = row_record(ids[0].tolist(), [], [False] + mask[0].tolist(), self.tokenizer, step=step, cap=16)['batch_key']
                    self.measure_terrain(originals, assign, lambda: self.diagnostic(self.fixed)[0].item(), restore,
                                         step=step, batch_key=key)
        except Exception as e:
            self.sample = {'step': step, 'unavailable': str(e)}
            if self.pending:
                self.terrain = {'step': step, 'error': str(e)}
                self.pending = None
        finally:
            self.model.train(mode)
            mx.random.state = rng
            mx.clear_cache()
        return self.payload(step)
