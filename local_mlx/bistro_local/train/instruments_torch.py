"""P9 observers installed only in the training child, after memory preflight."""
from __future__ import annotations

import time
from .instruments import Readings, SNAPSHOT_LIMIT, location, norms, ratios, row_record


def install(trainer, tokenizer, emit, spec, job=None):
    import numpy as np
    import torch
    from transformers import TrainerCallback

    readings = Readings(spec, job)
    params = [(n, p) for n, p in trainer.model.named_parameters() if p.requires_grad]
    blocks = sorted({location(n)[0] for n, _ in trainer.model.named_parameters() if location(n)[0] >= 0})
    staged, batch = {}, {}
    gate = [False]
    last = [None]
    original_step = trainer.training_step

    def before_forward(model, args, kwargs):
        if not gate[0]:
            return
        ids = kwargs.get('input_ids', args[0] if args else None)
        if not torch.is_tensor(ids) or ids.ndim != 2 or ids.shape[1] < 2:
            return
        if any(k in kwargs for k in ('pixel_values', 'input_features', 'inputs_embeds')):
            batch.clear()
            return
        # Only one row, including its context; no full logits or batch retained.
        batch.clear()
        for key, value in {'input_ids': ids, 'attention_mask': kwargs.get('attention_mask'),
                           'labels': kwargs.get('labels')}.items():
            if torch.is_tensor(value) and value.ndim == 2 and value.shape == ids.shape:
                batch[key] = value[:1, :257].detach().clone()
        batch['original_tokens'] = int(ids.shape[1])

    handle = trainer.model.register_forward_pre_hook(before_forward, with_kwargs=True)

    def training_step(*a, **kw):
        gate[0] = True
        try:
            return original_step(*a, **kw)
        finally:
            gate[0] = False
    trainer.training_step = training_step

    def diagnostic(data):
        """Fixed mask, next-token NLL at the current weights, no trainer bookkeeping."""
        ids = data['input_ids']
        target = data.get('labels', ids)[:, 1:]
        mask = target != -100
        if 'attention_mask' in data:
            mask = mask & data['attention_mask'][:, 1:].bool()
        out = trainer.model(input_ids=ids, **({'attention_mask': data['attention_mask']} if 'attention_mask' in data else {}), use_cache=False)
        logits = out.logits if hasattr(out, 'logits') else out[0]
        nll = torch.nn.functional.cross_entropy(logits[0, :-1].float(), target[0], ignore_index=-100, reduction='none')
        loss = nll[mask[0]].mean()
        return loss, nll, mask

    def squared_sum(tensor):
        # Bound the observer's temporary cast even for a full-parameter run.
        values=tensor.detach().coalesce().values() if tensor.is_sparse else tensor.detach()
        return sum(chunk.float().square().sum().item() for chunk in values.reshape(-1).split(262144))

    def observe_row(step):
        if not batch:
            readings.sample = {'step': step, 'unavailable': 'This forward did not expose a text-token row.'}
            if readings.pending:
                readings.terrain = {'step': step, 'error': 'This forward did not expose a text-token row.'}
                readings.pending = None
            return
        if readings.fixed is None:
            readings.fixed = {k: v.clone() if torch.is_tensor(v) else v for k, v in batch.items()}
        mode = trainer.model.training
        cpu_rng = torch.get_rng_state()
        mps_rng = torch.mps.get_rng_state() if params and params[0][1].device.type == 'mps' else None
        cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
        try:
            trainer.model.eval()
            with torch.no_grad():
                if readings.due(step):
                    start = time.monotonic()
                    _, loss, mask = diagnostic(batch)
                    readings.sample = row_record(batch['input_ids'][0].tolist(), [None] + loss.tolist(), [False] + mask[0].tolist(),
                                                 tokenizer, step=step, cap=readings.cap)
                    readings.sample['total_tokens'] = batch['original_tokens']
                    readings.sample['truncated'] = batch['original_tokens'] > readings.sample['shown_tokens']
                    readings.sample['mask_basis'] = 'training labels' if 'labels' in batch else 'attention mask; diagnostic includes prompt'
                    readings.sample['basis'] += '; diagnostic at logged weights on the current consumed batch'
                    readings.row_ms = (time.monotonic() - start) * 1000
                    readings.last_sample = step
                if readings.pending:
                    fixed = readings.fixed
                    # Bound before copying; full finetunes cannot accidentally make GB snapshots.
                    size = sum(p.numel() * 4 for _, p in params)
                    if size * 3 > SNAPSHOT_LIMIT:
                        readings.terrain = {'step': step, 'error': 'The parameter snapshot and two directions exceed the 32 MiB diagnostic limit.'}
                        readings.pending = None
                    else:
                        originals = [p.detach().float().cpu().numpy().copy() for _, p in params]
                        def assign(values):
                            for (_, p), value in zip(params, values):
                                p.copy_(torch.from_numpy(np.asarray(value)).to(p))
                        fixed_mask=(fixed.get('labels',fixed['input_ids'])[:,1:] != -100)
                        if 'attention_mask' in fixed:
                            fixed_mask &= fixed['attention_mask'][:,1:].bool()
                        key = row_record(fixed['input_ids'][0].tolist(), [], [False] + fixed_mask[0].tolist(),
                                         tokenizer, step=step, cap=16)['batch_key']
                        readings.measure_terrain(originals, assign, lambda: diagnostic(fixed)[0].item(), lambda: assign(originals),
                                                 step=step, batch_key=key)
        finally:
            trainer.model.train(mode)
            torch.set_rng_state(cpu_rng)
            if mps_rng is not None:
                torch.mps.set_rng_state(mps_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)

    class Observer(TrainerCallback):
        def on_pre_optimizer_step(self, args, state, control, **kw):
            step = int(state.global_step) + 1
            readings.requests()
            due = step == 1 or step % max(1, int(args.logging_steps)) == 0 or step == state.max_steps
            staged.clear()
            if not due:
                return
            grad_items = []
            total = sum(p.numel() * p.element_size() * 2 for _, p in params)
            with torch.no_grad():
                for name, p in params:
                    if p.grad is not None:
                        grad_items.append((name, squared_sum(p.grad)))
                        if total <= SNAPSHOT_LIMIT:
                            staged[name] = (p.detach().clone(), p.grad.detach().clone())
            readings.flow = {'step': step, 'cells': norms(grad_items), 'blocks': blocks, 'basis': 'gradient supplied to optimizer (after clipping)'}
            if total > SNAPSHOT_LIMIT:
                readings.update = {'step': step, 'unavailable': 'Exact update snapshots exceed the 32 MiB diagnostic limit.'}
            last[0] = step

        def on_optimizer_step(self, args, state, control, optimizer=None, **kw):
            step = int(state.global_step) + 1
            if last[0] != step:
                return
            w2 = u2 = g2 = dot = 0.
            with torch.no_grad():
                for name, p in params:
                    if name not in staged:
                        continue
                    old, grad = staged[name]
                    update = p.detach().float() - old.float()
                    w2 += old.float().square().sum().item()
                    u2 += update.square().sum().item()
                    g2 += grad.float().square().sum().item()
                    dot += (update * grad.float()).sum().item()
            if staged:
                readings.update = {'step': step, **ratios(w2, u2, g2, dot),
                                   'groups': [{'lr': float(g['lr']), 'parameters': sum(p.numel() for p in g['params'])}
                                              for g in optimizer.param_groups]}
            staged.clear()
            # Log measurements before a scheduler advances to the next update.
            try:
                observe_row(step)
            except Exception as e:
                readings.sample = {'step': step, 'unavailable': str(e)}
                if readings.pending:
                    readings.terrain = {'step': step, 'error': str(e)}
                    readings.pending = None
            emit('metric', step=step, instruments=readings.payload(step))

        def on_train_end(self, *a, **kw):
            handle.remove()
    observer = Observer()
    trainer.add_callback(observer)
    return readings
