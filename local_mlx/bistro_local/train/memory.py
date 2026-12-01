"""Training governor, measured preflight and safe-boundary recovery in job children."""
from __future__ import annotations

import copy
import ast
from dataclasses import replace
import functools
import inspect
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

from ..headroom import TrainingGovernor, TrainingPressure

STOP = False
PROBING = False
CHECKPOINT = {}


def event(kind, **kw):
    print('BISTRO_EVENT ' + json.dumps({'kind': kind, **kw}, default=str), flush=True)


def generation_kv_bytes(config, framework, dtype_bytes, batch, group, prompt_tokens, completion_tokens):
    """Estimate rollout KV for its actual prompt and completion lengths.

    The trainers run their own generation configuration and use the compute dtype.
    The inference deck's cache codec and independent Talk context limit do not apply.
    """
    from ..engine.execution import KVSettings
    from ..engine.kv_geometry import layout, model_from_config

    model = model_from_config(config)
    enc = bool(config.get("is_encoder_decoder") or model["family"] in
               ("t5", "mt5", "bart", "whisper", "t5gemma", "t5gemma2"))
    geometry = layout(model, "mlx" if framework == "mlx" else "torch-cpu", dtype_bytes,
                      KVSettings(format="full"), source_tokens=prompt_tokens if enc else 0)
    length = completion_tokens + (1 if enc else prompt_tokens)
    size = geometry.sizes(length)
    concurrent = batch * group
    if size["bytes"] is None:
        return 0, "Rollout KV dimensions are missing from the checkpoint"
    note = (f"Rollout cache at {length:,} decoder tokens × {concurrent:,} sequences · "
            f"K {size['key_bytes'] * concurrent / 2**20:,.1f} MiB, V {size['value_bytes'] * concurrent / 2**20:,.1f} MiB")
    if geometry.fixed is None:
        note += " · recurrent state size unknown"
    if enc:
        note += f" · {prompt_tokens:,} encoder tokens"
    return size["bytes"] * concurrent, note


def _oom(e):
    return isinstance(e, TrainingPressure) or any(x in str(e).lower() for x in ('out of memory', 'memory limit', 'metal heap'))


def _length(row):
    if isinstance(row, dict):
        return max((_length(v) for v in row.values()), default=0)
    if isinstance(row, tuple):
        return _length(row[0])
    if isinstance(row, list):
        return len(row)
    return 0


def install_mlx(trainer, made):
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_map
    from mlx_lm.tuner.callbacks import TrainingCallback
    import numpy as np

    governor = TrainingGovernor('mlx')
    wired0 = mx.set_wired_limit
    # Upstream trainers unconditionally ask to wire the entire recommended set.
    mx.set_wired_limit = lambda size: wired0(0)
    save0 = mx.save_safetensors
    def save(file, arrays, metadata=None):
        if not PROBING:
            return save0(file, arrays, metadata) if metadata is not None else save0(file, arrays)
    mx.save_safetensors = save

    def stop(*_):
        global STOP
        STOP = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    class FiniteLoss(TrainingCallback):
        def on_train_loss_report(self, info):
            loss = info.get('train_loss', info.get('loss'))
            if loss is not None and not math.isfinite(float(loss)):
                raise ValueError('The loss is not finite. Check that the selected response mask leaves target tokens in every row.')

    def wrap(fn):
        signature = inspect.signature(fn)
        @functools.wraps(fn)
        def run(*a, **kw):
            global PROBING
            bound = signature.bind(*a, **kw)
            bound.apply_defaults()
            values = dict(bound.arguments)
            model, optimizer, args = values['model'], values['optimizer'], values['args']
            dataset = values.get('train_dataset')
            original_iterator = values.get('iterate_batches')
            if original_iterator is None or dataset is None:
                raise ValueError('This MLX trainer has no batch iterator for memory preflight.')
            batch, accum = args.batch_size, args.gradient_accumulation_steps
            requested_iters, completed, retries = args.iters, 0, 0
            base = int(os.environ.get('BISTRO_MLX_BASE_STEP', '0'))
            log_every = max(1, args.steps_per_report // accum)
            CHECKPOINT.update(base=base, segment_start=0, original_accum=accum, current_accum=accum)
            loader = {'rows': len(dataset), 'batches': 0, 'rows_seen': 0, 'batch_size': batch,
                      'grad_accum': accum, 'order_restored': False}

            def snapshot(iteration, reason):
                f = Path(args.adapter_file).parent / f'{iteration:07d}_adapters.safetensors'
                mx.eval(model.trainable_parameters(), optimizer.state)
                mx.save_safetensors(str(f), dict(tree_flatten(model.trainable_parameters())))
                step = base + iteration // args.gradient_accumulation_steps
                event('checkpoint', step=step, iteration=iteration, path=str(f),
                      optimizer=f.with_name(f.name.replace('adapters', 'optimizer')).exists(), reason=reason)
                return f

            # The longest rows make the measured probe include the largest padded batch.
            indices = sorted(range(len(dataset)), key=lambda i: _length(dataset[i]), reverse=True)
            class Longest:
                def __len__(self): return len(indices)
                def __getitem__(self, i): return dataset[indices[i]]
                def itemlen(self, i): return _length(self[i])
            params0 = tree_map(lambda x: mx.array(x), model.trainable_parameters())
            state0 = tree_map(lambda x: mx.array(x) if isinstance(x, mx.array) else x, optimizer.state)
            rng0, np0 = list(mx.random.state), np.random.get_state()
            init0 = optimizer._initialized
            while True:
                probe_args = replace(args, iters=1, batch_size=batch, gradient_accumulation_steps=1,
                                     steps_per_report=1, steps_per_save=2, steps_per_eval=None)
                pvalues = {**values, 'args': probe_args, 'train_dataset': Longest(),
                           'val_dataset': None, 'training_callback': FiniteLoss()}
                # Fix the probe to the longest rows rather than the trainer's shuffle.
                def probe_iterator(dataset, batch_size, max_seq_length, train=False, **extra):
                    selected = [dataset[i] for i in range(min(batch_size, len(dataset)))]
                    yield from original_iterator(dataset=selected, batch_size=batch_size,
                                                 max_seq_length=max_seq_length, train=False, **extra)
                pvalues['iterate_batches'] = probe_iterator
                mx.reset_peak_memory()
                PROBING = True
                try:
                    import contextlib, io
                    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                        fn(**pvalues)
                    sample = governor.check()
                    event('preflight', memory=sample, loader={**loader, 'batch_size': batch},
                          longest_tokens=max((_length(dataset[i]) for i in indices[:batch]), default=0),
                          basis='measured', text='Longest batch: forward, backward and optimizer update')
                    break
                except Exception as e:
                    if not _oom(e) or batch <= 1:
                        raise
                    batch, accum = max(1, batch // 2), accum * 2
                    event('recovery', phase='preflight', batch_size=batch, grad_accum=accum, text=str(e))
                finally:
                    PROBING = False
                    model.update(params0)
                    optimizer.state = copy.deepcopy(state0)
                    optimizer._initialized = init0
                    mx.random.state = rng0
                    np.random.set_state(np0)
                    mx.eval(model.parameters(), optimizer.state)
                    mx.clear_cache()
            del params0, state0

            while completed < requested_iters:
                segment_start, calls = completed, 0
                def clone(tree):
                    return tree_map(lambda x: x + mx.zeros_like(x) if isinstance(x, mx.array) else x, tree)
                safe_params, safe_state = clone(model.trainable_parameters()), clone(optimizer.state)
                mx.eval(safe_params, safe_state)
                optimizer_start = int(optimizer.step.item())
                safe_updates = 0
                CHECKPOINT.update(segment_start=completed, current_accum=accum)
                # Preserve the number of remaining optimizer updates after resizing.
                remaining_updates = max(1, (requested_iters - completed + args.gradient_accumulation_steps - 1)
                                        // args.gradient_accumulation_steps)
                seg_args = replace(args, iters=remaining_updates * accum, batch_size=batch,
                                   gradient_accumulation_steps=accum, steps_per_report=log_every * accum,
                                   steps_per_save=max(1, args.steps_per_save // args.gradient_accumulation_steps) * accum,
                                   steps_per_eval=(max(1, args.steps_per_eval // args.gradient_accumulation_steps) * accum
                                                   if args.steps_per_eval else None))
                loader.update(batch_size=batch, grad_accum=accum)
                from .instruments_mlx import MLXReadings
                spec_file = os.environ.get('BISTRO_TRAIN_SPEC')
                run_spec = json.loads(Path(spec_file).read_text()) if spec_file else {}
                probe = MLXReadings(run_spec, Path(spec_file).parent if spec_file else None, model, values.get('tokenizer'))
                # Every dispatch supplies its tokenizer through the entry loader.
                if probe.tokenizer is None:
                    probe.tokenizer = getattr(trainer, '_bistro_tokenizer', None)
                stream = None
                def batches(dataset, batch_size, max_seq_length, train=False, **extra):
                    nonlocal calls, stream, completed, safe_params, safe_state, safe_updates
                    if not train:
                        yield from original_iterator(dataset=dataset, batch_size=batch_size,
                            max_seq_length=max_seq_length, train=False, **extra)
                        return
                    # Called before each forward, after the preceding async update has settled.
                    mx.eval(model.state, optimizer.state)
                    updates = int(optimizer.step.item()) - optimizer_start
                    if updates > safe_updates:
                        safe_params, safe_state = clone(model.trainable_parameters()), clone(optimizer.state)
                        mx.eval(safe_params, safe_state)
                        safe_updates = updates
                    governor.check(clear=True)
                    if STOP:
                        raise InterruptedError('Training stopped at a safe batch boundary')
                    if stream is None:
                        stream = original_iterator(dataset=dataset, batch_size=batch_size,
                            max_seq_length=max_seq_length, train=True, **extra)
                    item = next(stream)
                    calls += 1
                    loader['batches'] += 1
                    loader['rows_seen'] += batch_size
                    probe.consumed(item)
                    yield item

                class Reports(FiniteLoss):
                    def on_train_loss_report(self, info):
                        super().on_train_loss_report(info)
                        it = int(info.get('iteration') or calls)
                        done_updates = segment_start // args.gradient_accumulation_steps + it // accum
                        values = {('loss' if k == 'train_loss' else k): v for k, v in info.items()
                                  if k != 'iteration' and isinstance(v, (float, int)) and math.isfinite(float(v))}
                        event('metric', step=base + done_updates, max_steps=base + requested_iters // args.gradient_accumulation_steps,
                              **values, memory=governor.sample(clear=True), loader=dict(loader),
                              instruments=probe.report(base + done_updates))
                    def on_val_loss_report(self, info):
                        event('validation', iteration=info.get('iteration'), loss=info.get('val_loss'))
                try:
                    fn(**{**values, 'args': seg_args, 'iterate_batches': batches, 'training_callback': Reports(), 'bistro_instrument': probe})
                    completed = requested_iters
                except Exception as e:
                    if not isinstance(e, InterruptedError) and not _oom(e):
                        raise
                    # Each iterator request follows a completed micro-batch. Save only
                    # committed optimizer updates; pending accumulation is discarded.
                    model.update(safe_params)
                    optimizer.state = safe_state
                    optimizer._initialized = False
                    mx.clear_cache()
                    committed = safe_updates
                    completed = segment_start + committed * args.gradient_accumulation_steps
                    snapshot(completed, 'stop' if isinstance(e, InterruptedError) else 'memory')
                    if isinstance(e, InterruptedError):
                        event('stopped', text=str(e)); return
                    if batch <= 1 or retries >= 2:
                        event('stopped', text='Checkpoint saved; the OS reserve still does not fit batch one.')
                        raise TrainingPressure('Training stopped cleanly after its recovery checkpoint.') from e
                    batch, accum, retries = max(1, batch // 2), accum * 2, retries + 1
                    mx.clear_cache()
                    event('recovery', phase='train', step=base + completed // args.gradient_accumulation_steps,
                          batch_size=batch, grad_accum=accum, text='Checkpoint saved; retrying with half the batch')
            mx.clear_cache()
        return run

    for name in list(vars(trainer)):
        fn = getattr(trainer, name)
        if not (name.startswith('train_') and callable(fn)):
            continue
        sig = inspect.signature(fn)
        if not {'optimizer', 'args', 'train_dataset'} <= set(sig.parameters):
            continue
        module = sys.modules[fn.__module__]
        tree = ast.parse(inspect.getsource(fn))
        definition = tree.body[0]
        if 'iterate_batches' not in sig.parameters:
            calls = [n for n in ast.walk(definition) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                     and n.func.id.startswith('iterate_') and callable(getattr(module, n.func.id, None))]
            if not calls:
                continue
            original_name = calls[0].func.id
            alias = '_bistro_original_' + original_name
            setattr(module, alias, getattr(module, original_name))
            for call in calls:
                if call.func.id == original_name:
                    call.func.id = 'iterate_batches'
            definition.args.kwonlyargs.append(ast.arg(arg='iterate_batches'))
            definition.args.kw_defaults.append(ast.Name(id=alias, ctx=ast.Load()))
        from .instruments_mlx import instrument
        instrument(tree, module)
        exec(compile(ast.fix_missing_locations(tree), inspect.getfile(fn), 'exec'), module.__dict__)
        setattr(trainer, name, wrap(getattr(module, fn.__name__)))


def torch_ready(trainer, tokenizer, emit):
    import torch
    from transformers import TrainerCallback
    backend = str(trainer.args.device.type)
    gov = TrainingGovernor(backend)
    original_train = trainer.train
    original_step = trainer.training_step
    loader = {'rows': len(trainer.train_dataset), 'batches': 0, 'rows_seen': 0, 'batch_size': trainer.args.per_device_train_batch_size,
              'grad_accum': trainer.args.gradient_accumulation_steps, 'order_restored': False}
    if 'ref' in getattr(trainer.model, 'peft_config', {}):
        save_adapter = trainer.model.save_pretrained
        def save(folder, *a, **kw):
            kw.setdefault('selected_adapters', [k for k in trainer.model.peft_config if k != 'ref'])
            return save_adapter(folder, *a, **kw)
        trainer.model.save_pretrained = save
    # Run the same processed rows and collator the trainer uses, longest first.
    indices = sorted(range(len(trainer.train_dataset)), key=lambda i: _length(trainer.train_dataset[i]), reverse=True)
    trainables = {n: p.detach().clone() for n, p in trainer.model.named_parameters() if p.requires_grad}
    trainer.create_optimizer_and_scheduler(max(1, trainer.args.max_steps))
    optimizer_state = copy.deepcopy(trainer.optimizer.state_dict())
    rng = torch.get_rng_state()
    mps_rng = torch.mps.get_rng_state() if backend == 'mps' else None
    cuda_rng = torch.cuda.get_rng_state() if (backend == 'cuda' and torch.cuda.is_available()) else None
    scaler = getattr(getattr(trainer, 'accelerator', None), 'scaler', None)
    use_scaler = bool(scaler is not None and callable(getattr(scaler, 'is_enabled', None)) and scaler.is_enabled())
    scaler_state = copy.deepcopy(scaler.state_dict()) if use_scaler else None
    while True:
        batch_size = trainer.args.per_device_train_batch_size
        items = [trainer.train_dataset[i] for i in indices[:batch_size]]
        batch = trainer.data_collator(items)
        trainer.current_gradient_accumulation_steps = 1
        try:
            trainer.training_step(trainer.model, batch)
            if use_scaler:
                scaler.step(trainer.optimizer)
                scaler.update()
            else:
                trainer.optimizer.step()
            sample = gov.check()
            emit('preflight', memory=sample, loader=dict(loader), longest_tokens=max((_length(x) for x in items), default=0),
                 basis='measured', text='Longest batch: forward, backward and optimizer update')
            break
        except Exception as e:
            if not _oom(e) or batch_size <= 1:
                raise
            trainer.args.per_device_train_batch_size = max(1, batch_size // 2)
            trainer.args.gradient_accumulation_steps *= 2
            emit('recovery', phase='preflight', batch_size=trainer.args.per_device_train_batch_size,
                 grad_accum=trainer.args.gradient_accumulation_steps, text=str(e))
        finally:
            with torch.no_grad():
                for n, p in trainer.model.named_parameters():
                    if n in trainables:
                        p.copy_(trainables[n])
            trainer.optimizer.load_state_dict(optimizer_state)
            trainer.optimizer.zero_grad(set_to_none=True)
            if use_scaler and scaler_state is not None:
                scaler.load_state_dict(scaler_state)
            torch.set_rng_state(rng)
            if mps_rng is not None:
                torch.mps.set_rng_state(mps_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state(cuda_rng)
            if backend == 'mps': torch.mps.empty_cache()
            if backend == 'cuda' and torch.cuda.is_available(): torch.cuda.empty_cache()
    del trainables, optimizer_state
    trainer.current_gradient_accumulation_steps = trainer.args.gradient_accumulation_steps

    def training_step(model, inputs, *a, **kw):
        r = original_step(model, inputs, *a, **kw)
        loader.update(batches=loader['batches'] + 1,
                      rows_seen=loader['rows_seen'] + len(next(iter(inputs.values()))),
                      batch_size=trainer.args.per_device_train_batch_size, grad_accum=trainer.args.gradient_accumulation_steps)
        return r
    trainer.training_step = training_step
    safe_checkpoint = {'path': ''}
    class Memory(TrainerCallback):
        def on_train_begin(self, args, state, control, **kw):
            trainer._save_checkpoint(trainer.model, trial=None)
            safe_checkpoint['path'] = str(Path(args.output_dir) / f'checkpoint-{state.global_step}')
            emit('checkpoint', step=int(state.global_step), path=safe_checkpoint['path'], optimizer=True, reason='recovery baseline')
        def on_save(self, args, state, control, **kw):
            safe_checkpoint['path'] = str(Path(args.output_dir) / f'checkpoint-{state.global_step}')
        def on_log(self, args, state, control, logs=None, **kw):
            if logs and 'loss' in logs:
                emit('memory', step=int(state.global_step), memory=gov.sample(), loader=dict(loader))
        def on_step_end(self, args, state, control, **kw):
            gov.check(clear=True)
    trainer.add_callback(Memory())

    def train(*a, **kw):
        retries = 0
        while True:
            try:
                return original_train(*a, **kw)
            except Exception as e:
                if not _oom(e): raise
                if isinstance(e, TrainingPressure):  # allocator intact at this safe boundary
                    trainer._save_checkpoint(trainer.model, trial=None)
                    ck = str(Path(trainer.args.output_dir) / f'checkpoint-{trainer.state.global_step}')
                    emit('checkpoint', step=int(trainer.state.global_step), path=ck, optimizer=True, reason='memory')
                else:  # a failed allocator operation may have left a partial update
                    ck = safe_checkpoint['path']
                    if not ck:
                        raise TrainingPressure('No committed checkpoint is available after the allocation failure.') from e
                bs = trainer.args.per_device_train_batch_size
                if bs <= 1 or retries >= 2:
                    raise TrainingPressure('Checkpoint saved; the OS reserve still does not fit batch one.') from e
                trainer.args.per_device_train_batch_size = max(1, bs // 2)
                trainer.args.gradient_accumulation_steps *= 2
                trainer._train_batch_size = trainer.args.per_device_train_batch_size
                retries += 1
                if backend == 'mps': torch.mps.empty_cache()
                if backend == 'cuda' and torch.cuda.is_available(): torch.cuda.empty_cache()
                a, kw = (), {'resume_from_checkpoint': ck}
                emit('recovery', step=int(trainer.state.global_step), batch_size=trainer.args.per_device_train_batch_size,
                     grad_accum=trainer.args.gradient_accumulation_steps, text='Checkpoint saved; retrying with half the batch')
    trainer.train = train
