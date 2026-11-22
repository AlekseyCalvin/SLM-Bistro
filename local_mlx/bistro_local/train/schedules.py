"""The update's actual rate, indexed from zero; no per-curve normalisation."""
from __future__ import annotations

import math


FLOOR_NAMES = {'cosine', 'linear', 'rex', 'poly', 'warmup_stable_decay',
               'cosine_annealing_with_warmup', 'cosine_annealing_with_warm_restart'}


def floor_supported(name, fw='torch'):
    return str(name).split()[0].lower() in ({'cosine', 'linear'} if fw == 'mlx' else FLOOR_NAMES)


def validate_floor(lr, floor):
    lr, floor = float(lr), float(floor or 0)
    if not math.isfinite(lr) or not math.isfinite(floor) or lr <= 0 or floor < 0 or floor > lr:
        raise ValueError('The minimum learning rate must be between zero and the positive peak rate.')
    return floor


def mlx_rate(step, name, steps, warmup=0, lr=1., ops=None, min_lr=0.):
    """Same expression for a Python scalar and an MLX schedule array."""
    minimum = min if ops is None else ops.minimum
    maximum = max if ops is None else ops.maximum
    cos = math.cos if ops is None else ops.cos
    warmup = min(max(0, int(warmup)), max(0, steps - 1))
    t = minimum(maximum(step - warmup, 0), max(1, steps - warmup))
    if name == 'cosine':
        decay = min_lr + (lr - min_lr) * .5 * (1 + cos(math.pi * t / max(1, steps - warmup)))
    elif name == 'linear':
        decay = min_lr + (lr - min_lr) * (1 - t / max(1, steps - warmup))
    elif name == 'constant':
        decay = lr
    else:
        raise ValueError(f'MLX schedule {name!r} is not supported.')
    if not warmup:
        return decay
    rising = lr * step / warmup
    return (rising if step < warmup else decay) if ops is None else ops.where(step < warmup, rising, decay)


def build_mlx(config):
    import mlx.core as mx
    b = config['bistro']
    floor = validate_floor(b['lr'], b.get('min_lr')) if floor_supported(b['name'], 'mlx') else 0
    return lambda step: mlx_rate(step, b['name'], b['steps'], b['warmup'], b['lr'], mx, floor)


def build_torch(opt, name, lr, steps, warmup_ratio=0., min_lr=0.):
    """One constructor for local training and the preview, including the decay floor."""
    from bistro.optimizers import build_lr_scheduler
    import torch
    name = str(name).split()[0].lower()
    floor = validate_floor(lr, min_lr)
    steps = max(1, int(steps))
    warm = max(0, min(steps - 1, int(steps * float(warmup_ratio))))
    if name in ('cosine', 'linear'):
        def rate(step):
            if warm and step < warm:
                return step / warm
            t = min(1., max(0., (step - warm) / max(1, steps - warm)))
            decay = .5 * (1 + math.cos(math.pi * t)) if name == 'cosine' else 1 - t
            return floor / lr + (1 - floor / lr) * decay
        return torch.optim.lr_scheduler.LambdaLR(opt, rate)
    if name == 'cosine_annealing_with_warm_restart':
        return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=max(1, steps // 2), eta_min=floor)
    if name in FLOOR_NAMES:
        import pytorch_optimizer as po
        cls = po.load_lr_scheduler(name)
        if name == 'rex':
            return cls(opt, total_steps=steps, max_lr=lr, min_lr=floor)
        if name == 'warmup_stable_decay':
            decay = max(1, steps // 4)
            return cls(opt, num_warmup_steps=warm, num_stable_steps=max(0, steps - warm - decay),
                       num_decay_steps=decay, min_lr_ratio=floor / lr)
        if name == 'poly':
            return cls(opt, t_max=steps, max_lr=lr, min_lr=floor, warmup_steps=warm)
        return cls(opt, first_cycle_steps=steps, max_lr=lr, min_lr=floor, warmup_steps=warm)
    if floor:
        raise ValueError(f'{name} has no editable decay floor. Set the minimum rate to zero or choose a decay schedule.')
    return build_lr_scheduler(opt, name, lr, steps, warmup_ratio)


def install_torch(s):
    from bistro import trainer as T
    original = T.build_custom_optimizer_and_scheduler
    def construct(*a, **kw):
        opt, _, summary = original(*a, **kw)
        return opt, build_torch(opt, kw['scheduler_name'], kw['learning_rate'], kw['total_steps'],
                                kw['warmup_ratio'], s.get('min_lr', 0) if floor_supported(kw['scheduler_name']) else 0), summary
    T.build_custom_optimizer_and_scheduler = construct


def curves(payload):
    from . import methods as Mt
    s = {**Mt.defaults(), **(payload.get('spec') or {})}
    from .facts import framework
    fw = payload.get('fw') or payload.get('framework') or framework(s)
    steps = max(1, min(100000, int(payload.get('steps') or s.get('max_steps') or 120)))
    warm = float(payload.get('warmup', s.get('warmup', 0)))
    lr = float(payload.get('learning_rate', s.get('learning_rate', 1.)))
    floor = validate_floor(lr, payload.get('min_lr', s.get('min_lr', 0)))
    # Keep the curve bounded, but preserve step positions and use the *real*
    # total for construction (the old endpoint silently shortened long runs).
    indices = sorted(set([0, steps - 1] + [round(i * (steps - 1) / min(399, max(1, steps - 1))) for i in range(min(400, steps))]))
    out, errors, classes = {}, {}, {}
    if fw == 'mlx':
        names = ['cosine', 'linear', 'constant']
        for name in names:
            out[name] = [mlx_rate(i, name, steps, round(warm * steps), lr, min_lr=floor if floor_supported(name, fw) else 0) for i in indices]
            classes[name] = 'bistro_local.train.schedules.mlx_rate'
    elif fw == 'torch':
        import torch
        from bistro.optimizers import SCHEDULER_CHOICES
        for label in SCHEDULER_CHOICES:
            name = label.split()[0].lower()
            try:
                opt = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))], lr=lr)
                sched = build_torch(opt, name, lr, steps, warm, floor if floor_supported(name, fw) else 0)
                ys = []
                selected = set(indices)
                for i in range(steps):
                    if i in selected:
                        ys.append(float(opt.param_groups[0]['lr']))
                    opt.step()
                    sched.step()
                out[name] = ys
                classes[name] = type(sched).__name__
            except Exception as exc:
                out[name] = {'error': str(exc)}
                errors[name] = str(exc)
    else:
        raise ValueError('Choose torch or mlx for the schedule.')
    return {'steps': steps, 'warmup': warm, 'framework': fw, 'learning_rate': lr,
            'min_lr': floor, 'floor_support': {name: floor_supported(name, fw) for name in out},
            'indices': indices, 'curves': out, 'classes': classes, 'errors': errors,
            'basis': 'actual scheduler' if fw == 'torch' else 'shared run/preview expression',
            'index_basis': 'zero-based optimizer update; value used before optimizer.step'}
