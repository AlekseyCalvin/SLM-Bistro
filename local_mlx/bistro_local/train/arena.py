"""Small, identified CPU optimizer experiments; never substitute a different optimizer."""
from __future__ import annotations

import math

DOMAINS = {'rosenbrock': ([-1.8, 1.8], [-.8, 2.2], [-1.4, 1.6], [[1., 1.]]),
           'rastrigin': ([-2.2, 2.2], [-2.2, 2.2], [-1.75, 1.65], [[0., 0.]]),
           'beale': ([-1.5, 4.], [-1.5, 2.], [-1., 1.5], [[3., .5]]),
           'saddle_valley': ([-1.5, 2.5], [-2., 2.], [1., .02], [[1., math.sqrt(.35 / .3)], [1., -math.sqrt(.35 / .3)]])}


def objective(p, surface, ops):
    x, y = p.reshape(-1)[0], p.reshape(-1)[1]
    if surface == 'rastrigin':
        return 20 + x*x - 10*ops.cos(2*math.pi*x) + y*y - 10*ops.cos(2*math.pi*y)
    if surface == 'beale':
        return (1.5-x+x*y)**2 + (2.25-x+x*y*y)**2 + (2.625-x+x*y*y*y)**2
    if surface == 'saddle_valley':
        return .4*(x-1)**2 - .35*y*y + .15*((x-1)**4+y**4) + 1
    return (1-x)**2 + 50*(y-x*x)**2


def run(payload):
    from .optimizers import metadata
    s = dict(payload.get('spec') or {})
    fw = payload.get('fw') or s.get('framework') or 'torch'
    surface = str(payload.get('surface') or 'rosenbrock')
    if surface not in DOMAINS:
        raise ValueError('Choose one of the four documented arena surfaces.')
    lr = float(s.get('learning_rate', payload.get('lr', .015)))
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError('Arena learning rate must be positive and finite.')
    steps = max(1, min(250, int(payload.get('steps', 90))))
    wd, clip = float(s.get('weight_decay', 0)), float(s.get('max_grad_norm', 0))
    central, wrapper = bool(s.get('grad_central')), str(s.get('meta_wrapper') or 'none')
    chosen = str(s.get('optimizer') or (payload.get('opts') or ['adamw'])[0])
    params = dict(s.get('optimizer_params') or {})
    # MLX constructors execute on CPU here; no training model is loaded.
    if fw == 'mlx':
        import mlx.core as mx
        mx.set_default_device(mx.cpu)
    rows = {r['id']: r for r in metadata(fw)}
    names = [('selected', chosen), ('baseline', 'adamw')]
    result = []
    for role, name in names:
        row = rows.get(name)
        if row is None or not row['supports']['train']:
            raise ValueError(f'{name}: ' + (row['supports']['reason'] if row else 'optimizer is not installed'))
        supports = row['supports']
        if clip and not supports['clip'] or central and not supports['centralize'] or wrapper != 'none' and wrapper.lower() not in [w.lower() for w in supports['wrappers']]:
            raise ValueError(f'{name} does not support the selected clipping, centralisation or wrapper protocol.')
        override = dict(params) if role == 'selected' else {}
        keys = {p['key'] for p in row['params']}
        if set(override) - keys or set(override) & {'lr', 'learning_rate'}:
            raise ValueError(f'{name}: use its documented constructor fields and the common learning-rate control.')
        if wd and 'weight_decay' not in keys:
            raise ValueError(f'{name} has no weight-decay constructor setting; set weight decay to zero.')
        if wd and 'weight_decay' in override and float(override['weight_decay']) != wd:
            raise ValueError('Use one weight-decay value for both training and the comparison.')
        if 'weight_decay' in keys:
            override.setdefault('weight_decay', wd)
        _, _, start, minima = DOMAINS[surface]
        points, losses, terminated = [], [], ''
        if fw == 'torch':
            import torch
            from bistro.optimizers import build_custom_optimizer_and_scheduler
            class Plane(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.weight = torch.nn.Parameter(torch.tensor([start], dtype=torch.float32))
            model = Plane()
            opt, _, summary = build_custom_optimizer_and_scheduler(model, name, lr, wd, steps, 0, 'constant',
                meta_wrapper=wrapper, use_gc=central, optimizer_params=override)
            if wrapper != 'none' and type(opt).__name__.lower() != wrapper.lower():
                raise ValueError('The requested wrapper could not be constructed; no unwrapped comparison was used.')
            actual = type(opt).__module__ + '.' + type(opt).__name__
            for i in range(steps + 1):
                p = model.weight.detach().flatten().tolist()
                loss = objective(model.weight, surface, torch)
                if not math.isfinite(float(loss.detach())) or not all(map(math.isfinite, p)):
                    terminated = 'Non-finite objective; trajectory stopped.'
                    break
                points.append(p); losses.append(float(loss.detach()))
                if i == steps:
                    break
                opt.zero_grad(); loss.backward()
                if clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                opt.step()
        elif fw == 'mlx':
            from .optimizers import build
            import mlx.core as mx
            p = mx.array([start], dtype=mx.float32)
            opt = build(name, lr, override)
            actual = type(opt).__module__ + '.' + type(opt).__name__
            fn = mx.value_and_grad(lambda q: objective(q, surface, mx))
            for i in range(steps + 1):
                loss, grad = fn(p)
                mx.eval(p, loss, grad)
                xy = p.reshape(-1).tolist()
                if not math.isfinite(float(loss)) or not all(map(math.isfinite, xy)):
                    terminated = 'Non-finite objective; trajectory stopped.'
                    break
                points.append(xy); losses.append(float(loss))
                if i == steps:
                    break
                p = opt.apply_gradients({'weight': grad}, {'weight': p})['weight']
                mx.eval(p, opt.state)
            summary = type(opt).__name__
        else:
            raise ValueError('Choose torch or mlx for the arena.')
        result.append({'id': name, 'role': role, 'label': row['label'], 'class': actual, 'framework': fw,
            'params': override, 'learning_rate': lr, 'weight_decay': wd, 'clip': clip,
            'centralize': central, 'wrapper': wrapper, 'points': points, 'losses': losses,
            'initial_loss': losses[0], 'final_loss': losses[-1], 'updates': len(points)-1,
            'distance_to_minimum': min(math.dist(points[-1], m) for m in minima), 'termination': terminated,
            'summary': summary})
    xr, yr, start, minima = DOMAINS[surface]
    return {'framework': fw, 'device': 'cpu', 'surface': surface, 'domain': {'x': xr, 'y': yr},
            'start': start, 'minima': minima, 'steps': steps, 'trajectories': result,
            'basis': 'actual optimizer updates on an analytic two-coordinate objective; constant current learning rate'}
