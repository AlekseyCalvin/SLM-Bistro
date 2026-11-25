"""mlx-lm-lora with optimizer checkpoints.

mlx-lm-lora writes adapter weights only, so a run resumed from one of its checkpoints starts with a fresh optimizer.
This entry runs its command line unchanged and adds two things around it:

- beside every `…adapters.safetensors` it saves, the optimizer state (moments, step count, schedule position) as
  `…optimizer.safetensors` when `$BISTRO_MLX_SAVE_OPT` is 1;
- when `$BISTRO_MLX_OPT_STATE` names such a file, each optimizer starts from it (MLX fills in whatever is missing).

Data order restarts on a resumed run: mlx-lm-lora's loaders have no skip.
"""
from __future__ import annotations

import os
import ast
import inspect
import sys

TAIL = "adapters.safetensors"


def install() -> None:
    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_unflatten
    from .compat import install_remote_code, reset_prompt_cache
    from .optimizers import build
    import mlx_lm.utils as lm_utils

    install_remote_code()
    # mlx-lm's tokenizer options must be passed in its tokenizer_config dict.
    load0, tok0 = lm_utils.load, lm_utils.load_tokenizer
    def load(*a, **kw):
        kw['tokenizer_config'] = {**(kw.get('tokenizer_config') or {}), 'trust_remote_code': True}
        kw['trust_remote_code'] = True
        loaded = load0(*a, **kw)
        if run_spec:
            from .encoding import configure_tokenizer
            configure_tokenizer(loaded[1], run_spec)
        trainer._bistro_tokenizer = loaded[1]
        return loaded
    def tokenizer(*a, **kw):
        a = list(a)
        config = a[1] if len(a) > 1 else kw.pop('tokenizer_config_extra', None)
        config = {**(config or {}), 'trust_remote_code': True}
        if len(a) > 1:
            a[1] = config
        else:
            kw['tokenizer_config_extra'] = config
        return tok0(*a, **kw)
    lm_utils.load, lm_utils.load_tokenizer = load, tokenizer
    import mlx_lm_lora.train as trainer
    import mlx_lm_lora.utils as utils
    from pathlib import Path
    import json
    from .. import mlx_compat

    mlx_compat.install_tokenizer_fallback()
    spec_file = os.environ.get('BISTRO_TRAIN_SPEC')
    run_spec = json.loads(Path(spec_file).read_text()) if spec_file else None
    if run_spec:
        from .encoding import install_mlx_policy, install_mlx_targets
        from .schedules import build_mlx
        install_mlx_policy(trainer, run_spec)
        install_mlx_targets(utils, run_spec)
        schedule0 = trainer.build_schedule
        trainer.build_schedule = lambda cfg: build_mlx(cfg) if cfg.get('bistro') else schedule0(cfg)
    trainer.load = utils.load = load
    trainer.load_tokenizer = tokenizer
    from_pretrained0 = utils.from_pretrained
    def from_pretrained(*a, **kw):
        # Inspect the loaded graph as well as config: mixed/per-module quantization
        # need not have a single top-level bit width.
        source = kw.get('model') or (a[0] if a else '')
        from pathlib import Path
        import json
        cfg_file = Path(str(source)).expanduser() / 'config.json'
        if not cfg_file.is_file():
            from huggingface_hub import hf_hub_download
            cfg_file = Path(hf_hub_download(str(source), 'config.json'))
        cfg = json.loads(cfg_file.read_text())
        mlx_compat.install(cfg)
        if cfg.get('quantization') or cfg.get('quantization_config'):
            kw['quantized_load'] = None
            print('Training adapters on quantized weights as loaded; no requantization', flush=True)
        elif kw.get('quantized_load') and kw['quantized_load'].get('mode', 'affine') == 'affine':
            # train.py hard-codes g128; utils.py's g64 default also admits 576-wide SmolLM2 layers.
            kw['quantized_load'] = {**kw['quantized_load'], 'group_size': 64}
        loaded = from_pretrained0(*a, **kw)
        if spec_file:
            model = loaded[0]
            quantized = [m for _, m in model.named_modules() if hasattr(m, 'bits') and hasattr(m, 'scales')]
            widths = {int(m.bits) for m in quantized}
            floating = [(n, p) for n, p in tree_flatten(model.parameters())
                        if mx.issubdtype(p.dtype, mx.floating) and not any(x in n for x in ('lora_', '.scales', '.biases'))]
            dtype = str(floating[0][1].dtype).replace('mlx.core.', '') if floating else 'bfloat16'
            scheme = 'q' + str(next(iter(widths))) if len(widths) == 1 else 'mixed' if widths else dtype
            from ..statefiles import write
            write(Path(spec_file).parent / 'trained-precision.json', {
                'scheme': scheme, 'dtype': dtype, 'basis': 'live MLX training weights',
                'quantization': {'bits': next(iter(widths)), 'group_size': int(quantized[0].group_size)} if len(widths) == 1 else {}})
        return loaded
    trainer.from_pretrained = utils.from_pretrained = from_pretrained
    ref0 = trainer.load_reference_model
    def reference(args):
        return None if getattr(args, 'bistro_ref_free', False) else ref0(args)
    trainer.load_reference_model = reference
    # Imported references in all preference/online trainers must receive the same reset.
    for name, module in list(sys.modules.items()):
        if name.startswith('mlx_lm_lora.') and hasattr(module, 'reset_prompt_cache'):
            module.reset_prompt_cache = reset_prompt_cache
        if name.startswith('mlx_lm_lora.') and hasattr(module, 'grad_checkpoint'):
            checkpoint0 = module.grad_checkpoint
            def checkpoint(layer, _original=checkpoint0):
                cls = type(layer)
                if not cls.__dict__.get('_bistro_grad_checkpoint'):
                    _original(layer)
                    cls._bistro_grad_checkpoint = True
            module.grad_checkpoint = checkpoint

    def make_optimizer(args, lr):
        cfg = (args.optimizer_config or {}).get(args.optimizer.lower(), {})
        return build(args.optimizer, lr, cfg)
    trainer._bistro_build_optimizer = make_optimizer
    # Replace only the upstream three-name factory, leaving every method's dispatch intact.
    tree = ast.parse(inspect.getsource(trainer.train_model))
    fn = tree.body[0]
    replacement = ast.parse('opt = _bistro_build_optimizer(args, lr)').body[0]
    kept = []
    for node in fn.body:
        target = node.targets[0].id if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) else ''
        if target in ('optimizer_config', 'opt_class'):
            continue
        kept.append(replacement if target == 'opt' else node)
    fn.body = kept
    exec(compile(ast.fix_missing_locations(tree), inspect.getfile(trainer), 'exec'), trainer.__dict__)

    made: list = []
    resume = os.environ.get("BISTRO_MLX_OPT_STATE") or ""
    saved = mx.load(resume) if resume and os.path.exists(resume) else {}
    multi = getattr(optim, "MultiOptimizer", None)
    init0 = optim.Optimizer.__init__

    def __init__(self, *a, **k):
        init0(self, *a, **k)
        if multi is not None and isinstance(self, multi):
            return
        i = len(made)
        made.append(self)
        mine = [(key[len(f"o{i}."):], v) for key, v in saved.items() if key.startswith(f"o{i}.")]
        if mine:   # before the trainer captures `optimizer.state`; `init` keeps what is here and adds the rest
            self._state = tree_unflatten(mine)
            self._initialized = False
            print(f"Optimizer state restored from {resume} (step {int(self._state['step'].item()) if 'step' in self._state else '?'})",
                  flush=True)
    optim.Optimizer.__init__ = __init__

    save0 = mx.save_safetensors
    saved_at = {}

    def save(file, arrays, metadata=None):
        name = str(file)
        # Upstream saves a rolling and a numbered copy at every interval. Keep
        # numbered intermediate checkpoints and the rolling file only at the end.
        frame = sys._getframe(1)
        while frame is not None and not ('it' in frame.f_locals and hasattr(frame.f_locals.get('args'), 'iters')):
            frame = frame.f_back
        args, it = (frame.f_locals.get('args'), frame.f_locals.get('it')) if frame else (None, None)
        iteration = None
        if name.endswith(TAIL) and args is not None and it is not None:
            from pathlib import Path
            from .memory import CHECKPOINT
            numbered = Path(name).name != TAIL
            if (not numbered and it < args.iters) or (numbered and it == args.iters):
                return
            if CHECKPOINT:
                iteration = CHECKPOINT['segment_start'] + it // CHECKPOINT['current_accum'] * CHECKPOINT['original_accum']
            if numbered and iteration is not None:
                name = str(Path(name).with_name(f'{iteration:07d}_' + TAIL))
                file = name
        step = int(made[0].step.item()) if made and name.endswith(TAIL) else None
        if step is not None and saved_at.get(name) == step:
            return
        save0(file, arrays, metadata) if metadata is not None else save0(file, arrays)
        if step is not None:
            saved_at[name] = step
        if name.endswith(TAIL) and made and os.environ.get("BISTRO_MLX_SAVE_OPT") == "1":
            flat = {}
            for i, o in enumerate(made):
                flat.update({f"o{i}.{k}": v for k, v in tree_flatten(o.state) if isinstance(v, mx.array)})
            if flat:
                save0(name[:-len(TAIL)] + "optimizer.safetensors", flat)
        if iteration is not None:
            from .memory import event, CHECKPOINT
            event('checkpoint', step=CHECKPOINT['base'] + iteration // CHECKPOINT['original_accum'], iteration=iteration,
                  path=name, optimizer=os.path.exists(name[:-len(TAIL)] + 'optimizer.safetensors'), final=not numbered)
    mx.save_safetensors = save
    from .memory import install_mlx
    install_mlx(trainer, made)


if __name__ == "__main__":
    install()
    from mlx_lm_lora.train import main
    main()
