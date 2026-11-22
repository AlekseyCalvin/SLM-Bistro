"""Replay P4b checks: python -m bistro_local.train.p4b_checks [syntax|cpu|graph|gpu].

GPU mode runs real two-update jobs on MPS and quantized MLX. Each child owns the
shared GPU lease. Scratch is scoped to _test/p4b; existing caches are read only.
"""
from __future__ import annotations

import gc
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def say(text):
    print('PASS ' + text, flush=True)


def syntax():
    here = Path(__file__).resolve().parent
    web = here.parent / 'web/js'
    javascript = [web/'atelier.js', *[web/'atelier'/f'{n}.js' for n in
                  ('arena','objective','pages','params','schedule','style','tower')]]
    for path in javascript:
        subprocess.run(['node','--check',str(path)], check=True)
    python = ('__main__','api','arena','encoding','facts','lengths','methods','p4b_checks','schedules','selection','spec')
    for name in python:
        path=here/f'{name}.py'
        compile(path.read_text(),str(path),'exec')
    say('syntax: 8 owned JavaScript modules; all 11 changed Python modules')


def cpu():
    from . import methods as Mt
    from . import schedules as SC
    from .selection import mask_rows, selected, validate_cells
    s = {**Mt.defaults(), 'layers': {'start': 0, 'end': 2}, 'target_modules': ['self_attn.q_proj'], 'lora_r': 4,
         'module_mask': [{'block': 0, 'module': 'self_attn.q_proj', 'train': False},
                         {'block': 2, 'module': 'self_attn.k_proj', 'train': True}]}
    assert not selected(s, 0, 'self_attn.q_proj', 3)
    assert selected(s, 1, 'self_attn.q_proj', 3)
    assert selected(s, 2, 'self_attn.k_proj', 3)
    for invalid in (s['module_mask'] * 2, [{'block': -1, 'module': 'x', 'train': True}], [{'block': 1, 'module': 'x', 'train': 'false'}]):
        try: mask_rows(invalid)
        except ValueError: pass
        else: raise AssertionError('Malformed mask admitted')
    try: validate_cells(s, [(0, 'self_attn.q_proj')])
    except ValueError: pass
    else: raise AssertionError('Missing graph cell admitted')
    say('mask validation: override outside base range, exclusion, duplicate/type/bounds rejection')

    import torch
    from .arena import run as arena
    base = {'optimizer': 'torch_sgd', 'learning_rate': 1e-6, 'optimizer_params': {'momentum': .8},
            'weight_decay': .02, 'max_grad_norm': 1., 'meta_wrapper': 'none'}
    got = arena({'fw': 'torch', 'steps': 4, 'spec': base})
    assert [t['id'] for t in got['trajectories']] == ['torch_sgd', 'adamw']
    t = got['trajectories'][0]
    assert t['learning_rate'] == 1e-6 and t['params']['momentum'] == .8 and t['updates'] == 4
    assert len(t['points']) == len(t['losses']) == 5
    adam = arena({'fw': 'torch', 'steps': 4, 'spec': {**base, 'optimizer':'adamw', 'learning_rate':.01, 'optimizer_params':{'betas':[.1,.5]}}})
    assert [t['role'] for t in adam['trajectories']] == ['selected','baseline']
    assert adam['trajectories'][0]['params']['betas'] == [.1,.5] and 'betas' not in adam['trajectories'][1]['params']
    for patch in ({'max_grad_norm': 0}, {'weight_decay': 1}, {'grad_central': True}, {'optimizer_params': {'momentum': 0}}):
        other = arena({'fw': 'torch', 'steps': 4, 'spec': {**base, **patch}})['trajectories'][0]
        assert other['points'] != t['points'], patch
    wrapped = arena({'fw': 'torch', 'steps': 6, 'spec': {**base, 'meta_wrapper': 'Lookahead'}})
    assert wrapped['trajectories'][0]['class'].endswith('.Lookahead')
    for patch in ({'optimizer': 'torch_lbfgs'}, {'optimizer_params': {'not_a_parameter': 1}}):
        try: arena({'fw': 'torch', 'steps': 2, 'spec': {**base, **patch}})
        except ValueError: pass
        else: raise AssertionError('Unsupported arena protocol admitted')
    for surface in ('rastrigin', 'beale', 'saddle_valley'):
        assert arena({'fw': 'torch', 'surface': surface, 'steps': 2, 'spec': base})['surface'] == surface
    say('Torch arena: real settings change paths; four surfaces; identified baseline; no LR clamp/fallback')

    preview = SC.curves({'fw': 'torch', 'steps': 12, 'learning_rate': .001, 'min_lr': .0001, 'warmup': .2})
    for name, ys in preview['curves'].items():
        if not isinstance(ys, list): continue
        opt = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))], lr=.001)
        sched = SC.build_torch(opt, name, .001, 12, .2, .0001 if SC.floor_supported(name) else 0)
        actual = []
        for _ in range(12):
            actual.append(opt.param_groups[0]['lr']); opt.step(); sched.step()
        assert actual == ys, name
    assert preview['floor_support']['cosine'] and not preview['floor_support']['constant']
    for name in ('cosine', 'linear'):
        assert math.isclose(SC.mlx_rate(12, name, 12, 2, .001, min_lr=.0001), .0001)
    say('schedule preview equals all 12 runnable Torch constructors; floor expression reaches endpoint on MLX')

    # The tokenizer / TRL preparation executes in a clean CPU fact reader,
    # before installing any training entry patches in this process.
    from .facts import worker
    with tempfile.TemporaryDirectory(prefix='p4b-row-') as tmp:
        data = Path(tmp) / 'data.jsonl'
        data.write_text('\n'.join(json.dumps({'messages': [{'role': 'user', 'content': f'Greeting number {i}.'},
            {'role': 'assistant', 'content': 'Welcome to the workshop. ' * (i+1)}]}) for i in range(9)))
        request = {'dataset': str(data), 'model': 'HuggingFaceTB/SmolLM2-135M', 'method': 'sft', 'max_length': 4096}
        for fw in ('torch', 'mlx'):
            row = worker('row', {**request, 'row': 8, 'fw': fw})
            seq = row['items'][0]['sequences'][0]
            assert row['total_rows'] == 9 and row['row'] == 8 and row['tokens'] == len(seq['token_ids']) == seq['tokens']
            assert 'workshop' in row['formatted_text'] and not row['dropped']
            cut = worker('row', {**request, 'row': 8, 'fw': fw, 'max_length': 12, 'truncation': 'keep_end'})
            assert cut['tokens'] == 12
            drop = worker('row', {**request, 'row': 8, 'fw': fw, 'max_length': 12, 'truncation': 'drop'})
            assert drop['dropped'] and drop['tokens'] == 0
        say('exact reader: row 9/9 beyond inspect sample; Torch/MLX token ids/counts, template, keep-end and drop')
        pairs = Path(tmp) / 'pairs.jsonl'
        pairs.write_text(json.dumps({'prompt':'Greet a visitor.', 'chosen':'Welcome to the workshop.', 'rejected':'Go away.'})+'\n')
        for fw in ('torch', 'mlx'):
            for method in ('dpo', 'orpo'):
                row = worker('row', {'dataset':str(pairs),'model':request['model'],'method':method,'row':0,'fw':fw,'max_length':4096})
                seqs = row['items'][0]['sequences']
                assert [q['label'] for q in seqs] == ['Chosen','Rejected']
                assert row['tokens'] == sum(len(q['token_ids']) for q in seqs)
        say('exact preference reader: DPO/ORPO on both tokenizers, both scored sides and total counts')

    # A small real Transformers architecture proves PEFT injection and budget
    # selection without fetching or allocating a checkpoint.
    from .process import _gpu_lease
    with _gpu_lease():
        from transformers import LlamaConfig, LlamaForCausalLM
        from bistro import trainer as T
        import peft
        from .encoding import install_torch_policy
        from .facts import budget
        model = LlamaForCausalLM(LlamaConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=3,
            num_attention_heads=2, num_key_value_heads=2, vocab_size=32))
        modules = []
        from .selection import graph_cell
        for name, mod in model.named_modules():
            cell = graph_cell(name)
            if cell and isinstance(mod, torch.nn.Linear):
                modules.append({'name': name, 'relative': cell[1], 'layer': cell[0], 'in': mod.in_features,
                                'out': mod.out_features, 'kind': 'attn' if 'self_attn' in name else 'mlp', 'params': mod.weight.numel()})
        facts = {'layers': 3, 'hidden': 16, 'modules': modules, 'extras': [], 'warnings': [], 'quant': None,
                 'config': {'hidden_size': 16, 'intermediate_size': 32, 'vocab_size': 32},
                 'totals': {'params': sum(p.numel() for p in model.parameters()), 'bytes': sum(p.numel()*4 for p in model.parameters())}}
        b = budget({**s, 'model': 'small test architecture', 'target': 'torch:cpu'}, facts=facts,
            host={'total': 16<<30, 'reserve': 2<<30, 'other': 4<<30})
        install_torch_policy(s, lambda *_a, **_k: None)
        model = T._safe_get_peft_model(model, peft.LoraConfig(r=4, lora_alpha=8, target_modules=['q_proj'], task_type='CAUSAL_LM'))
        adapted = [name for name, mod in model.named_modules() if hasattr(mod, 'lora_A')]
        assert len(adapted) == 2 and any('.1.self_attn.q_proj' in n for n in adapted) and any('.2.self_attn.k_proj' in n for n in adapted), adapted
        assert sum(p.numel() for p in model.parameters() if p.requires_grad) == b['trained_params'] == 256
        opt, scheduler, _ = T.build_custom_optimizer_and_scheduler(model=model, optimizer_name='torch_adamw', learning_rate=.001,
            weight_decay=.01, total_steps=3, warmup_ratio=0., scheduler_name='cosine', optimizer_params={})
        before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
        for _ in range(2):
            opt.zero_grad(); ids=torch.tensor([[1,2,3,4]]); model(input_ids=ids, labels=ids).loss.backward(); opt.step(); scheduler.step()
        assert any(not torch.equal(before[n], p) for n, p in model.named_parameters() if n in before)
        del model, opt, scheduler
        gc.collect()
        model = LlamaForCausalLM(LlamaConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=3,
            num_attention_heads=2, num_key_value_heads=2, vocab_size=32))
        model = T._safe_get_peft_model(model, peft.IA3Config(target_modules=['q_proj'], feedforward_modules=[], task_type='CAUSAL_LM'))
        adapted = [name for name, mod in model.named_modules() if hasattr(mod, 'ia3_l')]
        assert len(adapted) == 2 and any('.1.self_attn.q_proj' in n for n in adapted) and any('.2.self_attn.k_proj' in n for n in adapted)
        del model
        gc.collect()
    say('PEFT cell mask: exact two modules, budget equals 256 trainable parameters, two real backward/update steps')


def gpu():
    """Run the final integration separately from the UI, under the shared lease."""
    from . import methods as Mt
    from .spec import check
    from safetensors import safe_open
    import hashlib
    root = Path('/Volumes/soonRICO/bistro_local/_test/p4b')
    if root.exists():
        raise ValueError('P4b scratch already exists; inspect it before a fresh replay.')
    root.mkdir()
    scratch = Path('/tmp/bistro-p4b'); scratch.mkdir(exist_ok=True)
    snapshots = Path.home() / '.cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-135M/snapshots'
    source = next(p for p in snapshots.iterdir() if (p/'model.safetensors').is_file())
    data = scratch/'gpu-data.jsonl'
    data.write_text('\n'.join(json.dumps({'messages': [{'role': 'user', 'content': 'Write a brief greeting.'},
        {'role': 'assistant', 'content': f'Welcome to workshop {i}.'}]}) for i in range(8)))
    env = dict(os.environ, BISTRO_SETTINGS_DIR=str(scratch/'gpu-settings'), BISTRO_LOCAL_ROOT=str(root),
               BISTRO_FAST_DIR=str(scratch/'gpu-fast'), HF_DATASETS_CACHE=str(scratch/'datasets'),
               BISTRO_WORK_DIR=str(scratch/'gpu-work'), TOKENIZERS_PARALLELISM='false', PYTHONDONTWRITEBYTECODE='1')
    env.pop('BISTRO_P1_GPU_LOCK_HELD', None)
    receipts = []
    def command(args, name):
        r = subprocess.run([sys.executable, '-B', '-m', *args], env=env, capture_output=True, text=True, timeout=600)
        (scratch/(name+'.log')).write_text(r.stdout+'\n'+r.stderr)
        if r.returncode:
            raise AssertionError(name + ': ' + (r.stderr+r.stdout)[-3000:])
        return r
    def job(fw, device, model, name):
        spec = {**Mt.defaults(), 'method': 'sft', 'model': str(model), 'data': str(data), 'target': f'{fw}:{device}',
            'adapter': 'lora', 'lora_r': 4, 'lora_alpha': 8, 'lora_dropout': 0., 'batch_size': 1, 'grad_accum': 1,
            'max_steps': 2, 'max_length': 64, 'learning_rate': .0002, 'min_lr': .0001, 'warmup': 0.,
            'scheduler': 'linear', 'optimizer': 'adamw', 'max_grad_norm': 0., 'eval': 'none',
            'save_every': 2, 'keep_optimizer': True, 'name': name, 'output_dir': str(root/'adapters'/name),
            'layers': {'start': 0, 'end': 2}, 'target_modules': ['self_attn.q_proj'],
            'module_mask': [{'block': 0, 'module': 'self_attn.q_proj', 'train': False},
                            {'block': 2, 'module': 'self_attn.k_proj', 'train': True}]}
        s, errors, _ = check(spec, [{'id': f'{fw}:{device}', 'framework': fw, 'device': device, 'name': device, 'kind': 'mlx' if fw == 'mlx' else device}])
        assert not errors, errors
        folder = root/'jobs'/name; folder.mkdir(parents=True)
        (folder/'spec.json').write_text(json.dumps(s))
        command(['bistro_local.train', 'run', str(folder)], name)
        ev = [json.loads(x) for x in (folder/'events.jsonl').read_text().splitlines()]
        assert not [e for e in ev if e['kind'] == 'error'], ev[-5:]
        assert [e['step'] for e in ev if e['kind'] == 'metric' and e.get('loss') is not None] == [1, 2]
        artifacts = [Path(e['path']) for e in ev if e['kind'] == 'artifact' and e.get('role') == 'adapter']
        assert artifacts, ev[-5:]
        p = artifacts[-1]
        f = (p/'adapter_model.safetensors') if fw == 'torch' else p/'adapters.safetensors' if p.is_dir() else p
        if not f.is_file():
            f = next(p.glob('**/adapter_model.safetensors')) if fw == 'torch' else next(p.glob('**/*adapters.safetensors'))
        with safe_open(str(f), framework='numpy') as sf:
            keys = list(sf.keys())
            adapted = [k for k in keys if 'lora_' in k]
            assert len(adapted) == 4, adapted
            assert all('.1.self_attn.q_proj.' in k or '.2.self_attn.k_proj.' in k for k in adapted), adapted
            trained = sum(math.prod(sf.get_slice(k).get_shape()) for k in adapted)
        assert trained == 7680, trained
        from .facts import budget
        assert budget(spec)['trained_params'] == trained
        if fw == 'torch':
            import torch
            states = list(p.glob('**/optimizer.pt')) if p.is_dir() else []
            if (p/'optimizer.pt').exists(): states.append(p/'optimizer.pt')
            assert states
            state = torch.load(states[-1], map_location='cpu', weights_only=False)
            assert math.isclose(state['param_groups'][0]['lr'], .0001), state['param_groups'][0]['lr']
        else:
            with safe_open(str(f.with_name('optimizer.safetensors')), framework='numpy') as sf:
                used_lr = float(sf.get_tensor('o0.learning_rate'))
                assert int(sf.get_tensor('o0.step')) == 2
            from .schedules import mlx_rate
            expected = mlx_rate(1, 'linear', 2, 0, .0002, min_lr=.0001)
            assert math.isclose(used_lr, expected, rel_tol=1e-6), (used_lr, expected)
        receipts.append({'run': name, 'framework': fw, 'updates': 2, 'trainable_params': trained, 'adapter_keys': adapted})
        say(f'{name}: 2 committed updates, exact two selected modules, 7680 adapter parameters')
    try:
        job('torch', 'mps', source, 'p4b-mps')
        for bits in (4, 8):
            converted = root/f'mlx{bits}'
            command(['bistro_local.train.p4b_checks', 'convert', str(source), str(converted), str(bits)], f'convert{bits}')
            before = hashlib.sha256((converted/'model.safetensors').read_bytes()).hexdigest()
            job('mlx', 'gpu', converted, f'p4b-mlx{bits}')
            assert hashlib.sha256((converted/'model.safetensors').read_bytes()).hexdigest() == before
            say(f'{bits}-bit source unchanged after masked adapter training')
        r = command(['bistro_local.train', 'arena', json.dumps({'fw':'mlx', 'steps':5, 'spec': {
            'optimizer':'sgd', 'learning_rate':1e-6, 'optimizer_params':{'momentum':.8}, 'weight_decay':0., 'max_grad_norm':0.}})], 'mlx-arena')
        arena = json.loads(r.stdout.splitlines()[-1])
        assert [t['id'] for t in arena['trajectories']] == ['sgd','adamw']
        assert all(t['updates'] == 5 for t in arena['trajectories'])
        receipts.append({'mlx_arena': arena})
        say('MLX CPU arena: actual SGD momentum and AdamW trajectories, five updates, requested 1e-6 rate')
        (scratch/'gpu-results.json').write_text(json.dumps(receipts, indent=2))
    finally:
        from .process import _gpu_lease
        with _gpu_lease():
            def missing(fn, path, exc):
                if not isinstance(exc, FileNotFoundError): raise exc
            shutil.rmtree(root, onexc=missing)
        say('removed only P4b GPU test conversions and outputs')


def convert(args):
    from .process import _gpu_lease
    with _gpu_lease():
        from mlx_lm.convert import convert as run
        run(args[0], args[1], quantize=True, q_group_size=64, q_bits=int(args[2]), trust_remote_code=True)
        from ..paths import clean_appledouble
        clean_appledouble(Path(args[1]))
    say('MLX conversion under shared accelerator lease')


def graph():
    """Conv1D checkpoint round-trip and admission checks, with no downloads."""
    from .process import _gpu_lease
    with _gpu_lease():
        from bistro import trainer as T
        from transformers import GPT2Config, GPT2LMHeadModel
        import peft
        from .selection import install_torch
        from . import methods as Mt
        from .spec import check
        s = {**Mt.defaults(), 'method':'sft', 'layers': {'start':0,'end':2}, 'target_modules':['attn.c_attn'],
             'module_mask':[{'block':0,'module':'attn.c_attn','train':False},
                            {'block':2,'module':'mlp.c_fc','train':True}]}
        install_torch(s)
        cfg = GPT2Config(n_embd=16, n_layer=3, n_head=2, vocab_size=32, bos_token_id=1, eos_token_id=2)
        model = T._safe_get_peft_model(GPT2LMHeadModel(cfg), peft.LoraConfig(r=4,lora_alpha=8,
            target_modules=['c_attn'],task_type='CAUSAL_LM'))
        names = [n for n,m in model.named_modules() if hasattr(m,'lora_A')]
        assert len(names)==2 and any('.h.1.attn.c_attn' in n for n in names) and any('.h.2.mlp.c_fc' in n for n in names), names
        assert sum(p.numel() for p in model.parameters() if p.requires_grad)==576
        with tempfile.TemporaryDirectory(prefix='p4b-conv1d-') as tmp:
            model.save_pretrained(tmp, safe_serialization=True)
            del model
            gc.collect()
            restored=peft.PeftModel.from_pretrained(GPT2LMHeadModel(cfg),tmp)
            assert [n for n,m in restored.named_modules() if hasattr(m,'lora_A')]==names
            del restored
        targets=[{'id':'torch:cpu','framework':'torch','device':'cpu','kind':'cpu','name':'CPU'}]
        for adapter in ('gpart','gaws','gaws_d'):
            _,errors,_=check({**s,'model':'model','data':'data','target':'torch:cpu','adapter':adapter},targets)
            assert any('checkpoint reader' in e for e in errors)
        _,errors,warnings=check({'method':'sft','model':'model','data':'data','target':'torch:cpu','scheduler':'constant','min_lr':1.},targets)
        assert not errors and any('does not use a decay floor' in w for w in warnings)
    say('Conv1D masks: exact cells and safetensors reload; structured format rejected; inactive floor retained with reason')


if __name__ == '__main__':
    try:
        if sys.argv[1:2] == ['convert']:
            convert(sys.argv[2:])
        elif sys.argv[1:] == ['syntax']:
            syntax()
        elif sys.argv[1:] == ['graph']:
            graph()
        else:
            (gpu if sys.argv[1:] == ['gpu'] else cpu)()
        say('P4b backend battery')
    except Exception:
        import traceback
        traceback.print_exc()
        print('FAIL P4b backend battery', flush=True)
        raise SystemExit(1)
