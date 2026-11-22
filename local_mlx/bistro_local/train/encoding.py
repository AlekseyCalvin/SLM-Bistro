"""One token policy for length inspection and the training children.

MLX's installed dataset module is CPU-only, but its package __init__ imports
Metal. Read that exact file independently; never copy a second tokenizer recipe.
Torch inspection calls TRL's real dataset preparation with no model constructed.
"""
from __future__ import annotations

import importlib.util
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace


@lru_cache(maxsize=1)
def mlx_datasets():
    root = importlib.util.find_spec('mlx_lm_lora')
    file = Path(next(iter(root.submodule_search_locations))) / 'trainer' / 'datasets.py'
    spec = importlib.util.spec_from_file_location('_bistro_mlx_datasets_cpu', file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@lru_cache(maxsize=1)
def mlx_tokenizer_class():
    root = importlib.util.find_spec('mlx_lm')
    file = Path(next(iter(root.submodule_search_locations))) / 'tokenizer_utils.py'
    spec = importlib.util.spec_from_file_location('_bistro_mlx_tokenizer_cpu', file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.TokenizerWrapper


def tokenizer(model, s):
    from transformers import AutoTokenizer
    if s.get('method') == 'vision_sft':
        from transformers import AutoProcessor
        proc = AutoProcessor.from_pretrained(model, trust_remote_code=True)
        tok = getattr(proc, 'tokenizer', None)
        if tok is None:
            raise ValueError('This image processor does not expose its tokenizer for length inspection.')
        configure_tokenizer(tok, s)
        tok._bistro_length_processor = proc
        return tok
    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    configure_tokenizer(tok, s)
    return tok


def configure_tokenizer(tok, s):
    from . import methods as Mt
    import ast
    config = Mt.REPO / 'bistro' / 'config.py'
    fallback = Mt._literal(config, 'CHATML_FALLBACK_TEMPLATE')
    tree = ast.parse(config.read_text())
    class Constants(ast.NodeTransformer):
        def visit_Name(self, node):
            return ast.copy_location(ast.Constant(fallback), node) if node.id == 'CHATML_FALLBACK_TEMPLATE' else node
    presets = {}
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, 'id', '') == 'CHAT_TEMPLATE_PRESETS':
            presets = ast.literal_eval(Constants().visit(node.value))
    donor = s.get('template_repo')
    if donor:
        from transformers import AutoTokenizer
        template = AutoTokenizer.from_pretrained(donor, trust_remote_code=True).chat_template
        if template:
            tok.chat_template = template
    preset = presets.get(s.get('chat_template') or 'auto', {})
    if preset.get('template'):
        tok.chat_template = preset['template']
    elif not getattr(tok, 'chat_template', None):
        tok.chat_template = fallback
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def shape_mlx(rows, s):
    from . import data as D
    if not rows:
        return []
    info = s.get('data_info') or D.detect(list(rows[0]), rows[:8])
    kind, roles = info['kind'], info.get('roles') or {}
    target = 'text' if s['method'] == 'cpt' else D.target_kind(s['method'], kind)
    if not target:
        raise ValueError(f"{s['method']} cannot train on {kind} data.")
    shaped = []
    for r in rows:
        for x in D.reshape(r, kind, roles, target):
            x.pop('prompt_messages', None)
            if target == 'prompt_only':
                x['prompt'] = [{'role': 'user', 'content': x['prompt']}]
            if s['method'] in ('grpo', 'klpo') and 'completion' in x:
                x['answer'] = D.final_answer(x.pop('completion'))
            shaped.append(x)
    return shaped


def encode_mlx(rows, s, tok):
    from . import methods as Mt
    args = SimpleNamespace(train_mode=Mt.BY_ID[s['method']]['backends']['mlx']['train_mode'],
                           mask_prompt=bool(s.get('responses_only')) and s['method'] in ('sft', 'dft'))
    wrapped = tok if type(tok).__name__ == 'TokenizerWrapper' else mlx_tokenizer_class()(tok)
    ds = mlx_datasets().create_dataset(rows, wrapped, args)
    return [ds.process(ds[i]) for i in range(len(ds))]


def torch_shaped(rows, s, tok):
    from datasets import Dataset
    from bistro import data_pipeline as DP
    from . import methods as Mt, torch_hooks as H
    info = s.get('data_info') or {}
    roles = info.get('roles') or {}
    ds = Dataset.from_list(rows)
    method = s['method']
    if method in ('orpo', 'cpo', 'reward', 'kto', 'grpo', 'rloo'):
        target = 'preference' if method in ('orpo', 'cpo', 'reward') else 'unpaired' if method == 'kto' else 'prompt_answer'
        from . import data as D
        detected = info if info.get('kind') else D.detect(list(rows[0]), rows[:8])
        params = {**info, 'data_kind': detected['kind'], 'roles': detected.get('roles') or {},
                  'target': D.target_kind(method, detected['kind']) or target}
        ds, _, _ = H._dataset(target, conversational_prompt=method in ('grpo', 'rloo'))(
            ds, tok, eval_mode='none', params=params)
    elif method == 'prm':
        ds, _, _ = H._prm_dataset(ds, tok, eval_mode='none', params={**info, **s, 'max_length': 1 << 40})
    elif method == 'decision':
        ds, _ = DP.preprocess_for_trl_universal(ds, trainer_type='Decision / Classification', tok=tok)
        items, _ = DP.CPUFastDecisionModel.build_dataset(ds, tok, None)
        ds = Dataset.from_list([{'prompt': x['prompt'], 'completion': x['label']} for x in items])
    else:
        ds, _ = DP.preprocess_for_trl_universal(ds, trainer_type=Mt.BY_ID[method]['backends']['torch']['trainer_type'], tok=tok,
            prompt_col=roles.get('prompt') or roles.get('messages') or roles.get('text') or 'auto',
            response_col=roles.get('completion') or roles.get('chosen') or 'auto',
            rejected_col=roles.get('rejected') or 'auto', system_col=roles.get('system') or 'auto',
            chat_template_mode=s.get('chat_template') or 'auto')
    if method in ('sft', 'dft', 'cpt') and 'messages' in ds.column_names:
        ds, _, _ = DP.render_messages_to_text_dataset(ds, tok, chat_template_mode=s.get('chat_template') or 'auto')
    if method == 'cpt' and 'text' in ds.column_names:
        ds, _ = DP.chunk_documents_for_cpt(ds, tok, int(s.get('max_length') or 1024), pack=bool(s.get('packing')))
    return ds


def encode_torch(rows, s, tok):
    ds = torch_shaped(rows, s, tok)
    method = s['method']
    if method == 'vision_sft':
        from trl.data_utils import prepare_multimodal_messages
        from PIL import Image
        from io import BytesIO
        from urllib.request import urlopen
        processor = getattr(tok, '_bistro_length_processor', None)
        if processor is None:
            raise ValueError('Load this checkpoint with its image processor to inspect vision token lengths.')
        out = []
        base = Path(str(s.get('data') or s.get('dataset') or '')).expanduser()
        if base.is_file():
            base = base.parent
        def image(value):
            if hasattr(value, 'convert'):
                return value.convert('RGB')
            if isinstance(value, dict):
                if value.get('bytes'):
                    return Image.open(BytesIO(value['bytes'])).convert('RGB')
                value = value.get('path') or value.get('src') or value.get('image')
            if isinstance(value, str) and value.startswith(('http://', 'https://')):
                with urlopen(value, timeout=30) as response:
                    payload = response.read((32 << 20) + 1)
                if len(payload) > 32 << 20:
                    raise ValueError('An image exceeds the 32 MiB length-inspection limit.')
                return Image.open(BytesIO(payload)).convert('RGB')
            path = Path(str(value)).expanduser()
            return Image.open(path if path.is_absolute() else base / path).convert('RGB')
        for row in ds:
            images = [image(x) for x in row.get('images', [])]
            messages = prepare_multimodal_messages(row['prompt'] + row['completion'], images)
            prepared = processor.apply_chat_template(messages, tokenize=True, return_dict=True, add_generation_prompt=False)
            ids = prepared['input_ids'] if isinstance(prepared, dict) or hasattr(prepared, 'keys') else prepared
            if ids and isinstance(ids[0], list):
                ids = ids[0]
            out.append({'input_ids': list(ids)})
        return out
    args = SimpleNamespace(dataset_num_proc=None, dataset_text_field='text', assistant_only_loss=False,
                           max_length=None, truncation_mode='keep_start', shuffle_dataset=False, seed=42)
    if method in ('sft', 'dft', 'cpt', 'decision'):
        from trl import SFTTrainer
        fake = SimpleNamespace(_tokenizer=tok, chat_template=None, completion_only_loss=bool(s.get('responses_only')))
        prepared = SFTTrainer._prepare_dataset(fake, ds, tok, args, False, None, 'length inspection')
        return [dict(x) for x in prepared]
    if method == 'dpo':
        from trl import DPOTrainer
        fake = SimpleNamespace(_tokenizer=tok)
        return [dict(x) for x in DPOTrainer._prepare_dataset(fake, ds, tok, args, 'length inspection')]
    if method == 'reward':
        from trl import RewardTrainer
        return [dict(x) for x in RewardTrainer._prepare_dataset(SimpleNamespace(), ds, tok, args, 'length inspection')]
    if method == 'kto':
        from trl import KTOTrainer
        fake = SimpleNamespace(_tokenizer=tok, calculate_KL=False, desirable_weight=1., undesirable_weight=1.)
        args.per_device_train_batch_size = 2
        return [dict(x) for x in KTOTrainer._prepare_dataset(fake, ds, tok, args, 'length inspection')]
    if method in ('orpo', 'cpo'):
        if method == 'orpo':
            from trl.experimental.orpo import ORPOTrainer as Class
        else:
            from trl.experimental.cpo import CPOTrainer as Class
        from trl.data_utils import maybe_apply_chat_template, maybe_extract_prompt
        fake = object.__new__(Class)
        fake.processing_class, fake.is_encoder_decoder = tok, False
        fake.max_length, fake.max_prompt_length = 1 << 40, 1 << 40
        fake.truncation_mode, fake.label_pad_token_id = 'keep_start', -100
        # tokenize_row has no model dependency for decoder-only text.
        return [fake.tokenize_row(maybe_apply_chat_template(maybe_extract_prompt(dict(x)), tok)) for x in ds]
    if method == 'prm':
        return [dict(x) for x in ds]
    if method in ('grpo', 'rloo'):
        return [{'input_ids': ids} for ids in prompt_tokens(method, [x['prompt'] for x in ds], tok)]
    out = []
    for x in ds:
        prompt = x.get('prompt', '')
        if isinstance(prompt, list):
            ids = tok.apply_chat_template(prompt, add_generation_prompt=True, return_dict=False)
        else:
            ids = tok(prompt)['input_ids']
        if method == 'kto':
            comp = x.get('completion', '')
            eos = tok.eos_token or ''
            full = tok(str(prompt) + comp + ('' if comp.endswith(eos) else eos))['input_ids']
            out.append({'input_ids': full})
        else:
            out.append({'input_ids': ids})
    return out


def prompt_tokens(method, prompts, tok):
    from trl import GRPOTrainer, RLOOTrainer
    cls = GRPOTrainer if method == 'grpo' else RLOOTrainer
    fn = cls._tokenize_prompts
    fn = getattr(fn, '__wrapped__', fn)
    fake = SimpleNamespace(processing_class=tok, _tokenizer=tok, _is_vlm=False,
                           environment_factories=None, tools=None, chat_template=None, chat_template_kwargs={})
    return fn(fake, prompts)[0]


def sequences(row):
    """All model-scored sequences, excluding reward/reference answers and masks."""
    if isinstance(row, tuple):
        return [row[0]]
    if isinstance(row, list):
        return [row]
    if 'prompt_ids' in row and 'chosen_ids' in row:
        return [row['prompt_ids'] + row['chosen_ids'], row['prompt_ids'] + row['rejected_ids']]
    if 'prompt_ids' in row and 'completion_ids' in row:
        return [row['prompt_ids'] + row['completion_ids']]
    for keys in (('chosen_input_ids', 'rejected_input_ids'), ('chosen_ids', 'rejected_ids'), ('chosen', 'rejected'), ('input_ids',), ('prompt',)):
        if all(isinstance(row.get(k), list) for k in keys):
            return [row[k] for k in keys]
    raise ValueError('This method did not expose token sequences; length facts are unavailable.')


def cut(row, limit, policy):
    """Cut token-aligned fields together. Drop removes a whole pair if either side is long."""
    seq = sequences(row)
    if policy == 'drop' and max(map(len, seq), default=0) > limit:
        return None
    sl = slice(-limit, None) if policy == 'keep_end' else slice(None, limit)
    if isinstance(row, list):
        return row[sl]
    if isinstance(row, tuple):
        tokens = row[0]
        if len(row) == 2 and isinstance(row[1], int):
            shift = max(0, len(tokens) - limit) if policy == 'keep_end' else 0
            return (tokens[sl], min(limit, max(0, row[1] - shift)))
        return (tokens[sl], *row[1:])
    out = dict(row)
    if 'prompt_ids' in row and 'chosen_ids' in row:
        # Preserve the shared-prefix representation TRL's DPO collator expects.
        # A long answer can consume all of the prefix under keep_end.
        p = row['prompt_ids']
        shift = max(0, len(p) + max(len(row['chosen_ids']), len(row['rejected_ids'])) - limit) if policy == 'keep_end' else 0
        p = p[min(shift, len(p)):][:limit]
        out['prompt_ids'] = p
        for k in ('chosen_ids', 'rejected_ids'):
            remaining = max(0, limit - len(p))
            out[k] = (row[k][-remaining:] if policy == 'keep_end' else row[k][:remaining]) if remaining else []
        return out
    if 'prompt_ids' in row and 'completion_ids' in row:
        # The completion and the KL baseline share this prompt representation.
        p = row['prompt_ids']
        completion = row['completion_ids']
        shift = max(0, len(p) + len(completion) - limit) if policy == 'keep_end' else 0
        p = p[min(shift, len(p)):][:limit]
        out['prompt_ids'] = p
        remaining = max(0, limit - len(p))
        for k in ('completion_ids', 'KL_completion_ids'):
            if k in row:
                out[k] = (row[k][-remaining:] if policy == 'keep_end' else row[k][:remaining]) if remaining else []
        return out
    for key, value in row.items():
        if isinstance(value, list) and (key.endswith(('input_ids', 'attention_mask', 'labels', 'mask')) or key in ('chosen', 'rejected', 'chosen_ids', 'rejected_ids', 'prompt')):
            out[key] = value[sl]
    for prefix in ('chosen', 'rejected'):
        key = prefix + '_prompt_length'
        if key in row and prefix in row:
            shift = max(0, len(row[prefix]) - limit) if policy == 'keep_end' else 0
            out[key] = min(limit, max(0, row[key] - shift))
    return out


def losses(encoded, limit):
    results = {}
    for policy in ('keep_start', 'keep_end', 'drop'):
        affected = dropped = lost = no_target = 0
        for row in encoded:
            sizes = list(map(len, sequences(row)))
            over = max(sizes, default=0) > limit
            affected += int(over)
            kept = cut(row, limit, policy)
            empty = kept is not None and not has_target(kept)
            dropped += int(kept is None or empty)
            no_target += int(empty)
            lost += sum(sizes) if kept is None or empty else sum(max(0, n - limit) for n in sizes)
        results[policy] = {'rows_affected': affected, 'rows_lost': dropped, 'tokens_lost': lost, 'rows_without_target': no_target}
    return results


def has_target(row):
    if isinstance(row, tuple) and len(row) == 2 and isinstance(row[1], int):
        return len(row[0]) > row[1]
    if isinstance(row, dict):
        labels = [v for k, v in row.items() if k.endswith('labels') and isinstance(v, list)]
        if labels:
            return all(any(x != -100 for x in v) for v in labels)
        if 'prompt_ids' in row and 'completion_ids' in row:
            return bool(row['completion_ids'])
        if 'prompt_ids' in row and 'chosen_ids' in row:
            return bool(row['chosen_ids']) and bool(row['rejected_ids'])
    return True


def apply_policy(rows, s):
    policy, limit = s.get('truncation') or 'keep_end', int(s.get('max_length') or 1024)
    out = [got for row in rows if (got := cut(row, limit, policy)) is not None]
    # A cut that leaves no target cannot train, and is reported separately.
    kept = [r for r in out if has_target(r)]
    if not kept:
        raise ValueError('The length policy leaves no trainable rows. Raise the sequence length or keep the end.')
    return kept, {**losses(rows, limit)[policy], 'rows_without_target': len(out) - len(kept), 'rows_kept': len(kept),
                  'policy': policy, 'max_length': limit}


def install_torch_policy(s, emit):
    """Patch the installed preparation entry points from our child, never site-packages."""
    from .selection import install_torch as targets
    from .schedules import install_torch as schedule
    targets(s)
    schedule(s)
    if s.get('method') == 'vision_sft':
        # Removing an arbitrary image token invalidates its pixel-feature map.
        # Keep TRL's processor-controlled vision policy intact.
        return
    import copy
    import functools
    from datasets import Dataset
    from trl import SFTTrainer, DPOTrainer, RewardTrainer, KTOTrainer

    for cls in (SFTTrainer, DPOTrainer, RewardTrainer, KTOTrainer):
        original = cls._prepare_dataset
        if getattr(original, '_bistro_policy', False):
            continue
        @functools.wraps(original)
        def prepare(self, dataset, processing_class, args, *a, _original=original, _cls=cls, **kw):
            config = copy.copy(args)
            config.max_length = None
            if _cls is SFTTrainer:
                # Packing happens *after* the row policy. All token masks and
                # labels have already been prepared by TRL.
                packed = a[0] if a else kw.get('packing', False)
                rest = list(a)
                if rest:
                    rest[0] = False
                else:
                    kw['packing'] = False
                full = _original(self, dataset, processing_class, config, *rest, **kw)
            else:
                full = _original(self, dataset, processing_class, config, *a, **kw)
                packed = False
            rows, report = apply_policy(list(full), s)
            emit('length_policy', **report)
            result = Dataset.from_list(rows)
            if packed:
                from trl.data_utils import pack_dataset
                result = pack_dataset(result.select_columns(['input_ids', 'labels']), int(s['max_length']),
                                      getattr(args, 'packing_strategy', 'bfd'))
            return result
        prepare._bistro_policy = True
        cls._prepare_dataset = prepare

    from trl.experimental.orpo import ORPOTrainer
    from trl.experimental.cpo import CPOTrainer
    for cls in (ORPOTrainer, CPOTrainer):
        original = cls.tokenize_row
        if getattr(original, '_bistro_policy', False):
            continue
        @functools.wraps(original)
        def tokenize(self, feature, *a, _original=original, **kw):
            old = {k: getattr(self, k) for k in ('max_length', 'max_prompt_length') if hasattr(self, k)}
            try:
                for key in old:
                    setattr(self, key, 1 << 40)
                row = _original(self, feature, *a, **kw)
            finally:
                for key, value in old.items():
                    setattr(self, key, value)
            limit, policy = int(s['max_length']), s.get('truncation') or 'keep_end'
            counts = self.__dict__.setdefault('_bistro_policy_counts', {'rows_affected': 0, 'rows_lost': 0, 'tokens_lost': 0, 'rows_without_target': 0})
            for key, value in losses([row], limit)[policy].items():
                counts[key] += value
            got = cut(row, limit, policy)
            if got is None:
                # Upstream filters pairs with no target labels immediately
                # after this method. Keep Arrow's column schema intact.
                return {k: [] if isinstance(v, list) else v for k, v in row.items()}
            return got
        tokenize._bistro_policy = True
        cls.tokenize_row = tokenize
        init0 = cls.__init__
        @functools.wraps(init0)
        def initialize(self, *a, _init=init0, **kw):
            _init(self, *a, **kw)
            emit('length_policy', **self.__dict__.get('_bistro_policy_counts', {}),
                 policy=s.get('truncation') or 'keep_end', max_length=int(s['max_length']), scope='train and validation rows')
        cls.__init__ = initialize

    from trl import GRPOTrainer, RLOOTrainer
    for cls in (GRPOTrainer, RLOOTrainer):
        original = cls._tokenize_prompts
        @functools.wraps(original)
        def tokenize_prompts(self, prompts, _original=original):
            ids, images, fields = _original(self, prompts)
            policy = s.get('truncation') or 'keep_end'
            # Drop was applied to source rows before grouping. A dynamic/tool
            # prompt that grows later is bounded by the same token limit.
            cut_policy = 'keep_end' if policy == 'drop' else policy
            ids = [cut(row, int(s['max_length']), cut_policy) for row in ids]
            return ids, images, fields
        cls._tokenize_prompts = tokenize_prompts


def install_mlx_policy(trainer, s):
    """Apply cuts to cached *tokens*, preserving offsets, rather than decoding
    and re-tokenizing a cut string (which changes token boundaries)."""
    import functools
    module = __import__('mlx_lm_lora.trainer.datasets', fromlist=['create_dataset'])
    original = module.create_dataset
    first_training = []
    class Tokens:
        def __init__(self, rows): self.rows = rows
        def __len__(self): return len(self.rows)
        def __getitem__(self, index): return self.rows[index]
        def process(self, row): return row
        def itemlen(self, index): return max(map(len, sequences(self.rows[index])), default=0)
    @functools.wraps(original)
    def create(data, tok, config):
        if first_training and s.get('eval') == 'none':
            return Tokens(first_training[:1])
        configure_tokenizer(tok, s)
        ds = original(data, tok, config)
        full = [ds.process(ds[i]) for i in range(len(ds))]
        rows, report = apply_policy(full, s)
        from .memory import event
        event('length_policy', **report)
        if not first_training:
            first_training.extend(rows[:1])
        return Tokens(rows)
    module.create_dataset = create


def install_mlx_targets(utils, s):
    from ..model_facts import selected_layers, target_names
    from mlx.utils import tree_unflatten
    import mlx.nn as nn
    from mlx_lm.tuner.lora import LoRALinear, LoRAEmbedding
    from mlx_lm.tuner.dora import DoRALinear, DoRAEmbedding
    original = utils.linear_to_lora_layers
    def convert(model, num_layers, config, use_dora=False):
        from .selection import selected, validate_cells
        targets = target_names(s.get('target_modules'))
        layers = selected_layers(s.get('layers'), len(model.layers))
        # With a preset/default target list, upstream remains authoritative for
        # SwitchLinear and architecture-specific to_lora implementations.
        if not targets and isinstance(s.get('layers'), str) and not s.get('module_mask'):
            return original(model, num_layers, config, use_dora=use_dora)
        validate_cells(s, [(i, name) for i, block in enumerate(model.layers) for name, mod in block.named_modules()
                          if isinstance(mod, (nn.Linear, nn.QuantizedLinear, nn.Embedding, nn.QuantizedEmbedding)) or hasattr(mod, 'to_lora')])
        count = 0
        for index in range(len(model.layers)):
            block = model.layers[index]
            replacements = []
            for name, module in block.named_modules():
                if not selected(s, index, name, len(model.layers)):
                    continue
                if hasattr(module, 'to_lora') and not use_dora:
                    adapted = module.to_lora(r=config['rank'], scale=config['scale'], dropout=config['dropout'])
                elif isinstance(module, (nn.Linear, nn.QuantizedLinear)):
                    cls = DoRALinear if use_dora else LoRALinear
                    adapted = cls.from_base(module, r=config['rank'], scale=config['scale'], dropout=config['dropout'])
                elif isinstance(module, (nn.Embedding, nn.QuantizedEmbedding)):
                    cls = DoRAEmbedding if use_dora else LoRAEmbedding
                    adapted = cls.from_base(module, r=config['rank'], scale=config['scale'], dropout=config['dropout'])
                else:
                    continue
                replacements.append((name, adapted))
            if replacements:
                block.update_modules(tree_unflatten(replacements))
                count += len(replacements)
        if not count:
            raise ValueError('No selected modules can receive adapters in the chosen layers.')
    utils.linear_to_lora_layers = convert
