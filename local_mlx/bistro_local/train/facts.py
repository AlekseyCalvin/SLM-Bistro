"""Fast, framework-free training budgets and isolated CPU fact readers.

Memory parts are simultaneous incremental allocations, not a sum of RSS and GPU
allocator counters (which overlap on unified-memory machines). GiB throughout.
"""
from __future__ import annotations

import json
import math
import os
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
import time

from . import methods as Mt
from .optimizers import state_slots
from .. import model_facts as MF

GiB = 1 << 30
_HOST = [0., None]
_LENGTHS = {}


def length_key(s):
    s = {**(s.get('spec') or {}), **s}
    keys = tuple(str(s.get(a) or s.get(b) or default) for a, b, default in (
        ('data', 'dataset', ''), ('data_subset', 'subset', ''), ('data_split', 'split', 'train'),
        ('method', 'method', 'sft'), ('chat_template', 'template', 'auto'), ('model', 'model', '')))
    return keys + (str(s.get('fw') or framework(s)), str(s.get('template_repo') or ''),
                   json.dumps(s.get('data_info') or {}, sort_keys=True))


def _data_stamp(s):
    p = Path(str(s.get('data') or s.get('dataset') or '')).expanduser()
    try:
        st = p.stat()
        return (st.st_size, st.st_mtime_ns)
    except OSError:
        return None


def remember_lengths(request, value):
    if len(_LENGTHS) >= 32:
        _LENGTHS.pop(next(iter(_LENGTHS)))
    _LENGTHS[length_key(request)] = (time.monotonic(), _data_stamp(request), value)


def framework(s):
    if s.get('framework'):
        return s['framework']
    target = str(s.get('target') or 'auto')
    if target.startswith(('torch:', 'mlx:')):
        return target.split(':')[0]
    from . import backends as B
    try:
        targets = json.loads(B.CACHE.read_text()).get('targets', [])
        chosen = B.pick(list(Mt.BY_ID[s.get('method') or 'sft']['backends']), targets, target)
        if chosen:
            return chosen['framework']
    except (OSError, ValueError, KeyError):
        pass
    quick = B.quick()
    return 'mlx' if quick['accelerator'] == 'apple' and quick['packages']['mlx'] and 'mlx' in Mt.BY_ID[s.get('method') or 'sft']['backends'] else 'torch'


def worker(kind, payload):
    from .data import FactsUnavailable
    src = Path(__file__).resolve().parents[2]
    repo = Mt.REPO
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(src), str(repo), os.environ.get('PYTHONPATH', ''))),
               PYTHONDONTWRITEBYTECODE='1', TOKENIZERS_PARALLELISM='false')
    try:
        r = subprocess.run([sys.executable, '-B', '-m', 'bistro_local.train.facts', kind],
                           input=json.dumps(payload), text=True, capture_output=True, timeout=180, env=env)
    except subprocess.TimeoutExpired:
        raise FactsUnavailable('Reading these training facts took too long.',
                               'Choose a smaller local dataset or check the connection, then choose Re-read.') from None
    error = next((ln[9:] for ln in reversed(r.stdout.splitlines()) if ln.startswith('P2_ERROR ')), None)
    if error:
        value = json.loads(error)
        raise FactsUnavailable(value['error'], value['action'])
    line = next((ln[9:] for ln in reversed(r.stdout.splitlines()) if ln.startswith('P2_FACTS ')), None)
    if r.returncode or line is None:
        raise FactsUnavailable('Could not read these training facts.',
                               'Check the dataset, model and preparation settings, then choose Re-read.')
    return json.loads(line)


def host_memory():
    if _HOST[1] is not None and time.monotonic() - _HOST[0] < 1:
        return dict(_HOST[1])
    from ..headroom import TrainingGovernor
    h = TrainingGovernor.host()  # OS probes only; does not construct a GPU governor.
    reserve = max(h['floor'], min(2 * GiB, h['total'] // 6))
    value = {'total': h['total'], 'reserve': reserve, 'other': max(0, h['total'] - h['available']),
             'basis': ('headroom.host available: free + file-backed + purgeable pages + compression credit; '
                       'credit is zero at critical pressure' if sys.platform == 'darwin' else
                       'TrainingGovernor.host: psutil available memory')}
    _HOST[:] = [time.monotonic(), value]
    return dict(value)


def _training_facts(f, s):
    """The text loader discards Qwen3.5's visual and auxiliary MTP weights.

    Headers describe the whole conditional checkpoint. AutoModelForCausalLM
    builds the language model, as confirmed by its 1,881,825,088 base parameters.
    Keep the conditional graph for vision training and unknown architectures.
    """
    rows = f.get('modules', [])
    if (s.get('method') == 'vision_sft' or 'image' in str((s.get('data_info') or {}).get('kind', ''))
            or not any(r['name'].startswith('model.language_model.') for r in rows)):
        return f, ''
    if not str((f.get('config') or {}).get('model_type', '')).startswith('qwen3_5'):
        return f, ''
    rows = [r for r in rows if r['name'].startswith('model.language_model.') or r['name'] == 'lm_head']
    indices = sorted({r['layer'] for r in rows if r['layer'] is not None})
    return {**f, 'modules': rows, 'extras': [r for r in rows if r['layer'] is None],
            'layers':len(indices), 'layer_indices':indices,
            'totals': {'params': sum(r['params'] for r in rows), 'bytes': sum(r['bytes'] for r in rows)}}, \
           'Text loader only; visual tower and auxiliary MTP checkpoint tensors are not loaded. '


def _weight_bytes(f, s, fw, bpe, *, cuda=False):
    """Packing follows each backend, independently of the adapter target list."""
    if f.get('quant'):
        return f['totals']['bytes'], 'Packed checkpoint payload as loaded; no requantization. '
    rows = f['modules']
    base = f['totals']['bytes'] if fw == 'mlx' else f['totals']['params'] * bpe
    if s.get('adapter') not in ('qlora4', 'qlora8'):
        return base, 'Checkpoint payload on MLX; requested floating dtype on PyTorch. '
    bits = 4 if s['adapter'] == 'qlora4' else 8
    packed, floating = 0, base
    for r in rows:
        if (r['in'] is None or r['kind'] == 'norm'
                or r['kind'] == 'conv' and (fw == 'mlx' or len(r.get('kernel', [])) != 2)):
            continue
        # Quanto and bitsandbytes exclude these names and quantize Linear layers, not Conv1d.
        # MLX nn.quantize also converts Embedding (64-value affine groups).
        if fw == 'torch' and any(x in r['name'] for x in ('lm_head', 'embed_tokens', 'wte')):
            continue
        if fw == 'mlx' and r['in'] % 64:
            continue
        count = r['in'] * r['out'] * r.get('replicas', 1)
        original = r['bytes'] * count / max(1, r['params']) if fw == 'mlx' else count * bpe
        floating -= original
        if fw == 'mlx':
            packed += count * (bits / 8 + 4 / 64)
        elif cuda:
            # bitsandbytes NF4 double-quant (blocksize 64, 8-bit scale per block + fp32 scale per 256 blocks)
            # or bitsandbytes LLM.int8() (1 byte per weight + fp16 row scale).
            if bits == 4:
                packed += count * (0.5 + 1 / 64 + 4 / (64 * 256))
            else:
                packed += count * 1.0 + r['out'] * 2
        else:
            # Quanto qint4: scale + shift per group; qint8: one row scale.
            group = 128
            while group > 32 and r['in'] % group: group -= 32
            group = group if r['in'] > 128 and r['in'] % group == 0 else r['in']
            packed += count * bits / 8 + (count / group * 2 * bpe if bits == 4 else r['out'] * bpe)
    detail = (f'{bits}-bit base: {packed / GiB:.3f} GiB packed including scales; '
              f'{max(0, floating) / GiB:.3f} GiB remains floating. ')
    if fw == 'mlx':
        detail += 'MLX quantizes Linear and Embedding with group 64. '
    elif cuda:
        detail += (f'bitsandbytes {"NF4 double-quant" if bits == 4 else "INT8"} on CUDA leaves '
                   'embeddings, lm_head, Conv1d and norms floating. ')
    else:
        detail += 'Quanto leaves embeddings, lm_head, Conv1d and non-Linear state floating. '
    return max(0, floating) + packed, detail


@lru_cache(maxsize=1)
def _trl_tiles():
    """Read installed kernel constants without importing TRL, Torch or a device."""
    import importlib.util
    import re
    try:
        spec = importlib.util.find_spec('trl')
        root = Path(next(iter(spec.submodule_search_locations)))
        vocab = re.search(r'^_CHUNKED_LOGPROB_CHUNK_SIZE\s*=\s*(\d+)',
                          (root/'trainer/utils.py').read_text(), re.M)
        tokens = re.search(r'^TOKEN_CHUNK_SIZE\s*=\s*(\d+)',
                           (root/'kernels/chunked_logprob.py').read_text(), re.M)
        return (int(tokens[1]), int(vocab[1])) if tokens and vocab else None
    except (OSError, TypeError, AttributeError, StopIteration):
        return None


def _logit_bytes(s, f, fw, batch, length, bpe):
    cfg = f.get('config') or {}
    vocab = int(cfg.get('vocab_size') or 0)
    # These standard backbones expose last_hidden_state to TRL's patched head.
    known = str(cfg.get('model_type') or '') in ('llama', 'qwen2', 'qwen3', 'qwen3_5_text',
                                                'qwen3_5', 'gemma', 'gemma2', 'gemma3_text', 'smollm3')
    fused = (fw == 'torch' and known and s.get('method') in ('sft', 'dft', 'cpt', 'dpo', 'kto', 'grpo', 'rloo')
             and not s.get('label_smoothing'))
    tiles = _trl_tiles() if fused else None
    if tiles:
        # Installed TRL: TOKEN_CHUNK_SIZE=4096, vocabulary tile=32768.
        # Non-Triton paths keep a projection tile plus fp32 reductions. They
        # never retain B*L*V logits. Allow two tile buffers and the cast head tile.
        tokens, width = min(batch * length, tiles[0]), min(vocab, tiles[1])
        return tokens * width * (bpe + 4) + width * int(f['hidden']) * 4, \
               f'TRL fused head: at most {tiles[0]} tokens × {tiles[1]} vocabulary entries; tile and fp32 reductions.'
    if fw == 'mlx' and s.get('long_context'):
        length = min(length, int(s.get('chunk_size') or 64))
    if fw == 'mlx':
        return batch * length * vocab * bpe, 'MLX logits and fused cross-entropy retain compute dtype; only scalar reductions cast to fp32.'
    return batch * length * vocab * 4, 'Full-vocabulary logits / loss workspace; fp32 allowance.'


@lru_cache(maxsize=1)
def _r12_machine():
    """Calibration belongs to this machine and installed kernels, not all Macs."""
    import importlib.metadata as md
    from .. import macmon
    expected = {'torch':'2.16.0.dev20261109', 'mlx':'0.32.4', 'trl':'1.17.1',
                'mlx-lm':'0.32.2', 'mlx-lm-lora':'5.10.2', 'optimum-quanto':'0.2.7',
                'transformers':'5.22.1'}
    try:
        return (sys.platform == 'darwin' and macmon.CHIP == 'Apple M3' and macmon.TOTAL_RAM == 16 * GiB
                and all(md.version(p) == v for p, v in expected.items()))
    except md.PackageNotFoundError:
        return False


def _runtime_profile(s, f, fw, bpe, batch, length, selected):
    """Measured residual above tensor parts; deliberately bounded probe domain.

    R12 tests/r12/charge_calibration.json: six three-update runs, rank 8 / length
    128. Target = max(macOS process physical footprint, allocator peak + cache).
    RSS is retained separately: mapped/reclaimable pages make it incomparable to
    physical charge. Quantized Torch loading has extra library/workspace cost.
    """
    if (f['totals']['params'] != 134515008 or f.get('quant') or f.get('hidden') != 576
            or f.get('layers') != 30 or bpe != 2 or batch != 1 or not 64 <= length <= 128
            or s.get('method') != 'sft' or s.get('lora_r') not in (4, 8)
            or s.get('adapter') not in ('lora', 'qlora4', 'qlora8')
            or s.get('target') not in ('mlx:gpu', 'torch:mps')
            or str(s.get('optimizer')).lower() != 'adamw' or s.get('optimizer_params')
            or s.get('grad_checkpoint') or s.get('long_context') or s.get('train_embeddings')
            or s.get('lora_bias') not in (None, 'none') or s.get('meta_wrapper') not in (None, 'none')
            or s.get('eval') != 'none' or s.get('label_smoothing')):
        return None
    cells = {(r['layer'], r['relative']) for r in selected}
    if (cells != {(b, 'self_attn.'+m+'_proj') for b in (28, 29) for m in ('q', 'v')}
            or any(r.get('weight_dtype') != 'BF16' for r in f['modules'] if r['in'] is not None)
            or not _r12_machine()):
        return None
    runtime = .580 if fw == 'mlx' else 1.390 if s['adapter'] == 'lora' else 1.530
    return {'runtime_gb':runtime,
            'error_pct':11.11,
            'scope':'Apple M3 16 GiB; BF16 SmolLM2-135M SFT, AdamW, batch 1, rank 4/8, last two q/v blocks, 64–128 tokens; matching package versions.',
            'note':'Process-charge/workspace residual fitted on this machine, including conversion and allocator workspaces; tensor parts remain estimates.'}


def budget(raw, *, facts=None, host=None):
    s = {**Mt.defaults(), **{k: v for k, v in raw.items() if k != 'preflight'}}
    from .. import compute_remote
    remote = compute_remote.training_memory(s.get('target'))
    if remote:
        s.update(framework='torch', device=remote['device'])
    fw = framework(s)
    f = facts if facts is not None else MF.components(s['model'])
    f, load_note = _training_facts(f, s)
    host = host if host is not None else remote if remote is not None else host_memory()
    total, reserve, other = (host[k] for k in ('total', 'reserve', 'other'))
    memory = {'total_gb': total / GiB if total else None, 'reserve_gb': reserve / GiB,
              'other_gb': other / GiB if other is not None else None,
              'host_basis': host.get('basis', 'Caller-supplied host bytes'),
              'machine': host.get('machine'), 'memory_kind': host.get('memory_kind', 'RAM')}
    if f['totals']['bytes'] is None or f.get('hidden') is None:
        return {**memory, 'parts': [], 'peak_gb': None, 'fits': 'unknown', 'offload_gb': None, 'basis': 'estimate',
                'error_pct': None, 'warnings': f['warnings'], 'available': False}
    n, hidden = f['layers'], int(f['hidden'])
    layers = MF.selected_layers(s.get('layers'), n)
    targets = MF.target_names(s.get('target_modules'))
    adapter = s.get('adapter', 'lora')
    from .selection import selected as cell_selected, validate_cells
    adaptable = [r for r in f['modules'] if r['in'] is not None and r['kind'] not in ('norm', 'conv') and r['layer'] is not None]
    validate_cells(s, [(r['layer'], r['relative']) for r in adaptable])
    selected = [r for r in adaptable if cell_selected(s, r['layer'], r['relative'], n)]
    if s.get('module_mask'):
        layers = sorted({r['layer'] for r in selected})
    rank = int(s.get('lora_r', 16))
    trained = (f['totals']['params'] if adapter == 'full' else
               int(s.get('struct_d', 131072)) if adapter in ('gpart', 'gaws', 'gaws_d') else
               sum((r['out'] if adapter == 'ia3' else rank * (r['in'] + r['out']) + (r['out'] if adapter == 'dora' else 0)) * r.get('replicas', 1) for r in selected))
    if adapter != 'full' and (s.get('train_embeddings') or s.get('method') == 'cpt'):
        trained += sum(r['params'] for r in f['extras'] if any(x in r['name'] for x in ('embed_tokens', 'lm_head', 'wte')))
    # Torch's shared trainer loads fp32 except explicit bf16/autocast; MLX
    # preserves the file dtype. Already packed weights are never re-quantized.
    target = str(s.get('target') or 'auto')
    cpu = s.get('device') == 'cpu' or target == 'torch:cpu'
    if target == 'auto' and not s.get('device') and fw == 'torch':
        from .backends import quick
        cpu = not quick()['accelerator']
    bpe = 2 if fw == 'mlx' or s.get('precision') in ('bfloat16', 'float16') or (s.get('precision') == 'auto' and not cpu) else 4
    if fw == 'mlx' and not f.get('quant'):
        floats = [r for r in f['modules'] if r.get('weight_dtype') in ('F32', 'F16', 'BF16')]
        if sum(r['params'] for r in floats if r['weight_dtype'] == 'F32') > sum(r['params'] for r in floats) / 2:
            bpe = 4
    train_bpe = bpe if adapter == 'full' else 4  # MLX and PEFT adapters are initialized/promoted to fp32.
    is_cuda = s.get('device') == 'cuda' or target == 'torch:cuda'
    weights, weight_note = _weight_bytes(f, s, fw, bpe, cuda=is_cuda)
    op = str(s.get('optimizer') or 'adamw').lower()
    slots = state_slots(op, s.get('optimizer_params'))
    slot_bytes = (1 + 8 / 256 if op == 'adamw_8bit_cpu' else .5 + 8 / 128 if op == 'adamw_4bit_cpu' else train_bpe)
    optimizer = trained * (slots if slots is not None else 4) * slot_bytes
    wrapper = str(s.get('meta_wrapper') or 'none').lower()
    if wrapper != 'none':
        optimizer += trained * train_bpe * (2 if 'trac' in wrapper else 1)
    recovery = trained * train_bpe + optimizer if fw == 'mlx' else 0
    batch, length = max(1, int(s['batch_size'])), max(1, int(s['max_length']))
    cached = _LENGTHS.get(length_key(s))
    lengths = (cached[2] if cached and time.monotonic() - cached[0] < 600 and cached[1] == _data_stamp(s) else None) or s.get('lengths')
    if lengths and not lengths.get('sample', {}).get('sampled', True) and lengths.get('tokens', {}).get('max'):
        length = min(length, int(lengths['tokens']['max']))
    cfg = f.get('config') or {}
    width = int(cfg.get('intermediate_size') or hidden * 4)
    heads = int(cfg.get('num_attention_heads') or 1)
    depth = max(1, n - min(layers) if layers and adapter != 'full' else n)
    checkpoint = bool(s.get('grad_checkpoint'))
    graph_depth = math.sqrt(depth) if checkpoint else depth
    # Saved residual/MLP tensors plus output logits. SDPA avoids the quadratic
    # attention matrix; eager attention explicitly retains it.
    graph = batch * length * (hidden * 8 + width * 3) * bpe * graph_depth
    logits, logits_note = _logit_bytes(s, f, fw, batch, length, bpe)
    if str(s.get('attention') or cfg.get('_attn_implementation', 'sdpa')) == 'eager':
        graph += batch * heads * length * length * bpe * graph_depth
    graph += logits
    method = s.get('method', 'sft')
    meta = Mt.BY_ID.get(method, {})
    overhead = 0
    notes = []
    if method in ('dpo', 'orpo', 'cpo', 'reward'):
        overhead += graph   # chosen and rejected tapes
        notes.append('chosen and rejected forward/backward tapes')
    reference = (meta.get('reference_model') and not s.get('ref_free')) or (meta.get('generates') and float(s.get('kl_beta') or 0) > 0)
    if reference:
        # PEFT on Torch reuses frozen base weights. MLX loads an independent
        # reference. Precomputation still has a peak before it is freed.
        if fw == 'mlx' or adapter == 'full':
            rf = MF.components(s['reference']) if s.get('reference') else f
            rf, _ = _training_facts(rf, s)
            # mlx-lm-lora.load_reference_model calls load(), not the main
            # model's quantized_load converter. Preserve its header format.
            reference_bytes = rf['totals']['bytes'] if fw == 'mlx' or rf.get('quant') else rf['totals']['params'] * bpe
            overhead += reference_bytes
            notes.append('separate frozen reference in its loaded format')
        else:
            notes.append('reference reuses frozen base weights')
    if s.get('judge') and 'judge' in meta.get('needs', []):
        jf = MF.components(s['judge'])
        overhead += jf['totals']['bytes'] or weights
        notes.append('judge weights from headers')
    if meta.get('generates'):
        group = int(s.get('group_size') or (2 if method in ('online_dpo', 'xpo') else 1))
        generated = int(s.get('max_completion') or 256)
        from .memory import generation_kv_bytes
        kv_bytes, kv_note = generation_kv_bytes(cfg, fw, bpe, batch, group, length, generated)
        overhead += kv_bytes
        overhead += graph * max(0, group - 1)
        notes.append('generation KV cache and group tapes; no weight offload assumed · ' + kv_note)
    # A validation pass is sequential, so add only its excess above the train
    # graph, rather than double-counting the entire graph.
    evbatch = int(s.get('eval_batch') or batch)
    validation = max(0, graph * evbatch / batch * .5 - graph) if s.get('eval') != 'none' or fw == 'mlx' else 0
    cache = 0  # P1 clears allocator caches at batch boundaries.
    # Runtime/interpreter and allocator workspaces, calibrated separately from
    # device payloads. budget_calibration.json gives the measured scope.
    cal = calibration(fw)
    if not cpu and target in ('auto', 'mlx:gpu', 'torch:mps') and _r12_machine():
        # Transfer only the runtime allowance beyond the fitted small-model
        # domain. Those complete forecasts remain estimates, with no error bound.
        cal = {'runtime_gb': .580 if fw == 'mlx' else 1.530 if adapter in ('qlora4','qlora8') else 1.390,
               'note':'Runtime allowance from measured process charge on this machine; extrapolated to these settings. Tensor parts are estimated.'}
    profile = _runtime_profile(s, f, fw, bpe, batch, length, selected)
    if profile:
        cal = profile
    runtime = cal.get('runtime_gb', .45 if fw == 'mlx' else .65) * GiB
    parts = [
        ('weights', 'Weights as loaded', weights, load_note + weight_note),
        ('adapter', 'Trainable parameters', 0 if adapter == 'full' else trained * train_bpe, f'{trained:,} parameters; selected modules and layer indices.'),
        ('gradients', 'Gradients', trained * train_bpe, 'One gradient buffer; accumulation reuses it.'),
        ('optimizer', 'Optimizer state', optimizer, f'{slots if slots is not None else "4 estimated"} full-sized slots; includes wrapper storage.'),
        ('activations', 'Activations and backward graph', graph, 'Batch × sequence × width × saved depth. ' + logits_note),
        ('method', 'Method overhead', overhead, '; '.join(notes) or 'No extra pair, reference or generation state.'),
        ('validation', 'Validation excess', validation, 'Excess of sequential validation over the training graph.'),
        ('cache', 'Retained allocator cache', cache, 'No separate cache term: boundary clearing and retained cache are included in the workspace allowance.'),
        ('recovery', 'Committed recovery state', recovery, 'MLX keeps one committed parameter and optimizer snapshot for rollback.'),
        ('runtime', 'Runtime and workspaces', runtime, cal.get('note', 'Interpreter and allocator workspace allowance from earlier probes; not a measured peak.'))]
    peak = sum(p[2] for p in parts)
    room = total - reserve - (other or 0) if total else None
    measured = raw.get('preflight')
    # A measurement is usable only when it belongs to this exact complete spec.
    import hashlib
    signature = hashlib.sha256(json.dumps([s, f.get('revision'), f['totals'], f.get('quant')],
                                         sort_keys=True, default=str).encode()).hexdigest()
    basis = 'calibrated' if profile else 'estimate'
    if (isinstance(measured, dict) and measured.get('spec_key') == signature
            and isinstance(measured.get('peak_gb'), (int, float))
            and math.isfinite(measured['peak_gb']) and measured['peak_gb'] > 0):
        observed = float(measured['peak_gb']) * GiB
        parts.append(('measured_adjustment', 'Measured preflight adjustment', observed - peak,
                      'Difference between this exact spec\'s measured preflight and the estimated parts.'))
        peak, basis = observed, 'measured'
    return {**memory,
            'parts': [{'key': k, 'label': label, 'gb': v / GiB, 'note': note} for k, label, v, note in parts],
            'peak_gb': peak / GiB, 'fits': 'over' if room is not None and peak > room else
            'unknown' if room is None or other is None else 'tight' if peak > room * .85 else 'ok',
            'offload_gb': max(0, peak - room) / GiB if room is not None else None, 'basis': basis,
            'error_pct': profile['error_pct'] if profile and basis == 'calibrated' else None,
            'spec_key': signature, 'unit': 'GiB', 'trained_params': trained, 'state_slots': slots,
            'framework': fw, 'longest_tokens': length,
            'model_footprint_gb': weights / GiB, 'logits_workspace_gb': logits / GiB,
            'measurement_scope': 'Training/preflight envelope: max(process physical footprint, allocator peak + cache). RSS is a separate residency counter. Loading/conversion transients are separate.',
            'basis_note': ('Exact-spec measured preflight on this machine.' if basis == 'measured' else
                           profile['scope'] if profile else
                           'Estimated for these settings; the breakdown identifies the runtime allowance and weight format.'),
            'error_basis': (profile['scope'] + ' Observed maximum absolute error across six fitting and six independent validation runs using process charge; not a confidence bound.' if profile else
                            'No measured error bound for this configuration; the run preflight measures its longest batch.'),
            'warnings': list(f.get('warnings', [])) + (['Optimizer state is shape dependent; four slots are an allowance.'] if slots is None else []),
            'offload_note': 'Excess memory is an estimate, not a guarantee that this training method can offload it.'}


def calibration_error(fw):
    return calibration(fw).get('max_error_pct')


def calibration(fw):
    try:
        row = json.loads(Path(__file__).with_name('budget_calibration.json').read_text())[fw]
        return row
    except (OSError, ValueError, KeyError):
        return {}


def _main(kind, payload):
    if kind == 'optimizers':
        from .optimizers import torch_metadata
        value = torch_metadata()
    elif kind == 'lengths':
        from .lengths import measure
        value = measure(payload)
    elif kind == 'row':
        from .lengths import read_row
        value = read_row(payload)
    elif kind == 'splits':
        from .lengths import local_splits
        value = local_splits(payload['dataset'])
    elif kind == 'schedules':
        from .schedules import curves
        value = curves(payload)
    else:
        raise ValueError('Unknown facts operation')
    print('P2_FACTS ' + json.dumps(value, allow_nan=False))


if __name__ == '__main__':
    from .data import FactsUnavailable
    try:
        _main(sys.argv[1], json.load(sys.stdin))
    except Exception as exc:
        if isinstance(exc, FactsUnavailable):
            value = exc.payload()
        elif isinstance(exc, (ValueError, FileNotFoundError, PermissionError)):
            value = FactsUnavailable(str(exc).splitlines()[-1][:600]).payload()
        else:
            value = FactsUnavailable('Could not prepare these training facts.',
                                    'Check the dataset, model and preparation settings, then choose Re-read.').payload()
            # The developer log keeps the cause; it is never sent to the page.
            print(f'Fact reader {type(exc).__name__}: {exc}', file=sys.stderr)
        print('P2_ERROR ' + json.dumps(value))
        sys.exit(1)
