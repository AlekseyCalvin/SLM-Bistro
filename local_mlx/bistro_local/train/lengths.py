"""Split discovery and bounded, reproducible lengths after real method formatting."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import random
import urllib.parse

from . import data as D, methods as Mt


def _token():
    from huggingface_hub import get_token
    return get_token()


def splits(dataset):
    p = Path(dataset).expanduser()
    if p.exists():
        # Arrow/parquet readers and datasets live only in the short-lived child.
        from .facts import worker
        return worker('splits', {'dataset': str(p)})
    q = urllib.parse.urlencode({'dataset': dataset})
    entries = D._get(D.VIEWER + '/splits?' + q, _token()).get('splits', [])
    sizes = D._get(D.VIEWER + '/size?' + q, _token()).get('size', {}).get('splits', [])
    counts = {(r['config'], r['split']): r.get('num_rows') for r in sizes}
    subsets = {}
    for r in entries:
        subsets.setdefault(r['config'], []).append({'name': r['split'], 'rows': counts.get((r['config'], r['split']))})
    return {'subsets': [{'name': name, 'splits': rows} for name, rows in subsets.items()], 'source': 'hub dataset viewer'}


def _file_rows(p):
    suffix = p.suffix.lower()
    if suffix == '.jsonl':
        with p.open(encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
    elif suffix == '.json':
        obj = json.loads(p.read_text())
        if isinstance(obj, dict):
            obj = next((v for v in obj.values() if isinstance(v, list)), [obj])
        yield from (x if isinstance(x, dict) else {'text': str(x)} for x in obj)
    elif suffix in ('.csv', '.tsv'):
        with p.open(encoding='utf-8', newline='') as f:
            yield from csv.DictReader(f, delimiter='\t' if suffix == '.tsv' else ',')
    elif suffix in ('.txt', '.md'):
        yield from D.from_text(p.read_text())['rows']
    else:
        import datasets
        kind = 'arrow' if suffix == '.arrow' else 'parquet'
        yield from datasets.load_dataset(kind, data_files=str(p), split='train', streaming=True)


def _local_groups(dataset):
    p = Path(dataset).expanduser()
    if p.is_dir() and any((p / x).exists() for x in ('dataset_dict.json', 'dataset_info.json', 'state.json')):
        import datasets
        obj = datasets.load_from_disk(str(p))
        return {'default': dict(obj) if hasattr(obj, 'keys') else {'train': obj}}
    if p.is_file():
        if p.suffix == '.json':
            obj = json.loads(p.read_text())
            if isinstance(obj, dict) and obj and set(obj) <= {'train', 'test', 'validation', 'valid', 'dev'} and all(isinstance(v, list) for v in obj.values()):
                return {'default': obj}
        return {'default': {'train': [p]}}
    groups = {}
    files = sorted(f for f in p.rglob('*') if f.is_file() and f.suffix.lower() in D.DATA_EXT and
                   not any(part.startswith('.') for part in f.relative_to(p).parts) and
                   f.name not in ('README.md', 'dataset_info.json', 'dataset_infos.json', 'state.json', 'config.json'))
    for f in files:
        rel = f.relative_to(p)
        subset = rel.parts[0] if len(rel.parts) > 1 and rel.parts[0] not in ('train', 'test', 'validation', 'valid', 'data') else 'default'
        split = next((x for x in ('validation', 'valid', 'test', 'train') if f.stem == x or f.stem.startswith(x + '-') or x in rel.parts[:-1]), 'train')
        groups.setdefault(subset, {}).setdefault(split, []).append(f)
    return groups


def local_rows(dataset, subset='default', split='train'):
    groups = _local_groups(dataset)
    subset = subset or next(iter(groups), 'default')
    if subset not in groups or split not in groups[subset]:
        raise ValueError(f'No subset {subset!r} / split {split!r} in this dataset.')
    rows = groups[subset][split]
    if isinstance(rows, list) and rows and isinstance(rows[0], Path):
        for p in rows:
            yield from _file_rows(p)
    else:
        yield from rows


def local_splits(dataset):
    groups = _local_groups(dataset)
    result = []
    for subset, choices in groups.items():
        result.append({'name': subset, 'splits': [{'name': name, 'rows': sum(1 for _ in local_rows(dataset, subset, name))}
                                                 for name in choices]})
    return {'subsets': result, 'source': 'local files'}


def sample_rows(request):
    source = str(request.get('dataset') or request.get('data') or '')
    subset, split = request.get('subset') or '', request.get('split') or 'train'
    cap = min(8192, max(1, int(request.get('sample_size') or 512)))
    if Path(source).expanduser().exists():
        rng, rows, count = random.Random(42), [], 0
        for index, r in enumerate(local_rows(source, subset, split)):
            count += 1
            if len(rows) < cap:
                rows.append((index, r))
            else:
                j = rng.randrange(count)
                if j < cap:
                    rows[j] = (index, r)
        rows.sort(key=lambda x: x[0])
        return rows, count, 'seeded reservoir over the complete local split'
    info = splits(source)
    subsets = {r['name']: r['splits'] for r in info['subsets']}
    subset = subset or next(iter(subsets), '')
    if subset not in subsets:
        raise ValueError(f'No subset {subset!r} in this dataset.')
    choice = next((r for r in subsets[subset] if r['name'] == split), None)
    if choice is None:
        raise ValueError(f'No split {split!r} in subset {subset!r}.')
    total = choice['rows']
    # Distribute bounded contiguous pages over the split, rather than presenting
    # the first hundred examples as a random sample.
    pages = max(1, math.ceil(min(cap, total or cap) / 100))
    starts = sorted(set(round(i * max(0, (total or cap) - 100) / max(1, pages - 1)) for i in range(pages)))
    found = {}
    for start in starts:
        q = urllib.parse.urlencode({'dataset': source, 'config': subset, 'split': split, 'offset': start, 'length': min(100, cap - len(found))})
        got = D._get(D.VIEWER + '/rows?' + q, _token(), timeout=30)
        total = total if total is not None else got.get('num_rows_total')
        for j, row in enumerate(got.get('rows', [])):
            if row.get('truncated_cells'):
                raise ValueError('The viewer truncated these cells. Use the local dataset for exact token lengths.')
            found[row.get('row_idx', start + j)] = row['row']
    return sorted(found.items())[:cap], total, 'evenly spaced pages from the Hub dataset viewer'


def statistics(encoded, indices, total, sampled, limit):
    from .encoding import sequences, losses
    lengths = [max(map(len, sequences(r)), default=0) for r in encoded]
    ordered = sorted(lengths)
    def percentile(p):
        if not ordered:
            return None
        x = (len(ordered) - 1) * p
        i = int(x)
        return ordered[i] + (ordered[min(i + 1, len(ordered) - 1)] - ordered[i]) * (x - i)
    lo, hi = min(lengths, default=0), max(lengths, default=0)
    width = max(1, math.ceil((hi - lo + 1) / 20))
    bins = max(1, math.ceil((hi - lo + 1) / width))
    edges = [lo + i * width for i in range(bins + 1)]
    counts = [0] * bins
    for n in lengths:
        counts[min(bins - 1, (n - lo) // width)] += 1
    at = lengths.index(hi) if lengths else None
    return {'n': len(encoded), 'tokens': {'min': lo if lengths else None, 'mean': sum(lengths) / len(lengths) if lengths else None,
            'p50': percentile(.5), 'p90': percentile(.9), 'p99': percentile(.99), 'max': hi if lengths else None},
            'hist': {'edges': edges, 'counts': counts},
            'longest': {'row': indices[at] if at is not None and at < len(indices) else at, 'tokens': hi if lengths else None},
            'sample': {'rows_sampled': sampled, 'total_rows': total, 'sampled': total is None or sampled < total},
            'policies': losses(encoded, limit), 'max_length': limit,
            'length_basis': 'longest scored sequence per method row; both sides counted in token loss for pairs'}


def measure(request):
    from . import encoding as E
    s = {**Mt.defaults(), **(request.get('spec') or {}), **request}
    s['chat_template'] = request.get('template') or s.get('chat_template') or 'auto'
    from .facts import framework
    fw = request.get('fw') or framework(s)
    source = {**s, **request, 'dataset': request.get('dataset') or s.get('data'),
              'subset': request.get('subset') or s.get('data_subset'), 'split': request.get('split') or s.get('data_split') or 'train'}
    sampled, total, selection = sample_rows(source)
    if not sampled:
        return statistics([], [], total, 0, int(s['max_length']))
    from ..library import locate
    model = str(locate(str(s['model'])) or s['model'])
    tok = E.tokenizer(model, s)
    rows = [r for _, r in sampled]
    encoded = E.encode_mlx(E.shape_mlx(rows, s), s, tok) if fw == 'mlx' else E.encode_torch(rows, s, tok)
    out = statistics(encoded, [i for i, _ in sampled], total, len(sampled), int(s['max_length']))
    out['sample'].update(selection=selection, requested=int(request.get('sample_size') or 512))
    out.update(framework=fw, method=s['method'], template=s['chat_template'], policy_applied=False,
               policy_scope='Loss counts refer to the measured sample, not an extrapolated split total.')
    if s['method'] == 'vision_sft':
        out['policies'] = {}
        out['length_basis'] = 'checkpoint image processor with real images and templated text; includes image tokens'
        out['policy_scope'] = 'Image tokens stay aligned with pixel features; arbitrary start/end token cuts are not offered.'
    return out


def read_row(request):
    """Random access by source row; return every prepared training item it produces."""
    from . import encoding as E
    from .facts import framework
    s = {**Mt.defaults(), **(request.get('spec') or {}), **request}
    s['chat_template'] = request.get('template') or s['chat_template']
    fw = request.get('fw') or request.get('framework') or framework(s)
    source = str(request.get('dataset') or s.get('data') or '')
    if fw not in ('torch', 'mlx') or fw not in Mt.BY_ID.get(s.get('method'), {}).get('backends', {}):
        raise ValueError('This method has no training-row preparation on the selected framework.')
    if not source.strip() or not str(s.get('model') or '').strip():
        raise ValueError('Choose a dataset and model before reading a training row.')
    subset, split = request.get('subset') or s.get('data_subset') or '', request.get('split') or s.get('data_split') or 'train'
    index = int(request.get('row', 0))
    if index < 0:
        raise ValueError('Row indices start at zero.')
    found, total = None, 0
    if Path(source).expanduser().exists():
        for i, value in enumerate(local_rows(source, subset, split)):
            total += 1
            if i == index:
                found = value
    else:
        groups = splits(source)['subsets']
        subset = subset or groups[0]['name']
        q = urllib.parse.urlencode({'dataset': source, 'config': subset, 'split': split, 'offset': index, 'length': 1})
        got = D._get(D.VIEWER + '/rows?' + q, _token(), timeout=30)
        total = got.get('num_rows_total')
        if got.get('rows'):
            item = got['rows'][0]
            if item.get('truncated_cells'):
                raise ValueError('The Hub viewer truncated this row. Use the local file for an exact preview.')
            found = item['row']
    if found is None:
        raise ValueError(f'Row {index + 1} is outside this split ({total} rows).')
    info = s.get('data_info') or D.detect(list(found), [found])
    s['data_info'] = {**info, 'roles': {**info.get('roles', {}), **(request.get('columns') or {})}}
    from ..library import locate
    tok = E.tokenizer(str(locate(str(s['model'])) or s['model']), s)
    encoded = E.encode_mlx(E.shape_mlx([found], s), s, tok) if fw == 'mlx' else E.encode_torch([found], s, tok)
    items = []
    for number, raw in enumerate(encoded):
        kept = raw if s['method'] == 'vision_sft' else E.cut(raw, int(s['max_length']), s.get('truncation') or 'keep_end')
        valid = kept is not None and E.has_target(kept)
        seqs = E.sequences(kept) if valid else []
        full = E.sequences(raw)
        names = ['Chosen', 'Rejected'] if len(full) == 2 else ['Training sequence']
        items.append({'item': number, 'dropped': not valid, 'tokens_before': list(map(len, full)),
            'sequences': [{'label': names[j] if j < len(names) else f'Sequence {j+1}', 'token_ids': ids,
                           'tokens': len(ids), 'text': tok.decode(ids, skip_special_tokens=False)} for j, ids in enumerate(seqs)]})
    text = '\n\n'.join(f"{q['label']} · {q['tokens']} tokens\n{q['text']}" for item in items for q in item['sequences'])
    return {'row': index, 'total_rows': total, 'framework': fw, 'method': s['method'], 'template': s['chat_template'],
            'formatted_text': text, 'tokens': sum(q['tokens'] for item in items for q in item['sequences']), 'items': items,
            'dropped': not any(not item['dropped'] for item in items), 'policy': s.get('truncation'),
            'basis': 'training preparation and tokenizer; tokens after row policy, before batch packing',
            'scope': 'Source row identity; a source row may expand into several training items.'}
