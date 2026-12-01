#!/usr/bin/env python3
"""Compile the kit's Markdown hover documentation; no model/framework imports.

### module.key starts a concept; #### value starts a choice's explanation.
Typical: and Source: are metadata lines. Alias: shares a whole concept;
Options: shares just a choice list. Both references are resolved before writing.
An option containing only Note: module.key reuses that concept and its metadata.
"""
from __future__ import annotations
import argparse
import copy
import json
import re
import sys
from pathlib import Path

LOCAL = Path(__file__).resolve().parents[1]
NOTES = LOCAL / 'bistro_local' / 'notes'
OUTPUT = LOCAL / 'bistro_local' / 'web' / 'notes.json'
MODULES = ('atelier', 'bistro', 'manager', 'nla', 'sae', 'manifolds', 'salon', 'athanor', 'frame')


def slug(label: str) -> str:
    """ASCII label key, shared with the page: lower-case, non-alphanumerics → hyphen."""
    return re.sub(r'[^a-z0-9]+', '-', label.lower()).strip('-')


def _split_core_and_body(text: str) -> tuple[str, str]:
    """Split a note's Markdown into (core, body): first paragraph is core, remainder is md."""
    stripped = text.strip()
    if not stripped:
        return '', ''
    if stripped.startswith('Core: ') and '\n' in stripped and not re.search(r'\n\s*\n', stripped):
        first, rest = stripped.split('\n', 1)
        return first[6:].strip(), re.sub(r'^Body:\s*', '', rest.strip()).strip()
    parts = re.split(r'\n\s*\n', stripped, maxsplit=1)
    core = re.sub(r'^Core:\s*', '', parts[0].strip()).strip()
    if len(parts) == 1 or not parts[1].strip():
        return core, core
    body = re.sub(r'^Body:\s*', '', parts[1].strip()).strip()
    return core, body


def compile_notes(folder: Path = NOTES) -> dict:
    raw = {}
    for module in MODULES:
        file = folder / f'{module}.md'
        current = None
        option = None
        for n, line in enumerate(file.read_text(encoding='utf-8').splitlines(), 1):
            if line.startswith('### '):
                key = line[4:].strip()
                if not key.startswith(module + '.') or key in raw:
                    raise ValueError(f'{file}:{n}: duplicate or wrong-module key: {key}')
                current = {'lines': [], 'typical': '', 'source': '', 'options': {}, 'alias': '', 'option_ref': ''}
                raw[key] = current
                option = None
            elif line.startswith('#### '):
                if current is None:
                    raise ValueError(f'{file}:{n}: option outside a note')
                option = line[5:].strip()
                if option in current['options']:
                    raise ValueError(f'{file}:{n}: repeated option: {option}')
                current['options'][option] = []
            elif current is not None:
                if option is not None:
                    current['options'][option].append(line)
                else:
                    for prefix, prop in (('Typical: ', 'typical'), ('Source: ', 'source'),
                                         ('Alias: ', 'alias'), ('Options: ', 'option_ref')):
                        if line.startswith(prefix):
                            if current[prop]:
                                raise ValueError(f'{file}:{n}: repeated {prefix}')
                            current[prop] = line[len(prefix):].strip()
                            break
                    else:
                        current['lines'].append(line)
    default_aliases = {
        'salon.shots': 'salon.few-shot',
        'salon.generation-length': 'salon.max-new-tokens',
        'salon.samples-per-task': 'salon.n',
        'salon.run-name': 'salon.name',
        'salon.run-on': 'salon.target',
        'salon.metre-asked': 'salon.meter',
        'salon.options': 'salon.choices',
        'salon.scorer-arguments': 'salon.args',
        'salon.settings': 'salon.config',
    }
    for alias_key, target_key in default_aliases.items():
        if alias_key not in raw and target_key in raw:
            raw[alias_key] = {'lines': [], 'typical': '', 'source': '', 'alias': target_key, 'option_ref': '', 'options': {}}
    done = {}
    def resolve(key, stack=()):
        if key in done:
            return done[key]
        if key not in raw or key in stack:
            raise ValueError(f'missing or cyclic note reference: {" → ".join((*stack, key))}')
        r = raw[key]
        if r['alias']:
            if ''.join(r['lines']).strip() or r['options'] or r['typical'] or r['source'] or r['option_ref']:
                raise ValueError(f'{key}: Alias must be the only content')
            out = copy.deepcopy(resolve(r['alias'], (*stack, key)))
        else:
            out = {k: r[k] for k in ('typical', 'source')}
            out['core'], out['md'] = _split_core_and_body('\n'.join(r['lines']))
            out['options'] = copy.deepcopy(resolve(r['option_ref'], (*stack, key))['options']) if r['option_ref'] else {}
            for value, lines in r['options'].items():
                text = '\n'.join(lines).strip()
                if text.startswith('Note: '):
                    if '\n' in text:
                        raise ValueError(f'{key}/{value}: Note must be the only option content')
                    concept = resolve(text[6:].strip(), (*stack, key))
                    text = (
                        f"{concept['core']}\n\n{concept['md']}".strip()
                        if concept['core'] and concept['md'] != concept['core']
                        else concept['md']
                    )
                    for label, field in (('Typical', 'typical'), ('Source', 'source')):
                        if concept[field]:
                            text += f'\n\n{label}: {concept[field]}'
                out['options'][value] = text
            out = {k: out[k] for k in ('core', 'md', 'typical', 'source', 'options')}
        done[key] = out
        return out
    for key in raw:
        resolve(key)
    return dict(sorted(done.items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--check', action='store_true', help='fail if built JSON differs')
    ap.add_argument('--output', type=Path, default=OUTPUT)
    args = ap.parse_args()
    result = compile_notes()
    text = json.dumps(result, ensure_ascii=False, indent=2) + '\n'
    if args.check:
        if not args.output.is_file() or args.output.read_text(encoding='utf-8') != text:
            sys.exit('FAIL notes.json is stale; run local_mlx/packaging/build_notes.py')
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.output.with_suffix('.json.tmp')
        tmp.write_text(text, encoding='utf-8')
        tmp.replace(args.output)
    for module in MODULES:
        rows = [v for k, v in result.items() if k.startswith(module + '.')]
        print(f'{module}: {len(rows)} notes, {sum(len(v["options"]) for v in rows)} option explanations')
    print(f'PASS {len(result)} notes; deterministic JSON {"checked" if args.check else "built"}')

if __name__ == '__main__':
    main()
