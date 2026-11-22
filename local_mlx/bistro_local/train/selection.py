"""Block/module exceptions shared by the graph, header budget and MLX converter."""
from __future__ import annotations

import re


def mask_rows(value):
    if not isinstance(value, list):
        raise ValueError('Module exceptions must be a list of block, module and train values.')
    seen = set()
    for row in value:
        if not isinstance(row, dict) or set(row) != {'block', 'module', 'train'}:
            raise ValueError('Each module exception needs block, module and train.')
        b, m, t = row['block'], row['module'], row['train']
        if type(b) is not int or b < 0 or not isinstance(m, str) or not re.fullmatch(r'[\w]+(?:\.[\w]+)*', m) or type(t) is not bool:
            raise ValueError('Choose a nonnegative block, a relative module name and a boolean train value.')
        if (b, m) in seen:
            raise ValueError('A module cell may have only one exception.')
        seen.add((b, m))
    return value


def selected(s, block, name, n):
    from ..model_facts import selected_layers, target_names
    for row in mask_rows(s.get('module_mask', [])):
        if row['block'] == block and row['module'] == name:
            return row['train']
    targets = target_names(s.get('target_modules'))
    return block in selected_layers(s.get('layers'), n) and (not targets or any(name == t or name.endswith('.' + t) for t in targets))


def validate_cells(s, cells):
    cells = set(cells)
    for row in mask_rows(s.get('module_mask', [])):
        if (row['block'], row['module']) not in cells:
            raise ValueError(f"Block {row['block']} has no adaptable module {row['module']}.")


def graph_cell(name):
    m = re.search(r'(?:^|\.)(?:layers|h|blocks|layer)\.(\d+)\.(.+)$', name)
    return (int(m[1]), m[2]) if m else None


def install_torch(s):
    """Local child entry patch, before PEFT injects adapters; shared Space code stays unchanged."""
    if not s.get('module_mask'):
        return
    from bistro import trainer as T
    import torch.nn as nn
    from transformers.pytorch_utils import Conv1D
    original = T._safe_get_peft_model
    def inject(model, config):
        cells = {name: graph_cell(name) for name, mod in model.named_modules() if isinstance(mod, (nn.Linear, nn.Embedding, Conv1D))}
        cells = {name: cell for name, cell in cells.items() if cell is not None}
        validate_cells(s, cells.values())
        n = max((c[0] for c in cells.values()), default=-1) + 1
        chosen = [name for name, (b, rel) in cells.items() if selected(s, b, rel, n)]
        if not chosen:
            raise ValueError('Select at least one module cell to train.')
        config.target_modules = '(?:' + '|'.join(re.escape(name) for name in chosen) + ')'
        if hasattr(config, 'layers_to_transform'):
            config.layers_to_transform = None
        if hasattr(config, 'feedforward_modules'):
            wanted = config.feedforward_modules or []
            config.feedforward_modules = [name for name in chosen if any(name == t or name.endswith('.' + t) for t in wanted)]
        return original(model, config)
    T._safe_get_peft_model = inject
