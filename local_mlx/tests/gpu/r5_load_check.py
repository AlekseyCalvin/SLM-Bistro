"""R5 GPU verification: load a tiny local checkpoint through R5's resolved plan & runtime (under /tmp/bistro-gpu.lock)."""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

from p1_matrix import REPO, lock


def main() -> int:
    lease = lock()
    root = Path('/Volumes/soonRICO/bistro_local/_test/r5-gpu-load')
    try:
        shutil.rmtree(root, ignore_errors=True)
        os.environ.update(
            BISTRO_LOCAL_ROOT=str(root),
            BISTRO_SETTINGS_DIR=str(root / 'settings'),
            BISTRO_WORK_DIR=str(root / 'work'),
            HF_HUB_CACHE=str(root / 'hub'),
            HF_DATASETS_CACHE=str(root / 'datasets'),
            TOKENIZERS_PARALLELISM='false',
        )
        for p in (str(REPO / 'local_mlx'), str(REPO)):
            if p not in sys.path:
                sys.path.insert(0, p)

        root.mkdir(parents=True, exist_ok=True)
        src = root / 'tiny-llama'
        src.mkdir()

        from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
        from tokenizers import Tokenizer, models, pre_tokenizers

        tok_obj = Tokenizer(models.WordLevel(
            {'[UNK]': 0, '[EOS]': 1, '[PAD]': 2, 'hello': 3, 'world': 4},
            unk_token='[UNK]',
        ))
        tok_obj.pre_tokenizer = pre_tokenizers.Whitespace()
        tok = PreTrainedTokenizerFast(tokenizer_object=tok_obj, unk_token='[UNK]', eos_token='[EOS]', pad_token='[PAD]')
        tok.save_pretrained(src)

        model = LlamaForCausalLM(LlamaConfig(
            vocab_size=8, hidden_size=32, intermediate_size=64,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
            max_position_embeddings=64, bos_token_id=1, eos_token_id=1, pad_token_id=2,
        ))
        model.save_pretrained(src)
        del model

        from bistro_local import library_api
        from bistro_local.dual import DUAL

        reg = library_api.api_register({}, {'model': str(src), 'kind': 'model', 'select': True})
        assert reg['facts']['format'] == 'safetensors'
        loading = library_api.api_loading({}, {'model': str(src), 'quant': 'dynamic_int8'})
        assert loading['quantizations'][0]['id'] == 'dynamic_int4'
        assert loading['prediction']['required_bytes'] > 0

        # 1. Load via MLX (auto -> torch) with R5 default precision.
        msg_mlx = DUAL.load('', custom_repo=str(src), dtype_choice='float16', quant_choice='none', load_mode='MLX (auto → torch)')
        print('PASS MLX load:', msg_mlx)
        DUAL.unload()

        # 2. Load via mixed-precision plan (R5 composer output format).
        plan = json.dumps({'attention': 'int8', 'mlp': 'keep', 'act': 'auto'})
        msg_plan = DUAL.load('', custom_repo=str(src), dtype_choice='float32', quant_choice=f'plan:{plan}', load_mode='torch · CPU')
        print('PASS plan load:', msg_plan)
        DUAL.unload()
        return 0
    finally:
        try:
            from bistro_local.dual import DUAL
            DUAL.unload()
        except Exception:
            pass
        shutil.rmtree(root, ignore_errors=True)
        lease.release()


if __name__ == '__main__':
    raise SystemExit(main())
