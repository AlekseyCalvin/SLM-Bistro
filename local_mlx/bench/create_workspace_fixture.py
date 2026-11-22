"""Create the disposable 0.08M Llama fixture used by bench_workspace.py; no Hub downloads.

python local_mlx/bench/create_workspace_fixture.py /tmp/bistro-check/data/lms/tiny-fixture
"""
from pathlib import Path
import argparse


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    args=parser.parse_args()
    if args.folder.exists():
        raise SystemExit('Choose a new disposable folder; existing contents are preserved.')
    import torch
    from transformers import LlamaConfig,LlamaForCausalLM,PreTrainedTokenizerFast
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    torch.manual_seed(42)
    words=['<unk>','<s>','</s>','<pad>','user','assistant','system','hello','world','test','model','the','two','is']
    words += [f't{i}' for i in range(len(words),64)]
    tokenizer=Tokenizer(WordLevel({w:i for i,w in enumerate(words)},unk_token='<unk>'))
    tokenizer.pre_tokenizer=Whitespace()
    fast=PreTrainedTokenizerFast(tokenizer_object=tokenizer,unk_token='<unk>',bos_token='<s>',eos_token='</s>',pad_token='<pad>')
    fast.chat_template="{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}{{ eos_token }}\n{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"
    config=LlamaConfig(vocab_size=64,hidden_size=64,intermediate_size=128,num_hidden_layers=2,
                       num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=512,
                       bos_token_id=1,eos_token_id=2,pad_token_id=3)
    model=LlamaForCausalLM(config).eval()
    assert torch.isfinite(model(torch.tensor([[7,8]])).logits).all()
    args.folder.mkdir(parents=True)
    model.save_pretrained(args.folder,safe_serialization=True)
    fast.save_pretrained(args.folder)
    print(f'Created {sum(p.numel() for p in model.parameters()):,}-parameter test model in {args.folder}')
    print('Remove this test folder and its adapters/exports after the benchmark.')


if __name__=='__main__':main()
