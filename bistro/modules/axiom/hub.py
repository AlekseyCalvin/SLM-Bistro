"""Load an exported Axiom-1 model (export_hf.py output, local folder or Hugging Face repo id)."""
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

from .lm import LM


def load(path_or_repo, device="cpu"):
    """-> (model, tokenizer, config). A path that is not a local folder is downloaded from the Hugging Face Hub."""
    p = Path(path_or_repo)
    if not p.is_dir():
        from huggingface_hub import snapshot_download
        p = Path(snapshot_download(str(path_or_repo)))
    meta = json.loads((p / "config.json").read_text(encoding="utf-8"))
    model = LM(meta["axiom_config"])
    model.load_state_dict(load_file(str(p / "model.safetensors")))
    return model.to(device).eval(), Tokenizer.from_file(str(p / "tokenizer.json")), meta
