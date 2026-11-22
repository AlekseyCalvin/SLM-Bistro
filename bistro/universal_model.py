"""Universal Causal LM Architecture Synthesizer and Weight Component Mapper.

Provides on-the-fly programmatic model synthesis and weight mapping for:
1. Converting arbitrary PyTorch weights (.pt, .bin, .pth) to safetensors.
2. Inspecting weight tensors (via HTTP range header / safetensors metadata without full downloads).
3. Synthesizing PretrainedConfig and UniversalCausalLM instances matching arbitrary transformer weights.
4. Auto-mapping state dict keys (e.g. `blocks.` -> `layers.`, `wq`/`wk`/`wv` -> `q_proj`/`k_proj`/`v_proj`).
"""
from __future__ import annotations

import math
import os
import re
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GenerationConfig, GenerationMixin, PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast


class UniversalConfig(PretrainedConfig):
    model_type = "universal_causal_lm"

    def __init__(
        self,
        vocab_size: int = 32000,
        hidden_size: int = 512,
        num_hidden_layers: int = 8,
        num_attention_heads: int = 8,
        num_key_value_heads: int = 8,
        head_dim: int = 64,
        intermediate_size: int = 1408,
        norm_type: str = "rmsnorm",
        has_bias: bool = False,
        qk_norm: bool = False,
        activation: str = "silu",
        tie_word_embeddings: bool = True,
        max_position_embeddings: int = 2048,
        rope_theta: float = 10000.0,
        **kwargs: Any,
    ):
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim or (hidden_size // num_attention_heads)
        self.intermediate_size = intermediate_size
        self.norm_type = norm_type
        self.has_bias = has_bias
        self.qk_norm = qk_norm
        self.activation = activation
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta


class FastRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class UniversalAttention(nn.Module):
    def __init__(self, cfg: UniversalConfig):
        super().__init__()
        self.hidden_size = cfg.hidden_size
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.qk_norm = cfg.qk_norm
        bias = cfg.has_bias

        self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=bias)

        if self.qk_norm:
            self.q_norm = FastRMSNorm(self.head_dim)
            self.k_norm = FastRMSNorm(self.head_dim)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b_sz, seq_len, _ = x.shape
        q = self.q_proj(x).view(b_sz, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(b_sz, seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(b_sz, seq_len, self.num_kv_heads, self.head_dim)

        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        # Broadcast RoPE: (1, seq_len, 1, head_dim)
        cos_s = cos[:seq_len, :].unsqueeze(0).unsqueeze(2)
        sin_s = sin[:seq_len, :].unsqueeze(0).unsqueeze(2)

        half = self.head_dim // 2
        q_rot = torch.cat((-q[..., half:], q[..., :half]), dim=-1)
        q = (q * cos_s) + (q_rot * sin_s)

        k_rot = torch.cat((-k[..., half:], k[..., :half]), dim=-1)
        k = (k * cos_s) + (k_rot * sin_s)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if self.num_kv_heads != self.num_heads:
            rep = self.num_heads // self.num_kv_heads
            k = torch.repeat_interleave(k, rep, dim=1)
            v = torch.repeat_interleave(v, rep, dim=1)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(b_sz, seq_len, -1)
        return self.o_proj(out)


class UniversalMLP(nn.Module):
    def __init__(self, cfg: UniversalConfig):
        super().__init__()
        self.is_gated = "silu" in cfg.activation.lower() or cfg.intermediate_size > 0
        bias = cfg.has_bias
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=bias)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=bias)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class UniversalBlock(nn.Module):
    def __init__(self, cfg: UniversalConfig):
        super().__init__()
        if cfg.norm_type == "layernorm":
            self.input_layernorm = nn.LayerNorm(cfg.hidden_size, eps=1e-5)
            self.post_attention_layernorm = nn.LayerNorm(cfg.hidden_size, eps=1e-5)
        else:
            self.input_layernorm = FastRMSNorm(cfg.hidden_size, eps=1e-5)
            self.post_attention_layernorm = FastRMSNorm(cfg.hidden_size, eps=1e-5)

        self.attn = UniversalAttention(cfg)
        self.mlp = UniversalMLP(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.input_layernorm(x), cos, sin)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class UniversalCausalLM(PreTrainedModel, GenerationMixin):
    config_class = UniversalConfig
    base_model_prefix = "model"

    def __init__(self, config: UniversalConfig):
        super().__init__(config)
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([UniversalBlock(config) for _ in range(config.num_hidden_layers)])
        if config.norm_type == "layernorm":
            self.norm = nn.LayerNorm(config.hidden_size, eps=1e-5)
        else:
            self.norm = FastRMSNorm(config.hidden_size, eps=1e-5)

        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if getattr(config, "tie_word_embeddings", True):
            self.lm_head.weight = self.embed_tokens.weight

        self.generation_config = GenerationConfig.from_model_config(config)
        self.main_input_name = "input_ids"

        # Precompute RoPE table
        dim = config.head_dim
        inv_freq = 1.0 / (float(config.rope_theta) ** (torch.arange(0, dim, 2).float() / dim))
        t = torch.arange(max(2048, config.max_position_embeddings)).float()
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("rope_cos", emb.cos(), persistent=False)
        self.register_buffer("rope_sin", emb.sin(), persistent=False)

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.embed_tokens = value

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        self.lm_head = new_embeddings

    def prepare_inputs_for_generation(self, input_ids: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        return {"input_ids": input_ids}

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast:
        if input_ids is None:
            raise ValueError("UniversalCausalLM requires input_ids")
        x = self.embed_tokens(input_ids)
        cos, sin = self.rope_cos.to(x.device), self.rope_sin.to(x.device)
        for layer in self.layers:
            x = layer(x, cos, sin)
        x = self.norm(x)
        logits = self.lm_head(x)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

        return CausalLMOutputWithPast(loss=loss, logits=logits)


def map_component_keys(source_keys: list[str]) -> dict[str, str]:
    """Map idiosyncratic weight names (blocks.*, tok_emb.*, query.*, etc.) onto standard model parameter paths."""
    mapping = {}
    for k in source_keys:
        nk = k
        # Layer prefixes
        nk = re.sub(r"^(?:model\.)?blocks\.", "layers.", nk)
        nk = re.sub(r"^(?:transformer\.)?h\.", "layers.", nk)
        nk = re.sub(r"^transformer\.layers\.", "layers.", nk)

        # Embeddings & Norms
        nk = re.sub(r"^(?:model\.)?tok_emb\.", "embed_tokens.", nk)
        nk = re.sub(r"^(?:transformer\.)?wte\.", "embed_tokens.", nk)
        nk = re.sub(r"^(?:transformer\.)?word_embeddings\.", "embed_tokens.", nk)
        nk = re.sub(r"^(?:model\.)?norm\.", "norm.", nk)
        nk = re.sub(r"^(?:transformer\.)?ln_f\.", "norm.", nk)
        nk = re.sub(r"^final_norm\.", "norm.", nk)
        nk = re.sub(r"^final_layernorm\.", "norm.", nk)

        # Attention projections
        nk = re.sub(r"\.attn\.wq\.", ".attn.q_proj.", nk)
        nk = re.sub(r"\.attn\.wk\.", ".attn.k_proj.", nk)
        nk = re.sub(r"\.attn\.wv\.", ".attn.v_proj.", nk)
        nk = re.sub(r"\.attn\.wo\.", ".attn.o_proj.", nk)
        nk = re.sub(r"\.attention\.query\.", ".attn.q_proj.", nk)
        nk = re.sub(r"\.attention\.key\.", ".attn.k_proj.", nk)
        nk = re.sub(r"\.attention\.value\.", ".attn.v_proj.", nk)
        nk = re.sub(r"\.attention\.out\.", ".attn.o_proj.", nk)

        # Attention layer norms
        nk = re.sub(r"\.attn_norm\.", ".input_layernorm.", nk)
        nk = re.sub(r"\.norm1\.", ".input_layernorm.", nk)
        nk = re.sub(r"\.ln_1\.", ".input_layernorm.", nk)

        # FFN layer norms
        nk = re.sub(r"\.ffn_norm\.", ".post_attention_layernorm.", nk)
        nk = re.sub(r"\.norm2\.", ".post_attention_layernorm.", nk)
        nk = re.sub(r"\.ln_2\.", ".post_attention_layernorm.", nk)

        # FFN projections
        nk = re.sub(r"\.ffn\.w_gate\.", ".mlp.gate_proj.", nk)
        nk = re.sub(r"\.ffn\.w_up\.", ".mlp.up_proj.", nk)
        nk = re.sub(r"\.ffn\.w_down\.", ".mlp.down_proj.", nk)
        nk = re.sub(r"\.mlp\.dense_h_to_4h\.", ".mlp.gate_proj.", nk)
        nk = re.sub(r"\.mlp\.dense_4h_to_h\.", ".mlp.down_proj.", nk)

        mapping[k] = nk
    return mapping


def inspect_weights_metadata(repo_id: str, token: str | None = None) -> dict[str, tuple[list[int], str]]:
    """Query tensor metadata directly via HuggingFace Hub range headers without downloading the full weight payload."""
    try:
        from huggingface_hub import get_safetensors_metadata

        meta = get_safetensors_metadata(repo_id, token=token)
        for fm in meta.files_metadata.values():
            if fm.tensors:
                return {k: (list(t.shape), str(t.dtype)) for k, t in fm.tensors.items()}
    except Exception:
        pass
    return {}


def infer_universal_config(
    repo_id: str,
    raw_cfg: dict[str, Any] | None = None,
    tensor_specs: dict[str, tuple[list[int], str]] | None = None,
    token: str | None = None,
) -> UniversalConfig:
    """Derive structural hyperparameters programmatically from weight tensor dimensions and/or raw config fields."""
    raw = raw_cfg or {}
    specs = tensor_specs or inspect_weights_metadata(repo_id, token=token)
    if not specs and not raw:
        # nothing readable (gated, private or missing repo): defaults would make an unrelated random model
        raise ValueError(f"no config.json or weight metadata readable for `{repo_id}`")

    vocab_size = raw.get("vocab_size") or raw.get("vocab")
    hidden_size = raw.get("hidden_size") or raw.get("d_model") or raw.get("n_embd")
    num_layers = raw.get("num_hidden_layers") or raw.get("num_layers") or raw.get("n_layers") or raw.get("layers")
    n_heads = raw.get("num_attention_heads") or raw.get("n_heads") or raw.get("num_heads")
    n_kv_heads = raw.get("num_key_value_heads") or raw.get("n_kv_heads")
    head_dim = raw.get("head_dim")
    inter_size = raw.get("intermediate_size") or raw.get("ffn_hidden")
    qk_norm = bool(raw.get("qk_norm", False))

    if specs:
        # 1. Infer embedding dimensions
        for k, (shape, _) in specs.items():
            if any(emb_name in k for emb_name in ("embed_tokens", "tok_emb", "wte", "word_embeddings")):
                if len(shape) == 2:
                    if not vocab_size:
                        vocab_size = shape[0]
                    if not hidden_size:
                        hidden_size = shape[1]
                    break

        # 2. Infer layer count
        layer_indices = set()
        for k in specs:
            m = re.search(r"\.(?:layers|blocks|h)\.(\d+)\.", k)
            if m:
                layer_indices.add(int(m.group(1)))
        if layer_indices and not num_layers:
            num_layers = max(layer_indices) + 1

        # 3. Infer attention projections
        for k, (shape, _) in specs.items():
            if ".q_norm." in k or ".k_norm." in k:
                qk_norm = True
            if any(q_name in k for q_name in ("q_proj", "attn.wq", "attention.query")):
                if not head_dim and "head_dim" not in raw:
                    head_dim = 64
                if not n_heads and hidden_size and head_dim:
                    n_heads = shape[0] // head_dim
            if any(k_name in k for k_name in ("k_proj", "attn.wk", "attention.key")):
                if not n_kv_heads and head_dim:
                    n_kv_heads = shape[0] // head_dim

        # 4. Infer FFN / MLP dimensions
        for k, (shape, _) in specs.items():
            if any(f_name in k for f_name in ("gate_proj", "w_gate", "dense_h_to_4h")):
                if not inter_size:
                    inter_size = shape[0]

    vocab_size = int(vocab_size or 32000)
    hidden_size = int(hidden_size or 512)
    num_layers = int(num_layers or 8)
    n_heads = int(n_heads or max(1, hidden_size // 64))
    head_dim = int(head_dim or (hidden_size // n_heads))
    n_kv_heads = int(n_kv_heads or n_heads)
    inter_size = int(inter_size or (hidden_size * 4))

    return UniversalConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        num_attention_heads=n_heads,
        num_key_value_heads=n_kv_heads,
        head_dim=head_dim,
        intermediate_size=inter_size,
        norm_type="rmsnorm",
        qk_norm=qk_norm,
        tie_word_embeddings=True,
    )


def convert_weights_to_safetensors(
    weight_file_or_repo: str,
    output_safetensors_path: str | None = None,
    token: str | None = None,
) -> str:
    """Convert raw PyTorch weights (.pt, .bin, .pth) to standard safetensors format."""
    from safetensors.torch import save_file

    weight_file_path = weight_file_or_repo
    if not os.path.isfile(weight_file_path):
        from huggingface_hub import HfApi, hf_hub_download

        api = HfApi(token=token)
        files = api.list_repo_files(weight_file_or_repo)
        pt_files = [f for f in files if f.endswith((".pt", ".bin", ".pth")) and not f.startswith(".")]
        if not pt_files:
            raise FileNotFoundError(f"No PyTorch weight file (.pt/.bin/.pth) found in {weight_file_or_repo}")
        weight_file_path = hf_hub_download(weight_file_or_repo, pt_files[0], token=token)

    dir_path = os.path.dirname(weight_file_path)
    out_path = output_safetensors_path or os.path.join(dir_path, "model.safetensors")
    if os.path.isfile(out_path):
        return out_path

    state_dict = torch.load(weight_file_path, map_location="cpu", weights_only=False)
    # Unwrap state dict if enclosed in a metadata dictionary
    if isinstance(state_dict, dict):
        for candidate_key in ("state_dict", "model", "model_state_dict"):
            if candidate_key in state_dict and isinstance(state_dict[candidate_key], dict):
                state_dict = state_dict[candidate_key]
                break

    # Ensure all tensors are contiguous
    state_dict = {
        k: v.contiguous() if isinstance(v, torch.Tensor) else v
        for k, v in state_dict.items()
        if isinstance(v, torch.Tensor)
    }
    save_file(state_dict, out_path)
    base_sf = os.path.splitext(weight_file_path)[0] + ".safetensors"
    if base_sf != out_path and not os.path.exists(base_sf):
        try:
            os.symlink(out_path, base_sf)
        except Exception:
            pass
    return out_path


def load_synthesized_model(
    repo_id_or_path: str,
    config: UniversalConfig | None = None,
    token: str | None = None,
    dtype: torch.dtype | None = None,
) -> UniversalCausalLM:
    """Load or synthesize a UniversalCausalLM with automated component mapping and safetensors conversion."""
    cfg = config or infer_universal_config(repo_id_or_path, token=token)
    model = UniversalCausalLM(cfg)
    model.post_init()

    from huggingface_hub import HfApi, hf_hub_download
    from safetensors.torch import load_file

    sf_path = None
    if os.path.isdir(repo_id_or_path):
        candidates = [os.path.join(repo_id_or_path, f) for f in os.listdir(repo_id_or_path) if f.endswith(".safetensors")]
        if candidates:
            sf_path = candidates[0]
        else:
            pt_files = [os.path.join(repo_id_or_path, f) for f in os.listdir(repo_id_or_path) if f.endswith((".pt", ".bin", ".pth"))]
            if pt_files:
                sf_path = convert_weights_to_safetensors(pt_files[0])
    else:
        try:
            sf_path = hf_hub_download(repo_id_or_path, "model.safetensors", token=token)
        except Exception:
            try:
                files = HfApi(token=token).list_repo_files(repo_id_or_path)
                sf_files = [f for f in files if f.endswith(".safetensors")]
                if sf_files:
                    sf_path = hf_hub_download(repo_id_or_path, sf_files[0], token=token)
                else:
                    pt_files = [f for f in files if f.endswith((".pt", ".bin", ".pth"))]
                    if pt_files:
                        dl = hf_hub_download(repo_id_or_path, pt_files[0], token=token)
                        sf_path = convert_weights_to_safetensors(dl)
            except Exception:
                pass

    if sf_path and os.path.isfile(sf_path):
        raw_weights = load_file(sf_path)
        comp_map = map_component_keys(list(raw_weights.keys()))
        mapped = {comp_map.get(k, k): v for k, v in raw_weights.items()}
        model.load_state_dict(mapped, strict=False)

    if dtype is not None and dtype != torch.float32:
        model = model.to(dtype=dtype)
    return model
