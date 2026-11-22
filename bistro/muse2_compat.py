"""Native `transformers`-compatible implementation of the Muse2 architecture (Muse-research/Muse2-*).

The Muse2 repos ship only config + safetensors and point to an unpublished `muse` package, so
`AutoModelForCausalLM` cannot load them. This module re-implements the architecture (verified
against the checkpoint tensor names/shapes) and registers it with the Auto classes.
Hybrid: causal depthwise short-conv blocks + GQA full-attention blocks, SwiGLU MLP, RMSNorm, RoPE, tied embeddings.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, GenerationMixin, PreTrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast


class Muse2Config(PreTrainedConfig):
    model_type = "muse2"
    def __init__(self, vocab_size=65536, hidden_size=1024, intermediate_size=2560, num_hidden_layers=14,
                 num_attention_heads=16, num_key_value_heads=8, norm_eps=1e-5, conv_L_cache=3, conv_bias=False,
                 layer_types=None, max_position_embeddings=128000, tie_word_embeddings=True, **kwargs):
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.norm_eps = norm_eps
        self.conv_L_cache = conv_L_cache
        self.conv_bias = conv_bias
        self.layer_types = layer_types or ["conv" if i % 2 == 0 else "full_attention" for i in range(num_hidden_layers)]
        self.max_position_embeddings = max_position_embeddings

class _Muse2RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps
    def forward(self, x):
        return (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight

class _Muse2ConvMixer(nn.Module):
    def __init__(self, cfg: Muse2Config):
        super().__init__()
        self.k = int(getattr(cfg, "conv_L_cache", 3))
        self.conv = nn.Conv1d(cfg.hidden_size, cfg.hidden_size, kernel_size=self.k, groups=cfg.hidden_size, bias=bool(getattr(cfg, "conv_bias", False)))
    def forward(self, x):
        x_t = F.pad(x.transpose(1, 2), (self.k - 1, 0))
        return self.conv(x_t).transpose(1, 2)

def _apply_rope(x, cos, sin):
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)

class _Muse2AttnMixer(nn.Module):
    def __init__(self, cfg: Muse2Config):
        super().__init__()
        self.n_heads = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.head_dim = cfg.hidden_size // self.n_heads
        self.q_proj = nn.Linear(cfg.hidden_size, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.n_kv * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.n_kv * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.hidden_size, bias=False)
        rp = getattr(cfg, "rope_parameters", None) or {}
        self.theta = float(rp.get("rope_theta", getattr(cfg, "rope_theta", 1000000.0)))
    def forward(self, x):
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
        inv = 1.0 / (self.theta ** (torch.arange(0, self.head_dim, 2, device=x.device, dtype=torch.float32) / self.head_dim))
        pos = torch.arange(T, device=x.device, dtype=torch.float32)
        freqs = torch.outer(pos, inv)[None, None, :, :]
        cos, sin = freqs.cos().to(x.dtype), freqs.sin().to(x.dtype)
        q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
        if self.n_kv < self.n_heads:
            rep = self.n_heads // self.n_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=(T > 1))
        return self.o_proj(y.transpose(1, 2).contiguous().view(B, T, C))

class _Muse2MLP(nn.Module):
    def __init__(self, cfg: Muse2Config):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)
    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

class _Muse2Block(nn.Module):
    def __init__(self, cfg: Muse2Config, ltype: str):
        super().__init__()
        self.input_layernorm = _Muse2RMSNorm(cfg.hidden_size, cfg.norm_eps)
        self.mixer = _Muse2ConvMixer(cfg) if ltype == "conv" else _Muse2AttnMixer(cfg)
        self.post_attention_layernorm = _Muse2RMSNorm(cfg.hidden_size, cfg.norm_eps)
        self.mlp = _Muse2MLP(cfg)
    def forward(self, x):
        # Muse2 blocks are PARALLEL (conv/attention and MLP both read the same residual stream)
        return x + self.mixer(self.input_layernorm(x)) + self.mlp(self.post_attention_layernorm(x))

class _Muse2Backbone(nn.Module):
    def __init__(self, cfg: Muse2Config):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([_Muse2Block(cfg, lt) for lt in cfg.layer_types])
        self.norm = _Muse2RMSNorm(cfg.hidden_size, cfg.norm_eps)
    def forward(self, input_ids):
        x = self.embed_tokens(input_ids)
        for blk in self.layers:
            x = blk(x)
        return self.norm(x)

class Muse2ForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = Muse2Config
    base_model_prefix = "model"
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    def __init__(self, cfg: Muse2Config):
        super().__init__(cfg)
        self.model = _Muse2Backbone(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.post_init()
    def get_input_embeddings(self):
        return self.model.embed_tokens
    def set_input_embeddings(self, v):
        self.model.embed_tokens = v
    def get_output_embeddings(self):
        return self.lm_head
    def set_output_embeddings(self, v):
        self.lm_head = v
    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        return {"input_ids": input_ids}
    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        h = self.model(input_ids)
        logits = self.lm_head(h)
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)).float(), shift_labels.view(-1), ignore_index=-100)
        return CausalLMOutputWithPast(loss=loss, logits=logits)



def register_muse2() -> None:
    try:
        AutoConfig.register("muse2", Muse2Config)
    except Exception:
        pass
    try:
        AutoModelForCausalLM.register(Muse2Config, Muse2ForCausalLM)
    except Exception:
        pass


def patch_muse2_tokenizer(tok, cfg=None) -> None:
    """Muse2 was trained with `<|bos|>` first; its shipped chat template omits it. Prepend it (idempotent)."""
    try:
        mt = getattr(cfg, "model_type", "") if cfg is not None else ""
        if mt != "muse2":
            return
        tpl = getattr(tok, "chat_template", None)
        if isinstance(tpl, str) and "bos_token" not in tpl:
            tok.chat_template = "{{ bos_token }}" + tpl
    except Exception:
        pass
