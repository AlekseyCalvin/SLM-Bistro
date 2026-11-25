"""Speculative decoding for the BISTRO chat: a cheap proposer drafts several tokens, the loaded model checks them in one
forward pass, and only tokens the loaded model would itself have produced are kept, so output quality is unchanged.
CPU decode is weight-bandwidth bound, so checking k tokens costs about as much as generating one.

Modes
- draft model: any small causal LM (transformers assisted generation, Leviathan et al. 2023). A tokenizer that differs
  from the target's switches to Universal Assisted Generation (Timor et al. 2025).
- self · early exit: the first (1 − f)·L layers plus the final norm and LM head draft (LayerSkip, Elhoushi et al. 2024).
- self · layer skip: a fraction f of the middle layers is skipped while drafting (Draft & Verify, Zhang et al. 2024;
  SWIFT, Xia et al. 2025). The skipped set is picked once per model by top-1 agreement with the full model on the
  prompt's last tokens, among evenly spread, contiguous-middle and late-half patterns.
- block drafter: DFlash-family drafters trained on the target's hidden states (vLLM `speculators` checkpoints and
  z-lab / SGLang ones). A small transformer drafts a whole block in one pass, attending to fused target hidden states
  as keys/values: DFlash (Chen et al. 2026), DSpark adds a low-rank Markov logit bias between block positions and a
  confidence head (Cheng et al. 2026), DFlash2 adds local dynamic convolutions and a bilinear top-k reranker, DFlare
  mixes target layers per draft layer with softmax weights and separate context K/V projections (arXiv 2606.02091).
  Verification follows Leviathan et al.: greedy drafts are accepted with probability p(x) under the processed target
  distribution, a rejection resamples from p with x removed. Caches with recurrent state (Mamba / conv / linear
  attention layers) cannot be cropped, so they are snapshotted before each check and rebuilt from accepted tokens."""
from __future__ import annotations

import copy
import json
import re
import time
from collections import OrderedDict
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from .accel import ACCEL
from .interp.hooks import locate, unwrap
from .telemetry import log_space

SPEC_MODES = ["off", "draft model", "self · early exit", "self · layer skip",
              "block drafter (DFlash · DSpark · DFlash2 · DFlare)"]
BLOCK_MODE = SPEC_MODES[-1]

DRAFT_PRESETS = [
    "HuggingFaceTB/SmolLM2-135M-Instruct",
    "HuggingFaceTB/SmolLM2-360M-Instruct",
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen3-0.6B",
    "LiquidAI/LFM2.5-1.2B-Instruct-DSpark",
    "rasyosef/Qwen3-1.7B-DFlash2",
    "rasyosef/Qwen3.5-2B-DSpark-v2",
    "satgeze/Qwen3.5-0.8B-DSpark::v03",
    "rasyosef/gemma-4-E2B-it-dflash2",
    "d0rj/t5gemma-2-1b-1b.dspark-large",
    "d0rj/t5gemma-2-1b-1b.dflash-large",
    "d0rj/t5gemma-2-1b-1b.dflare-large",
]


class SpecStats:
    def __init__(self):
        self.steps = self.drafted = self.accepted = self.passes = 0
        self.t_draft = self.t_verify = self.t_fix = 0.0
        self.note = ""

    def line(self) -> str:
        if self.steps:
            t = self.t_draft + self.t_verify + self.t_fix
            split = (f" · time draft {self.t_draft / t:.0%} · verify {self.t_verify / t:.0%}"
                     + (f" · rollback {self.t_fix / t:.0%}" if self.t_fix else "")) if t else ""
            return (f"spec {(self.accepted + self.steps) / self.steps:.2f} tok/check · "
                    f"{self.accepted}/{self.drafted} drafts kept{split}{self.note}")
        if self.passes:
            return f"spec {self.note.strip(' ·')}" if self.note else ""
        return self.note.strip(" ·")


LAST = SpecStats()
_DRAFTS: dict[str, tuple] = {}
_SKIP_CACHE: dict[tuple, list[int]] = {}


# ── self-speculation: a view of the model that skips some decoder blocks ───────────────────────────────────────────
class _Skip(nn.Module):
    """Stands in for a skipped block: returns its hidden-state input in the block's own output format (`kind`, recorded
    by `block_kinds`, else learned from one real call), so per-layer indexing (layer types, cache slots) stays aligned."""

    def __init__(self, block: nn.Module, kind=None):
        super().__init__()
        object.__setattr__(self, "inner", block)
        self.kind = kind

    def forward(self, *args, **kwargs):
        h = args[0] if args else next((kwargs[k] for k in ("hidden_states", "x", "hidden_state", "input") if k in kwargs), None)
        if self.kind is None or self.kind == "run" or h is None:
            out = self.inner(*args, **kwargs)
            if self.kind is None:
                self.kind = "t" if isinstance(out, torch.Tensor) else (len(out) if isinstance(out, tuple) else "run")
            return out
        return h if self.kind == "t" else (h,) + (None,) * (self.kind - 1)


def _shallow(m: nn.Module) -> nn.Module:
    c = copy.copy(m)
    c._modules = OrderedDict(m._modules)
    for k in ("_forward_hooks", "_forward_pre_hooks", "_forward_hooks_with_kwargs", "_forward_pre_hooks_with_kwargs",
              "_forward_hooks_always_called"):
        if hasattr(m, k):
            setattr(c, k, OrderedDict())
    return c


_KINDS: dict[int, list] = {}


@torch.inference_mode()
def block_kinds(model, ids: torch.Tensor) -> list:
    """Each decoder block's output format (tensor, or tuple length), from one hooked forward of a few tokens."""
    key = id(unwrap(model))
    if key not in _KINDS:
        blocks = locate(model).blocks
        kinds = [None] * len(blocks)
        dev = next((p.device for p in unwrap(model).parameters()), ids.device)

        def rec(i):
            def hook(mod, args, out):
                kinds[i] = "t" if isinstance(out, torch.Tensor) else (len(out) if isinstance(out, tuple) else "run")
            return hook
        hs = [b.register_forward_hook(rec(i)) for i, b in enumerate(blocks)]
        try:
            model(input_ids=ids[:, -8:].to(dev), use_cache=False)
        finally:
            for h in hs:
                h.remove()
        _KINDS.clear()
        _KINDS[key] = kinds
    return _KINDS[key]


def skip_view(model: nn.Module, skip: set[int], kinds: list | None = None) -> nn.Module:
    """A model object sharing every weight with `model` whose decoder blocks in `skip` are bypassed."""
    sites = locate(model)
    parts = sites.path.split(".")
    view = _shallow(model)
    view.__dict__.pop("_bistro_sites", None)
    pv, po = view, model
    for p in parts[:-1]:
        child = _shallow(getattr(po, p))
        setattr(pv, p, child)
        pv, po = child, getattr(po, p)
    blocks = getattr(po, parts[-1])
    kinds = kinds or [None] * len(blocks)
    setattr(pv, parts[-1], nn.ModuleList([_Skip(b, kinds[i]) if i in skip else b for i, b in enumerate(blocks)]))
    if getattr(model, "generation_config", None) is not None:
        view.generation_config = copy.deepcopy(model.generation_config)
    return view


def _skip_patterns(L: int, f: float) -> dict[str, list[int]]:
    n = max(1, min(L - 2, round(f * L)))
    lo, hi = 1, L - 1  # never skip the first block (cache length is read from it) or the last
    span = list(range(lo, hi))
    even = sorted({span[int(i * len(span) / n)] for i in range(n)})
    mid0 = max(lo, (L - n) // 2)
    late = [i for i in range(L // 2, hi)]
    late = late[::max(1, len(late) // n)][:n] if len(late) >= n else late
    return {"even": even, "middle": list(range(mid0, min(hi, mid0 + n))), "late-half": late}


@torch.inference_mode()
def pick_skip(model, tok_ids: torch.Tensor, f: float, mode: str) -> list[int]:
    L = locate(model).n_layers
    if mode == "self · early exit":
        keep = max(1, round(L * (1 - f)))
        return list(range(keep, L))
    key = (id(unwrap(model)), round(f, 3))
    if key in _SKIP_CACHE:
        return _SKIP_CACHE[key]
    pats = _skip_patterns(L, f)
    dev = next((p.device for p in unwrap(model).parameters()), tok_ids.device)
    ids = tok_ids[:, -48:].to(dev)
    if ids.shape[1] < 8:
        _SKIP_CACHE[key] = pats["even"]
        return pats["even"]
    full = model(input_ids=ids, use_cache=False).logits[0].argmax(-1)
    kinds = block_kinds(model, ids)
    best, best_s = pats["even"], -1.0
    for name, sk in pats.items():
        v = skip_view(model, set(sk), kinds)
        s = float((v(input_ids=ids, use_cache=False).logits[0].argmax(-1) == full).float().mean())
        log_space("SPEC", f"layer-skip pattern `{name}` {sk} · top-1 agreement {s:.2f}")
        if s > best_s:
            best, best_s = sk, s
    _SKIP_CACHE[key] = best
    return best


# ── draft models ──────────────────────────────────────────────────────────────────────────────────────────────────
def _target_scheme(model) -> str | None:
    """The CPU kernel scheme the target's Linears run on, so the draft can run on the same one (a float draft
    beside an int8 target costs nearly as much per token as the target itself)."""
    from .cpu_kernels import SCHEMES
    for m in model.modules():
        if type(m).__module__.startswith("torch.ao.nn.quantized.dynamic"):
            return "dynamic_fp16" if getattr(getattr(m, "_packed_params", None), "dtype", None) == torch.float16 else "dynamic_int8"
        for name, cls in SCHEMES.items():
            if isinstance(m, cls):
                return name
    return None


def _load_draft(repo: str, token: str | None, dtype: torch.dtype, scheme: str | None = None, device: torch.device | str | None = None):
    dev_key = str(torch.device(device)) if device is not None else "cpu"
    key = f"{repo}|{dtype}|{scheme}|{dev_key}"
    if key in _DRAFTS:
        return _DRAFTS[key]
    from transformers import AutoModelForCausalLM, AutoTokenizer
    _DRAFTS.clear()
    log_space("SPEC", f"Loading draft model `{repo}` ({str(dtype)[6:]}{' · ' + scheme if scheme else ''}{' · ' + dev_key if dev_key != 'cpu' else ''})")
    m = AutoModelForCausalLM.from_pretrained(repo, dtype=dtype, token=token, trust_remote_code=True).eval()
    if dev_key != "cpu":
        m = m.to(device)
    elif scheme == "dynamic_int8":
        from .cpu_kernels import dynamic_int8_inplace
        dynamic_int8_inplace(m)
    elif scheme == "dynamic_fp16":
        from .cpu_kernels import dynamic_fp16_inplace
        dynamic_fp16_inplace(m)
    elif scheme:
        from .cpu_kernels import quantize_linears
        quantize_linears(m, scheme)
    t = AutoTokenizer.from_pretrained(repo, token=token, trust_remote_code=True)
    _DRAFTS[key] = (m, t)
    return m, t


def _same_vocab(a, b) -> bool:
    try:
        return len(a) == len(b) and a.get_vocab() == b.get_vocab()
    except Exception:
        return False


# ── DFlash-family block drafters ─────────────────────────────────────────────────────────────────────────────────
def _rms(x, w, eps):
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()


def _lin(x, m):
    q = m.__dict__.get("_q")
    if q is not None:
        return q(x[None]).squeeze(0) if x.dim() == 1 else q(x)
    w = m.weight
    if x.device != w.device or x.dtype != w.dtype:
        x = x.to(device=w.device, dtype=w.dtype)
    return F.linear(x, w, getattr(m, "bias", None)).float()


def _cpu_draft_scheme(tgt_scheme: str | None) -> str | None:
    """The drafter's CPU Linear scheme. fbgemm/x86 keep the Space's choice; QNNPACK (Arm) has no fp16 prepack, so
    it takes dynamic int8; with no quantized engine the drafter keeps its float weights."""
    engines = set(getattr(torch.backends.quantized, "supported_engines", ()) or ())
    if "fbgemm" in engines or "x86" in engines:
        return "dynamic_int8" if tgt_scheme == "dynamic_int8" else "dynamic_fp16"
    if "qnnpack" in engines:
        if getattr(torch.backends.quantized, "engine", None) == "none":
            torch.backends.quantized.engine = "qnnpack"
        return "dynamic_int8"
    return None


def _quantize_tree(root: nn.Module, scheme: str) -> int:
    """Give each drafter matrix an fbgemm dynamic Linear (`_lin` prefers it). Drafter precision only moves the
    acceptance rate, never the output: the target verifies every token. The float weight stays for indexed lookups."""
    from torch.ao.nn.quantized.dynamic import Linear as DynLinear
    from torch.ao.quantization import default_dynamic_qconfig, float16_dynamic_qconfig
    qc = default_dynamic_qconfig if scheme == "dynamic_int8" else float16_dynamic_qconfig
    n = 0
    for m in root.modules():
        w = m._parameters.get("weight")
        if w is None or w.dim() != 2 or min(w.shape) < 64:
            continue
        b = m._parameters.get("bias")
        lin = nn.Linear(w.shape[1], w.shape[0], bias=b is not None)
        lin.weight.data, lin.qconfig = w.data.float(), qc
        if b is not None:
            lin.bias.data = b.data.float()
        m.__dict__["_q"] = DynLinear.from_float(lin)
        n += 1
    return n


def _tree(sd: dict) -> nn.Module:
    root = nn.Module()
    for k, v in sd.items():
        parts = k.split(".")
        m = root
        for p in parts[:-1]:
            if p not in m._modules:
                m.add_module(p, nn.Module())
            m = m._modules[p]
        if v.is_floating_point():
            m.register_parameter(parts[-1], nn.Parameter(v, requires_grad=False))
        else:
            m.register_buffer(parts[-1], v)
    return root


def _spec_config(cj: dict) -> SimpleNamespace:
    """Normalize speculators / z-lab / SGLang / DeepSpec drafter configs."""
    if "speculators_model_type" in cj:
        algo = cj["speculators_model_type"]
        lc = dict(cj.get("transformer_layer_config") or {})
        aux = list(cj["aux_hidden_state_layer_ids"])
        convention = "hf"           # hidden_states[id]: output of block id − 1, id 0 = embeddings
        if lc.get("verifier_hidden_states_are_normalized") or cj.get("verifier_hidden_states_are_normalized"):
            convention = "normed"   # block id's normalized MLP branch before its residual add (Gemma post-FFN norm)
        mask = cj.get("mask_token_id")
        # anchor sampling: explicit flag, else a proposal of `block_size` tokens (anchor + block − 1 masks would give one
        # fewer); speculators ≤ 0.7 DSpark checkpoints draft from the masks only
        props = [m.get("speculative_tokens") for m in (cj.get("speculators_config") or {}).get("proposal_methods") or []]
        sfa = cj.get("sample_from_anchor")
        if sfa is None:
            sfa = props[0] == int(cj.get("block_size", 8)) if props and props[0] else algo == "dspark"
    else:
        dc = cj.get("dflash_config") or {}
        lc = dict(cj)
        aux = list(dc.get("target_layer_ids") or cj.get("target_layer_ids") or [])
        convention = "block"        # z-lab reads hidden_states[id + 1]: output of block id
        mask = dc.get("mask_token_id", cj.get("mask_token_id"))
        algo = "dspark" if cj.get("markov_rank") else "dflash"
        sfa = cj.get("sample_from_anchor", algo == "dspark")
    rp = lc.get("rope_parameters") or {}
    if isinstance(rp, dict) and "rope_theta" not in rp and any(isinstance(v, dict) for v in rp.values()):
        rp = next(v for v in rp.values() if isinstance(v, dict))
    hd = lc.get("head_dim") or lc["hidden_size"] // lc["num_attention_heads"]
    types = lc.get("layer_types") or ["full_attention"] * int(lc["num_hidden_layers"])
    return SimpleNamespace(
        algo=algo, aux=aux, convention=convention, mask=mask, block=int(cj.get("block_size", 8)), sfa=bool(sfa),
        noncausal=bool(cj.get("sliding_window_non_causal", algo == "dflash2")),
        H=int(lc["hidden_size"]), nq=int(lc["num_attention_heads"]), nkv=int(lc.get("num_key_value_heads") or lc["num_attention_heads"]),
        hd=int(hd), eps=float(lc.get("rms_norm_eps", 1e-6)), act=str(lc.get("hidden_act", "silu")),
        theta=float(rp.get("rope_theta", lc.get("rope_theta", 10000.0))), rope_type=str(rp.get("rope_type", "default")),
        rope_factor=float(rp.get("factor", 1.0) or 1.0), partial=float(rp.get("partial_rotary_factor", lc.get("partial_rotary_factor", 1.0)) or 1.0),
        neox=bool(cj.get("rope_is_neox_style", True)), types=types, window=lc.get("sliding_window"),
        markov_type=str(cj.get("markov_head_type", "vanilla")), conf_with_markov=bool(cj.get("confidence_head_with_markov", True)),
        top_k=int(cj.get("selector_top_k", 16)), conv_g=int(cj.get("conv_group_size", 16)),
        verifier=((cj.get("speculators_config") or {}).get("verifier") or {}).get("name_or_path", ""),
    )


class BlockDrafter:
    """Inference-only DFlash / DSpark / DFlash2 / DFlare drafter over plain tensors (weights kept in float32)."""

    def __init__(self, repo: str, target: nn.Module, token: str | None = None):
        from huggingface_hub import hf_hub_download, list_repo_files
        from safetensors.torch import load_file
        # `repo::v03` picks a versioned checkpoint shipped beside the default (`model_v03.safetensors` + `config_v03.json`)
        repo, _, variant = repo.partition("::")
        files = list_repo_files(repo, token=token)
        if not any(f.endswith(".safetensors") for f in files):
            gg = [f for f in files if f.endswith(".gguf")]
            raise ValueError(f"`{repo}` ships only {gg or 'no weights'}: its llama.cpp-specific drafter graph is not "
                             "readable here (safetensors DFlash/DSpark/DFlash2/DFlare checkpoints are)")
        self.repo = repo + (f"::{variant}" if variant else "")
        cj = json.load(open(hf_hub_download(repo, "config.json", token=token)))
        vname = next((f for f in (f"config_{variant}.json", f"{variant}/config.json") if variant and f in files), None)
        if vname:
            # the repo's main config stays authoritative (it is the one maintainers fix) unless the variant's architecture
            # differs from it
            vj = json.load(open(hf_hub_download(repo, vname, token=token)))
            arch = ("hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim",
                    "intermediate_size", "block_size", "vocab_size", "target_layer_ids", "aux_hidden_state_layer_ids",
                    "transformer_layer_config", "dflash_config")
            if any(vj.get(k) != cj.get(k) for k in arch):
                cj = vj
        self.c = c = _spec_config(cj)
        if variant:
            shards = [f for f in files if f.endswith(".safetensors") and (f.startswith(f"{variant}/") or re.search(rf"_{re.escape(variant)}\.safetensors$", f))]
            if not shards:
                raise ValueError(f"`{repo}` has no safetensors for variant `{variant}`")
        else:
            shards = [f for f in files if f.endswith(".safetensors") and "/" not in f and not re.search(r"_v\d+\.safetensors$", f)]
        tgt = unwrap(target)
        emb = tgt.get_input_embeddings()
        first_fp = next((p for p in tgt.parameters() if p.is_floating_point()), None)
        first_p = first_fp if first_fp is not None else next(tgt.parameters(), None)
        if emb is not None and hasattr(emb, "qweight"):
            dev = emb.qweight.device
            out_dt = getattr(emb, "out_dtype", None)
            tgt_dt = (out_dt if isinstance(out_dt, torch.dtype) and out_dt.is_floating_point
                      else (first_fp.dtype if first_fp is not None else torch.float32))
        elif emb is not None and "weight" in getattr(emb, "_parameters", {}):
            ew = emb._parameters["weight"]
            dev = ew.device if ew is not None else (first_p.device if first_p is not None else torch.device("cpu"))
            tgt_dt = (ew.dtype if (ew is not None and ew.is_floating_point())
                      else (first_fp.dtype if first_fp is not None else torch.float32))
        else:
            dev = first_p.device if first_p is not None else torch.device("cpu")
            tgt_dt = first_fp.dtype if first_fp is not None else torch.float32
        draft_dt = torch.float32 if dev.type == "cpu" else tgt_dt
        self.device = dev
        self.dtype = draft_dt
        sd = {}
        for f in shards:
            sd.update(load_file(hf_hub_download(repo, f, token=token)))
        sd = {k: (v.to(device=dev, dtype=draft_dt) if v.is_floating_point() else v.to(device=dev)) for k, v in sd.items()}
        self.w = _tree(sd)
        tgt_scheme = _target_scheme(target)
        if dev.type == "cpu":
            scheme = _cpu_draft_scheme(tgt_scheme)
            if scheme is None:
                self.quant = str(draft_dt).replace("torch.", "")
            else:
                self.quant = f"{scheme} ({_quantize_tree(self.w, scheme)} matrices)"
        else:
            self.quant = str(draft_dt).replace("torch.", "")
        self.n_layers = len(self.w.layers._modules)
        self.dflare = "layer_fusion_weights" in sd
        self.conv = "layers.0.attention_conv.base_kernel" in sd
        self.markov = "markov_head.markov_w1.weight" in sd
        self.selector = "candidate_selector.predecessor_codebook" in sd
        self.conf = "confidence_head.proj.weight" in sd
        self.qk_norm = "layers.0.self_attn.q_norm.weight" in sd
        # verifier-owned weights the checkpoint omits: raw input embedding and the LM head
        self.embed_w = sd["embed_tokens.weight"] if "embed_tokens.weight" in sd else emb.weight
        self.head = None if "lm_head.weight" in sd else tgt.get_output_embeddings()
        self.d2t = None
        if "d2t" in sd and "t2d" in sd:
            ids = torch.nonzero(sd["t2d"].bool()).squeeze(-1)
            d2t = sd["d2t"].long()
            # speculators stores offsets (target = draft + d2t); accept direct ids too
            self.d2t = d2t if torch.equal(d2t, ids) else torch.arange(len(d2t), device=dev) + d2t
        half = int(c.hd * c.partial) // 2 * 2
        self.rot = half
        inv = 1.0 / (c.theta ** (torch.arange(0, half, 2, dtype=torch.float32, device=dev) / max(1, half)))
        self.inv_freq = inv / (c.rope_factor if c.rope_type == "linear" else 1.0)
        self.offset = -1 if c.convention == "hf" else 0     # aux id → block output index
        self.calib: dict[int, int] = {}
        self.calib_done = False
        self.ctx_k: list[torch.Tensor] = []
        self.ctx_v: list[torch.Tensor] = []
        self.ctx_len = 0
        log_space("SPEC", f"Block drafter `{self.repo}` · {c.algo}{' (DFlare fusion)' if self.dflare else ''} · {self.n_layers} layers · "
                          f"H={c.H} · block {c.block} · {'anchor+' if c.sfa else ''}{c.block - (0 if c.sfa else 1)} drafts · "
                          f"aux {c.aux} ({c.convention}) · markov={self.markov} conf={self.conf} conv={self.conv} "
                          f"selector={self.selector} · draft vocab {'reduced' if self.d2t is not None else 'full'} · {self.quant}")

    # rotary
    def _rope(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """x [n, heads, d]; rotates the first `rot` dims at absolute positions `pos`."""
        if self.rot == 0:
            return x
        ang = pos.float()[:, None] * self.inv_freq[None, :]          # [n, rot/2]
        cos, sin = ang.cos()[:, None, :], ang.sin()[:, None, :]
        xr, xp = x[..., :self.rot], x[..., self.rot:]
        if self.c.neox:
            a, b = xr[..., : self.rot // 2], xr[..., self.rot // 2:]
            xr = torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1)
        else:
            a, b = xr[..., 0::2], xr[..., 1::2]
            xr = torch.stack([a * cos - b * sin, b * cos + a * sin], dim=-1).flatten(-2)
        return torch.cat([xr, xp], dim=-1)

    def _heads(self, x, n_heads, norm_w):
        x = x.view(x.shape[0], n_heads, self.c.hd)
        return _rms(x, norm_w, self.c.eps) if (self.qk_norm and norm_w is not None) else x.float()

    def target_width(self) -> int | None:
        """Hidden width the drafter expects from each target layer it reads."""
        if self.dflare:
            return None
        fc = getattr(self.w, "fc", None)
        return fc.weight.shape[1] // max(1, len(self.c.aux)) if fc is not None else None

    # context
    def fuse(self, aux: torch.Tensor) -> list[torch.Tensor]:
        """aux [n, T, H_target] → per-draft-layer context features [n, H]."""
        w, c = self.w, self.c
        if self.dflare:
            alpha = torch.softmax(w.layer_fusion_weights.float(), dim=-1)         # [D, T]
            return [_rms(torch.einsum("t,nth->nh", alpha[i], aux), w.hidden_norm.weight, c.eps) for i in range(self.n_layers)]
        f = _rms(_lin(aux.reshape(aux.shape[0], -1), w.fc), w.hidden_norm.weight, c.eps)
        return [f] * self.n_layers

    def context_kv(self, feats: list[torch.Tensor], pos0: int) -> tuple[list, list]:
        ks, vs = [], []
        n = feats[0].shape[0]
        pos = torch.arange(pos0, pos0 + n, device=feats[0].device)
        for i in range(self.n_layers):
            a = self.w.layers._modules[str(i)].self_attn
            kp = a._modules.get("k_proj_target") or a.k_proj
            vp = a._modules.get("v_proj_target") or a.v_proj
            k = self._rope(self._heads(_lin(feats[i], kp), self.c.nkv, getattr(getattr(a, "k_norm", None), "weight", None)), pos)
            ks.append(k)
            vs.append(_lin(feats[i], vp).view(n, self.c.nkv, self.c.hd).float())
        return ks, vs

    def reset(self):
        self.ctx_k, self.ctx_v, self.ctx_len = [], [], 0

    def extend(self, aux: torch.Tensor):
        ks, vs = self.context_kv(self.fuse(aux), self.ctx_len)
        if not self.ctx_k:
            self.ctx_k, self.ctx_v = ks, vs
        else:
            self.ctx_k = [torch.cat([a, b]) for a, b in zip(self.ctx_k, ks)]
            self.ctx_v = [torch.cat([a, b]) for a, b in zip(self.ctx_v, vs)]
        self.ctx_len += aux.shape[0]

    # drafting
    def _conv(self, conv, h, delta, which):
        B, H = h.shape
        g = self.c.conv_g
        G = H // g
        K = conv.base_kernel.shape[1]
        flat = h.view(B, G, g)
        out = torch.zeros_like(flat)
        pos = torch.arange(B, device=h.device)
        for t in range(K):
            sh = flat if t == 0 else torch.cat([flat.new_zeros(t, G, g), flat[:-t]], dim=0)
            coef = conv.base_kernel[which, t].float().view(1, G, g) + delta[:, t, :, None]
            out = out + sh * coef * (pos >= t).view(-1, 1, 1)
        return out.view(B, H)

    def _conv_prepare(self, conv, h):
        B = h.shape[0]
        K = conv.base_kernel.shape[1]
        G = h.shape[1] // self.c.conv_g
        kern = _lin(h, conv.kernel_projection).view(B, 2, K, G)
        return self._conv(conv, h, kern[:, 0], 0), kern[:, 1]

    def _forward_block(self, ids: list[int], P: int, ctx_k: list, ctx_v: list) -> torch.Tensor:
        c, w = self.c, self.w
        B = len(ids)
        x = F.embedding(torch.tensor(ids, device=self.embed_w.device), self.embed_w).float()
        pos = torch.arange(P, P + B, device=x.device)
        n_ctx = ctx_k[0].shape[0] if ctx_k else 0
        ctx_pos = torch.arange(n_ctx, device=x.device)
        for i in range(self.n_layers):
            L = w.layers._modules[str(i)]
            a = L.self_attn
            sliding = c.types[i] == "sliding_attention" and c.window
            r = x
            h = _rms(x, L.input_layernorm.weight, c.eps)
            okern = None
            if self.conv:
                h, okern = self._conv_prepare(L.attention_conv, h)
            q = self._rope(self._heads(_lin(h, a.q_proj), c.nq, getattr(getattr(a, "q_norm", None), "weight", None)), pos)
            kb = self._rope(self._heads(_lin(h, a.k_proj), c.nkv, getattr(getattr(a, "k_norm", None), "weight", None)), pos)
            vb = _lin(h, a.v_proj).view(B, c.nkv, c.hd).float()
            K = torch.cat([ctx_k[i], kb]) if n_ctx else kb
            V = torch.cat([ctx_v[i], vb]) if n_ctx else vb
            m_ctx = torch.ones(B, n_ctx, dtype=torch.bool, device=x.device)
            if sliding:
                m_ctx = (ctx_pos >= P - int(c.window)).expand(B, n_ctx)
            m_blk = (torch.ones(B, B, dtype=torch.bool, device=x.device) if (not sliding or c.noncausal)
                     else torch.ones(B, B, dtype=torch.bool, device=x.device).tril())
            mask = torch.cat([m_ctx, m_blk], dim=1)
            rep = c.nq // c.nkv
            Kh = K.transpose(0, 1).repeat_interleave(rep, 0)
            Vh = V.transpose(0, 1).repeat_interleave(rep, 0)
            o = F.scaled_dot_product_attention(q.transpose(0, 1), Kh, Vh, attn_mask=mask, scale=c.hd ** -0.5)
            o = _lin(o.transpose(0, 1).reshape(B, c.nq * c.hd), a.o_proj)
            if self.conv:
                o = self._conv(L.attention_conv, o, okern, 1)
            x = r + o
            r = x
            h = _rms(x, L.post_attention_layernorm.weight, c.eps)
            if self.conv:
                h, okern = self._conv_prepare(L.mlp_conv, h)
            act = F.silu if "silu" in c.act or "swish" in c.act else (lambda t: F.gelu(t, approximate="tanh"))
            h = _lin(act(_lin(h, L.mlp.gate_proj)) * _lin(h, L.mlp.up_proj), L.mlp.down_proj)
            if self.conv:
                h = self._conv(L.mlp_conv, h, okern, 1)
            x = r + h
        return _rms(x, w.norm.weight, c.eps)

    def _logits(self, h):
        if self.head is None:
            return _lin(h, self.w.lm_head)
        hw = getattr(self.head, "weight", None)
        dt = hw.dtype if isinstance(hw, torch.Tensor) and hw.is_floating_point() else h.dtype
        return self.head(h.to(dt)).float()

    def propose(self, anchor: int, P: int, k: int, conf_floor: float = 0.0, ctx=None) -> list[int]:
        c, w = self.c, self.w
        ctx_k, ctx_v = ctx if ctx is not None else (self.ctx_k, self.ctx_v)
        ids = [anchor] + [int(c.mask)] * (c.block - 1)
        h = self._forward_block(ids, P, ctx_k, ctx_v)
        slots = list(range(0 if c.sfa else 1, c.block))[:k]
        logits = self._logits(h[slots])  # only the slots that will be drafted: the head is vocab-wide
        prev, out, cum, state = anchor, [], 1.0, None
        for i, s in enumerate(slots):
            lg = logits[i]
            pe = None
            if self.markov:
                mh = w.markov_head
                pe = mh.markov_w1.weight[prev].float()
                if c.markov_type == "gated":
                    pe_g = torch.sigmoid(_lin(torch.cat([h[s], pe]), mh.gate_proj)) * pe
                    lg = lg + _lin(pe_g, mh.markov_w2)
                elif c.markov_type == "rnn":
                    state = torch.zeros_like(pe) if state is None else state
                    g, cand, o = _lin(torch.cat([state, pe, h[s]]), mh.joint_proj).chunk(3)
                    g = torch.sigmoid(g)
                    state = g * state + (1 - g) * torch.tanh(cand)
                    lg = lg + _lin(torch.tanh(o), mh.markov_w2)
                else:
                    lg = lg + _lin(pe, mh.markov_w2)
            if self.selector:
                cs = w.candidate_selector
                cand = lg.topk(c.top_k).indices
                ctxv = cs.predecessor_codebook[prev].float() * _lin(h[s], cs.hidden_projection)
                score = lg[cand] + (ctxv[None, :] * cs.successor_codebook[cand].float()).sum(-1)
                d = int(cand[int(score.argmax())])
            else:
                d = int(lg.argmax())
            tid = int(self.d2t[d]) if self.d2t is not None else d
            if self.conf and conf_floor > 0:
                feat = torch.cat([h[s], pe]) if (c.conf_with_markov and pe is not None) else h[s]
                cum *= float(torch.sigmoid(_lin(feat, w.confidence_head.proj)))
                if out and cum < conf_floor:
                    break
            out.append(tid)
            prev = tid
        return out

    @torch.inference_mode()
    def calibrate(self, aux_by_off: dict[int, torch.Tensor], prompt: list[int]) -> None:
        """For z-lab/DeepSpec checkpoints, whose layer-id convention varies, keep the offset whose drafts best match
        the prompt's own continuation (teacher-forced at up to 32 anchors). Scores add up across generations until one
        offset leads by 8 matched tokens; after that the choice is kept."""
        if len(aux_by_off) < 2 or self.calib_done or len(prompt) < self.c.block + 6:
            return
        hi = len(prompt) - self.c.block - 1
        anchors = sorted({4 + (hi - 4) * i // 31 for i in range(32)}) if hi > 4 else []
        for off, aux in aux_by_off.items():
            feats = self.fuse(aux)
            s = 0
            for a in anchors:
                ks, vs = self.context_kv([f[:a] for f in feats], 0)
                d = self.propose(prompt[a], a, self.c.block, ctx=(ks, vs))
                for x, y in zip(d, prompt[a + 1: a + 1 + len(d)]):
                    if x != y:
                        break
                    s += 1
            self.calib[off] = self.calib.get(off, 0) + s
        ranked = sorted(self.calib.values(), reverse=True)
        best = max(self.calib, key=self.calib.get)
        self.calib_done = ranked[0] - ranked[-1] >= 8
        log_space("SPEC", f"aux layer convention probe (cumulative matched tokens) {self.calib} → offset {best}"
                          + (" · settled" if self.calib_done else ""))
        self.offset = best


class _AuxCapture:
    """Forward hooks that keep the latest outputs of the target blocks the drafter reads."""

    def __init__(self, blocks: nn.ModuleList, idx: list[int], sub: str | None = None):
        self.out: dict[int, torch.Tensor] = {}
        self.handles = []
        for i in sorted(set(idx)):
            if i < 0:
                self.handles.append(blocks[0].register_forward_pre_hook(self._pre(i), with_kwargs=True))
            else:
                # `sub`: read a named submodule's output inside the block instead of the block's residual output
                m = next((m for n, m in blocks[i].named_modules() if sub and n.split(".")[-1] == sub), None)
                if sub and m is None:
                    log_space("SPEC", f"⚠ block {i} has no `{sub}`: reading its output instead")
                self.handles.append((m or blocks[i]).register_forward_hook(self._post(i)))

    def _pre(self, i):
        def hook(mod, args, kwargs):
            h = args[0] if args else kwargs.get("hidden_states")
            self.out[i] = h.detach()
        return hook

    def _post(self, i):
        def hook(mod, args, out):
            self.out[i] = (out if isinstance(out, torch.Tensor) else out[0]).detach()
        return hook

    def stack(self, idx: list[int]) -> torch.Tensor:
        return torch.stack([self.out[i][0].float() for i in idx], dim=1)   # [T, n_aux, H]

    def remove(self):
        for h in self.handles:
            h.remove()


def _is_enc_dec(model) -> bool:
    cfg = getattr(model, "config", None)
    return bool(getattr(cfg, "is_encoder_decoder", False) or (getattr(cfg, "decoder", None) is not None
                                                               and callable(getattr(model, "get_encoder", None))))


def _decoder_blocks(model) -> nn.ModuleList:
    """The blocks whose outputs feed the drafter: the decoder stack of an encoder-decoder model, else the LM blocks."""
    if _is_enc_dec(model):
        found = [(n, m) for n, m in model.named_modules()
                 if isinstance(m, nn.ModuleList) and re.search(r"(^|\.)decoder\.(layers|layer|block|blocks)$", n)]
        if found:
            return max(found, key=lambda nm: len(nm[1]))[1]
        dec = model.get_decoder()
        for name in ("layers", "layer", "block", "blocks"):
            obj = getattr(dec, name, None)
            if isinstance(obj, nn.ModuleList):
                return obj
    return locate(model).blocks


def _crop(cache, keep: int) -> None:
    """Truncate a KV cache to `keep` positions (transformers ≥ 5.23 takes only a negative count of tokens to drop)."""
    n = int(cache.get_seq_length())
    if n <= keep:
        return
    try:
        cache.crop(keep - n)
    except ValueError:
        cache.crop(keep)


def _croppable(cache) -> bool:
    c = getattr(cache, "self_attention_cache", cache)
    if any(hasattr(c, a) for a in ("conv_states", "ssm_states", "recurrent_states")) or not hasattr(c, "crop"):
        return False
    layers = getattr(c, "layers", None)
    return layers is None or all(type(l).__name__ in ("DynamicLayer", "DynamicSlidingWindowLayer") for l in layers)


def _processors(kw: dict, eos: list[int], n_prompt: int):
    from transformers.generation.logits_process import (MinPLogitsWarper, NoRepeatNGramLogitsProcessor,
                                                        RepetitionPenaltyLogitsProcessor, TemperatureLogitsWarper,
                                                        TopKLogitsWarper, TopPLogitsWarper)
    procs = []
    if kw.get("repetition_penalty", 1.0) not in (None, 1.0):
        procs.append(RepetitionPenaltyLogitsProcessor(float(kw["repetition_penalty"])))
    if kw.get("no_repeat_ngram_size"):
        procs.append(NoRepeatNGramLogitsProcessor(int(kw["no_repeat_ngram_size"])))
    sample = bool(kw.get("do_sample"))
    if sample:
        procs.append(TemperatureLogitsWarper(float(kw.get("temperature", 1.0))))
        if kw.get("top_k"):
            procs.append(TopKLogitsWarper(int(kw["top_k"])))
        if kw.get("top_p", 1.0) < 1.0:
            procs.append(TopPLogitsWarper(float(kw["top_p"])))
        if kw.get("min_p"):
            procs.append(MinPLogitsWarper(float(kw["min_p"])))
    min_new = int(kw.get("min_new_tokens") or 0)

    def run(seq: list[int], logits: torch.Tensor) -> torch.Tensor:
        ids = torch.tensor([seq], device=logits.device)
        s = logits.float()[None]
        if len(seq) - n_prompt < min_new and eos:
            s[0, eos] = -float("inf")
        for p in procs:
            s = p(ids, s)
        return s[0]
    return run, sample


@torch.inference_mode()
def block_generate(model, drafter: BlockDrafter, kw: dict, stats: SpecStats) -> None:
    """Draft-and-verify loop for DFlash-family drafters; streams through `kw['streamer']`."""
    streamer = kw.get("streamer")
    dev = next((p.device for p in unwrap(model).parameters()), kw["input_ids"].device)
    ids = kw["input_ids"].to(dev)
    attn_mask = kw["attention_mask"].to(dev) if kw.get("attention_mask") is not None else None
    prompt = ids[0].tolist()
    eos = kw.get("eos_token_id")
    eos = [eos] if isinstance(eos, int) else list(eos or [])
    max_new = int(kw.get("max_new_tokens", 256))
    stops = kw.get("stopping_criteria") or []
    k_cap = int(ACCEL.spec_tokens) or drafter.c.block
    min_new = int(kw.get("min_new_tokens") or 0)
    enc_dec = _is_enc_dec(model)
    blocks = _decoder_blocks(model)
    nb = len(blocks)
    idx_for = {off: [min(nb - 1, a + off) for a in drafter.c.aux] for off in ((0, -1) if drafter.c.convention == "block" else (drafter.offset,))}
    cap = _AuxCapture(blocks, [i for v in idx_for.values() for i in v],
                      "post_feedforward_layernorm" if drafter.c.convention == "normed" else None)
    drafter.reset()
    try:
        if streamer is not None:
            streamer.put(ids.cpu())
        enc_kw = {}
        if enc_dec:
            enc_out = model.get_encoder()(input_ids=ids, attention_mask=attn_mask)
            gc_, cfg = model.generation_config, model.config
            start = next((v for v in (getattr(gc_, "decoder_start_token_id", None), getattr(cfg, "decoder_start_token_id", None),
                                      getattr(getattr(cfg, "decoder", None), "bos_token_id", None), getattr(gc_, "bos_token_id", None),
                                      getattr(gc_, "pad_token_id", None)) if v is not None), 0)
            start = start[0] if isinstance(start, (list, tuple)) else start
            enc_kw = {"encoder_outputs": enc_out, "attention_mask": attn_mask}
            seq = [int(start)]
            out = model(decoder_input_ids=torch.tensor([seq], device=dev), use_cache=True, **enc_kw)
        else:
            seq = list(prompt)
            out = model(input_ids=ids, attention_mask=attn_mask, use_cache=True)
        cache = out.past_key_values
        stats.passes += 1
        auxes = {off: cap.stack(v) for off, v in idx_for.items()}
        want = drafter.target_width()
        got = next(iter(auxes.values())).shape[-1]
        if want and got != want:
            raise ValueError(f"target blocks give width {got} but `{drafter.repo}` reads {want}-wide hidden states "
                             f"({len(blocks)} blocks found, {'encoder-decoder' if enc_dec else 'decoder-only'}): wrong target?")
        if len(auxes) > 1:
            drafter.calibrate(auxes, seq)
        drafter.extend(auxes.get(drafter.offset, next(iter(auxes.values()))))
        idx = idx_for.get(drafter.offset, next(iter(idx_for.values())))
        n0 = len(seq)
        proc, sample = _processors(kw, eos, n0)
        first = proc(seq, out.logits[0, -1])
        t = int(torch.multinomial(torch.softmax(first, -1), 1)) if sample else int(first.argmax())
        n_out = 0
        crop_ok = _croppable(cache)
        if not crop_ok:
            stats.note = " · cache snapshot mode"

        def emit(toks):
            if streamer is not None and toks:
                streamer.put(torch.tensor(toks))

        new = [t]
        # snapshot mode: tokens already in `seq` but not in the target cache (accepted before a rejection), re-fed with
        # the next block instead of re-run in a pass of their own
        pend: list[int] = []
        while True:
            hit = next((j for j, x in enumerate(new) if x in eos and len(seq) + j - n0 >= min_new), None)
            if hit is not None:
                new = new[: hit + 1]
            room = max_new - n_out
            new = new[:room]
            emit(new)
            seq += new
            n_out += len(new)
            if hit is not None or n_out >= max_new or any(bool(s(torch.tensor([seq], device=dev), None)) for s in stops):
                break
            anchor, P = seq[-1], len(seq) - 1
            k = max(1, min(k_cap, max_new - n_out - 1, drafter.c.block - (0 if drafter.c.sfa else 1)))
            t0 = time.perf_counter()
            drafts = drafter.propose(anchor, P, k, ACCEL.spec_conf)
            block = pend + [anchor] + drafts
            o = len(pend)
            t1 = time.perf_counter()
            snap = copy.deepcopy(cache) if not crop_ok else None
            t2 = time.perf_counter()
            if enc_dec:
                out = model(decoder_input_ids=torch.tensor([block], device=dev), past_key_values=cache, use_cache=True, **enc_kw)
            else:
                out = model(input_ids=torch.tensor([block], device=dev), past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            stats.passes += 1
            t3 = time.perf_counter()
            stats.t_draft += t1 - t0
            stats.t_verify += t3 - t2
            stats.t_fix += t2 - t1
            aux = cap.stack(idx)[o:]
            logits = out.logits[0, o:]
            acc, bonus, hist = 0, None, list(seq)
            for j, d in enumerate(drafts):
                lg = proc(hist, logits[j])
                if sample:
                    p = torch.softmax(lg, -1)
                    if torch.rand((), device=logits.device) < p[d]:
                        acc += 1
                        hist.append(d)
                        continue
                    p[d] = 0.0
                    bonus = int(torch.multinomial(p / p.sum(), 1)) if float(p.sum()) > 0 else int(lg.argmax())
                else:
                    if int(lg.argmax()) == d:
                        acc += 1
                        hist.append(d)
                        continue
                    bonus = int(lg.argmax())
                break
            if bonus is None:
                lg = proc(hist, logits[len(drafts)])
                bonus = int(torch.multinomial(torch.softmax(lg, -1), 1)) if sample else int(lg.argmax())
            stats.steps += 1
            stats.drafted += len(drafts)
            stats.accepted += acc
            keep = P + acc + 1
            pend = []
            if acc < len(drafts):
                if crop_ok:
                    _crop(cache, keep)
                else:
                    cache = snap
                    valid = block[: o + acc + 1]
                    if len(valid) <= drafter.c.block:
                        pend = valid
                    else:  # a long run of rejections: commit the prefix rather than grow every block
                        if enc_dec:
                            out = model(decoder_input_ids=torch.tensor([valid], device=dev), past_key_values=cache, use_cache=True, **enc_kw)
                        else:
                            out = model(input_ids=torch.tensor([valid], device=dev), past_key_values=cache, use_cache=True)
                        cache = out.past_key_values
                        stats.passes += 1
                        stats.t_fix += time.perf_counter() - t3
            t4 = time.perf_counter()
            drafter.extend(aux[: acc + 1])
            stats.t_draft += time.perf_counter() - t4
            new = drafts[:acc] + [bonus]
        if streamer is not None:
            streamer.end()
    finally:
        cap.remove()


_BLOCK: dict[str, BlockDrafter] = {}


def prepare(bundle, gen_kwargs: dict, token: str | None = None):
    """Apply ACCEL's speculative mode to `gen_kwargs` (assisted generation) or return a runner that replaces
    `model.generate` (block drafters). Returns None when the chat should call `generate` as usual."""
    global LAST
    LAST = SpecStats()
    mode = ACCEL.spec_mode
    if mode == "off" or bundle.model is None:
        return None
    model = bundle.model
    if int(gen_kwargs.get("num_beams", 1)) > 1 or not gen_kwargs.get("use_cache", True):
        LAST.note = "speculative decoding skipped (beam search or no KV cache)"
        return None
    for k in ("prompt_lookup_num_tokens", "penalty_alpha", "dola_layers", "guidance_scale", "negative_prompt_ids"):
        gen_kwargs.pop(k, None)
    k = int(ACCEL.spec_tokens)
    if mode == BLOCK_MODE:
        key = f"{ACCEL.spec_repo}|{id(unwrap(model))}"
        d = _BLOCK.get(key)
        if d is None:
            _BLOCK.clear()
            d = _BLOCK[key] = BlockDrafter(ACCEL.spec_repo, model, token)
        if d.c.verifier and d.c.verifier.split("/")[-1].lower() not in bundle.repo_id.lower():
            log_space("SPEC", f"⚠ `{ACCEL.spec_repo}` was trained for `{d.c.verifier}`; loaded model is `{bundle.repo_id}`")
        LAST.note = ""
        return lambda **kw: block_generate(model, d, kw, LAST)
    if mode == "draft model":
        p = next((x for x in model.parameters() if x.is_floating_point()), None)
        dt = p.dtype if p is not None else torch.float32
        dev = p.device if p is not None else torch.device("cpu")
        draft_dt = dt if (dev.type != "cpu" or dt != torch.float16) else torch.float32
        dm, dtok = _load_draft(ACCEL.spec_repo, token, draft_dt, _target_scheme(model), device=dev)
        gen_kwargs["assistant_model"] = assistant = dm
        if not _same_vocab(bundle.tokenizer, dtok):
            gen_kwargs["tokenizer"] = bundle.tokenizer
            gen_kwargs["assistant_tokenizer"] = dtok
            LAST.note = " · universal (cross-tokenizer)"
    else:
        f = min(0.9, max(0.05, float(ACCEL.spec_skip)))
        skip = pick_skip(model, gen_kwargs["input_ids"], f, mode)
        gen_kwargs["assistant_model"] = assistant = skip_view(model, set(skip), block_kinds(model, gen_kwargs["input_ids"]))
        LAST.note = f" · skips {len(skip)}/{locate(model).n_layers} blocks"
    if k:
        # the assisted generator reads the assistant's own generation config
        for gc_ in (getattr(assistant, "generation_config", None),):
            if gc_ is not None:
                gc_.num_assistant_tokens = k
                gc_.num_assistant_tokens_schedule = "constant"
    return None


def release() -> None:
    """Drop block drafters before their target model is unloaded (they hold its embedding and LM head)."""
    _BLOCK.clear()


def count_passes(model):
    """Context manager counting the target model's forward passes (assisted generation reports no acceptance)."""
    root = unwrap(model)

    class _C:
        def __enter__(s):
            s.h = root.register_forward_pre_hook(lambda *a: setattr(LAST, "passes", LAST.passes + 1))
            return s

        def __exit__(s, *a):
            s.h.remove()
    return _C()


def finish_line(n_tokens: int) -> str:
    if LAST.steps:
        return LAST.line()
    if ACCEL.spec_mode != "off" and LAST.passes:
        return f"spec {n_tokens / max(1, LAST.passes):.2f} tok/pass{LAST.note}"
    return LAST.note.strip(" ·")
