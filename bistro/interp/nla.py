"""Natural Language Autoencoders on CPU (Fraser-Taliente et al. 2026, transformer-circuits.pub/2026/nla), ported from
the reference `nla_inference.py` (kitft/natural_language_autoencoders).

- AV (activation verbalizer): a fine-tuned causal LM receives an activation through one marker token of a fixed prompt
  (that token's embedding row is replaced by v · s / ‖v‖, s = `injection_scale` from the checkpoint's `nla_meta.yaml`;
  the marker and both neighbour tokens are checked against the sidecar) and writes `<explanation>…</explanation>`.
- AR (activation reconstructor): the first K+1 blocks of a fine-tuned copy with the final norm and LM head removed,
  plus a bias-free Linear(d, d) value head, read at the last token of
  "Summary of the following text: <text>{explanation}</text> <summary>".
- Scores (`NLACritic.score`, docs/inference.md): both vectors rescaled to √d, so MSE = 2(1 − cos);
  FVE = 1 − E[MSE(z, ẑ)] / σ²,  σ² = E‖N(h) − ā‖² / d over reference activations, ā the mean of the normalised ones.
- Sampling as in the paper's rollouts and Nano-NLA `inference.py`: T = 1 over the full softmax, ≤ 150 new tokens.
- Vector modes (Blasi Núñez et al. 2026, arXiv 2610.30934): single activations, differences, analogies h₂ + h₃ − h₁,
  mean-pooled spans (paper § Limitations: "encouraging early results"), and model differences
  Δ = h(θ_ft) − h(θ_orig) with ActShift = MSE(h_ft, h_orig) / σ² (eq. 7).
- Reading discipline (paper § "How to use NLAs"): themes over specifics; claims that recur across adjacent token
  positions are more often true; the AR is a weak claim verifier (Δ reconstruction error when one claim is deleted);
  best-of-K against the AR; steering from an edit is compared with a random direction at the same α."""
from __future__ import annotations

import contextlib
import gc
import json
import math
import os
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

from .hooks import capture, locate, unwrap

EXPLANATION_RE = re.compile(r"<explanation>\s*(.*?)\s*(?:</explanation>|$)", re.DOTALL)
FINAL_LN_ATTRS = ("norm", "final_layernorm", "ln_f")
SCALED_EMBED_TYPES = frozenset({"gemma", "gemma2", "gemma3", "gemma3_text", "t5"})   # reference `_SCALED_EMBED_MODEL_TYPES`
PICKLE_EXT = ("*.pt", "*.pth", "*.bin", "*.pkl", "*.ckpt")

# label → AV repo/subfolder, AR repo/subfolder, base model (the model whose activations the NLA reads)
NLA_PRESETS: "OrderedDict[str, dict[str, str]]" = OrderedDict([
    ("Nano-NLA · Qwen2.5-0.5B-Instruct · L16 (lrohAmca)", dict(
        av="lrohAmca/nano-nla-qwen05b-20k-step800", av_sub="av",
        ar="lrohAmca/nano-nla-qwen05b-20k-step800", ar_sub="ar", base="Qwen/Qwen2.5-0.5B-Instruct")),
    ("NLA · Qwen3-1.7B · L20 (Strongich)", dict(
        av="Strongich/nla-qwen3-1.7b-L20-av", av_sub="", ar="Strongich/nla-qwen3-1.7b-L20-ar", ar_sub="",
        base="Qwen/Qwen3-1.7B")),
])
CUSTOM = "custom (any AV / AR checkpoint with nla_meta.yaml)"

REFERENCE_TEXT = [  # used for σ² when no corpus can be streamed
    "The river rose after three days of rain, and the bridge on the north road was closed until morning.",
    "She opened the notebook, read the first equation twice, and began to rewrite the proof from the start.",
    "In 1907 the company built a second factory near the harbour, where most of the workers lived.",
    "def mean(values):\n    return sum(values) / len(values) if values else 0.0",
    "He asked whether the train to the capital would leave on time; the clerk only shrugged.",
    "Light from the distant star takes about four years to reach us, so we see it as it was.",
    "Add the flour slowly, stir until smooth, then let the dough rest for at least an hour.",
    "The committee voted seven to two in favour of the proposal, with one member abstaining.",
]


# ── checkpoint files & sidecar ───────────────────────────────────────────────

def _fetch(repo: str, sub: str, token: str | None) -> str:
    """Local folder of one NLA component; downloads only that subfolder's safetensors / json / yaml / tokenizer."""
    sub = (sub or "").strip("/")
    if os.path.isdir(repo):
        return os.path.join(repo, sub) if sub else repo
    from huggingface_hub import snapshot_download

    pats = [f"{sub}/*"] if sub else ["*"]
    root = snapshot_download(repo, allow_patterns=pats, ignore_patterns=list(PICKLE_EXT), token=token or None)
    d = os.path.join(root, sub) if sub else root
    if not os.path.isdir(d) or not any(f.endswith(".safetensors") for f in os.listdir(d)):
        raise FileNotFoundError(f"No safetensors weights in {repo}/{sub or ''} (pickled .pt/.bin bundles are not loaded).")
    return d


def _yaml(path: str) -> dict[str, Any]:
    import yaml

    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _cfg_json(d: str) -> dict[str, Any]:
    p = os.path.join(d, "config.json")
    return json.load(open(p, encoding="utf-8")) if os.path.isfile(p) else {}


@dataclass
class NLAMeta:
    d_model: int
    layer: int
    injection_scale: float
    mse_scale: float
    injection_char: str
    injection_id: int
    left_id: int
    right_id: int
    av_template: str
    ar_template: str
    base: str = ""
    source: str = ""


def read_meta(av_dir: str, ar_dir: str | None, base_hint: str = "") -> NLAMeta:
    m = _yaml(os.path.join(av_dir, "nla_meta.yaml")) if os.path.isfile(os.path.join(av_dir, "nla_meta.yaml")) else {}
    mr = _yaml(os.path.join(ar_dir, "nla_meta.yaml")) if ar_dir and os.path.isfile(os.path.join(ar_dir, "nla_meta.yaml")) else {}
    if not m:
        raise FileNotFoundError(f"No nla_meta.yaml in {av_dir}: not an NLA verbalizer checkpoint.")
    d = int(m.get("d_model") or (m.get("extraction") or {}).get("d_model") or _cfg_json(av_dir).get("hidden_size"))
    ex, mex = m.get("extraction") or {}, mr.get("extraction") or {}
    layer = ex.get("layer_index", mex.get("layer_index"))
    if layer is None:
        layer = (m.get("critic") or {}).get("extraction_layer_index", (mr.get("critic") or {}).get("extraction_layer_index"))
    if layer is None:   # AR keeps blocks 0…K (reference README: "truncated K+1-layer LM")
        n_ar = (m.get("ar") or {}).get("num_hidden_layers") or (_cfg_json(ar_dir).get("num_hidden_layers") if ar_dir else None)
        layer = int(n_ar) - 1 if n_ar else None
    if layer is None:
        raise ValueError("The sidecar gives no extraction layer (extraction.layer_index) and there is no AR to infer it from.")
    ms = ex.get("mse_scale", mex.get("mse_scale", "sqrt_d_model"))
    ms = math.sqrt(d) if (ms is None or isinstance(ms, str)) else float(ms)
    inj = ex.get("injection_scale", mex.get("injection_scale"))
    if inj is None:
        raise ValueError("nla_meta.yaml has no extraction.injection_scale (the verbalizer was trained at that exact norm).")
    t = m["tokens"]
    pt = m.get("prompt_templates") or {}
    prt = mr.get("prompt_templates") or {}
    return NLAMeta(d_model=d, layer=int(layer), injection_scale=float(inj), mse_scale=ms,
                   injection_char=t["injection_char"], injection_id=int(t["injection_token_id"]),
                   left_id=int(t["injection_left_neighbor_id"]), right_id=int(t["injection_right_neighbor_id"]),
                   av_template=pt.get("av") or pt["actor"],
                   ar_template=prt.get("ar") or prt.get("critic") or pt.get("ar") or pt.get("critic")
                   or "Summary of the following text: <text>{explanation}</text> <summary>",
                   base=m.get("base_model") or mr.get("base_model") or base_hint)


def _tokenizer(dirs: list[str], base: str, token: str | None):
    from transformers import AutoTokenizer

    tok = None
    for d in dirs:
        try:
            t = AutoTokenizer.from_pretrained(d, trust_remote_code=True)
            if len(t) > 1000:
                tok = t
                break
        except Exception:
            continue
    if tok is None:
        if not base:
            raise ValueError("The checkpoint ships no tokenizer files; give its base model repo.")
        tok = AutoTokenizer.from_pretrained(base, token=token or None, trust_remote_code=True)
        for d in dirs:      # the checkpoint's own chat template is the one the AV was trained with
            p = os.path.join(d, "chat_template.jinja")
            if os.path.isfile(p):
                tok.chat_template = open(p, encoding="utf-8").read()
                break
    return tok


def _embed_scale(cfg) -> float:
    tc = getattr(cfg, "text_config", cfg)
    return math.sqrt(tc.hidden_size) if (getattr(tc, "model_type", "") or "") in SCALED_EMBED_TYPES else 1.0


def _n_params(d: str) -> int:
    from safetensors import safe_open

    n = 0
    for f in os.listdir(d):
        if f.endswith(".safetensors") and f != "value_head.safetensors":
            with safe_open(os.path.join(d, f), "pt") as s:
                for k in s.keys():
                    n += math.prod(s.get_slice(k).get_shape())
    return n


def _dtype_for(d: str, choice: str) -> torch.dtype:
    if choice in ("float32", "bfloat16"):
        return getattr(torch, choice)
    return torch.float32 if _n_params(d) <= 700_000_000 else torch.bfloat16   # ≤0.7B fits in fp32 next to its base


# ── the autoencoder ──────────────────────────────────────────────────────────

@dataclass
class NLA:
    meta: NLAMeta
    tok: Any
    av: nn.Module
    prompt_ids: torch.Tensor          # [1, T] canonical AV prompt
    marker_pos: int
    embed_scale: float = 1.0
    ar_body: nn.Module | None = None
    value_head: nn.Module | None = None
    ar_tok: Any = None
    ref: dict[str, Any] = field(default_factory=dict)   # {(model_key, layer): (mean ā [d], σ², note)}
    label: str = ""

    # ── AV ──────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def verbalize(self, v: torch.Tensor, n: int = 1, temperature: float = 1.0, top_p: float = 1.0,
                  max_new_tokens: int = 150, seed: int | None = None) -> list[str]:
        """Raw AV generations: n samples for every row of v ([d] or [B, d]), one batch, row-major order."""
        V = v.detach().float().reshape(-1, v.shape[-1])
        if V.shape[-1] != self.meta.d_model:
            raise ValueError(f"activation width {V.shape[-1]} ≠ NLA d_model {self.meta.d_model}")
        if not torch.isfinite(V).all():
            raise ValueError("activation has NaN/Inf")
        emb_layer = self.av.get_input_embeddings()
        ids = self.prompt_ids.to(emb_layer.weight.device)
        e = (emb_layer(ids).float() * self.embed_scale).expand(V.shape[0], -1, -1).clone()
        e[:, self.marker_pos] = V.to(e.device) / V.norm(dim=-1, keepdim=True).clamp_min(1e-12).to(e.device) \
            * self.meta.injection_scale
        e = e.repeat_interleave(int(n), 0).to(emb_layer.weight.dtype).contiguous()
        if seed is not None and int(seed) >= 0:
            torch.manual_seed(int(seed))
        eos = self.tok.eos_token_id
        kw = dict(inputs_embeds=e, attention_mask=torch.ones(e.shape[:2], dtype=torch.long, device=e.device),
                  max_new_tokens=int(max_new_tokens), pad_token_id=eos if eos is not None else 0,
                  do_sample=float(temperature) > 0, repetition_penalty=1.0)
        if float(temperature) > 0:   # plain softmax sampling, as in training rollouts (not generation_config.json's)
            kw.update(temperature=float(temperature), top_p=float(top_p), top_k=0)
        try:
            out = self.av.generate(**kw, stop_strings=["</explanation>"], tokenizer=self.tok)
        except (TypeError, ValueError):
            out = self.av.generate(**kw)
        return self.tok.batch_decode(out, skip_special_tokens=True)

    def read(self, v: torch.Tensor, k: int = 4, temperature: float = 1.0, top_p: float = 1.0,
             max_new_tokens: int = 150, seed: int | None = 0, key=None) -> list[dict[str, Any]]:
        """K explanations of one vector, each reconstructed by the AR and scored, best (lowest MSE) first."""
        raws = self.verbalize(v, n=k, temperature=temperature, top_p=top_p, max_new_tokens=max_new_tokens, seed=seed)
        rows = [{"raw": r, "explanation": self.explanation(r), "closed": "</explanation>" in r} for r in raws]
        if self.ar_body is not None:
            pred = self.reconstruct([r["explanation"] for r in rows])
            mse = self.mse(pred, v)
            fve = self.fve(mse, key)
            for i, r in enumerate(rows):
                r.update(mse=float(mse[i]), cos=1.0 - float(mse[i]) / 2.0, pred=pred[i],
                         fve=None if fve is None else float(fve[i]))
            rows.sort(key=lambda r: r["mse"])
        return rows

    @staticmethod
    def explanation(raw: str) -> str:
        m = EXPLANATION_RE.search(raw or "")
        return (m.group(1) if m else raw or "").strip()

    # ── AR ──────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def reconstruct(self, texts: list[str]) -> torch.Tensor:
        """Explanations → predicted activations (raw, unnormalised) [n, d]."""
        if self.ar_body is None:
            raise ValueError("This NLA has no reconstructor (AR) loaded.")
        dev = next(self.value_head.parameters()).device
        rows = []
        for t in texts:
            ids = self.ar_tok(self.meta.ar_template.format(explanation=t), return_tensors="pt",
                              add_special_tokens=True)["input_ids"].to(dev)
            h = self.ar_body(input_ids=ids, use_cache=False).last_hidden_state[0, -1]
            rows.append(self.value_head(h).float().cpu())
        return torch.stack(rows)

    def normalise(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12) * self.meta.mse_scale

    def mse(self, pred: torch.Tensor, gold: torch.Tensor) -> torch.Tensor:
        """Direction MSE = 2(1 − cos) per row (both rescaled to √d)."""
        return (self.normalise(pred) - self.normalise(gold.reshape(1, -1) if gold.dim() == 1 else gold)).pow(2).mean(-1)

    def fve(self, mse: torch.Tensor, key) -> torch.Tensor | None:
        r = self.ref.get(key)
        return None if r is None else 1.0 - mse / r[1]

    # ── reference variance ─────────────────────────────────────────────────
    @torch.no_grad()
    def reference(self, model, tok, key, texts: list[str] | None = None, min_pos: int = 0, max_tokens: int = 4096,
                  note: str = "") -> tuple[torch.Tensor, float, str]:
        """ā and σ² of normalised activations at the NLA layer over reference text, at positions ≥ min_pos
        (attention-sink position and norm outliers excluded): the predict-the-mean baseline of FVE."""
        if key in self.ref:
            return self.ref[key]
        from .sae_ops import collect_corpus

        texts = texts or REFERENCE_TEXT
        c = collect_corpus(model, tok, "resid_post", self.meta.layer, texts, max_len=max(128, min_pos + 160),
                           max_tokens=max(int(max_tokens) * 3, 4096))
        keep = c.pos >= int(min_pos)
        A = c.acts[keep] if int(keep.sum()) >= 64 else c.acts
        if A.shape[0] > max_tokens:
            A = A[torch.randperm(A.shape[0], generator=torch.Generator().manual_seed(0))[: int(max_tokens)]]
        Z = self.normalise(A)
        mu = Z.mean(0)
        var = float((Z - mu).pow(2).mean())
        lo = int(min_pos) if int(keep.sum()) >= 64 else 1
        self.ref[key] = (mu, var, f"{note or 'reference text'} · {A.shape[0]:,} positions ≥ {lo}")
        return self.ref[key]

    def footprint_mb(self) -> float:
        mods = [m for m in (self.av, self.ar_body, self.value_head) if m is not None]
        return sum(p.numel() * p.element_size() for m in mods for p in m.parameters()) / 2 ** 20


def _strip_head(body_model: nn.Module) -> nn.Module:
    inner = getattr(body_model, "model", None) or getattr(body_model, "transformer", None)
    if inner is None:
        raise ValueError(f"Cannot find the backbone of {type(body_model).__name__}.")
    for a in FINAL_LN_ATTRS:
        if hasattr(inner, a):
            setattr(inner, a, nn.Identity())
            break
    else:
        raise ValueError(f"No final norm on {type(inner).__name__} (tried {FINAL_LN_ATTRS}).")
    return inner


def load_nla(av_repo: str, av_sub: str = "", ar_repo: str = "", ar_sub: str = "", base: str = "",
             token: str | None = None, dtype: str = "auto", progress=None) -> NLA:
    from transformers import AutoModelForCausalLM
    from safetensors.torch import load_file

    say = progress or (lambda m: None)
    say(f"downloading verbalizer {av_repo}/{av_sub} …")
    av_dir = _fetch(av_repo, av_sub, token)
    ar_dir = None
    if (ar_repo or "").strip():
        say(f"downloading reconstructor {ar_repo}/{ar_sub} …")
        ar_dir = _fetch(ar_repo, ar_sub, token)
    meta = read_meta(av_dir, ar_dir, base)
    meta.source = f"{av_repo}/{av_sub}".rstrip("/")
    tok = _tokenizer([av_dir] + ([ar_dir] if ar_dir else []), meta.base or base, token)
    live = tok.encode(meta.injection_char, add_special_tokens=False)
    if live != [meta.injection_id]:
        raise ValueError(f"Tokenizer drift: {meta.injection_char!r} → {live}, sidecar says [{meta.injection_id}].")
    content = meta.av_template.format(injection_char=meta.injection_char)
    ids = tok.apply_chat_template([{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True)
    if isinstance(ids, dict) or hasattr(ids, "input_ids"):
        ids = ids["input_ids"]
    hits = [i for i, t in enumerate(ids) if t == meta.injection_id]
    if len(hits) != 1:
        raise ValueError(f"The marker token appears {len(hits)}× in the canonical prompt (expected once).")
    p = hits[0]
    if not (0 < p < len(ids) - 1) or ids[p - 1] != meta.left_id or ids[p + 1] != meta.right_id:
        raise ValueError(f"Marker neighbours {ids[p - 1]}/{ids[p + 1]} ≠ sidecar {meta.left_id}/{meta.right_id} "
                         "(chat-template drift: the verbalizer would read the marker's own embedding).")
    dt = _dtype_for(av_dir, dtype)
    say(f"loading verbalizer ({str(dt).replace('torch.', '')}) …")
    av = AutoModelForCausalLM.from_pretrained(av_dir, dtype=dt, trust_remote_code=True, low_cpu_mem_usage=True).eval()
    nla = NLA(meta=meta, tok=tok, av=av, prompt_ids=torch.tensor([ids]), marker_pos=p, embed_scale=_embed_scale(av.config),
              label=meta.source)
    if ar_dir:
        dt_ar = _dtype_for(ar_dir, dtype)
        say(f"loading reconstructor ({str(dt_ar).replace('torch.', '')}) …")
        body = AutoModelForCausalLM.from_pretrained(ar_dir, dtype=dt_ar, trust_remote_code=True, low_cpu_mem_usage=True)
        inner = _strip_head(body)
        hp = os.path.join(ar_dir, "value_head.safetensors")
        if not os.path.isfile(hp):
            raise FileNotFoundError(f"No value_head.safetensors in {ar_dir}.")
        sd = load_file(hp)
        w = sd.get("weight", next(iter(sd.values())))
        head = nn.Linear(w.shape[1], w.shape[0], bias=False, dtype=dt_ar)
        head.weight.data.copy_(w.to(dt_ar))
        nla.ar_body = inner.eval()
        nla.value_head = head.eval()
        nla.ar_tok = _tokenizer([ar_dir, av_dir], meta.base or base, token)
        del body
    for m in (nla.av, nla.ar_body, nla.value_head):
        if m is not None:
            for q in m.parameters():
                q.requires_grad_(False)
    gc.collect()
    return nla


class NLARegistry:
    """The one loaded NLA (AV + AR), kept apart from the engine's chat model."""

    def __init__(self):
        self.nla: NLA | None = None

    def unload(self) -> str:
        self.nla = None
        gc.collect()
        try:
            from ..telemetry import release_process_ram

            release_process_ram()
        except Exception:
            pass
        return "NLA unloaded."


NLA_REG = NLARegistry()


# ── activations from the live model ──────────────────────────────────────────

def format_input(tok, text: str, chat: bool, system: str = "") -> tuple[str, bool]:
    """(string to tokenise, add_special_tokens?)."""
    if not chat:
        return text, True
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": text}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), False
    except Exception:
        return text, True


@torch.no_grad()
def activations(model, tok, text: str, layer: int, chat: bool = False, system: str = "", max_len: int = 512):
    """Residual stream after block `layer` (= HF hidden_states[layer + 1]) at every position: (H [T, d], tokens, ids)."""
    from .sae_ops import _tok_str

    s, add = format_input(tok, text, chat, system)
    got, ids, mask = capture(model, tok, [s], [("resid_post", layer)], max_len=max_len, add_special=add)
    L = max(0, min(int(layer), locate(model).n_layers - 1))
    m = mask[0].bool()
    H = got[("resid_post", L)][0][m.to(got[("resid_post", L)].device)].float().cpu()
    row = ids[0][m].tolist()
    return H, [_tok_str(tok, t) for t in row], row


@contextlib.contextmanager
def original_weights(model):
    """θ_orig for model diffing: PEFT adapters disabled and Bistro steering hooks lifted for the duration."""
    from .steering import STEER

    was = STEER.active_on(model)
    STEER.hooks.remove()
    peft_ctx = contextlib.nullcontext()
    if hasattr(model, "disable_adapter") and getattr(model, "peft_config", None):
        peft_ctx = model.disable_adapter()
    try:
        with peft_ctx:
            yield
    finally:
        if was:
            STEER.attach(model)
        else:
            STEER.model_id = None


def has_finetune(model) -> bool:
    from .steering import STEER

    return bool(getattr(model, "peft_config", None)) or STEER.active_on(model)


# ── explanation edits → steering (paper §"Planning in Poetry"; Nano-NLA `eval/steering.py`) ───────────────

_RULE = re.compile(r"^\s*(.+?)\s*(?:->|→|=>)\s*(.*?)\s*$")


def parse_rules(spec: str) -> list[tuple[str, str]]:
    """`old -> new` lines (also → or =>)."""
    return [(m.group(1), m.group(2)) for ln in (spec or "").splitlines() if (m := _RULE.match(ln)) and m.group(1)]


def apply_rules(text: str, rules: list[tuple[str, str]]) -> str:
    """Case-insensitive literal replacements, applied in order (Nano-NLA `edit_explanation`)."""
    for old, new in rules:
        text = re.sub(re.escape(old), lambda _m, n=new: n, text, flags=re.IGNORECASE)
    return text


@torch.no_grad()
def edit_direction(nla: NLA, originals: list[str], edits: list[str]) -> tuple[torch.Tensor, dict[str, float]]:
    """Δ̂ = normalise(mean_i (AR(e′ᵢ) − AR(eᵢ)) / ‖AR(e′ᵢ) − AR(eᵢ)‖): the unit steering direction averaged over
    rollouts, with the reconstructions' agreement for reporting."""
    pairs = [(o, e) for o, e in zip(originals, edits) if o.strip() and e.strip() and o.strip() != e.strip()]
    if not pairs:
        raise ValueError("The edit leaves every explanation unchanged.")
    a = nla.reconstruct([o for o, _ in pairs])
    b = nla.reconstruct([e for _, e in pairs])
    d = b - a
    units = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    u = units.mean(0)
    u = u / u.norm().clamp_min(1e-8)
    cos_ab = torch.nn.functional.cosine_similarity(a, b, dim=-1)
    tgt = (b / b.norm(dim=-1, keepdim=True).clamp_min(1e-8)).mean(0)
    return u, {"n": len(pairs), "cos_edit_orig": float(cos_ab.mean()),
               "rel_delta": float((d.norm(dim=-1) / a.norm(dim=-1).clamp_min(1e-8)).mean()),
               "agreement": float((units @ u).mean()), "target": tgt / tgt.norm().clamp_min(1e-8)}


@torch.no_grad()
def steer_preview(model, tok, text: str, layer: int, pos: int, direction: torch.Tensor, alphas: list[float],
                  max_new_tokens: int = 40, chat: bool = False, system: str = "", patch: bool = False
                  ) -> list[tuple[float, str]]:
    """Greedy continuations of `text` with h ← h + α‖h‖Δ̂ added once at token `pos` of block `layer`'s output
    (Nano-NLA `apply_steering_hook(apply_once=True)`); α = 0 is the unsteered baseline. `patch`: direct patching
    h ← ‖h‖ · normalise((1 − α) ĥ + α Δ̂) with Δ̂ = AR(edit) (paper: h ← ‖h‖ h̃_edit / ‖h̃_edit‖ at α = 1). Registered
    Bistro steering is lifted for the sweep and restored afterwards."""
    from .hooks import HookSet, add_edit_hook
    from .steering import STEER

    m = unwrap(model)
    dev = next(m.parameters()).device
    s, add = format_input(tok, text, chat, system)
    enc = tok(s, return_tensors="pt", add_special_tokens=add).to(dev)
    enc.pop("token_type_ids", None)
    n_in = enc["input_ids"].shape[1]
    p = int(pos) if int(pos) >= 0 else n_in + int(pos)
    if not 0 <= p < n_in:
        raise ValueError(f"position {pos} is outside the {n_in}-token prompt")
    u = direction.float().to(dev).reshape(-1)
    pad = tok.eos_token_id if tok.eos_token_id is not None else tok.pad_token_id
    if isinstance(pad, (list, tuple)):
        pad = pad[0]
    was = STEER.active_on(model)
    STEER.hooks.remove()
    rows = []
    try:
        for a in alphas:
            def fn(h, a=float(a)):
                if h.dim() != 3 or h.shape[1] <= p or a == 0.0:
                    return h
                out = h.clone()
                hp = h[:, p].float()
                n = hp.norm(dim=-1, keepdim=True)
                if patch:
                    w = (1.0 - a) * hp / n.clamp_min(1e-12) + a * u
                    out[:, p] = (n * w / w.norm(dim=-1, keepdim=True).clamp_min(1e-12)).to(h.dtype)
                else:
                    out[:, p] = (hp + a * n * u).to(h.dtype)
                return out
            with HookSet() as hs:
                add_edit_hook(model, layer, "resid_post", fn, hs)
                g = m.generate(**enc, max_new_tokens=int(max_new_tokens), do_sample=False, pad_token_id=pad,
                               repetition_penalty=1.0)
            rows.append((float(a), tok.decode(g[0, n_in:], skip_special_tokens=True)))
    finally:
        if was:
            STEER.attach(model)
        else:
            STEER.model_id = None
    return rows


# ── reading discipline (paper § "How to use NLAs") ──────────────────────────

_STOP = frozenset("""about above after again against also among another around because been before being below between
both could does doing down during each either else even ever every from further have having here hers herself himself
into itself just like likely might more most much must neither none other others over perhaps possibly quite rather
really same several should since some such than that their theirs them themselves then there these they this those
through thus under until upon very what when where whether which while whom whose will with within without would your
yours explanation explanations vector vectors concept concepts activation activations snippet snippets text texts token
tokens sequence sequences content context describe describes describing description related relating relates refers
referring reference suggest suggests suggesting involve involves involving appears seems mention mentions mentioning
something someone specific specifically general generally particular particularly various""".split())
_BULLET = re.compile(r"^\s*(?:[-*•·▪◦]|\(?\d+[.)]|\(?[a-e][.)])\s+")


def claim_spans(text: str) -> list[tuple[str, str]]:
    """An explanation's separate claims as (raw span, clean text): its bullet / numbered / line items when it has
    several, else its sentences."""
    raw = [ln for ln in (text or "").splitlines() if ln.strip()]
    if len(raw) < 2:
        raw = [x for x in re.split(r"(?<=[.!?;])\s+", (text or "").strip()) if x.strip()]
    return [(r, _BULLET.sub("", r).strip()) for r in raw]


def terms(text: str) -> dict[str, str]:
    """Content-word stems of a text → a surface form (lower-cased, stop-words and words under 4 letters dropped)."""
    out: dict[str, str] = {}
    for w in re.findall(r"[a-z][a-z'\-]+", (text or "").lower()):
        w = w.strip("'-")
        if len(w) < 4 or w in _STOP:
            continue
        st = w
        for suf in ("ings", "ing", "ies", "ed", "es", "s"):
            if len(st) > len(suf) + 3 and st.endswith(suf):
                st = st[: -len(suf)] + ("y" if suf == "ies" else "")
                break
        out.setdefault(st, w)
    return out


def recurrence(texts: list[str], top: int = 24) -> list[tuple[str, int]]:
    """Themes: content words found in at least two of the explanations (K samples, or adjacent positions), with the
    number of explanations containing each, most shared first."""
    cnt: dict[str, int] = {}
    surf: dict[str, str] = {}
    for t in texts:
        for st, w in terms(t).items():
            cnt[st] = cnt.get(st, 0) + 1
            surf.setdefault(st, w)
    rows = sorted(((surf[st], n) for st, n in cnt.items() if n >= 2), key=lambda r: (-r[1], r[0]))
    return rows[:top]


def claim_support(claim: str, others: list[str]) -> float:
    """Mean share of a claim's content words that reappear in each other explanation: positional consistency, 0…1."""
    t = set(terms(claim))
    if not t or not others:
        return 0.0
    return sum(len(t & set(terms(o))) / len(t) for o in others) / len(others)


@torch.no_grad()
def claim_ablation(nla: NLA, explanation: str, v: torch.Tensor) -> tuple[float, list[dict[str, Any]]]:
    """The AR as a weak verifier: MSE of the full explanation, and ΔMSE = MSE(without claim i) − MSE(full) per claim
    (true claims tend to matter more; noisy per claim)."""
    spans = claim_spans(explanation)
    if len(spans) < 2:
        raise ValueError("Claim ablation needs an explanation with at least two claims (lines or sentences).")
    sep = "\n" if "\n" in (explanation or "").strip() else " "
    texts = [explanation] + [sep.join(r for j, (r, _) in enumerate(spans) if j != i) for i in range(len(spans))]
    mse = nla.mse(nla.reconstruct(texts), v)
    base = float(mse[0])
    return base, [{"claim": c, "d_mse": float(mse[i + 1]) - base} for i, (_, c) in enumerate(spans)]


def pooled(H: torch.Tensor, start: int, end: int) -> torch.Tensor:
    """Mean of positions start…end (inclusive), position 0 (attention sink) and norm outliers (> 10× the median)
    excluded; only the direction reaches the AV, so the norm is irrelevant."""
    s, e = max(int(start), 1 if H.shape[0] > 1 else 0), int(end)
    if e < s:
        raise ValueError(f"Pool span {start}…{end} is empty.")
    X = H[s : e + 1].float()
    n = X.norm(dim=-1)
    keep = n <= 10 * n.median()
    return X[keep].mean(0) if int(keep.sum()) else X.mean(0)


def random_unit(d: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(int(seed))
    u = torch.randn(int(d), generator=g)
    return u / u.norm()


# ── model diffing against a second checkpoint (Blasi Núñez et al. 2026) ─────

@torch.no_grad()
def foreign_activations(repo: str, ids: list[int], layer: int, token: str | None = None,
                        dtype: torch.dtype = torch.float32, progress=None) -> torch.Tensor:
    """Residual stream after block `layer` of another checkpoint of the same family, on the exact token ids the
    subject model read (loaded for the one pass, then released)."""
    from transformers import AutoModelForCausalLM
    from .hooks import HookSet, add_edit_hook

    say = progress or (lambda m: None)
    say(f"loading comparison model {repo} …")
    other = AutoModelForCausalLM.from_pretrained(repo, token=token or None, trust_remote_code=True,
                                                 dtype=dtype, low_cpu_mem_usage=True).eval()
    try:
        V = other.get_input_embeddings().weight.shape[0]
        if max(ids) >= V:
            raise ValueError(f"{repo} has a {V}-token vocabulary; the text uses id {max(ids)} (different tokenizer).")
        dev = next(other.parameters()).device
        x = torch.tensor([ids], device=dev)
        got = {}

        def grab(h):
            got["h"] = h.detach()
            return h
        with HookSet() as hs:
            add_edit_hook(other, layer, "resid_post", grab, hs)
            other(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False)
        return got["h"][0].float().cpu()
    finally:
        del other
        gc.collect()
        try:
            from ..telemetry import release_process_ram

            release_process_ram()
        except Exception:
            pass
