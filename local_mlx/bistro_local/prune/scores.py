"""Redundancy scoring and comparison passes, with a torch and an MLX backend behind one handle.

The paper recipes:
- Block influence (ShortGPT, Men et al. 2024): 1 − mean cosine between a block's input and output, averaged over
  every position and the calibration windows. The blocks that change the state least are the most removable.
- Angular distance (Gromov et al. 2024): d(x^(ℓ), x^(ℓ+n)) = (1/π)·arccos of the cosine between the final token's
  state at layer ℓ and at layer ℓ+n, averaged over the windows. The run of n layers minimizing it is removed.
- The final block is never removed (Gromov et al. §4.3: "one should never drop the final layer").
- Perplexity is the mean next-token NLL over the calibration windows, teacher-forced, the same number the
  papers report; answers are greedy generations with the next-token log-probabilities for the KL.
"""
from __future__ import annotations

import gc
import math
from pathlib import Path

from . import corpus

_DEV = "cpu"


def set_device(device: str) -> None:
    global _DEV
    _DEV = device


def _torch_device():
    import torch
    if _DEV != "auto":
        return _DEV
    return "mps" if torch.backends.mps.is_available() else "cpu"


def windows(tok, samples: int, tokens: int, seed: int = 0) -> list[list[int]]:
    """Calibration windows: `samples` slices of `tokens` tokens over the built-in corpus, seeded stride."""
    return windows_from(tok, samples, tokens, seed, corpus.corpus_text())


def holdout_windows(tok, samples: int, tokens: int, seed: int = 0) -> list[list[int]]:
    """The perplexity slice's windows. When the healing dataset exists, the slice is its tail — the rows the healing
    run's row cap never trains on (the recipe does not shuffle). Else the built-in held-out prose."""
    p = corpus.wikitext_path()
    if p.is_file():
        try:
            tail = [r["text"] for r in (json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()
                                        if line.strip())][2000:]
            if tail:
                return windows_from(tok, samples, tokens, seed, "\n\n".join(tail))
        except (OSError, ValueError, KeyError):
            pass
    return windows_from(tok, samples, tokens, seed, corpus.holdout_text())


def windows_from(tok, samples: int, tokens: int, seed: int, text: str) -> list[list[int]]:
    out = tok(text, add_special_tokens=False)
    ids = list(out.input_ids) if getattr(out, "input_ids", None) is not None \
        else list(tok.encode(text, add_special_tokens=False))
    ids = [int(i) for i in ids]
    if not ids:
        raise ValueError("The calibration text produced no tokens with this model's tokenizer")
    if len(ids) < tokens:
        ids = (ids * math.ceil(tokens / len(ids)))[:tokens]
        return [ids[:tokens]] * max(1, samples)
    total = len(ids) - tokens
    step = max(1, total // max(1, samples))
    start = seed % max(1, total)
    return [ids[(start + i * step) % total:(start + i * step) % total + tokens] for i in range(samples)]


def _tok(folder):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(folder), trust_remote_code=True)


# ── torch handle ───────────────────────────────────────────────────────────────────────────────────────────────────
class TorchHandle:
    """The model in torch with hooks that capture every block's input state."""

    def __init__(self, folder: Path, device: str):
        import torch
        from transformers import AutoModelForCausalLM
        self.dev = _torch_device() if device == "auto" else device
        dtype = torch.float32 if self.dev == "cpu" else "auto"
        self.model = AutoModelForCausalLM.from_pretrained(str(folder), dtype=dtype,
                                                          trust_remote_code=True).to(self.dev).eval()
        self.tok = _tok(folder)
        self.layers = None
        for name, mod in self.model.named_modules():
            if name.endswith(".layers") or name.endswith(".h") or name.endswith(".blocks"):
                self.layers = mod
                break
        if self.layers is None:
            raise ValueError("No layer stack found in this model's modules")

    def states(self, ids: list[int]) -> list:
        import torch
        ins, outs = {}, {}
        hooks = []
        for i, layer in enumerate(self.layers):
            def make_in(i=i):
                def h(m, args):
                    ins[i] = args[0][0].detach()
                return h

            def make_out(i=i):
                def h(m, args, out):
                    outs[i] = out[0].detach()
                return h
            hooks.append(layer.register_forward_pre_hook(make_in(i)))
            hooks.append(layer.register_forward_hook(make_out(i)))
        try:
            with torch.no_grad():
                self.model(torch.tensor([ids], device=self.dev))
        finally:
            for h in hooks:
                h.remove()
        states = [ins[0].float()]
        for i in range(len(self.layers)):
            states.append(outs[i].float())
        return states

    def nll(self, ids: list[int]) -> float:
        import torch
        total, count = 0.0, 0
        x = torch.tensor([ids], device=self.dev)
        with torch.no_grad():
            for s in range(0, len(ids) - 1, 96):
                chunk = x[:, s:s + 97]
                logits = self.model(chunk).logits[0, :-1].float()
                target = x[0, s + 1:s + 97]
                total += torch.nn.functional.cross_entropy(logits, target, reduction="sum").item()
                count += len(target)
        return total / max(1, count)

    def answers(self, prompts: list[str], max_new_tokens: int) -> list[dict]:
        from ..merge import probe
        return probe.run_prompts(self.model, self.tok, prompts, max_new_tokens=max_new_tokens, chat=True)

    def free(self):
        from ..merge import probe
        probe.free(self.model, self.tok)
        del self.model, self.tok
        probe.free()


# ── MLX handle ─────────────────────────────────────────────────────────────────────────────────────────────────────
class MlxHandle:
    def __init__(self, folder: Path):
        import mlx.core as mx
        from mlx_lm.utils import load
        self.mx = mx
        model, _ = load(str(folder))
        self.model = model
        self.tok = _tok(folder)
        inner = getattr(model, "model", model)
        if not hasattr(inner, "layers") or not hasattr(inner, "embed_tokens"):
            raise ValueError("This model has no plain layer stack mlx-lm can score block by block")

    def _inner(self):
        return getattr(self.model, "model", self.model)

    def _mask(self, h, layer):
        from mlx_lm.models.base import create_attention_mask
        if getattr(layer, "use_sliding", False):
            inner = self._inner()
            return create_attention_mask(h, None, window_size=getattr(inner, "sliding_window", None))
        return create_attention_mask(h, None)

    def states(self, ids: list[int]) -> list:
        import mlx.core as mx
        inner = self._inner()
        h = inner.embed_tokens(mx.array([ids]))
        states = [h]
        for layer in inner.layers:
            h = layer(h, self._mask(h, layer), cache=None)
            states.append(h)
        return states

    def nll(self, ids: list[int]) -> float:
        import mlx.core as mx
        inner = self._inner()
        x = mx.array([ids])
        total, count = 0.0, 0
        for s in range(0, len(ids) - 1, 96):
            chunk = x[:, s:s + 97]
            h = inner.embed_tokens(chunk)
            for layer in inner.layers:
                h = layer(h, self._mask(h, layer), cache=None)
            out = getattr(inner, "norm", None)
            h = out(h) if out is not None else h
            if getattr(inner.args, "tie_word_embeddings", False):
                logits = inner.embed_tokens.as_linear(h)
            else:
                logits = self.model.lm_head(h)
            lp = _mlx_log_softmax(logits.astype(mx.float32), axis=-1)
            target = x[0, s + 1:s + 97]
            chosen = mx.take_along_axis(lp[0, :-1], target[:, None], axis=-1).squeeze(-1)
            total -= float(chosen.sum().item())
            count += len(target)
        return total / max(1, count)
    def answers(self, prompts: list[str], max_new_tokens: int) -> list[dict]:
        from mlx_lm import generate
        out = []
        for p in prompts:
            if getattr(self.tok, "chat_template", None):
                ids = self.tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True)
                if hasattr(ids, "input_ids"):
                    raw = ids.input_ids
                    ids = list(raw[0] if hasattr(raw, "ndim") and raw.ndim == 2 else raw)
                else:
                    ids = [int(i) for i in ids]
                text_in = ids
            else:
                ids = self.tok(p, return_tensors="pt")["input_ids"][0].tolist()
                text_in = p
            lp = self._prompt_logp(ids)
            from mlx_lm.sample_utils import make_sampler
            gen = generate(self.model, self.tok, text_in, max_tokens=max_new_tokens, sampler=make_sampler(temp=0.0))
            text = gen
            out.append({"prompt": p, "text": text.strip(), "logp": lp})
        return out

    def _prompt_logp(self, ids: list[int]):
        import mlx.core as mx
        lp = mx.array(self._prompt_logp_mx(ids))
        import numpy as np
        import torch
        return torch.from_numpy(np.array(lp, dtype=np.float32))

    def _prompt_logp_mx(self, ids: list[int]):
        import mlx.core as mx
        inner = self._inner()
        x = mx.array([ids])
        h = inner.embed_tokens(x)
        for layer in inner.layers:
            h = layer(h, self._mask(h, layer), cache=None)
        out = getattr(inner, "norm", None)
        h = out(h) if out is not None else h
        if getattr(inner.args, "tie_word_embeddings", False):
            logits = inner.embed_tokens.as_linear(h)
        else:
            logits = self.model.lm_head(h)
        return _mlx_log_softmax(logits[0].astype(mx.float32), axis=-1)

    def free(self):
        del self.model, self.tok
        gc.collect()


def load_handle(folder: Path, framework: str, device: str = "auto"):
    """A scoring handle for a checkpoint folder; `auto` prefers mlx where the app would run it (Apple silicon)."""
    import platform
    if framework == "auto":
        cfg = _config(folder)
        model_type = str(cfg.get("model_type") or "")
        framework = "mlx" if (platform.system() == "Darwin" and platform.machine() == "arm64"
                              and not cfg.get("quantization") and not cfg.get("quantization_config")
                              and _mlx_has(model_type)) else "torch"
    if framework == "torch":
        return TorchHandle(folder, device)
    return MlxHandle(folder)


def _config(folder: Path) -> dict:
    import json
    try:
        return json.loads((Path(folder) / "config.json").read_text())
    except (OSError, ValueError):
        return {}


def _mlx_has(model_type: str) -> bool:
    try:
        import importlib.util
        import mlx_lm
        spec = importlib.util.find_spec("mlx_lm")
        if spec and spec.submodule_search_locations:
            d = Path(next(iter(spec.submodule_search_locations)))
            return (d / "models" / f"{model_type.replace('-', '_')}.py").is_file()
    except Exception:
        pass
    return False


def _mlx_log_softmax(x, axis=-1):
    """mlx.core has no log_softmax in this release; the stable form is x − logsumexp(x)."""
    import mlx.core as mx
    return x - mx.logsumexp(x, axis=axis, keepdims=True)


# ── scoring ────────────────────────────────────────────────────────────────────────────────────────────────────────
def block_influence(handle, windows_ids: list[list[int]]) -> list[float]:
    """ShortGPT's metric per block: 1 − mean cosine between the block's input and output states."""
    L = len(handle.states(windows_ids[0])) - 1
    acc = [0.0] * L
    for ids in windows_ids:
        states = handle.states(ids)
        for i in range(L):
            a, b = states[i], states[i + 1]
            cos = _cosines(a, b)   # per position
            acc[i] += float(sum(cos) / max(1, len(cos)))
    return [1.0 - acc[i] / max(1, len(windows_ids)) for i in range(L)]


def _cosines(a, b) -> list[float]:
    """Cosine per position between two state matrices [T, H]."""
    import torch
    if isinstance(a, torch.Tensor):
        a, b = a.double(), b.double()
        na, nb = a.norm(dim=-1).clamp_min(1e-12), b.norm(dim=-1).clamp_min(1e-12)
        return ((a * b).sum(-1) / (na * nb)).tolist()
    import mlx.core as mx
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    na = mx.linalg.norm(a, axis=-1)
    nb = mx.linalg.norm(b, axis=-1)
    na = mx.where(na < 1e-12, mx.ones_like(na), na)
    nb = mx.where(nb < 1e-12, mx.ones_like(nb), nb)
    cos = mx.sum(a * b, axis=-1) / (na * nb)
    flat = cos.tolist()
    if flat and isinstance(flat[0], list):
        flat = flat[0]
    return [float(v) for v in flat]


def angular_runs(handle, windows_ids: list[list[int]], n: int) -> list[dict]:
    """Gromov et al.'s d(x^(ℓ), x^(ℓ+n)) on the final token, per possible run start ℓ, averaged over windows."""
    first = handle.states(windows_ids[0])
    L = len(first) - 1
    acc = [0.0] * max(0, L - n)
    runs = 0
    for ids in windows_ids:
        states = handle.states(ids)
        for ell in range(0, L - n):
            cos = _cosines(states[ell][-1:], states[ell + n][-1:])[0]
            acc[ell] += math.acos(max(-1.0, min(1.0, cos))) / math.pi
        runs += 1
    return [{"start": ell, "end": ell + n, "distance": acc[ell] / runs} for ell in range(0, L - n)]


def remove_for_criterion(scores: list[float], layers: int, criterion: str, n: int) -> list[int]:
    """The blocks a criterion removes: lowest influence, the best run, or the deepest (never the final block)."""
    if criterion == "block_influence":
        order = sorted(range(layers), key=lambda i: scores[i] if i < len(scores) else 9e9)
        return [i for i in order if i != layers - 1][:n]
    if criterion == "angular":
        runs = scores   # scores is the angular-runs list here
        if not runs:
            return []
        best = min(runs, key=lambda r: r["distance"])
        return list(range(best["start"], best["end"]))
    # deepest: drop the n blocks above the final one (Gromov et al.'s simple heuristic, final layer kept)
    return [i for i in range(layers - 1 - n, layers - 1)]
