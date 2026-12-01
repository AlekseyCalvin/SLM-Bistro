"""Embeddings and cross-encoder reranking with an explicit MLX / torch device choice.

Only one local model stays loaded across these services and DUAL. MLX uses mlx-embeddings' own pooling and
multimodal processors; torch retains the checkpoint's classification head and pooling metadata. No generation
model is silently substituted for a reranker.
"""
from __future__ import annotations

import gc
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import HAS_MLX, paths


def source(repo: str) -> str:
    from . import imports as IM
    if IM.looks_local(repo):
        return IM.loadable(repo)
    # Reuse complete pre-existing caches in place, including caches outside the configured download root.
    for cache in paths.hub_caches():
        snapshots = cache / ("models--" + repo.replace("/", "--")) / "snapshots"
        if snapshots.is_dir():
            for p in sorted(snapshots.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
                complete = True
                for index in p.glob("*.safetensors.index.json"):
                    try:
                        complete = complete and all((p / file).is_file() for file in set(json.loads(index.read_text())["weight_map"].values()))
                    except (ValueError, KeyError):
                        complete = False
                if complete and (p / "config.json").is_file() and any(f.is_file() for f in p.glob("*.safetensors")):
                    return str(p)
    return repo


@dataclass
class Bundle:
    repo: str
    kind: str
    backend: str
    model: object
    tokenizer: object
    config: dict
    note: str = ""


def provider_for(repo: str) -> str | None:
    """Provider-backed representation ids use the API; local ids keep the existing loader."""
    from . import openrouter_free
    parsed = openrouter_free.parse_remote(repo)
    return parsed[0] if parsed and parsed[0] == "openrouter" else None


def is_api_model(repo: str) -> bool:
    return provider_for(repo) is not None


class Engine:
    def __init__(self):
        self.current: Bundle | None = None
        self.lock = threading.RLock()
        self.last: dict = {}

    def unload(self):
        with self.lock:
            previous,self.current = self.current,None
            gc.collect()
            if previous is not None and previous.backend != "openrouter":
                if HAS_MLX:
                    from .mlx_engine import on_mlx
                    def clear():
                        import mlx.core as mx
                        mx.synchronize()
                        mx.clear_cache()
                    on_mlx(clear)
                import torch
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
            from .library import release
            release(previous)

    def _load_local(self, repo: str, kind: str = "embedding", backend: str = "auto") -> Bundle:
        from .remote_code import install
        install()
        from bistro.config import resolve_repo_id
        repo = resolve_repo_id("", repo)
        if kind not in ("embedding", "reranker") or backend not in ("auto", "mlx", "mps", "cpu", "cuda"):
            raise ValueError("Choose embedding/reranker and auto/mlx/mps/cpu/cuda")
        with self.lock:
            if self.current and (self.current.repo, self.current.kind, getattr(self.current, "requested", "")) == (repo, kind, backend):
                return self.current
            self.unload()
            from .dual import DUAL
            DUAL.unload_all()
            src = source(repo)
            note = ""
            if HAS_MLX and backend in ("auto", "mlx"):
                try:
                    from .mlx_engine import on_mlx
                    def load_mlx():
                        from mlx_embeddings import load
                        if kind == "reranker" and Path(src, "config.json").is_file():
                            from mlx_embeddings.utils import _get_classes
                            cfg = json.loads(Path(src, "config.json").read_text())
                            cls, _args = _get_classes(cfg)
                            if not callable(getattr(cls, "process", None)):
                                raise ValueError("This architecture needs its torch classification head for scoring")
                        model, tok = load(src,tokenizer_config={"trust_remote_code":True})
                        # Some embedding models expose a multimodal `process` that also implements reranking.
                        if kind == "reranker" and not callable(getattr(model, "process", None)):
                            raise ValueError("mlx-embeddings has no cross-encoder scoring method for this checkpoint")
                        from .mlx_engine import local_snapshot
                        root = Path(src) if Path(src).is_dir() else local_snapshot(repo)
                        config = {}
                        if root is not None and (root / "1_Pooling/config.json").is_file():
                            config["pooling"] = json.loads((root / "1_Pooling/config.json").read_text())
                        return Bundle(repo, kind, "mlx", model, tok, config)
                    bundle = on_mlx(load_mlx)
                except Exception as e:
                    gc.collect()
                    if backend == "mlx":
                        raise
                    note = f"MLX path unavailable ({type(e).__name__}); using the checkpoint's torch model"
                    bundle = None
            else:
                bundle = None
            if bundle is None:
                import torch
                from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
                from bistro.arch_bridge import load_config_with_fallbacks
                dev = backend if backend not in ("auto", "mlx") else (
                    "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
                if dev == "mps" and not torch.backends.mps.is_available():
                    raise ValueError("MPS is unavailable on this machine")
                cfg = load_config_with_fallbacks(src, None)
                # Some versions of the shared bridge return (config, notes); normalize that contract.
                cfg = cfg[0] if isinstance(cfg, tuple) else cfg
                tok = AutoTokenizer.from_pretrained(src, trust_remote_code=True)
                cls = AutoModelForSequenceClassification if kind == "reranker" else AutoModel
                dtype = getattr(cfg, "dtype", None) or getattr(cfg, "torch_dtype", None) or torch.float32
                model = cls.from_pretrained(src, config=cfg, trust_remote_code=True, use_safetensors=True,
                                            dtype=dtype, device_map={"": dev}).eval()
                config = cfg.to_dict()
                pool = Path(src) / "1_Pooling/config.json"
                if pool.is_file():
                    config["pooling"] = json.loads(pool.read_text())
                bundle = Bundle(repo, kind, dev, model, tok, config, note)
            bundle.requested = backend
            self.current = bundle
            return bundle

    def load(self, repo: str, kind: str = "embedding", backend: str = "auto") -> Bundle:
        """Load a local representation or bind an API embedding model without evicting chat weights."""
        if provider_for(repo) is None:
            return self._load_local(repo, kind, backend)
        if kind != "embedding":
            raise ValueError("This API route provides embeddings, not a cross-encoder reranking head")
        if backend not in ("auto", "openrouter"):
            raise ValueError("OpenRouter embeddings run on the OpenRouter API backend")
        from . import openrouter_free
        raw = str(repo).strip()
        model_id = raw[len("openrouter:"):] if raw.startswith("openrouter:") else raw
        meta = openrouter_free.get_model(model_id)
        if not meta.get("can_embed"):
            raise ValueError(f"{model_id} is not listed as an OpenRouter embedding model")
        with self.lock:
            if self.current and self.current.repo == raw and self.current.kind == kind and self.current.backend == "openrouter":
                return self.current
            if self.current is not None:
                self.unload()
            config = {"pooling": "provider-defined", "provider": "openrouter", "model_id": model_id,
                      "dimensions": meta.get("dimensions"), "architecture": meta.get("architecture") or {},
                      "pricing": meta.get("pricing") or {}, "supported_parameters": meta.get("supported_parameters") or []}
            bundle = Bundle(raw, kind, "openrouter", None, None, config,
                            "Pooling and tokenization are defined by the selected OpenRouter endpoint")
            bundle.requested = backend
            self.current = bundle
            return bundle

    def embed(self, repo: str, texts: list, backend: str = "auto", batch_size: int = 8,
              max_length: int = 512, pooling: str = "auto", normalize: bool = True,
              dimensions: int | None = None) -> np.ndarray:
        with self.lock:
            b = self.load(repo, "embedding", backend)
            start = time.perf_counter()
            vectors = []
            prompt_tokens = 0
            for begin in range(0, len(texts), max(1, int(batch_size))):
                batch = texts[begin:begin + max(1, int(batch_size))]
                if b.backend == "openrouter":
                    if pooling != "auto":
                        raise ValueError("OpenRouter embeddings use the endpoint's fixed pooling; choose Automatic")
                    if not all(isinstance(t, str) for t in batch):
                        raise ValueError("This embedding route accepts text inputs")
                    from . import openrouter_free
                    response = openrouter_free.embed(b.config["model_id"], batch, dimensions=dimensions)
                    vectors.append(np.asarray(response["embeddings"], dtype=np.float32))
                    prompt_tokens += int((response.get("usage") or {}).get("prompt_tokens") or 0)
                    continue
                elif b.backend == "mlx":
                    from .mlx_engine import on_mlx
                    def infer():
                        import mlx.core as mx
                        from mlx_embeddings import generate
                        if callable(getattr(b.model, "process", None)):
                            result = b.model.process(batch, processor=b.tokenizer)
                        else:
                            out = generate(b.model, b.tokenizer, batch, max_length=int(max_length))
                            if pooling == "auto" and not b.config.get("pooling"):
                                result = out.text_embeds
                            else:
                                inputs = b.tokenizer(batch, padding=True, truncation=True, max_length=max_length,
                                                     return_tensors="np")
                                mask = mx.array(inputs["attention_mask"])
                                h = out.last_hidden_state
                                modes = _pool_modes(pooling, b.config.get("pooling", {}))
                                values = []
                                for mode in modes:
                                    if mode == "cls":
                                        idx = mx.argmax(mask, axis=1)
                                        value = h[mx.arange(len(batch)), idx]
                                    elif mode == "lasttoken":
                                        idx = mask.shape[1] - 1 - mx.argmax(mask[:, ::-1], axis=1)
                                        value = h[mx.arange(len(batch)), idx]
                                    elif mode == "max":
                                        value = mx.max(mx.where(mask[..., None] > 0, h, -float("inf")), axis=1)
                                    else:
                                        weights = mask.astype(mx.float32)
                                        if mode == "weightedmean":
                                            weights = weights * mx.arange(1, mask.shape[1] + 1)
                                        denom = mx.maximum(weights.sum(1, keepdims=True), 1e-12)
                                        value = (h * weights[..., None]).sum(1) / (
                                            mx.sqrt(denom) if mode == "mean_sqrt_len" else denom)
                                    values.append(value)
                                result = mx.concatenate(values, axis=-1)
                        mx.eval(result)
                        return np.asarray(result, dtype=np.float32)
                    result = on_mlx(infer)
                else:
                    import torch
                    if not all(isinstance(t, str) for t in batch):
                        raise ValueError("Multimodal embeddings need a compatible model's MLX processor")
                    inputs = b.tokenizer(batch, padding=True, truncation=True, max_length=int(max_length), return_tensors="pt")
                    inputs = {k: v.to(b.backend) for k, v in inputs.items()}
                    with torch.inference_mode():
                        out = b.model(**inputs)
                        result = getattr(out, "text_embeds", None)
                        if result is None or pooling != "auto":
                            h, mask = out.last_hidden_state, inputs["attention_mask"]
                            values = []
                            for mode in _pool_modes(pooling, b.config.get("pooling", {})):
                                if mode == "cls":
                                    value = h[torch.arange(len(batch), device=h.device), mask.argmax(dim=1)]
                                elif mode == "lasttoken":
                                    idx = mask.shape[1] - 1 - mask.flip(1).argmax(dim=1)
                                    value = h[torch.arange(len(batch), device=h.device), idx]
                                elif mode == "max":
                                    value = h.masked_fill(~mask.bool()[..., None], float("-inf")).max(1).values
                                else:
                                    weights = mask.float()
                                    if mode == "weightedmean":
                                        weights = weights * torch.arange(1, mask.shape[1] + 1, device=h.device)
                                    denom = weights.sum(1, keepdim=True).clamp(min=1e-12)
                                    value = (h * weights[..., None]).sum(1) / (denom.sqrt() if mode == "mean_sqrt_len" else denom)
                                values.append(value)
                            result = torch.cat(values, dim=-1)
                        result = result.float().cpu().numpy()
                vectors.append(result)
            if not vectors:
                raise ValueError("Supply at least one embedding input")
            result = np.concatenate(vectors, axis=0)
            if dimensions is not None:
                dim = int(dimensions)
                if not 0 < dim <= result.shape[1]:
                    raise ValueError("dimensions must lie within the model's embedding width")
                if b.backend != "openrouter":
                    result = result[:, :dim]
            if normalize:
                result = result / np.maximum(np.linalg.norm(result, axis=-1, keepdims=True), 1e-12)
            self.last = {"kind": "embedding", "backend": b.backend, "count": len(texts),
                         "seconds": time.perf_counter() - start, "dimensions": result.shape[-1], "note": b.note,
                         "prompt_tokens": prompt_tokens if b.backend == "openrouter" else None, "pooling": b.config.get("pooling"),
                         "provider": b.config.get("provider"), "model_id": b.repo}
            return result

    def rerank(self, repo: str, query: str, documents: list[str], backend: str = "auto", top_n: int | None = None,
               batch_size: int = 4, max_length: int = 512) -> list[dict]:
        with self.lock:
            b = self.load(repo, "reranker", backend)
            start, scores = time.perf_counter(), []
            for begin in range(0, len(documents), max(1, int(batch_size))):
                batch = documents[begin:begin + max(1, int(batch_size))]
                if b.backend == "mlx":
                    from .mlx_engine import on_mlx
                    def infer():
                        import mlx.core as mx
                        values = b.model.process({"query": {"text": query}, "documents": [{"text": x} for x in batch]},
                                                 processor=b.tokenizer)
                        mx.eval(values)
                        return np.asarray(values).reshape(-1).tolist()
                    scores.extend(on_mlx(infer))
                else:
                    import torch
                    inputs = b.tokenizer([query] * len(batch), batch, padding=True, truncation=True,
                                         max_length=int(max_length), return_tensors="pt")
                    with torch.inference_mode():
                        logits = b.model(**{k: v.to(b.backend) for k, v in inputs.items()}).logits.float()
                        values = logits[:, 0].sigmoid() if logits.shape[-1] == 1 else logits.softmax(-1)[:, -1]
                    scores.extend(values.cpu().tolist())
            order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
            self.last = {"kind": "reranker", "backend": b.backend, "count": len(documents),
                         "seconds": time.perf_counter() - start, "note": b.note}
            return [{"index": i, "relevance_score": scores[i], "document": {"text": documents[i]}}
                    for i in order[:top_n if top_n is not None else len(order)]]


from .library import wrap_loader as _library_loader
Engine._load_local = _library_loader(Engine._load_local)
ENGINE = Engine()


def _pool_modes(mode: str, config: dict) -> list[str]:
    known = {"pooling_mode_cls_token": "cls", "pooling_mode_mean_tokens": "mean",
             "pooling_mode_max_tokens": "max", "pooling_mode_mean_sqrt_len_tokens": "mean_sqrt_len",
             "pooling_mode_weightedmean_tokens": "weightedmean", "pooling_mode_lasttoken": "lasttoken"}
    if mode != "auto":
        if mode not in known.values():
            raise ValueError("Unknown embedding pooling mode")
        return [mode]
    return [v for k, v in known.items() if config.get(k)] or ["mean"]


def unload_if_loaded():
    if ENGINE.current is not None:
        ENGINE.unload()


def maxsim_scores(queries, documents, query_lengths=None, document_lengths=None):
    """Score projected token vectors, [B, Q, D] against [B, K, T, D], in FP32.

    A document with no valid tokens scores -inf. Padding is excluded on both
    axes. Inputs can already be normalized when the encoder uses cosine.
    """
    import torch

    if (queries.ndim != 3 or documents.ndim != 4 or queries.shape[0] != documents.shape[0]
            or queries.shape[-1] != documents.shape[-1] or not queries.shape[-1]):
        raise ValueError("Expected queries [B,Q,D] and documents [B,K,T,D] with a shared batch and width")
    if not queries.is_floating_point() or not documents.is_floating_point() or queries.device != documents.device:
        raise ValueError("Token vectors must be floating tensors on the same device")
    batches, q_tokens, width = queries.shape
    _, candidates, d_tokens, _ = documents.shape
    dev = queries.device

    def lengths(values, shape, limit):
        if values is None:
            return torch.full(shape, limit, dtype=torch.long, device=dev)
        values = torch.as_tensor(values)
        if (values.shape != shape or values.dtype not in (torch.int32, torch.int64)
                or bool(((values < 0) | (values > limit)).any())):
            raise ValueError("Lengths must be integer counts within the padded tensor dimensions")
        return values.to(dev)

    q_lengths = lengths(query_lengths, (batches,), q_tokens)
    d_lengths = lengths(document_lengths, (batches, candidates), d_tokens)
    if not batches or not candidates or not q_tokens or not d_tokens:
        return torch.zeros((batches, candidates), device=dev, dtype=torch.float32).masked_fill(d_lengths == 0, -torch.inf)

    q_mask = torch.arange(q_tokens, device=dev) < q_lengths[:, None]
    d_positions = torch.arange(d_tokens, device=dev)
    q = queries.float()
    # Bound the pair-score tensor and read each query only once per document chunk.
    chunk = max(1, (1 << 20) // (batches * q_tokens * d_tokens))
    scores = []
    for begin in range(0, candidates, chunk):
        d = documents[:, begin:begin + chunk].float().reshape(batches, -1, width)
        sizes = d_lengths[:, begin:begin + chunk]
        dots = torch.bmm(q, d.transpose(1, 2)).reshape(batches, q_tokens, -1, d_tokens)
        best = dots.masked_fill(d_positions >= sizes[:, None, :, None], -torch.inf).amax(dim=-1)
        totals = best.masked_fill(~q_mask[..., None], 0).sum(dim=1)
        scores.append(totals.masked_fill(sizes == 0, -torch.inf))
    return torch.cat(scores, dim=1)
