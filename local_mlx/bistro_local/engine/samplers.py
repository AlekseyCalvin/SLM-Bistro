"""Sampling filters used by the engine and adapters for the installed kernels.

Sampling order follows llama.cpp: penalties, DRY, top-n sigma, top-k, typical,
top-p, min-p, XTC, temperature. Temperature zero selects the maximum after
logit biases and repetition penalties. Mirostat replaces the truncation chain.
"""
from __future__ import annotations

from math import log
from collections import deque
from types import SimpleNamespace

from .sampling_math import extra_filter, keep_floor

SAMPLERS = ("penalties", "dry", "top_n_sigma", "top_k", "typ_p", "top_p", "min_p", "xtc", "temperature")


def llama_order(settings):
    chain = list(SAMPLERS)
    if not settings.temperature_last:
        chain.insert(2, chain.pop())
    return chain


def _chain(settings, filters, ops):
    extras = (("smoothing", settings.smoothing_factor), ("top_a", settings.top_a),
              ("tfs", settings.tfs < 1), ("epsilon", settings.epsilon_cutoff), ("eta", settings.eta_cutoff))
    for name, enabled in extras:
        if enabled:
            filters[name] = lambda x, name=name: extra_filter(name, x, settings, ops)
    smoothing = filters.pop("smoothing", None)
    temperature = lambda x: extra_filter("temperature", x, settings, ops)

    def transform(x):
        if smoothing is not None:
            x = smoothing(x)
        if not settings.temperature_last:
            x = temperature(x)
        for name, apply in filters.items():
            changed = apply(x)
            if name != "smoothing" and (settings.min_keep > 1 or name in ("epsilon", "eta", "tfs")):
                changed = keep_floor(x, changed, settings.min_keep, ops)
            x = changed
        return temperature(x) if settings.temperature_last else x

    return transform


def _bans(tokenizer, strings):
    # Both encodings are common in BPE tokenizers. Multi-token bans mask only the final ID.
    return {tuple(ids) for s in strings if s for text in (s, " " + s)
            if (ids := tokenizer.encode(text, add_special_tokens=False))}


def _blocked(history, bans):
    return {sequence[-1] for sequence in bans if len(sequence) == 1
            or tuple(history[-len(sequence) + 1:]) == sequence[:-1]}


def candidates(tokenizer, ids, probabilities, *, stage="post-sampling"):
    rows = []
    for token, p in zip(ids, probabilities):
        if p > 0:
            rows.append(dict(id=int(token), text=tokenizer.decode([int(token)], skip_special_tokens=False),
                             probability=float(p)))
    return {"stage": stage, "candidates": rows, "shown_mass": sum(r["probability"] for r in rows)}


class MlxLens:
    """Keep the two score rows straddling MLX's one-token lookahead."""

    def __init__(self):
        self.rows = deque(maxlen=2)
        self.index = 0

    def capture(self, scores, token, greedy=False):
        self.rows.append((self.index, scores, token, greedy))
        self.index += 1

    def result(self, tokenizer, index):
        import mlx.core as mx

        row = next((r for r in self.rows if r[0] == index), None)
        if row is None:
            return None
        _, scores, token, greedy = row
        x = scores.reshape(-1, scores.shape[-1])[-1]
        if greedy:
            return candidates(tokenizer, [token.item()], [1.])
        ids = mx.argsort(-x)[:40]
        p = mx.softmax(x.astype(mx.float32), axis=-1)
        return candidates(tokenizer, ids.tolist(), p[ids].tolist())


def _mlx_ops(mx):
    return SimpleNamespace(
        where=mx.where, exp=mx.exp, log=lambda x: mx.log(x.astype(mx.float32)),
        logsumexp=lambda x: mx.logsumexp(x, axis=-1, keepdims=True),
        amax=lambda x: mx.max(x, axis=-1, keepdims=True),
        sort=mx.sort, argsort=mx.argsort, cumsum=mx.cumsum,
        gather=lambda x, idx: mx.take_along_axis(x, idx, axis=-1),
        maximum=mx.maximum, concat=lambda values: mx.concatenate(values, axis=-1),
    )


def _torch_ops(torch):
    return SimpleNamespace(
        where=torch.where, exp=torch.exp, log=torch.log,
        logsumexp=lambda x: torch.logsumexp(x, dim=-1, keepdim=True),
        amax=lambda x: x.amax(dim=-1, keepdim=True),
        sort=lambda x: x.sort().values, argsort=torch.argsort, cumsum=lambda x: x.cumsum(-1),
        gather=lambda x, idx: x.gather(-1, idx),
        maximum=lambda x, v: x.clamp_min(v), concat=lambda v: torch.cat(v, dim=-1),
    )


def bias_tokens(values, encode, vocab=0):
    """Resolve integer IDs and literal strings to the active model's token IDs."""
    resolved, skipped = {}, {}
    for key, value in values.items():
        text = str(key)
        try:
            ids = [int(text)]
        except ValueError:
            ids = encode(text)
        ids = [i for i in ids if i >= 0 and (not vocab or i < vocab)]
        if not ids:
            skipped[text] = "The tokenizer returned no usable token IDs."
        else:
            resolved.update(dict.fromkeys(ids, value))
    return resolved, skipped


def _dry(history, breakers, allowed, multiplier, base):
    """Find repeating suffixes by matching the reversed history in linear time."""
    limit = len(history)
    for i in range(len(history), 0, -1):
        if any(i >= len(b) and history[i - len(b):i] == b for b in breakers):
            limit = len(history) - i
            break
    allowed = max(1, allowed)
    if limit < allowed:
        return {}
    reverse = history[::-1]
    z = [0] * len(reverse)
    left = right = 0
    matches = {}
    lone_breakers = {b[0] for b in breakers if len(b) == 1}
    for i in range(1, len(reverse)):
        n = min(z[i - left], right - i) if i < right else 0
        while n < limit and i + n < len(reverse) and reverse[n] == reverse[i + n]:
            n += 1
        if i + n > right:
            left, right = i, i + n
        z[i] = n
        token = reverse[i - 1]
        if n >= allowed and token not in lone_breakers:
            matches[token] = max(n, matches.get(token, 0))
    return {token: multiplier * min(1e10, base) ** min(n - allowed, 24) for token, n in matches.items()}


def breakers(tokenizer, settings):
    return [ids for s in settings.dry_sequence_breakers if s and
            (ids := list(tokenizer.encode(s, add_special_tokens=False)))]


def _bias(settings):
    return {int(key): -float("inf") if value is False else float(value)
            for key, value in settings.logit_bias.items()}


def mlx_pipeline(settings, tokenizer, eos, *, model=None, max_kv=0, max_new=None, lens=None):
    import mlx.core as mx
    from mlx_lm import sample_utils as sample
    from ..mlx_engine import cfg_processor, min_tokens_processor, typical_processor

    context = settings.repetition_context_size
    rp = settings.repetition_penalty
    bias = _bias(settings)
    vocab = getattr(tokenizer, "vocab_size", None)
    procs = sample.make_logits_processors(
        logit_bias={k: v for k, v in bias.items() if k >= 0 and (vocab is None or k < vocab)},
        repetition_penalty=rp if context and rp != 1 else None, repetition_context_size=context,
        presence_penalty=settings.presence_penalty if context else None, presence_context_size=context,
        frequency_penalty=settings.frequency_penalty if context else None, frequency_context_size=context)
    if settings.guidance_scale > 1 and model is not None:
        neg = tokenizer.encode(settings.negative_prompt, add_special_tokens=False) if settings.negative_prompt else []
        procs.insert(0, cfg_processor(model, neg, settings.guidance_scale, max_kv))
    if settings.min_new_tokens:
        procs.append(min_tokens_processor(eos, min(settings.min_new_tokens, max_new or settings.max_new_tokens)))
    ngram = settings.no_repeat_ngram_size
    if ngram:
        def avoid_ngram(tokens, logits):
            hist = tokens.tolist()
            key = hist[len(hist) - (ngram - 1):]
            if len(key) == ngram - 1:
                banned = {hist[i + ngram - 1] for i in range(len(hist) - ngram + 1)
                          if hist[i:i + ngram - 1] == key}
                if banned:
                    logits[..., mx.array(sorted(banned))] = -mx.inf
            return logits
        procs.append(avoid_ngram)
    if settings.dry_multiplier and context:
        boundaries = breakers(tokenizer, settings)

        def dry(tokens, logits):
            offsets = _dry(tokens[-context:].tolist(), boundaries, settings.dry_allowed_length,
                           settings.dry_multiplier, settings.dry_base)
            if offsets:
                return logits.at[..., mx.array(list(offsets))].subtract(mx.array(list(offsets.values())))
            return logits

        procs.append(dry)
    if settings.banned_strings or settings.ignore_eos:
        bans = _bans(tokenizer, settings.banned_strings)
        if settings.ignore_eos:
            bans.update((i,) for i in eos)

        def ban(tokens, logits):
            recent = tokens[-max((len(b) for b in bans), default=1):].tolist() if bans else []
            ids = [i for i in _blocked(recent, bans) if 0 <= i < logits.shape[-1]]
            if ids:
                logits[..., mx.array(ids)] = -mx.inf
            return logits

        procs.append(ban)

    if not settings.temperature:
        def greedy(logits):
            token = sample.greedy_sampler(logits)
            if lens is not None:
                lens.capture(logits, token, greedy=True)
            return token
        return greedy if lens is not None else sample.greedy_sampler, procs

    if settings.mirostat_mode == 2:
        mu = 2 * settings.mirostat_tau

        def mirostat(logits):
            nonlocal mu
            scaled = logits.astype(mx.float32) / settings.temperature
            logp = scaled - mx.logsumexp(scaled, axis=-1, keepdims=True)
            best = mx.max(logp, axis=-1, keepdims=True)
            keep = logp >= mx.minimum(-mu * log(2), best)
            filtered = mx.where(keep, logp, -mx.inf)
            token = mx.random.categorical(filtered)
            if lens is not None:
                lens.capture(filtered, token)
            # The selected token's probability is measured after renormalizing the survivors.
            normalized = filtered - mx.logsumexp(filtered, axis=-1, keepdims=True)
            observed = float((-mx.take_along_axis(normalized, token[..., None],
                                                 axis=-1) / log(2)).item())
            mu -= settings.mirostat_eta * (observed - settings.mirostat_tau)
            return token

        return mirostat, procs

    filters = {}
    if settings.top_n_sigma >= 0:
        def sigma(logits):
            values = logits.astype(mx.float32)
            valid = mx.isfinite(values)
            count = mx.maximum(1, valid.sum(axis=-1, keepdims=True))
            mean = mx.where(valid, values, 0).sum(axis=-1, keepdims=True) / count
            std = mx.sqrt(mx.where(valid, (values - mean) ** 2, 0).sum(axis=-1, keepdims=True) / count)
            return mx.where(logits >= values.max(axis=-1, keepdims=True) - settings.top_n_sigma * std, logits, -mx.inf)
        filters["sigma"] = sigma
    if settings.top_k:
        filters["top_k"] = lambda x: sample.apply_top_k(x, settings.top_k) if settings.top_k < x.shape[-1] else x
    if settings.typical_p < 1:
        typical = typical_processor(settings.typical_p)
        filters["typical"] = lambda x: typical(None, x)
    if 0 < settings.top_p < 1:
        filters["top_p"] = lambda x: sample.apply_top_p(x - mx.max(x, axis=-1, keepdims=True), settings.top_p)
    if settings.min_p:
        filters["min_p"] = lambda x: sample.apply_min_p(x, settings.min_p)
    if settings.xtc_probability:
        filters["xtc"] = lambda x: sample.apply_xtc(x, settings.xtc_probability, settings.xtc_threshold, [])
    transform = _chain(settings, filters, _mlx_ops(mx))

    def sampler(logits):
        scores = transform(logits.astype(mx.float32))
        token = sample.categorical_sampling(scores, 1.)
        if lens is not None:
            lens.capture(scores, token)
        return token

    if not settings.xtc_probability:
        def probs_fn(logits):
            scores = transform(logits.astype(mx.float32))
            return mx.softmax(scores, axis=-1)

        sampler._bistro_probs_fn = probs_fn

    return sampler, procs


def torch_pipeline(settings, tokenizer, capture=None, *, eos=()):
    import torch
    from transformers.generation.logits_process import (MinPLogitsWarper, TopKLogitsWarper,
                                                        TopPLogitsWarper, TypicalLogitsWarper)

    context = settings.repetition_context_size
    bias = _bias(settings)
    boundaries = breakers(tokenizer, settings) if settings.dry_multiplier and context else []
    filters = {}
    bans = _bans(tokenizer, settings.banned_strings)
    if settings.ignore_eos:
        bans.update((i,) for i in eos)
    if settings.top_n_sigma >= 0:
        def sigma(x):
            valid = torch.isfinite(x)
            n = valid.sum(-1, keepdim=True).clamp_min(1)
            mean = x.masked_fill(~valid, 0).sum(-1, keepdim=True) / n
            std = (((x - mean) ** 2).masked_fill(~valid, 0).sum(-1, keepdim=True) / n).sqrt()
            return x.masked_fill(x < x.amax(-1, keepdim=True) - std * settings.top_n_sigma, -torch.inf)
        filters["sigma"] = sigma
    for name, param, cls, enabled in (
        ("top_k", settings.top_k, TopKLogitsWarper, settings.top_k > 0),
        ("typical", settings.typical_p, TypicalLogitsWarper, 0 < settings.typical_p < 1),
        ("top_p", settings.top_p, TopPLogitsWarper, 0 < settings.top_p < 1),
        ("min_p", settings.min_p, MinPLogitsWarper, settings.min_p > 0),
    ):
        if enabled:
            warp = cls(param)
            filters[name] = lambda x, warp=warp: warp(None, x)
    if settings.xtc_probability:
        def xtc(scores):
            p = torch.softmax(scores, dim=-1)
            boundary = p.masked_fill(p <= settings.xtc_threshold, torch.inf).amin(-1, keepdim=True)
            draw = torch.rand((scores.shape[0], 1), device=scores.device)
            return scores.masked_fill((p > boundary) & (draw < settings.xtc_probability), -torch.inf)
        filters["xtc"] = xtc
    transform = _chain(settings, filters, _torch_ops(torch))
    prior, mu = None, 2 * settings.mirostat_tau

    def process(ids, scores):
        nonlocal prior, mu
        b = {k: v for k, v in bias.items() if 0 <= k < scores.shape[-1]}
        if b:
            scores[:, list(b)] += scores.new_tensor(list(b.values()))
        hist = ids[:, -context:] if context else None
        if context and (settings.repetition_penalty != 1 or settings.presence_penalty or settings.frequency_penalty):
            counts = torch.zeros_like(scores)
            counts.scatter_add_(1, hist, torch.ones_like(hist, dtype=scores.dtype))
            rp = settings.repetition_penalty
            if rp != 1:
                scores = torch.where(counts > 0, torch.where(scores < 0, scores * rp, scores / rp), scores)
            scores = scores - (counts > 0) * settings.presence_penalty - counts * settings.frequency_penalty
        if context and settings.dry_multiplier:
            for row, tokens in zip(scores, hist.tolist()):
                offsets = _dry(tokens, boundaries, settings.dry_allowed_length,
                               settings.dry_multiplier, settings.dry_base)
                if offsets:
                    row[list(offsets)] -= row.new_tensor(list(offsets.values()))
        if bans:
            width = max(map(len, bans))
            for row, recent in zip(scores, ids[:, -width:].tolist()):
                blocked = [i for i in _blocked(recent, bans) if 0 <= i < row.shape[-1]]
                row[blocked] = -torch.inf
        if not settings.temperature:
            return scores
        if settings.mirostat_mode == 2:
            if prior is not None:
                observed = -prior.gather(-1, ids[:, -1:]).squeeze(-1) / log(2)
                mu = mu - settings.mirostat_eta * (observed[..., None] - settings.mirostat_tau)
            logp = torch.log_softmax(scores.float() / settings.temperature, dim=-1)
            threshold = torch.minimum(logp.new_tensor(mu) * -log(2) if isinstance(mu, float) else -mu * log(2),
                                      logp.amax(dim=-1, keepdim=True))
            filtered = logp.masked_fill(logp < threshold, -torch.inf)
            prior = torch.log_softmax(filtered, dim=-1)
            return filtered
        return transform(scores.float())

    def observe(ids, scores):
        result = process(ids, scores)
        capture(result)
        return result

    return process if capture is None else observe


def llama_candidates(choice, payload):
    """Read llama-server's raw or OpenAI-compatible probability payload."""
    from math import exp, isfinite

    logprobs = choice.get("logprobs") or {}
    entries = payload.get("completion_probabilities") or logprobs.get("content") or []
    if not entries:
        return None
    last = entries[-1]
    probabilities = last.get("top_probs") or last.get("top_logprobs") or []
    rows = []
    for item in probabilities[:40]:
        p = item.get("prob")
        if p is None:
            score = item.get("logprob")
            p = exp(min(0, score)) if score is not None and isfinite(score) else 0.
        if p > 0:
            rows.append(dict(id=item.get("id"), text=item.get("token", ""), probability=p))
    return {"stage": "post-sampling" if "top_probs" in last else "server-logprobs", "candidates": rows,
            "shown_mass": sum(r["probability"] for r in rows)} if rows else None
