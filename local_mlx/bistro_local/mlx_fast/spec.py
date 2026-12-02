"""Lossless MTP speculative decoding through a checkpoint's NextN head.

Beside the working paths: `mlx_engine.spec_generate` (prompt lookup and
resident-layer drafts) and `mlx_lm.speculative_generate_step` (a separate
draft model) stay untouched. This module yields the same `(token, drafted)`
pairs. Accept rules:

  * greedy: a draft `d` is kept while it equals the target's argmax;
  * sampled, with the app sampler's exact distribution available
    (`sampler._bistro_probs_fn`): exact rejection sampling. `d` is kept with
    probability min(1, p(d)/q(d)); on a rejection the token is drawn from
    max(0, p − q) renormalized and the chain ends (Leviathan et al. 2023;
    Chen et al. 2023; MTPLX does the same at the model's own temperature);
  * sampled without it: the target samples `t` from `p` and `d` is kept only
    when `t == d` (exact, but acceptance is Σ q(d)p(d) rather than 1 − TV(p, q)).

Every emitted token is therefore a draw from the target's own distribution:
greedy tokens are identical to plain decoding, and sampled runs match plain
decoding's distribution. That is the property the tests check.

Cache discipline is the same as `spec_generate`: snapshot before the verify
pass, roll the trunk back to `1 + accepted` rows on a partial accept. The MTP
head's own cache keeps one entry per *committed* position and is trimmed by the
rejected depth count.
"""
from __future__ import annotations

import time

import mlx.core as mx

from . import bump
from .mtp import MTPCache  # noqa: F401  (re-exported for callers/tests)


def _eval_cache(cache, *outputs) -> None:
    mx.eval([getattr(entry, "state", None) for entry in cache], *outputs)


def prefill(model, cache, ids: list[int], step: int = 2048, stop=None):
    """Feed `ids[:-1]` in chunks and return the trunk hidden of its last position."""
    from .mtp import trunk

    rest = list(ids)
    hidden = None
    while len(rest) > 1:
        if stop is not None and stop():
            break
        n = min(int(step), len(rest) - 1)
        _, hidden = trunk(model, mx.array(rest[:n])[None], cache)
        hidden = hidden[:, -1:, :]
        mx.eval(hidden)
        _eval_cache(cache)
        rest = rest[n:]
    return hidden


def _pick(logits, *, greedy: bool, temperature: float, top_k: int, top_p: float, uniform=None):
    from . import device_chain as DC

    if greedy:
        return DC.greedy(logits), None
    ids, probs = DC.support(logits, temperature=temperature, top_k=top_k)
    return DC.pick_lazy(ids, probs, uniform, top_p=top_p), (ids, probs)


def draft_chain(drafter, hidden, y: int, k: int, cache, *, greedy: bool, temperature: float = 1.0,
                top_k: int = 0, top_p: float = 1.0, device_chain: bool = True, with_q: bool = False):
    """Draft `k` tokens; one evaluation for the whole chain when sampled.

    Returns `(tokens, input_hiddens, confirmed_depths)` where `input_hiddens[d]`
    is the hidden fed to depth `d` (so a cut can resume at its own depth).
    With `with_q`, a fourth item gives each sampled token's draft support
    `(ids, probs)` (before the top-p mask), from which `q` is rebuilt exactly.
    """
    from . import device_chain as DC

    if k <= 0:
        return ([], [], 0, []) if with_q else ([], [], 0)
    uniforms = DC.uniforms(k) if not greedy else None
    picks: list = []
    supports: list = []
    hiddens: list = []
    tok = mx.array([[int(y)]])
    h = hidden
    for d in range(k):
        hiddens.append(h)
        logits, h = drafter.step(h, tok, cache)
        pick, s = _pick(logits, greedy=greedy, temperature=temperature, top_k=top_k, top_p=top_p,
                        uniform=(uniforms[d] if uniforms is not None else None))
        picks.append(pick)
        if s is not None:
            supports.append(s)
        tok = pick.reshape(1, 1)
        bump("mtp", "chain" if device_chain else "serial")
        if not device_chain:
            mx.eval(pick)
    mx.eval(picks + [t for pair in supports for t in pair])
    tokens = [int(p.item()) for p in picks]
    confirmed = k
    qs = list(supports)
    if not greedy:
        for d in range(k):
            host = DC.confirm(supports[d][0], supports[d][1], float(uniforms[d].item()), top_p=top_p)
            if host != tokens[d]:
                confirmed = d
                note_cut(d, host, tokens[d])
                cache.trim(k - d)
                tok = mx.array([[host]])
                h = hiddens[d]
                tokens = tokens[:d]
                qs = qs[:d]
                for d2 in range(d, k):
                    logits, h = drafter.step(h, tok, cache)
                    pick, s = _pick(logits, greedy=False, temperature=temperature, top_k=top_k, top_p=top_p,
                                    uniform=uniforms[d2])
                    mx.eval(pick, *s)
                    tokens.append(int(pick.item()))
                    qs.append(s)
                    tok = mx.array([[tokens[-1]]])
                break
    return (tokens, hiddens, confirmed, qs) if with_q else (tokens, hiddens, confirmed)


def _q_vector(ids, probs, top_p: float, vocab: int):
    """The draft's sampling distribution over the vocabulary: the support's
    probabilities under the same top-p mask `pick_lazy` applies, renormalized."""
    p = probs.astype(mx.float32)
    if 0.0 < float(top_p) < 1.0:
        before = mx.cumsum(p) - p
        p = mx.where(before < float(top_p), p, 0.0)
    p = p / mx.maximum(p.sum(), 1e-30)
    return mx.zeros((vocab,), dtype=mx.float32).at[ids].add(p)


def rejection_step(p, q, d: int) -> tuple[int, bool]:
    """One exact rejection-sampling decision for draft token `d` drawn from `q`.

    Returns `(token, accepted)`. Over d ~ q the token's law is exactly p, and
    `accepted` holds with probability Σ min(p, q) = 1 − TV(p, q)."""
    p_d, q_d = p[d], q[d]
    mx.eval(p_d, q_d)
    if float(q_d.item()) > 0 and float(mx.random.uniform().item()) * float(q_d.item()) < float(p_d.item()):
        return int(d), True
    residual = mx.maximum(p - q, 0.0)
    return _draw(residual if float(residual.sum().item()) > 0 else p), False


def rejection_prefix(p, ids, probabilities, proposals):
    """Verify independent block proposals in one evaluation when no processor has history state."""
    n = len(proposals)
    drafted = proposals if isinstance(proposals, mx.array) else mx.array(proposals)
    q = probabilities.astype(mx.float32)
    q = q / mx.maximum(q.sum(axis=-1, keepdims=True), 1e-30)
    q_d = mx.where(ids == drafted[:, None], q, 0.0).sum(axis=-1)
    p_d = mx.take_along_axis(p[:-1], drafted[:, None], axis=-1).squeeze(-1)
    allowed = (q_d > 0) & (mx.random.uniform(shape=(n,)) * q_d < p_d)
    rejected = mx.min(mx.where(allowed, n, mx.arange(n)))
    index = mx.minimum(rejected, n - 1)
    target = p[rejected]
    residual = mx.maximum(target - _q_vector(ids[index], q[index], 1.0, p.shape[-1]), 0.0)
    law = mx.where(rejected < n, residual, target)
    law = mx.where(law.sum() > 0, law, target)
    token = mx.random.categorical(mx.where(law > 0, mx.log(mx.maximum(law, 1e-38)), -mx.inf))
    mx.eval(rejected, token)
    accepted = int(rejected.item())
    return [*drafted[:accepted].tolist(), int(token.item())], accepted


def _draw(probs) -> int:
    """One draw from a probability vector; zero-probability tokens stay impossible."""
    logits = mx.where(probs > 0, mx.log(mx.maximum(probs, 1e-38)), -mx.inf)
    return int(mx.random.categorical(logits[None]).item())


def note_cut(depth: int, host: int, device: int) -> None:
    from . import note

    note("chain", f"cut at depth {depth}: device {device} != host {host}; resumed serially")


class MTPGate:
    """Keep MTP drafting only while it pays.

    Mirrors `engine.speculation.LookupGate`: after 12 rounds the observed
    acceptance decides; below 8% the drafter switches itself off for 64 tokens
    and then probes one round, so a checkpoint whose head does not accept never
    pays for drafts it cannot use.
    """

    def __init__(self, k: int, minimum: float = 0.08):
        self.k = max(0, int(k))
        self.minimum = float(minimum)
        self.drafts = 0
        self.accepted = 0
        self.rounds = 0
        self.off_for = 0
        self.disabled = False

    def budget(self) -> int:
        if self.k == 0:
            return 0
        if self.off_for > 0:
            return 0
        return self.k

    def feedback(self, drafted: int, accepted: int) -> None:
        self.rounds += 1
        self.drafts += int(drafted)
        self.accepted += int(accepted)
        if self.off_for > 0:
            self.off_for -= 1
            return
        if self.rounds >= 12:
            rate = self.accepted / max(1, self.drafts)
            self.disabled = rate < self.minimum
            if self.disabled:
                self.off_for = 64
            self.rounds = self.drafts = self.accepted = 0


def generate(model, drafter, cache, y: int, hidden, mtp_cache, *, k: int = 4, sampler=None, greedy: bool = True,
             processors=(), max_new: int = 256, stop=None, temperature: float = 1.0, top_k: int = 0,
             top_p: float = 1.0, hist: list[int] | None = None, device_chain: bool = True, stats: dict | None = None,
             gate: "MTPGate | None" = None, recurrent_rollback=None):
    """Yield `(token, from_draft)` for up to `max_new` tokens."""
    from .mtp import trunk
    from ..mlx_engine import rollback_cache, snapshot_cache_rollback

    hist = list(hist or [])
    gate = gate if gate is not None else MTPGate(k)
    produced = 0
    rounds = drafted = accepted_total = cuts = 0
    t0 = time.perf_counter()
    y = int(y)
    # Sampled targets use exact rejection sampling (Leviathan et al. 2023; Chen et al. 2023), as MTPLX does: accept
    # draft d with probability min(1, p(d)/q(d)), else draw from max(0, p - q) renormalized. The output law is the
    # target's p at any temperature, and acceptance is 1 - TV(p, q) instead of the sum of q(d)p(d) that "accept only
    # when the target's own sample equals d" gives. p is the app sampler's exact distribution (`_bistro_probs_fn`,
    # built from the same temperature, top-p, min-p and top-k); without it the old exact-match rule stays.
    probs_fn = None if greedy or sampler is None else getattr(sampler, "_bistro_probs_fn", None)
    while produced < max_new and not (stop is not None and stop()):
        k_round = gate.budget()
        drafts, hiddens, confirmed, *rest = draft_chain(
            drafter, hidden, y, k_round, mtp_cache, greedy=greedy, temperature=temperature, top_k=top_k,
            top_p=top_p, device_chain=device_chain, with_q=probs_fn is not None)
        qs = rest[0] if rest else []
        cuts += int(confirmed < len(drafts))
        drafted += len(drafts)
        n_fed = 1 + len(drafts)
        if drafts:
            snaps = (recurrent_rollback.arm_cache(cache) if recurrent_rollback is not None
                     else snapshot_cache_rollback(cache, copy_slot=False))
        else:
            snaps = None
        inp = mx.array([y] + drafts)[None]
        logits, hidden_all = trunk(model, inp, cache)
        # The verify pass writes into the cache's preallocated buffers; a lazy
        # `hidden_all` row would read whatever a later round writes there. Pin
        # both outputs before any rollback.
        mx.eval(logits, hidden_all)
        accepted, out = 0, []
        for j in range(len(drafts) + 1):
            lj = logits[0, j:j + 1]
            ctx = mx.array(hist + out)
            for pr in processors:
                lj = pr(ctx, lj)
            # Exactly `generate_step`'s arithmetic: the row logsumexp is
            # subtracted in the model dtype, and the app's greedy sampler
            # argmaxes that. An fp32 log-softmax is "more precise" but picks the
            # raw-logit argmax at a near-tie, which is a token-identity break
            # against plain decoding (the lossless contract).
            logp = lj - mx.logsumexp(lj, axis=-1, keepdims=True)
            if probs_fn is not None:
                p = probs_fn(logp).reshape(-1)
                if j < len(drafts):
                    d = drafts[j]
                    q = _q_vector(qs[j][0], qs[j][1], top_p, int(p.shape[0]))
                    token, ok = rejection_step(p, q, d)
                    out.append(token)
                    if ok:
                        accepted += 1
                        continue
                    break
                out.append(_draw(p))
                continue
            if j < len(drafts):
                d = drafts[j]
                t = int(sampler(logp).item()) if sampler is not None else int(mx.argmax(logp, axis=-1).item())
                if t == d:
                    out.append(d)
                    accepted += 1
                    continue
                out.append(t)
                break
            out.append(int(sampler(logp).item()) if sampler is not None else int(mx.argmax(logp, axis=-1).item()))
        accepted_total += accepted
        gate.feedback(confirmed, accepted)
        n_keep = len(out)
        if snaps is not None:
            if recurrent_rollback is not None:
                recurrent_rollback.commit_cache(snaps, n_fed, n_keep)
            elif n_keep < n_fed:
                rollback_cache(cache, snaps, n_fed, n_keep)
        # one MTP entry per committed input position (y plus accepted drafts);
        # with drafting gated off nothing was written, so advance past the one
        # committed token instead (its draft entry is never needed)
        if drafts:
            mtp_cache.trim(mtp_cache.size() - (accepted + 1))
        else:
            mtp_cache.skip(1)
        hidden = hidden_all[0, accepted:accepted + 1] if hidden_all.ndim == 3 else hidden_all[accepted]
        if hidden.ndim == 2:
            hidden = hidden[None]
        rounds += 1
        for i, t in enumerate(out):
            hist.append(t)
            produced += 1
            yield t, i < accepted
            if produced >= max_new or (stop is not None and stop()):
                break
        y = out[-1]
        if produced >= max_new:
            break
    if stats is not None:
        stats.update({
            "rounds": rounds, "drafted": drafted, "accepted": accepted_total,
            "accept_rate": (accepted_total / drafted) if drafted else 0.0,
            "chain_cuts": cuts, "spec_s": time.perf_counter() - t0,
            "accept_rule": "greedy" if greedy else "rejection" if probs_fn is not None else "match",
            "mtp_cache": mtp_cache.size(), "gate_off": gate.disabled,
        })
