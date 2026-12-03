"""Bistro's sampler and cache around the DFlash MLX draft and target operations."""
from __future__ import annotations

from types import SimpleNamespace
from typing import NamedTuple
import time


class Draft(NamedTuple):
    model: object
    ops: object


def find_pair(repo):
    # The resolver is also used by the idle host. Import only registry data here.
    try:
        from dflash_mlx.runtime.registry import resolve_model_support_spec
    except ImportError:
        return None
    return resolve_model_support_spec(repo)


def load(target, target_repo, draft_repo, path):
    import mlx.core as mx
    from dflash_mlx.engine.target_ops import bind_draft_to_target, resolve_target_ops
    from dflash_mlx.runtime.loading import load_draft_bundle
    from dflash_mlx.runtime.registry import resolve_effective_draft_quant, validate_support_spec_family

    ops = resolve_target_ops(target)
    pair = find_pair(target_repo)
    validate_support_spec_family(model_ref=target_repo, support_spec=pair, actual_family=ops.family(target))
    quant = resolve_effective_draft_quant(draft_quant=None, resolved_draft_ref=draft_repo, support_spec=pair)
    model, _ = load_draft_bundle(path, lazy=True, draft_quant=quant)
    if max(model.target_layer_ids) >= len(ops.text_model(target).layers):
        raise ValueError("DFlash draft refers to target layers that do not exist")
    bind_draft_to_target(model, target, target_ops=ops)
    mx.eval(model.parameters())
    return Draft(model, ops)


def recurrent_ops(model):
    """Only the GDN adapter installs tape replay for an ArraysCache trunk."""
    from dflash_mlx.engine.target_ops import resolve_target_ops

    ops = resolve_target_ops(model)
    if ops.capabilities_for(model).supports_recurrent_rollback:
        return ops
    raise ValueError("The target's recurrent layers have no DFlash rollback implementation")


def recurrent_cache(model, cache, ops):
    """Keep Bistro's attention caches and replace only GDN state entries."""
    if not ops.capabilities_for(model).supports_recurrent_rollback:
        return cache
    from dflash_mlx.recurrent_rollback_cache import RecurrentRollbackCache
    from mlx_lm.models.cache import ArraysCache

    layers = ops.text_model(model).layers
    for i, (entry, layer) in enumerate(zip(cache, layers, strict=True)):
        if isinstance(entry, ArraysCache) and hasattr(layer, "linear_attn"):
            linear = layer.linear_attn
            _install_gdn_tape(type(linear))
            new = RecurrentRollbackCache(size=len(entry.cache), conv_kernel_size=linear.conv_kernel_size)
            new.state = list(entry.cache)
            new.lengths, new.left_padding = entry.lengths, entry.left_padding
            cache[i] = new
    return cache


def _install_gdn_tape(cls):
    """Use MLX-LM's current GDN normalization with DFlash's innovation tape.

    The upstream DFlash hook passes a different epsilon to RMSNorm. Vanilla
    calls stay on MLX-LM, and both ordinary and taped calls use the same
    normalization here so enabling speculation does not change the target law.
    """
    import mlx.core as mx
    import mlx.nn as nn
    from dflash_mlx.engine.target_qwen_gdn import _linear_attn_projections
    from dflash_mlx.kernels import gated_delta_kernel_with_tape
    from dflash_mlx.recurrent_rollback_cache import RecurrentRollbackCache
    from mlx_lm.models.gated_delta import compute_g, normalize_qk

    if getattr(cls, "_bistro_gdn_tape", False):
        return
    original = cls.__call__

    def call(self, x, mask=None, cache=None):
        if not isinstance(cache, RecurrentRollbackCache) or not cache._armed:
            return original(self, x, mask=mask, cache=cache)
        batch, steps, _ = x.shape
        group = getattr(self, "sharding_group", None)
        if group is not None:
            from mlx.nn.layers.distributed import sum_gradients

            x = sum_gradients(group)(x)
        qkv, z, b, a = _linear_attn_projections(self, x)
        if mask is not None:
            qkv = mx.where(mask[..., None], qkv, 0)
        keep = self.conv_kernel_size - 1
        history = cache[0] if cache[0] is not None else mx.zeros((batch, keep, self.conv_dim), dtype=x.dtype)
        conv_input = mx.concatenate([history, qkv], axis=1)
        cache[0] = mx.contiguous(conv_input[:, -keep:])
        q, k, v = [
            part.reshape(batch, steps, heads, dim)
            for part, heads, dim in zip(
                mx.split(nn.silu(self.conv1d(conv_input)), [self.key_dim, 2 * self.key_dim], axis=-1),
                (self.num_k_heads, self.num_k_heads, self.num_v_heads),
                (self.head_k_dim, self.head_k_dim, self.head_v_dim),
                strict=True,
            )
        ]
        q, k = normalize_qk(q, k, inv_scale=self.head_k_dim ** -.5, eps=1e-6)
        g = compute_g(self.A_log, a, self.dt_bias)
        state = cache[1]
        if state is None:
            state = mx.zeros((batch, self.num_v_heads, self.head_v_dim, self.head_k_dim), dtype=mx.float32)
        out, state, tape = gated_delta_kernel_with_tape(q, k, v, g, mx.sigmoid(b), state, mask)
        cache.record_tape(tape=tape, k=k, g=g, qkv=qkv)
        cache[1] = state
        cache.advance(steps)
        out = self.out_proj(self.norm(out, z).reshape(batch, steps, -1))
        return mx.distributed.all_sum(out, group=group) if group is not None else out

    cls.__call__ = call
    cls._bistro_gdn_tape = True


def arm_cache(cache):
    """Capture attention rollback handles and arm recurrent tape for a block."""
    from ..mlx_engine import snapshot_cache_rollback

    attention, recurrent = _split_cache(cache)
    handles = snapshot_cache_rollback(attention) if attention else []
    for entry in recurrent:
        entry.arm_rollback()
    return attention, recurrent, handles


def commit_cache(armed, fed, kept):
    from ..mlx_engine import rollback_cache

    attention, recurrent, handles = armed
    if kept < fed:
        rollback_cache(attention, handles, fed, kept)
        for entry in recurrent:
            entry.rollback(kept - 1)
    else:
        for entry in recurrent:
            entry.clear_transients()


def _split_cache(cache):
    from dflash_mlx.recurrent_rollback_cache import RecurrentRollbackCache

    attention, recurrent = [], []
    for entry in cache:
        (recurrent if isinstance(entry, RecurrentRollbackCache) else attention).append(entry)
    return attention, recurrent


def block_width(cache, position, limit, legacy_bits=None, legacy_start=0):
    """Do the cache's format transition at the same token boundary as plain decode."""
    from ..mlx_engine import can_rollback_cache
    from ..engine.kv_store import PAGE_TOKENS

    attention, _ = _split_cache(cache)
    if attention and not can_rollback_cache(attention):
        return 1
    for entry in attention:
        resident = getattr(entry, "resident_tokens", None)
        converted = getattr(entry, "converted", True)
        if resident is not None and converted:
            # A verification block can use the resident cache up to the next spill.
            limit = min(limit, max(1, max(PAGE_TOKENS, resident) - entry.offset))
        start = getattr(entry, "start", 0)
        if not converted and start > position:
            limit = min(limit, max(1, start - position - 1))
        if legacy_bits and hasattr(entry, "to_quantized"):
            limit = min(limit, max(1, legacy_start - position))
    return limit


def _logp(logits, history, processors):
    import mlx.core as mx

    if processors:
        context = mx.array(history)
        for processor in processors:
            logits = processor(context, logits)
    # Match mlx-lm's model-dtype normalization, including its rounded greedy ties.
    return logits - mx.logsumexp(logits, axis=-1, keepdims=True)


def _propose(backend, model, draft, dcache, y, context, width, mask, temperature, top_k):
    import mlx.core as mx

    kwargs = dict(target_model=model, target_ops=draft.ops, draft_model=draft.model,
                  draft_cache=dcache, staged_first=y, draft_context=context,
                  block_len=width, mask_token_tail=mask)
    if not temperature:
        return backend.draft_greedy(**kwargs, suppress_token_mask=None, async_launch=True), None, None
    if hasattr(draft.model, "select_proposal"):
        proposal = backend.propose_block(**kwargs, suppress_token_mask=None,
                                         temperature=temperature, capture_q=True)
        return proposal.token_ids, proposal.q_token_ids, proposal.q_probs
    # q may have any support. A compact shortlist avoids sorting the full draft
    # vocabulary and is sampled from exactly the distribution given to rejection_step.
    logits = backend._draft_block_logits(**kwargs)[0].astype(mx.float32)
    k = min(top_k or 32, 64, logits.shape[-1])
    indices = mx.argpartition(-logits, kth=k - 1, axis=-1)[..., :k]
    values = mx.take_along_axis(logits, indices, axis=-1)
    logq = values / temperature
    q = mx.softmax(logq, axis=-1)
    pick = mx.random.categorical(logq)
    tokens = mx.take_along_axis(indices, pick[:, None], axis=-1).squeeze(-1)
    return tokens, indices, q


def _verify(logits, proposals, qi, qp, history, sampler, processors, greedy, lens):
    import mlx.core as mx

    from .spec import _draw, _q_vector, rejection_prefix, rejection_step

    if greedy and not processors and lens is None:
        # Evaluate the whole greedy block with one GPU-to-host synchronization.
        posterior = mx.argmax(_logp(logits, (), ()), axis=-1)
        mx.eval(posterior, proposals)
        posterior = posterior.tolist()
        if isinstance(proposals, mx.array):
            proposals = proposals.tolist()
        for i, token in enumerate(proposals):
            if token != posterior[i]:
                return posterior[:i + 1], i
        return posterior, len(proposals)

    probs_fn = getattr(sampler, "_bistro_probs_fn", None)
    if qp is not None and not processors and lens is None:
        return rejection_prefix(probs_fn(_logp(logits, (), ())), qi, qp, proposals)
    if isinstance(proposals, mx.array):
        proposals = proposals.tolist()
    emitted = []
    for i in range(len(proposals) + 1):
        logp = _logp(logits[i:i + 1], history + emitted, processors)
        if qp is not None:
            p = probs_fn(logp).reshape(-1)
            if i < len(proposals):
                q = _q_vector(qi[i], qp[i], 1.0, int(p.size))
                token, accepted = rejection_step(p, q, proposals[i])
            else:
                token, accepted = _draw(p), False
            if lens is not None:
                lens.capture(mx.where(p > 0, mx.log(p), -mx.inf)[None], mx.array([token]))
        else:
            token = int(sampler(logp).item())
            accepted = i < len(proposals) and token == proposals[i]
        emitted.append(token)
        if not accepted:
            return emitted, i
    raise AssertionError("A DFlash verification block must end with a target token")


class Session:
    def __init__(self, model, draft, cache, prompt, *, max_new, step, stop, sampler, processors,
                 greedy, temperature, top_k, stats, eos=(), lens=None, legacy_kv=(None, 64, 0), block_tokens=None):
        from dflash_mlx.draft_backend import EagerDraftBackend
        from dflash_mlx.engine.config import resolve_draft_window
        from dflash_mlx.engine.spec_epoch import _AdaptiveBlockPolicy

        self.target, self.draft = model, draft
        self.cache = recurrent_cache(model, cache, draft.ops)
        self.verify_rows = None
        if any(getattr(entry, "codec", None) == "affine"
               and entry.kbits == entry.vbits == 4 and not entry.window for entry in self.cache):
            from . import dflash_affine

            if dflash_affine.install(model):
                self.verify_rows = dflash_affine.verification
        self.prompt = prompt
        self.stats = stats
        self.step, self.stop, self.max_new = step, stop, max_new
        self.sampler, self.processors, self.lens = sampler, processors, lens
        self.greedy, self.eos = greedy, set(eos)
        self.temperature, self.top_k = temperature, top_k
        self.legacy_kv = legacy_kv
        self.backend = EagerDraftBackend()
        self.layers = list(draft.model.target_layer_ids)
        self.capture = {i + 1 for i in self.layers}
        sink, window = resolve_draft_window(None, draft.model)
        self.dcache = self.backend.make_cache(draft_model=draft.model, sink_size=sink, window_size=window)
        self.block = min(int(draft.model.block_size), block_tokens or int(draft.model.block_size))
        self.stats.update(rounds=0, drafted=0, accepted=0, rejected_rounds=0,
                          block_tokens=self.block, verify_widths={})
        self.policy = None if block_tokens else _AdaptiveBlockPolicy.from_runtime(
            runtime_config=SimpleNamespace(verify_mode="adaptive"), effective_block_tokens=self.block,
            verify_len_cap=self.block, prompt_len=len(prompt),
        )
        self.context = None
        self.cached_tokens = 0
        self.first = None

    def _context(self, captured, kept=None):
        feature = self.draft.ops.extract_context_feature(captured, self.layers)
        return self.draft.model.project_target_hidden(feature[:, :kept])

    def _quantize_legacy(self):
        from mlx_lm.generate import maybe_quantize_kv_cache

        bits, group, start = self.legacy_kv
        maybe_quantize_kv_cache(self.cache, start, group, bits)

    def prefill(self):
        import mlx.core as mx

        from .spec import _eval_cache

        # Leave the final input token in its own forward, as plain generate_step
        # does. In particular, delayed KV compression sees the same call sizes.
        prefix = len(self.prompt) - 1
        spans = [(i, min(i + self.step, prefix)) for i in range(0, prefix, self.step)]
        for i, end in [*spans, (prefix, len(self.prompt))]:
            if self.stop():
                return False
            logits, captured = self.draft.ops.forward_with_hidden_capture(
                self.target, input_ids=mx.array(self.prompt[i:end])[None], cache=self.cache,
                capture_layer_ids=self.capture, logits_last_only=True,
            )
            self._quantize_legacy()
            self.context = self._context(captured)
            self.cached_tokens = end
            if end < len(self.prompt):
                self.backend.advance_context(draft_model=self.draft.model, draft_cache=self.dcache,
                                             draft_context=self.context)
                mx.eval([arr for cache in self.dcache for arr in (cache.keys, cache.values) if arr is not None])
            _eval_cache(self.cache, self.context)
        self.first = self.sampler(_logp(logits[:, -1], self.prompt, self.processors))
        return True

    def generate(self):
        import mlx.core as mx

        from .spec import _eval_cache

        if not self.max_new or self.stop():
            return
        token = int(self.first.item())
        yield token, False
        if token in self.eos:
            return
        history = self.prompt + [token]
        remaining = self.max_new - 1
        mask = mx.full((self.block - 1,), int(self.draft.model.mask_token_id), dtype=mx.uint32)
        sampled = not self.greedy and getattr(self.sampler, "_bistro_probs_fn", None) is not None
        verify_widths = self.stats["verify_widths"]
        while remaining > 0 and not self.stop():
            cycle_start = time.perf_counter_ns()
            bits, _, start = self.legacy_kv
            limit = self.policy.block_limit() if self.policy is not None else self.block
            width = block_width(self.cache, self.cached_tokens, min(limit, remaining), bits, start)
            y = mx.array([history[-1]], dtype=mx.uint32)
            qi = qp = None
            if width > 1:
                draft_ids, qi, qp = _propose(self.backend, self.target, self.draft, self.dcache, y,
                                             self.context, width, mask,
                                             self.temperature if sampled else 0.0, self.top_k)
                inputs = mx.concatenate([y, draft_ids.astype(mx.uint32)])
                armed = arm_cache(self.cache)
            else:
                self.backend.advance_context(draft_model=self.draft.model, draft_cache=self.dcache,
                                             draft_context=self.context)
                inputs, armed = y, None
            verify = self.draft.ops.verify_block
            verify_args = dict(target_model=self.target, verify_ids=inputs[None],
                               target_cache=self.cache, capture_layer_ids=self.capture)
            if self.verify_rows is not None and width > 1:
                with self.verify_rows():
                    logits, features = verify(**verify_args)
            else:
                logits, features = verify(**verify_args)
            out, accepted = _verify(logits[0], inputs[1:], qi, qp, history,
                                    self.sampler, self.processors, self.greedy, self.lens)
            keep = accepted + 1
            self.context = self._context(features, keep)
            if armed is not None:
                commit_cache(armed, width, keep)
            self._quantize_legacy()
            self.cached_tokens += keep
            _eval_cache(self.cache, self.context)
            if self.policy is not None and width == limit:
                self.policy.record(block_len=width, acceptance_len=accepted,
                                   cycle_cost_ns=time.perf_counter_ns() - cycle_start)
            self.stats["rounds"] += 1
            self.stats["drafted"] += width - 1
            self.stats["rejected_rounds"] += int(accepted < width - 1)
            verify_widths[width] = verify_widths.get(width, 0) + 1
            for i, token in enumerate(out):
                if self.stop():
                    return
                if i < accepted:
                    self.stats["accepted"] += 1
                yield token, i < accepted
                if token in self.eos:
                    return
            history.extend(out)
            remaining -= len(out)
