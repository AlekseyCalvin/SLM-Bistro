"""Attention for any torch model, on MPS first.

torch ≥ 2.13 runs `F.scaled_dot_product_attention` on MPS as a fused kernel (with native GQA), 7–12× faster than eager
attention at 2k–8k tokens, with a backward pass (bench/bench_mps_attention.py). What is left slow is code that never
reaches it, so this module adds three layers:

- `bistro`, a transformers attention implementation: SDPA as transformers runs it, falling back to `exact` for what
  SDPA cannot express (logit softcap, attention sinks, `output_attentions`) and on any kernel error.
- `accelerate_remote(model)`: remote-code modules that call their own module-level `eager_attention_forward` get a
  verified SDPA twin. On the first call per shape both run; the twin is kept only if the outputs match.
- `install_sdpa_guard()`: a failing SDPA call (unsupported op, out of memory) is retried with `exact`.

`exact` is eager attention computed in query blocks (scores bounded to about 64 MB per block), with grouped heads
instead of repeated K/V, float32 softmax, additive or boolean masks, softcap, sinks, and fully masked rows set to 0.
"""
from __future__ import annotations

import math
import sys
import threading

import torch
import torch.nn.functional as F

from bistro.telemetry import log_space

NAME = "bistro"
_SDPA = F.scaled_dot_product_attention
_NOTED: set[str] = set()
_LOCK = threading.Lock()
STATS = {"sdpa": 0, "exact": 0, "fallback": 0, "remote_sdpa": 0, "remote_kept": 0, "fused_kv": 0, "umfa": 0, "umfa_int8": 0, "umfa_int4": 0}


def _note(key: str, msg: str):
    with _LOCK:
        if key in _NOTED:
            return
        _NOTED.add(key)
    log_space("ATTN", msg)


def _group_mask(m: torch.Tensor, hkv: int, g: int) -> torch.Tensor:
    """[B|1, H|1, Lq, Lk] → broadcastable to grouped scores [B, Hkv, g, Lq, Lk]."""
    if m.dim() == 2:
        m = m[None, None]
    if m.shape[1] == 1:
        return m[:, :, None]
    return m.reshape(m.shape[0], hkv, g, *m.shape[-2:])


def exact(q, k, v, mask=None, scale=None, causal=False, softcap=None, sinks=None, dropout=0.0, training=False,
          return_weights=False, block=None):
    """[B, Hq, Lq, D] × [B, Hkv, Lk, D] → ([B, Hq, Lq, Dv], weights or None). `causal` is top-left aligned like
    torch's SDPA (row i sees keys ≤ i); masks follow SDPA too (bool: True = attend; float: added to the scores)."""
    B, Hq, Lq, D = q.shape
    Hkv, Lk, Dv = k.shape[1], k.shape[2], v.shape[-1]
    g = Hq // Hkv
    scale = scale if scale is not None else 1.0 / math.sqrt(D)
    qg = q.reshape(B, Hkv, g, Lq, D)
    kt, vv = k[:, :, None].transpose(-1, -2), v[:, :, None]
    gm = _group_mask(mask, Hkv, g) if mask is not None else None
    if block is None:
        block = max(1, min(Lq, (64 << 20) // max(1, B * Hq * Lk * 4)))
    sk = None
    if sinks is not None:
        sk = sinks.reshape(1, Hkv, g, 1, 1).float()
    outs, ws = [], []
    cols = torch.arange(Lk, device=q.device) if causal else None
    for i in range(0, Lq, block):
        s = (qg[..., i:i + block, :] @ kt).float() * scale
        if softcap:
            s = torch.tanh(s / softcap) * softcap
        if gm is not None:
            m = gm[..., i:i + block, :] if gm.shape[-2] != 1 else gm
            s = s.masked_fill(~m, float("-inf")) if m.dtype == torch.bool else s + m.float()
        if causal:
            rows = torch.arange(i, i + s.shape[-2], device=q.device)
            s = s.masked_fill(cols[None, :] > rows[:, None], float("-inf"))
        if sk is not None:
            p = torch.cat([s, sk.expand(*s.shape[:-1], 1)], -1).softmax(-1)[..., :-1]
        else:
            p = s.softmax(-1)
        p = p.nan_to_num(0.0)
        if dropout and training:
            p = F.dropout(p, dropout, training=True)
        outs.append(p.to(v.dtype) @ vv)
        if return_weights:
            ws.append(p.to(q.dtype))
    out = torch.cat(outs, -2).reshape(B, Hq, Lq, Dv)
    w = torch.cat(ws, -2).reshape(B, Hq, Lq, Lk) if return_weights else None
    return out, w


# --------------------------------------------------------------------------------------------- transformers: `bistro`
def bistro_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, softcap=None, s_aux=None,
                     **kwargs):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    want_w = bool(kwargs.get("output_attentions"))
    if getattr(key, "_bistro_fused_paged", None) is not None or getattr(key, "_bistro_paged_layer", None) is not None:
        # the paged cache's markers (fused decode, spilled pages); only standard-attention families set them
        from .engine.torch_paged import _paged_sdpa
        return _paged_sdpa(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kwargs)
    fused_layer = getattr(key, "_bistro_fused_layer", None)
    if fused_layer is not None and softcap is None and s_aux is None and not want_w:
        causal = bool(getattr(module, "is_causal", True))
        out = fused_layer.attend(query, attention_mask=attention_mask, scaling=scaling, is_causal=causal, **kwargs)
        STATS["fused_kv"] = STATS.get("fused_kv", 0) + 1
        return out.transpose(1, 2).contiguous(), None
    if softcap is None and s_aux is None and not want_w:
        try:
            out = sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling,
                                         **kwargs)
            STATS["sdpa"] += 1
            return out
        except (RuntimeError, NotImplementedError, ValueError) as e:
            STATS["fallback"] += 1
            _note(f"sdpa:{type(module).__name__}", f"SDPA failed in {type(module).__name__} "
                  f"({type(e).__name__}: {str(e)[:120]}); using exact attention")
    mask = attention_mask
    if mask is not None and mask.shape[-1] != key.shape[-2]:
        mask = mask[..., : key.shape[-2]]
    causal = mask is None and query.shape[2] > 1 and getattr(module, "is_causal", True)
    out, w = exact(query, key, value, mask=mask, scale=scaling, causal=causal, softcap=softcap, sinks=s_aux,
                   dropout=dropout, training=module.training, return_weights=want_w)
    STATS["exact"] += 1
    return out.transpose(1, 2).contiguous(), w


def register() -> bool:
    try:
        from transformers import AttentionInterface
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask
    except Exception:
        return False
    AttentionInterface.register(NAME, bistro_attention)
    ALL_MASK_ATTENTION_FUNCTIONS.register(NAME, sdpa_mask)
    try:
        from .kernels import mfa
        for impl_name, fn in mfa.IMPLEMENTATIONS.items():
            AttentionInterface.register(impl_name, fn)
            ALL_MASK_ATTENTION_FUNCTIONS.register(impl_name, sdpa_mask)
    except Exception:
        pass
    return True


# ------------------------------------------------------------------------------------ per-model tuning, by measurement
PROBE_TEXT = ("A refrigerator does not make cold; it moves heat. A compressor squeezes a refrigerant gas until it is "
              "hot, and the hot gas sheds that heat through the coils at the back of the cabinet. The cooled liquid "
              "then passes through a narrow valve into the evaporator, where the pressure drops and the liquid boils.")
# Qwen2.5-0.5B bf16 on MPS, against eager: correct SDPA KL 0.014 (rows ≤ 0.019); padding ignored 0.45 (row 0.90);
# causal mask dropped 6.1. Accept below these:
KL_MEAN, KL_ROW = 0.08, 0.12


def _cache_file():
    from . import paths
    return paths.SETTINGS_DIR / "attention.json"


def _cache() -> dict:
    try:
        import json
        return json.loads(_cache_file().read_text())
    except Exception:
        return {}


def _remember(key: str, choice: str) -> None:
    from . import statefiles
    statefiles.update(_cache_file(), lambda old: {**(old if isinstance(old, dict) else {}), key: choice})


def _set(model, impl: str) -> bool:
    try:
        model.set_attn_implementation(impl)
        return str(model.config._attn_implementation) == impl
    except Exception:
        return False


def _logits(out):
    lg = getattr(out, "logits", None)
    return lg if lg is not None else out[0]


def _probe(model, tok, dev, L=64):
    vocab = int(getattr(model.config, "vocab_size", 0) or getattr(getattr(model.config, "text_config", None), "vocab_size", 0) or 32000)
    ids = None
    if tok is not None:
        try:
            ids = tok(PROBE_TEXT, return_tensors="pt", add_special_tokens=False).input_ids[0][:L]
        except Exception:
            ids = None
    if ids is None or len(ids) < 16:
        ids = torch.randint(min(100, vocab // 2), vocab - 1, (L,), generator=torch.Generator().manual_seed(0))
    L = len(ids)
    pad = next((t for t in (getattr(tok, "pad_token_id", None), getattr(tok, "eos_token_id", None)) if isinstance(t, int)), 0)
    cut = L // 4
    row2 = torch.cat([torch.full((cut,), pad, dtype=ids.dtype), ids[: L - cut]])
    am = torch.ones(2, L, dtype=torch.long)
    am[1, :cut] = 0
    return torch.stack([ids, row2]).to(dev), am.to(dev), cut


def _sync(dev):
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


def _timed(model, dev, ids, pad_id) -> tuple[float, float]:
    """Seconds for a 256-token prefill and for 8 decoded tokens after a 32-token prompt."""
    import time
    long = ids[:1].repeat(1, max(1, 256 // ids.shape[1]))[:, :256]
    with torch.inference_mode():
        model(long)
        _sync(dev)
        t = time.perf_counter()
        model(long)
        _sync(dev)
        pre = time.perf_counter() - t
        try:
            model.generate(long[:, :32], max_new_tokens=8, min_new_tokens=8, do_sample=False, pad_token_id=pad_id)
            _sync(dev)
            t = time.perf_counter()
            model.generate(long[:, :32], max_new_tokens=8, min_new_tokens=8, do_sample=False, pad_token_id=pad_id)
            _sync(dev)
            dec = time.perf_counter() - t
        except Exception:
            dec = 0.0
    return pre, dec


# A 256-token probe can favour eager attention, whose score matrix grows with the square of the context: on MPS a
# Qwen2.5-0.5B load tuned that way grew to 15 GB and swapped at 32K. So implementations are also timed on one long
# prefill, with the allocator growth it causes; the length fits a time budget, so large models on CPU stay quick to tune.
LONG_TOKENS, LONG_BUDGET_S = 2048, 20.0


def _allocated(dev) -> int:
    if dev.type == "mps":
        return int(torch.mps.driver_allocated_memory())
    if dev.type == "cuda":
        return int(torch.cuda.max_memory_allocated())
    return 0


def _long_length(model, prefill_256: float, count: int) -> int:
    cfg = getattr(model, "config", None)
    limit = int(getattr(cfg, "max_position_embeddings", 0) or getattr(getattr(cfg, "text_config", None), "max_position_embeddings", 0) or LONG_TOKENS)
    n = min(LONG_TOKENS, limit)
    while n >= 512 and prefill_256 * n / 256 * count > LONG_BUDGET_S:
        n //= 2
    return n if n >= 512 else 0


def _long_kwargs(model):
    import inspect

    kwargs = {"use_cache": False}
    try:
        if "logits_to_keep" in inspect.signature(model.forward).parameters:
            kwargs["logits_to_keep"] = 1
    except (TypeError, ValueError):
        pass
    return kwargs


def _timed_long(model, dev, ids, n) -> tuple[float, int]:
    """Seconds for one n-token prefill and allocator growth in bytes."""
    import time

    long = ids[:1].repeat(1, n // ids.shape[1] + 1)[:, :n]
    kwargs = _long_kwargs(model)
    with torch.inference_mode():
        if dev.type == "mps":
            torch.mps.empty_cache()
        elif dev.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        _sync(dev)
        before = _allocated(dev)
        t = time.perf_counter()
        model(long, **kwargs)
        _sync(dev)
        seconds = time.perf_counter() - t
        grown = max(0, _allocated(dev) - before)
    if dev.type == "mps":
        torch.mps.empty_cache()
    return seconds, grown


def _family(model, settings, sample):
    from .kernel_chooser import measure_family

    return measure_family(model, settings, lambda m: str(m.config._attn_implementation), _set, sample)


def _perf_path(key, choice):
    import hashlib

    digest = hashlib.sha256(f"{key}|{choice}".encode()).hexdigest()
    return _cache_file().parent / "attention-performance" / f"{digest}.json"


def _perf_metrics(model, key, choice, *, short=None, long=None, reference=None, ids=None, n=None):
    """Attach a shared receipt. Old cache hits have no phase timings."""
    import json

    model._bistro_attention_perf = None
    path = _perf_path(key, choice)
    if short is None:
        try:
            model._bistro_attention_perf = json.loads(path.read_text())
        except (OSError, ValueError):
            pass
        return
    if choice not in short or reference not in short:
        return
    try:
        from .kernel_chooser import phase_accounts
        from .perf import machine, workload
        from .tuner import _atomic_write_bytes

        p = next(model.parameters())
        dev, dtype = p.device.type, str(p.dtype).removeprefix("torch.")
        facts = machine.load(dev, _cache_file().parent)
        stats = workload.torch_checkpoint(model, {"format": "full"}, dev, dtype)
        length = min(256, ids.shape[1] * max(1, 256 // ids.shape[1]))
        syncs = int(dev in ("mps", "cuda"))
        prefill = workload.checkpoint(*stats, phase="prefill", tokens=length, context=0,
                                      precision=dtype, syncs=syncs, sync_kind="queue_fence",
                                      write_cache=bool(getattr(model.config, "use_cache", True)))
        shared = [("Short prefill", "prefill", length, 0, "Warm synchronized forward", prefill,
                   {"syncs": syncs, "target_passes": 1, "launched_tokens": length})]
        if short[choice][1] > 0 and short[reference][1] > 0:
            prompt = min(length, 32)
            work = None
            counts = {"syncs": syncs}
            note = "Eight emitted tokens including prompt prefill"
            if getattr(getattr(model, "generation_config", None), "use_cache", True):
                stages = [
                    workload.checkpoint(*stats, phase="prefill", tokens=prompt, context=0, precision=dtype,
                                        output_rows=1, syncs=0),
                    workload.checkpoint(*stats, phase="decode", tokens=7, context=prompt, precision=dtype,
                                        syncs=syncs, sync_kind="queue_fence"),
                ]
                note = f"{prompt} prompt tokens and seven cached forward steps emit eight tokens"
                work = {"phase": "decode", "tokens": 8, "stages": stages, "source": note}
            shared.append(("Short generation", "decode", 8, 1, note, work, counts))
        receipt = {"machine": facts, "label": choice, "reference": reference, "windows": {},
                   "workloads": {}}
        for label, phase, units, index, source, work, counts in shared:
            receipt["workloads"][label] = work
            receipt["windows"][label] = {
                name: phase_accounts(dict(phase=phase, tokens=units, wall_s=short[arm][index], counts=counts,
                                          source=source + ". Sync count covers the explicit end fence."),
                                     work, facts)[phase]
                for name, arm in (("before", reference), ("after", choice))
            }
        if long and n and choice in long and reference in long:
            work = workload.checkpoint(*stats, phase="prefill", tokens=n, context=0, precision=dtype,
                                       output_rows=_long_kwargs(model).get("logits_to_keep", n), write_cache=False,
                                       syncs=syncs, sync_kind="queue_fence")
            receipt["workloads"]["Long prefill"] = work
            rec = receipt["windows"]["Long prefill"] = {}
            for label, arm in (("before", reference), ("after", choice)):
                rec[label] = phase_accounts(dict(phase="prefill", tokens=n, wall_s=long[arm][0],
                                                  counts={"syncs": syncs, "target_passes": 1, "launched_tokens": n},
                                                  source="One prefill with use_cache=False"), work, facts)["prefill"]
                rec[label]["allocator_growth_bytes"] = long[arm][1]
        model._bistro_attention_perf = receipt
        path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_bytes(path, json.dumps(receipt, allow_nan=False).encode())
    except (OSError, ValueError, RuntimeError, TypeError, AttributeError, StopIteration):
        pass


def tune_v2(
    model,
    tok=None,
    key: str = "",
    *,
    profile="standard",
    budget_s: float = 20.0,
    cache=None,
    reselect_only: bool = False,
    include_mfa_probe: bool = False,
) -> dict:
    """Perturbation-gated, evidence-cached fork of `tune()` powered by `bistro_local.tuner`.

    - Evaluates every attention candidate against eager (or the model's current impl) using the
      storage-resolution perturbation yardstick `r = sqrt(error_power / step_power_T) <= alpha`
      (plus KL and top-1 diagnostics recorded alongside in raw evidence).
    - Persists atomic evidence in `KernelCache` so switching `profile` (`standard`, `strict`,
      `tight`, `bit_exact`) calls `reselect()` with zero re-timing, while also keeping
      `attention.json` updated for legacy readers.
    - When `include_mfa_probe=True` on MPS, tests UMFA in an isolated child process before
      considering `umfa*` candidates so off-queue MPS assertions cannot kill the server.
    """
    from . import tuner

    cfg = getattr(model, "config", None)
    cur = str(getattr(cfg, "_attn_implementation", "") or "")
    model._bistro_attention_perf = None
    rep = {"was": cur or "model's own", "chose": cur or "model's own", "checked": {}, "why": "", "tuner": "v2"}
    if not cur or not hasattr(model, "set_attn_implementation") or cur.startswith(("flash", "paged")):
        rep["why"] = "the model has no switchable attention; it runs its own (remote eager functions get verified SDPA twins)"
        return rep
    try:
        p = next(model.parameters())
    except StopIteration:
        return rep

    dev, dt = p.device, p.dtype
    prof = tuner.resolve_profile(profile)
    kc = cache if cache is not None else tuner.KernelCache()
    base_key = "|".join([
        key or str(getattr(cfg, "_name_or_path", "")),
        str(getattr(cfg, "_commit_hash", "") or ""),
        type(model).__name__,
        dev.type,
        str(dt).replace("torch.", ""),
        "long",
    ])
    ev_key = f"attn_v2|{base_key}"

    existing = kc.load_choice(ev_key)
    if existing is not None:
        chosen_rec = existing if existing.profile == prof else kc.reselect(ev_key, prof)
        if chosen_rec is not None and (chosen_rec.winner_id == cur or _set(model, chosen_rec.winner_id)):
            _remember(base_key, chosen_rec.winner_id)
            rep.update(
                chose=chosen_rec.winner_id,
                why=f"cached evidence ({chosen_rec.reason})",
                profile=prof.name,
                reselected=(existing.profile != prof),
            )
            _perf_metrics(model, ev_key, chosen_rec.winner_id)
            return rep
    if reselect_only:
        rep["why"] = "no cached evidence available to reselect"
        return rep

    was_training = model.training
    model.eval()
    try:
        import time
        t_start = time.perf_counter()
        ids, am, cut = _probe(model, tok, dev)
        pad_id = int(ids[1, 0])

        def raw_logits(impl: str):
            if impl != str(model.config._attn_implementation) and not _set(model, impl):
                return None
            with torch.inference_mode():
                return _logits(model(ids, attention_mask=am))[:, cut:].contiguous()

        ref_name = "eager" if (cur == "eager" or _set(model, "eager")) else cur
        if ref_name != "eager":
            _set(model, cur)
        ref_lg = raw_logits(ref_name)
        if ref_lg is None or not torch.isfinite(ref_lg).all():
            _set(model, cur)
            rep["why"] = (f"the reference ({ref_name}) gives non-finite logits in {str(dt).replace('torch.', '')}; "
                          "attention left unchanged (try bfloat16)")
            return rep
        ref_lp = ref_lg.float().log_softmax(-1)
        ref_top1 = ref_lg.argmax(-1)

        candidates = [ref_name, NAME, "sdpa"]
        if dev.type == "mps":
            try:
                from .kernels import mfa
                if include_mfa_probe:
                    verdict = mfa.probe_safe(cache=kc)
                    rep["mfa_probe"] = verdict
                    if verdict.get("ok"):
                        candidates.extend(["umfa", "umfa_int8", "umfa_int4"])
                elif mfa.is_available():
                    candidates.extend(["umfa", "umfa_int8", "umfa_int4"])
            except Exception:
                pass
        candidates.append(cur)

        ev_list: list[tuner.CandidateEvidence] = []
        prefill_times: dict[str, float] = {}
        ok_impls: list[str] = [ref_name]
        observations: dict[str, tuner.NumericalObservation] = {
            ref_name: tuner.compare_outputs(ref_lg, ref_lg, governing_dtype=dt, extra={"kl_mean": 0.0, "kl_row": 0.0, "top1_agree": 1.0})
        }

        for impl in dict.fromkeys(candidates):
            if impl == ref_name:
                continue
            try:
                cand_lg = raw_logits(impl)
            except Exception as exc:
                rep["checked"][impl] = f"failed ({type(exc).__name__})"
                ev_list.append(tuner.CandidateEvidence(id=impl, failed=True, error=f"{type(exc).__name__}: {str(exc)[:140]}"))
                continue
            if cand_lg is None:
                rep["checked"][impl] = "not accepted"
                ev_list.append(tuner.CandidateEvidence(id=impl, failed=True, error="not accepted by model"))
                continue
            cand_lp = cand_lg.float().log_softmax(-1)
            kl = (ref_lp.exp() * (ref_lp - cand_lp)).sum(-1).nan_to_num(1e9)
            kl_mean = float(kl.mean())
            kl_row = float(kl.mean(-1).max())
            top1_agree = float((cand_lg.argmax(-1) == ref_top1).float().mean())
            obs = tuner.compare_outputs(
                ref_lg,
                cand_lg,
                governing_dtype=dt,
                extra={"kl_mean": kl_mean, "kl_row": kl_row, "top1_agree": top1_agree},
            )
            observations[impl] = obs
            good, why_obs = tuner.admit(obs, prof)
            rep["checked"][impl] = f"r={obs.ratio:.2g}, KL={kl_mean:.3f}" + ("" if good else f" ✗ ({why_obs})")
            if good:
                ok_impls.append(impl)
            else:
                ev_list.append(tuner.CandidateEvidence(id=impl, observation=obs, latency_ms=None))

        # Time reference + all observed (finite) candidates so strict->relaxed reselect has timings too
        timed_targets = list(dict.fromkeys([*ok_impls, *[k for k, o in observations.items() if o.layout_match and o.nonfinite_exact]]))
        short_ms: dict[str, float] = {}
        short = _family(model, timed_targets, lambda _: _timed(model, dev, ids, pad_id))
        for impl, (pre, dec) in short.items():
            prefill_times[impl] = pre
            short_ms[impl] = (pre + dec) * 1e3
            rep["checked"][impl] = rep["checked"].get(impl, "reference") + f" · {short_ms[impl]:.0f} ms"

        long_res: dict[str, tuple[float, int]] = {}
        remaining_s = budget_s - (time.perf_counter() - t_start)
        if len(timed_targets) > 1 and prefill_times and remaining_s > 0.5:
            n = _long_length(model, max(prefill_times.values()), len(timed_targets))
            while n >= 512 and max(prefill_times.values()) * (n / 256.0) * len(timed_targets) > remaining_s:
                n //= 2
            if n >= 512:
                def sample(impl):
                    if time.perf_counter() - t_start >= budget_s:
                        return None
                    try:
                        return _timed_long(model, dev, ids, n)
                    except Exception as exc:
                        rep["checked"][impl] += f" · {n} tokens failed ({type(exc).__name__})"
                        return None
                long_res = {impl: result for impl, result in _family(model, timed_targets, sample).items()
                            if result is not None}
                for k, (sec, grown) in long_res.items():
                    rep["checked"][k] += f" · {n} tokens {sec * 1e3:.0f} ms" + (f", +{grown >> 20} MB" if grown else "")
                if long_res:
                    rep["long_tokens"] = n

        # Build complete evidence rows (replaces un-timed placeholders)
        ev_by_id = {e.id: e for e in ev_list}
        for impl in timed_targets:
            if impl in long_res:
                lat_ms = long_res[impl][0] * 1e3
                mem_b = int(long_res[impl][1])
            else:
                lat_ms = short_ms[impl]
                mem_b = 0
            ev_by_id[impl] = tuner.CandidateEvidence(
                id=impl,
                is_reference=(impl == ref_name),
                latency_ms=lat_ms,
                memory_bytes=mem_b,
                observation=observations[impl],
                extra={"short_ms": short_ms[impl]},
            )

        ev_rec = tuner.EvidenceRecord(
            key=ev_key,
            reference_id=ref_name,
            candidates=list(ev_by_id.values()),
            promoted_chain=[c.id for c in sorted((e for e in ev_by_id.values() if e.latency_ms is not None), key=lambda e: -(e.latency_ms or 0.0))],
            tie_prefer=[NAME, "sdpa"],
            max_memory_factor=2.0 if long_res else 1.0,
            max_memory_overhead_bytes=(128 << 20) if long_res else None,
        )
        choice = kc.save(ev_rec, prof, near_factor=1.05)
        _set(model, choice.winner_id)
        _remember(base_key, choice.winner_id)
        rep.update(
            chose=choice.winner_id,
            why=choice.reason,
            profile=prof.name,
            evidence_digest=choice.evidence_digest,
        )
        _perf_metrics(model, ev_key, choice.winner_id, short=short, long=long_res, n=rep.get("long_tokens"),
                      reference=ref_name, ids=ids)
    except Exception as e:
        _set(model, cur)
        rep["why"] = f"tuning skipped ({type(e).__name__}: {str(e)[:120]})"
    finally:
        model.train(was_training)
    return rep


def tune(model, tok=None, key: str = "") -> dict:
    """Measure, don't guess: the model's own eager attention (or its current one, if it takes no other) is the
    reference; every implementation the model accepts is checked against it on a probe with a left-padded row, and
    the fastest whose token distributions match (mean KL ≤ KL_MEAN, every row ≤ KL_ROW) is kept. The choice is cached
    per model, revision, device and dtype. Returns a report.

    Set `BISTRO_TUNER=v2` to opt into the perturbation-gated, evidence-cached `tune_v2()` fork.
    """
    import os
    if os.environ.get("BISTRO_TUNER", "").strip().lower() == "v2":
        prof = os.environ.get("BISTRO_TUNER_PROFILE", "standard")
        return tune_v2(model, tok=tok, key=key, profile=prof)
    cfg = getattr(model, "config", None)
    cur = str(getattr(cfg, "_attn_implementation", "") or "")
    model._bistro_attention_perf = None
    rep = {"was": cur or "model's own", "chose": cur or "model's own", "checked": {}, "why": ""}
    if not cur or not hasattr(model, "set_attn_implementation") or cur.startswith(("flash", "paged")):
        rep["why"] = "the model has no switchable attention; it runs its own (remote eager functions get verified SDPA twins)"
        return rep
    try:
        p = next(model.parameters())
    except StopIteration:
        return rep
    dev, dt = p.device, p.dtype
    key = "|".join([key or str(getattr(cfg, "_name_or_path", "")), str(getattr(cfg, "_commit_hash", "") or ""),
                    type(model).__name__, dev.type, str(dt).replace("torch.", ""), "long"])   # "long": chosen with the long probe
    hit = _cache().get(key)
    if hit and (hit == cur or _set(model, hit)):
        rep.update(chose=hit, why="cached measurement")
        _perf_metrics(model, key, hit)
        return rep
    was_training = model.training
    model.eval()
    try:
        ids, am, cut = _probe(model, tok, dev)
        pad_id = int(ids[1, 0])

        def lp(impl):
            if impl != str(model.config._attn_implementation) and not _set(model, impl):
                return None
            with torch.inference_mode():
                return _logits(model(ids, attention_mask=am))[:, cut:].float().log_softmax(-1)

        ref_name = "eager" if (cur == "eager" or _set(model, "eager")) else cur
        if ref_name != "eager":
            _set(model, cur)
        ref = lp(ref_name)
        if ref is None or not torch.isfinite(ref).all():
            _set(model, cur)
            rep["why"] = (f"the reference ({ref_name}) gives non-finite logits in {str(dt).replace('torch.', '')}; "
                          "attention left unchanged (try bfloat16)")
            return rep
        ok = {ref_name: 0.0}
        candidates = [NAME, "sdpa"]
        if dev.type == "mps":
            try:
                from .kernels import mfa
                if mfa.is_available():
                    candidates.extend(["umfa", "umfa_int8", "umfa_int4"])
            except Exception:
                pass
        candidates.append(cur)
        for impl in dict.fromkeys(candidates):
            if impl == ref_name:
                continue
            try:
                x = lp(impl)
            except Exception as exc:
                rep["checked"][impl] = f"failed ({type(exc).__name__})"
                continue
            if x is None:
                rep["checked"][impl] = "not accepted"
                continue
            kl = (ref.exp() * (ref - x)).sum(-1).nan_to_num(1e9)
            good = float(kl.mean()) <= KL_MEAN and float(kl.mean(-1).max()) <= KL_ROW
            rep["checked"][impl] = f"KL {float(kl.mean()):.3f}" + ("" if good else " ✗")
            if good:
                ok[impl] = 0.0
        short, long = None, {}
        if len(ok) > 1:
            from .kernel_chooser import pick_latency

            prefill = {}
            short = _family(model, ok, lambda _: _timed(model, dev, ids, pad_id))
            for impl, (prefill[impl], dec) in short.items():
                ok[impl] = prefill[impl] + dec
            rep["checked"].update({k: rep["checked"].get(k, "reference") + f" · {v * 1e3:.0f} ms" for k, v in ok.items()})
            score = dict(ok)
            n = _long_length(model, max(prefill.values()), len(ok))
            if n:
                def sample(impl):
                    try:
                        return _timed_long(model, dev, ids, n)
                    except Exception as exc:   # out of memory at n tokens is itself the answer
                        rep["checked"][impl] += f" · {n} tokens failed ({type(exc).__name__})"
                        return None
                long = {impl: result for impl, result in _family(model, ok, sample).items() if result is not None}
                for k, (sec, grown) in long.items():
                    rep["checked"][k] += f" · {n} tokens {sec * 1e3:.0f} ms" + (f", +{grown >> 20} MB" if grown else "")
                if long:
                    least = min(g for _, g in long.values())
                    # more than twice the smallest allocator growth (plus 128 MB) grows with the square of the context
                    score = {k: sec for k, (sec, grown) in long.items() if grown <= 2 * least + (128 << 20)}
                    rep["long_tokens"] = n
            # within timing noise: `bistro` (also serves attention weights), then `sdpa`, then the fastest
            best = pick_latency(score, (NAME, "sdpa"))
        else:
            best = ref_name
        _set(model, best)
        rep.update(chose=best, why="fastest that matches eager" if ref_name == "eager" else f"fastest that matches {cur}")
        _remember(key, best)
        if short:
            _perf_metrics(model, key, best, short=short, long=long, n=rep.get("long_tokens"),
                          reference=ref_name, ids=ids)
    except Exception as e:
        _set(model, cur)
        rep["why"] = f"tuning skipped ({type(e).__name__}: {str(e)[:120]})"
    finally:
        model.train(was_training)
    return rep


# ------------------------------------------------------------------------------ remote code: verified SDPA for eager
def _sdpa_twin(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    """What a transformers-style `eager_attention_forward` computes, on SDPA (additive mask, GQA without copies)."""
    m = attention_mask
    if m is not None:
        m = m[..., : key.shape[-2]]
        if m.dtype != torch.bool and m.dtype != query.dtype:
            m = m.to(query.dtype)
    gqa = key.shape[1] != query.shape[1]
    out = _SDPA(query, key, value, attn_mask=m, dropout_p=dropout if module.training else 0.0, scale=scaling,
                enable_gqa=gqa)
    return out.transpose(1, 2).contiguous(), None


def _twin_ok(orig, module, query, key, value, mask, kwargs, rows: int = 256) -> bool:
    """Is the SDPA twin at least as close as the original to the original's own float32 result? Checked on the last
    `rows` queries, so a function that computes something other than standard attention is never replaced."""
    q = query[..., -rows:, :]
    m = None if mask is None else mask[..., -q.shape[-2]:, :]
    gold = orig(module, q.float(), key.float(), value.float(), None if m is None else m.float(), **kwargs)[0].float()
    ref = orig(module, q, key, value, m, **kwargs)[0].float()
    twin = _sdpa_twin(module, q, key, value, m, **kwargs)[0].float()
    if not torch.isfinite(twin).all():
        return False
    e_ref, e_twin = float((ref - gold).abs().max()), float((twin - gold).abs().max())
    return e_twin <= 1.5 * e_ref + 1e-4 * max(1.0, float(gold.abs().max()))


def _verified(orig, label):
    choice: dict[tuple, bool] = {}

    def eager_attention_forward(module, query, key, value, attention_mask, *args, **kwargs):
        if args or kwargs.get("output_attentions") or kwargs.get("softcap") is not None or kwargs.get("s_aux") is not None:
            return orig(module, query, key, value, attention_mask, *args, **kwargs)
        sig = (tuple(query.shape[:2]), key.shape[1], query.shape[-1], query.dtype, query.device.type,
               None if attention_mask is None else (attention_mask.dtype, attention_mask.dim()), module.training)
        ok = choice.get(sig)
        if ok is None:
            ref = orig(module, query, key, value, attention_mask, **kwargs)
            try:
                ok = (not module.training) and _twin_ok(orig, module, query, key, value, attention_mask, kwargs)
            except Exception:
                ok = False
            choice[sig] = ok
            STATS["remote_sdpa" if ok else "remote_kept"] += 1
            _note(f"remote:{label}:{ok}", f"{label}: eager attention {'→ SDPA (verified)' if ok else 'kept (twin differed)'}")
            return ref
        return _sdpa_twin(module, query, key, value, attention_mask, **kwargs) if ok else \
            orig(module, query, key, value, attention_mask, **kwargs)

    eager_attention_forward._bistro_orig = orig
    return eager_attention_forward


def accelerate_remote(model) -> int:
    """Wrap `eager_attention_forward` in the model's own (non-transformers) modules; returns how many were wrapped."""
    n = 0
    for name in {type(m).__module__ for m in model.modules()}:
        mod = sys.modules.get(name)
        if mod is None or name.startswith(("transformers.", "torch.")):
            continue
        fn = getattr(mod, "eager_attention_forward", None)
        if callable(fn) and not hasattr(fn, "_bistro_orig"):
            setattr(mod, "eager_attention_forward", _verified(fn, name.rsplit(".", 1)[-1]))
            n += 1
    return n


# --------------------------------------------------------------------------------------------- global SDPA guard
def _guarded_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False,
                  **kw):
    if torch.compiler.is_compiling():
        return _SDPA(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale,
                     enable_gqa=enable_gqa, **kw)
    try:
        return _SDPA(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale,
                     enable_gqa=enable_gqa, **kw)
    except (RuntimeError, NotImplementedError) as e:
        if kw or query.dim() != 4 or (key.shape[1] != query.shape[1] and not enable_gqa):
            raise
        STATS["fallback"] += 1
        _note(f"guard:{tuple(query.shape[1:])}:{query.dtype}", f"SDPA {tuple(query.shape)} {query.dtype} failed "
              f"({type(e).__name__}: {str(e)[:120]}); using exact attention")
        return exact(query, key, value, mask=attn_mask, scale=scale, causal=is_causal, dropout=dropout_p,
                     training=dropout_p > 0)[0]


def install_sdpa_guard():
    if F.scaled_dot_product_attention is not _guarded_sdpa:
        F.scaled_dot_product_attention = _guarded_sdpa
        torch.nn.functional.scaled_dot_product_attention = _guarded_sdpa


def install() -> bool:
    install_sdpa_guard()
    return register()
