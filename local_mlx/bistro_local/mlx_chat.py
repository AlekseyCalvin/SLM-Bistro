"""`stream_response` for the local edition: same signature and yields as `bistro.chat.stream_response`
(display history, raw history, status, telemetry bar). Torch runtimes run Bistro's own function; MLX runs here, on
the MLX thread: KV-tier lookup, chunked prefill, then plain decoding, prompt lookup decoding or draft-model
speculation, with the same stop-string rules and throttled UI updates."""
from __future__ import annotations

import copy
import os
import queue
import time
from typing import Any

import mlx.core as mx

from bistro import chat as _chat
from bistro.chat import STOP_EVENT, build_prompt, rebuild_display_history
from bistro.config import DEFAULT_STOP_STRINGS
from bistro.telemetry import log_space

from . import llama_local as LL
from . import macmon
from .dual import DUAL, is_mlx_mode, torch_mode
from .kv_tiers import KV
from . import offload
from .mlx_engine import (EXEC, MLX, MS, MLXBundle, _lookup, _make_cache, apply_memory_limits, can_rollback_cache,
                         cfg_processor, min_tokens_processor, no_repeat_ngram_processor, spec_generate,
                         typical_processor)

_TORCH_STREAM = _chat.stream_response
LAST: dict[str, Any] = {}


def _eos_ids(b: MLXBundle) -> list[int]:
    ids = set(int(i) for i in (getattr(b.wrapper, "eos_token_ids", None) or []))
    tok = b.tokenizer
    if isinstance(getattr(tok, "eos_token_id", None), int):
        ids.add(tok.eos_token_id)
    vocab = tok.get_vocab() if hasattr(tok, "get_vocab") else {}
    for s in ("<|im_end|>", "<|eot_id|>", "<end_of_turn>", "<|end_of_text|>", "<|endoftext|>", "<|eos|>", "</s>", "<eos>"):
        if s in vocab:
            ids.add(int(vocab[s]))
    return sorted(ids)


def _apply_stops(partial_raw: str, stop_words: list[str]) -> tuple[str, bool]:
    """Bistro's rule: hard special tokens stop anywhere; conversational markers only outside an open <think>."""
    in_think = "<think>" in partial_raw and "</think>" not in partial_raw
    region = partial_raw.split("</think>")[-1] if "</think>" in partial_raw else ("" if in_think else partial_raw)
    for sw in stop_words:
        if not sw:
            continue
        target = partial_raw if sw.startswith("<|") or sw.startswith("<end") else region
        if sw.lower() in target.lower():
            cut = partial_raw.lower().rfind(sw.lower())
            if cut == 0 and not partial_raw[:cut].strip():
                return partial_raw[len(sw):].lstrip(), False
            if cut > 0:
                partial_raw = partial_raw[:cut].rstrip()
            return partial_raw, True
    return partial_raw, False


def _first_step_fallback(primary, model, cache, ids, spec_cfg, sampler, procs, g, stop_ev):
    """A self-speculative generator that fails on its first step must not fail the turn: fall back to lookup."""
    try:
        first = next(primary)
    except StopIteration:
        return
    except Exception as exc:
        log_space("SPEC", f"MLX loop-0 self-speculation failed; prompt lookup takes this turn "
                          f"({type(exc).__name__}: {exc})")
        from .engine.speculation import LookupGate
        k = max(1, int(spec_cfg.get("tokens") or MS.num_draft or 4))
        yield from spec_generate(model, cache, ids, k, None if g["greedy"] else sampler, procs,
                                 g["max_new"], stop_ev.is_set, LookupGate(ids, _lookup))
        return
    yield first
    yield from primary


def _decode_job(b: MLXBundle, ids: list[int], g: dict, q: queue.Queue):
    """Runs on the MLX thread. Puts ("tok", id) per token, then ("end", stats); KV insert happens after "end".
    `g["stop"]` is the request's own stop event (API requests); the chat's is Bistro's STOP_EVENT."""
    stop_ev = g.get("stop") or STOP_EVENT
    from mlx_lm.generate import generate_step, generation_stream, maybe_quantize_kv_cache, speculative_generate_step
    from mlx_lm.models.cache import can_trim_prompt_cache, trim_prompt_cache

    model = b.model
    b.last_used = time.time()
    MLX.busy = True
    try:
        apply_memory_limits(b.weight_bytes)
        mx.reset_peak_memory()
        if g.get("seed") is not None:
            mx.random.seed(int(g["seed"]) % (2**32))
        t0 = time.perf_counter()
        from .engine import spec_auto
        spec_cfg = getattr(b, "_engine_speculation", {}) or {}
        revision = str((getattr(b, "_engine_spec", {}) or {}).get("revision") or "")
        dflash_target = getattr(b, "_library_id", "") or b.repo_id
        scope = spec_auto.dflash_scope(b, g, len(ids)) if (
            spec_cfg.get("dflash_repo") or (
                spec_cfg.get("mode") == "off" and spec_auto.dflash_pair(dflash_target) is not None
            )
        ) else ""
        dflash_rev = spec_auto.dflash_revision(b, revision) if scope else ""
        if not g.get("plain"):
            spec_cfg = spec_auto.dflash_for_turn(b, spec_cfg, scope, dflash_rev)
        use_dflash = spec_cfg.get("mode") == "dflash" and not g.get("plain")
        if (str(spec_cfg.get("mode") or "") == "draft model" and getattr(b, "draft", None) is None
                and (spec_cfg.get("pending") or spec_cfg.get("repo"))):
            spec_auto.ensure_mlx_draft(b)
            spec_cfg = getattr(b, "_engine_speculation", {}) or {}
        kv_active = MS.kv_bits or spec_auto.kv_quantized(
            getattr(b, "_engine_kv", {}), len(ids) + int(g["max_new"]), int(getattr(b, "_engine_context", 0) or 0))
        if kv_active and not use_dflash:
            g["plain"] = True
            g.setdefault("plain_reason", "quantized cache")
        spec = (str(spec_cfg.get("mode") or "") == "draft model" and b.draft is not None
                and not g.get("plain"))
        kvb = MS.kv_bits or None
        cache, reused, tier = (None, 0, "off")
        if MS.kv_tiers and not spec and not use_dflash:
            cache, reused, tier = KV.fetch(b.sig, ids)
        t_kv = time.perf_counter()
        if cache is None and not spec:
            cache = _make_cache(model, MS.max_kv)
        trim_ok = (not spec) and can_trim_prompt_cache(cache)
        rollback_ok = (not spec) and can_rollback_cache(cache)
        pld_k = int(g["pld"]) if (g["pld"] > 0 and rollback_ok and not spec and not g.get("plain")) else 0
        if not spec and not g.get("plain") and str(spec_cfg.get("mode") or "") == "prompt lookup":
            pld_k = max(1, int(spec_cfg.get("tokens") or MS.num_draft or 4)) if rollback_ok else 0
            if not rollback_ok:
                log_space("SPEC", "MLX prompt lookup off: this cache cannot roll a rejected draft back.")
        sampler, procs = g["pipeline"]() if "pipeline" in g else (g["sampler"], list(g["procs"]))
        constraint = g.get("constraint")
        if constraint is not None:
            procs.append(constraint)
        n_from_draft = 0
        draft_src, k_draft = "lookup", 0
        self_spec_k = int(g.get("self_spec") or 0)
        if spec_cfg.get("dflash_fallback") and spec_cfg.get("mode") == "self · early exit":
            self_spec_k = int(spec_cfg.get("tokens") or MS.num_draft or 4)
        use_self_spec = False
        self_stats: dict[str, Any] = {}
        pld_stats: dict[str, Any] = {}
        if not spec and self_spec_k > 0 and rollback_ok and not g.get("plain") and not kvb:
            from . import dory_selfspec

            use_self_spec = dory_selfspec.supports_dory_loop0(b)[0]
        # checkpoint MTP drafting (mlx_fast): needs the head bound at load, a
        # rollback-capable trunk and an unquantized cache
        mtp_ok = bool(spec_cfg.get("mode") == "mtp" and not spec and not g.get("plain") and not kvb)
        mtp_k = 0
        # `prefill` feeds a list minus its last token, so the suffix starts at
        # the first uncached token. A fully cached prefix (retry of the same
        # turn) leaves no hidden to draft from; fall back to plain decode.
        mtp_prefix = ids[reused:] if reused else ids
        if mtp_ok and len(mtp_prefix) < 2:
            mtp_ok = False
            log_space("SPEC", "MLX MTP off: the prompt prefix is fully cached, so there is no trunk hidden to draft from.")
        if mtp_ok:
            from .mlx_fast import mtp as MFM

            mtp_ok, mtp_why = MFM.can_speculate(model)
            if not mtp_ok:
                log_space("SPEC", f"MLX MTP off: {mtp_why}")
            else:
                mtp_k = max(1, int(spec_cfg.get("tokens") or MS.num_draft or 4))
        off0 = _offload_counters(b)
        dflash_stats: dict[str, Any] = {}
        if use_dflash:
            from .mlx_fast.dflash import Session

            if constraint is not None:
                constraint.prompt_length = len(ids)
            session = Session(model, b._engine_dflash, cache, ids, max_new=g["max_new"],
                              step=int(MS.prefill_step), stop=stop_ev.is_set, sampler=sampler,
                              processors=procs, greedy=g["greedy"], temperature=g.get("temp") or 1.0,
                              top_k=int(g.get("top_k") or 0), stats=dflash_stats, eos=g["eos"],
                              lens=g.get("lens"), legacy_kv=(kvb, MS.kv_group, MS.kv_start))
            with mx.stream(generation_stream):
                ready = session.prefill()
            t_pf = time.perf_counter()
            if not ready:
                return
            draft_src = "dflash"
            def dflash_tokens():
                with mx.stream(generation_stream):
                    yield from session.generate()

            it = dflash_tokens()
        elif spec:
            if constraint is not None:
                constraint.prompt_length = len(ids)
            it = ((t, a) for t, _lp, a in speculative_generate_step(
                mx.array(ids), model, b.draft.model, num_draft_tokens=int(MS.num_draft), max_tokens=g["max_new"],
                sampler=sampler, logits_processors=procs, prefill_step_size=MS.prefill_step, kv_bits=kvb,
                kv_group_size=MS.kv_group, quantized_kv_start=MS.kv_start))
            t_pf = time.perf_counter()
        elif mtp_ok:
            from .mlx_fast import mtp as MFM, spec as MFS

            if constraint is not None:
                constraint.prompt_length = len(ids)
            with mx.stream(generation_stream):
                hidden = MFS.prefill(model, cache, mtp_prefix, step=int(MS.prefill_step), stop=stop_ev.is_set)
            t_pf = time.perf_counter()
            if stop_ev.is_set() or hidden is None:
                return
            if MS.kv_tiers and not trim_ok:
                KV.insert(b.sig, ids[:-1], cache, copy_cache=True)
            mtp_rollback = MFM.recurrent_rollback(model, cache)
            k_draft, draft_src = mtp_k, "mtp"
            it = MFS.generate(model, MFM.head_of(model), cache, ids[-1], hidden,
                              MFM.head_of(model).cache(len(ids) - 1), k=mtp_k,
                              sampler=None if g["greedy"] else sampler, greedy=g["greedy"], processors=procs,
                              max_new=g["max_new"], stop=stop_ev.is_set, temperature=g.get("temp") or 1.0,
                              top_k=int(g.get("top_k") or 0), top_p=float(g.get("top_p") or 1.0),
                              hist=ids, stats=self_stats, recurrent_rollback=mtp_rollback)
        elif use_self_spec:
            part = dory_selfspec.DoryCachePartition.from_model(model)
            draft_out = dory_selfspec.build_draft_out_caches(part, cache)
            with mx.stream(generation_stream):
                dory_selfspec.self_spec_prefill(
                    model, cache, ids[:-1], part=part, draft_out=draft_out,
                    prefill_step_size=int(MS.prefill_step), stop=stop_ev.is_set,
                )
            t_pf = time.perf_counter()
            if MS.kv_tiers and not trim_ok:
                KV.insert(b.sig, ids[:-1], cache, copy_cache=True)
            if constraint is not None:
                constraint.prompt_length = len(ids)
            k_draft, draft_src = self_spec_k, "loop-0"
            primary = dory_selfspec.self_spec_generate(
                model, cache, ids, g["max_new"], max_k=self_spec_k,
                sampler=None if g["greedy"] else sampler, logits_processors=procs,
                temp=g.get("temp"), eos=set(g["eos"]), stop=stop_ev.is_set,
                draft_out=draft_out, stats_out=self_stats,
            )
            it = _first_step_fallback(primary, model, cache, ids, spec_cfg, sampler, procs, g, stop_ev)
        else:
            rest = ids[reused:]
            with mx.stream(generation_stream):
                while len(rest) > 1:
                    if stop_ev.is_set():
                        return
                    n = min(int(MS.prefill_step), len(rest) - 1)
                    model(mx.array(rest[:n])[None], cache=cache)
                    maybe_quantize_kv_cache(cache, MS.kv_start, MS.kv_group, kvb)
                    mx.eval([c.state for c in cache])
                    rest = rest[n:]
            t_pf = time.perf_counter()
            if MS.kv_tiers and not trim_ok:   # recurrent / full rotating caches: keep the prompt-end state
                KV.insert(b.sig, ids[:-1], cache, copy_cache=True)
            drafter, k_draft = None, pld_k
            if pld_k and (g.get("adaptive_lookup") or spec_cfg.get("auto")):
                from .engine.speculation import LookupGate
                drafter = LookupGate(ids, _lookup, force_off=bool(spec_cfg.get("guard")))
            off = b.offload
            if off is not None and rollback_ok and MS.offload_draft == "auto" and not g.get("plain"):
                # each pass over streamed weights or uncached experts is expensive: verify several drafted tokens in it
                rd = offload.resident_drafter(model, cache, off) if (trim_ok and off.streamer is not None) else None
                lk = pld_k or 4
                if rd is not None:
                    def drafter(hist, y, n, rd=rd, lk=lk):
                        return _lookup(hist, lk) or rd(hist, y, n)
                    drafter.feedback = rd.feedback
                    k_draft, draft_src = 8, "lookup + resident layers"
                elif not pld_k:
                    k_draft, draft_src = 4, "lookup"
            if k_draft:
                if constraint is not None:
                    constraint.prompt_length = len(ids)
                greedy = g["greedy"]
                it = spec_generate(model, cache, ids, k_draft, None if greedy else sampler, procs, g["max_new"],
                                   stop_ev.is_set, drafter, stats_out=pld_stats)
            else:
                if constraint is not None:
                    constraint.prompt_length = len(rest)
                if "pipeline" in g and len(rest) < len(ids):
                    prefix = mx.array(ids[:-len(rest)])
                    procs = [(lambda tokens, logits, p=p: p(mx.concatenate([prefix, tokens]), logits))
                             if p is not constraint else p for p in procs]
                it = ((t, False) for t, _lp in generate_step(
                    mx.array(rest), model, max_tokens=g["max_new"], sampler=sampler, logits_processors=procs,
                    prompt_cache=cache, prefill_step_size=MS.prefill_step, kv_bits=kvb, kv_group_size=MS.kv_group,
                    quantized_kv_start=MS.kv_start))
        fed: list[int] = []
        eos = set(g["eos"])
        t_first = None
        for tok, flag in it:
            tok = int(tok)
            if t_first is None:
                t_first = time.perf_counter()
            fed.append(tok)
            if flag:
                n_from_draft += 1
            if tok in eos:
                break
            q.put(("tok", tok))
            if stop_ev.is_set():
                break
        t_end = time.perf_counter()
        n_out = len(fed)
        dec_s = max(1e-6, t_end - (t_first or t_end))
        stats = {
            "ttft": (t_first or t_end) - t0, "kv_s": t_kv - t0, "prefill_s": t_pf - t_kv,
            "prefill_tok": len(ids) - reused, "reused": reused, "tier": tier, "n": n_out,
            "tps": (n_out - 1) / dec_s if n_out > 1 else 0.0, "total_s": t_end - t0,
            "peak_gb": mx.get_peak_memory() / (1 << 30), "from_draft": n_from_draft, "spec": spec,
            "pld": k_draft if not spec else 0, "draft_src": draft_src, "offload": _offload_delta(b, off0),
            "kv_load_s": KV.last.get("load_s", 0.0),
            "kv_mb": sum(int(getattr(c, "nbytes", 0) or 0) for c in cache) / (1 << 20) if cache else 0.0,
        }
        if use_dflash:
            stats["dflash"] = dflash_stats
        elif spec_cfg.get("dflash_fallback"):
            stats["dflash_fallback"] = spec_cfg["dflash_fallback"]
        if self_stats:
            stats["mtp" if draft_src == "mtp" else "self_spec"] = self_stats
        if pld_stats:
            stats["pld_rounds"] = pld_stats.get("rounds", 0)
            stats["pld_drafted"] = pld_stats.get("drafted", 0)
            stats["pld_accepted"] = pld_stats.get("accepted", 0)
        stats["spec_auto"] = bool(spec_cfg.get("auto"))
        stats["spec_rung"] = spec_cfg.get("rung", "")
        bw = MS.bw_gbs * 1e9
        stats["ceiling_tps"] = bw / max(1, b.bytes_per_token)
        stats["share"] = stats["tps"] / stats["ceiling_tps"] if stats["ceiling_tps"] else 0.0
        if g.get("lens") is not None and fed:
            stats["sampler_lens"] = g["lens"].result(b.tokenizer, len(fed) - 1)
        if use_dflash and not stop_ev.is_set():
            measurement = spec_auto.observe_dflash(dflash_target, dflash_rev, scope,
                tok_s=stats["tps"], tokens=n_out, drafted=dflash_stats.get("drafted", 0),
                accepted=dflash_stats.get("accepted", 0))
            if measurement.get("dflash_lost"):
                stats["spec_step_down"] = measurement["dflash_reason"]
        elif scope and (getattr(b, "_engine_speculation", {}) or {}).get("mode") == "off" and not stop_ev.is_set():
            spec_auto.observe_dflash(dflash_target, dflash_rev, scope, tok_s=stats["tps"], tokens=n_out, plain=True)
        q.put(("end", stats))
        if MS.kv_tiers and use_dflash and not stop_ev.is_set() and trim_ok:
            seq = ids + fed
            if session.cached_tokens <= len(seq):
                KV.insert(b.sig, seq[:session.cached_tokens], cache)
        if MS.kv_tiers and not spec and not use_dflash:
            end_trim_ok = can_trim_prompt_cache(cache)
            seq = ids + fed
            off = max((int(getattr(c, "offset", 0) or 0) for c in cache), default=0)
            if trim_ok and end_trim_ok:
                if off > len(seq):
                    trim_prompt_cache(cache, off - len(seq))
                elif 0 < off < len(seq):
                    seq = seq[:off]
                KV.insert(b.sig, seq, cache)
            elif trim_ok and 0 < off <= len(seq):
                KV.insert(b.sig, seq[:off], cache)
        if str(spec_cfg.get("mode") or "off") == "off":
            spec_auto.observe_plain("mlx", b.repo_id, revision, tok_s=stats["tps"], tokens=n_out)
        elif not use_dflash and not (getattr(b, "_engine_speculation", {}) or {}).get("dflash_repo"):
            if draft_src in ("mtp", "loop-0"):
                drafted = int(self_stats.get("drafted", self_stats.get("draft_proposed", 0)) or 0)
                accepted = int(self_stats.get("accepted", self_stats.get("draft_accepted", 0)) or 0)
            elif pld_stats:
                drafted, accepted = int(pld_stats.get("drafted", 0)), int(pld_stats.get("accepted", 0))
            else:
                drafted = accepted = 0
            change = spec_auto.observe("mlx", b.repo_id, revision, spec_cfg, tok_s=stats["tps"], tokens=n_out,
                                       drafted=drafted, accepted=accepted)
            if change.get("changed"):
                stats["spec_step_down"] = change.get("mode", "")
        b.last_used = time.time()
    except Exception as e:  # surfaced in the chat
        q.put(("error", e))
    finally:
        MLX.busy = False
        q.put(("done", None))


def _offload_counters(b: MLXBundle) -> dict:
    off = b.offload
    if off is None:
        return {}
    if off.streamer is not None:
        return {"read": off.streamer.read_bytes, "wait": off.streamer.wait_s}
    return {"read": sum(C.read_bytes for C, _ in off.experts), "hit": sum(C.hits for C, _ in off.experts),
            "miss": sum(C.misses for C, _ in off.experts)}


def _offload_delta(b: MLXBundle, c0: dict) -> str:
    c1 = _offload_counters(b)
    if not c1 or not c0:
        return ""
    gb = (c1["read"] - c0["read"]) / (1 << 30)
    if "wait" in c1:
        return f"streamed {gb:.2f} GB (waited {c1['wait'] - c0['wait']:.1f}s)"
    h, m = c1["hit"] - c0["hit"], c1["miss"] - c0["miss"]
    return f"experts {h / max(1, h + m):.0%} cached, read {gb:.2f} GB"


def _stat_line(s: dict) -> str:
    kv = f" · KV {s['tier']} {s['reused']} tok" if s["tier"] in ("hot", "cold") else ""
    sp = ""
    if s["spec"]:
        sp = f" · draft accepted {s['from_draft']}/{s['n']}"
    elif s["pld"]:
        sp = f" · drafts ({s.get('draft_src', 'lookup')}, k≤{s['pld']}) accepted {s['from_draft']}/{s['n']}"
    if s.get("draft_src") == "dflash":
        dflash = s.get("dflash") or {}
        sp = f" · DFlash accepted {dflash.get('accepted', 0)}/{dflash.get('drafted', 0)} drafted"
    mt = s.get("mtp") or {}
    if mt:
        sp += (f" · MTP drafted {mt.get('drafted', 0)} accepted {mt.get('accepted', 0)}"
               f"{' (off: low acceptance)' if mt.get('gate_off') else ''}")
    if s.get("offload"):
        sp += f" · {s['offload']}"
    return (f"✓ {s['tps']:.1f} tok/s ({s['share']:.0%} of {s['ceiling_tps']:.0f}) · {s['n']} tok · TTFT {s['ttft']:.2f}s"
            f" (prefill {s['prefill_tok']} tok {s['prefill_s']:.2f}s){kv}{sp} · peak {s['peak_gb']:.2f}G")


def stream_response(user_message: str, raw_history: list, show_reasoning: bool, model_choice: str, custom_repo: str,
                    dtype_choice: str, quant_choice: str, load_mode: str, attn_impl: str, rope_mode: str,
                    rope_factor: float, trust_remote_code: bool, gguf_file: str, hf_token: str, system_prompt: str,
                    max_history_turns: int, template_mode: str, custom_template: str, reasoning_mode: str,
                    add_gen_prompt: bool, continue_final: bool, max_new_tokens: int, min_new_tokens: int,
                    max_input_tokens: int, do_sample: bool, temperature: float, top_p: float, top_k: int,
                    min_p: float, typical_p: float, repetition_penalty: float, no_repeat_ngram_size: int,
                    length_penalty: float, num_beams: int, penalty_alpha: float, dola_layers: str,
                    guidance_scale: float, negative_prompt: str, cache_impl: str, use_cache: bool,
                    prompt_lookup_num_tokens: int, seed: int, stop_strings_str: str, skip_special_tokens: bool,
                    image_path: str | None = None, audio_path: str | None = None, video_path: str | None = None):
    kw = dict(locals())
    tele = macmon.telemetry_html
    from .dual import chat_bundle
    bundle = chat_bundle(kw)   # the loaded model; a chat never reloads or re-quantizes
    if isinstance(bundle, LL.LlamaBundle):
        yield from LL.stream(bundle, kw)
        return
    from . import remote as RM
    if isinstance(bundle, RM.RemoteBundle):
        yield from RM.stream(bundle, kw)
        return
    from . import native as NT
    if isinstance(bundle, NT.NativeBundle):
        yield from NT.chat(bundle, kw)
        return
    if not isinstance(bundle, MLXBundle):
        # torch runtime: Bistro's own path (the bundle is cached under the torch engine's key, so no reload)
        if not DUAL.t.current_key:   # chat_bundle set kw to the loaded torch bundle's own key otherwise
            kw["load_mode"] = torch_mode(load_mode if not is_mlx_mode(load_mode) else "in RAM")
            if str(kw["quant_choice"]).startswith("mlx"):
                kw["quant_choice"] = "none"
        from .engine import spec_auto
        yield from spec_auto.torch_stream(_TORCH_STREAM, kw, bundle)
        return

    STOP_EVENT.clear()
    b = bundle
    hist = raw_history[:-1] if (raw_history and raw_history[-1].get("role") == "user") else raw_history
    if image_path or audio_path or video_path:
        msg = ("⚠️ Media input needs a vision / audio model on the torch runtime: set **Execution Backend** to "
               "`torch · MPS` and pick a VLM or speech model.")
        new_raw = raw_history + [{"role": "assistant", "content": msg}]
        yield rebuild_display_history(new_raw, show_reasoning), new_raw, b.summary(), tele(b.repo_id)
        return
    if seed is not None and int(seed) >= 0:
        mx.random.seed(int(seed) % (2 ** 32))
    prompt, _extra = build_prompt(bundle=b, raw_history=hist, user_message=user_message, system_prompt=system_prompt,
                                  max_history_turns=int(max_history_turns), template_mode=template_mode,
                                  custom_template=custom_template, reasoning_mode=reasoning_mode,
                                  add_generation_prompt=add_gen_prompt, continue_final_message=continue_final)
    tok = b.tokenizer
    bos = getattr(tok, "bos_token", None)
    ids = tok.encode(prompt, add_special_tokens=bos is None or not prompt.startswith(bos))
    if len(ids) > int(max_input_tokens):
        ids = ids[-int(max_input_tokens):]

    from mlx_lm.sample_utils import make_logits_processors, make_sampler

    from .dory_selfspec import make_mlx_probs_fn
    greedy = not do_sample or float(temperature) == 0
    sampler = make_sampler(temp=0.0 if greedy else float(temperature), top_p=float(top_p) if float(top_p) < 1 else 0.0,
                           min_p=float(min_p), top_k=int(top_k))
    if not greedy:
        sampler._bistro_probs_fn = make_mlx_probs_fn(
            temp=float(temperature), top_p=float(top_p) if float(top_p) < 1 else 0.0,
            min_p=float(min_p), top_k=int(top_k),
        )
    eff_rep, eff_ng = float(repetition_penalty), int(no_repeat_ngram_size)
    eos = _eos_ids(b)
    min_new = max(0, int(min_new_tokens))
    procs = make_logits_processors(repetition_penalty=eff_rep if eff_rep != 1.0 else None, repetition_context_size=1024)
    if min_new:
        procs.append(min_tokens_processor(eos, min_new))
    if not greedy and float(typical_p) < 1.0:
        procs.append(typical_processor(float(typical_p)))
    if eff_ng > 0:
        procs.append(no_repeat_ngram_processor(eff_ng))
    if float(guidance_scale) > 1.0:
        neg = tok.encode(negative_prompt.strip(), add_special_tokens=False) if (negative_prompt or "").strip() else []
        procs.append(cfg_processor(b.model, neg, float(guidance_scale), MS.max_kv))
    torch_only = []
    if int(num_beams) > 1:
        torch_only.append("beams")
    if float(penalty_alpha) > 0:
        torch_only.append("contrastive")
    if dola_layers and dola_layers not in ("none", ""):
        torch_only.append("DoLa")
    if cache_impl and any(k in str(cache_impl) for k in ("static", "offloaded")):
        torch_only.append(f"cache={cache_impl}")
    spec_cfg = getattr(b, "_engine_speculation", {})
    g = {"sampler": sampler, "procs": procs, "max_new": int(max_new_tokens), "eos": eos, "pld": int(prompt_lookup_num_tokens),
         "greedy": greedy, "temp": 0.0 if greedy else float(temperature), "top_k": int(top_k or 0),
         "top_p": float(top_p or 1.0)}
    # Controls that make the verify pass disagree with plain decoding (or that need the plain path) run
    # plain: speculation stays on in principle but never changes this turn's output.
    if torch_only or float(guidance_scale) > 1.0:
        g["plain"] = True
        g["plain_reason"] = ", ".join(torch_only) if torch_only else "guidance"
    if (not min_new and not eff_ng and float(guidance_scale) <= 1.0 and not MS.kv_bits
            and spec_cfg.get("mode") == "self · early exit" and not int(prompt_lookup_num_tokens)):
        g["self_spec"] = int(spec_cfg.get("tokens") or MS.num_draft or 4)

    stop_words = list(DEFAULT_STOP_STRINGS)
    if stop_strings_str and stop_strings_str.strip():
        custom = [s.strip() for s in stop_strings_str.split(",") if s.strip()]
        stop_words = custom + [w for w in stop_words if w not in custom]
    log_space("GEN", f"MLX generation on `{b.repo_id}` (prompt_tokens={len(ids)}, max_new_tokens={max_new_tokens}, "
                     f"{MS.describe()})")
    q: queue.Queue = queue.Queue()
    EXEC.submit(_decode_job, b, ids, g, q)
    out_ids: list[int] = []
    partial = ""
    t0 = time.perf_counter()
    t_last = 0.0
    summary = b.summary()
    note = f" · torch-path controls ignored: {', '.join(torch_only)}" if torch_only else ""
    stats = None
    err = None
    while True:
        kind, val = q.get()
        if kind == "tok":
            out_ids.append(val)
            now = time.perf_counter()
            if now - t_last < 0.06 and q.qsize() > 0:
                continue
            partial = tok.decode(out_ids, skip_special_tokens=bool(skip_special_tokens))
            partial, stopped = _apply_stops(partial, stop_words)
            if stopped:
                STOP_EVENT.set()
            if now - t_last >= 0.06 or stopped:
                t_last = now
                el = max(0.01, now - t0)
                new_raw = raw_history + [{"role": "assistant", "content": partial}]
                yield (rebuild_display_history(new_raw, show_reasoning), new_raw, summary,
                       tele(b.repo_id, f"⚡ {len(out_ids) / el:.1f} tok/s · {len(out_ids)} tok", active=True))
        elif kind == "end":
            stats = val
        elif kind == "error":
            err = val
        elif kind == "done":
            break
    if out_ids:
        partial, _ = _apply_stops(tok.decode(out_ids, skip_special_tokens=bool(skip_special_tokens)), stop_words)
    if err is not None and not partial:
        log_space("ERROR", f"MLX generation error on `{b.repo_id}`: {type(err).__name__}: {err}")
        partial = f"⚠️ MLX generation error on `{b.repo_id}`: `{type(err).__name__}: {err}`"
    line = _stat_line(stats) + note if stats else "generation stopped"
    if stats:
        LAST.clear()
        LAST.update(stats, repo=b.repo_id, prompt_tokens=len(ids))
        log_space("GEN", f"{line} on `{b.repo_id}` [MLX {b.dtype_str} / {b.quant_mode}] · {KV.stats()}")
    final_raw = raw_history + [{"role": "assistant", "content": partial}]
    yield rebuild_display_history(final_raw, show_reasoning), final_raw, b.summary(), tele(b.repo_id, line)
