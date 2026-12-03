"""Generate on the bundle held by the execution worker."""
from __future__ import annotations

from contextlib import closing
from dataclasses import asdict, fields, replace
from threading import Event
from typing import Iterator

from .. import progress
from ..rpc import RpcError
from .settings import GenSettings, capability, normalize


class _TurnStop(Event):
    def __init__(self, external):
        super().__init__()
        self.external = external

    def is_set(self):
        return super().is_set() or (self.external is not None and self.external.is_set())


def _bundle():
    from ..dual import DUAL

    bundle = DUAL.current
    if bundle is None:
        raise RpcError("No model is loaded", "Load one from the Menu.")
    return bundle


def stream(messages: list[dict], settings: GenSettings, *, tools: list[dict] | None = None,
           cancel: Event | None = None) -> Iterator[tuple[str, object]]:
    """Yield prefill, deltas, usage and the serving core's terminal GenOut."""
    from .. import serve

    stop = _TurnStop(cancel)
    from .remote_runtime import RemoteBundle, inline_local_media

    with serve.LOCK:
        bundle = _bundle()
        if isinstance(bundle, RemoteBundle):
            try:
                for event, value in bundle.transport.request("generate",
                        dict(messages=inline_local_media(messages), tools=tools or [], settings=asdict(settings)), stop):
                    if event == "stats":
                        if measurement := (value.get("runtime") or {}).get("compile_measurement"):
                            from . import state

                            bundle.receipt["execution"]["compile_measurement"] = measurement
                            state.write(bundle.receipt)
                        if (bundle.receipt.get("remote") or {}).get("backend") == "vllm-cuda":
                            from . import spec_auto, state

                            spec_info = value.get("speculative") or {}
                            exec_spec = dict((bundle.receipt.get("execution") or {}).get("speculative") or {})
                            rev = str((bundle.receipt.get("spec") or {}).get("revision") or "")
                            gpu_dev = str((bundle.receipt.get("remote") or {}).get("device") or bundle.runtime or "")
                            obs = spec_auto.observe_remote(
                                bundle.repo_id, rev, gpu_dev, exec_spec,
                                tok_s=float(value.get("tps") or 0.0),
                                tokens=int(value.get("completion_tokens") or 0),
                                prompt_tokens=int(value.get("prompt_tokens") or 0),
                                drafted=int(spec_info.get("drafted") or 0),
                                accepted=int(spec_info.get("accepted") or 0),
                                drafts=int(spec_info.get("drafts") or 0),
                                plain=str(exec_spec.get("mode") or "off").lower() == "off",
                            )
                            if obs and obs.get("entry"):
                                updated_spec = dict(exec_spec)
                                if obs.get("reason"):
                                    updated_spec["reason"] = obs["reason"]
                                if "guard" in obs:
                                    updated_spec["guard"] = bool(obs["guard"])
                                if obs.get("changed") and obs.get("rung"):
                                    updated_spec["rung"] = obs["rung"]
                                    updated_spec["mode"] = obs.get("mode") or updated_spec.get("mode")
                                if updated_spec != exec_spec:
                                    bundle.receipt.setdefault("execution", {})["speculative"] = updated_spec
                                    bundle.receipt.setdefault("effective", {})["speculative"] = updated_spec
                                    state.write(bundle.receipt)
                    if event == "done":
                        value = serve.GenOut(**value)
                    if event != "end":
                        yield event, value
            except (OSError, RuntimeError, ValueError):
                if bundle.transport.session_stopped():
                    from ..dual import DUAL
                    from . import state
                    bundle.transport.detach(save_caches=False)
                    if DUAL.remote_inference is bundle:
                        DUAL.remote_inference = None
                        state.write(dict(loaded=False))
                raise
            return
        backend = serve._kind(bundle)
        if backend == "llama":
            backend = "llama.cpp"
        vocab = getattr(getattr(bundle, "tokenizer", None), "vocab_size", 0) or 0
        requested = asdict(settings)
        settings = normalize(settings, context_window(), vocab)
        req = serve.GenReq(messages=messages, tools=tools or [], bundle=bundle, endpoint="bistro",
                           max_tokens=max(1, int(settings.max_new_tokens)),
                           template_kwargs=dict(settings.template_kwargs or {}), settings=settings)
        if settings.reasoning in ("on", "off"):
            req.template_kwargs["enable_thinking"] = settings.reasoning == "on"
        for name in ("temperature", "top_p", "top_k", "min_p", "top_a", "repetition_penalty", "presence_penalty",
                     "frequency_penalty", "seed", "stop", "constraint"):
            value = getattr(settings, name)
            if capability(GenSettings.__dataclass_fields__[name], backend)["mode"] != "unavailable":
                setattr(req, "response_format" if name == "constraint" else name,
                        list(value) if name == "stop" else value if name != "seed" or value >= 0 else None)

        baseline = GenSettings()
        skipped = {f.name: capability(f, backend)["why"] for f in fields(settings)
                   if getattr(settings, f.name) != getattr(baseline, f.name)
                   and capability(f, backend)["mode"] == "unavailable"}
        if isinstance(settings.reasoning, int) and backend != "remote":
            skipped["reasoning"] = "This generation route takes no reasoning token budget."
        if settings.sampler_lens and settings.num_beams > 1 and backend == "torch":
            skipped["sampler_lens"] = "Candidate capture requires one decoding path."
        if settings.mirostat_mode == 1 and backend != "llama.cpp":
            skipped["mirostat_mode"] = "This kernel implements Mirostat v2 only."
        if settings.mirostat_mode and settings.num_beams > 1:
            skipped["mirostat_mode"] = "Mirostat runs on a single decoding path."
            req.settings = replace(settings, mirostat_mode=0)
        if settings.logit_bias and capability(GenSettings.__dataclass_fields__["logit_bias"], backend)["mode"] != "unavailable":
            from .samplers import bias_tokens

            if backend == "llama.cpp":
                def encode(text):
                    return serve.LL.post("/tokenize", {"content": text, "add_special": False}).get("tokens", [])
            elif backend == "mlx-vlm":
                from ..native import WORKER
                def encode(text):
                    return WORKER.call("tokenize", {"text": text})
            elif backend == "remote":
                def encode(text):
                    return []   # remote APIs take token ids; text would require the provider's tokenizer
            else:
                def encode(text):
                    return bundle.tokenizer.encode(text, add_special_tokens=False)
            resolved, rejected = bias_tokens(settings.logit_bias, encode, vocab)
            req.settings = replace(req.settings, logit_bias=resolved)
            if rejected:
                skipped["logit_bias"] = ("Remote API models accept numeric token ids only."
                                         if backend == "remote" else rejected)
        if backend == "llama.cpp" and settings.constraint:
            from ..structured import Spec
            constraint = Spec.parse(settings.constraint)
            if constraint is not None and constraint.kind in ("regex", "structural_tag"):
                skipped["constraint"] = "The GGUF server accepts JSON schema and GBNF grammar on this route."
                req.response_format = None
            elif constraint is not None and constraint.kind == "json_schema":
                req.response_format = {"type": "json_schema", "json_schema": {"schema": constraint.value}}
        if skipped:
            progress.activity("warning", "Some generation settings do not apply on this route", settings=skipped, backend=backend)
        progress.activity("generation.start", "Generating", backend=backend)
        try:
            if stop.is_set():
                yield "prefill", {"tokens": 0}
                yield "done", serve.GenOut(model=bundle.repo_id, runtime=backend, finish="cancelled")
                return
            with closing(serve.generate(req, stop)) as events:
                for kind, value in events:
                    if kind == "start":
                        yield "prefill", {"tokens": value.get("prompt_tokens") or None}
                    elif kind == "done":
                        if cancel is not None and cancel.is_set():
                            value.finish = "cancelled"
                        provider_skipped = value.runtime_stats.get("unsupported") if value.runtime_stats else None
                        if provider_skipped:
                            skipped.update(provider_skipped)
                            progress.activity("warning", "Some settings do not apply at the selected provider",
                                              settings=provider_skipped, backend=backend)
                        stats = dict(prompt_tokens=value.prompt_tokens, completion_tokens=value.completion_tokens,
                                     tps=value.tps, ttft=value.ttft, total_s=value.total_s, finish=value.finish,
                                     unavailable=skipped)
                        if value.sampler_lens:
                            yield "candidates", value.sampler_lens
                        elif settings.sampler_lens and backend == "llama.cpp":
                            skipped["sampler_lens"] = "This llama-server returned no token probabilities."
                        if value.runtime_stats:
                            stats["runtime"] = value.runtime_stats
                        count = value.completion_tokens
                        summary = f"Generated {count} tokens" if count is not None else "Stopped at the requested marker"
                        progress.activity("generation.stats", summary,
                                          backend=backend, **stats)
                        if not settings.sampler_lens and value.finish not in ("cancelled", "error"):
                            from .history import record
                            try:
                                record(bundle, value)
                            except (OSError, ValueError) as exc:
                                progress.activity("warning", "Decode measurement could not be saved", reason=str(exc))
                        effective = asdict(req.settings)
                        for field in fields(GenSettings):
                            if capability(field, backend)["mode"] == "unavailable":
                                effective[field.name] = None
                        effective.update(dict.fromkeys(skipped))
                        effective["template_kwargs"] = dict(req.template_kwargs)
                        # The backend caps output after the actual template length is known.
                        limit = context_window()
                        if limit and value.prompt_tokens:
                            effective["max_new_tokens"] = max(0, min(req.max_tokens, limit - value.prompt_tokens))
                        yield "stats", dict(stats, requested=requested, effective=effective)
                        progress.activity("generate", f"{summary} · {value.tps:.1f} tok/s" if count is not None else summary,
                                          backend=backend, done=True, **stats)
                        yield "done", value
                    elif kind == "tool" and backend == "remote":
                        # The conversational harness parses the same Hermes call text used by local
                        # runtimes. The serving API still receives the structured `tool` event directly.
                        from ..tools import hermes_call_text
                        yield "text", hermes_call_text(value)
                    elif kind in ("text", "reasoning", "stats"):
                        yield kind, value
        except Exception as exc:
            progress.activity("generation.error", str(exc), backend=backend, level="error", done=True)
            raise
        finally:
            if cancel is not None and cancel.is_set():
                progress.activity("generation.end", "Generation stopped", backend=backend, done=True)


def count_tokens(text_or_messages: str | list[dict]) -> int:
    """Count tokens with the active tokenizer and chat template."""
    from .. import serve

    with serve.LOCK:
        bundle = _bundle()
        from .remote_runtime import RemoteBundle
        if isinstance(bundle, RemoteBundle):
            result = None
            for event, data in bundle.transport.request("tokens", {"value": text_or_messages}):
                if event == "end":
                    result = data
            return int(result or 0)
        if isinstance(text_or_messages, str):
            if serve._kind(bundle) == "remote":
                return max(1, len(text_or_messages) // 4) if text_or_messages else 0
            if serve._kind(bundle) == "llama":
                return len(serve.LL.post("/tokenize", {"content": text_or_messages}).get("tokens", []))
            if serve._kind(bundle) != "mlx-vlm":
                return len(bundle.tokenizer.encode(text_or_messages, add_special_tokens=False))
            return serve.count_tokens(serve.GenReq(prompt=text_or_messages, bundle=bundle))
        return serve.count_tokens(serve.GenReq(messages=text_or_messages, bundle=bundle))


def context_window() -> int:
    """Return the current limit, or zero if the loaded runtime cannot report one."""
    from .. import serve

    with serve.LOCK:
        bundle = _bundle()
        if serve._kind(bundle) == "llama":
            return int(getattr(bundle, "_engine_context", 0) or serve.LL.L.LSET.ctx or 0)
        return int(getattr(bundle, "_engine_context", 0) or getattr(bundle, "max_context_length", 0) or 0)
