"""Prime a CUDA chat forward away from the person's first token."""
from __future__ import annotations

from contextlib import contextmanager
from copy import copy
from threading import Event, Lock, Thread
import time

from . import compile_cache, torch_cache
from ..kernel_chooser import exact_forward


def eligible(bundle, kv, execution):
    model, config = bundle.model, bundle.config
    layers = getattr(config, "layer_types", None) or ("full_attention",)
    rope = getattr(config, "rope_parameters", None) or getattr(config, "rope_scaling", None) or {}
    return (callable(getattr(model, "_bistro_eager_forward", None))
            and type(model).__module__.startswith("transformers.models.")
            and not model.training and getattr(bundle, "modality", "text") == "text"
            and not getattr(config, "is_encoder_decoder", False)
            and not any(getattr(config, name, 0) for name in ("num_experts", "num_local_experts", "num_experts_per_tok"))
            and rope.get("rope_type", "default") == "default"
            and all(kind == "full_attention" for kind in layers)
            and kv.get("scheme") == "full" and not kv.get("window") and not kv.get("host_offload")
            and kv.get("resident_tokens") is None and getattr(bundle, "offload", None) is None
            and not execution.get("adapters")
            and (execution.get("speculative") or {}).get("mode", "off") == "off")


class ChatCompile:
    def __init__(self, bundle, key, root, verdict=None, effective=None):
        self.bundle = bundle
        self.model = bundle.model
        self.eager = self.model._bistro_eager_forward
        self.compiled = self.model.forward
        self.model.forward = self.eager
        self.model._bistro_compiled = "off"
        self.key, self.root = key, root
        self.verdict = verdict
        self.effective = effective
        self.phase = "rejected" if verdict and not verdict["aligned"] else "queued"
        self.lock = Lock()
        self.stop = Event()
        self.thread = None
        self.began = None
        self.priming_s = self.switch_s = self.eager_tps = self.compiled_tps = None
        self.reason = None

    def start(self, ids, max_new):
        # Called after an eager request completes.
        with self.lock:
            if self.phase != "queued" or self.stop.is_set() or max_new < 2:
                return
            self.phase = "warming"
            self.began = time.perf_counter()
            self.thread = Thread(target=self._background, args=(tuple(ids[:32]), min(8, max_new)),
                                 name="bistro-chat-compile", daemon=True)
            self.thread.start()

    def _background(self, ids, n):
        try:
            reading = self._warm(ids, n)
            with self.lock:
                if self.stop.is_set():
                    return
                if reading is not None:
                    reading["effective"] = self.effective
                    self.verdict = compile_cache.write_verdict(self.root, self.key, reading)
                self.priming_s = time.perf_counter() - self.began
                self.phase = "ready" if self.verdict and self.verdict["aligned"] else "rejected"
        except Exception as exc:
            self.fail(f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}")

    def _warm(self, ids, n):
        import torch
        from transformers import LogitsProcessorList, StoppingCriteriaList
        from bistro.chat import _CancelStoppingCriteria
        from ..tuner import alignment_receipt, compare_alignment

        # Only the shallow shell and the turn's KV cache are private. The
        # native dense model's parameters stay shared with the eager request.
        private = copy(self.model)
        device = next(self.model.parameters()).device
        with torch.cuda.stream(torch.cuda.Stream(device=device)), torch.inference_mode():
            inp = torch.tensor([ids], device=device)

            def run(forward, *, compiled=False, history=None, capture=False):
                if self.stop.is_set():
                    raise InterruptedError("Background compile cancelled")
                private.forward = forward
                cache = torch_cache.build(self.bundle, self.bundle._engine_kv)
                if compiled and not torch_cache.compile_layout(cache):
                    raise ValueError("This cache cannot use the compiled chat layout")
                processors = LogitsProcessorList()
                if history is not None:
                    def force(input_ids, scores):
                        index = input_ids.shape[-1] - inp.shape[-1]
                        return torch.full_like(scores, float("-inf")).scatter_(1, history[:, index:index + 1], 0.)
                    processors.append(force)
                return private.generate(input_ids=inp, attention_mask=torch.ones_like(inp), past_key_values=cache,
                                        use_cache=True, return_dict_in_generate=True, max_new_tokens=n, do_sample=False,
                                        eos_token_id=None, temperature=None, top_p=None, top_k=None, output_logits=capture,
                                        logits_processor=processors,
                                        stopping_criteria=StoppingCriteriaList([_CancelStoppingCriteria(self.stop)]))

            if self.verdict is not None:
                run(self.compiled, compiled=True)
                return None
            eager = run(self.eager, capture=True)
            compiled = run(self.compiled, compiled=True, history=eager.sequences[:, len(ids):], capture=True)
            if len(eager.logits) != n or len(compiled.logits) != n:
                raise ValueError("Background alignment did not complete")
            result = alignment_receipt(compare_alignment(torch.stack(eager.logits), torch.stack(compiled.logits)))
            result["source"] = "background chat"
            return result

    def select(self, model):
        with self.lock:
            return (self.phase in ("ready", "compiled") and not self.stop.is_set()
                    and model.forward == self.eager and not exact_forward(model))

    @contextmanager
    def forward_for(self, compiled):
        if not compiled:
            yield
            return
        import torch

        self.model.forward = self.compiled
        try:
            # A new shape can use eager without compiling on the chat thread.
            with torch.compiler.set_stance("eager_on_recompile"):
                yield
        finally:
            self.model.forward = self.eager

    def observe(self, route, speed):
        with self.lock:
            if route == "compiled" and speed > 0 and self.phase in ("ready", "compiled"):
                self.compiled_tps = speed
            elif route == "eager" and speed > 0:
                self.eager_tps = speed

    def switched(self):
        with self.lock:
            if self.phase == "ready":
                self.phase = "compiled"
                self.switch_s = time.perf_counter() - self.began

    def fail(self, reason):
        with self.lock:
            if not self.stop.is_set():
                self.phase, self.reason = "failed", reason

    def snapshot(self):
        with self.lock:
            return dict(status=self.phase, alignment=self.verdict, priming_s=self.priming_s,
                        switch_s=self.switch_s, eager_decode_tok_s=self.eager_tps,
                        compiled_decode_tok_s=self.compiled_tps, reason=self.reason)

    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join()
