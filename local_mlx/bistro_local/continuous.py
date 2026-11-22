"""Continuous MLX decoding with chunked prefill, live admission/removal and per-sequence options.

This lower-level scheduler owns its generator and cache arrays on the shared MLX executor. Its caller owns the
model lifetime; server admission/lifecycle integration is separate. Unsupported cache types fail explicitly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import queue
import threading
import time


@dataclass
class Job:
    prompt: list[int]
    max_tokens: int
    sampler: object = None
    processors: list = field(default_factory=list)
    cache: object = None
    history: list[int] = field(default_factory=list)
    stops: list[list[int]] = field(default_factory=list)
    stop: threading.Event = field(default_factory=threading.Event)
    events: queue.Queue = field(default_factory=lambda: queue.Queue(maxsize=128))
    uid: int | None = None

    def tokens(self):
        completed = False
        try:
            while True:
                kind, value = self.events.get()
                if kind == "error":
                    raise value
                yield kind, value
                if kind == "done":
                    completed = True
                    return
        finally:
            if not completed:
                self.stop.set()


class Scheduler:
    def __init__(self, model, executor=None, capacity=8, prefill_batch=2, prefill_step=256, max_kv=None,
                 cache_budget=512 << 20, on_finish=None):
        if executor is None:
            from .mlx_engine import EXEC
            executor = EXEC
        self.model, self.executor = model, executor
        self.capacity, self.prefill_batch, self.prefill_step = max(1, int(capacity)), max(1, int(prefill_batch)), max(1, int(prefill_step))
        self.max_kv, self.cache_budget, self.on_finish = max_kv, cache_budget, on_finish
        self.waiting = queue.Queue()
        self.active = {}
        self.closing = threading.Event()
        self.changed = threading.Event()
        self.thread = None
        self.lock = threading.Lock()
        self.generator = None
        self.stats = {"submitted": 0, "completed": 0, "cancelled": 0, "steps": 0, "tokens": 0,
                      "peak_active": 0, "peak_cache_bytes": 0, "admitted_during_decode": 0}

    def submit(self, prompt, max_tokens=128, sampler=None, processors=None, cache=None, history=None, stops=None, stop=None):
        if not prompt or max_tokens <= 0:
            raise ValueError("Batch requests need a nonempty token prompt and a positive output length")
        job = Job(list(prompt), int(max_tokens), sampler, list(processors or []), cache, list(history or []),
                  list(stops or []), stop if stop is not None else threading.Event())
        with self.lock:
            if self.closing.is_set():
                raise RuntimeError("The batch scheduler is closed")
            self.waiting.put(job)
            self.stats["submitted"] += 1
            self.changed.set()
            if self.thread is None:
                self.thread = threading.Thread(target=self._run, daemon=True, name="bistro-batch-scheduler")
                self.thread.start()
        return job

    def _emit(self, job, kind, value):
        try:
            job.events.put_nowait((kind, value))
        except queue.Full:
            # A disconnected/abandoned consumer cannot stall every other sequence or grow RAM without bound.
            job.stop.set()
            while True:
                try:
                    job.events.get_nowait()
                except queue.Empty:
                    break
            job.events.put_nowait(("error", RuntimeError("Generation consumer stopped reading its bounded output queue")))

    def _create(self):
        import importlib
        module = importlib.import_module("mlx_lm.generate")
        # The upstream constructor otherwise raises wired memory to the full recommended working set. All
        # generator creation happens on our single MLX executor; restore the upstream helper before returning.
        original = module.maybe_set_recommended_wired_limit
        module.maybe_set_recommended_wired_limit = lambda: None
        try:
            self.generator = module.BatchGenerator(self.model, completion_batch_size=self.capacity,
                prefill_batch_size=min(self.prefill_batch, self.capacity), prefill_step_size=self.prefill_step,
                max_kv_size=self.max_kv)
        finally:
            module.maybe_set_recommended_wired_limit = original

    def _step(self):
        from mlx_lm.generate import StopSequences
        for uid, job in list(self.active.items()):
            if job.stop.is_set() or self.closing.is_set():
                self.generator.remove([uid])
                del self.active[uid]
                self.stats["cancelled"] += 1
                self._emit(job, "done", {"cancelled": True})
        cache_bytes = self.generator.prompt_cache_nbytes
        while not self.waiting.empty() and len(self.active) < self.capacity:
            if self.active and self.cache_budget and cache_bytes >= self.cache_budget:
                break   # queued requests are admitted after cache space returns; oversize prompts are not refused
            try:
                job = self.waiting.get_nowait()
            except queue.Empty:
                break
            if job.stop.is_set():
                self.stats["cancelled"] += 1
                self._emit(job, "done", {"cancelled": True})
                continue
            try:
                uid = self.generator.insert([job.prompt], [job.max_tokens], caches=[job.cache],
                    all_tokens=[job.history], samplers=[job.sampler], logits_processors=[job.processors],
                    stop_sequences=[StopSequences(job.stops)])[0]
            except Exception as error:
                self._emit(job, "error", error)
                continue
            self.stats["admitted_during_decode"] += int(bool(self.generator._generation_batch.uids))
            job.uid = uid
            self.active[uid] = job
            self._emit(job, "admitted", {"uid": uid})
        self.stats["peak_active"] = max(self.stats["peak_active"], len(self.active))
        if not self.active:
            return False
        progress, responses = self.generator.next()
        self.stats["steps"] += 1
        self.stats["peak_cache_bytes"] = max(self.stats["peak_cache_bytes"], self.generator.prompt_cache_nbytes)
        for response in progress:
            job = self.active.get(response.uid)
            if job is not None:
                # Avoid filling token buffers with hundreds of progress messages for a long prompt.
                if response.end_of_prompt:
                    self._emit(job, "prefill", response.progress)
        for response in responses:
            job = self.active.get(response.uid)
            if job is None:
                continue
            self.stats["tokens"] += 1
            self._emit(job, "token", response.token)
            if response.finish_reason is not None:
                del self.active[response.uid]
                if self.on_finish:
                    self.on_finish(job, response.prompt_cache, response.all_tokens)
                self.stats["completed"] += 1
                self._emit(job, "done", {"finish": response.finish_reason})
        return True

    def _run(self):
        try:
            self.executor.submit(self._create).result()
            while not self.closing.is_set():
                worked = self.executor.submit(self._step).result()
                if not worked:
                    self.changed.clear()
                    if self.waiting.empty():
                        self.changed.wait(0.1)
        except Exception as error:
            for job in list(self.active.values()):
                self._emit(job, "error", error)
            self.active.clear()
            while not self.waiting.empty():
                self._emit(self.waiting.get_nowait(), "error", error)
            self.closing.set()
        finally:
            def release():
                if self.generator is not None:
                    self.generator.close()
                    self.generator = None
                for job in self.active.values():
                    job.stop.set()
                    self._emit(job, "done", {"cancelled": True})
                self.active.clear()
                while not self.waiting.empty():
                    self._emit(self.waiting.get_nowait(), "done", {"cancelled": True})
            self.executor.submit(release).result()

    def close(self):
        self.closing.set()
        self.changed.set()
        if self.thread:
            self.thread.join(timeout=15)
            if self.thread.is_alive():
                raise TimeoutError("The MLX batch step has not returned yet; keep its model alive until it finishes")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
