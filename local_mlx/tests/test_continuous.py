"""Real MLX batch rows: variable prompts, admission, cancellation, processors and cache extraction."""
import concurrent.futures as cf
import threading
import unittest

from bistro_local import HAS_MLX


@unittest.skipUnless(HAS_MLX, "Apple MLX runtime required")
class ContinuousTest(unittest.TestCase):
    def test_live_rows_match_single_generation_after_admission_and_cancellation(self):
        import mlx.core as mx
        from mlx_lm.models.llama import Model, ModelArgs
        from mlx_lm.generate import generate_step
        from bistro_local.continuous import Scheduler
        executor = cf.ThreadPoolExecutor(max_workers=1)
        caches = {}
        def initialize():
            mx.random.seed(19)
            model = Model(ModelArgs(model_type="llama", hidden_size=32, num_hidden_layers=2, intermediate_size=64,
                          num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-5, vocab_size=64))
            mx.eval(model.parameters())
            return model
        model = executor.submit(initialize).result()
        prompts = [[2, 3, 4], [8, 9, 10, 11, 12, 13, 14], [21, 22]]
        lengths = [64, 9, 17]
        def reference(prompt, length):
            return [token for token, _ in generate_step(mx.array(prompt), model, max_tokens=length, prefill_step_size=2)]
        refs = [executor.submit(reference, p, n).result() for p, n in zip(prompts, lengths)]
        def complete(job, cache, tokens):
            caches[job.uid] = (cache, list(tokens))
        try:
            with Scheduler(model, executor, capacity=4, prefill_batch=2, prefill_step=2, on_finish=complete) as scheduler:
                first = scheduler.submit(prompts[0], lengths[0])
                first_stream = first.tokens()
                first_tokens = []
                for kind, value in first_stream:
                    if kind == "token":
                        first_tokens.append(value)
                        break
                # Insert while the first row is already decoding, then cancel a separate live row.
                second = scheduler.submit(prompts[1], lengths[1])
                cancelled = scheduler.submit([31, 32, 33], 80)
                third = scheduler.submit(prompts[2], lengths[2])
                cancelled.stop.set()
                first_tokens += [v for k, v in first_stream if k == "token"]
                second_tokens = [v for k, v in second.tokens() if k == "token"]
                third_tokens = [v for k, v in third.tokens() if k == "token"]
                self.assertEqual(first_tokens, refs[0])
                self.assertEqual(second_tokens, refs[1])
                self.assertEqual(third_tokens, refs[2])
                self.assertTrue(any(k == "done" and v["cancelled"] for k, v in cancelled.tokens()))
                self.assertGreaterEqual(scheduler.stats["peak_active"], 2)
                self.assertGreaterEqual(scheduler.stats["admitted_during_decode"], 1)
                self.assertEqual(scheduler.stats["completed"], 3)
                self.assertEqual(scheduler.stats["cancelled"], 1)
                self.assertEqual(len(caches), 3)
                self.assertTrue(all(cache and tokens for cache, tokens in caches.values()))
            self.assertFalse(scheduler.thread.is_alive())
        finally:
            executor.shutdown(wait=True)

    def test_per_row_processors_and_close_release_pending_consumers(self):
        import mlx.core as mx
        from mlx_lm.models.llama import Model, ModelArgs
        from bistro_local.continuous import Scheduler
        executor = cf.ThreadPoolExecutor(max_workers=1)
        def initialize():
            model = Model(ModelArgs(model_type="llama", hidden_size=16, num_hidden_layers=1, intermediate_size=32,
                num_attention_heads=2, rms_norm_eps=1e-5, vocab_size=32))
            mx.eval(model.parameters())
            return model
        model = executor.submit(initialize).result()
        def forced(token):
            def processor(history, logits):
                return mx.where(mx.arange(logits.shape[-1]) == token, mx.zeros_like(logits), mx.full_like(logits, -mx.inf))
            return processor
        try:
            with Scheduler(model, executor, capacity=2, prefill_step=2) as scheduler:
                a = scheduler.submit([2, 3], 7, processors=[forced(5)])
                b = scheduler.submit([4, 5, 6], 11, processors=[forced(9)])
                self.assertEqual([v for k, v in a.tokens() if k == "token"], [5] * 7)
                self.assertEqual([v for k, v in b.tokens() if k == "token"], [9] * 11)
            with self.assertRaises(RuntimeError):
                scheduler.submit([2])
        finally:
            executor.shutdown(wait=True)


if __name__ == "__main__":
    unittest.main()
