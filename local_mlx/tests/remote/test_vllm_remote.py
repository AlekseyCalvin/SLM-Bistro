"""Host-safe vLLM policy, stream and RPC tests."""
from __future__ import annotations

import asyncio
from dataclasses import asdict
import io
import json
from pathlib import Path
import sys
import tempfile
from threading import Event
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from bistro_local.engine import remote_worker, vllm_remote as v
from bistro_local.engine.rpc import LoadSpec
from bistro_local.engine.settings import GenSettings


ORNITH = {"architectures": ["Qwen3_5ForConditionalGeneration"],
          "quantization_config": {"quant_method": "compressed-tensors"}}
LOOP = {"architectures": ["SenseNovaLoopForConditionalGeneration"],
        "quantization_config": {"quant_method": "fp8"}}


class VllmPolicyTests(unittest.TestCase):
    def test_capability_uses_real_fp8_only_from_ada(self):
        spec = LoadSpec("fixture/model", backend="torch-cuda")
        t4 = v.engine_options(spec, ORNITH, (7, 5))
        l4 = v.engine_options(spec, ORNITH, (8, 9))
        self.assertEqual(t4["dtype"], "float16")
        self.assertEqual(t4["attention_backend"], "TRITON_ATTN")
        self.assertEqual(t4["kernel_config"]["linear_backend_per_quant"], {"w8a16_fp8": "marlin"})
        self.assertEqual(l4["kernel_config"]["linear_backend_per_quant"], {"fp8_w8a8": "cutlass"})
        self.assertEqual(l4["max_model_len"], -1)
        self.assertEqual(l4["compilation_config"]["mode"], 0)
        self.assertEqual(l4["compilation_config"]["cudagraph_mode"], "FULL_DECODE_ONLY")
        with self.assertRaises(v.Unsupported):
            v.engine_options(spec, LOOP, (7, 5))
        loop = v.engine_options(spec, LOOP, (8, 9), study={"speculative": {"method": "ngram"}})
        self.assertEqual(loop["kernel_config"]["linear_backend_per_quant"], {"fp8_block_w8a8": "triton"})
        self.assertNotIn("speculative_config", loop)

    def test_online_fp8_preserves_vision_and_checks_kv_alignment_separately(self):
        spec = LoadSpec("fixture/model", backend="torch-cuda")
        online = v.engine_options(spec, {}, (8, 9))
        self.assertEqual(online["quantization"], "fp8_per_channel")
        self.assertIn("*.visual.*", online["quantization_config"]["ignore"])
        self.assertNotIn("kv_cache_dtype", online)
        trial = v.engine_options(spec, {}, (8, 9), study={"kv_fp8": True})
        self.assertEqual(trial["kv_cache_dtype"], "fp8_e4m3")
        reference = v.engine_options(spec, {}, (8, 9), study={"reference": True})
        self.assertNotIn("quantization", reference)

    def test_ineligible_settings_keep_transformers(self):
        base = dict(repo="fixture/model", backend="torch-cuda")
        self.assertTrue(v.eligible(LoadSpec(**base)))
        for update in [{"adapters": ["foo"]}, {"kv": {"host_offload": True}}, {"compile": True},
                       {"kernel_policy": "auto"}, {"backend": "torch-cpu"}, {"precision": "quanto_int4"}]:
            self.assertFalse(v.eligible(LoadSpec(**(base | update))))

    def test_sampling_maps_backend_ranges(self):
        params = v.sampling_kwargs(GenSettings(temperature=9, top_p=0., min_new_tokens=9, seed=-1,
                                               stop=("end",), ignore_eos=True), 6, None)
        self.assertEqual((params["temperature"], params["top_p"]), (0., 1.))
        self.assertEqual((params["min_tokens"], params["max_tokens"]), (6, 6))
        self.assertEqual(params["stop"], ["end"])
        self.assertTrue(params["ignore_eos"])
        self.assertIsNone(params["seed"])

    def test_rpc_forwards_vllm_stream_through_existing_event_protocol(self):
        process = Mock()
        process.request.return_value = iter([("prefill", {"tokens": 12}), ("text", "hello"), ("end", None)])
        with patch.object(remote_worker, "_VLLM", process):
            out = io.StringIO()
            remote_worker._request({"name": "generate", "payload": {"messages": []}}, out, Event())
        self.assertEqual([json.loads(line)["event"] for line in out.getvalue().splitlines()],
                         ["prefill", "text", "end"])

    def test_triton_cache_matches_runtime_and_gpu(self):
        from bistro_local.engine import compile_cache

        torch = SimpleNamespace(__version__="2.14.1+cu130", version=SimpleNamespace(cuda="13.0"),
                                cuda=SimpleNamespace(get_device_name=lambda: "Tesla T4"))
        with tempfile.TemporaryDirectory() as src, tempfile.TemporaryDirectory() as dst, patch.dict("os.environ"):
            source, dest = Path(src), Path(dst)
            cold = v._triton_cache(source, v.BASE, (7, 5), torch, {}, "fixture/model", "rev")
            cache = source / "s1-triton" / cold["key"]
            (cache / "triton").mkdir(parents=True)
            (cache / "triton" / "fixture.cubin").write_bytes(b"fixture")
            compile_cache.pack(cache, dest / "vllm-triton-in.tgz", cold["key"])
            warm = v._triton_cache(dest, v.BASE, (7, 5), torch, {}, "fixture/model", "rev")
            self.assertTrue(warm["carried"])
            self.assertEqual(warm["key"], cold["key"])
            different_gpu = v._triton_cache(dest, v.BASE, (8, 9), torch, {}, "fixture/model", "rev")
            self.assertFalse(different_gpu["carried"])
            self.assertNotEqual(different_gpu["key"], cold["key"])


class VllmStreamTests(unittest.IsolatedAsyncioTestCase):
    async def _case(self, cancel_first=False):
        engine = SimpleNamespace(model_config=SimpleNamespace(model="fixture/model"), aborted=[])
        tokenizer = type("Tokenizer", (), {"__len__": lambda self: 256})()
        async def generate(prompt, params, rid):
            await asyncio.sleep(0)
            yield SimpleNamespace(outputs=[SimpleNamespace(text="hello", token_ids=[0], finish_reason=None,
                                                            stop_reason=None)], finished=False)
            yield SimpleNamespace(outputs=[SimpleNamespace(text=" world", token_ids=[1], finish_reason="stop",
                                                            stop_reason="END")], finished=True)
        async def abort(rid):
            engine.aborted.append(rid)
        engine.generate = generate
        engine.abort = abort
        module = ModuleType("vllm")
        module.SamplingParams = lambda **kwargs: kwargs
        sampling = ModuleType("vllm.sampling_params")
        sampling.RequestOutputKind = SimpleNamespace(DELTA="delta")
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as work:
            marker = Path(work) / "cancel"
            if cancel_first:
                marker.touch()
            with patch.dict(sys.modules, {"vllm": module, "vllm.sampling_params": sampling}), patch.object(
                    v, "_prompt", return_value=([1, 2, 3], None, "")):
                await v._generate(engine, tokenizer, 32, {"settings": asdict(GenSettings()), "messages": []}, marker, out)
        return [json.loads(line) for line in out.getvalue().splitlines()], engine.aborted

    async def test_token_based_ttft_and_stop_marker(self):
        rows, aborted = await self._case()
        self.assertEqual(rows[0], {"event": "prefill", "value": {"tokens": 3}})
        done = next(row["value"] for row in rows if row["event"] == "done")
        self.assertEqual((done["text"], done["completion_tokens"], done["stop_sequence"]), ("hello world", 2, "END"))
        self.assertGreater(done["ttft"], 0.)
        self.assertEqual(aborted, [])

    async def test_cancel_aborts_vllm_request(self):
        rows, aborted = await self._case(cancel_first=True)
        self.assertEqual(rows[-1]["value"]["finish"], "cancelled")
        self.assertEqual(len(aborted), 1)
