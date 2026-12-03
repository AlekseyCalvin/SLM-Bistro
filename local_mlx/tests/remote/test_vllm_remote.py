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
import time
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
    def setUp(self):
        # Engine options install suffix decoding or the KV800 plugin on the worker; unit tests never install.
        self.suffix_patch = patch.object(v, "_ensure_suffix_decoding", return_value="present")
        self.suffix_patch.start()
        self.addCleanup(patch.stopall)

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
        # Speculation auto / prompt lookup / mtp / eagle, single LoRA, and FP8 weights/KV remain eligible for vLLM.
        for ok_update in [{"speculative": {"mode": "auto"}}, {"speculative": {"mode": "prompt lookup"}},
                          {"speculative": {"mode": "mtp"}}, {"speculative": {"mode": "eagle", "repo": "x/eagle3"}},
                          {"precision": "fp8"}, {"kv": {"format": "torch-fp8"}}, {"attention": "faturing"},
                          {"adapters": [{"path": "user/lora-adapter", "weight": 0.75}]}]:
            self.assertTrue(v.eligible(LoadSpec(**(base | ok_update))), ok_update)
        for update in [{"adapters": [{"path": "a/one"}, {"path": "b/two"}]},
                       {"adapters": {"0": {"path": "a/one"}, "merge": True}},
                       {"kv": {"host_offload": True}}, {"compile": True},
                       {"kernel_policy": "auto"}, {"backend": "torch-cpu"}, {"precision": "quanto_int4"}]:
            self.assertFalse(v.eligible(LoadSpec(**(base | update))))

    def test_vllm_lora_scaling_and_worker_log_stream_and_token_isolation(self):
        from bistro_local.engine import remote_runtime

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ad = root / "my-lora"
            ad.mkdir()
            (ad / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 24, "lora_alpha": 48}))
            (ad / "adapter_model.safetensors").write_bytes(b"stub")
            info = v._prepare_vllm_lora(root, [{"path": str(ad), "w": 0.5, "label": "my-lora"}])
            self.assertEqual(info["rank"], 24)
            self.assertEqual(info["max_rank"], 32)
            scaled_cfg = json.loads((Path(info["dir"]) / "adapter_config.json").read_text())
            self.assertAlmostEqual(scaled_cfg["lora_alpha"], 24.0)
            self.assertTrue((Path(info["dir"]) / "adapter_model.safetensors").exists())

            # Non-LoRA PEFT raises Unsupported so it routes cleanly to Transformers.
            dora = root / "dora"
            dora.mkdir()
            (dora / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "use_dora": True, "r": 8}))
            with self.assertRaises(v.Unsupported):
                v._prepare_vllm_lora(root, [{"path": str(dora), "w": 1.0, "label": "dora"}])

            # Worker log lines piggyback into Activity cleanly without ANSI escapes or raw Activity JSON.
            t = remote_runtime.Transport(dict(id="logtest", provider="colab", resource="unused", deadline=time.time() + 60))
            seen = []
            with patch.object(remote_runtime.progress, "activity", side_effect=lambda kind, text: seen.append((kind, text))):
                t._emit_worker_log(b"\x1b[32mINFO vLLM engine ready\x1b[0m\n[BISTRO Activity] {\"ignored\":true}\nsecond line\n")
            self.assertEqual(seen, [("remote", "INFO vLLM engine ready"), ("remote", "second line")])

            # Local images are inlined as base64 data URLs before remote transport.
            img = root / "dot.png"
            img.write_bytes(b"\x89PNG\r\n\x1a\n")
            inlined = remote_runtime.inline_local_media([{"role": "user", "content": [{"type": "image", "image": str(img)}]}])
            self.assertTrue(inlined[0]["content"][0]["image"].startswith("data:image/png;base64,"))

    def test_deck_speculative_fp8_kv_cuda_graphs_and_batching(self):
        # Auto speculation chooses vLLM's n-gram lookup (3-gram floor) on standard models and mtp when the
        # checkpoint has MTP heads; per-request acceptance metrics are switched on at the engine.
        auto_std = v.engine_options(LoadSpec("Qwen/Qwen3-8B-AWQ", backend="torch-cuda",
                                             speculative={"mode": "auto", "tokens": 4}),
                                    {"quantization_config": {"quant_method": "awq"}}, (7, 5))
        self.assertEqual(auto_std["speculative_config"]["method"], "ngram")
        self.assertEqual(auto_std["speculative_config"]["prompt_lookup_min"], 3)
        self.assertEqual(auto_std["speculative_config"]["num_speculative_tokens"], 4)
        self.assertEqual(auto_std["per_request_spec_decode_metrics"], "summary")
        guarded = v.engine_options(LoadSpec("Qwen/Qwen3-8B-AWQ", backend="torch-cuda",
                                            speculative={"mode": "auto", "tokens": 4, "min_n": 4}),
                                   {"quantization_config": {"quant_method": "awq"}}, (7, 5))
        self.assertEqual(guarded["speculative_config"]["prompt_lookup_min"], 4)
        stepped_down = v.engine_options(LoadSpec("Qwen/Qwen3-8B-AWQ", backend="torch-cuda",
                                                 speculative={"mode": "auto", "resolved_mode": "off"}),
                                        {"quantization_config": {"quant_method": "awq"}}, (7, 5))
        self.assertNotIn("speculative_config", stepped_down)
        # Suffix decoding: its width is a ceiling (default 16, up to 32), and arctic-inference is ensured on the worker.
        with patch.object(v, "_ensure_suffix_decoding") as ensure:
            suffix = v.engine_options(LoadSpec("Qwen/Qwen3-8B-AWQ", backend="torch-cuda", speculative={"mode": "suffix"}),
                                      {"quantization_config": {"quant_method": "awq"}}, (7, 5))
            solo = v.engine_options(LoadSpec("Qwen/Qwen3-8B-AWQ", backend="torch-cuda",
                                             speculative={"mode": "suffix", "tokens": 40, "corpus": False}),
                                    {"quantization_config": {"quant_method": "awq"}}, (7, 5))
        self.assertEqual(ensure.call_count, 2)
        self.assertEqual(suffix["speculative_config"], {"method": "suffix", "num_speculative_tokens": 16})
        self.assertEqual(solo["speculative_config"]["num_speculative_tokens"], 32)
        self.assertEqual(solo["speculative_config"]["suffix_decoding_max_cached_requests"], 0)

        self.assertNotIn("per_request_spec_decode_metrics", stepped_down)
        self.assertEqual(auto_std["compilation_config"]["cudagraph_mode"], "FULL")
        self.assertEqual(auto_std["compilation_config"]["cudagraph_capture_sizes"], [1, 2, 3, 4, 5, 8, 10, 20, 40])

        # Explicit prompt lookup sets prompt_lookup_min >= 3 so 1-token matches never fire on long prompts.
        pinned_ngram = v.engine_options(LoadSpec("Qwen/Qwen3-8B-AWQ", backend="torch-cuda",
                                                 speculative={"mode": "prompt lookup", "tokens": 4}),
                                        {"quantization_config": {"quant_method": "awq"}}, (7, 5))
        self.assertEqual(pinned_ngram["speculative_config"]["method"], "ngram")
        self.assertGreaterEqual(pinned_ngram["speculative_config"]["prompt_lookup_min"], 3)

        auto_mtp = v.engine_options(LoadSpec("Qwen/Qwen3.5-9B", backend="torch-cuda",
                                             speculative={"mode": "auto", "tokens": 4}),
                                    {"num_nextn_predict_layers": 2}, (8, 9))
        self.assertEqual(auto_mtp["speculative_config"], {"method": "mtp", "num_speculative_tokens": 2})

        eagle = v.engine_options(LoadSpec("Qwen/Qwen3-8B", backend="torch-cuda",
                                          speculative={"mode": "eagle", "repo": "yuhuili/EAGLE3-Qwen3-8B", "tokens": 3}),
                                 {}, (8, 9))
        self.assertEqual(eagle["speculative_config"]["method"], "eagle3")
        self.assertEqual(eagle["speculative_config"]["model"], "yuhuili/EAGLE3-Qwen3-8B")

        # A DFlash block drafter proposes its whole block (b16 -> 15 tokens, as the z-lab cards pass to vLLM);
        # the 8-token ceiling of per-token drafters does not cut it short.
        for spec in ({"mode": "dflash", "repo": "z-lab/Qwen3-8B-DFlash-b16"},
                     {"mode": "draft model", "repo": "z-lab/Qwen3-8B-DFlash-b16"}):
            block = v.engine_options(LoadSpec("Qwen/Qwen3-8B", backend="torch-cuda", speculative=spec), {}, (8, 9))
            self.assertEqual(block["speculative_config"],
                             {"method": "dflash", "model": "z-lab/Qwen3-8B-DFlash-b16", "num_speculative_tokens": 15,
                              "draft_load_config": {"load_format": "auto"}})
            self.assertEqual(block["attention_backend"], "FLASH_ATTN")
        wide = v.engine_options(LoadSpec("Qwen/Qwen3-8B", backend="torch-cuda",
                                         speculative={"mode": "eagle", "repo": "x/eagle3", "tokens": 15}), {}, (8, 9))
        self.assertEqual(wide["speculative_config"]["num_speculative_tokens"], 8)

        # Explicit BF16 on L4 is honored without silent FP8; explicit FP8 enables fp8_per_channel.
        bf16_l4 = v.engine_options(LoadSpec("fixture/model", backend="torch-cuda", precision="bf16"), {}, (8, 9))
        self.assertNotIn("quantization", bf16_l4)
        fp8_l4 = v.engine_options(LoadSpec("fixture/model", backend="torch-cuda", precision="fp8",
                                           kv={"format": "torch-fp8"}, max_batch=16, cuda_graphs="full"),
                                  {}, (8, 9))
        self.assertEqual(fp8_l4["quantization"], "fp8_per_channel")
        self.assertEqual(fp8_l4["kv_cache_dtype"], "fp8_e4m3")
        self.assertEqual(fp8_l4["max_num_seqs"], 16)
        self.assertEqual(fp8_l4["compilation_config"]["cudagraph_mode"], "FULL_AND_PIECEWISE")
        self.assertEqual(fp8_l4["compilation_config"]["cudagraph_capture_sizes"], [1, 2, 4, 8, 16])

        # CUDA graphs off -> enforce_eager.
        eager = v.engine_options(LoadSpec("fixture/model", backend="torch-cuda", cuda_graphs="off"), {}, (7, 5))
        self.assertTrue(eager["enforce_eager"])
        self.assertEqual(eager["compilation_config"]["cudagraph_mode"], "NONE")

    def test_suffix_decoding_installs_the_published_wheel_for_this_python(self):
        import types
        self.suffix_patch.stop()
        tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
        installed = []

        def pip(*args):
            installed.append(args)
            package = types.ModuleType("arctic_inference")
            package.__path__ = []
            sys.modules["arctic_inference"] = package
            sys.modules["arctic_inference.suffix_decoding"] = types.ModuleType("arctic_inference.suffix_decoding")

        with (patch.dict(sys.modules, {"arctic_inference": None, "arctic_inference.suffix_decoding": None}),
              patch.object(v, "_published_file", return_value=Path("/wheels/a.whl")) as published,
              patch.object(v, "_pip", side_effect=pip)):
            self.assertEqual(v._ensure_suffix_decoding(), "published wheel")
        name = published.call_args.args[0]
        self.assertTrue(name.startswith(f"wheels/arctic_inference-{v.ARCTIC_VERSION}-{tag}-{tag}-linux_"))
        self.assertEqual(published.call_args.args[1], v.ARCTIC_REVISION)
        self.assertEqual(installed, [("install", "-q", "--no-deps", "/wheels/a.whl")])

    def test_draft_checkpoints_load_safetensors_or_bin(self):
        qwen = {"architectures": ["Qwen3ForCausalLM"]}
        eagle = v.engine_options(LoadSpec("Qwen/Qwen3-8B", backend="torch-cuda",
                                          speculative={"mode": "eagle", "repo": "AngelSlim/Qwen3-8B_eagle3"}),
                                 qwen, (8, 9))
        self.assertEqual(eagle["speculative_config"]["draft_load_config"], {"load_format": "auto"})
        self.assertEqual(eagle["load_format"], "safetensors")
        lookup = v.engine_options(LoadSpec("Qwen/Qwen3-8B", backend="torch-cuda",
                                           speculative={"mode": "prompt lookup"}), qwen, (8, 9))
        self.assertNotIn("draft_load_config", lookup["speculative_config"])

    def test_lfm3_kv800_runs_through_the_vllm_plugin(self):
        import types
        lfm3 = {"architectures": ["Lfm3ForCausalLM"]}
        spec = LoadSpec("LiquidAI/LFM3-1.7B-Base", backend="torch-cuda", kv={"format": "lfm3-kv800"})
        self.assertTrue(v.eligible(spec))
        opts = v.engine_options(spec, lfm3, (8, 9))
        self.assertTrue(opts["enforce_eager"])
        self.assertFalse(opts["enable_prefix_caching"])
        self.assertEqual(opts["compilation_config"]["cudagraph_mode"], "NONE")
        # With the full cache the plugin's LFM3 model still keeps conv state only without prefix caching, and
        # it runs no speculative decoding; graphs stay on.
        full = v.engine_options(LoadSpec("LiquidAI/LFM3-1.7B", backend="torch-cuda",
                                         speculative={"mode": "prompt lookup"}), lfm3, (7, 5))
        self.assertFalse(full["enable_prefix_caching"])
        self.assertNotIn("speculative_config", full)
        self.assertNotEqual(full["compilation_config"]["cudagraph_mode"], "NONE")
        with self.assertRaises(v.Unsupported):
            v.engine_options(LoadSpec("Qwen/Qwen3-8B", backend="torch-cuda", kv={"format": "lfm3-kv800"}),
                             {"architectures": ["Qwen3ForCausalLM"]}, (8, 9))
        # Transformers cannot run it, so a load vLLM cannot take says so instead of falling back.
        from bistro_local.engine import remote_worker
        two = LoadSpec("LiquidAI/LFM3-1.7B-Base", backend="torch-cuda", kv={"format": "lfm3-kv800"},
                       adapters=[{"path": "a/x", "w": 1.0}, {"path": "b/y", "w": 1.0}])
        self.assertFalse(v.eligible(two))
        with self.assertRaisesRegex(ValueError, "KV800 runs through vLLM"):
            remote_worker._load_vllm(two, {}, io.StringIO(), None)

        installed = []

        def pip(*args):
            installed.append(args)
            package = types.ModuleType("lfm3_kv800")
            package.__path__ = []
            sys.modules["lfm3_kv800"] = package
            sys.modules["lfm3_kv800.plugin"] = types.ModuleType("lfm3_kv800.plugin")

        with (patch.dict(sys.modules, {"lfm3_kv800": None, "lfm3_kv800.plugin": None}),
              patch.object(v, "_published_file", return_value=Path("/wheels/k.whl")) as published,
              patch.object(v, "_pip", side_effect=pip)):
            self.assertEqual(v._ensure_kv800(), "published wheel")
        self.assertEqual(published.call_args.args, (v.KV800_WHEEL, v.KV800_REVISION))
        self.assertEqual(installed, [("install", "-q", "--no-deps", "/wheels/k.whl")])

    def test_adaptive_proposer_and_remote_spec_auto_verdicts(self):
        import numpy as np
        from bistro_local import paths
        from bistro_local.engine import spec_auto, vllm_spec

        cfg = SimpleNamespace(
            speculative_config=SimpleNamespace(num_speculative_tokens=4, prompt_lookup_min=3, prompt_lookup_max=5),
            model_config=SimpleNamespace(max_model_len=4096),
        )
        proposer = vllm_spec.AdaptiveNgramProposer(cfg)

        # 1. Repetitive text immediately matches and proposes full 4 tokens after first acceptance.
        buf = np.zeros((1, 4096), dtype=np.int32)
        phrase = [10, 20, 30, 40, 50, 60, 70, 80]
        seq = phrase + phrase[:4]
        buf[0, :len(seq)] = seq
        draft1 = proposer.propose([[seq[-1]]], np.array([len(seq)], dtype=np.int32), buf)
        self.assertEqual(draft1[0], [50, 60, 70, 80])

        # 2. Non-repetitive 1,828-token prompt produces 0 spurious drafts.
        buf2 = np.zeros((1, 4096), dtype=np.int32)
        long_prompt = list(range(100, 1928))
        buf2[0, :len(long_prompt)] = long_prompt
        draft_long = proposer.propose([[long_prompt[-1]]], np.array([len(long_prompt)], dtype=np.int32), buf2)
        self.assertEqual(draft_long[0], [])

        # 3. Repeated misses trip the per-request gate, returning [] until probe ungates.
        buf3 = np.zeros((1, 4096), dtype=np.int32)
        trick = [1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4]
        buf3[0, :len(trick)] = trick
        d_a = proposer.propose([[4]], np.array([len(trick)], dtype=np.int32), buf3)
        self.assertEqual(d_a[0], [5, 6, 7, 1])
        # Miss #1 (only 1 bonus token returned -> 0 accepted), append another match.
        trick2 = trick + [99, 1, 2, 3, 4]
        buf3[0, :len(trick2)] = trick2
        d_b = proposer.propose([[99]], np.array([len(trick2)], dtype=np.int32), buf3)
        self.assertTrue(len(d_b[0]) > 0)
        # Miss #2 -> should gate on next step!
        trick3 = trick2 + [88, 1, 2, 3, 4]
        buf3[0, :len(trick3)] = trick3
        d_c = proposer.propose([[88]], np.array([len(trick3)], dtype=np.int32), buf3)
        self.assertEqual(d_c[0], [])

        # 4. Remote spec_auto learns plain baseline + repetitive win + low-acceptance guard per GPU scope.
        with tempfile.TemporaryDirectory() as tmp, patch.object(paths, "SETTINGS_DIR", Path(tmp)):
            spec_auto.observe_remote("Qwen/Qwen3-8B-AWQ", "rev1", "Tesla T4", {"mode": "off"},
                                     tok_s=29.2, tokens=120, prompt_tokens=1828, plain=True)
            spec_auto.observe_remote("Qwen/Qwen3-8B-AWQ", "rev1", "Tesla T4",
                                     {"mode": "prompt lookup", "rung": "lookup", "auto": True},
                                     tok_s=133.0, tokens=120, prompt_tokens=40, drafted=96, accepted=92, drafts=24)
            cold_ok = spec_auto.resolve_remote("Qwen/Qwen3-8B-AWQ", "rev1", "Colab T4 Standard")
            self.assertTrue(cold_ok["learned"])
            self.assertFalse(cold_ok["guard"])
            # Now simulate a loss on a long prompt -> guard flips True and persists for cold sessions!
            obs = spec_auto.observe_remote("Qwen/Qwen3-8B-AWQ", "rev1", "Tesla T4",
                                           {"mode": "prompt lookup", "rung": "lookup", "auto": True},
                                           tok_s=25.0, tokens=120, prompt_tokens=1828, drafted=40, accepted=1, drafts=10)
            self.assertTrue(obs["guard"])
            cold_guarded = spec_auto.resolve_remote("Qwen/Qwen3-8B-AWQ", "", "Tesla T4")
            self.assertTrue(cold_guarded["guard"])
            self.assertEqual(cold_guarded["min_n"], 4)
            # Separate L4 GPU scope stays unaffected by T4 verdict!
            l4_cold = spec_auto.resolve_remote("Qwen/Qwen3-8B-AWQ", "rev1", "NVIDIA L4")
            self.assertFalse(l4_cold["learned"])
            self.assertFalse(l4_cold["guard"])
            # The T4 has a repetitive win on record, so further long-prompt losses keep guarded lookup.
            for _ in range(3):
                kept = spec_auto.observe_remote("Qwen/Qwen3-8B-AWQ", "rev1", "Tesla T4",
                                                {"mode": "prompt lookup", "rung": "lookup", "auto": True},
                                                tok_s=25.0, tokens=120, prompt_tokens=1828, drafted=40, accepted=1)
            self.assertEqual(kept["rung"], "lookup")

        # 5. Guarded lookup that keeps losing, with no workload where it won, steps down to plain decoding.
        with tempfile.TemporaryDirectory() as tmp, patch.object(paths, "SETTINGS_DIR", Path(tmp)):
            spec_auto.observe_remote("Qwen/Qwen3-8B-AWQ", "", "NVIDIA L4", {"mode": "off"},
                                     tok_s=45.4, tokens=120, prompt_tokens=1828, plain=True)
            lookup = {"mode": "prompt lookup", "rung": "lookup", "auto": True}
            for _ in range(3):
                obs = spec_auto.observe_remote("Qwen/Qwen3-8B-AWQ", "", "NVIDIA L4", lookup,
                                               tok_s=40.0, tokens=120, prompt_tokens=1828, drafted=40, accepted=2)
            self.assertEqual(obs["rung"], "off")
            cold_off = spec_auto.resolve_remote("Qwen/Qwen3-8B-AWQ", "", "NVIDIA L4")
            self.assertEqual(cold_off["resolved_mode"], "off")
            self.assertIn("plain decoding", cold_off["reason"])

        # 6. A paired DFlash draft leads on GPUs with FLASH_ATTN (L4 and newer), not on the T4; two measured
        #    losses against plain decoding step it down to lookup, and cold sessions then start on lookup.
        draft = "z-lab/Qwen3-8B-DFlash-b16"
        with tempfile.TemporaryDirectory() as tmp, patch.object(paths, "SETTINGS_DIR", Path(tmp)):
            t4 = spec_auto.resolve_remote("Qwen/Qwen3-8B", "", "Tesla T4", dflash=draft)
            self.assertEqual((t4["resolved_mode"], t4["candidates"]), ("suffix", ["suffix", "lookup", "off"]))
            l4 = spec_auto.resolve_remote("Qwen/Qwen3-8B", "", "NVIDIA L4", dflash=draft)
            self.assertEqual((l4["resolved_mode"], l4["repo"], l4["tokens"]), ("dflash", draft, 15))
            self.assertEqual(l4["candidates"], ["dflash", "suffix", "lookup", "off"])
            opts = v.engine_options(LoadSpec("Qwen/Qwen3-8B", backend="torch-cuda", speculative=l4), {}, (8, 9))
            self.assertEqual(opts["speculative_config"],
                             {"method": "dflash", "model": draft, "num_speculative_tokens": 15,
                              "draft_load_config": {"load_format": "auto"}})
            spec_auto.observe_remote("Qwen/Qwen3-8B", "", "NVIDIA L4", {"mode": "off"},
                                     tok_s=47.0, tokens=120, prompt_tokens=40, plain=True)
            ran = {"mode": "dflash", "rung": "dflash", "auto": True, "candidates": l4["candidates"]}
            for _ in range(2):
                obs = spec_auto.observe_remote("Qwen/Qwen3-8B", "", "NVIDIA L4", ran,
                                               tok_s=30.0, tokens=120, prompt_tokens=40, drafted=150, accepted=20)
            self.assertEqual(obs["rung"], "suffix")
            again = spec_auto.resolve_remote("Qwen/Qwen3-8B", "", "NVIDIA L4", dflash=draft)
            self.assertEqual(again["resolved_mode"], "suffix")
            self.assertIn("stepped down from DFlash to suffix decoding", again["reason"])
            # Suffix runs with full graphs on Triton attention, so steps that draft nothing stay on a graph.
            suffix_opts = v.engine_options(LoadSpec("Qwen/Qwen3-8B-AWQ", backend="torch-cuda", speculative=again),
                                           {"quantization_config": {"quant_method": "awq"}}, (8, 9))
            self.assertEqual(suffix_opts["speculative_config"], {"method": "suffix", "num_speculative_tokens": 16})
            self.assertEqual(suffix_opts["attention_backend"], "TRITON_ATTN")
            self.assertEqual(suffix_opts["compilation_config"]["cudagraph_mode"], "FULL")
            # Two measured losses step suffix down to lookup.
            ran = {"mode": "suffix", "rung": "suffix", "auto": True, "candidates": again["candidates"]}
            for _ in range(2):
                obs = spec_auto.observe_remote("Qwen/Qwen3-8B", "", "NVIDIA L4", ran,
                                               tok_s=30.0, tokens=120, prompt_tokens=40, drafted=40, accepted=4)
            self.assertEqual(obs["rung"], "lookup")

    def test_launch_plan_l4_fp8_weight_projection_and_gpu_detection(self):
        from bistro_local.engine import launch_plan as lp

        self.assertTrue(lp._is_fp8_gpu("NVIDIA L4"))
        self.assertTrue(lp._is_fp8_gpu("Colab L4"))
        self.assertTrue(lp._is_fp8_gpu("NVIDIA H100"))
        self.assertTrue(lp._is_fp8_gpu("NVIDIA RTX PRO 6000"))
        self.assertFalse(lp._is_fp8_gpu("Tesla T4"))
        self.assertFalse(lp._is_fp8_gpu("NVIDIA A100-SXM4-40GB"))
        # Linear module in BF16 (2 bytes/param) shrinks to 1 byte/param + 4B/row scale under fp8_per_channel.
        lin = {"name": "model.layers.0.mlp.gate_proj", "params": 4096 * 12288, "bytes": 4096 * 12288 * 2,
               "in": 4096, "out": 12288, "layer": 0, "weight_dtype": "BF16"}
        fp8_b = lp._module_bytes(lin, "mlp", "fp8", 36, 2)
        self.assertEqual(fp8_b, 4096 * 12288 + 12288 * 4)
        # Embeddings stay in BF16 (stored bytes).
        emb = {"name": "model.embed_tokens", "params": 151936 * 4096, "bytes": 151936 * 4096 * 2,
               "in": 151936, "out": 4096, "layer": None, "weight_dtype": "BF16"}
        self.assertEqual(lp._module_bytes(emb, "embeddings", "fp8", 36, 2), emb["bytes"])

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
        with (tempfile.TemporaryDirectory() as src, tempfile.TemporaryDirectory() as dst, patch.dict("os.environ"),
              patch.object(v, "PUBLISHED_TRITON", ("fixture/cache", None))):
            source, dest = Path(src), Path(dst)
            cold = v._triton_cache(source, v.BASE, (7, 5), torch, {}, "fixture/model", "rev")
            cache = source / "s1-triton" / cold["key"]
            group = cache / "triton" / "kernel-key"
            group.mkdir(parents=True)
            cubin = group / "fixture.cubin"
            cubin.write_bytes(b"fixture")
            (group / "__grp__fixture.json").write_text(json.dumps({"child_paths": {cubin.name: str(cubin)}}))
            (group / "__grp__missing.json").write_text(
                json.dumps({"child_paths": {"absent.cubin": str(group / "absent.cubin")}}))
            compile_cache.pack(cache, dest / "vllm-triton-in.tgz", cold["key"])
            warm = v._triton_cache(dest, v.BASE, (7, 5), torch, {}, "fixture/model", "rev")
            self.assertTrue(warm["carried"])
            self.assertEqual(warm["key"], cold["key"])
            self.assertEqual((warm["rebased_groups"], warm["discarded_groups"]), (1, 1))
            received = dest / group.relative_to(source)
            self.assertEqual(json.loads((received / "__grp__fixture.json").read_text()),
                             {"child_paths": {cubin.name: str(received / cubin.name)}})
            self.assertFalse((received / "__grp__missing.json").exists())
            cache_copy = dest / "vllm-triton-out.tgz"
            cache_copy.write_bytes((dest / "vllm-triton-in.tgz").read_bytes())
            replay = v._triton_cache(dest, v.BASE, (7, 5), torch, {}, "fixture/model", "rev", replay=True)
            self.assertEqual(replay["origin"], "replay")
            self.assertEqual(replay["key"], warm["key"])
            replay_group = dest / "s1-triton-replay" / replay["key"] / "triton" / "kernel-key"
            self.assertEqual(json.loads((replay_group / "__grp__fixture.json").read_text()),
                             {"child_paths": {cubin.name: str(replay_group / cubin.name)}})
            different_gpu = v._triton_cache(dest, v.BASE, (8, 9), torch, {}, "fixture/model", "rev")
            self.assertFalse(different_gpu["carried"])
            self.assertNotEqual(different_gpu["key"], cold["key"])

    def test_environment_layer_round_trip_without_resolving_pip(self):
        import os
        import sys

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "environment"
            root.mkdir()
            source = Path(folder) / "source"
            (source / "vllm").mkdir(parents=True)
            (source / "vllm" / "__init__.py").write_text("fixture = True\n")
            (source / "cutlass-path.pth").write_text("cutlass-overlay\n")
            (source / "cutlass-overlay").mkdir()
            (source / "cutlass-overlay" / "dsl.py").write_text("fixture = True\n")
            (source / v._ENV_DEPS).write_text(json.dumps({"key": "a" * 64, "packages": []}))
            key = "a" * 64
            archive = Path(folder) / f"in-environment-{key}.tgz"
            receipt = v._pack_environment(archive, source, key)
            self.assertEqual(receipt["key"], key)
            self.assertEqual(receipt["archive_bytes"], archive.stat().st_size)
            self.assertFalse(v._restore_environment(archive, root / "wrong", "b" * 64))
            with (patch.dict(os.environ), patch.object(sys, "path", sys.path[:]),
                  patch.object(v, "_environment_key", return_value=key), patch.object(v, "_pip") as pip,
                  patch.object(v, "_wheel_dependencies") as dependencies):
                runtime, row = v._prepare(root, False)
                self.assertEqual(runtime, v.BASE)
                self.assertEqual(row["origin"], "carried")
                pip.assert_not_called()
                dependencies.assert_not_called()
                self.assertTrue((root / v.BASE / "vllm" / "__init__.py").is_file())
                self.assertIn(str(root / v.BASE / "cutlass-overlay"), os.environ["PYTHONPATH"].split(os.pathsep))

    def test_stock_seed_copies_only_complete_compiler_groups(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "stock"
            candidate = Path(folder) / "candidate"
            group = source / ("A" * 52)
            group.mkdir(parents=True)
            binary = group / "fixture.cubin"
            binary.write_bytes(b"compiled")
            manifest = group / "__grp__fixture.json"
            manifest.write_text(json.dumps({"child_paths": {binary.name: str(binary)}}))
            (group / "__grp__incomplete.json").write_text(json.dumps({"child_paths": {"missing": "missing"}}))
            (group / "fixture.autotune.json").write_text("{}")
            (source / "vllm-state").mkdir()
            (source / "vllm-state" / "plan.json").write_text("{}")
            self.assertEqual(v._seed_triton_groups(source, candidate), 1)
            self.assertEqual(v._relocate_triton_groups(candidate / "triton")["rebased_groups"], 1)
            received = candidate / "triton" / group.name
            self.assertEqual(sorted(f.name for f in received.iterdir()), [manifest.name, binary.name])
            self.assertEqual(json.loads((received / manifest.name).read_text())["child_paths"],
                             {binary.name: str(received / binary.name)})
            self.assertEqual(list((candidate / "triton").iterdir()), [received])

    def test_greedy_comparison_reports_first_token_and_length_departures(self):
        self.assertTrue(v._greedy_result([2, 3, 5], [2, 3, 5])["greedy_exact"])
        self.assertEqual(v._greedy_result([2, 3, 5], [2, 4, 9])["first_departure"],
                         {"index": 1, "reference": 3, "candidate": 4})
        self.assertEqual(v._greedy_result([2, 3, 5], [2, 3])["first_departure"],
                         {"index": 2, "reference": 5, "candidate": None})

    def test_loop_shared_weights_avoids_duplicate_gpu_allocs_and_matches_forward(self):
        import torch
        from torch import nn

        process_calls = []

        class FakeQuantMethod:
            def process_weights_after_loading(self, mod):
                process_calls.append(mod.prefix)
                if mod.weight.is_meta:
                    raise RuntimeError("meta tensor passed to process_weights_after_loading")
                mod.weight = nn.Parameter(mod.weight.data * 2.0, requires_grad=False)
                mod.weight_scale = torch.tensor(0.5, device=mod.weight.device)

        class FakeLinear(nn.Module):
            def __init__(self, d, prefix):
                super().__init__()
                self.prefix = prefix
                self.quant_method = FakeQuantMethod()
                self.weight = nn.Parameter(torch.empty(d, d), requires_grad=False)

            def forward(self, x):
                return (x @ self.weight.t()) * getattr(self, "weight_scale", 1.0)

        class FakeAttn(nn.Module):
            def __init__(self, idx, d):
                super().__init__()
                self.layer_idx = idx
                self.proj = FakeLinear(d, f"attn.{idx}")
                self.register_buffer("cos_sin", torch.ones(d))

            def forward(self, x):
                return self.proj(x) + self.cos_sin

        class FakeDecoderLayer(nn.Module):
            def __init__(self, vllm_config, layer_type, prefix):
                super().__init__()
                self.layer_idx = int(prefix.rsplit(".", 1)[-1])
                self.layer_type = layer_type
                self.self_attn = FakeAttn(self.layer_idx, 4)

            def forward(self, x):
                return self.self_attn(x)

        class FakeAutoWeightsLoader:
            def __init__(self, root):
                self.root = root

            def load_weights(self, weights):
                params = dict(self.root.named_parameters())
                loaded = set()
                for name, tensor in weights:
                    if name in params:
                        params[name].data.copy_(tensor)
                        loaded.add(name)
                return loaded

        class FakeLoopModel(nn.Module):
            def __init__(self, *, vllm_config, prefix=""):
                super().__init__()
                self.config = vllm_config.model_config.hf_text_config
                self.layers = nn.ModuleList(
                    mod.SenseNovaLoopDecoderLayer(vllm_config, lt, f"{prefix}.layers.{i}")
                    for i, lt in enumerate(self.config.layer_types)
                )

            def forward(self, x):
                for layer in self.layers:
                    x = layer(x)
                return x

            def share_loop_parameters(self):
                first = {}
                for physical, layer in zip(self.config.loop_physical_indices, self.layers):
                    if physical not in first:
                        first[physical] = layer
                        continue
                    for name, param in first[physical].named_parameters():
                        parent, _, leaf = name.rpartition(".")
                        setattr(layer.get_submodule(parent), leaf, param)

        class FakeLoopForCG(nn.Module):
            def __init__(self, *, vllm_config, prefix=""):
                super().__init__()
                self.config = vllm_config.model_config.hf_text_config
                self.model = mod.SenseNovaLoopModel(vllm_config=vllm_config, prefix="model")

            def load_weights(self, weights):
                destinations = {}
                for execution, physical in enumerate(self.config.loop_physical_indices):
                    destinations.setdefault(physical, []).append(execution)

                def expanded():
                    for name, w in weights:
                        if name.startswith("model.layers."):
                            _, _, idx, suf = name.split(".", 3)
                            for ex in destinations[int(idx)]:
                                yield f"model.layers.{ex}.{suf}", w
                        else:
                            yield name, w

                return mod.AutoWeightsLoader(self).load_weights(expanded())

            def process_weights_after_loading(self):
                self.model.share_loop_parameters()

            def forward(self, x):
                return self.model(x)

        mod = ModuleType("vllm.model_executor.models.sensenova_loop")
        mod.SenseNovaLoopDecoderLayer = FakeDecoderLayer
        mod.SenseNovaLoopModel = FakeLoopModel
        mod.SenseNovaLoopForConditionalGeneration = FakeLoopForCG
        mod.AutoWeightsLoader = FakeAutoWeightsLoader

        # 4 physical layers unrolled into 6 execution layers (layers 3 & 4 repeat physical 1 & 2)
        cfg = SimpleNamespace(
            loop_physical_indices=[0, 1, 2, 1, 2, 3],
            layer_types=["full_attention"] * 6,
        )
        vcfg = SimpleNamespace(model_config=SimpleNamespace(hf_text_config=cfg))
        torch.manual_seed(7)
        ckpt = [(f"model.layers.{p}.self_attn.proj.weight", torch.randn(4, 4)) for p in range(4)]
        x = torch.randn(2, 4)

        # Reference unpatched run
        ref = FakeLoopForCG(vllm_config=vcfg)
        ref.load_weights(ckpt)
        for m in ref.modules():
            qm = getattr(m, "quant_method", None)
            if qm is not None:
                qm.process_weights_after_loading(m)
        ref.process_weights_after_loading()
        y_ref = ref(x)

        # Patched run via _loop_shared_weights
        process_calls.clear()
        vllm_pkg = ModuleType("vllm")
        vllm_me = ModuleType("vllm.model_executor")
        vllm_models = ModuleType("vllm.model_executor.models")
        vllm_models.sensenova_loop = mod
        with patch.dict(sys.modules, {
            "vllm": vllm_pkg,
            "vllm.model_executor": vllm_me,
            "vllm.model_executor.models": vllm_models,
            "vllm.model_executor.models.sensenova_loop": mod,
        }):
            v._loop_shared_weights()
            cand = mod.SenseNovaLoopForConditionalGeneration(vllm_config=vcfg)

            # Repeated layers 3 & 4 start on meta (0 GPU bytes) with deferred quant_method
            for idx in (0, 1, 2, 5):
                self.assertFalse(cand.model.layers[idx].self_attn.proj.weight.is_meta)
                self.assertIsNotNone(cand.model.layers[idx].self_attn.proj.quant_method)
            for idx in (3, 4):
                self.assertTrue(cand.model.layers[idx].self_attn.proj.weight.is_meta)
                self.assertIsNone(cand.model.layers[idx].self_attn.proj.quant_method)

            # Strict weight tracking sees all 6 layers initialized while only loading 4 physical tensors
            expected_names = {name for name, _ in cand.named_parameters()}
            loaded = cand.load_weights(ckpt)
            self.assertEqual(expected_names - loaded, set())

            # Quant post-processing runs on the 4 physical layers only (never double-processed or meta)
            for m in cand.modules():
                qm = getattr(m, "quant_method", None)
                if qm is not None:
                    qm.process_weights_after_loading(m)
            self.assertEqual(sorted(process_calls), ["attn.0", "attn.1", "attn.2", "attn.5"])

            # Finalize shares parameters, buffers, quant_method and post-processed attrs; zero meta left
            cand.process_weights_after_loading()
            self.assertFalse(any(p.is_meta for p in cand.parameters()))
            self.assertFalse(any(b.is_meta for b in cand.buffers()))
            self.assertIs(cand.model.layers[3].self_attn.proj.weight, cand.model.layers[1].self_attn.proj.weight)
            self.assertIs(cand.model.layers[4].self_attn.proj.weight, cand.model.layers[2].self_attn.proj.weight)
            self.assertIsNot(cand.model.layers[3].self_attn, cand.model.layers[1].self_attn)
            self.assertEqual(cand.model.layers[3].self_attn.layer_idx, 3)
            self.assertIsNotNone(cand.model.layers[3].self_attn.proj.quant_method)
            torch.testing.assert_close(cand(x), y_ref, atol=0.0, rtol=0.0)


class VllmDriverTests(unittest.TestCase):
    def _paired(self, draft, depart=False):
        from local_mlx.tests.remote import s1_vllm

        transport = Mock(root=Path("/content/fake"), deadline=1200)
        args = SimpleNamespace(model="ornith", draft=draft, parity="stock", audit=True,
                               minimal_graphs=True, decode_only=True, context_probe=[], kv_fp8=False,
                               faturing_wheel=None, turing_w8a16=False, triton_in=[], environment_in=None,
                               save_environment=None, save_triton=None, verify_artifact=False)
        calls = []
        study = current = None

        def request(name, payload, stop):
            nonlocal study, current
            if name == "load":
                study = payload["_vllm_study"]
                current = "mtp" if study.get("mtp") else study.get("speculative", {}).get("method", "stock")
                cache = {"key": "b" * 64 if current == "stock" else "a" * 64}
                yield "end", {"backend": "vllm-cuda", "execution": {"vllm": {"triton_cache": cache}}}
            calls.append((name, current))
            if name == "generate":
                yield "text", current
                yield "stats", {"completion_tokens": 64, "ttft": .1}
                yield "done", {"text": current}
            if name == "vllm_parity":
                self.assertTrue(study.get("greedy"), f"{current} did not load in greedy mode")
                self.assertEqual(set(payload), {"prompt", "tokens"})
                tokens = [7] * payload["tokens"]
                if depart and current == draft:
                    tokens[2] = 9
                yield "end", {"prompt": [1, 2], "tokens": tokens, "speculative": current}
            if name == "vllm_measure":
                yield "end", {"route": current}

        transport.request.side_effect = request
        report = {}
        if depart:
            with self.assertRaisesRegex(ValueError, "Greedy verification failed"):
                s1_vllm._run(transport, args, report)
        else:
            with patch("builtins.print"):
                s1_vllm._run(transport, args, report)
        return report, calls, study

    def test_draft_oracle_compares_the_loaded_candidate_before_timing(self):
        for draft in ("mtp", "ngram"):
            with self.subTest(draft=draft):
                report, calls, study = self._paired(draft)
                self.assertIn(("vllm_parity", draft), calls)
                self.assertLess(calls.index(("load", draft)), calls.index(("vllm_parity", draft)))
                self.assertLess(calls.index(("vllm_parity", draft)), calls.index(("vllm_measure", draft)))
                self.assertTrue(study["greedy"])
                self.assertEqual(study["triton_seed"], "b" * 64)
                self.assertEqual(report["chat"]["done"]["text"], draft)
                self.assertEqual(report["parity"]["free_form"]["speculative"], draft)
                self.assertTrue(report["parity"]["repeat"]["greedy_exact"])
                self.assertEqual(report["bench"]["free_form"]["route"], draft)

    def test_candidate_departure_keeps_the_oracle_closed(self):
        with patch("builtins.print"):
            report, calls, _ = self._paired("mtp", depart=True)
        self.assertEqual(report["parity"]["free_form"]["first_departure"],
                         {"index": 2, "reference": 7, "candidate": 9})
        self.assertNotIn(("vllm_measure", "mtp"), calls)

    def test_environment_upload_reassembles_chunks_and_retries_lost_ack(self):
        from local_mlx.tests.remote import s1_vllm

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "environment.tgz"
            source.write_bytes(b"a distinct archive split across chunks")
            transport = Mock(root=root)
            transport.upload.side_effect = lambda file, name: (root / name).write_bytes(file.read_bytes())

            def poll(snippet):
                exec(snippet, {})
                exec(snippet, {})  # The first response can be lost after the VM applies the write.

            transport.poll.side_effect = poll
            s1_vllm._upload_environment(transport, source, block_size=8)
            self.assertGreater(transport.upload.call_count, 1)
            self.assertEqual((root / "in-environment.tgz").read_bytes(), source.read_bytes())
            self.assertFalse(any(root.glob("*.partial")))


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


class RemotePlanAndActivityTests(unittest.TestCase):
    def _fake_model(self):
        return {
            "repo": "Qwen/Qwen3-8B-AWQ",
            "source_path": "/nonexistent/qwen3-8b-awq",
            "backend": "torch-cuda",
            "family": "qwen3",
            "max_context": 40960,
            "hidden": 4096,
            "layers": 36,
            "kv_heads": 8,
            "head_dim": 128,
            "params": 8_000_000_000,
            "dtype": "float16",
            "dtype_bytes": 2,
            "quantized": {"scheme": "awq", "bits": 4, "group_size": 128},
            "config": {"num_hidden_layers": 36, "num_key_value_heads": 8, "head_dim": 128,
                       "hidden_size": 4096, "intermediate_size": 12288, "vocab_size": 151936},
            "raw_config": {"model_type": "qwen3"},
            "files": [{"name": "model.safetensors", "bytes": 5_800_000_000}],
            "tensors": [],
            "weight_bytes": 5_800_000_000,
            "weight_basis": "Fixture AWQ bytes",
        }

    def _remote_backend(self, gpu="Tesla T4", mem_gb=15.0, label="Colab T4 · Standard"):
        total = int(mem_gb * (1 << 30))
        return {
            "id": "remote:abc123",
            "label": label,
            "device": "cuda",
            "available": True,
            "hardware": {
                "gpu": gpu,
                "memory_gb": mem_gb,
                "device_total_bytes": total,
                "device_free_bytes": int(total * 0.96),
                "host_total_bytes": 51 * (1 << 30),
                "host_available_bytes": 46 * (1 << 30),
                "disk_free_bytes": 120 * (1 << 30),
            },
        }

    def test_launch_plan_predicts_vllm_and_paged_kv_for_colab_t4_and_l4(self):
        from bistro_local import quant_store
        from bistro_local.engine import host, launch_plan, state

        model = self._fake_model()
        t4 = self._remote_backend("Tesla T4", 15.0, "Colab T4 · Standard")
        l4 = self._remote_backend("NVIDIA L4", 22.5, "Colab L4 · Standard")
        with patch.object(launch_plan, "_facts", return_value=model), \
             patch.object(launch_plan, "_catalogue", return_value=[]), \
             patch.object(quant_store, "saved_copies", return_value={}), \
             patch.object(state, "read", return_value={"loaded": False, "memory": {}}), \
             patch.object(host, "backends", return_value=[t4]):
            res = launch_plan.plan("Qwen/Qwen3-8B-AWQ", {"backend": "remote:abc123", "precision": "keep", "context": 40960})
        self.assertEqual(res["effective"]["backend"], "vLLM on Colab T4")
        self.assertEqual(res["effective"]["engine"], "vllm")
        self.assertFalse(res["kv"]["policy"]["live_disk"])
        self.assertFalse(res["kv"]["policy"]["host_offload"])
        self.assertEqual(res["kv"]["policy"]["prefix_disk_budget_bytes"], 0)
        self.assertGreater(res["kv"]["policy"]["paged_bytes"], 0)
        self.assertGreater(res["kv"]["policy"]["paged_tokens"], 40000)
        self.assertEqual(res["kv"]["policy"]["steps"], [])
        self.assertNotIn("cache compresses", res["fit"]["summary"])
        self.assertEqual(res["kv"]["compression"]["source"], "vllm")
        self.assertIn("FP16", res["kv"]["compression"]["reason"])
        self.assertIn("paged tokens", res["kv"]["compression"]["reason"])
        for fmt in res["kv"]["formats"]:
            for ev in fmt.get("evidence") or []:
                self.assertNotIn("mps", str(ev).lower())
                self.assertNotIn("apple", str(ev).lower())
                self.assertNotIn("torch-cpu", str(ev).lower())

        with patch.object(launch_plan, "_facts", return_value=model), \
             patch.object(launch_plan, "_catalogue", return_value=[]), \
             patch.object(quant_store, "saved_copies", return_value={}), \
             patch.object(state, "read", return_value={"loaded": False, "memory": {}}), \
             patch.object(host, "backends", return_value=[l4]):
            res_l4 = launch_plan.plan("Qwen/Qwen3-8B-AWQ", {
                "backend": "remote:abc123", "precision": "keep", "context": 40960,
                "kv": {"format": "torch-fp8"},
            })
        self.assertEqual(res_l4["effective"]["backend"], "vLLM on Colab L4")
        self.assertEqual(res_l4["kv"]["compression"]["format"], "torch-fp8")
        self.assertEqual(res_l4["kv"]["compression"]["mode"], "fp8")
        self.assertEqual(res_l4["kv"]["policy"]["prefix_disk_budget_bytes"], 0)

        with patch.object(launch_plan, "_facts", return_value=model), \
             patch.object(launch_plan, "_catalogue", return_value=[]), \
             patch.object(quant_store, "saved_copies", return_value={}), \
             patch.object(state, "read", return_value={"loaded": False, "memory": {}}), \
             patch.object(host, "backends", return_value=[t4]):
            res_tf = launch_plan.plan("Qwen/Qwen3-8B-AWQ", {
                "backend": "remote:abc123", "precision": "bitsandbytes_nf4", "context": 8192,
            })
        self.assertEqual(res_tf["effective"]["backend"], "Transformers on Colab T4")
        self.assertEqual(res_tf["effective"]["engine"], "transformers")
        for fmt in res_tf["kv"]["formats"]:
            for ev in fmt.get("evidence") or []:
                self.assertNotIn("mps", str(ev).lower())
                self.assertNotIn("apple", str(ev).lower())

    def test_kv_format_evidence_filters_by_device_class(self):
        from bistro_local import kv_formats

        fmt = kv_formats.get("torch-affine-k8-v8")
        cuda_ev = fmt.describe(backend="torch-cuda")["evidence"]
        for ev in cuda_ev:
            self.assertNotIn("mps", str(ev).lower())
            self.assertNotIn("apple", str(ev).lower())
            self.assertNotIn("torch-cpu", str(ev).lower())
        mps_ev = fmt.describe(backend="torch-mps")["evidence"]
        self.assertTrue(any("mps" in str(ev.get("backend") or "").lower() for ev in mps_ev))
        self.assertFalse(any("torch-cpu" in str(ev.get("backend") or "").lower() for ev in mps_ev))

    def test_emit_worker_log_dedupes_and_collapses_cast_warnings(self):
        from bistro_local.engine import remote_runtime

        transport = remote_runtime.Transport.__new__(remote_runtime.Transport)
        transport._log_cursor = 0
        transport._log_pending = b""
        transport._recent_logs = set()
        transport._cast_warned = False
        emitted = []
        raw = (
            b"[BISTRO Activity] {\"kind\": \"remote\", \"text\": \"skip me\"}\n"
            b"(EngineCore_DP0 pid=12) WARNING 12-01 06:30:01 [weight_utils.py:1] Attempted to load weight (torch.bfloat16) into parameter with dtype (torch.float16)\n"
            b"(EngineCore_DP0 pid=12) WARNING 12-01 06:30:02 [weight_utils.py:1] Attempted to load weight (torch.bfloat16) into parameter with dtype (torch.float16)\n"
            b"INFO 12-01 06:30:03 [core.py:9] EngineCore ready\n"
            b"(EngineCore_DP0 pid=12) INFO 12-01 06:30:04 [core.py:9] EngineCore ready\n"
            b"INFO KV cache blocks: 3146\n"
            b"INFO KV cache blocks: 3146\n"
        )
        with patch.object(remote_runtime.progress, "activity", side_effect=lambda kind, text: emitted.append((kind, text))):
            transport._emit_worker_log(raw)
        self.assertEqual(emitted, [
            ("remote", "Casting checkpoint weights to GPU dtype (per-tensor details in worker log)"),
            ("remote", "INFO 12-01 06:30:03 [core.py:9] EngineCore ready"),
            ("remote", "INFO KV cache blocks: 3146"),
        ])

    def test_remote_worker_emits_replacement_activity_note(self):
        import threading

        events = []
        fake_receipt = {"loaded": True, "repo": "Qwen/Qwen3-8B-AWQ", "backend": "vllm-cuda"}
        old_loaded = remote_worker._LOADED_REPO
        try:
            remote_worker._LOADED_REPO = "org/previous-model"
            with patch.object(remote_worker, "_write", side_effect=lambda out, ev, val: events.append((ev, val))), \
                 patch.object(remote_worker, "_release_chooser"), \
                 patch.object(remote_worker, "_close_vllm"), \
                 patch.object(remote_worker, "_load_vllm", return_value=(fake_receipt, None)):
                remote_worker._request(
                    {"name": "load", "payload": {"repo": "Qwen/Qwen3-8B-AWQ", "backend": "torch-cuda"}},
                    out=None,
                    cancel=threading.Event(),
                )
            self.assertEqual(remote_worker._LOADED_REPO, "Qwen/Qwen3-8B-AWQ")
            activity_texts = [v["text"] for ev, v in events if ev == "activity"]
            self.assertTrue(any("org/previous-model" in t for t in activity_texts))
        finally:
            remote_worker._LOADED_REPO = old_loaded
