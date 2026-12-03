"""Host-side unit tests for CUDA candidate constructors, rollback, hooks, and unpacked bundle integrity."""
from __future__ import annotations

import os
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bistro_local import cuda_candidates, remote_env  # noqa: E402
from bistro_local.engine import remote_runtime  # noqa: E402
from bistro_local.kernel_chooser import Candidate, Replay, activate, choose  # noqa: E402


def _tiny_qwen3() -> Qwen3ForCausalLM:
    cfg = Qwen3Config(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=256,
    )
    return Qwen3ForCausalLM(cfg).eval()


class RemoteEnvCudaTests(unittest.TestCase):
    def test_cuda_only_requests_kernels_and_helion(self):
        cuda_req = remote_env.inference_requirements({"backend": "torch-cuda", "kv": {"format": "full"}})
        self.assertNotIn("kernels", cuda_req)
        self.assertNotIn("helion", cuda_req)

        opt_out = remote_env.inference_requirements(
            {"backend": "torch-cuda", "cuda_kernels": False, "kv": {"format": "full"}}
        )
        self.assertNotIn("kernels", opt_out)
        self.assertNotIn("helion", opt_out)

        builtin_policy = remote_env.inference_requirements(
            {"backend": "torch-cuda", "kernel_policy": "builtin", "kv": {"format": "full"}}
        )
        self.assertNotIn("kernels", builtin_policy)
        self.assertNotIn("helion", builtin_policy)

        auto_policy = remote_env.inference_requirements(
            {"backend": "torch-cuda", "kernel_policy": "auto", "kv": {"format": "full"}}
        )
        self.assertEqual(auto_policy.get("kernels"), remote_env.CUDA_KERNELS)
        self.assertIn("helion", auto_policy)

        override = remote_env.inference_requirements(
            {"backend": "torch-cuda", "kernel_policy": "builtin", "_cuda_chooser": True, "kv": {"format": "full"}}
        )
        self.assertEqual(override.get("kernels"), remote_env.CUDA_KERNELS)
        self.assertIn("helion", override)

        cpu_req = remote_env.inference_requirements({"backend": "torch-cpu", "kv": {"format": "full"}})
        self.assertNotIn("kernels", cpu_req)
        self.assertNotIn("helion", cpu_req)

    def test_compile_load_serves_eager_and_queues_background_compile(self):
        import io
        import json
        from threading import Event
        from types import SimpleNamespace
        from bistro_local import dual, paths
        from bistro_local.engine import compile_cache, remote_worker, rpc, state

        model = _tiny_qwen3()
        eager = model._bistro_eager_forward = model.forward

        def compiled(*args, **kwargs):
            return eager(*args, **kwargs)

        model.forward = compiled
        model._bistro_compiled = "inductor"
        bundle = SimpleNamespace(model=model, tokenizer=None, config=model.config)
        receipt = {"loaded": True, "context": 1024, "kv": {"scheme": "full"}, "execution": {"compile": "inductor"}}
        with (
            tempfile.TemporaryDirectory() as settings,
            patch.object(dual, "DUAL", SimpleNamespace(current=bundle)),
            patch.object(paths, "SETTINGS_DIR", Path(settings)),
            patch.object(rpc, "_load_model", return_value=receipt),
            patch.object(state, "write"),
            patch.object(compile_cache, "worker_key", return_value="a" * 64),
            patch.object(remote_worker, "_CACHE_ENV", None),
            patch.dict(os.environ),
            patch.object(cuda_candidates, "replay_plain", side_effect=AssertionError("no probe on load")),
        ):
            out = io.StringIO()
            payload = {"repo": "test/qwen", "backend": "torch-cuda", "compile": True}
            remote_worker._request({"name": "load", "payload": payload}, out, Event())
            job = bundle._chat_compile
        try:
            end = next(row["value"] for line in out.getvalue().splitlines()
                       if (row := json.loads(line))["event"] == "end")
            timing = end["execution"]["compile_measurement"]
            self.assertEqual(timing["status"], "queued")
            self.assertIsNone(timing["alignment"])
            # The first request runs eager; the compiled forward waits for the background job.
            self.assertEqual(model.forward, eager)
            self.assertEqual(model._bistro_compiled, "off")
            self.assertIs(job.compiled, compiled)
        finally:
            job.close()

    def test_ineligible_compile_keeps_the_foreground_forward(self):
        from types import SimpleNamespace
        from bistro_local.engine import remote_worker

        model = _tiny_qwen3()
        eager = model._bistro_eager_forward = model.forward

        def compiled(*args, **kwargs):
            return eager(*args, **kwargs)

        model.forward = compiled
        bundle = SimpleNamespace(model=model, tokenizer=None, config=model.config)
        result = remote_worker._arm_chat_compile(bundle, None, {"kv": {"scheme": "quantized"}, "execution": {}},
                                                 {"key": "a" * 64})
        self.assertEqual(result["status"], "foreground")
        self.assertIs(model.forward, compiled)
        self.assertNotRegex(result["reason"], r"(?i)\bnative\b")

    def test_compile_cache_transport_matches_the_worker_key_and_measures_allocations(self):
        from shutil import copyfile
        from time import time
        from types import SimpleNamespace
        from bistro_local import compute_remote, paths
        from bistro_local.engine import compile_cache as cache, remote_worker

        parts = dict(cc="8.9", torch_version="2.14.1", triton="3.8.0", cuda="13.0", abi="cpython-313", machine="x86_64")
        repo, rev = "Qwen/Qwen3-1.7B", "1" * 40
        key = cache.cache_key(repo, rev, "inductor", **parts)
        for field in parts:
            self.assertNotEqual(cache.cache_key(repo, rev, "inductor", **(parts | {field: "changed"})), key)
        self.assertIsNone(cache.cache_key(repo, "main", "inductor", **parts))
        self.assertNotEqual(cache.cache_key(repo, "2" * 40, "inductor", **parts), key)
        self.assertNotEqual(cache.cache_key(repo, rev, "inductor-static", **parts), key)
        self.assertNotEqual(cache.cache_key("Qwen/other", rev, "inductor", **parts), key)

        session = dict(id="fixture", provider="colab", resource="fixture-vm", deadline=time() + 120)
        request = {"repo": repo, "revision": rev}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "cold-vm" / key
            (source / "inductor").mkdir(parents=True)
            (source / "triton").mkdir()
            graph = source / "inductor" / "graph.py"
            graph.write_bytes(b"fixture graph")
            (source / "triton" / "kernel.cubin").write_bytes(b"fixture kernel")
            packed = root / "source.tgz"
            meta = cache.pack(source, packed, key)
            self.assertEqual(meta["allocated_bytes"], cache.allocated_bytes(source))
            self.assertFalse(cache.restore(packed, root / "mismatch", "a" * 64))
            with patch.object(paths, "SETTINGS_DIR", root / "host"):
                cold = remote_runtime.Transport(session)
                cold.compile_caches[repo] = key
                sequence = []

                def download(name, dest):
                    self.assertEqual(name, f"compile-out-{key}.tgz")
                    copyfile(packed, dest)
                    sequence.append("download")

                with (
                    patch.object(cold, "request", return_value=[("end", meta)]),
                    patch.object(cold, "_download_cache", side_effect=download),
                    patch.object(compute_remote, "stop", side_effect=lambda sid: sequence.append("stop")),
                ):
                    cold.disconnect()
                self.assertEqual(sequence, ["download", "stop"])
                self.assertEqual(cold.compile_cache_exports[repo]["allocated_bytes"], meta["allocated_bytes"])
                warm = remote_runtime.Transport(session)
                warm_spec = dict(request)
                with patch.object(warm, "request", return_value=[("end", key)]), patch.object(warm, "upload") as upload:
                    warm.prepare_compile_cache(warm_spec, None)
                    local, name = upload.call_args.args
                    self.assertEqual(warm_spec["_compile_cache_import"], key)
                self.assertEqual(name, f"compile-in-{key}.tgz")
                self.assertEqual(cold.compile_cache_exports[repo]["archive_allocated_bytes"], local.stat().st_blocks * 512)
                stage = root / "warm-vm"
                stage.mkdir()
                copyfile(local, stage / name)
                with (
                    patch.object(paths, "SETTINGS_DIR", stage / "settings"),
                    patch.object(cache, "worker_key", return_value=key),
                    patch.object(remote_worker, "_CACHE_ENV", None),
                    patch.dict(os.environ, {"BISTRO_CUDA_COMPILE_ROOT": str(stage / "compiled")}),
                ):
                    active = remote_worker._configure_compile_cache(
                        SimpleNamespace(**request, backend="torch-cuda", compile=True, precision="bf16",
                                        attention="sdpa"), key)
                    self.assertEqual(active, {"key": key, "carried": True})
                    restored_graph = Path(os.environ["TORCHINDUCTOR_CACHE_DIR"]) / graph.name
                    self.assertEqual(restored_graph.read_bytes(), graph.read_bytes())
                    self.assertEqual(cache.allocated_bytes(restored_graph.parent.parent), meta["allocated_bytes"])
                with patch.object(warm, "request", return_value=[("end", "a" * 64)]), patch.object(warm, "upload") as upload:
                    warm.prepare_compile_cache(dict(request), None)
                    upload.assert_not_called()
                self.assertFalse(local.exists())
                warm.compile_caches[repo] = key
                with (
                    patch.object(warm, "request", side_effect=remote_runtime.RpcError("Worker disconnected")),
                    patch.object(compute_remote, "stop") as stop,
                ):
                    warm.disconnect()
                stop.assert_called_once_with(session["id"])
                self.assertFalse(local.exists())

    def test_remote_env_install_constrains_kernels_to_transformers_bounds(self):
        import subprocess
        from transformers.utils.import_utils import KERNELS_MAX_VERSION, KERNELS_MIN_VERSION

        seen_constraints = []

        def fake_run(cmd, **_kw):
            c_idx = cmd.index("-c") + 1
            seen_constraints.append(Path(cmd[c_idx]).read_text())

        with (
            patch.object(remote_env, "missing", side_effect=[["kernels>=0.17.2", "helion"], []]),
            patch.object(remote_env, "package_version", return_value=None),
            patch.object(subprocess, "run", side_effect=fake_run),
        ):
            remote_env.install({"kernels": "0.17.2", "helion": None}, report=lambda _m: None)
        self.assertEqual(len(seen_constraints), 1)
        self.assertIn(f"kernels>={KERNELS_MIN_VERSION},<{KERNELS_MAX_VERSION}", seen_constraints[0])


class CudaCandidateOracleTests(unittest.TestCase):
    def test_host_safe_import_and_key_fingerprint(self):
        model = _tiny_qwen3()
        k1 = cuda_candidates.build_cuda_model_key(model, repo="test/tiny-qwen3", dtype="float32")
        k2 = cuda_candidates.build_cuda_model_key(model, repo="test/tiny-qwen3", dtype="float32")
        self.assertEqual(k1.revision, k2.revision)
        self.assertTrue(k1.revision.startswith("fp-"))
        self.assertGreater(cuda_candidates.model_weight_bytes(model), 0)

    def test_compile_candidate_rollback_and_callable_reuse(self):
        model = _tiny_qwen3()
        orig_forward = model.forward
        compiled_calls = []

        def fake_compile(fn, **kw):
            compiled_calls.append(kw)

            def wrapped(*args, **kwargs):
                return fn(*args, **kwargs)

            return wrapped

        with (
            patch.object(cuda_candidates, "cuda_environment", return_value={
                "device": "cuda:NVIDIA L4:sm_89",
                "gpu_name": "NVIDIA L4",
                "cc": "sm_89",
                "vram_bytes": 24 << 30,
                "native_bf16": True,
                "bandwidth_gb_s": 300.0,
                "weight_bytes": cuda_candidates.model_weight_bytes(model),
                "versions": {"torch": torch.__version__, "transformers": "5.22.1", "cuda": "13.0",
                             "cc": "sm_89", "triton": "3.8.0", "kernels": "", "helion": "", "flash_attn": ""},
            }),
            patch.object(torch, "compile", side_effect=fake_compile),
        ):
            arms = cuda_candidates.build_cuda_candidates(
                model, cache_len=32, include_hub=False, include_triton=False, include_helion=False
            )
            by_id = {a.id: a for a in arms}
            static_arm = by_id["compile_static"]

            undo1 = static_arm.install(model)
            self.assertEqual(model.generation_config.cache_implementation, "static")
            self.assertEqual(model.generation_config.max_cache_len, 32)
            # Re-install reuses compiled object instead of recompiling.
            undo1()
            self.assertIsNone(getattr(model.generation_config, "cache_implementation", None))
            self.assertEqual(model.forward, orig_forward)
            undo2 = static_arm.install(model)
            undo2()
            self.assertEqual(len(compiled_calls), 1)
            self.assertEqual(model.forward, orig_forward)
            self.assertIn("mode=default|static=32", static_arm.version)

    def test_failed_install_leaves_model_intact(self):
        model = _tiny_qwen3()
        before_ids = tuple(id(m) for m in model.modules())
        before_forwards = [vars(m).get("forward") for m in model.modules()]

        def broken_builder():
            raise RuntimeError("boom during kernel load")

        patcher = cuda_candidates._make_leaf_patcher(lambda: (lambda *a, **k: a[0]), broken_builder)
        with self.assertRaises(RuntimeError):
            patcher(model)
        self.assertEqual(tuple(id(m) for m in model.modules()), before_ids)
        self.assertEqual([vars(m).get("forward") for m in model.modules()], before_forwards)

    def test_replay_plain_and_leaf_hook_parity_across_all_five_sites(self):
        model = _tiny_qwen3()
        ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        case = cuda_candidates.build_plain_case(ids, max_new_tokens=6)
        rep = case.run(model)
        self.assertEqual(rep.units, 6)
        self.assertEqual(tuple(rep.outputs.shape), (6, 256))
        self.assertEqual(tuple(rep.tokens.shape), (6,))
        self.assertIn("ttft_s", rep.metrics)
        self.assertIn("decode_tok_s", rep.metrics)
        history = [0, 1, 2, 3, 4, 5]
        forced = case.teacher_force(model, history)
        self.assertEqual(forced.history.tolist(), history)
        self.assertEqual(tuple(forced.outputs.shape), (6, 256))

        def eager_rms(x, weight, eps, *, weight_offset=0.0, cast_before_weight=True):
            xf = x.float()
            var = xf.pow(2).mean(-1, keepdim=True)
            normed = xf * torch.rsqrt(var + eps)
            if cast_before_weight:
                return weight * normed.to(x.dtype)
            return (normed * (weight.float() + weight_offset)).to(x.dtype)

        def eager_swiglu(gate, up):
            return torch.nn.functional.silu(gate) * up

        leaf_arm = Candidate(
            id="leaf_test",
            label="Leaf Reference Patch",
            version="test-1",
            install=cuda_candidates._make_leaf_patcher(lambda: eager_rms, lambda: eager_swiglu),
            hook_safe=True,
        )
        ok, details = cuda_candidates.verify_hooks_under_arm(model, leaf_arm, ids)
        self.assertTrue(ok, details)
        self.assertEqual(
            [s for s in ("resid_pre", "attn_out", "mlp_post", "mlp_out", "resid_post") if s in details["fired"]],
            ["resid_pre", "attn_out", "mlp_post", "mlp_out", "resid_post"],
        )

        with tempfile.TemporaryDirectory() as td:
            key = cuda_candidates.build_cuda_model_key(model, repo="test/tiny-qwen3", dtype="float32")
            res = choose(model, key, [leaf_arm], [case], cache_dir=Path(td), repeats=2)
            self.assertIn(res["winner"], {"builtin", "leaf_test"})
            self.assertFalse(res["cached"])
            cached = choose(model, key, [leaf_arm], [case], cache_dir=Path(td), repeats=2)
            self.assertTrue(cached["cached"])
            undo = activate(model, res, [leaf_arm])
            undo()


class SpeculativeDevicePlacementTests(unittest.TestCase):
    def test_engine_speculation_allows_cuda_and_mps_and_preserves_cpu_block_drafter(self):
        from safetensors.torch import save_file
        from bistro import speculative
        from bistro_local.engine.speculation import prepare_torch

        for runtime in ("torch · cpu", "torch · cuda", "torch · mps"):
            b = type("Bundle", (), {"runtime": runtime, "model": _tiny_qwen3()})()
            spec = {"mode": "self · early exit", "repo": "", "tokens": 4, "skip": 0.3}
            why = {}
            prepare_torch(b, spec, why)
            self.assertEqual(spec["mode"], "self · early exit", why)

        non_torch = type("Bundle", (), {"runtime": "mlx", "model": _tiny_qwen3()})()
        spec = {"mode": "block drafter", "repo": "r", "tokens": 4}
        why = {}
        prepare_torch(non_torch, spec, why)
        self.assertEqual(spec["mode"], "off")

        torch.manual_seed(0)
        qcfg = Qwen3Config(hidden_size=32, intermediate_size=48, num_hidden_layers=4,
                           num_attention_heads=4, num_key_value_heads=2, head_dim=8, vocab_size=128)
        qm = Qwen3ForCausalLM(qcfg).eval()
        qids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
        with torch.inference_mode():
            plain = qm.generate(input_ids=qids, max_new_tokens=10, do_sample=False, pad_token_id=0)[0, qids.shape[1]:].tolist()

        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            import json
            (tp / "config.json").write_text(json.dumps({
                "speculators_model_type": "dflash",
                "block_size": 4,
                "mask_token_id": 99,
                "aux_hidden_state_layer_ids": [1, 3],
                "transformer_layer_config": {
                    "hidden_size": 32, "intermediate_size": 48, "num_hidden_layers": 1,
                    "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
                    "rms_norm_eps": 1e-6, "hidden_act": "silu", "rope_theta": 10000.0,
                },
            }))
            save_file({
                "fc.weight": torch.randn(32, 64) * 0.02,
                "hidden_norm.weight": torch.ones(32),
                "norm.weight": torch.ones(32),
                "layers.0.input_layernorm.weight": torch.ones(32),
                "layers.0.post_attention_layernorm.weight": torch.ones(32),
                "layers.0.self_attn.q_proj.weight": torch.randn(32, 32) * 0.02,
                "layers.0.self_attn.k_proj.weight": torch.randn(16, 32) * 0.02,
                "layers.0.self_attn.v_proj.weight": torch.randn(16, 32) * 0.02,
                "layers.0.self_attn.o_proj.weight": torch.randn(32, 32) * 0.02,
                "layers.0.mlp.gate_proj.weight": torch.randn(48, 32) * 0.02,
                "layers.0.mlp.up_proj.weight": torch.randn(48, 32) * 0.02,
                "layers.0.mlp.down_proj.weight": torch.randn(32, 48) * 0.02,
            }, str(tp / "model.safetensors"))
            with (
                patch("huggingface_hub.list_repo_files", return_value=["config.json", "model.safetensors"]),
                patch("huggingface_hub.hf_hub_download", side_effect=lambda r, f, **_k: str(tp / f)),
            ):
                bd = speculative.BlockDrafter("fixture/dflash", qm)
            buf = []
            stream = type("S", (), {"put": lambda s, v: buf.append(v.reshape(-1).tolist()), "end": lambda s: None})()
            speculative.block_generate(qm, bd, {"input_ids": qids, "max_new_tokens": 10, "do_sample": False, "streamer": stream},
                                       speculative.SpecStats())
            got = [x for chunk in buf[1:] for x in chunk]
        self.assertEqual(got, plain)

    def test_block_drafter_reads_qembedding_without_materializing_weight(self):
        from bistro import cpu_kernels, speculative
        from safetensors.torch import save_file

        from transformers import Qwen3Config, Qwen3ForCausalLM

        qm = Qwen3ForCausalLM(Qwen3Config(
            hidden_size=32, intermediate_size=48, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8, vocab_size=128,
        )).eval()
        qemb = cpu_kernels.QEmbedding.from_embedding(qm.get_input_embeddings(), "int8 rows", out_dtype=torch.bfloat16)

        class TrapQEmbedding(cpu_kernels.QEmbedding):
            @property
            def weight(self):
                raise AssertionError("BlockDrafter.__init__ must not materialize QEmbedding.weight")

        trap = TrapQEmbedding(qemb.num_embeddings, qemb.embedding_dim, qemb.fmt, qemb.out_dtype)
        trap.qweight.copy_(qemb.qweight)
        trap.scale.copy_(qemb.scale)
        qm.set_input_embeddings(trap)
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            import json
            (tp / "config.json").write_text(json.dumps({
                "speculators_model_type": "dflash", "block_size": 4, "mask_token_id": 15,
                "aux_hidden_state_layer_ids": [0],
                "transformer_layer_config": {
                    "hidden_size": 32, "intermediate_size": 48, "num_hidden_layers": 1,
                    "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
                    "rms_norm_eps": 1e-6, "hidden_act": "silu", "rope_theta": 10000.0,
                },
            }))
            save_file({
                "embed_tokens.weight": torch.randn(128, 32) * 0.02,
                "fc.weight": torch.randn(32, 32) * 0.02,
                "hidden_norm.weight": torch.ones(32),
                "norm.weight": torch.ones(32),
                "layers.0.input_layernorm.weight": torch.ones(32),
                "layers.0.post_attention_layernorm.weight": torch.ones(32),
                "layers.0.self_attn.q_proj.weight": torch.randn(32, 32) * 0.02,
                "layers.0.self_attn.k_proj.weight": torch.randn(16, 32) * 0.02,
                "layers.0.self_attn.v_proj.weight": torch.randn(16, 32) * 0.02,
                "layers.0.self_attn.o_proj.weight": torch.randn(32, 32) * 0.02,
                "layers.0.mlp.gate_proj.weight": torch.randn(48, 32) * 0.02,
                "layers.0.mlp.up_proj.weight": torch.randn(48, 32) * 0.02,
                "layers.0.mlp.down_proj.weight": torch.randn(32, 48) * 0.02,
            }, str(tp / "model.safetensors"))
            with (
                patch("huggingface_hub.list_repo_files", return_value=["config.json", "model.safetensors"]),
                patch("huggingface_hub.hf_hub_download", side_effect=lambda r, f, **_k: str(tp / f)),
            ):
                bd = speculative.BlockDrafter("fixture/dflash-qemb", qm)
            self.assertEqual(bd.device, torch.device("cpu"))
            self.assertEqual(bd.dtype, torch.float32)

    def test_block_drafter_local_folder_and_lease_via_same_constructor(self):
        import json
        from safetensors.torch import save_file
        from bistro import speculative
        from bistro_local import library
        from bistro_local.engine.speculation import install_local_block_drafter, prepare_torch

        install_local_block_drafter()

        torch.manual_seed(0)
        qcfg = Qwen3Config(hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                           num_attention_heads=4, num_key_value_heads=2, head_dim=8, vocab_size=128)
        qm = Qwen3ForCausalLM(qcfg).eval()
        qids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
        with torch.inference_mode():
            plain = qm.generate(input_ids=qids, max_new_tokens=8, do_sample=False, pad_token_id=0)[0, qids.shape[1]:].tolist()

        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            cfg = {
                "speculators_model_type": "dflash",
                "block_size": 4,
                "mask_token_id": 99,
                "aux_hidden_state_layer_ids": [0, 1],
                "transformer_layer_config": {
                    "hidden_size": 32, "intermediate_size": 48, "num_hidden_layers": 1,
                    "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
                    "rms_norm_eps": 1e-6, "hidden_act": "silu", "rope_theta": 10000.0,
                },
            }
            (tp / "config.json").write_text(json.dumps(cfg))
            weights = {
                "fc.weight": torch.randn(32, 64) * 0.02,
                "hidden_norm.weight": torch.ones(32),
                "norm.weight": torch.ones(32),
                "layers.0.input_layernorm.weight": torch.ones(32),
                "layers.0.post_attention_layernorm.weight": torch.ones(32),
                "layers.0.self_attn.q_proj.weight": torch.randn(32, 32) * 0.02,
                "layers.0.self_attn.k_proj.weight": torch.randn(16, 32) * 0.02,
                "layers.0.self_attn.v_proj.weight": torch.randn(16, 32) * 0.02,
                "layers.0.self_attn.o_proj.weight": torch.randn(32, 32) * 0.02,
                "layers.0.mlp.gate_proj.weight": torch.randn(48, 32) * 0.02,
                "layers.0.mlp.up_proj.weight": torch.randn(48, 32) * 0.02,
                "layers.0.mlp.down_proj.weight": torch.randn(32, 48) * 0.02,
            }
            save_file(weights, str(tp / "model.safetensors"))
            # AppleDouble junk file on exFAT/macOS must be ignored by local folder listing
            (tp / "._model.safetensors").write_bytes(b"not a safetensors header")
            # Variant subfolder (`dir::v03`)
            (tp / "v03").mkdir()
            (tp / "v03" / "config.json").write_text(json.dumps({**cfg, "block_size": 5}))
            save_file(weights, str(tp / "v03" / "model.safetensors"))

            with (
                patch("huggingface_hub.list_repo_files", side_effect=AssertionError("Hub must not be queried for local dir")),
                patch("huggingface_hub.hf_hub_download", side_effect=AssertionError("Hub must not be downloaded for local dir")),
            ):
                bd = speculative.BlockDrafter(str(tp), qm)
                self.assertEqual(bd.c.block, 4)
                bd_path = speculative.BlockDrafter(tp, qm)
                self.assertEqual(bd_path.c.block, 4)
                bd_var = speculative.BlockDrafter(f"{tp}::v03", qm)
                self.assertEqual(bd_var.c.block, 5)

                # Simulate library.Lease preparing a Hub id into a local folder handed to BlockDrafter
                lease_events = []

                class FakeLease:
                    def __init__(self, repo):
                        self.repo = repo

                    def prepare(self):
                        lease_events.append(("prepare", self.repo))
                        return tp

                    def success(self):
                        lease_events.append(("success", self.repo))

                    def fail(self):
                        lease_events.append(("fail", self.repo))

                bundle = type("Bundle", (), {"runtime": "torch · cpu", "model": qm, "tokenizer": None})()
                spec = {"mode": "block drafter", "repo": "owner/local-leased-drafter", "tokens": 4}
                why = {}
                with patch.object(library, "Lease", FakeLease):
                    prepare_torch(bundle, spec, why)
                self.assertEqual(why, {})
                self.assertEqual(spec["mode"], "block drafter")
                self.assertEqual(lease_events, [("prepare", "owner/local-leased-drafter"), ("success", "owner/local-leased-drafter")])

                buf = []
                stream = type("S", (), {"put": lambda s, v: buf.append(v.reshape(-1).tolist()), "end": lambda s: None})()
                speculative.block_generate(
                    qm, bundle._engine_block,
                    {"input_ids": qids, "max_new_tokens": 8, "do_sample": False, "streamer": stream},
                    speculative.SpecStats(),
                )
                self.assertEqual([x for chunk in buf[1:] for x in chunk], plain)

    def test_block_drafter_cpu_quantized_engine_branches_x86_and_arm(self):
        import json
        from safetensors.torch import save_file
        from torch.ao.nn.quantized.dynamic import Linear as DynLinear
        from torch.ao.quantization import default_dynamic_qconfig, float16_dynamic_qconfig
        from bistro import speculative
        from bistro_local.engine.speculation import install_local_block_drafter

        install_local_block_drafter()

        qm = Qwen3ForCausalLM(Qwen3Config(
            hidden_size=64, intermediate_size=96, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, head_dim=16, vocab_size=128,
        )).eval()
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            (tp / "config.json").write_text(json.dumps({
                "speculators_model_type": "dflash", "block_size": 4, "mask_token_id": 15,
                "aux_hidden_state_layer_ids": [0, 1],
                "transformer_layer_config": {
                    "hidden_size": 64, "intermediate_size": 96, "num_hidden_layers": 1,
                    "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
                    "rms_norm_eps": 1e-6, "hidden_act": "silu", "rope_theta": 10000.0,
                },
            }))
            save_file({
                "fc.weight": torch.randn(64, 128) * 0.02,
                "hidden_norm.weight": torch.ones(64),
                "norm.weight": torch.ones(64),
                "layers.0.input_layernorm.weight": torch.ones(64),
                "layers.0.post_attention_layernorm.weight": torch.ones(64),
                "layers.0.self_attn.q_proj.weight": torch.randn(64, 64) * 0.02,
                "layers.0.self_attn.k_proj.weight": torch.randn(32, 64) * 0.02,
                "layers.0.self_attn.v_proj.weight": torch.randn(32, 64) * 0.02,
                "layers.0.self_attn.o_proj.weight": torch.randn(64, 64) * 0.02,
                "layers.0.mlp.gate_proj.weight": torch.randn(96, 64) * 0.02,
                "layers.0.mlp.up_proj.weight": torch.randn(96, 64) * 0.02,
                "layers.0.mlp.down_proj.weight": torch.randn(64, 96) * 0.02,
            }, str(tp / "model.safetensors"))

            class FakeQuantBackend:
                def __init__(self, supported, engine):
                    self.supported_engines = supported
                    self.engine = engine

            # 1. x86 / fbgemm branch must keep exact original behavior: dynamic_fp16 by default, dynamic_int8 when target is int8.
            seen_qconfigs = []

            def fake_from_float(mod):
                seen_qconfigs.append(mod.qconfig)
                return torch.nn.Linear(mod.in_features, mod.out_features, bias=mod.bias is not None)

            with (
                patch.object(torch.backends, "quantized", FakeQuantBackend(["fbgemm", "x86", "qnnpack"], "fbgemm")),
                patch.object(DynLinear, "from_float", side_effect=fake_from_float),
                patch.object(speculative, "_target_scheme", return_value=None),
            ):
                bd_x86_fp = speculative.BlockDrafter(str(tp), qm)
            self.assertTrue(bd_x86_fp.quant.startswith("dynamic_fp16 ("), bd_x86_fp.quant)
            self.assertEqual(seen_qconfigs[0], float16_dynamic_qconfig)

            seen_qconfigs.clear()
            with (
                patch.object(torch.backends, "quantized", FakeQuantBackend(["x86"], "x86")),
                patch.object(DynLinear, "from_float", side_effect=fake_from_float),
                patch.object(speculative, "_target_scheme", return_value="dynamic_int8"),
            ):
                bd_x86_i8 = speculative.BlockDrafter(str(tp), qm)
            self.assertTrue(bd_x86_i8.quant.startswith("dynamic_int8 ("), bd_x86_i8.quant)
            self.assertEqual(seen_qconfigs[0], default_dynamic_qconfig)

            # 2. Arm / QNNPACK-only branch: even when engine starts at "none", picks dynamic_int8 & QNNPACK (not fp16).
            arm_backend = FakeQuantBackend(["qnnpack"], "none")
            with (
                patch.object(torch.backends, "quantized", arm_backend),
                patch.object(DynLinear, "from_float", side_effect=fake_from_float),
                patch.object(speculative, "_target_scheme", return_value=None),
            ):
                bd_arm_fake = speculative.BlockDrafter(str(tp), qm)
            self.assertEqual(arm_backend.engine, "qnnpack")
            self.assertTrue(bd_arm_fake.quant.startswith("dynamic_int8 ("), bd_arm_fake.quant)

            if ("fbgemm" not in torch.backends.quantized.supported_engines
                    and "x86" not in torch.backends.quantized.supported_engines
                    and "qnnpack" in torch.backends.quantized.supported_engines):
                # Real QNNPACK execution end-to-end on Arm CPU host (no mocks).
                bd_arm = speculative.BlockDrafter(str(tp), qm)
                self.assertEqual(torch.backends.quantized.engine, "qnnpack")
                self.assertTrue(bd_arm.quant.startswith("dynamic_int8 ("), bd_arm.quant)
                qids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
                plain = qm.generate(input_ids=qids, max_new_tokens=6, do_sample=False, pad_token_id=0)[0, qids.shape[1]:].tolist()
                buf = []
                stream = type("S", (), {"put": lambda s, v: buf.append(v.reshape(-1).tolist()), "end": lambda s: None})()
                speculative.block_generate(qm, bd_arm, {"input_ids": qids, "max_new_tokens": 6, "do_sample": False, "streamer": stream}, speculative.SpecStats())
                self.assertEqual([x for chunk in buf[1:] for x in chunk], plain)

            # 3. No quantized engine at all falls back safely to float32 without crashing.
            with patch.object(torch.backends, "quantized", FakeQuantBackend(["none"], "none")):
                bd_none = speculative.BlockDrafter(str(tp), qm)
            self.assertEqual(bd_none.quant, "float32")


class UnpackedRemoteBundleTests(unittest.TestCase):
    def test_remote_bundle_contains_and_imports_cuda_modules(self):
        with tempfile.TemporaryDirectory() as td:
            tar_path = Path(td) / "bistro.tar.gz"
            remote_runtime._bundle(tar_path)
            with tempfile.TemporaryDirectory() as unpacked:
                with tarfile.open(tar_path, "r:gz") as tf:
                    tf.extractall(unpacked, filter="data")
                for rel in (
                    "bistro_local/kernel_chooser.py",
                    "bistro_local/cuda_candidates.py",
                    "bistro_local/remote_env.py",
                    "bistro_local/engine/remote_worker.py",
                ):
                    self.assertTrue((Path(unpacked) / rel).is_file(), f"Missing from bundle: {rel}")

                import subprocess

                env = {**os.environ, "BISTRO_SETTINGS_DIR": unpacked}
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        (
                            "import sys; sys.path.insert(0, sys.argv[1]); "
                            "from bistro_local import kernel_chooser, cuda_candidates, remote_env; "
                            "print(kernel_chooser.choose.__name__, cuda_candidates.build_cuda_candidates.__name__)"
                        ),
                        unpacked,
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertIn("choose build_cuda_candidates", proc.stdout)

    def test_remote_worker_chooser_caching_and_receipt_roundtrip(self):
        import types
        import bistro_local
        from bistro_local import compute_remote, engine, paths
        from bistro_local.engine import remote_worker

        model = _tiny_qwen3()
        fake_env = {
            "device": "cuda:NVIDIA L4:sm_89",
            "gpu_name": "NVIDIA L4",
            "cc": "sm_89",
            "vram_bytes": 24 << 30,
            "native_bf16": True,
            "bandwidth_gb_s": 300.0,
            "weight_bytes": cuda_candidates.model_weight_bytes(model),
            "versions": {"torch": torch.__version__, "transformers": "5.22.1", "cuda": "13.0",
                         "cc": "sm_89", "triton": "", "kernels": "", "helion": "", "flash_attn": ""},
        }
        calls = 0

        def fake_compile(fn, **kw):
            return lambda *args, **kwargs: fn(*args, **kwargs)

        def fake_choose(m, key, arms, cases, *, cache_dir=None, repeats=3, machine=None, measurement=None):
            nonlocal calls
            calls += 1
            return choose(m, key, arms, cases, cache_dir=cache_dir, repeats=repeats, machine=machine, measurement=measurement)

        fixed_out = torch.ones((20, 256), dtype=torch.float32)
        fixed_tok = torch.arange(20, dtype=torch.long)

        def fake_replay(m, input_ids, *, max_new_tokens=20, forced_prefix=(), **_kw):
            patched = any("rms" in type(sub).__name__.lower() and "forward" in vars(sub) for sub in m.modules())
            dt = 0.005 if patched else 0.012
            return Replay(
                outputs=fixed_out,
                tokens=fixed_tok,
                seconds=dt,
                units=max_new_tokens,
                metrics={"decode_tok_s": max_new_tokens / dt},
                history=torch.tensor(forced_prefix) if forced_prefix else None,
                trace=[
                    cuda_candidates._trace_window("prefill", int(input_ids.shape[-1]), 1, dt * 0.2, dt * 0.1, 0.0, None),
                    cuda_candidates._trace_window("decode", max(1, max_new_tokens - 1), max(1, max_new_tokens - 1),
                                                  dt * 0.8, dt * 0.6, 0.0, None),
                ],
            )

        class FakeTransport:
            def __init__(self, root):
                self.session = {
                    "id": "fixture",
                    "provider": "colab",
                    "device": "cuda",
                    "name": "Colab L4 · Standard",
                    "hardware": {"gpu": "NVIDIA L4"},
                    "deadline": 9e9,
                }
                self.root = root
                self.closed = False

            def _record_remote_activity(self, text):
                return True

            def boot(self, stop):
                pass

            def request(self, name, payload, stop=None):
                from io import StringIO
                import json as _json
                buf = StringIO()
                remote_worker._request({"name": name, "payload": dict(payload)}, buf, type("C", (), {"is_set": lambda s: False})())
                for line in buf.getvalue().splitlines():
                    row = _json.loads(line)
                    yield row["event"], row["value"]

            def detach(self, *, save_caches=True):
                self.closed = True

        fake_bundle = type("FakeBundle", (), {"model": model, "tokenizer": None, "offload": None, "dtype_str": "float32"})()
        fake_dual_mod = types.ModuleType("bistro_local.dual")
        fake_dual_mod.DUAL = type("FakeDual", (), {"current": fake_bundle})()

        from dataclasses import dataclass

        @dataclass
        class FakeLoadSpec:
            repo: str
            backend: str
            gguf_file: str = ""
            revision: str = ""
            kernel_policy: str = "builtin"
            speculative: dict | None = None

        def fake_load_model(spec, cancel):
            return {"loaded": True, "backend": spec.backend, "revision": "rev-fixture", "context": 512, "effective": {"backend": spec.backend}}

        fake_rpc_mod = types.ModuleType("bistro_local.engine.rpc")
        fake_rpc_mod.LoadSpec = FakeLoadSpec
        fake_rpc_mod._load_model = fake_load_model
        fake_host_mod = types.ModuleType("bistro_local.engine.host")
        fake_host_mod.facts = lambda repo, rev=None: {"quantized": {}}

        with (
            tempfile.TemporaryDirectory() as td,
            patch.dict("sys.modules", {
                "bistro_local.dual": fake_dual_mod,
                "bistro_local.engine.rpc": fake_rpc_mod,
                "bistro_local.engine.host": fake_host_mod,
            }),
            patch.object(bistro_local, "dual", fake_dual_mod, create=True),
            patch.object(engine, "rpc", fake_rpc_mod, create=True),
            patch.object(engine, "host", fake_host_mod, create=True),
            patch.object(paths, "SETTINGS_DIR", Path(td)),
            patch.object(remote_env, "install", return_value=None),
            patch.object(remote_worker, "_load_vllm", return_value=(None, None)),
            patch.object(cuda_candidates, "cuda_environment", return_value=fake_env),
            patch.object(torch, "compile", side_effect=fake_compile),
            patch.object(cuda_candidates, "replay_plain", side_effect=fake_replay),
            patch.object(cuda_candidates, "choose", side_effect=fake_choose),
            patch.object(compute_remote, "colab_activity"),
        ):
            # Default kernel_policy="builtin" skips tuning and returns builtin chooser receipt.
            builtin_settings = FakeLoadSpec(repo="test/tiny-qwen3", backend="remote:fixture")
            transport = FakeTransport(Path(td))
            b_def = remote_runtime.load(builtin_settings, stop=None, transport=transport)
            self.assertEqual(b_def.receipt["remote"]["chooser"]["winner"], "builtin")
            self.assertEqual(b_def.receipt["remote"]["chooser"]["policy"], "builtin")
            self.assertEqual(calls, 0)

            # Explicit Measure-kernels / auto policy runs chooser and caches verdict remotely.
            @dataclass
            class AutoLoadSpec(FakeLoadSpec):
                kernel_policy: str = "auto"

            b1 = remote_runtime.load(AutoLoadSpec(repo="test/tiny-qwen3", backend="remote:fixture"), stop=None, transport=transport)
            self.assertIn("chooser", b1.receipt["remote"])
            self.assertIn("measurement", b1.receipt["remote"]["chooser"])
            self.assertFalse(b1.receipt["remote"]["chooser"]["cached"])
            winner = b1.receipt["execution"]["cuda_chooser"]["winner"]
            row_ids = {r["id"] for r in b1.receipt["remote"]["chooser"]["rows"]}
            self.assertIn(winner, row_ids)
            b2 = remote_runtime.load(AutoLoadSpec(repo="test/tiny-qwen3", backend="remote:fixture"), stop=None, transport=transport)
            self.assertTrue(b2.receipt["remote"]["chooser"]["cached"])
            self.assertEqual(b2.receipt["execution"]["cuda_chooser"]["winner"], winner)
            self.assertEqual(calls, 2)
            remote_worker._release_chooser()

    def test_remote_worker_restore_failure_unloads_and_fails_load(self):
        import types
        from dataclasses import dataclass
        import bistro_local
        from bistro_local import compute_remote, engine, paths
        from bistro_local.engine import remote_worker, state

        model = _tiny_qwen3()
        fake_env = {
            "device": "cuda:NVIDIA L4:sm_89",
            "gpu_name": "NVIDIA L4",
            "cc": "sm_89",
            "vram_bytes": 24 << 30,
            "native_bf16": True,
            "bandwidth_gb_s": 300.0,
            "weight_bytes": cuda_candidates.model_weight_bytes(model),
            "versions": {"torch": torch.__version__, "transformers": "5.22.1", "cuda": "13.0",
                         "cc": "sm_89", "triton": "", "kernels": "", "helion": "", "flash_attn": ""},
        }
        fixed_out = torch.ones((2, 256), dtype=torch.float32)
        fixed_tok = torch.arange(20, dtype=torch.long)

        def fake_replay(m, input_ids, *, max_new_tokens=20, **_kw):
            return Replay(
                outputs=fixed_out,
                tokens=fixed_tok,
                seconds=0.01,
                units=max_new_tokens,
                metrics={"decode_tok_s": max_new_tokens / 0.01},
                trace=[
                    cuda_candidates._trace_window("prefill", int(input_ids.shape[-1]), 1, 0.002, 0.001, 0.0, None),
                    cuda_candidates._trace_window("decode", max(1, max_new_tokens - 1), max(1, max_new_tokens - 1),
                                                  0.008, 0.006, 0.0, None),
                ],
            )

        undo_called = 0

        def bad_install(m):
            def bad_undo():
                nonlocal undo_called
                undo_called += 1
                raise RuntimeError("injected restore failure")
            return bad_undo

        bad_arm = Candidate("bad_restore", "Bad Restore", "v1", bad_install)
        fake_bundle = type("FakeBundle", (), {"model": model, "tokenizer": None, "offload": None, "dtype_str": "float32"})()

        class FakeDual:
            def __init__(self):
                self.current = fake_bundle
                self.unload_calls = 0

            def unload_all(self, prune_disk=False):
                self.unload_calls += 1
                self.current = None
                return "unloaded"

        fake_dual_instance = FakeDual()
        fake_dual_mod = types.ModuleType("bistro_local.dual")
        fake_dual_mod.DUAL = fake_dual_instance

        @dataclass
        class AutoLoadSpec:
            repo: str
            backend: str
            gguf_file: str = ""
            revision: str = ""
            kernel_policy: str = "auto"
            speculative: dict | None = None

        fake_rpc_mod = types.ModuleType("bistro_local.engine.rpc")
        fake_rpc_mod.LoadSpec = AutoLoadSpec
        fake_rpc_mod._load_model = lambda spec, cancel: {
            "loaded": True, "backend": spec.backend, "revision": "rev-restore",
            "context": 512, "effective": {"backend": spec.backend},
        }
        fake_host_mod = types.ModuleType("bistro_local.engine.host")
        fake_host_mod.facts = lambda repo, rev=None: {"quantized": {}}

        class FakeTransport:
            def __init__(self, root):
                self.session = {
                    "id": "fixture-restore",
                    "provider": "colab",
                    "device": "cuda",
                    "name": "Colab L4 · Standard",
                    "hardware": {"gpu": "NVIDIA L4"},
                    "deadline": 9e9,
                }
                self.root = root
                self.closed = False

            def _record_remote_activity(self, text):
                return True

            def boot(self, stop):
                pass

            def request(self, name, payload, stop=None):
                from io import StringIO
                import json as _json
                import traceback
                buf = StringIO()
                try:
                    remote_worker._request(
                        {"name": name, "payload": dict(payload)},
                        buf,
                        type("C", (), {"is_set": lambda s: False})(),
                    )
                except Exception as exc:
                    traceback.format_exc()
                    buf.write(_json.dumps({"event": "error", "value": f"{type(exc).__name__}: {exc}"}) + "\n")
                for line in buf.getvalue().splitlines():
                    row = _json.loads(line)
                    if row["event"] == "error":
                        raise remote_runtime.RpcError(row["value"])
                    yield row["event"], row["value"]

            def detach(self, *, save_caches=True):
                self.closed = True

        with (
            tempfile.TemporaryDirectory() as td,
            patch.dict("sys.modules", {
                "bistro_local.dual": fake_dual_mod,
                "bistro_local.engine.rpc": fake_rpc_mod,
                "bistro_local.engine.host": fake_host_mod,
            }),
            patch.object(bistro_local, "dual", fake_dual_mod, create=True),
            patch.object(engine, "rpc", fake_rpc_mod, create=True),
            patch.object(engine, "host", fake_host_mod, create=True),
            patch.object(paths, "SETTINGS_DIR", Path(td)),
            patch.object(remote_env, "install", return_value=None),
            patch.object(cuda_candidates, "cuda_environment", return_value=fake_env),
            patch.object(cuda_candidates, "build_cuda_candidates", return_value=[bad_arm]),
            patch.object(cuda_candidates, "replay_plain", side_effect=fake_replay),
            patch.object(compute_remote, "colab_activity"),
        ):
            state.write({"loaded": True, "repo": "test/tiny-qwen3"})
            transport = FakeTransport(Path(td))
            with self.assertRaises(remote_runtime.RpcError) as ctx:
                remote_runtime.load(AutoLoadSpec(repo="test/tiny-qwen3", backend="remote:fixture"), stop=None, transport=transport)
            msg = str(ctx.exception).lower()
            self.assertEqual(undo_called, 1)
            self.assertIn("restore", msg)
            self.assertIn("unloaded", msg)
            self.assertEqual(fake_dual_instance.unload_calls, 1)
            self.assertIsNone(fake_dual_instance.current)
            self.assertFalse(state.read()["loaded"])
            self.assertTrue(transport.closed)


class CudaK2AndHelionFixTests(unittest.TestCase):
    def test_helion_module_global_avoids_closure(self):
        import inspect
        import types

        fake_helion = types.ModuleType("helion")
        captured_closures: dict[str, tuple[str, ...]] = {}

        def fake_kernel(**_kw):
            def deco(fn):
                captured_closures[fn.__name__] = tuple(fn.__code__.co_freevars)
                return fn

            return deco

        fake_helion.kernel = fake_kernel
        fake_hl = types.ModuleType("helion.language")
        with (
            patch.dict("sys.modules", {"helion": fake_helion, "helion.language": fake_hl}),
            patch.dict(cuda_candidates._HELION_CACHE, {}, clear=True),
        ):
            cuda_candidates._lazy_helion_kernels(effort="quick", static_shapes=False)
        self.assertTrue(captured_closures)
        for name, freevars in captured_closures.items():
            self.assertEqual(freevars, (), f"{name} captured closure vars: {freevars}")

    def test_verify_hooks_moves_ids_to_model_device(self):
        model = _tiny_qwen3()
        ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        noop = cuda_candidates.Candidate("noop", "Noop", "1", lambda _m: (lambda: None), hook_safe=True)
        seen_devices = []
        orig_forward = model.forward

        def tracking_forward(*args, **kwargs):
            seen_devices.append(kwargs["input_ids"].device)
            return orig_forward(*args, **kwargs)

        with (
            patch.object(cuda_candidates, "_device_of", return_value=torch.device("cpu")),
            patch.object(model, "forward", side_effect=tracking_forward),
        ):
            ok, info = cuda_candidates.verify_hooks_under_arm(model, noop, ids)
        self.assertTrue(ok, info)
        self.assertEqual(seen_devices, [torch.device("cpu")])

    def test_replay_plain_and_k2_profile_emit_valid_traces(self):
        from bistro_local.perf import machine, trace as validate_trace, workload as perf_workload

        model = _tiny_qwen3()
        ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        with tempfile.TemporaryDirectory() as td:
            m_facts = machine.probe("cpu", Path(td))
            f_facts, w_facts, geom = perf_workload.torch_checkpoint(model, {}, "cpu", "float32")
            wk_decode = perf_workload.checkpoint(f_facts, w_facts, geom, phase="decode", tokens=3, context=4)
            rep = cuda_candidates.replay_plain(model, ids, max_new_tokens=4)
            self.assertEqual(len(rep.trace), 2)
            for row in rep.trace:
                t_val = validate_trace(row)
                self.assertGreater(t_val["wall_s"], 0)
            case = cuda_candidates.build_plain_case(ids, max_new_tokens=4, workload=[wk_decode])
            self.assertEqual(case.workload, [wk_decode])

            prof_k2 = cuda_candidates.profile_cuda_replay_k2(
                model, ids, max_new_tokens=4, machine_facts=m_facts, dtype="float32"
            )
            self.assertIn("prefill", prof_k2["performance"])
            self.assertIn("decode", prof_k2["performance"])
            for win in prof_k2["performance"].values():
                attributed = sum(v["measured_s_per_token"] or 0.0 for v in win["terms"].values())
                self.assertAlmostEqual(attributed + win["unattributed_s_per_token"], win["wall_s_per_token"], places=9)

    def test_cudagraph_wrapper_static_reuse_fp8_and_prompt_lookup_parity(self):
        model = _tiny_qwen3()
        compiled_cache = {}
        compile_calls = []

        def fake_compile(fn, **kw):
            compile_calls.append(dict(kw))
            return lambda *args, **kwargs: fn(*args, **kwargs)

        with patch.object(torch, "compile", side_effect=fake_compile):
            arm_cg = cuda_candidates.Candidate(
                id="compile_static_cudagraph",
                label="test",
                version="v1",
                install=cuda_candidates._make_compile_installer(
                    compiled_cache, mode="reduce-overhead", use_static_cache=True, cache_len=64
                ),
            )
            undo = arm_cg.install(model)
            ids = torch.tensor([[1, 2, 3, 4, 1, 2, 3, 4]], dtype=torch.long)
            r1 = cuda_candidates.replay_plain(model, ids, max_new_tokens=6)
            sc1 = getattr(model, "_bistro_static_cache", None)
            self.assertIsNotNone(sc1)
            r2 = cuda_candidates.replay_plain(model, ids, max_new_tokens=6)
            sc2 = getattr(model, "_bistro_static_cache", None)
            self.assertIs(sc1, sc2)
            self.assertTrue(torch.equal(r1.tokens, r2.tokens))

            # Prompt lookup under StaticCache matches plain decoding greedily.
            r_pld, pld_stats = cuda_candidates.replay_prompt_lookup(model, ids, max_new_tokens=6)
            self.assertTrue(torch.equal(r1.tokens, r_pld.tokens))
            self.assertEqual(pld_stats["kv_cache_mode"], "static")
            undo()
            self.assertIsNone(getattr(model, "_bistro_static_cache", None))

        # DynamicCache prompt lookup matches plain decoding greedily on built-in model.
        r_plain = cuda_candidates.replay_plain(model, ids, max_new_tokens=6)
        r_pld_dyn, dyn_stats = cuda_candidates.replay_prompt_lookup(model, ids, max_new_tokens=6)
        self.assertTrue(torch.equal(r_plain.tokens, r_pld_dyn.tokens))
        self.assertEqual(dyn_stats["kv_cache_mode"], "dynamic")

        # FP8 weight-only install + clean undo preserves model parameters and forwards.
        before_w = model.model.layers[0].mlp.gate_proj.weight.detach().clone()
        fp8_arm = cuda_candidates.make_fp8_candidate(model, mode="weight_only")
        undo_fp8 = fp8_arm.install(model)
        self.assertNotIn("weight", model.model.layers[0].mlp.gate_proj._parameters)
        self.assertEqual(model.model.layers[0].mlp.gate_proj._fp8_weight.dtype, torch.float8_e4m3fn)
        out_fp8 = cuda_candidates.replay_plain(model, ids, max_new_tokens=3)
        self.assertEqual(out_fp8.units, 3)
        undo_fp8()
        self.assertIn("weight", model.model.layers[0].mlp.gate_proj._parameters)
        self.assertTrue(torch.equal(model.model.layers[0].mlp.gate_proj.weight, before_w))

    def test_aten_rms_exact_and_leaf_patcher_without_swiglu_and_contiguous_triton_guard(self):
        from bistro_local.kernel_chooser import Measurement

        model = _tiny_qwen3()
        ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        if hasattr(torch.nn.functional, "rms_norm"):
            arms = cuda_candidates.build_cuda_candidates(
                model, include_hub=False, include_compile=False, include_triton=False, include_helion=False
            )
            by_id = {a.id: a for a in arms}
            self.assertIn("aten_rms_exact", by_id)
            aten_arm = by_id["aten_rms_exact"]
            self.assertTrue(aten_arm.hook_safe)
            self.assertEqual(aten_arm.targets, ("host",))
            ok, info = cuda_candidates.verify_hooks_under_arm(model, aten_arm, ids)
            self.assertTrue(ok, info)

            # Verify numerical exactness of _aten_rms_exact on standard and offset RMSNorm formulas.
            w = torch.randn(16)
            x = torch.randn(2, 4, 16)
            ref_std = w * (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)).to(x.dtype)
            got_std = cuda_candidates._aten_rms_exact(x, w, 1e-6, weight_offset=0.0, cast_before_weight=True)
            self.assertTrue(torch.allclose(got_std, ref_std, atol=1e-6, rtol=1e-6))

            ref_off = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + w.float())).to(x.dtype)
            got_off = cuda_candidates._aten_rms_exact(x, w, 1e-6, weight_offset=1.0, cast_before_weight=False)
            self.assertTrue(torch.allclose(got_off, ref_off, atol=1e-6, rtol=1e-6))

            # Optional swiglu_builder=None leaves MLP forward completely untouched.
            orig_mlp_fwd = model.model.layers[0].mlp.forward
            undo = aten_arm.install(model)
            self.assertEqual(model.model.layers[0].mlp.forward, orig_mlp_fwd)
            undo()

        # _rms_norm_kernel source must guard full contiguity, not only last-dim stride, for chunked 4D slices.
        src = Path(cuda_candidates.__file__).read_text()
        self.assertIn("if not x_2d.is_contiguous():", src)
        self.assertEqual(Measurement().budget_s, 25.0)


class PublishedHubPerOpTests(unittest.TestCase):
    def test_partial_rotary_handles_5arg_6arg_full_partial_and_fallback(self):
        def _rot_half(x):
            d = x.shape[-1] // 2
            return torch.cat((-x[..., d:], x[..., :d]), dim=-1)

        def _eager(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
            if isinstance(position_ids, int):
                unsqueeze_dim = position_ids
            cu, su = cos.unsqueeze(unsqueeze_dim), sin.unsqueeze(unsqueeze_dim)
            dims = cos.shape[-1]
            if dims == 0 or dims > q.shape[-1]:
                return q, k
            qr = q[..., :dims] * cu + _rot_half(q[..., :dims]) * su
            kr = k[..., :dims] * cu + _rot_half(k[..., :dims]) * su
            if dims < q.shape[-1]:
                return torch.cat((qr, q[..., dims:]), dim=-1), torch.cat((kr, k[..., dims:]), dim=-1)
            return qr, kr

        k_calls = []

        def _hub_k(q, k, cos, sin, unsqueeze_dim=1):
            k_calls.append((q.shape[-1], unsqueeze_dim))
            return _eager(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)

        wrapped = cuda_candidates._partial_rotary(_hub_k, _eager, require_cuda=False)
        q = torch.randn(1, 4, 3, 16)
        k = torch.randn(1, 2, 3, 16)
        cos_full, sin_full = torch.randn(1, 3, 16), torch.randn(1, 3, 16)
        cos_part, sin_part = torch.randn(1, 3, 8), torch.randn(1, 3, 8)

        # 4-arg + kw, 5-arg positional int, and 6-arg with position_ids tensor
        for call in (
            lambda: wrapped(q, k, cos_full, sin_full, unsqueeze_dim=1),
            lambda: wrapped(q, k, cos_full, sin_full, 1),
            lambda: wrapped(q, k, cos_full, sin_full, torch.arange(3)[None], 1),
        ):
            qo, ko = call()
            qe, ke = _eager(q, k, cos_full, sin_full)
            torch.testing.assert_close(qo, qe)
            torch.testing.assert_close(ko, ke)

        # Partial rotary (25%/50% dims) slices cleanly and stitches tail back
        qp, kp = wrapped(q, k, cos_part, sin_part, torch.arange(3)[None], 1)
        qpe, kpe = _eager(q, k, cos_part, sin_part)
        torch.testing.assert_close(qp, qpe)
        torch.testing.assert_close(kp, kpe)
        self.assertIn((8, 1), k_calls)

        # Invalid/odd dims falls back to eager without invoking kernel
        before = len(k_calls)
        wrapped(q, k, torch.randn(1, 3, 0), torch.randn(1, 3, 0))
        self.assertEqual(len(k_calls), before)

    def test_hub_rms_and_liger_swiglu_builders(self):
        import types as _t

        x = torch.randn(2, 4, 16, dtype=torch.bfloat16)
        w = torch.randn(16, dtype=torch.bfloat16) * 0.1
        eps = 1e-6

        def _ref_rms(inp, wt, off):
            xf = inp.float()
            inv = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
            return (xf * inv * (wt.float() + off)).to(inp.dtype)

        stub_tiny = _t.SimpleNamespace(
            tinygrad_rms_norm_simple=lambda inp, e: (inp.float() * torch.rsqrt(inp.float().pow(2).mean(-1, keepdim=True) + e)).to(inp.dtype)
        )
        stub_ln = _t.SimpleNamespace(
            layers=_t.SimpleNamespace(
                LlamaRMSNorm=_t.SimpleNamespace(
                    forward=lambda owner, inp: (inp.float() * torch.rsqrt(inp.float().pow(2).mean(-1, keepdim=True) + owner.variance_epsilon)).to(inp.dtype) * owner.weight
                )
            )
        )
        stub_liger = _t.SimpleNamespace(
            rms_norm=_t.SimpleNamespace(
                LigerRMSNormFunction=_t.SimpleNamespace(
                    apply=lambda inp, wt, e, off, mode, ip, rm: _ref_rms(inp, wt, off)
                )
            ),
            swiglu=_t.SimpleNamespace(
                LigerSiLUMulFunction=_t.SimpleNamespace(apply=lambda g, u: torch.nn.functional.silu(g) * u)
            ),
        )

        def fake_hub(repo, ver):
            return {"tinygrad-rms": stub_tiny, "layer-norm": stub_ln, "liger-kernels": stub_liger}[repo]

        with patch.object(cuda_candidates, "_hub", side_effect=fake_hub):
            for repo in ("tinygrad-rms", "layer-norm", "liger-kernels"):
                fn = cuda_candidates._hub_rms_builder(repo)
                for off, cbw in ((0.0, True), (1.0, False)):
                    got = fn(x, w, eps, weight_offset=off, cast_before_weight=cbw)
                    torch.testing.assert_close(got, _ref_rms(x, w, off), atol=2e-2, rtol=2e-2)

            sw_fn = cuda_candidates._hub_liger_swiglu_builder()
            g, u = torch.randn(2, 16), torch.randn(2, 16)
            torch.testing.assert_close(sw_fn(g, u), torch.nn.functional.silu(g) * u)

    def test_fla_and_causal_conv1d_installers_and_undo(self):
        import sys as _sys
        import types as _t

        mod_name = "transformers.models.fake_a5_hybrid.modeling_fake_a5"
        pymod = _t.ModuleType(mod_name)
        orig_chunk = lambda q, k, v, g, beta, **kw: ("orig_chunk", kw)
        orig_rec = lambda q, k, v, g, beta, **kw: ("orig_rec", kw)
        orig_conv = lambda x, w, b=None, activation=None, **kw: ("orig_conv", kw)
        pymod.chunk_gated_delta_rule = orig_chunk
        pymod.fused_recurrent_gated_delta_rule = orig_rec
        pymod.causal_conv1d_fn = orig_conv
        _sys.modules[mod_name] = pymod

        class _FakeRMSNormGated(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(8))
                self.variance_epsilon = 1e-6
                self.activation = "silu"

            def forward(self, hidden_states, gate=None):
                return hidden_states * 0.0

        _FakeRMSNormGated.__module__ = mod_name

        class _Hybrid(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.gn = _FakeRMSNormGated()

        m = _Hybrid()
        seen = []
        stub_fla = _t.SimpleNamespace(
            chunk_gated_delta_rule=lambda *a, cu_seqlens=None, **kw: seen.append(("chunk", cu_seqlens)) or "fla_chunk",
            fused_recurrent_gated_delta_rule=lambda *a, cu_seqlens=None, **kw: seen.append(("rec", cu_seqlens)) or "fla_rec",
            modules=_t.SimpleNamespace(
                fused_norm_gate=_t.SimpleNamespace(
                    rms_norm_gated=lambda x, gate, w, b, act, **kw: seen.append(("gn", act)) or (x + 1.0)
                )
            ),
        )
        stub_conv = _t.SimpleNamespace(
            causal_conv1d_fn=lambda x, weight, bias=None, activation=None, seq_idx=None: seen.append(("conv", seq_idx)) or x * 3.0
        )

        try:
            with patch.object(cuda_candidates, "_hub", side_effect=lambda r, v: stub_fla if r == "fla" else stub_conv):
                fla_inst = cuda_candidates._make_fla_installer(
                    [pymod],
                    {"chunk_gated_delta_rule": "chunk_gated_delta_rule",
                     "fused_recurrent_gated_delta_rule": "fused_recurrent_gated_delta_rule"},
                    require_cuda=False,
                )
                conv_inst = cuda_candidates._make_hub_symbols_installer(
                    "causal-conv1d", 3, [pymod], {"causal_conv1d_fn": "causal_conv1d_fn"}, require_cuda=False
                )
                u1 = fla_inst(m)
                u2 = conv_inst(m)

                self.assertEqual(pymod.chunk_gated_delta_rule(1, 2, 3, 4, 5, cu_seq_lens_q=[0, 4]), "fla_chunk")
                self.assertEqual(pymod.fused_recurrent_gated_delta_rule(1, 2, 3, 4, 5, cu_seq_lens_q=[0, 1]), "fla_rec")
                self.assertEqual(pymod.causal_conv1d_fn(torch.ones(2), torch.ones(2), activation="silu", seq_idx=7, extra=1).sum().item(), 6.0)
                self.assertEqual(m.gn(torch.zeros(1, 8), gate=torch.ones(1, 8)).sum().item(), 8.0)
                self.assertEqual(seen, [("chunk", [0, 4]), ("rec", [0, 1]), ("conv", 7), ("gn", "silu")])

                u2()
                u1()
                self.assertIs(pymod.chunk_gated_delta_rule, orig_chunk)
                self.assertIs(pymod.causal_conv1d_fn, orig_conv)
                self.assertEqual(m.gn(torch.ones(1, 8)).sum().item(), 0.0)
        finally:
            _sys.modules.pop(mod_name, None)

    def test_hub_fbgemm_pad16_pads_rowwise_scales_and_restores_weights(self):
        import types as _t

        model = _tiny_qwen3()
        before_w = model.model.layers[0].mlp.gate_proj.weight.detach().clone()
        fp8_calls = []

        def fake_scaled_mm(a, b, *, scale_a, scale_b, out_dtype=torch.bfloat16, use_fast_accum=False):
            # Reject M < 16 to force the `pad16` path, verifying `scale_a` is padded to (16, 1)!
            if a.shape[0] < 16:
                raise RuntimeError("M must be >= 16")
            self.assertEqual(tuple(scale_a.shape), (a.shape[0], 1))
            self.assertEqual(tuple(scale_b.shape), (1, b.shape[1]))
            fp8_calls.append((a.shape[0], use_fast_accum))
            return ((a.float() * scale_a) @ (b.float() * scale_b)).to(out_dtype)

        def fake_quantize_row(x):
            s = (x.float().abs().amax(dim=-1) / 448.0).clamp(min=1e-12)
            q = (x.float() / s.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            return q, s

        stub_fb = _t.SimpleNamespace(quantize_fp8_per_row=fake_quantize_row)
        with (
            patch.object(cuda_candidates, "_hub", return_value=stub_fb),
            patch.object(torch, "_scaled_mm", side_effect=fake_scaled_mm),
        ):
            arm = cuda_candidates.make_fp8_candidate(model, mode="hub_fbgemm")
            undo = arm.install(model)
            try:
                x = torch.randn(1, 3, model.config.hidden_size)
                out = model.model.layers[0].mlp.gate_proj(x)
                self.assertEqual(tuple(out.shape), (1, 3, model.config.intermediate_size))
                self.assertTrue(any(m == 16 and fast for m, fast in fp8_calls))
            finally:
                undo()
        torch.testing.assert_close(model.model.layers[0].mlp.gate_proj.weight, before_w)

    def test_compose_candidates_rollback_and_l4_recommended_map(self):
        from bistro_local.kernel_chooser import Candidate

        log = []
        c1 = Candidate(id="op1", label="op1", version="v1", hook_safe=True,
                       install=lambda m: (log.append("in1"), lambda: log.append("out1"))[1])
        c2 = Candidate(id="op2", label="op2", version="v1", hook_safe=False,
                       install=lambda m: (log.append("in2"), lambda: log.append("out2"))[1])
        c_fail = Candidate(id="fail", label="fail", version="v1", hook_safe=True,
                           install=lambda m: (_ for _ in ()).throw(RuntimeError("boom")))

        model = _tiny_qwen3()
        comp = cuda_candidates.compose_candidates([c1, c2])
        self.assertFalse(comp.hook_safe)
        undo = comp.install(model)
        self.assertEqual(undo.installed_ids, ("op1", "op2"))
        undo()
        self.assertEqual(log, ["in1", "in2", "out2", "out1"])

        # Strict transactional rollback on failure
        log.clear()
        comp_bad = cuda_candidates.compose_candidates([c1, c_fail, c2])
        with self.assertRaises(RuntimeError):
            comp_bad.install(model)
        self.assertEqual(log, ["in1", "out1"])

        # Best-effort skips failing optional op and keeps remaining ops
        log.clear()
        comp_be = cuda_candidates.compose_candidates([c1, c_fail, c2], best_effort=True)
        u_be = comp_be.install(model)
        self.assertEqual(u_be.installed_ids, ("op1", "op2"))
        u_be()
        self.assertEqual(log, ["in1", "in2", "out2", "out1"])

        # Verify L4 build_cuda_candidates exposes all published ops + composed `hub_per_op_map`
        fake_env = {
            "device": "cuda:NVIDIA L4:sm_89", "gpu_name": "NVIDIA L4", "cc": "sm_89",
            "vram_bytes": 24 * 1024**3, "native_bf16": True, "bandwidth_gb_s": 300.0,
            "weight_bytes": 1024,
            "versions": {"torch": torch.__version__, "transformers": "5.22.1",
                         "kernels": "0.18.2", "triton": "3.8.0", "helion": ""},
        }
        with patch.object(cuda_candidates, "cuda_environment", return_value=fake_env):
            arms = cuda_candidates.build_cuda_candidates(
                model, include_hub=True, include_compile=False, include_triton=False, include_helion=False
            )
        ids = {a.id for a in arms}
        for expected in (
            "aten_rms_exact", "hub_activation_silu_mul", "hub_liger_rms", "hub_liger_swiglu",
            "hub_liger_rotary", "hub_layer_norm", "hub_tinygrad_rms", "hub_flash_attn2",
            "hub_rotary", "hub_fp8_fbgemm", "hub_per_op_map",
        ):
            self.assertIn(expected, ids)

    def test_a5_driver_dry_run_exits_clean(self):
        import json
        import os
        import subprocess
        import sys

        driver = Path(__file__).resolve().parent / "a5_l4_kernels.py"
        proc = subprocess.run(
            [sys.executable, "-B", str(driver), "--dry-run"],
            capture_output=True, text=True, timeout=60, env=dict(os.environ, BISTRO_NO_MLX="1"),
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(payload["status"], "dry_ok")
        self.assertIn("rmsnorm", payload["catalog_ops"])
        self.assertTrue(len(payload["sample_l4_op_map"]) >= 3)

    def test_a5_driver_live_provisioning_uses_real_compute_remote_api(self):
        import argparse
        import contextlib
        import importlib.util
        import json
        import time

        drv_path = Path(__file__).resolve().parent / "a5_l4_kernels.py"
        spec_mod = importlib.util.spec_from_file_location("a5_l4_kernels_test", drv_path)
        drv = importlib.util.module_from_spec(spec_mod)
        spec_mod.loader.exec_module(drv)

        calls = []
        sess_state = {
            "id": "a5sid",
            "provider": "colab",
            "resource": "bistro-a5sid",
            "state": "starting",
            "started": time.time(),
            "deadline": time.time() + 1500,
            "hardware": {"device": "cuda", "gpu": "NVIDIA L4", "memory_gb": 22.5},
            "units_used": 0.25,
        }
        polls = [0]

        class _FakeCompute:
            PROVIDERS = {"colab": {"paid_units": 688.17}}

            @staticmethod
            def connect(provider):
                calls.append(("connect", provider))
                return {"colab_assignments": []}

            @staticmethod
            def caps(patch):
                calls.append(("caps", dict(patch)))
                return {"caps": patch}

            @staticmethod
            def start(req):
                calls.append(("start", dict(req)))
                if req.get("dry_run", True) is not False:
                    return {"quote": {
                        "reserved_usd": 1.5,
                        "minutes": req["minutes"],
                        "free_only": False,
                        "unit_cap": 15.0,
                        "unit_price": 0.10,
                        "offer": {"id": req["target"], "name": "Colab L4", "device": "cuda", "accelerator": "L4", "memory_gb": 22.5},
                    }}
                return {"sessions": [dict(sess_state)]}

            @staticmethod
            def _get(sid):
                polls[0] += 1
                if polls[0] == 1:
                    sess_state["state"] = "ready"
                return dict(sess_state)

            @staticmethod
            def stop(sid):
                calls.append(("stop", sid))
                sess_state["state"] = "stopped"
                sess_state["ended"] = time.time()

            @staticmethod
            def _command(cmd, **_kw):
                calls.append(("command", cmd[0]))
                return ""

            @staticmethod
            @contextlib.contextmanager
            def colab_activity(sess):
                calls.append(("activity_enter", sess["id"]))
                try:
                    yield
                finally:
                    calls.append(("activity_exit", sess["id"]))

        class _FakeLink:
            def __init__(self, name):
                calls.append(("link_open", name))
                self.n = 0

            def execute(self, code):
                self.n += 1
                if "A5_STARTED" in code:
                    return "A5_STARTED\n"
                if "A5_POLL" in code:
                    return 'A5_POLL {"n": 10, "exit": "0", "chunk": "done"}\n'
                if "A5_JSON_START" in code:
                    return 'A5_JSON_START\n{"per_op": {"rmsnorm": {}}, "whole_model": {}}\nA5_JSON_END\n'
                return ""

            def close(self):
                calls.append(("link_close", True))

        with tempfile.TemporaryDirectory(dir="/private/tmp", prefix="bistro-a5-ut-") as td:
            out_json = Path(td) / "a5.json"
            args = argparse.Namespace(
                gpu="L4", model="qwen3-8b", skip_model=False,
                max_minutes=25.0, max_dollars=1.50, out=out_json,
            )
            with (
                patch.dict(sys.modules, {"bistro_local.compute_remote": _FakeCompute}),
                patch.object(sys.modules["bistro_local"], "compute_remote", _FakeCompute, create=True),
                patch("bistro_local.colab_transport.KernelLink", _FakeLink),
                patch.object(drv, "_check_zero_assignments", return_value=(0, "active assignments: 0")),
                patch.object(drv.time, "sleep", return_value=None),
            ):
                rc = drv._run_live(args)
            rep = json.loads(out_json.read_text())
            self.assertEqual(rc, 0, rep.get("error"))
            self.assertEqual(rep["status"], "measured")
            self.assertEqual(rep["active_assignments"], 0)
            self.assertIn("per_op", rep["results"])
            self.assertIn(("connect", "colab"), calls)
            self.assertIn(("activity_enter", "a5sid"), calls)
            self.assertIn(("stop", "a5sid"), calls)


if __name__ == "__main__":
    unittest.main()
