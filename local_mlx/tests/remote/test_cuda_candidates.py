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
        self.assertEqual(auto_policy.get("kernels"), "0.17.2")
        self.assertIn("helion", auto_policy)

        override = remote_env.inference_requirements(
            {"backend": "torch-cuda", "kernel_policy": "builtin", "_cuda_chooser": True, "kv": {"format": "full"}}
        )
        self.assertEqual(override.get("kernels"), "0.17.2")
        self.assertIn("helion", override)

        cpu_req = remote_env.inference_requirements({"backend": "torch-cpu", "kv": {"format": "full"}})
        self.assertNotIn("kernels", cpu_req)
        self.assertNotIn("helion", cpu_req)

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
        self.assertEqual(tuple(rep.outputs.shape), (2, 256))
        self.assertEqual(tuple(rep.tokens.shape), (6,))
        self.assertIn("ttft_s", rep.metrics)
        self.assertIn("decode_tok_s", rep.metrics)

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
        from bistro_local import compute_remote, paths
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

        fixed_out = torch.ones((2, 256), dtype=torch.float32)
        fixed_tok = torch.arange(20, dtype=torch.long)

        def fake_replay(m, input_ids, *, max_new_tokens=20, **_kw):
            patched = any("rms" in type(sub).__name__.lower() and "forward" in vars(sub) for sub in m.modules())
            dt = 0.005 if patched else 0.012
            return Replay(
                outputs=fixed_out,
                tokens=fixed_tok,
                seconds=dt,
                units=max_new_tokens,
                metrics={"decode_tok_s": max_new_tokens / dt},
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

            def disconnect(self):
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

        def fake_load_model(spec):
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
            patch.object(paths, "SETTINGS_DIR", Path(td)),
            patch.object(remote_env, "install", return_value=None),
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


if __name__ == "__main__":
    unittest.main()
