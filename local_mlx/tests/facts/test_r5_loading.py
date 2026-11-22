"""Unit tests for R5 · Finding and loading models (registration, hub_catalog, library_api)."""
from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_TESTS_DIR = Path(__file__).resolve().parents[1]
_LOCAL_MLX = _TESTS_DIR.parent
for p in (str(_LOCAL_MLX), str(_LOCAL_MLX.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

from bistro_local import hub_catalog, library_api, registration


def _write_safetensors_header(path: Path, tensors: dict[str, tuple[str, list[int]]]) -> None:
    header: dict[str, dict] = {}
    offset = 0
    sizes = {"F16": 2, "BF16": 2, "F32": 4, "U8": 1, "I8": 1, "U32": 4}
    for name, (dtype, shape) in tensors.items():
        n = 1
        for d in shape:
            n *= d
        nbytes = n * sizes[dtype]
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    raw = json.dumps(header).encode("utf-8")
    pad = (-len(raw)) % 8
    raw += b" " * pad
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\x00" * offset)


class R5LoadingTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self._old_settings = os.environ.get("BISTRO_SETTINGS_DIR")
        os.environ["BISTRO_SETTINGS_DIR"] = str(self.root / "settings")

    def tearDown(self) -> None:
        if self._old_settings is None:
            os.environ.pop("BISTRO_SETTINGS_DIR", None)
        else:
            os.environ["BISTRO_SETTINGS_DIR"] = self._old_settings
        self._tmp.cleanup()

    def test_onnx_registration_and_formats(self) -> None:
        onnx_dir = self.root / "tiny-onnx"
        onnx_dir.mkdir()
        (onnx_dir / "config.json").write_text(json.dumps({"model_type": "qwen2", "hidden_size": 64, "num_hidden_layers": 2, "vocab_size": 1000}))
        (onnx_dir / "model.onnx").write_bytes(b"\x00" * 4096)
        (onnx_dir / "model.onnx_data").write_bytes(b"\x00" * 8192)
        facts = registration.resolve(onnx_dir, refresh=True)
        self.assertEqual(facts["format"], "onnx")
        self.assertIn("onnx", facts["formats"])
        self.assertEqual(facts["runtime"], "onnxruntime")
        self.assertEqual(facts["weight_bytes"], 4096 + 8192)

    def test_derived_plan_and_predict_loading(self) -> None:
        st_dir = self.root / "mixed-q4"
        st_dir.mkdir()
        (st_dir / "config.json").write_text(json.dumps({
            "model_type": "qwen2",
            "hidden_size": 128,
            "num_hidden_layers": 2,
            "vocab_size": 1000,
            "quantization": {"bits": 4, "group_size": 64},
        }))
        _write_safetensors_header(st_dir / "model.safetensors", {
            "model.embed_tokens.weight": ("BF16", [1000, 128]),
            "model.layers.0.self_attn.q_proj.weight": ("U32", [128, 16]),
            "model.layers.0.self_attn.q_proj.scales": ("BF16", [128, 2]),
            "model.layers.0.mlp.gate_proj.weight": ("BF16", [256, 128]),
            "lm_head.weight": ("BF16", [1000, 128]),
        })
        facts = registration.resolve(st_dir, refresh=True)
        self.assertTrue(facts["already_quantized"])
        plan = (facts.get("quantization") or {}).get("plan") or {}
        self.assertEqual(plan.get("attention"), "int4")
        self.assertEqual(plan.get("mlp"), "fp16")

        pred_fp = registration.predict_loading(facts, runtime="MLX (auto → torch)", quant="none")
        pred_dyn4 = registration.predict_loading(facts, runtime="torch · MPS/CPU", quant="dynamic_int4")
        self.assertIn(pred_fp["status"], {"ok", "tight", "offload"})
        # Already-quantized checkpoint keeps stored weight size rather than requantizing.
        self.assertEqual(pred_dyn4["weight_bytes"], pred_fp["weight_bytes"])

        unquant = dict(facts, already_quantized=False)
        pred_uq_fp = registration.predict_loading(unquant, runtime="MLX (auto → torch)", quant="none")
        pred_uq_dyn4 = registration.predict_loading(unquant, runtime="torch · CPU", quant="dynamic_int4")
        self.assertLess(pred_uq_dyn4["weight_bytes"], pred_uq_fp["weight_bytes"])
        self.assertGreater(pred_uq_dyn4["required_bytes"], 0)
        self.assertTrue(pred_uq_dyn4["offload_behavior"])

    def test_local_catalog_inspect_and_api_loading_lightweight(self) -> None:
        st_dir = self.root / "local-qwen"
        st_dir.mkdir()
        (st_dir / "config.json").write_text(json.dumps({
            "model_type": "qwen2",
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "vocab_size": 1000,
        }))
        (st_dir / "README.md").write_text("# Tiny Qwen\n\nMetadata card.")
        _write_safetensors_header(st_dir / "model.safetensors", {
            "model.layers.0.self_attn.q_proj.weight": ("F16", [64, 64]),
        })
        fake_entry = {
            "id": str(st_dir),
            "source": "local-qwen",
            "path": str(st_dir),
            "kind": "model",
            "size_on_disk": 8192,
            "status": "complete",
        }
        with mock.patch("bistro_local.library.inventory", return_value={"items": [fake_entry]}):
            local_res = library_api.api_hub_local({}, {})
        self.assertEqual(len(local_res["items"]), 1)
        row = local_res["items"][0]
        self.assertEqual(row["source"], "local")
        self.assertEqual(row["format"], "safetensors")

        insp = library_api.api_hub_inspect({}, {"id": str(st_dir), "kind": "model"})
        self.assertEqual(insp["source"], "local")
        self.assertIn("Tiny Qwen", insp["readme"])
        self.assertTrue(any(f["name"] == "model.safetensors" for f in insp["files"]))

        loading = library_api.api_loading({}, {"model": str(st_dir)})
        self.assertEqual(loading["quantizations"][0]["group"], "dynamic_cpu")
        self.assertEqual(loading["quantizations"][0]["id"], "dynamic_int4")
        self.assertTrue(any(r.get("fastest_here") for r in loading["runtimes"]))
        self.assertTrue(any(q.get("citation") for q in loading["quantizations"]))
        self.assertFalse(any(m in sys.modules for m in ("torch", "mlx", "transformers", "scipy", "trl")))


if __name__ == "__main__":
    unittest.main()
