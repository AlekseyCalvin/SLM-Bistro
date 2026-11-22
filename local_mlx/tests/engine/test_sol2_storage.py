"""Library movement preserves data and considers each root's reserve."""

from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import patch

from bistro_local import library, paths, statefiles
from bistro_local.engine import storage


def exhaust(iterator):
    events = []
    while True:
        try:
            events.append(next(iterator))
        except StopIteration as exc:
            return events, exc.value


@dataclass
class Context:
    cancelled: Event


class StorageTests(TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        base = Path(self.temp.name).resolve()
        self.first, self.second = base / "one", base / "two"
        self.first.mkdir()
        self.second.mkdir()
        self.config = base / "config"
        self.config.mkdir()
        statefiles.write(self.config / "settings.json", dict(keep_free_gb=0))
        for attr, value in dict(SETTINGS_DIR=self.config, SETTINGS_FILE=self.config / "settings.json",
                                ROOT=self.first, INTERNAL_ROOT=self.first,
                                library_roots=lambda: [self.first, self.second]).items():
            patcher = patch.object(paths, attr, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def model(self):
        src = self.first / "models" / "fixture" / "model"
        src.mkdir(parents=True)
        (src / "config.json").write_text(json.dumps({"model_type": "llama"}))
        (src / "model.bin").write_bytes(b"contents")
        (src / ".extra").write_bytes(b"hidden")
        (src / "empty_directory").mkdir()
        return src

    def test_fastest_root_and_reserve(self):
        with patch.object(storage, "_rate", side_effect=lambda root, _: dict(read_bytes_per_s=10 if root == self.first else 20)):
            self.assertEqual(storage.choose_root({"config": 80}, "work"), self.second)
            with patch.object(paths, "check_space", side_effect=lambda root, _: "below reserve" if root.is_relative_to(self.second) else ""):
                self.assertEqual(storage.choose_root({"config": 80}, "work"), self.first)

    def test_move_verifies_and_finds_new_root(self):
        src = self.model()
        events, receipt = exhaust(library.move_model(str(src), str(self.second)))
        dest = self.second / "models/fixture/model"
        self.assertTrue(receipt["moved"])
        self.assertFalse(src.exists())
        self.assertEqual(library.locate("fixture/model"), dest)
        self.assertEqual((dest / ".extra").read_bytes(), b"hidden")
        self.assertEqual((dest / "model.bin").read_bytes(), b"contents")
        self.assertTrue((dest / "empty_directory").is_dir())
        self.assertEqual(events[-1]["completed"], events[-1]["total"])

    def test_cancelled_move_leaves_source(self):
        src = self.model()
        event = Event()
        event.set()
        _, outcome = exhaust(library.move_model(str(src), str(self.second), ctx=Context(event)))
        self.assertTrue(outcome["cancelled"])
        self.assertTrue(src.is_dir())
        self.assertFalse((self.second / "models/fixture/model").exists())
        self.assertFalse(any(self.second.rglob(".bistro-moving-*")))

    def test_destination_collision_retains_source(self):
        src = self.model()
        existing = self.second / "models/fixture/model"
        existing.mkdir(parents=True)
        (existing / "model.bin").write_bytes(b"existing")
        with self.assertRaisesRegex(ValueError, "already exists"):
            exhaust(library.move_model(str(src), str(self.second)))
        self.assertEqual((src / "model.bin").read_bytes(), b"contents")
        self.assertEqual((existing / "model.bin").read_bytes(), b"existing")

    def test_moves_saved_precision_without_replacing_source_repo(self):
        import numpy as np
        from safetensors.numpy import save_file
        from bistro_local import quant_store

        base = self.model()
        quantized = self.first / "quantized" / "fixture-q4"
        quantized.mkdir(parents=True)
        statefiles.write(quantized / "config.json", dict(model_type="llama"))
        save_file({"model.layer.weight": np.zeros((1, 32), np.float16)}, quantized / "model.safetensors")
        quant_store.record("fixture/model", "mlx q4", quantized)
        _, receipt = exhaust(library.move_model(str(quantized), str(self.second)))
        self.assertTrue(receipt["moved"])
        self.assertEqual(library.locate("fixture/model"), base)
        self.assertEqual(quant_store.find("fixture/model", "mlx q4"), Path(receipt["path"]))
        self.assertIn("mlx q4", quant_store.saved_copies("fixture/model"))
