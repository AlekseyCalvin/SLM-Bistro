import importlib.util
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


def overlay_module():
    path = Path(__file__).resolve().parents[1] / "packaging/native_overlay.py"
    spec = importlib.util.spec_from_file_location("bistro_native_overlay", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class NativeOverlayTests(unittest.TestCase):
    def test_overlay_plan_shares_compute_and_rejects_duplicate_framework(self):
        tool = overlay_module()
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "shared"
            base.mkdir()
            (base / "pyvenv.cfg").write_text("include-system-site-packages = false\n")
            (base / "lib/python3.12/site-packages").mkdir(parents=True)
            summary = Path(tmp) / "packages.txt"
            summary.write_text("torch==2.15.0\nmlx-vlm==0.7.11\npydantic==2.14.2\n")
            distributions = [SimpleNamespace(metadata={"Name": k}, version=v)
                             for k, v in {"torch": "2.15.0", "mlx-vlm": "0.5.0", "pydantic": "2.12.3"}.items()]
            with patch.object(tool.md, "distributions", return_value=distributions):
                site, needed, differences = tool.plan(base, summary)
                self.assertEqual(differences, {"mlx-vlm": "0.7.11", "pydantic": "2.14.2"})
                self.assertTrue(site.is_dir())
                summary.write_text("torch==2.16.0\nmlx-vlm==0.7.11\n")
                with self.assertRaisesRegex(ValueError, "shared compute"):
                    tool.plan(base, summary)
            self.assertEqual((base / "pyvenv.cfg").read_text(), "include-system-site-packages = false\n")

    def test_native_selection_uses_only_ready_overlay_and_preserves_explicit_pin(self):
        from bistro_local import native
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            overlay = root / ".native"
            (overlay / "bin").mkdir(parents=True)
            python = overlay / "bin/python"
            python.touch()
            env = {k: v for k, v in os.environ.items() if k not in ("BISTRO_NATIVE_PYTHON", "BISTRO_LAYER_ROOT")}
            with patch.dict(os.environ, env, clear=True), patch.object(native.paths, "settings", return_value={}), \
                 patch.object(native, "__file__", str(root / "bistro_local/native.py")):
                self.assertNotEqual(native.python(), str(python))
                (overlay / ".bistro-native-ready.json").write_text("{}")
                self.assertEqual(Path(native.python()).resolve(), python.resolve())
                pinned = root / "pinned-python"
                pinned.touch()
                with patch.dict(os.environ, {"BISTRO_NATIVE_PYTHON": str(pinned)}):
                    self.assertEqual(native.python(), str(pinned))


if __name__ == "__main__":
    unittest.main()
