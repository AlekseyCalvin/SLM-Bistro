import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bistro_local import layers
from bistro_local.layer_environment import environment
from bistro_local import runtime_updates


class LayersTest(unittest.TestCase):
    def test_postinstall_keeps_relocation_setup_without_unused_bytecode(self):
        import json
        import shutil
        import sys
        from bistro_local.layer_builder import postinstall
        from venvstacks._injected import postinstall as upstream
        with tempfile.TemporaryDirectory() as tmp:
            layer = Path(tmp) / "app-ui"
            metadata = layer / "share/venv/metadata/venvstacks_layer.json"
            metadata.parent.mkdir(parents=True)
            site = layer / "lib/python3.12/site-packages"
            site.mkdir(parents=True)
            (site / "example.py").write_text("VALUE = 1\n")
            metadata.write_text(json.dumps({"base_python": "../cpython-3.12/bin/python", "python": "bin/python",
                "site_dir": "lib/python3.12/site-packages", "pylib_dirs": ["../cpython-3.12/lib/python3.12/site-packages"],
                "dynlib_dirs": [], "py_version": "3.12.12"}))
            script = layer / "postinstall.py"
            shutil.copy2(upstream.__file__, script)
            postinstall(script)
            self.assertTrue((layer / "pyvenv.cfg").is_file())
            self.assertTrue((site / "sitecustomize.py").is_file())
            self.assertFalse(list(layer.rglob("*.pyc")))

    def test_relocated_layer_replaces_inherited_ui_paths_without_writes(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            app = Path(tmp) / "layers/app-native"
            metadata = app / "share/venv/metadata/venvstacks_layer.json"
            metadata.parent.mkdir(parents=True)
            metadata.write_text(json.dumps({"base_python": "../cpython-3.12/bin/python",
                "site_dir": "lib/python3.12/site-packages", "pylib_dirs": ["../framework-compute/lib/python3.12/site-packages"],
                "dynlib_dirs": ["../framework-compute/share/venv/dynlib"]}))
            before = metadata.read_bytes()
            env, layered = environment(app / "bin/python", {"PYTHONPATH": "/old/ui/site-packages", "PYTHONHOME": "/old/runtime"})
            self.assertTrue(layered)
            self.assertNotIn("/old", env["PYTHONPATH"])
            self.assertEqual(env["PYTHONHOME"], str(Path(tmp) / "layers/cpython-3.12"))
            self.assertEqual(metadata.read_bytes(), before)
            self.assertFalse((app / "pyvenv.cfg").exists())

    def test_promotion_rolls_back_when_relocated_worker_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest, staged = Path(tmp) / "_export", Path(tmp) / "_export_next"
            dest.mkdir();staged.mkdir()
            (dest / "version").write_text("previous")
            (staged / "version").write_text("new")
            with patch.object(layers, "_postinstall"), patch.object(layers, "_verify", side_effect=RuntimeError("bad worker")):
                with self.assertRaisesRegex(RuntimeError, "bad worker"):
                    layers._promote(staged, dest)
            self.assertEqual((dest / "version").read_text(), "previous")
            self.assertFalse((Path(tmp) / "_export_previous").exists())

    def test_generated_specs_keep_native_and_ui_dependencies_separate(self):
        import tomlkit
        with tempfile.TemporaryDirectory() as tmp:
            spec = layers.specification(Path(tmp) / "stack.toml", ui=True)
            data = tomlkit.parse(spec.read_text())
            apps = {a["name"]: a for a in data["applications"]}
            self.assertEqual(set(apps), {"native", "ui"})
            self.assertTrue(any(r.startswith("mlx-vlm==0.7.11") for r in apps["native"]["requirements"]))
            self.assertIn("pydantic<=2.12.3", apps["ui"]["requirements"])
            self.assertNotIn("pydantic<=2.12.3", apps["native"]["requirements"])
            for app in apps.values():
                for module in app["support_modules"]:
                    self.assertTrue(Path(module).is_absolute())
                    self.assertTrue(Path(module).exists())

    def test_selected_updates_replace_shared_pins_without_capping_native_pydantic(self):
        import tomlkit
        with tempfile.TemporaryDirectory() as tmp:
            spec = layers.specification(Path(tmp) / "stack.toml", ui=True,
                                        updates={"torch": "2.16.0", "mlx-vlm": "0.8.0"})
            data = tomlkit.parse(spec.read_text())
            self.assertIn("torch==2.16.0", data["frameworks"][0]["requirements"])
            native, ui = data["applications"]
            self.assertIn("mlx-vlm==0.8.0", native["requirements"])
            self.assertFalse(any("mlx-vlm==0.8.0" in req for req in ui["requirements"]))
            self.assertNotIn("pydantic<=2.12.3", native["requirements"])

    def test_activation_failure_leaves_previous_selection_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            selection = Path(tmp) / "runtime-selection.json"
            selection.write_text('{"root":"previous"}')
            with patch.object(runtime_updates, "selection_file", return_value=selection), \
                 patch.object(layers, "_verify", side_effect=RuntimeError("worker failed")):
                with self.assertRaisesRegex(RuntimeError, "worker failed"):
                    runtime_updates._activate(Path(tmp) / "replacement")
            self.assertEqual(selection.read_text(), '{"root":"previous"}')

    def test_update_failure_never_activates_signed_or_partial_layers(self):
        import os
        with tempfile.TemporaryDirectory() as tmp:
            current = Path(tmp) / "signed/layers"
            current.mkdir(parents=True)
            (current / "immutable").write_text("same")
            work = Path(tmp) / "updates"
            def builder(folder):
                yield "builder ready"
                return Path("/dedicated/builder/bin/python")
            def failed(*args):
                yield "resolver failed"
                raise RuntimeError("incompatible")
            with patch.dict(os.environ, {"BISTRO_LAYER_ROOT": str(current)}), \
                 patch.object(runtime_updates, "selected", return_value=None), \
                 patch.object(runtime_updates, "_versions", return_value={}), \
                 patch.object(runtime_updates, "_builder", side_effect=builder), \
                 patch.object(runtime_updates, "_source", return_value=Path(tmp)), \
                 patch.object(runtime_updates, "_run", side_effect=failed), \
                 patch.object(runtime_updates, "_activate") as activate:
                with self.assertRaisesRegex(RuntimeError, "incompatible"):
                    list(runtime_updates.update(["torch"], work=str(work)))
                activate.assert_not_called()
            self.assertEqual((current / "immutable").read_text(), "same")
            self.assertFalse(runtime_updates.LOCK.locked())

    def test_pending_update_cannot_overwrite_the_still_running_stack(self):
        import os
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"BISTRO_LAYER_ROOT": str(Path(tmp) / "running")}), \
                 patch.object(runtime_updates, "selected", return_value=Path(tmp) / "pending"), \
                 patch.object(runtime_updates, "_builder") as builder:
                with self.assertRaisesRegex(ValueError, "Restart App"):
                    list(runtime_updates.update(["torch"]))
                builder.assert_not_called()
            self.assertFalse(runtime_updates.LOCK.locked())


if __name__ == "__main__":
    unittest.main()
