import importlib.util
import os
from pathlib import Path
import platform
import tempfile
import unittest


def compressor():
    path = Path(__file__).resolve().parents[1] / "packaging/compress_runtime.py"
    spec = importlib.util.spec_from_file_location("bistro_compress_runtime", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(platform.system() == "Darwin", "macOS filesystem compression")
class FootprintTest(unittest.TestCase):
    def test_compression_preserves_bytes_permissions_and_external_hardlinks(self):
        tool = compressor()
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "venv"
            root.mkdir()
            (root / "pyvenv.cfg").write_text("include-system-site-packages = false\n")
            outside = base / "outside"
            outside.mkdir()
            original = outside / "library"
            content = bytes(range(256)) * 1024
            original.write_bytes(content)
            original.chmod(0o755)
            target = root / "library"
            os.link(original, target)
            (root / "outside-link").symlink_to(outside, target_is_directory=True)
            inode = original.stat().st_ino
            dry = tool.compress(root)
            self.assertEqual(dry["changed"], 0)
            self.assertEqual(target.stat().st_ino, inode)
            result = tool.compress(root, apply=True)
            self.assertGreater(result["saved_bytes"], 0)
            self.assertEqual(target.read_bytes(), content)
            self.assertEqual(target.stat().st_mode & 0o777, 0o755)
            self.assertEqual(original.read_bytes(), content)
            self.assertEqual(original.stat().st_ino, inode)
            self.assertNotEqual(target.stat().st_ino, inode)
            self.assertFalse(original.stat().st_flags & 32)
            self.assertTrue((root / "outside-link").is_symlink())
            self.assertFalse(list(root.glob(".bistro-compress-*")))

    def test_environment_guard_rejects_non_venv_before_changes(self):
        tool = compressor()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root / "keep"
            p.write_bytes(b"q" * 50000)
            with self.assertRaisesRegex(ValueError, "pyvenv.cfg"):
                tool.compress(root, apply=True)
            self.assertEqual(p.read_bytes(), b"q" * 50000)
            self.assertFalse(p.stat().st_flags & 32)


if __name__ == "__main__":
    unittest.main()
