"""llama.cpp speculative flags and the GGUF resolution rung (no model, no server start)."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

_ROOT = Path(tempfile.gettempdir()) / "bistro_test_spec_flags"
os.environ.setdefault("BISTRO_LOCAL_ROOT", str(_ROOT / "root"))
os.environ.setdefault("BISTRO_SETTINGS_DIR", str(_ROOT / "settings"))
os.environ.setdefault("BISTRO_WORK_DIR", str(_ROOT / "work"))

GGUF = str(_ROOT / "tiny.gguf")


class Flags(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _ROOT.mkdir(parents=True, exist_ok=True)
        Path(GGUF).write_bytes(b"GGUF" + b"\0" * 4096)   # only its size is read here

    def setUp(self):
        import json
        from bistro_local import llama_local as LL, paths

        self.LL = LL
        LL.KV_OPTIONS.clear()
        LL.GPU["layers"] = -1
        LL.LORAS.clear()
        # the app installs its own llama.cpp under the real settings folder; pin the newest build for this read-only test
        newest = Path.home() / ".bistro_local" / "llamacpp" / "b12064" / "llama-b12064" / "llama-server"
        if newest.is_file():
            paths.SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
            paths.SETTINGS_FILE.write_text(json.dumps({"llamacpp_bin": str(newest)}))
        self.server = LL.LocalLlamaServer()

    def _args(self):
        bins = {"llama-server": self.server_path}
        return self.server.args(bins, GGUF, "none", 1.0, "", 4, None)

    @property
    def server_path(self):
        return self.LL.choose()["server"]

    def test_the_installed_build_reports_its_spec_modes(self):
        flags = self.LL.info(self.server_path)["flags"]
        self.assertTrue(flags.get("ngram"), "the newest llama-server supports n-gram speculation")
        self.assertTrue(flags.get("mtp"));
        self.assertTrue(flags.get("draft_p_min"))

    def test_ngram_flags_are_emitted(self):
        self.LL.KV_OPTIONS.update(k="f16", v="f16", ngram="ngram-simple", spec_tokens=4, mtp=0)
        args = self._args()
        self.assertIn("--spec-type", args)
        self.assertEqual(args[args.index("--spec-type") + 1], "ngram-simple")
        # the build's defaults measured 3.1x; overriding the draft length disabled drafting
        self.assertNotIn("--spec-ngram-simple-size-m", args)
        self.assertNotIn("--spec-draft-p-min", args)
        self.assertEqual(self.server.specular, "n-gram")

    def test_mtp_flags_are_emitted_with_the_current_spelling(self):
        self.LL.KV_OPTIONS.update(k="f16", v="f16", ngram="", spec_tokens=0, mtp=3)
        args = self._args()
        self.assertEqual(args[args.index("--spec-type") + 1], "draft-mtp")
        self.assertIn("--spec-draft-n-max", args)
        self.assertNotIn("--draft-max", args)
        self.assertEqual(self.server.specular, "MTP k≤3")

    def test_a_build_without_spec_flags_adds_none(self):
        self.LL.KV_OPTIONS.update(k="f16", v="f16", ngram="", spec_tokens=0, mtp=0)
        args = self._args()
        self.assertNotIn("--spec-type", args)
        self.assertEqual(self.server.specular, "")


class ResolveGGUF(unittest.TestCase):
    def setUp(self):
        from bistro_local.engine import execution, spec_auto
        from bistro_local.engine.rpc import LoadSpec
        from bistro_local import llama_local as LL

        self.execution, self.spec_auto = execution, spec_auto
        self.spec = LoadSpec(repo=GGUF, backend="llama.cpp", speculative={"mode": "auto"})
        self.LL = LL
        self.fake = {"server": "/tmp/llama-server", "build": 12064,
                     "flags": {"ngram": True, "mtp": True, "spec_n_max": True, "draft_p_min": True,
                               "fit": False, "ngl": True, "fa_value": True, "jinja": True}}
        self.orig_choose, self.orig_facts = LL.choose, execution._spec_facts
        LL.choose = lambda: self.fake
        execution._spec_facts = lambda request: {"mtp": False, "family": "qwen2", "vocab": 151936}

    def tearDown(self):
        self.LL.choose, self.execution._spec_facts = self.orig_choose, self.orig_facts

    def test_auto_uses_ngram_when_the_checkpoint_has_no_mtp(self):
        _kv, spec, why = self.execution.configure(self.spec, "llama.cpp")
        self.assertEqual(spec["mode"], "prompt lookup")
        self.assertEqual(spec["rung"], "lookup")
        self.assertTrue(spec["auto"])
        self.assertEqual(self.LL.KV_OPTIONS["ngram"], "ngram-simple")
        self.assertEqual(why, {})

    def test_auto_uses_mtp_when_the_checkpoint_declares_it(self):
        self.execution._spec_facts = lambda request: {"mtp": True}
        _kv, spec, why = self.execution.configure(self.spec, "llama.cpp")
        self.assertEqual(spec["mode"], "mtp")
        self.assertEqual(self.LL.KV_OPTIONS["mtp"], 4)
        self.assertEqual(self.LL.KV_OPTIONS["ngram"], "")

    def test_a_pinned_prompt_lookup_is_refused_without_ngram_support(self):
        self.fake["flags"] = dict(self.fake["flags"], ngram=False)
        spec = self.spec
        spec.speculative = {"mode": "prompt lookup"}
        _kv, out, why = self.execution.configure(spec, "llama.cpp")
        self.assertEqual(out["mode"], "off")
        self.assertIn("n-gram", why["speculative"])


if __name__ == "__main__":
    unittest.main()
