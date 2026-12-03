"""Which torch quantizers the setup deck offers on each backend.

The gates follow what was measured on this Mac on 2026-11-30 (SmolLM2-135M through the app's loader on MPS):
NF4 moves to the GPU whole, HQQ quantizes after the move, LLM.int8 keeps state on the CPU, torchao int8
answers end-of-text at once on MPS, and torchao int4 needs the mslk kernels.
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

_tmp = tempfile.mkdtemp(prefix="bistro-quant-offers-", dir="/private/tmp")
for _name in ("BISTRO_SETTINGS_DIR", "BISTRO_LOCAL_ROOT", "BISTRO_WORK_DIR"):
    os.environ.setdefault(_name, str(Path(_tmp) / _name.lower()))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bistro_local import quant_formats as Q  # noqa: E402

ALL = dict(quanto=True, hqq=True, torchao=True, torchao_int4=False, bnb=True,
           bnb_backends=("cpu", "cuda", "default", "mps"))


def offered(caps: dict, backend: str) -> set[str]:
    return {value for value, *_ in Q._torch_extra(caps, backend)}


class QuantOffers(unittest.TestCase):
    def test_mps_offers_what_runs_on_the_gpu(self):
        got = offered(ALL, "torch-mps")
        self.assertIn("bitsandbytes_nf4", got)
        self.assertTrue({"hqq_int4", "hqq_int8"} <= got)
        self.assertNotIn("bitsandbytes_int8", got)
        self.assertIn("torchao_int8", got)        # quantized after the move, in bfloat16
        self.assertNotIn("torchao_int4", got)     # needs mslk, which has no macOS build

    def test_cpu_offers_int8_paths(self):
        got = offered(ALL, "torch-cpu")
        self.assertTrue({"bitsandbytes_nf4", "bitsandbytes_int8", "torchao_int8", "hqq_int4", "hqq_int8"} <= got)
        self.assertNotIn("torchao_int4", got)

    def test_torchao_int4_needs_mslk(self):
        self.assertIn("torchao_int4", offered(dict(ALL, torchao_int4=True), "torch-cpu"))

    def test_missing_packages_offer_nothing(self):
        none = dict(quanto=False, hqq=False, torchao=False, torchao_int4=False, bnb=False, bnb_backends=())
        self.assertEqual(offered(none, "torch-mps"), set())

    def test_installed_bitsandbytes_reports_devices_not_modules(self):
        Q.capabilities.cache_clear()
        caps = Q.capabilities()
        if not caps["bnb"]:
            self.skipTest("bitsandbytes is not installed")
        self.assertFalse({"__init__", "utils"} & set(caps["bnb_backends"]))
        self.assertTrue({"cpu", "mps", "cuda"} & set(caps["bnb_backends"]))


if __name__ == "__main__":
    unittest.main()
