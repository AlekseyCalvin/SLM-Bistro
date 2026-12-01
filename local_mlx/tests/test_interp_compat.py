import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from bistro.interp import sae_hub
from bistro.interp.sae import SAE, SAEConfig
from bistro_local import interp_compat


class FakeTok:
    def decode(self, ids):
        return "tok"


class FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.zeros(1)
        self.device = torch.device("cpu")


class FeatureEffectTests(unittest.TestCase):
    def test_decoder_direction_moves_to_the_unembedding_device(self):
        if not torch.backends.mps.is_available():
            self.skipTest("MPS is not available")
        sae = SAE(SAEConfig(d_in=8, d_sae=16, architecture="relu"))
        model = FakeModel()
        W_U = torch.eye(8, device="mps")
        with patch("bistro.interp.sae_ops.unembed_matrix", return_value=W_U):
            pos, neg = interp_compat._logit_effects(model, FakeTok(), sae, 0, k=3)
        self.assertEqual(len(pos), 3)
        self.assertEqual(len(neg), 3)


class LocalSaeFolderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        sae = SAE(SAEConfig(d_in=8, d_sae=16, architecture="relu", hook_site="resid_post", hook_layer=3))
        with torch.no_grad():
            sae.W_enc.normal_(); sae.W_dec.normal_(); sae.b_enc.fill_(0.1)
        sae.save(str(self.dir))

    def tearDown(self):
        self.tmp.cleanup()

    def test_one_sae_folder_accepts_the_presets_stale_id(self):
        with self.assertRaises(FileNotFoundError):
            sae_hub.load_sae(str(self.dir), "blocks.6.hook_resid_pre")
        interp_compat.install()
        loaded = sae_hub.load_sae(str(self.dir), "blocks.6.hook_resid_pre")
        self.assertEqual((loaded.cfg.d_in, loaded.cfg.d_sae), (8, 16))

    def test_two_sae_folder_still_needs_a_real_id(self):
        second = self.dir / "second"
        second.mkdir()
        sae = SAE(SAEConfig(d_in=8, d_sae=16, architecture="relu"))
        sae.save(str(second))
        interp_compat.install()
        with self.assertRaises(FileNotFoundError):
            sae_hub.load_sae(str(self.dir), "does-not-exist")


if __name__ == "__main__":
    unittest.main()
