"""Shared working state of the interpretability instruments (one per Space, like the engine's single model):
the active SAE, the activation corpus it was measured on, a fitted concept manifold, and a meta-SAE."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class Lab:
    sae: Any = None                    # active SAE (sae.SAE)
    corpus: Any = None                 # sae_ops.Corpus at the SAE's hook
    stats: dict | None = None          # sae_ops.feature_stats on that corpus
    evalr: dict | None = None          # sae_ops.splice_eval results
    calib_note: str = ""
    manifold: dict | None = None       # sae_ops.fit_manifold output
    meta: Any = None                   # meta-SAE trained on the active SAE's decoder rows
    meta_codes: torch.Tensor | None = None
    model_key: str = ""                # engine cache key the corpus/manifold were measured on
    trained: Any = None                # last SAE trained here (also made active)
    trained_dir: str = ""
    compare: dict | None = None        # scope.compare result: {(layer, feature): activation-rate gap} in "lookup"

    def reset_measurements(self):
        self.corpus = self.stats = self.evalr = self.compare = None
        self.calib_note = ""

    def reset_all(self):
        self.reset_measurements()
        self.sae = self.manifold = self.meta = self.meta_codes = None


LAB = Lab()
