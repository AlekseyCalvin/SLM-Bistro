"""Local interpretability fixes that the Space does not need.

The Space has no local SAE folders, and its analysis runs on the CPU. On this Mac:

1. The SAE tab's own trainer writes a SAELens folder and keeps a preset id in the dropdown when the person types that
   folder's path. `resolve_sae()` then fails with "No SAE weights for `blocks.6.hook_resid_pre`" even though the
   folder holds exactly one SAE. A single-entry folder resolves to its entry; a multi-entry repo still needs an
   unambiguous id, so a typo cannot silently open the wrong dictionary.
2. The model may be on MPS while the SAE and corpus stay on the CPU. `ops.logit_effects` multiplies the unembedding
   by a decoder direction without aligning their devices; the feature card then raises
   "Expected out tensor to have device mps:0, but got cpu instead". The local copy moves the direction to the
   unembedding's device and returns readings on the CPU, leaving the SAE and corpus where their statistics live.
"""
from __future__ import annotations

_installed = False


def _logit_effects(model, tok, sae, feat: int, k: int = 10):
    from bistro.interp.sae_ops import _down_proj, _tok_str, unembed_matrix

    W_U = unembed_matrix(model)
    if W_U is None:
        return [], []
    device = W_U.device
    d = sae.W_dec[feat].detach().float()
    if d.shape[0] != W_U.shape[1]:
        down = _down_proj(model, sae.cfg.hook_layer) if sae.cfg.hook_site == "mlp_post" else None
        if down is None or down.weight.shape[1] != d.shape[0]:
            return [], []
        d = (down.weight.detach().float().to(d.device) @ d.to(down.weight.device)).to(device)
    else:
        d = d.to(device)
    eff = (W_U.detach().float() @ d).float().cpu()
    top, bot = eff.topk(int(k)), (-eff).topk(int(k))
    return ([(_tok_str(tok, i), float(v)) for v, i in zip(top.values, top.indices)],
            [(_tok_str(tok, i), -float(v)) for v, i in zip(bot.values, bot.indices)])


def install() -> None:
    global _installed
    if _installed:
        return
    from bistro.interp import sae_hub as H
    from bistro.interp import sae_ops as ops

    original = H._match_id
    if not getattr(original, "_bistro_local", False):
        def match_id(sae_id: str, ids: list[str]) -> str:
            try:
                found = original(sae_id, ids)
            except FileNotFoundError:
                if len(ids) == 1:
                    return ids[0]
                raise
            # `_match_id` returns the typed id unchanged when nothing matched, so the failure appears later in
            # `_pick_files`. A folder with exactly one SAE has no ambiguity to protect against.
            if found not in ids and len(ids) == 1:
                return ids[0]
            return found

        match_id._bistro_local = True  # type: ignore[attr-defined]
        H._match_id = match_id

    if not getattr(ops.logit_effects, "_bistro_local", False):
        _logit_effects._bistro_local = True  # type: ignore[attr-defined]
        ops.logit_effects = _logit_effects

    import sys
    tab = sys.modules.get("bistro.ui.sae_tab")
    if tab is not None:   # the app's execution worker imports it before this hook; a headless test need not
        original_atlas = tab._atlas_payload
        if not getattr(original_atlas, "_bistro_local", False):
            def atlas(src, n, knn, k):
                if src == "co-activation" and getattr(tab.LAB, "stats", None) is None:
                    raise ValueError("Collect activations first: a co-activation atlas reads the corpus.")
                return original_atlas(src, n, knn, k)

            atlas._bistro_local = True  # type: ignore[attr-defined]
            tab._atlas_payload = atlas
    _installed = True
