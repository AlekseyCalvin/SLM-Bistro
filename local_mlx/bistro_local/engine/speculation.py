"""Prompt and runtime gates for the existing draft-and-verify loop.

The repeated n-gram score and accepted-tokens-per-step gate follow mlx-serve's
pld_index.zig and pld.zig. Defaults are conservative for small Mac checkpoints.
"""
from __future__ import annotations

from pathlib import Path
import threading

_LOCAL_BLOCK_LOCK = threading.RLock()


def _local_drafter_dir(repo) -> tuple[Path | None, str]:
    raw = str(repo)
    base, _, variant = raw.partition("::")
    if not base:
        return None, variant
    root = Path(base).expanduser()
    return (root if root.is_absolute() and root.is_dir() else None), variant


def install_local_block_drafter() -> None:
    """Let `bistro.speculative.BlockDrafter` read local drafter folders through the same constructor."""
    from bistro import speculative

    orig_init = speculative.BlockDrafter.__init__
    if getattr(orig_init, "_bistro_local_dirs", False):
        return

    def _init_with_local_folders(self, repo, target, token=None):
        root, variant = _local_drafter_dir(repo)
        if root is None:
            return orig_init(self, str(repo), target, token=token)
        import huggingface_hub

        passed_repo = str(root) + (f"::{variant}" if variant else "")
        with _LOCAL_BLOCK_LOCK:
            orig_list = huggingface_hub.list_repo_files
            orig_dl = huggingface_hub.hf_hub_download

            def local_list_repo_files(repo_id, *args, **kwargs):
                if str(repo_id) == str(root):
                    return sorted(
                        p.relative_to(root).as_posix()
                        for p in root.rglob("*")
                        if p.is_file() and not any(part.startswith(".") for part in p.relative_to(root).parts)
                    )
                return orig_list(repo_id, *args, **kwargs)

            def local_hf_hub_download(repo_id, filename, *args, **kwargs):
                if str(repo_id) == str(root):
                    candidate = root / filename
                    if not candidate.is_file():
                        raise FileNotFoundError(f"Missing `{filename}` in local drafter folder `{root}`")
                    return str(candidate)
                return orig_dl(repo_id, filename, *args, **kwargs)

            huggingface_hub.list_repo_files = local_list_repo_files
            huggingface_hub.hf_hub_download = local_hf_hub_download
            try:
                return orig_init(self, passed_repo, target, token=token)
            finally:
                huggingface_hub.list_repo_files = orig_list
                huggingface_hub.hf_hub_download = orig_dl

    _init_with_local_folders._bistro_local_dirs = True
    speculative.BlockDrafter.__init__ = _init_with_local_folders


def repetition_score(tokens, width=3):
    window = tokens[-2048:]
    grams = [tuple(window[i:i + width]) for i in range(len(window) - width + 1)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.


class LookupGate:
    def __init__(self, prompt, lookup, force_off=False):
        self.lookup = lookup
        self.enabled = (not force_off) and repetition_score(prompt) >= .02
        self.steps = self.accepted = self.cooldown = 0

    def __call__(self, history, last, count):
        if not self.enabled:
            self.cooldown += 1
            if self.cooldown < 32:
                return []
            self.cooldown = 0
            self.enabled = repetition_score(history[-128:]) >= .05
            if not self.enabled:
                return []
        return self.lookup(history, count)

    def feedback(self, proposed, accepted):
        if not self.enabled:
            return
        self.steps += 1
        self.accepted += accepted
        if self.steps == 16:
            self.enabled = self.accepted >= 4
            self.steps = self.accepted = 0


def prepare_torch(bundle, spec, why):
    """Load an optional drafter as part of loading the target, never on a chat turn."""
    mode = spec["mode"]
    if mode in ("off", "prompt lookup"):
        return
    if not getattr(bundle, "runtime", "").startswith("torch · "):
        why["speculative"] = "Draft and self-speculative Torch modes require a Torch runtime."
        spec["mode"] = "off"
        return
    if mode.startswith("self"):
        return
    source = spec.get("repo", "")
    if not source:
        why["speculative"] = "Choose a draft checkpoint first."
        spec["mode"] = "off"
        return
    install_local_block_drafter()
    import torch
    from bistro import speculative
    from .. import library

    lease = None
    try:
        if "::" not in source and not Path(source).expanduser().is_dir():
            lease = library.Lease(source)
            source = str(lease.prepare())
        if mode == "draft model":
            p = next((x for x in bundle.model.parameters() if x.is_floating_point()), None)
            dtype = p.dtype if p is not None else torch.float32
            device = p.device if p is not None else torch.device("cpu")
            draft_dtype = dtype if (device.type != "cpu" or dtype != torch.float16) else torch.float32
            try:
                bundle._engine_draft, tok = speculative._load_draft(
                    source, None, draft_dtype, speculative._target_scheme(bundle.model), device=device)
            finally:
                speculative._DRAFTS.clear()
            bundle._engine_draft_tokenizer = tok
        elif spec.get("auto"):
            # Auto loads a trained block drafter lazily on its first turn: the first chat on the n-gram
            # rung never waits for the block checkpoint's weights.
            spec["repo"] = source
        else:
            bundle._engine_block = speculative.BlockDrafter(source, bundle.model, None)
        if lease is not None:
            lease.success()
    except Exception as exc:
        if lease is not None:
            lease.fail()
        spec["mode"] = "off"
        why["speculative"] = f"The draft checkpoint could not be loaded: {type(exc).__name__}: {exc}"


def torch_draft(bundle, spec, kwargs):
    """Attach the requested Torch proposal route to a generation call."""
    from bistro import speculative

    mode = spec["mode"]
    if mode in ("block drafter", speculative.BLOCK_MODE):
        block = getattr(bundle, "_engine_block", None)
        if block is None and spec.get("repo"):
            source = str(spec["repo"])
            if "::" not in source and not Path(source).expanduser().is_dir():
                from .. import library
                lease = library.Lease(source)
                source = str(lease.prepare())
                try:
                    block = speculative.BlockDrafter(source, bundle.model, None)
                finally:
                    lease.success()
            else:
                block = speculative.BlockDrafter(source, bundle.model, None)
            bundle._engine_block = block
        return block
    if mode == "draft model":
        assistant, tok = getattr(bundle, "_engine_draft", None), getattr(bundle, "_engine_draft_tokenizer", None)
        if assistant is None:
            return None
        if not speculative._same_vocab(bundle.tokenizer, tok):
            kwargs.update(tokenizer=bundle.tokenizer, assistant_tokenizer=tok)
    else:
        model, ids = bundle.model, kwargs["input_ids"]
        fraction = min(.9, max(.05, float(spec.get("skip") or .5)))
        layers = speculative.pick_skip(model, ids, fraction, mode)
        assistant = speculative.skip_view(model, set(layers), speculative.block_kinds(model, ids))
    kwargs["assistant_model"] = assistant
    if getattr(assistant, "generation_config", None) is not None:
        assistant.generation_config.num_assistant_tokens = spec["tokens"]
        assistant.generation_config.num_assistant_tokens_schedule = "constant"
    return None
