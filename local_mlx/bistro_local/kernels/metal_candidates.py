"""Measured Torch MPS candidates for the engine's already-loaded text model."""
from __future__ import annotations

import os
import time
from importlib import metadata
from pathlib import Path

from ..kernel_chooser import Candidate, Case, ModelKey, Replay, activate, choose, exact_forward
from ..perf import machine, workload
from ..perf.measurement import Measurement

_QWEN_GATED = {
    ("transformers.models.qwen3_5.modeling_qwen3_5", "Qwen3_5RMSNormGated"),
    ("transformers.models.qwen3_5_moe.modeling_qwen3_5_moe", "Qwen3_5MoeRMSNormGated"),
}
_PROMPTS = (
    "Give one example of how a translator can preserve rhythm across languages.",
    ("A poem can be considered at several levels: the sounds of its words, the succession of images, "
     "the syntax of its sentences, and the recurring rhythmic patterns of its lines. " * 24)
    + "Explain how these levels can interact in a literary translation.",
)
_NEW_TOKENS = 16
_HUB_REPO = "tarekziade/gated-rms-norm-metal"
_HUB_REV = "5bfd2a00cdce60f5c9492b85176ac2002928ef52"


def _version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return ""


def _versions():
    return {name: _version(name) for name in ("torch", "transformers", "helion")}


def evaluation_candidate(model, choice):
    """Resolve a locally admitted version against the evaluation worker's runtime."""
    from . import gdn_decode

    if choice.get("runtime_versions") != _versions():
        return [], None
    if choice["winner"] == gdn_decode.ID:
        decode = gdn_decode.build(model, _version("kernels"), fetch=False)
        return ([decode.candidate()], decode) if decode else ([], None)
    return _candidates(_gated_layers(model)), None


def gated_reference(x, gate, scale, epsilon):
    """The Transformers Qwen3.5 norm-before-SiLU op, including the cast before weight."""
    import torch
    from torch.nn import functional as F

    values = x.float()
    normal = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + epsilon)
    return (F.silu(gate.float()) * (normal.to(x.dtype) * scale)).to(x.dtype)


def _gated_layers(model):
    import torch

    layers = []
    for parent in model.modules():
        layer = getattr(parent, "norm", None)
        heads = getattr(parent, "num_v_heads", 0)
        if (heads and (type(layer).__module__, type(layer).__name__) in _QWEN_GATED
                and layer.activation == "silu" and layer.weight.shape == (128,)
                and layer.weight.device.type == "mps" and layer.weight.dtype == torch.float16
                and "forward" not in vars(layer)):
            layers.append((layer, heads))
    return layers


def _installer(layers, operation, *, fallback):
    """Patch the leaf forward only, preserving __call__, hooks and arguments."""
    import torch

    def install(model):
        def wrap(layer, decode_rows, original):
            failed = False

            def forward(hidden_states, gate=None):
                nonlocal failed
                x = hidden_states
                if (gate is None or failed or exact_forward(model) or layer.training or torch.is_grad_enabled()
                        or x.device != layer.weight.device
                        or x.dtype != layer.weight.dtype or gate.dtype != x.dtype or gate.device != x.device
                        or x.shape != gate.shape or x.shape[-1] != 128 or x.numel() != decode_rows * 128):
                    return original(x, gate)
                try:
                    return operation(x.reshape(-1, 128), gate.reshape(-1, 128), layer.weight,
                                     float(layer.variance_epsilon)).reshape_as(x)
                except (RuntimeError, TypeError, NotImplementedError):
                    if not fallback:
                        raise
                    failed = True
                    return original(x, gate)

            return forward

        for layer, decode_rows in layers:
            layer.forward = wrap(layer, decode_rows, layer.forward)

        def undo():
            for layer, _ in layers:
                vars(layer).pop("forward", None)

        return undo

    return install


def _load_hub_norm(snapshot):
    from types import SimpleNamespace
    from kernels import get_local_kernel

    hub = get_local_kernel(Path(snapshot), backend="metal")

    def norm(x, gate, weight, epsilon):
        module = SimpleNamespace(weight=weight, variance_epsilon=epsilon, activation="silu")
        return hub.gated_rms_norm(module, x, gate)

    return norm


def _load_helion_norm():
    from .helion_metal import gated_rms_norm

    return gated_rms_norm


def _probe_norm(kind, rows, snapshot=None):
    import torch
    from ..tuner import STANDARD, admit, compare_outputs

    if not torch.backends.mps.is_available():
        return {"ok": False, "reason": "No MPS device in candidate probe"}
    operation = _load_hub_norm(snapshot) if kind == "hub" else _load_helion_norm()
    torch.manual_seed(316)
    with torch.inference_mode():
        for count in rows:
            x, gate = torch.randn(2, count, 128, device="mps", dtype=torch.float16).unbind()
            weight = torch.ones(128, device="mps", dtype=x.dtype)
            expected = gated_reference(x, gate, weight, 1e-6)
            output = operation(x, gate, weight, 1e-6)
            torch.mps.synchronize()
            ok, detail = admit(compare_outputs(expected, output), STANDARD)
            if not ok:
                return {"ok": False, "reason": f"Decode fixture with {count} rows: {detail}"}
    return {"ok": True, "reason": "Isolated gated RMSNorm replay passed"}


def _candidates(layers):
    import torch
    from .probe import isolated, package_site

    def candidate(id, label, version, fn, preflight=None):
        return Candidate(id, label, version, _installer(layers, fn, fallback=False), hook_safe=True,
                         deploy=_installer(layers, fn, fallback=True), targets=("passes", "launches"),
                         expected_reduction=.5, preflight=preflight)

    def lazy(load):
        function = None

        def apply(*args):
            nonlocal function
            if function is None:
                function = load()
            return function(*args)

        return apply

    if not layers:
        return []
    rows = sorted({count for _, count in layers})
    compiled = torch.compile(gated_reference, dynamic=False)
    arms = [candidate("torch-gated-rms", "Torch compiled gated RMSNorm", f"2:{torch.__version__}", compiled)]
    helion = _version("helion")
    if helion:
        version = "3:" + helion
        arms.append(candidate("helion-gated-rms", "Helion gated RMSNorm", version, lazy(_load_helion_norm),
                              lambda: isolated("helion-gated-rms", __name__, "_probe_norm",
                                               {"kind": "helion", "rows": rows}, revision=version, timeout_s=45.,
                                               paths=(package_site("helion"),))))
    kernels_version = _version("kernels")
    if kernels_version:
        # The pinned package has no dependencies. Loading a model never
        # fetches executable code as a side effect of measuring its kernels.
        from huggingface_hub.constants import HF_HUB_CACHE

        local = Path(HF_HUB_CACHE) / ("kernels--" + _HUB_REPO.replace("/", "--")) / "snapshots" / _HUB_REV
        artifact = local / "build" / "torch-metal"
        if (artifact / "metadata.json").is_file():
            hub_version = f"{_HUB_REV}:{kernels_version}"
            arms.append(candidate("hub-gated-rms", "Hub gated RMSNorm", hub_version,
                                  lazy(lambda: _load_hub_norm(local)),
                                  lambda: isolated("hub-gated-rms", __name__, "_probe_norm",
                                                   {"kind": "hub", "rows": rows, "snapshot": str(local)},
                                                   revision=hub_version, artifact=artifact,
                                                   paths=(package_site("kernels"),))))
    return arms


def _run(model, bundle, settings, ids, cancelled, *, events=False, trace_marker=None, full_logits=False, history=()):
    import torch
    from ..engine import torch_cache

    if cancelled is not None and cancelled.is_set():
        raise InterruptedError("Kernel measurement cancelled")
    use_pages = bool(settings["reuse"] and settings["cold_gb"] and (ids.shape[-1] + _NEW_TOKENS >= 256))
    cache = torch_cache.build(bundle, {**settings, "disk": False}, pages=use_pages)
    with torch.inference_mode():
        forced = ids.new_tensor(history).view(1, -1) if history else None
    torch.mps.synchronize()
    markers = ()
    if events and getattr(torch.mps, "Event", None):
        markers = tuple(torch.mps.Event(enable_timing=True) for _ in range(4))

    def mark(index):
        if trace_marker is not None:
            trace_marker(index)
        if markers:
            markers[index].record()

    start = time.perf_counter()
    with torch.inference_mode():
        prefill_submit = time.perf_counter()
        mark(0)
        out = model(ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        first = out.logits[:, -1, :]
        token = first.argmax(-1, keepdim=True)
        if forced is not None:
            token = forced[:, :1]
        mark(1)
        waiting_prefill = time.perf_counter()
        torch.mps.synchronize()
        ready = time.perf_counter()
        ttft = ready - start
        tokens = [token]
        logits = []
        peak = torch.mps.current_allocated_memory()
        decode_submit = time.perf_counter()
        mark(2)
        for index in range(1, _NEW_TOKENS):
            if cancelled is not None and cancelled.is_set():
                raise InterruptedError("Kernel measurement cancelled")
            out = model(token, past_key_values=out.past_key_values, use_cache=True, logits_to_keep=1)
            token = out.logits[:, -1, :].argmax(-1, keepdim=True)
            if forced is not None:
                token = forced[:, index:index + 1]
            tokens.append(token)
            if full_logits:
                logits.append(out.logits[:, -1, :])
            peak = max(peak, torch.mps.current_allocated_memory())
        mark(3)
        waiting = time.perf_counter()
        torch.mps.synchronize()
        end = time.perf_counter()
        elapsed = end - start
        prompt = ids.shape[-1]
        windows = []
        for index, (phase, units, passes, wall, wait, idle_host) in enumerate((
            ("prefill", prompt, 1, ttft, ready - waiting_prefill, prefill_submit - start),
            ("decode", len(tokens) - 1, len(tokens) - 1, end - ready, end - waiting, decode_submit - ready),
        )):
            observed = {"host_completion_wait": wait}
            if markers:
                try:
                    interval = markers[index * 2].elapsed_time(markers[index * 2 + 1]) / 1000
                    if interval >= 0:
                        observed["device_interval"] = interval
                except RuntimeError:
                    pass
            windows.append(dict(schema=1, phase=phase, tokens=units, wall_s=wall,
                                terms_s={"host": idle_host},
                                counts=dict(syncs=1, target_passes=passes, draft_passes=0, launched_tokens=units),
                                observed_s=observed, source="Torch MPS synchronized replay. Host attribution covers "
                                "phase setup before device submission. Event spans may include submission gaps. "
                                "Sync count covers explicit end-of-phase fences."))
        decode = torch.stack(logits) if full_logits else out.logits[:, -1, :]
        tokens = torch.cat(tokens, dim=1)
        return Replay({"prefill": first, "decode": decode}, tokens, elapsed, tokens.numel(),
                      {"ttft_s": ttft, "decode_s": elapsed - ttft, "completion_wait_s": end - waiting,
                       "sampled_peak_bytes": peak, "driver_allocated_bytes": torch.mps.driver_allocated_memory()},
                      trace=windows, history=tokens if forced is not None else None)


def _replay_inputs(tokenizer, context, device="mps", *, gdn=False):
    prompts = zip(_PROMPTS, (96, 512))
    if gdn:
        prompts = (("Explain why the sky appears blue during the day. " * 18, 48),
                   ("How might a translator preserve meter without changing the sense of the poem? " * 18, 256))
    for index, (prompt, length) in enumerate(prompts, 1):
        ids = tokenizer(prompt, return_tensors="pt", truncation=True,
                        max_length=min(length, context - _NEW_TOKENS)).input_ids.to(device)
        yield f"prompt-{index}-{ids.shape[-1]}", ids


def measure(bundle, request, *, cache, context, cancelled=None):
    """Measure the Qwen3.5 FP16 path with fresh instances of its selected cache."""
    from .. import paths, progress
    from ..registration import _fingerprint
    from . import gdn_decode

    model = bundle.model
    start = time.perf_counter()
    tokenizer = bundle.tokenizer
    if tokenizer is None or context <= _NEW_TOKENS + 2:
        return None, None
    fused = gdn_decode.build(model, _version("kernels")) if cache.get("scheme") == "full" else None
    if not fused and getattr(bundle, "modality", "text") != "text":
        return None, None
    # GDN replaces the entire cached layer including the gated norm. Use
    # the narrower norm family when that fused entry isn't applicable.
    arms = [fused.candidate()] if fused else _candidates(_gated_layers(model))
    if not arms:
        return None, None
    cases = []
    storage = paths.SETTINGS_DIR
    storage.mkdir(parents=True, exist_ok=True)
    # Machine probes are paid only on the opt-in path and only with runway
    # for the scratch buffers while the model is already resident.
    facts = machine.load("mps", storage)
    if not facts["cached"] and (facts["memory"]["available_bytes"] or 0) >= 512 << 20:
        try:
            facts = machine.probe("mps", storage)
        except OSError:
            pass
    try:
        model_stats = workload.torch_checkpoint(model, cache, "mps", "float16")
    except (RuntimeError, TypeError, ValueError, AttributeError):
        model_stats = None
    events = os.environ.get("BISTRO_PERF_MPS_EVENTS") == "1"
    def replay(candidate, ids, history=()):
        calls = fused.calls if fused else 0
        result = _run(candidate, bundle, cache, ids, cancelled, events=events, full_logits=True, history=history)
        if fused and fused.active:
            used = fused.calls - calls
            if not used:
                raise RuntimeError("The GDN candidate did not exercise the cached step")
            result.metrics["gdn_cached_calls"] = used
        return result

    for name, ids in _replay_inputs(tokenizer, context, gdn=fused is not None):
        n = ids.shape[-1]
        work = [
            workload.checkpoint(*model_stats, phase="prefill", tokens=n, context=0,
                                precision="fp16", output_rows=1, syncs=1, sync_kind="queue_fence"),
            workload.checkpoint(*model_stats, phase="decode", tokens=_NEW_TOKENS - 1, context=n,
                                precision="fp16", syncs=1, sync_kind="queue_fence"),
        ] if model_stats else None
        cases.append(Case(name,
                          lambda candidate, ids=ids: replay(candidate, ids),
                          workload=work,
                          teacher_force=lambda candidate, history, ids=ids: replay(candidate, ids, history)))
    location = getattr(bundle, "_library_path", "") or getattr(bundle, "path", "")
    if location and Path(location).is_dir():
        revision = _fingerprint(Path(location))
    else:
        revision = getattr(model.config, "_commit_hash", "") or ""
    versions = _versions()
    key = ModelKey(request.repo, revision, facts["device"], versions,
                   {"version": 3, "dtype": "float16", "context": context, "new_tokens": _NEW_TOKENS, "cache": cache,
                    "event_diagnostics": events,
                    "attention": getattr(model.config, "_attn_implementation", "")})
    progress.activity("load", "Measuring compatible kernels on this model")
    choice = choose(model, key, arms, cases, cache_dir=storage / "kernel-chooser", machine=facts,
                    measurement=Measurement(budget_s=300.) if fused else Measurement())
    choice["measurement_s"] = time.perf_counter() - start
    if cancelled is not None and cancelled.is_set():
        raise InterruptedError("Kernel measurement cancelled")
    undo = activate(model, choice, arms)
    if choice["winner"] != "builtin":
        choice.update(checkpoint_revision=revision, runtime_versions=versions)
    if fused and choice["winner"] == gdn_decode.ID:
        choice.update(resident_bytes=fused.resident_bytes, aliased_bytes=fused.aliased_bytes)
    return choice, undo
