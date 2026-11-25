"""Pinned Metal Gated DeltaNet decode, selected from the instantiated layer contract."""
from __future__ import annotations

from collections import Counter
from inspect import signature
from itertools import chain
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from ..kernel_chooser import Candidate, _RestoreFailure, _hooked, exact_forward
from .probe import isolated, package_site

ID = "hub-gdn-decode"
REPO = "tarekziade/gated-delta-net-decode-metal"
REVISION = "c79b784f6f5a6d0bac90a761548c3957b8b4ba65"
_PROJECTIONS = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")
_GEOMETRY = ("num_k_heads", "num_v_heads", "head_k_dim", "head_v_dim", "conv_kernel_size",
             "key_dim", "value_dim", "conv_dim")
_MODULES = (*_PROJECTIONS, "conv1d", "norm", "out_proj")
_CACHE_METHODS = ("is_recording_past", "get_conv_state", "get_recurrent_state")


def _shape(layer, device):
    import torch
    from torch import nn

    if "forward" in vars(layer) or any(not hasattr(layer, x) for x in (*_MODULES, *_GEOMETRY, "layer_idx")):
        return None
    if any(type(getattr(layer, name)) is not nn.Linear for name in (*_PROJECTIONS, "out_proj")):
        return None
    if type(layer.conv1d) is not nn.Conv1d or layer.conv1d.groups != layer.conv_dim:
        return None
    if getattr(layer, "activation", None) not in ("silu", "swish") or getattr(
        layer.norm, "activation", None
    ) != "silu":
        return None
    if not all(type(getattr(layer, x)) is int and getattr(layer, x) > 0 for x in _GEOMETRY):
        return None
    if (layer.num_v_heads % layer.num_k_heads or layer.head_k_dim > 256 or layer.head_v_dim > 1024
            or layer.key_dim != layer.num_k_heads * layer.head_k_dim
            or layer.value_dim != layer.num_v_heads * layer.head_v_dim
            or layer.conv_dim != 2 * layer.key_dim + layer.value_dim):
        return None
    linears = [getattr(layer, name) for name in _PROJECTIONS]
    width = linears[0].in_features
    if ([op.out_features for op in linears] != [layer.conv_dim, layer.value_dim, layer.num_v_heads, layer.num_v_heads]
            or any(op.in_features != width or op.bias is not None for op in linears)
            or layer.out_proj.in_features != layer.value_dim or layer.out_proj.out_features != width
            or layer.conv1d.bias is not None
            or layer.conv1d.weight.shape != (layer.conv_dim, 1, layer.conv_kernel_size)):
        return None
    weights = [*(op.weight for op in linears), layer.out_proj.weight, layer.conv1d.weight,
               getattr(layer.norm, "weight", None), getattr(layer, "A_log", None), getattr(layer, "dt_bias", None)]
    if any(t is None or t.device.type != device or not t.is_contiguous() for t in weights):
        return None
    if (any(t.dtype != torch.float16 for t in weights[:-2])
            or any(t.dtype not in (torch.float16, torch.float32) for t in weights[-2:])
            or weights[-3].shape != (layer.head_v_dim,)
            or any(t.shape != (layer.num_v_heads,) for t in weights[-2:])):
        return None
    params = signature(layer.forward).parameters
    epsilon = getattr(layer.norm, "variance_epsilon", None)
    if "cache_params" not in params or "attention_mask" not in params or not isinstance(epsilon, (int, float)):
        return None
    return (width, layer.num_k_heads, layer.num_v_heads, layer.head_k_dim, layer.head_v_dim,
            layer.conv_kernel_size, float(epsilon))


def layers_for(model, device="mps"):
    return [(layer, shape) for layer in model.modules() if (shape := _shape(layer, device)) is not None]


def _load(snapshot):
    from kernels import get_local_kernel

    snapshot = Path(snapshot)
    kernel = get_local_kernel(snapshot, backend="metal")
    if not Path(kernel.__file__).is_relative_to(snapshot / "build" / "torch-metal"):
        raise RuntimeError("The resolver selected a different GDN artifact")
    return kernel


def _projections(layer):
    return tuple(getattr(layer, name).weight for name in _PROJECTIONS)


def _key(weights):
    return tuple((id(w), w._version, w.untyped_storage()._cdata, w.storage_offset()) for w in weights)


def _payload(layer):
    """Supply the merged bank yourself. The published helper reassigns Parameters."""
    import torch

    values = {name: getattr(layer, name) for name in (*_MODULES, *_GEOMETRY, "layer_idx", "activation")}
    with torch.inference_mode(False), torch.no_grad():
        return SimpleNamespace(
            **values,
            _metal_in_proj=({"weight": torch.cat(_projections(layer))}, None),
            _metal_gate_params=(layer.A_log.detach().float(), layer.dt_bias.detach().float()),
        )


def _probe(snapshot, shapes):
    import torch
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet, Qwen3_5TextConfig
    from ..tuner import STANDARD, admit, compare_outputs

    if not torch.backends.mps.is_available():
        return {"ok": False, "reason": "No MPS device in GDN probe"}
    package = _load(snapshot)
    torch.manual_seed(316)
    for width, kh, vh, kd, vd, conv, eps in shapes:
        cfg = Qwen3_5TextConfig(hidden_size=width, num_hidden_layers=1, layer_types=["linear_attention"],
                               linear_num_key_heads=kh, linear_num_value_heads=vh, linear_key_head_dim=kd,
                               linear_value_head_dim=vd, linear_conv_kernel_dim=conv, rms_norm_eps=eps)
        layer = Qwen3_5GatedDeltaNet(cfg, 0).eval().to(device="mps", dtype=torch.float16)
        prefix = torch.randn(1, 16, width, device="mps", dtype=torch.float16) / 4
        tokens = torch.randn(1, 2, width, device="mps", dtype=torch.float16) / 4
        with torch.inference_mode():
            before, after = DynamicCache(config=cfg), DynamicCache(config=cfg)
            layer(prefix, cache_params=before)
            layer(prefix, cache_params=after)
            proxy = _payload(layer)
            for tick in tokens.split(1, dim=1):
                if not package.supports(proxy, tick, after, None):
                    return {"ok": False, "reason": "Published kernel declined the initialized cached step"}
                expected = layer(tick, cache_params=before)
                result = package.gated_delta_net_step(proxy, tick, after)
                for getter in ("get_conv_state", "get_recurrent_state"):
                    left, right = [getattr(cache, getter)(0, state_idx=0) for cache in (before, after)]
                    ok, why = admit(compare_outputs(left, right, governing_dtype=torch.float16), STANDARD)
                    if not ok:
                        return {"ok": False, "reason": f"GDN probe {getter}: {why}"}
                ok, why = admit(compare_outputs(expected, result), STANDARD)
                if not ok:
                    return {"ok": False, "reason": f"GDN probe output: {why}"}
            torch.mps.synchronize()
    return {"ok": True, "reason": "Isolated GDN decode and cache-state replay passed"}


class Decode:
    """Reversibly patch cached steps and use disjoint weight views for admitted models."""

    def __init__(self, layers, snapshot, version, *, device="mps", asset_seconds=None):
        self.layers = tuple(layer for layer, _ in layers)
        self.shapes = sorted({shape for _, shape in layers})
        self.snapshot, self.version = snapshot, version
        self.device = device
        self.asset_seconds = asset_seconds
        self.calls = 0
        self.active = False
        self._state = {}
        self._kernel = None
        self.resident_bytes = 0
        self.aliased_bytes = 0

    @property
    def weight_bytes(self):
        return sum(weight.nbytes for layer in self.layers for weight in _projections(layer))

    def preflight(self):
        return isolated(ID, __name__, "_probe", {"snapshot": str(self.snapshot), "shapes": self.shapes},
                        revision=self.version, artifact=self.snapshot / "build" / "torch-metal",
                        paths=(package_site("kernels"),), timeout_s=45.)

    def deploy(self, model):
        """Use the bank as backing storage when all four weights own their allocations."""
        import torch

        storage_ids = {w.untyped_storage()._cdata for layer in self.layers for w in _projections(layer)}
        uses = Counter()
        for _, tensor in chain(model.named_parameters(remove_duplicate=False), model.named_buffers(remove_duplicate=False)):
            if tensor.device.type == self.device and tensor.layout == torch.strided:
                storage = tensor.untyped_storage()._cdata
                if storage in storage_ids:
                    uses[storage] += 1
        bound = {}

        def restore():
            with torch.inference_mode(False), torch.no_grad():
                for layer in self.layers:
                    for weight, view in bound.pop(layer, ()):
                        if weight.is_set_to(view):
                            weight.data = weight.detach().clone()
                    self._state.pop(layer, None)
            self.resident_bytes = self.aliased_bytes = 0

        try:
            with torch.inference_mode(False), torch.no_grad():
                for layer in self.layers:
                    weights = _projections(layer)
                    gates = (layer.A_log, layer.dt_bias)
                    payload = _payload(layer)
                    bank = payload._metal_in_proj[0]["weight"]
                    if all(uses[w.untyped_storage()._cdata] == 1 and w.storage_offset() == 0
                           and w.untyped_storage().nbytes() == w.nbytes for w in weights):
                        views = bound[layer] = []
                        for weight, view in zip(weights, bank.split([w.shape[0] for w in weights])):
                            weight.data = view
                            views.append((weight, view))
                        self.aliased_bytes += bank.nbytes
                    else:
                        self.resident_bytes += bank.nbytes
                    self.resident_bytes += sum(
                        cast.nbytes for cast, source in zip(payload._metal_gate_params, gates)
                        if cast.dtype != source.dtype
                    )
                    self._state[layer] = (_key((*weights, *gates)), payload)
            undo_forward = self._patch_forwards(model)
        except Exception:
            try:
                restore()
            except Exception as exc:
                raise _RestoreFailure(ID) from exc
            raise

        def undo():
            undo_forward()
            restore()

        return undo

    def _patch_forwards(self, model):
        import torch

        self.active = True

        def wrap(layer, original):
            descendants = tuple(layer.modules())
            failed = False

            def forward(hidden_states, cache_params=None, attention_mask=None, **kwargs):
                nonlocal failed

                def plain():
                    return original(hidden_states, cache_params=cache_params, attention_mask=attention_mask, **kwargs)

                if (failed or exact_forward(model) or layer.training or torch.is_grad_enabled() or hidden_states.ndim != 3
                        or hidden_states.shape[:2] != (1, 1) or hidden_states.device.type != self.device
                        or hidden_states.dtype != torch.float16 or attention_mask is not None
                        or kwargs.get("cu_seq_lens_q") is not None or cache_params is None
                        or any(not callable(getattr(cache_params, name, None)) for name in _CACHE_METHODS)
                        or cache_params.is_recording_past(layer.layer_idx) or _hooked(descendants)):
                    return plain()
                if self._kernel is None:
                    self._kernel = _load(self.snapshot)
                if not self._kernel.supports(layer, hidden_states, cache_params, attention_mask):
                    return plain()
                if any(type(getattr(layer, name)) is not torch.nn.Linear for name in (*_PROJECTIONS, "out_proj")):
                    return plain()
                weights = (*_projections(layer), layer.A_log, layer.dt_bias)
                if any(torch.is_inference(weight) for weight in weights):
                    return plain()
                key, payload = self._state[layer]
                # An in-place transform or adapter can change the measured layout.
                if key != _key(weights) or any(getattr(layer, name) is not getattr(payload, name) for name in _MODULES):
                    return plain()
                try:
                    output = self._kernel.gated_delta_net_step(payload, hidden_states, cache_params)
                except Exception:
                    # The kernel may already have changed this cache. Never
                    # replay it through the fallback with partially live state.
                    failed = True
                    raise
                self.calls += 1
                return output

            return forward

        previous = {}
        for layer in self.layers:
            previous[layer] = layer.forward
            layer.forward = wrap(layer, previous[layer])

        def undo():
            for layer in previous:
                vars(layer).pop("forward", None)
            self.active = False

        return undo

    def candidate(self):
        setup = () if self.asset_seconds is None else (("Pinned Hub artifact", self.asset_seconds),)
        return Candidate(ID, "Metal GDN decode", self.version, self.deploy, setup, hook_safe=True,
                         targets=("passes", "launches"), expected_reduction=.5,
                         preflight=self.preflight)


def build(model, kernels_version, *, fetch=True):
    if not kernels_version:
        return None
    layers = layers_for(model)
    if not layers:
        return None
    from huggingface_hub import snapshot_download
    from huggingface_hub.constants import HF_HUB_CACHE
    from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

    snapshot = Path(HF_HUB_CACHE) / ("kernels--" + REPO.replace("/", "--")) / "snapshots" / REVISION
    decode = Decode(layers, snapshot, f"2:{REVISION}:{kernels_version}")
    from ..headroom import host

    if host()["headroom"] < decode.weight_bytes + (128 << 20):
        return None
    if not (snapshot / "build" / "torch-metal" / "metadata.json").is_file():
        if not fetch:
            return None
        # Only the user-selected measurement path calls this. Stage data
        # here and defer all execution to the isolated capability probe.
        start = perf_counter()
        try:
            decode.snapshot = Path(snapshot_download(REPO, revision=REVISION, repo_type="kernel", token=False,
                                                     allow_patterns="build/torch-metal/*", etag_timeout=8))
        except (OSError, HfHubHTTPError, LocalEntryNotFoundError):
            return None
        if not (decode.snapshot / "build" / "torch-metal" / "metadata.json").is_file():
            return None
        decode.asset_seconds = perf_counter() - start
    return decode
