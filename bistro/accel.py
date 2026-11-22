"""Decode speed-up settings shared by the BISTRO chat (one per Space, like the steering registry): torch.compile and
speculative decoding. The chat reads them at generation time; the UI writes them through `ACCEL.set`."""
from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from .telemetry import log_space

COMPILE_MODES = ["off", "inductor", "inductor · max-autotune"]


@dataclass
class AccelSettings:
    compile_mode: str = "off"
    spec_mode: str = "off"
    spec_repo: str = ""
    spec_tokens: int = 0
    spec_skip: float = 0.5
    spec_conf: float = 0.0

    def set(self, compile_mode, spec_mode, spec_repo, spec_tokens, spec_skip, spec_conf=0.0) -> str:
        self.compile_mode = compile_mode or "off"
        self.spec_mode = spec_mode or "off"
        self.spec_repo = (spec_repo or "").strip()
        self.spec_tokens = int(spec_tokens or 0)
        self.spec_skip = float(spec_skip or 0.5)
        self.spec_conf = float(spec_conf or 0.0)
        return self.describe()

    def describe(self) -> str:
        spec = "off" if self.spec_mode == "off" else (
            f"{self.spec_mode}" + (f" · {self.spec_repo}" if self.spec_repo and "self" not in self.spec_mode else "")
            + (f" · k={self.spec_tokens}" if self.spec_tokens else "")
            + (f" · skip {self.spec_skip:.2f}" if "self" in self.spec_mode else ""))
        return f"compile: {self.compile_mode} · speculative: {spec}"


ACCEL = AccelSettings()


def ensure_compiled(model) -> str | None:
    """Wrap `model.forward` in torch.compile per `ACCEL.compile_mode` (idempotent; "off" restores the eager forward).
    The first generation after a change pays the compile time; dynamic shapes keep later prompt lengths from
    recompiling."""
    mode = ACCEL.compile_mode
    cur = getattr(model, "_bistro_compiled", "off")
    if mode == cur:
        return None
    orig = getattr(model, "_bistro_eager_forward", None) or model.forward
    if mode == "off":
        model.forward = orig
        model._bistro_compiled = "off"
        return "torch.compile off"
    import torch._inductor.config as ic
    # freezing folds weights into the graph so max-autotune can prepack them for its C++ GEMM templates
    ic.freezing = "max-autotune" in mode
    kw = {"dynamic": True, "fullgraph": False}
    if "max-autotune" in mode:
        kw["mode"] = "max-autotune-no-cudagraphs"
    model._bistro_eager_forward = orig
    model.forward = torch.compile(orig, **kw)
    model._bistro_compiled = mode
    model._bistro_compile_t0 = time.perf_counter()
    log_space("COMPILE", f"torch.compile({kw}) armed; the next forward pays the compile time")
    return f"torch.compile {mode} armed"


def release_compiled(model) -> None:
    """Undo `ensure_compiled` before a model is dropped: the compiled forward and Dynamo's caches hold its weights,
    which would otherwise stay in RAM beside the next model."""
    if model is None or getattr(model, "_bistro_compiled", "off") == "off":
        return
    model.forward = model._bistro_eager_forward
    model._bistro_eager_forward = None
    model._bistro_compiled = "off"
    torch._dynamo.reset()
