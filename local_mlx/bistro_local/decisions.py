"""Native calibrated decision heads and the existing scored-candidate torch method; never invent probabilities."""
from __future__ import annotations


def predict(model: str, state, questions: dict, backend: str = "auto", media: dict | None = None):
    from . import HAS_MLX, native
    from .dual import DUAL, TORCH_MPS, TORCH_CPU, TORCH_CUDA
    from . import serve as S
    if backend not in ("auto", "mlx", "mps", "cpu", "cuda"):
        raise ValueError("Choose auto, mlx, mps, cpu or cuda")
    if not isinstance(questions, dict) or not questions:
        raise ValueError("Provide named decision questions")
    with S.LOCK:
        if backend in ("auto", "mlx") and HAS_MLX:
            cfg = native.config(model)
            # The native loader resolves custom model_file/config registrations itself.
            if native.wants(cfg) or backend == "mlx":
                bundle = native.load(model)
                return {"model": model, "backend": "mlx", "method": "native decision head",
                        "decisions": native.WORKER.call("decide", {"state": state, "questions": questions,
                                                                    "media": media or {}})}
        if backend == "mlx":
            raise ValueError("This machine has no native MLX decision runtime")
        import torch
        mode = {"cpu": TORCH_CPU, "mps": TORCH_MPS, "cuda": TORCH_CUDA}.get(
            backend, TORCH_MPS if torch.backends.mps.is_available() else TORCH_CUDA if torch.cuda.is_available() else TORCH_CPU)
        bundle = DUAL.load("", model, load_mode=mode)
        if media:
            method = getattr(bundle.model, "predict", None)
            if not callable(method):
                raise ValueError("This decision checkpoint has no multimodal prediction method")
            values = method(getattr(bundle, "processor", None) or bundle.tokenizer, state, questions, **media)
            name = "checkpoint prediction method"
        else:
            from bistro.data_pipeline import CPUFastDecisionModel
            questions = {k: {**q, "type": "noul" if q.get("type") == "bool" else q.get("type", "choice")}
                         for k, q in questions.items()}
            values = CPUFastDecisionModel.predict(bundle.model, bundle.tokenizer, state, questions)
            name = "scored candidates (existing ATELIER decision method)"
        return {"model": model, "backend": str(next(bundle.model.parameters()).device), "method": name, "decisions": values}
