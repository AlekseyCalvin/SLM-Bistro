"""Multimodal HF processors behind the same adaptive tool formatting as text generation."""
from __future__ import annotations

from . import media


def prepare(bundle, request):
    from . import tools as T
    processor = getattr(bundle, "processor", None)
    if processor is None:
        from transformers import AutoProcessor
        processor = AutoProcessor.from_pretrained(bundle.repo_id, trust_remote_code=True)
        bundle.processor = processor
    tokenizer = getattr(processor, "tokenizer", None) or bundle.tokenizer
    normalized, assets = media.parts(request.messages or [])
    marked, records = media.mark(normalized)

    class Template:
        kwargs = None
        messages = None
        chat_template = getattr(processor, "chat_template", None) or getattr(tokenizer, "chat_template", None)

        def __getattr__(self, name):
            return getattr(tokenizer, name)

        def apply_chat_template(self, messages, **kwargs):
            self.messages, self.kwargs = media.restore(messages, records), kwargs
            return processor.apply_chat_template(self.messages, **kwargs)

    proxy = Template()
    prompt, fmt, prefill = T.render(proxy, marked, request.tools, request.tool_choice, request.template_kwargs)
    try:
        if proxy.messages is None:
            raise ValueError("The processor has no native chat template")
        kwargs = {**proxy.kwargs, "tokenize": True, "return_dict": True, "return_tensors": "pt"}
        inputs = processor.apply_chat_template(proxy.messages, **kwargs)
        if not hasattr(inputs, "keys") or "input_ids" not in inputs:
            raise ValueError("The processor did not return language input IDs")
        if prefill:
            import torch
            suffix = tokenizer.encode(prefill, add_special_tokens=False)
            inputs["input_ids"] = torch.cat([inputs["input_ids"], torch.tensor([suffix])], dim=1)
            if "attention_mask" in inputs:
                inputs["attention_mask"] = torch.cat([inputs["attention_mask"], torch.ones((1, len(suffix)),
                                                                    dtype=inputs["attention_mask"].dtype)], dim=1)
    except (TypeError, ValueError, AttributeError) as error:
        # Older standalone processors often expose only __call__(text, images). Preserve that legitimate path.
        # Audio/video require their model's own loader; silently dropping those inputs would change the task.
        if assets["audio"] or assets["video"]:
            raise ValueError(f"This processor needs its native audio/video call interface: {error}") from error
        images = [media.load_image(path) for path in assets["image"]]
        inputs = processor(text=[prompt], images=images or None, return_tensors="pt", padding=True)
    param = next(bundle.model.parameters())
    inputs = {k: v.to(param.device, dtype=param.dtype if v.is_floating_point() else v.dtype)
              if hasattr(v, "to") else v for k, v in inputs.items()}
    return inputs, prompt, fmt, prefill
