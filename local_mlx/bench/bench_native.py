"""No-download native VLM smoke: real vision/language towers, guided JSON, streaming and torch MPS media.

The tiny random fixture is a wiring/numerics test, not a quality or throughput benchmark. Run with the UI Python;
fixture creation runs in the selected native layer. All fixture files and worker processes are removed afterwards.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path


def fixture(folder):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_vlm.models.llava import Model, ModelConfig
    from mlx_vlm.models.llava.config import TextConfig, VisionConfig
    from mlx_vlm.models.llava.processing_llava import LlavaProcessor
    from transformers import PreTrainedTokenizerFast, CLIPImageProcessor
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders
    from PIL import Image
    p = Path(folder)
    vocab = {s: i for i, s in enumerate(["<unk>", "<s>", "</s>", "<image>", "<pad>"] + sorted(pre_tokenizers.ByteLevel.alphabet()))}
    t = Tokenizer(models.BPE(vocab, [], unk_token="<unk>"))
    t.pre_tokenizer, t.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=t, unk_token="<unk>", bos_token="<s>", eos_token="</s>",
                                  pad_token="<pad>", additional_special_tokens=["<image>"])
    tok.chat_template = ("{% for m in messages %}{{m['role']}}: {% if m['content'] is string %}{{m['content']}}"
        "{% else %}{% for p in m['content'] %}{% if p['type']=='image' %}<image>{% elif p['type']=='text' %}"
        "{{p['text']}}{% endif %}{% endfor %}{% endif %}\n{% endfor %}"
        "{% if add_generation_prompt %}assistant: {% endif %}")
    vision = VisionConfig(model_type="clip_vision_model", hidden_size=16, num_hidden_layers=2, intermediate_size=32,
                           num_attention_heads=2, image_size=16, patch_size=4, projection_dim=16)
    text = TextConfig(model_type="llama", hidden_size=16, num_hidden_layers=2, intermediate_size=32,
                       num_attention_heads=2, num_key_value_heads=2, vocab_size=len(tok))
    cfg = ModelConfig(model_type="llava", text_config=text, vision_config=vision, image_token_index=3,
                        vocab_size=len(tok), eos_token_id=[2])
    (p / "config.json").write_text(json.dumps(dataclasses.asdict(cfg)))
    mx.random.seed(42)
    model = Model(cfg)
    mx.eval(model.parameters())
    mx.save_safetensors(str(p / "model.safetensors"), dict(tree_flatten(model.parameters())))
    processor = LlavaProcessor(CLIPImageProcessor(size={"shortest_edge": 16}, crop_size={"height": 16, "width": 16}),
        tok, patch_size=4, vision_feature_select_strategy="default", num_additional_image_tokens=1,
        chat_template=tok.chat_template)
    processor.save_pretrained(p)
    Image.new("RGB", (16, 16), (200, 30, 10)).save(p / "red.png")
    decision = p / "decision"
    decision.mkdir()
    tok.save_pretrained(decision)
    (decision / "config.json").write_text(json.dumps({"model_type": "llama", "model_file": "modeling.py",
        "vocab_size": len(tok), "hidden_size": 2, "num_attention_heads": 1, "num_key_value_heads": 1,
        "intermediate_size": 4, "num_hidden_layers": 1, "decision_types": ["choice"]}))
    (decision / "modeling.py").write_text('''from dataclasses import dataclass
import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.base import BaseModelConfig
@dataclass
class ModelConfig(BaseModelConfig):
    model_type: str = "llama"
    vocab_size: int = 261
    hidden_size: int = 2
class Model(nn.Module):
    decision_types = ("choice",)
    def __init__(self, config):
        super().__init__();self.config=config;self.weight=mx.zeros((2,2))
    def predict(self, processor, state, questions, **kwargs):
        # A real tiny MLX scoring head, used only to verify the native decision contract.
        scores=mx.array([[1.0,0.0]]) @ self.weight
        probs=mx.softmax(scores.astype(mx.float32),axis=-1)[0];mx.eval(probs)
        values=probs.tolist();out={}
        for name,q in questions.items():
            labels=q['criteria'];i=int(mx.argmax(probs).item())
            out[name]={'answer':labels[i],'probabilities':dict(zip(labels,values))}
        return out
''')
    mx.save_safetensors(str(decision / "model.safetensors"), {"weight": mx.array([[1.0, -1.0], [0.0, 0.0]])})


def run(packaged=False):
    from bistro_local import native
    if packaged:
        native.WORKER = native.Worker([native.python(), "-m", "bistro_local.native_worker"], source_mode=False)
    results = {"versions": native.WORKER.call("versions")}
    native.WORKER.close()
    with tempfile.TemporaryDirectory(prefix="bistro-native-fixture-") as folder:
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        subprocess.run([native.python(), str(Path(__file__).resolve()), "--fixture", folder], env=env, check=True)
        messages = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": folder + "/red.png"}},
            {"type": "text", "text": "Describe the image."}]}]
        request = {"messages": messages, "temperature": 0, "max_tokens": 12}
        def generate(options):
            done = None
            for event, data in native.WORKER.request("generate", options):
                if event == "done":
                    done = data
            assert done is not None
            return done
        try:
            native.WORKER.call("load", {"source": folder})
            reference = generate(request)
            results["native_resident"] = reference
            assert native.WORKER.metrics.get("active_gb", 0) > 0, native.WORKER.metrics
            results["native_worker_metrics"] = dict(native.WORKER.metrics)
            results["token_count"] = native.WORKER.call("count_tokens", {"messages": messages})
            schema = {"type": "object", "properties": {"answer": {"type": "string", "enum": ["red"]}},
                      "required": ["answer"], "additionalProperties": False}
            typed = generate({**request, "max_tokens": 64, "response_format": {"type": "json_schema",
                               "json_schema": {"name": "answer", "schema": schema}}})
            assert json.loads(typed["text"]) == {"answer": "red"}, typed
            results["native_constrained"] = typed
            from pydantic import BaseModel, ConfigDict
            from typing import Literal
            from bistro_local.serve import GenReq
            class Answer(BaseModel):
                model_config = ConfigDict(extra="forbid")
                answer: Literal["red"]
            req = GenReq(messages=messages, max_tokens=64, temperature=0, response_format=Answer)
            bundle = native.NativeBundle(folder, "fixture", 0, {})
            for event, data in native.events(bundle, req, threading.Event()):
                if event == "done":
                    assert json.loads(data.text) == {"answer": "red"}
                    results["pydantic_native"] = data.text
            info = native.WORKER.call("load", {"source": folder, "memory": {"resident_blocks": 0, "prefetch": 1}})
            streamed = generate(request)
            assert streamed["token_ids"] == reference["token_ids"], (reference, streamed)
            assert streamed.get("offload") and streamed["offload"]["read_gb"] > 0, streamed
            results["native_streamed"] = {**streamed, "offload_summary": info["offload"], "identical": True}
            native.WORKER.call("load", {"source": folder + "/decision"})
            decisions = native.WORKER.call("decide", {"state": "fixture", "questions": {
                "route": {"type": "choice", "criteria": ["left", "right"]}}})
            assert decisions["route"]["answer"] == "left"
            assert abs(sum(decisions["route"]["probabilities"].values()) - 1) < 1e-6
            results["native_decision"] = decisions
        finally:
            native.unload()
        # Actual torch VLM generation, plus CPU/MPS numerical agreement on a separate tiny random fixture.
        import torch
        from types import SimpleNamespace
        from transformers import AutoProcessor, LlavaConfig, LlavaForConditionalGeneration
        from bistro_local.serve import GenReq, _local
        from bistro_local.torch_media import prepare
        config = LlavaConfig(text_config={"model_type": "llama", "vocab_size": 261, "hidden_size": 16,
            "intermediate_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 2},
            vision_config={"model_type": "clip_vision_model", "hidden_size": 16, "intermediate_size": 32,
                "num_hidden_layers": 2, "num_attention_heads": 2, "image_size": 16, "patch_size": 4},
            image_token_index=3, image_seq_length=16)
        processor = AutoProcessor.from_pretrained(folder)
        model = LlavaForConditionalGeneration(config).eval()
        bundle = SimpleNamespace(model=model, tokenizer=processor.tokenizer, processor=processor, repo_id=folder,
                                   n_params=0, max_context_length=512)
        req = GenReq(messages=messages, max_tokens=4, temperature=0)
        inputs, _, _, _ = prepare(bundle, req)
        assert "pixel_values" in inputs
        with torch.inference_mode():
            gold = model(**inputs).logits
        if torch.backends.mps.is_available():
            model.to("mps")
            inputs, _, _, _ = prepare(bundle, req)
            with torch.inference_mode():
                output = model(**inputs).logits.cpu()
            error = float((gold - output).abs().max())
            assert error < 1e-4, error
            results["torch_mps_max_abs_logit_error"] = error
        for event, data in _local(bundle, req, threading.Event()):
            if event == "done":
                results["torch_media"] = dataclasses.asdict(data)
        model.to("cpu")
        del model, bundle, inputs
        import gc
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture")
    parser.add_argument("--output", default="")
    parser.add_argument("--packaged", action="store_true", help="Worker must use only the exported code")
    args = parser.parse_args()
    if args.fixture:
        fixture(args.fixture)
        return
    result = run(args.packaged)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
