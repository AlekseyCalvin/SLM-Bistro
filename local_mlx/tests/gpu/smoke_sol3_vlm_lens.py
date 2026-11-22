"""Run one local MLX VLM, comparing text-only and image turns with and without candidate capture."""
from __future__ import annotations

import argparse
import base64
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import os


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="mlx-community/SmolVLM-256M-Instruct-4bit",
                        help="Hub checkpoint or an existing read-only model folder")
    args = parser.parse_args()
    top = Path("/Volumes/soonRICO/bistro_local/_test/sol")
    if not os.path.ismount("/Volumes/soonRICO"):
        parser.error("Mount soonRICO before running the isolated fixture.")
    top.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="vlm-lens-", dir=top) as tmp:
        root = Path(tmp)
        for key, folder in (("BISTRO_SETTINGS_DIR", "settings"), ("BISTRO_LOCAL_ROOT", "root"),
                            ("BISTRO_FAST_DIR", "fast"), ("BISTRO_WORK_DIR", "work"), ("HF_HOME", "hf"),
                            ("HF_HUB_CACHE", "hf/hub"), ("TMPDIR", "tmp")):
            os.environ[key] = str(root / folder)
        (root / "tmp").mkdir()
        # tempfile may have cached its default before TMPDIR was configured.
        import tempfile
        tempfile.tempdir = str(root / "tmp")
        os.environ.pop("BISTRO_NO_MLX", None)
        os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
        run(args.model, root)


def run(model, root):
    import math
    from PIL import Image
    from bistro_local import paths, rpc
    from bistro_local.engine.generate import stream
    from bistro_local.engine.settings import GenSettings

    paths.DEFAULT_HF_HUB = root / "hf/hub"
    failures = rpc.load_modules("worker")
    assert not failures, failures

    def call(name, **args):
        return list(rpc.call(name, args, rpc.Ctx()))[-1][1]

    image = root / "red-square.png"
    Image.new("RGB", (224, 224), (230, 14, 18)).save(image)
    data = "data:image/png;base64," + base64.b64encode(image.read_bytes()).decode()
    prompt = {"type": "text", "text": "What is the main color of the image? Answer in one word."}
    media = {"type": "image_url", "image_url": {"url": data}}
    settings = GenSettings(temperature=.7, top_k=16, max_new_tokens=8, seed=43)

    def turn(capture, with_image):
        message = {"role": "user", "content": [media, prompt] if with_image else prompt["text"]}
        events = list(stream([message], replace(settings, sampler_lens=capture)))
        assert events[-1][0] == "done", events
        out = events[-1][1]
        assert out.finish not in ("error", "cancelled") and out.completion_tokens > 0, out
        found = [(i, value) for i, (kind, value) in enumerate(events) if kind == "candidates"]
        assert len(found) == int(capture), events
        if capture:
            i, lens = found[0]
            assert all(kind not in ("text", "delta", "token") for kind, _ in events[i + 1:]), events
            assert lens["stage"] and 1 <= len(lens["candidates"]) <= 40, lens
            mass = [r["probability"] for r in lens["candidates"]]
            assert all(math.isfinite(p) and 0 < p <= 1 for p in mass), lens
            assert 0 < lens["shown_mass"] <= 1.0001 and abs(sum(mass) - lens["shown_mass"]) < 1e-4, lens
        print(f"image={with_image} lens={capture} prefill={out.prompt_tokens} output={out.completion_tokens} "
              f"distribution_count={len(found)} reply={out.text!r}", flush=True)
        return out

    try:
        # engine.load acquires /tmp/bistro-gpu.lock itself.
        loaded = call("engine.load", spec={"repo": model, "backend": "mlx", "context": 1024})
        assert loaded["loaded"] and loaded["backend"] == "mlx-vlm", loaded
        baseline = turn(False, False)
        for capture in (False, True, True):
            output = turn(capture, True)
            assert output.prompt_tokens > baseline.prompt_tokens, (output, baseline)
        assert "red" in output.text.casefold(), output.text
    finally:
        call("engine.unload")
        # Discard nested exFAT AppleDouble files even when unlink removed a twin.
        for entry in root.iterdir():
            if entry.name.startswith("._"):
                entry.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
