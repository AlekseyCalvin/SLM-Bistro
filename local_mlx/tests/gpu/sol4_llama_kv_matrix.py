"""Compare installed llama.cpp K/V pairs using its benchmark and KL tools."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary-dir", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path, help="Run separately on a GQA and alternating-window GGUF")
    parser.add_argument("--wiki", required=True, type=Path, help="WikiText-2 raw test text")
    parser.add_argument("--device", required=True, choices=("cpu", "metal", "cuda"))
    parser.add_argument("--pair", action="append", help="Specify K,V. Defaults to all pairings advertised by the binary.")
    args = parser.parse_args()
    from bistro_local.kv_formats import _llama_caps

    root = args.binary_dir.resolve()
    server = root / "llama-server"
    caps = _llama_caps(str(server), server.stat().st_mtime_ns)
    pairs = [tuple(s.split(",")) for s in args.pair] if args.pair else list(itertools.product(caps["keys"], caps["values"]))
    if ("f16", "f16") not in pairs:
        pairs.insert(0, ("f16", "f16"))
    model = str(args.model.resolve())
    cpu_ppl = ["-ngl", "0", "--device", "none"] if args.device == "cpu" else ["-ngl", "99"]
    cpu_bench = ["-ngl", "0", "-dev", "none"] if args.device == "cpu" else ["-ngl", "99"]

    def run(name, options):
        completed = subprocess.run([str(root / name), *options], capture_output=True, text=True, timeout=1800)
        if completed.returncode:
            raise RuntimeError((completed.stderr + completed.stdout)[-1400:])
        return completed.stdout

    print(json.dumps(dict(model=model, device=args.device, build=caps["build"])), flush=True)
    with TemporaryDirectory(prefix="bistro-gguf-kv-") as tmp:
        logits = str(Path(tmp) / "fp16.logits")
        common = ["-m", model, "-f", str(args.wiki), "-c", "512", "--chunks", "4", *cpu_ppl]
        base = run("llama-perplexity", common + ["--save-all-logits", logits])
        print(json.dumps(dict(pair=["f16", "f16"], quality=base)), flush=True)
        for k, v in pairs:
            options = ["-ctk", k, "-ctv", v, "-fa", "on" if v not in ("f16", "bf16", "f32") else "auto"]
            try:
                if (k, v) != ("f16", "f16"):
                    data = run("llama-perplexity", common + options + ["--kl-divergence", "--kl-divergence-base", logits])
                    print(json.dumps(dict(pair=[k, v], quality=data)), flush=True)
                for length in (4096, 32768):
                    prefill = ["-p", str(length), "-n", "0"]
                    decode = ["-p", "0", "-n", "16", "-d", str(length)]
                    for kind, task in (("prefill", prefill), ("decode", decode)):
                        info = run("llama-bench", ["-m", model, "-o", "json", "-r", "2", *task, *options, *cpu_bench])
                        print(json.dumps(dict(pair=[k, v], length=length, kind=kind, run=json.loads(info))), flush=True)
            except (RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
                print(json.dumps(dict(pair=[k, v], error=str(exc))), flush=True)


if __name__ == "__main__":
    main()
