"""Run the actual compiled AnyLanguageModel client against a tiny real local MPS/CPU model; no weights downloaded."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
from unittest.mock import patch


def run(binary):
    from bench_google import fixture
    from bistro_local import serve as S
    bundle, device = fixture()
    server = S.Server()
    outputs = []
    original = S.generate
    def capture(req, stop):
        for kind, value in original(req, stop):
            if kind == "done":
                outputs.append({"endpoint": req.endpoint, "format": req.response_format, "text": value.text,
                                "finish": value.finish})
            yield kind, value
    with patch.object(S, "resolve", return_value=bundle), patch.object(S, "_key", return_value=""), \
         patch.object(S, "generate", side_effect=capture):
        try:
            server.start("127.0.0.1", 0)
            env = dict(os.environ, BISTRO_BASE_URL=server.url, BISTRO_MODEL=bundle.repo_id, BISTRO_API_KEY="none")
            result = subprocess.run([str(Path(binary).resolve()), "all"], env=env, capture_output=True, text=True, timeout=240)
            if result.returncode:
                raise RuntimeError(result.stdout + result.stderr)
            lines = result.stdout.strip().splitlines()
            assert len(lines) == 5 and all("typed=red dynamic=red" in line for line in lines), lines
            # Swift's partial decoder can accept a useful prefix even when the raw JSON was truncated.
            # Contract validation requires complete JSON and a normal finish for every provider, not that prefix.
            assert len(outputs) == 10, outputs
            for output in outputs:
                assert output["finish"] == "stop", output
                assert json.loads(output["text"]) == {"answer": "red"}, output
            return {"backend": device, "client": "AnyLanguageModel / Swift 6.3", "contracts": lines,
                    "outputs": outputs, "model_downloads": 0}
        finally:
            server.stop()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary")
    p.add_argument("--output", default=str(Path(__file__).parent / "results/2026-11-04-swift.json"))
    args = p.parse_args()
    result = run(args.binary)
    Path(args.output).write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
