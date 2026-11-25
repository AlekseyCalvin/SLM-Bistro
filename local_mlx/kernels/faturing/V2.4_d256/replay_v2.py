"""Replay the published V2.0 payload with the original byte-level provenance."""

import hashlib
import json
import sys
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main(bundle):
    provenance = json.loads((bundle / "PROVENANCE.json").read_text())
    for name, expected in provenance["expected_base_sha256"].items():
        path = Path(name)
        if expected is None:
            if path.exists():
                raise ValueError(f"Unexpected V1 file: {path}")
            continue
        raw = path.read_bytes()
        if expected not in (sha(raw), sha(raw.replace(b"\n", b"\r\n"))):
            raise ValueError(f"V1 provenance mismatch: {path}")

    payload = {}
    for name, expected in provenance["overlay_sha256"].items():
        raw = (bundle / "source_overlay" / name).read_bytes()
        # GitHub's kernel_traits.h payload acquired one final CRLF.
        if name == "csrc/flash_attn/src/kernel_traits.h" and sha(raw) != expected:
            if raw.endswith(b"\r\n"):
                raw = raw[:-2]
        if sha(raw) != expected:
            raise ValueError(f"V2.0 payload mismatch: {name}")
        payload[Path(name)] = raw

    for path, raw in payload.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    print(f"V1 provenance and V2.0 payload verified for {len(payload)} paths")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
