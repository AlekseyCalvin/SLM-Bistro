"""Read GGUF v2/v3 metadata and tensor dimensions from a seekable header."""
from __future__ import annotations

from math import prod
import struct


_SCALARS = ("B", "b", "H", "h", "I", "i", "f", "?", None, None, "Q", "q", "d")


def read(stream):
    from ..imports import _FTYPE

    out = {}

    def number(fmt):
        return struct.unpack(endian + fmt, stream.read(struct.calcsize(fmt)))[0]

    def string(keep=False):
        length = number("Q")
        if length > (1 << 32):
            raise ValueError("Invalid GGUF string length.")
        if keep and length <= 65536:
            data = stream.read(length)
            if len(data) != length:
                raise ValueError("Incomplete GGUF metadata.")
            return data.decode("utf-8", "replace")
        stream.seek(length, 1)
        return ""

    try:
        if stream.read(4) != b"GGUF":
            return {}
        version = stream.read(4)
        endian = "<" if version in (b"\x02\0\0\0", b"\x03\0\0\0") else ">"
        if int.from_bytes(version, "little" if endian == "<" else "big") not in (2, 3):
            return {}
        tensors, kv = number("Q"), number("Q")
        if kv > 100_000 or tensors > 100_000:
            return {}
        for _ in range(kv):
            key, kind = string(True), number("I")
            if kind == 9:
                element, count = number("I"), number("Q")
                if element == 8:
                    for _ in range(min(count, 2_000_000)):
                        string()
                    if count > 2_000_000:
                        break
                else:
                    stream.seek(count * struct.calcsize(_SCALARS[element]), 1)
                continue
            value = string(key.startswith("general.")) if kind == 8 else number(_SCALARS[kind])
            if key.startswith("general.") or key.endswith(".context_length"):
                out[key] = value
        else:
            parameters = 0
            for _ in range(tensors):
                string()
                dims = number("I")
                if not 1 <= dims <= 4:
                    raise ValueError("Invalid GGUF tensor dimensions.")
                parameters += prod(number("Q") for _ in range(dims))
                stream.seek(12, 1)  # tensor type and payload offset
            if parameters:
                out["parameters"] = parameters
    except (OSError, ValueError, IndexError, TypeError, struct.error):
        pass
    if out.get("general.architecture"):
        out["arch"] = out["general.architecture"]
    if "general.file_type" in out:
        out["quant"] = _FTYPE.get(out["general.file_type"], str(out["general.file_type"]))
    return out
