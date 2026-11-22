"""One attachment path for every file type.

A dropped or picked path is classified once. Images, audio and video go to the model's media inputs. Text, code,
data and documents are read in place (PDF via pypdf, Office / RTF / HTML via macOS `textutil`) and travel with the
message as named blocks. A folder becomes a workspace scope for agents. A model folder or GGUF can be loaded.
Nothing is copied or uploaded.
"""
from __future__ import annotations

import json
import mimetypes
import os
import subprocess
from pathlib import Path

TEXT_LIMIT = 200_000          # characters kept per attached document
IMAGE = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".avif"}
AUDIO = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".aiff", ".aif"}
VIDEO = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}
TEXTUTIL = {".doc", ".docx", ".rtf", ".rtfd", ".odt", ".html", ".htm", ".webarchive", ".wordml"}
CODE = {".py", ".js", ".ts", ".tsx", ".jsx", ".swift", ".rs", ".go", ".c", ".h", ".cc", ".cpp", ".hpp", ".m", ".mm",
        ".java", ".kt", ".rb", ".php", ".sh", ".zsh", ".bash", ".lua", ".r", ".jl", ".scala", ".cs", ".sql", ".css",
        ".scss", ".vue", ".svelte", ".dart", ".zig", ".nim", ".hs", ".ml", ".ex", ".exs", ".erl", ".clj", ".tex",
        ".bib", ".ipynb"}
DATA = {".json", ".jsonl", ".ndjson", ".csv", ".tsv", ".yaml", ".yml", ".toml", ".xml", ".ini", ".cfg", ".env",
        ".parquet", ".arrow"}
MODEL = {".gguf", ".safetensors", ".bin", ".pt", ".pth", ".mlx", ".npz"}


def _human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def _read_text(p: Path) -> str:
    with p.open("rb") as f:
        raw = f.read(TEXT_LIMIT * 4)
    return raw.decode("utf-8", errors="replace")


def _pdf(p: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError:
        return _pdfkit(p)
    out, total = [], 0
    reader = PdfReader(str(p))
    for i, page in enumerate(reader.pages):
        t = page.extract_text() or ""
        out.append(f"[page {i + 1}]\n{t}")
        total += len(t)
        if total > TEXT_LIMIT:
            break
    return "\n\n".join(out)


def _pdfkit(p: Path) -> str:
    js = ("ObjC.import('PDFKit');function run(a){var d=$.PDFDocument.alloc.initWithURL($.NSURL.fileURLWithPath(a[0]));"
          "return d.isNil()?'':ObjC.unwrap(d.string);}")
    r = subprocess.run(["osascript", "-l", "JavaScript", "-e", js, str(p)], capture_output=True, text=True, timeout=60)
    return r.stdout


def _textutil(p: Path) -> str:
    r = subprocess.run(["textutil", "-convert", "txt", "-stdout", str(p)], capture_output=True, text=True, timeout=60)
    return r.stdout


def _notebook(p: Path) -> str:
    nb = json.loads(p.read_text(errors="replace"))
    cells = []
    for c in nb.get("cells", []):
        src = "".join(c.get("source") or [])
        cells.append(("```python\n" + src + "\n```") if c.get("cell_type") == "code" else src)
    return "\n\n".join(cells)


def _is_model_folder(p: Path) -> bool:
    try:
        names = {x.name for x in p.iterdir()}
    except OSError:
        return False
    return ("config.json" in names and any(n.endswith((".safetensors", ".bin", ".gguf")) for n in names)) or \
        "adapter_config.json" in names


def describe(path: str) -> dict:
    p = Path(os.path.expanduser(path))
    d = {"path": str(p), "name": p.name or str(p), "kind": "missing", "size": "", "text": "", "truncated": False}
    if not p.exists():
        return d
    if p.is_dir():
        try:
            entries = sorted(x.name for x in p.iterdir() if not x.name.startswith("."))
        except OSError:
            entries = []
        d.update(kind="model" if _is_model_folder(p) else "folder", count=len(entries), sample=entries[:12])
        return d
    ext = p.suffix.lower()
    size = p.stat().st_size
    d["size"] = _human(size)
    d["mime"] = mimetypes.guess_type(p.name)[0] or ""
    if ext in IMAGE:
        d["kind"] = "image"
    elif ext in AUDIO:
        d["kind"] = "audio"
    elif ext in VIDEO:
        d["kind"] = "video"
    elif ext in MODEL:
        d["kind"] = "model"
    else:
        try:
            if ext == ".pdf":
                text, d["kind"] = _pdf(p), "document"
            elif ext in TEXTUTIL:
                text, d["kind"] = _textutil(p), "document"
            elif ext == ".ipynb":
                text, d["kind"] = _notebook(p), "code"
            elif ext in (".parquet", ".arrow"):
                text, d["kind"] = "", "data"
            else:
                text = _read_text(p)
                if "\x00" in text[:4096]:
                    d["kind"] = "binary"
                    return d
                d["kind"] = "code" if ext in CODE else "data" if ext in DATA else "text"
        except Exception as exc:
            d.update(kind="binary", error=f"{type(exc).__name__}: {exc}")
            return d
        d["truncated"] = len(text) > TEXT_LIMIT
        d["text"] = text[:TEXT_LIMIT]
        d["lines"] = d["text"].count("\n") + 1
    return d


def message_block(item: dict) -> str:
    """How a document travels inside the user message."""
    lang = Path(item["name"]).suffix.lstrip(".")
    note = " (truncated)" if item.get("truncated") else ""
    return f"<file name=\"{item['name']}\" path=\"{item['path']}\"{note}>\n{item.get('text', '')}\n</file>"
