"""Disk-backed live pages and shared token-prefix keys."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import struct

from .. import paths


PAGE_TOKENS = 256
MLX_PAGED_FAMILIES = frozenset(("llama", "qwen2", "qwen3", "qwen3_5", "qwen3_5_text",
                                "mistral", "gemma2", "gemma3", "gemma3_text", "lfm2"))


def supports_live_tier(backend, geometry):
    """Cache-protocol staging for dynamic attention. Auxiliary cache types keep their own storage."""
    compatible = backend.startswith("torch-") or backend == "mlx" and geometry.family in MLX_PAGED_FAMILIES
    return (compatible and geometry.known and geometry.fixed is not None and geometry.architecture != "Encoder–decoder"
            and any(not layer.limit for layer in geometry.layers) and geometry.selected.codec in ("full", "affine", "turbo"))


def prefix_keys(signature, tokens, page_tokens=PAGE_TOKENS):
    """Hash each page with the previous hash and the checkpoint identity."""
    chain = sha256(signature.encode()).digest()
    for end in range(page_tokens, len(tokens) + 1, page_tokens):
        chain = sha256(chain + struct.pack(f"<{page_tokens}I", *tokens[end - page_tokens:end])).digest()
        yield end, chain.hex()


class DiskPages:
    """Live pages belong to one generation cache. A single read-ahead may be outstanding."""

    def __init__(self, store, load):
        self._store, self._load = store, load
        self._temp = None
        self._pool = None
        self._pending = None
        self._seq = 0
        self.written = self.read = 0
        self.closed = False

    def write(self, arrays, nbytes):
        if self.closed:
            raise RuntimeError("The live cache was closed")
        if self._temp is None:
            root = paths.FAST / "kv-live"
            root.mkdir(parents=True, exist_ok=True)
            self._temp = TemporaryDirectory(prefix="turn-", dir=root)
        target = Path(self._temp.name) / f"{self._seq}.safetensors"
        self._seq += 1
        reason = paths.check_space(target.parent, nbytes + 4096)
        if reason:
            raise OSError(f"Cache paging needs more free space: {reason}")
        try:
            self._store(target, arrays)
        except BaseException:
            target.unlink(missing_ok=True)
            raise
        self.written += nbytes
        return target

    def prefetch(self, path):
        if path is None or self._pending is not None:
            return
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="bistro-kv-read")
        self._pending = path, self._pool.submit(self._load, path)

    def read_page(self, path, nbytes, next_path=None):
        pending = self._pending
        self._pending = None
        if pending and pending[0] != path:
            pending[1].result()
            pending = None
        self.prefetch(next_path)
        tensors = pending[1].result() if pending else self._load(path)
        self.read += nbytes
        return tensors

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self._pool:
            self._pool.shutdown(wait=True, cancel_futures=True)
        if self._temp:
            self._temp.cleanup()
        self._pending = self._pool = self._temp = None


class PrefixPages:
    """Content-addressed, immutable prefix pages. A missing link ends a match."""

    def __init__(self, namespace, signature, budget):
        self.namespace = paths.FAST / "kv" / "pages" / namespace
        self.root = self.namespace / sha256(signature.encode()).hexdigest()
        self.signature = signature
        self.budget = budget

    def match(self, tokens):
        import os

        hits = []
        for end, key in prefix_keys(self.signature, tokens[:-1]):
            file = self.root / f"{key}.safetensors"
            if not file.is_file():
                break
            try:
                os.utime(file, None)
            except OSError:
                pass
            hits.append((end, file))
        return hits

    def put(self, key, nbytes, write):
        import os
        from tempfile import NamedTemporaryFile

        if not self.budget or nbytes > self.budget:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        target = self.root / f"{key}.safetensors"
        if target.exists():
            os.utime(target, None)
            return
        entries = []
        for file in self.namespace.glob("*/*.safetensors"):
            try:
                stat = file.stat()
                entries.append((stat.st_mtime_ns, file, paths._alloc(stat)))
            except OSError:
                continue
        used = sum(row[2] for row in entries)
        for _, file, size in sorted(entries):
            if used + nbytes <= self.budget:
                break
            file.unlink(missing_ok=True)
            used -= size
        if paths.check_space(self.root, nbytes + 4096):
            return
        with NamedTemporaryFile(dir=self.root, suffix=".partial", delete=False) as temp:
            staged = Path(temp.name)
        try:
            write(staged)
            with staged.open("rb") as f:
                os.fsync(f.fileno())
            os.replace(staged, target)
        finally:
            staged.unlink(missing_ok=True)
