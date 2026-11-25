"""Picker regression coverage with synthetic model headers and a cancellable Hub transport."""
from asyncio import sleep
import json
from pathlib import Path
import tempfile
from threading import Event, Thread
import time
from unittest import TestCase
from unittest.mock import patch

import httpx

from bistro_local import library, paths, progress, quant_store, rpc, statefiles
from bistro_local.engine import catalog, history, hub, storage


class PickerTests(TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.scratch = Path(temp.name).resolve()  # macOS temp folders sit behind the /var symlink
        self.a, self.b, self.imports, self.settings = (self.scratch / d for d in ("a", "b", "imports", "settings"))
        for path in (self.a, self.b, self.imports, self.settings):
            path.mkdir()
        self.enterContext(patch.multiple(paths, SETTINGS_DIR=self.settings, SETTINGS_FILE=self.settings / "settings.json",
                                         ROOT=self.a, DEFAULT_HF_HUB=self.scratch / "missing",
                                         library_roots=lambda: [self.a, self.b], hub_caches=lambda: []))
        self.enterContext(patch.object(catalog, "_CACHED", None))
        self.enterContext(patch.object(catalog, "available", return_value={"torch-cpu"}))
        statefiles.write(paths.SETTINGS_FILE, {"keep_free_gb": 0})

    def _checkpoint(self, folder, model_type="llama"):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "config.json").write_text(json.dumps({"model_type": model_type, "max_position_embeddings": 1024}))
        header = json.dumps({"layer.weight": {"dtype": "F16", "shape": [2, 4], "data_offsets": [0, 16]}}).encode()
        (folder / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + bytes(16))
        return folder

    def test_inventory_tracks_imports_allocated_bytes_and_quantization(self):
        base = self._checkpoint(self.a / "models/owner/model")
        external = self._checkpoint(self.imports / "external", "qwen3")
        statefiles.write(self.settings / "library.json", {"items": [{"id": "external", "path": str(external)}]})
        with patch.object(catalog, "components", wraps=catalog.components) as read:
            rows = catalog.inventory()
            self.assertEqual(read.call_count, 2)
            catalog.inventory()
            self.assertEqual(read.call_count, 2)
        self.assertEqual([r["id"] for r in rows], ["owner/model", "external"])
        self.assertEqual(rows[0]["parameters"], 8)
        self.assertEqual(rows[0]["size_on_disk"], sum(paths._alloc(f.stat()) for f in base.iterdir()))
        self.assertEqual(rows[0]["stored_precision"], {"format": "fp16", "bits": 16, "quantized": False})
        self.assertEqual(rows[0]["backends"], ["torch-cpu"])
        history.remember(str(base), {"repo": str(base)})
        with patch.object(catalog, "_state_path", return_value=(str(base), "owner/model")):
            row = catalog.inventory()[0]
            self.assertTrue(row["loaded"])
            self.assertIsNotNone(row["last_used"])
        quant = self._checkpoint(self.a / "quantized/made/model-q4")
        quant_store.record(str(base), "dynamic_int4", quant)
        library._record(dict(id=quant.name, path=str(quant), source="local", status="kept", kind="model"))
        row = catalog.inventory()[0]
        self.assertEqual(row["saved_copies"][0]["bits"], 4)
        library.delete(str(quant), trash=False)
        self.assertEqual(catalog.inventory()[0]["saved_copies"], [])

    def test_move_only_lists_new_path(self):
        base = self._checkpoint(self.a / "models/owner/model")
        catalog.inventory()
        list(library.move_model(str(base), str(self.b)))
        [row] = catalog.inventory()
        self.assertEqual(row["root"], str(self.b))
        self.assertFalse(base.exists())

    def test_cancel_cleans_partial_repository(self):
        received = Event()

        class SlowFile(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b"x" * (256 << 10)
                received.set()
                await sleep(20)

        async def handler(request):
            if request.url.path.startswith("/api/"):
                return httpx.Response(200, json={"sha": "commit", "siblings": [{"rfilename": "model.bin", "size": 1 << 20}]})
            return httpx.Response(200, stream=SlowFile())

        ctx = rpc.Ctx()
        with patch.object(hub, "_client", side_effect=lambda _: httpx.AsyncClient(transport=httpx.MockTransport(handler))),                 patch.object(storage, "_rate", return_value={"read_bytes_per_s": 99}), \
                patch.object(progress, "publish") as published:
            gen = hub.download("owner/model", root=str(self.b), ctx=ctx)
            self.assertEqual(next(gen)["completed"], 0)
            # The first chunk is in staging while the connection waits on the second.
            try:
                self.assertTrue(received.wait(timeout=4))
            except BaseException:
                gen.close()
                raise
            at = time.monotonic()
            ctx.cancelled.set()
            with self.assertRaises(hub.Cancelled):
                next(gen)
            self.assertLess(time.monotonic() - at, .8)
            published.assert_not_called()
        self.assertEqual(library._entries(), [])
        self.assertEqual(list(self.b.rglob("model.bin")), [])

    def test_search_signal_interrupts_inflight_metadata(self):
        ctx = rpc.Ctx()
        reached = False

        async def wait_for_request(*args):
            nonlocal reached
            reached = True
            await sleep(20)

        def cancel():
            while not reached:
                time.sleep(.005)
            ctx.cancelled.set()

        timer = Thread(target=cancel, daemon=True)
        timer.start()
        with patch.object(hub, "_search", side_effect=wait_for_request):
            at = time.monotonic()
            with self.assertRaises(hub.Cancelled):
                hub.search("cancel-search", ctx=ctx)
            self.assertLess(time.monotonic() - at, .8)
        timer.join(timeout=.2)
