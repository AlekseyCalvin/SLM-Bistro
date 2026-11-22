"""Exercise the remote protocol locally without a provider account."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import time
from unittest import TestCase
from unittest.mock import patch

from bistro_local.engine import remote_runtime, remote_worker


class RemoteProtocolTests(TestCase):
    def test_request_poll_and_cleanup_against_worker(self):
        def token_request(row, out, cancel):
            self.assertEqual(row, {"name": "tokens", "payload": {"value": "example"}})
            self.assertFalse(cancel.is_set())
            remote_worker._write(out, "end", 7)

        with TemporaryDirectory() as temp, patch.object(remote_worker, "_request", token_request):
            root = Path(temp)
            transport = remote_runtime.Transport(dict(id="fixture", provider="colab", resource="unused", deadline=time.time() + 3))
            transport.root = root

            def execute(snippet, timeout=35):
                out = StringIO()
                with redirect_stdout(out):
                    exec(snippet, {})
                return out.getvalue()

            transport.execute = execute
            with patch.dict("sys.modules", {"bistro_local.dual": type("Fake", (), {"DUAL": self})}):
                worker = Thread(target=remote_worker.main, args=(root, transport.deadline), daemon=True)
                worker.start()
                self.assertEqual(list(transport.request("tokens", {"value": "example"})), [("end", 7)])
                self.assertEqual([p.name for p in root.iterdir()], ["ready"])
                worker.join(timeout=4)
                self.assertFalse(worker.is_alive())

    def unload_all(self):
        pass

    def test_disconnect_releases_exact_session_and_can_retry(self):
        t = remote_runtime.Transport(dict(id="one", provider="colab", resource="fixture", deadline=time.time() + 10))
        with patch.object(remote_runtime.compute_remote, "stop", side_effect=[OSError("temporary"), None]) as stop:
            with self.assertRaises(OSError):
                t.disconnect()
            self.assertFalse(t.closed)
            t.disconnect()
            t.disconnect()
        self.assertEqual([call.args for call in stop.call_args_list], [("one",), ("one",)])
