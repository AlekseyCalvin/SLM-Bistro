import os
import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from bistro_local import HAS_MLX, macmon, native


class MonitorTests(unittest.TestCase):
    def setUp(self):
        macmon._DISCOVERY.update(t=0.0, key=None, members=[], scope={})
        macmon._PROCESS_CPU.clear()

    def test_child_footprint_uses_child_pid_without_exposing_arguments(self):
        child = subprocess.Popen([sys.executable, "-c", "import sys; x=bytearray(24<<20); print('ready',flush=True); sys.stdin.read()",
                                  "never-display-this-fake-key"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        try:
            self.assertEqual(child.stdout.readline().strip(), "ready")
            with patch.object(macmon, "_LIBPROC", None):
                actual = macmon.process_usage(child.pid)
            self.assertAlmostEqual(actual["rss_gb"], __import__("psutil").Process(child.pid).memory_info().rss / macmon.GB, places=4)
            self.assertFalse(actual["footprint_known"])
            self.assertFalse(actual["io_known"])
            rows = macmon.process_tree()
            self.assertIn(child.pid, [r["pid"] for r in rows])
            self.assertNotIn("never-display", str(rows))
        finally:
            child.stdin.close()
            child.wait(timeout=10)
            child.stdout.close()

    @unittest.skipUnless(HAS_MLX, "Native MLX worker requires Apple silicon")
    def test_native_metrics_are_read_without_querying_or_waiting_for_worker(self):
        import time
        with patch.object(native, "current", return_value=object()), \
             patch.object(native.WORKER, "metrics", {"sampled_at": time.time() - 3, "active_gb": 1.2,
                                                     "cache_gb": 0.3, "peak_gb": 1.4}), \
             patch.object(native.WORKER, "call", side_effect=AssertionError("monitor must not block on IPC")):
            result = macmon.mlx_memory()
            self.assertEqual(result["active_gb"], 1.2)
            self.assertEqual(result["source"], "native worker")
            self.assertGreaterEqual(result["age_s"], 3)

    def test_native_window_and_attributed_web_helpers_are_included_but_other_apps_are_not(self):
        def proc(pid, name):
            return SimpleNamespace(pid=pid, info={"pid": pid, "name": name}, create_time=lambda: 123 + pid,
                                   children=lambda recursive: [])
        host, window = proc(11, "Python"), proc(10, "SLMBistro")
        ours, notes = proc(20, "com.apple.WebKit.WebContent"), proc(21, "com.apple.WebKit.WebContent")
        with patch.object(macmon, "_PROC", host), patch.object(macmon, "_desktop_parent", return_value=window), \
             patch.object(macmon.psutil, "process_iter", return_value=[ours, notes]), \
             patch.object(macmon, "_RESPONSIBILITY", side_effect=lambda pid: 10 if pid in (10, 20) else 99):
            members = dict(macmon._members())
        self.assertEqual(set(members), {10, 11, 20})
        self.assertEqual(members[20][1], "Web page renderer")
        self.assertEqual(macmon.process_scope()["web_helpers"], "attributed")

    def test_a_debugger_shared_responsible_owner_does_not_claim_all_its_webkit_helpers(self):
        host = SimpleNamespace(pid=11, create_time=lambda: 123, children=lambda recursive: [])
        window = SimpleNamespace(pid=10, create_time=lambda: 122)
        with patch.object(macmon, "_PROC", host), patch.object(macmon, "_desktop_parent", return_value=window), \
             patch.object(macmon, "_RESPONSIBILITY", return_value=99), \
             patch.object(macmon.psutil, "process_iter", side_effect=AssertionError("cannot attribute a shared owner's helpers")):
            members = macmon._members()
        self.assertEqual({pid for pid, _ in members}, {10, 11})
        self.assertFalse(macmon.app_usage([{"footprint_gb": .2}])["complete"])

    def test_missing_webkit_attribution_marks_a_subtotal(self):
        host = SimpleNamespace(pid=11, create_time=lambda: 123, children=lambda recursive: [])
        window = SimpleNamespace(pid=10, create_time=lambda: 122)
        with patch.object(macmon, "_PROC", host), patch.object(macmon, "_desktop_parent", return_value=window), \
             patch.object(macmon, "_RESPONSIBILITY", None):
            macmon._members()
        rows = [{"footprint_gb": .2, "rss_gb": .8, "footprint_known": True}]
        result = macmon.app_usage(rows)
        self.assertFalse(result["complete"])
        self.assertEqual(result["footprint_gb"], .2)  # never add RSS to footprint

    def test_fallback_resident_bytes_are_excluded_from_memory_charge_total(self):
        rows = [{"footprint_gb": .2, "rss_gb": .3, "footprint_known": True},
                {"footprint_gb": .5, "rss_gb": .5, "footprint_known": False}]
        result = macmon.app_usage(rows, {"desktop": False})
        self.assertEqual(result["footprint_gb"], .2)
        self.assertFalse(result["complete"])

    def test_pid_reuse_is_not_attributed_to_bistro(self):
        fake = SimpleNamespace(create_time=lambda: 222)
        with patch.object(macmon, "_members", return_value=[(20, (111, "Web page renderer", ""))]), \
             patch.object(macmon.psutil, "Process", return_value=fake), \
             patch.object(macmon, "process_usage", side_effect=AssertionError("must reject reused PID first")):
            self.assertEqual(macmon.process_tree(), [])

    def test_unreadable_live_owned_process_stays_visible_as_unavailable(self):
        import psutil
        proc = SimpleNamespace(create_time=lambda: 123)
        with patch.object(macmon, "_members", return_value=[(20, (123, "Web page renderer", "draws the page"))]), \
             patch.object(macmon.psutil, "Process", return_value=proc), \
             patch.object(macmon.psutil, "pid_exists", return_value=True), \
             patch.object(macmon, "process_usage", side_effect=psutil.AccessDenied(20)):
            rows = macmon.process_tree()
        self.assertEqual(rows[0]["role"], "Web page renderer")
        self.assertIsNone(rows[0]["rss_gb"])
        result = macmon.app_usage(rows, {"desktop": False})
        self.assertFalse(result["complete"])
        self.assertEqual(result["known_count"], 0)

    def test_first_io_reading_is_unknown_then_zero_is_a_real_baseline(self):
        proc = SimpleNamespace(create_time=lambda: 123, cpu_times=lambda: SimpleNamespace(user=1, system=0))
        usage = {"footprint_gb": .2, "rss_gb": .3, "footprint_known": True, "io_known": True,
                 "read_gb": 0, "written_gb": 0}
        with patch.object(macmon, "_members", return_value=[(20, (123, "Python interface", ""))]), \
             patch.object(macmon.psutil, "Process", return_value=proc), \
             patch.object(macmon, "process_usage", return_value=usage), \
             patch.object(macmon.time, "monotonic", side_effect=[10, 12]):
            first = macmon.process_tree()[0]
            usage["read_gb"] = 4e6 / macmon.GB
            second = macmon.process_tree()[0]
        self.assertIsNone(first["read_mbps"])
        self.assertEqual(second["read_mbps"], 2.0)  # decimal MB/s, even when previous bytes were zero

    def test_compact_monitor_keeps_readings_and_definitions_without_lectures(self):
        from bistro_local.ui import monitor_tab as ui
        sample = {"t": __import__("time").time(), "mem": {"pressure": "normal", "total_gb": 16},
                  "scope": {"desktop": False}, "processes": [], "host_frameworks": []}
        with patch.object(macmon.MON, "snapshot", return_value=(sample, {})), \
             patch.dict(ui._DETAILS, {"root": 0, "fast": 0}):
            html = ui.monitor_html(details=False)
        for reading in ("Mac RAM", "Footprint", "RSS", "Swap", "Pressure", "GPU", "Library", "Work cache", "Allocated"):
            self.assertIn(reading, html)
        self.assertIn('tabindex="0" aria-describedby=', html)
        self.assertIn("Summed RSS can count shared pages", html)
        self.assertIn("<td>0 MiB</td>", html)
        self.assertNotIn("<p>", html)
        self.assertNotIn("app-owned", html)
        self.assertNotIn("not RAM", html)


if __name__ == "__main__":
    unittest.main()
