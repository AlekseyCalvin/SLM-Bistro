"""Colab transport and task setup tests without a VM or sign-in."""
from contextlib import redirect_stdout
from enum import Enum
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from bistro_local import compute_remote, remote_env
from bistro_local.colab_transport import ConnectionLost, KernelLink, _account, _connect_account, _login, _release


_PIPE = """
import json, sys, time
for line in sys.stdin:
    code = json.loads(line)["code"]
    if code == "drop":
        break
    if code == "stall":
        time.sleep(30)
    if code == "error":
        print('{"error":true}', flush=True)
        continue
    for part in ("first", "second"):
        print(json.dumps({"stdout": part}), flush=True)
    print('{"done":true}', flush=True)
"""


class KernelLinkTests(TestCase):
    def test_reuse_stream_and_reconnect(self):
        link = KernelLink("fixture", command=[sys.executable, "-u", "-c", _PIPE])
        self.addCleanup(link.close)
        self.assertEqual(list(link.stream("go")), ["first", "second"])
        child = link._process
        with self.assertRaises(RuntimeError):
            link.execute("error")
        self.assertIs(link._process, child)
        self.assertEqual(link.execute("go"), "firstsecond")
        with self.assertRaises(ConnectionLost):
            link.execute("drop")
        self.assertIsNotNone(child.poll())
        self.assertEqual(link.execute("go"), "firstsecond")
        self.assertIsNot(link._process, child)

    def test_deadline_reaps_stalled_helper(self):
        link = KernelLink("fixture", command=[sys.executable, "-u", "-c", _PIPE])
        self.addCleanup(link.close)
        link.execute("go")
        child = link._process
        with self.assertRaises(ConnectionLost):
            link.execute("stall", timeout=.1)
        self.assertIsNotNone(child.poll())
        self.assertEqual(link.execute("go"), "firstsecond")


class ControlLimitTests(TestCase):
    def _call(self, action, stdout="{}", returncode=0, **kw):
        seen = {}

        def run(args, **kwargs):
            seen.update(env=kwargs["env"], timeout=kwargs["timeout"])
            return SimpleNamespace(returncode=returncode, stdout=stdout)

        with patch("bistro_local.colab_transport.helper_command", side_effect=lambda *a: list(a)), \
                patch.object(compute_remote.subprocess, "run", side_effect=run):
            try:
                compute_remote._colab_control(action, **kw)
            except RuntimeError as exc:
                seen["error"] = str(exc)
                seen["action"] = getattr(exc, "action", None)
        return seen

    def test_assignment_waits_longer_than_other_calls(self):
        fast = self._call("assignments")
        assign = self._call("start-guarded", timeout=compute_remote.ASSIGN_TIMEOUT)
        self.assertEqual(fast["env"]["COLAB_CLI_REQUEST_TIMEOUT"], "8")
        read = float(assign["env"]["COLAB_CLI_REQUEST_TIMEOUT"])
        self.assertGreaterEqual(read, 120)  # google-auth's own default read for the CLI session
        reads = int(assign["env"]["COLAB_CLI_ASSIGN_RETRIES"]) + 1
        # A GET and a POST per attempt, plus the backoffs, fit inside the helper's own timeout.
        worst = 2 * reads * read + (reads - 1) * float(assign["env"]["COLAB_CLI_RETRY_BACKOFF"])
        self.assertLess(worst, assign["timeout"])

    def test_failures_name_the_provider_error(self):
        timed_out = self._call("start-guarded", json.dumps({"status": None, "reason": None, "kind": "ReadTimeout"}), 1)
        self.assertEqual(timed_out["error"], "Colab did not answer in time. Try again in a minute.")
        other = self._call("assignments", json.dumps({"status": None, "reason": None, "kind": "ConnectionError"}), 1)
        self.assertIn("(ConnectionError)", other["error"])
        unavailable = self._call("start-guarded", json.dumps({"status": 503, "reason": None, "kind": "ColabRequestError"}), 1)
        self.assertEqual(unavailable["error"], "Colab is unavailable for now (HTTP 503).")
        self.assertIn("pick another machine", unavailable["action"])
        denied = self._call("assignments", json.dumps({"status": 401, "reason": None, "kind": "ColabRequestError"}), 1)
        self.assertEqual(denied["error"], "Colab returned HTTP 401.")
        self.assertEqual(denied["action"], "Refresh the Colab account in the pop-up, then retry.")
        declined = self._call("start-guarded", json.dumps({"status": 412, "reason": "capacity", "kind": "TooManyAssignmentsError"}), 1)
        self.assertIn("as many machines assigned as Colab allows", declined["error"])
        self.assertIn("HTTP 412", declined["error"])
        unnamed = self._call("assignments", "not json", 1)
        self.assertEqual(unnamed["error"], "Colab request failed. Check the Google connection and try again.")


class ResourceTests(TestCase):
    def test_counters_and_empty_gpu_sample(self):
        hw = compute_remote._colab_hardware({
            "memory": {"totalBytes": 80, "freeBytes": 60},
            "disks": [{"filesystem": {"label": "kernel", "totalBytes": 100, "usedBytes": 30}}],
            "gpus": [{"name": "NVIDIA L4", "memoryUsedBytes": 10, "memoryTotalBytes": 20,
                      "gpuUtilization": .37, "memoryUtilization": .83}],
        })
        self.assertEqual(hw["device_free_bytes"], 10)
        self.assertEqual(hw["gpu_utilization"], .37)
        self.assertEqual(hw["host_available_bytes"], 60)
        self.assertEqual(hw["disk_free_bytes"], 70)
        partial = {"memory": {"totalBytes": 80, "freeBytes": 50}, "gpus": []}
        with (patch.object(compute_remote, "_COLAB_PROBES", {}),
              patch.object(KernelLink, "execute", return_value=json.dumps(partial)) as execute):
            next_hw = compute_remote.probe({"provider": "colab", "resource": "fixture", "device": "cuda",
                                            "hardware": hw})
        execute.assert_called_once()
        self.assertEqual(next_hw["gpu"], "NVIDIA L4")
        self.assertEqual(next_hw["device_free_bytes"], 10)
        self.assertIsNone(next_hw["gpu_utilization"])
        self.assertEqual(next_hw["host_available_bytes"], 50)

    def test_idle_topics_are_published_once(self):
        with (TemporaryDirectory() as temp, patch.object(compute_remote, "FILE", Path(temp) / "compute.json"),
              patch.object(compute_remote, "_PUBLISHED", {}),
              patch("bistro_local.lean.state.publish") as publish):
            compute_remote.snapshot()
            compute_remote.snapshot()
            self.assertEqual([call.args[0] for call in publish.call_args_list], ["compute", "remote_machine"])


class BillingTests(TestCase):
    def setUp(self):
        temp = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.object(compute_remote, "FILE", Path(temp) / "compute.json"))
        self.enterContext(patch.object(compute_remote, "PROVIDERS", {}))
        self.enterContext(patch.object(compute_remote, "OFFERS", []))
        self.enterContext(patch.object(compute_remote, "_PUBLISHED", {}))
        self.enterContext(patch("bistro_local.lean.state.publish"))

    def test_lagging_balance_keeps_one_running_estimate(self):
        session = {"id": "fixture", "name": "Colab L4", "provider": "colab", "state": "ready",
                   "hardware": {}, "started": 100, "deadline": 800, "price_hr": 0,
                   "unit_cap": 3, "unit_balance": 100, "unit_price": .1,
                   "units_used": 0, "unit_rate": 3.6, "meter_at": 100}
        compute_remote._save({"sessions": [session]})
        with patch("bistro_local.compute_remote.time.time", return_value=115):
            before = compute_remote.snapshot(publish=False)["sessions"][0]
            with patch.object(compute_remote, "_colab_info", return_value=(100, 1.8)):
                compute_remote._meter("fixture")
            refreshed = compute_remote.snapshot(publish=False)["sessions"][0]
        self.assertAlmostEqual(before["units"], .015)
        self.assertEqual(refreshed["units"], before["units"])
        self.assertEqual(refreshed["units_used"], 0)
        with patch("bistro_local.compute_remote.time.time", return_value=125):
            after = compute_remote.snapshot(publish=False)["sessions"][0]
            machine = compute_remote.machine_status(after)
        self.assertAlmostEqual(after["units"], .020)
        self.assertEqual(machine["units"], after["units"])
        self.assertAlmostEqual(machine["cost_usd"], after["units"] * .1)

    def test_required_budget_is_announced_and_uses_the_shared_ledger(self):
        raw = {'paidComputeUnitsBalance': 100, 'subscriptionTier': 'SUBSCRIPTION_TIER_PRO',
               'eligibleAccelerators': [{'variant': 'GPU', 'models': ['T4', 'L4']}]}
        with (patch("bistro_local.colab_transport.cli_path", return_value=Path(sys.executable)),
              patch.object(compute_remote, "_ensure_monitor"),
              patch.object(compute_remote, "_colab_control", side_effect=[raw, []])):
            offers = {o["id"]: o for o in compute_remote.connect("colab")["offers"]}
        # Spending caps are optional and off by default: paid offers can be quoted directly.
        self.assertFalse(offers["colab:L4"]["requires_paid_budget"])
        self.assertFalse(offers["colab:T4"]["requires_paid_budget"])
        uncapped = compute_remote.quote({"target": "colab:L4"})
        self.assertEqual((uncapped["unit_cap"], uncapped["reserved_usd"], uncapped["caps_enabled"]), (0, 0.0, False))
        self.assertEqual(uncapped["minutes"], compute_remote.DEFAULT_UNCAPPED_MINUTES)
        # Turning caps on restores explicit unit-cap enforcement.
        compute_remote.dispatch("caps", {"set": {"caps_enabled": True, "colab_max_units": 0, "colab_usd_per_unit": 0}}, person=True)
        with self.assertRaisesRegex(ValueError, "compute-unit cap"):
            compute_remote.quote({"target": "colab:L4", "minutes": 10})
        compute_remote.dispatch("caps", {"set": {"caps_enabled": True, "colab_max_units": 3, "colab_usd_per_unit": .1}}, person=True)
        quote = compute_remote.quote({"target": "colab:L4", "minutes": 10})
        self.assertAlmostEqual(quote["reserved_usd"], .3)
        self.assertEqual(compute_remote.snapshot(publish=False)["caps"]["colab_max_units"], 3)

    def test_free_catalog_and_reservation_use_no_paid_units(self):
        raw = {'subscriptionTier': 0, 'paidComputeUnitsBalance': 0, 'consumptionRateHourly': .08,
               'eligibleAccelerators': [{'variant': 'GPU', 'models': ['T4']}, {'variant': 'TPU', 'models': ['V5E1']}],
               'freeCcuQuotaInfo': {'remainingTokens': '4187', 'nextRefillTimestampSec': '1779933256'}}
        account, offers = compute_remote._colab_catalog(raw)
        self.assertEqual(account['tier'], 'Free')
        self.assertEqual(account['free_quota']['remaining_tokens'], '4187')
        self.assertEqual(account['rate'], .08)
        self.assertEqual([o['id'] for o in offers], ['colab:cpu', 'colab:T4', 'colab:V5E1'])
        self.assertTrue(all(not o['requires_paid_budget'] for o in offers))
        self.assertEqual([o['notebook_only'] for o in offers], [True, False, True])
        compute_remote.OFFERS[:] = offers
        compute_remote.caps({'colab_max_units': 3, 'colab_usd_per_unit': .1})
        quote = compute_remote.quote({'target': 'colab:cpu', 'idle_minutes': 1})
        self.assertEqual((quote['unit_cap'], quote['idle_minutes'], quote['reserved_usd']), (0, 1, 0))
        self.assertEqual(quote['command'], ['colab', 'new', '-s', '<Bistro session>'])
        t4 = compute_remote.quote({'target': 'colab:T4', 'minutes': 30})
        self.assertEqual((t4['unit_cap'], t4['reserved_usd'], t4['free_only']), (0, 0, True))
        self.assertEqual(compute_remote._colab_command(offers[-1], 'name')[-2:], ['--tpu', 'V5E1'])

    def test_paid_catalog_uses_eligible_shapes_and_filters_unknown_models(self):
        raw = {'paidComputeUnitsBalance': 100, 'subscriptionTier': 0,
               'eligibleAccelerators': [{'variant': 'GPU', 'models': ['T4', 'L4', 'G4', 'A100', 'H100', 'UNKNOWN']},
                                        {'variant': 'TPU', 'models': ['V5E1', 'V6E1']}]}
        account, offers = compute_remote._colab_catalog(raw)
        self.assertEqual(account['tier'], 'Pay as you go')
        by_id = {o['id']: o for o in offers}
        self.assertTrue(all('colab:' + model + ':high-ram' in by_id for model in ('cpu', 'T4')))
        self.assertFalse(any('colab:' + model in by_id for model in ('L4:high-ram', 'G4:high-ram', 'A100:high-ram', 'H100:high-ram', 'V5E1:high-ram', 'UNKNOWN')))
        self.assertEqual((by_id['colab:G4']['memory_gb'], by_id['colab:A100']['memory_alt_gb']), (95.6, 80.0))
        self.assertEqual(compute_remote._colab_command(by_id['colab:T4:high-ram'], 'name')[-3:], ['--gpu', 'T4', '--high-mem'])
        self.assertEqual((by_id['colab:L4']['name'], by_id['colab:T4']['name']), ('Colab L4', 'Colab T4 · Standard'))
        self.assertEqual(compute_remote._colab_command(by_id['colab:L4'], 'name')[-2:], ['--gpu', 'L4'])

    def test_sync_ends_sessions_whose_machine_colab_released(self):
        live = {'id': 'gone', 'name': 'Colab T4 · Standard', 'provider': 'colab', 'state': 'ready', 'hardware': {},
                'started': 100, 'deadline': 9000, 'price_hr': 0, 'assignment_id': 'a' * 24, 'resource': 'bistro-gone'}
        kept = dict(live, id='kept', assignment_id='b' * 24, resource='bistro-kept')
        young = dict(live, id='young', assignment_id='c' * 24, resource='bistro-young', started=950)
        compute_remote._save({'sessions': [live, kept, young]})
        rows = [{'id': 'b' * 24, 'local_name': 'bistro-kept', 'accelerator': 'T4', 'shape': 'standard'}]
        with patch('bistro_local.compute_remote.time.time', return_value=1000):
            compute_remote._end_released(rows)
        state = {s['id']: s['state'] for s in compute_remote._load()['sessions']}
        self.assertEqual(state, {'gone': 'stopped', 'kept': 'ready', 'young': 'ready'})

    def test_idle_limit_validates_and_status_does_not_extend_it(self):
        self.assertEqual(compute_remote.snapshot(publish=False)['caps']['colab_idle_minutes'], 30)
        for bad in (-1, 1.5, 181, True):
            with self.assertRaises(ValueError):
                compute_remote.caps({'colab_idle_minutes': bad})
        compute_remote.caps({'colab_idle_minutes': 0})
        self.assertEqual(compute_remote.snapshot(publish=False)['caps']['colab_idle_minutes'], 0)
        compute_remote.caps({'colab_idle_minutes': 30})
        session = {'id': 'fixture', 'name': 'Colab L4', 'provider': 'colab', 'state': 'busy', 'price_hr': 0,
                   'hardware': {}, 'started': 100, 'deadline': 300, 'idle_minutes': 1, 'job': 'inference-fixture'}
        compute_remote._save({'sessions': [session]})
        with patch.object(compute_remote.time, 'time', return_value=120):
            row = compute_remote.snapshot(publish=False)['sessions'][0]
            self.assertEqual(row['idle_seconds_left'], 40)
            self.assertTrue(compute_remote._mark_activity('fixture', 'generate', begin=True))
            self.assertIsNone(compute_remote.snapshot(publish=False)['sessions'][0]['idle_seconds_left'])
        with patch.object(compute_remote.time, 'time', return_value=150):
            compute_remote._mark_activity('fixture', 'generate', done=True)
            self.assertEqual(compute_remote.snapshot(publish=False)['sessions'][0]['idle_seconds_left'], 60)
        with (patch.object(compute_remote.time, 'time', return_value=210),
              patch.object(compute_remote, 'stop') as release):
            self.assertFalse(compute_remote._mark_activity('fixture', 'late', begin=True))
            compute_remote._release_expired('fixture')
            self.assertEqual(compute_remote._get('fixture')['error'], 'Idle limit reached')
            release.assert_called_once_with('fixture')

    def test_uncapped_paid_session_meters_live_spend_without_stopping(self):
        session = {"id": "fixture", "name": "Colab L4", "provider": "colab", "state": "ready",
                   "hardware": {}, "started": 100, "deadline": 800, "price_hr": 0, "track_units": True,
                   "unit_cap": 0, "unit_balance": 887.58, "unit_price": .1,
                   "units_used": 0, "unit_rate": 1.8, "meter_at": 100}
        compute_remote._save({"sessions": [session]})
        with (patch("bistro_local.compute_remote.time.time", return_value=130),
              patch.object(compute_remote, "_colab_info", return_value=(887.50, 1.8)),
              patch.object(compute_remote, "stop") as stop):
            compute_remote._meter("fixture")
            row = compute_remote.snapshot(publish=False)["sessions"][0]
        stop.assert_not_called()
        self.assertAlmostEqual(row["units"], 0.08, places=4)
        self.assertAlmostEqual(row["cost_usd"], 0.008, places=4)

    def test_pending_request_does_not_inherit_another_machines_spend(self):
        session = {"id": "new", "name": "Colab A100", "provider": "colab", "state": "starting",
                   "assignment_request": "pending", "hardware": {}, "started": 100, "deadline": 9000,
                   "price_hr": 0, "track_units": True, "unit_balance": 50.0, "meter_balance": None,
                   "units_used": 0, "unit_rate": 0, "meter_at": 100}
        compute_remote._save({"sessions": [session]})
        with (patch.object(compute_remote.time, "time", return_value=200),
              patch.object(compute_remote, "_colab_info", return_value=(49.0, 2.73)) as billing):
            compute_remote._meter("new")
            billing.assert_not_called()
            pending = compute_remote.snapshot(publish=False)["sessions"][0]
            self.assertEqual(pending["units"], 0)

            compute_remote._update("new", assignment_id="a-new")
            compute_remote._meter("new")
            assigned = compute_remote.snapshot(publish=False)["sessions"][0]
            self.assertEqual(assigned["units"], 0)
            self.assertEqual(assigned["meter_balance"], 49.0)
            self.assertEqual(assigned["unit_rate"], 2.73)

    def test_two_live_machines_split_the_account_meter_by_rate(self):
        # Colab reports one balance and one rate for the account; two machines share them by units per hour.
        base = {"provider": "colab", "state": "ready", "hardware": {}, "started": 100, "deadline": 9000,
                "price_hr": 0, "track_units": True, "unit_cap": 0, "unit_balance": 50.0, "unit_price": .1,
                "units_used": 0, "unit_rate": 0, "meter_at": 100, "shape": "STANDARD"}
        l4 = dict(base, id="l4", name="Colab L4", accelerator="L4", assignment_id="a-l4")
        t4 = dict(base, id="t4", name="Colab T4", accelerator="T4", assignment_id="a-t4")
        compute_remote._save({"sessions": [l4, t4]})
        rates = {"L4": 1.8, "T4": 1.2}
        with (patch("bistro_local.compute_remote.time.time", return_value=200),
              patch.object(compute_remote, "_cu_hr", side_effect=lambda model, shape: (rates[model], "measured")),
              patch.object(compute_remote, "_colab_info", return_value=(49.7, 3.0)),
              patch.object(compute_remote, "stop") as stop):
            compute_remote._meter("l4")
            compute_remote._meter("t4")
            rows = {s["id"]: s for s in compute_remote._load()["sessions"]}
        stop.assert_not_called()
        self.assertAlmostEqual(rows["l4"]["units_used"], 0.18)
        self.assertAlmostEqual(rows["t4"]["units_used"], 0.12)
        self.assertAlmostEqual(rows["l4"]["unit_rate"], 1.8)
        self.assertAlmostEqual(rows["t4"]["unit_rate"], 1.2)
        # The next reading charges only the drop since each machine's own last reading.
        with (patch("bistro_local.compute_remote.time.time", return_value=300),
              patch.object(compute_remote, "_cu_hr", side_effect=lambda model, shape: (rates[model], "measured")),
              patch.object(compute_remote, "_colab_info", return_value=(49.6, 3.0))):
            compute_remote._meter("l4")
            rows = {s["id"]: s for s in compute_remote._load()["sessions"]}
        self.assertAlmostEqual(rows["l4"]["units_used"], 0.24)

    def test_account_meter_includes_assignments_started_outside_this_app(self):
        t4 = {"id": "t4", "provider": "colab", "state": "ready", "track_units": True,
              "assignment_id": "a-t4", "accelerator": "T4", "shape": "standard"}
        assignments = [{"id": "a-t4", "accelerator": "T4", "shape": "STANDARD"},
                       {"id": "a-l4", "accelerator": "L4", "shape": "STANDARD"}]
        rates = {("T4", "standard"): 1.32, ("L4", "single"): 2.73}
        with (patch.object(compute_remote, "_COLAB_ASSIGNMENTS", assignments),
              patch.object(compute_remote, "_cu_hr", side_effect=lambda *key: (rates[key], "measured")),
              patch.object(compute_remote, "RATES_FILE", compute_remote.FILE.with_name("rates.json"))):
            self.assertAlmostEqual(compute_remote._unit_share("t4", [t4]) * 4.05, 1.32)
            compute_remote._note_rate(2.73, [assignments[1]])
            self.assertEqual(compute_remote._measured_rates()["L4:single"]["cu_hr"], 2.73)

    def test_declined_assignment_ends_the_session_without_a_release(self):
        # A 412 means Colab allocated nothing; the session stops with Colab's reason instead of "release pending".
        session = {"id": "second", "name": "Colab T4", "provider": "colab", "state": "starting", "hardware": {},
                   "started": 100, "deadline": 9000, "price_hr": 0, "error": "", "target": "colab:T4", "resource": "bistro-second"}
        compute_remote._save({"sessions": [session]})
        declined = compute_remote.ColabError("Colab declined another machine (HTTP 412).", "Stop a machine, then retry.", refused=True)
        with (patch.object(compute_remote, "_managed_colab", side_effect=declined),
              patch.object(compute_remote, "stop") as stop):
            compute_remote._provision(dict(session))
        stop.assert_not_called()
        row = compute_remote._load()["sessions"][0]
        self.assertEqual(row["state"], "stopped")
        self.assertIn("HTTP 412", row["error"])

    def test_release_keeps_the_reason_the_machine_stopped(self):
        session = {"id": "l4", "name": "Colab L4", "provider": "colab", "state": "starting", "hardware": {},
                   "started": 100, "deadline": 9000, "price_hr": 0, "resource": "bistro-l4", "assignment_request": "r",
                   "error": "Colab is unavailable for now (HTTP 503). Retry in a few minutes."}
        compute_remote._save({"sessions": [session]})
        with (patch.object(compute_remote, "_managed_colab", side_effect=[{"released": False}, {"released": True}]),
              patch.object(compute_remote, "refresh_colab_after_release")):
            with self.assertRaises(RuntimeError):
                compute_remote.stop("l4")
            pending = compute_remote._load()["sessions"][0]
            self.assertEqual(pending["state"], "release_failed")
            self.assertIn("not confirmed release", pending["error"])
            compute_remote.stop("l4")
        row = compute_remote._load()["sessions"][0]
        self.assertEqual(row["state"], "stopped")
        self.assertIn("HTTP 503", row["error"])

    def test_badge_follows_the_chat_machine_and_names_the_others(self):
        base = {"provider": "colab", "state": "ready", "hardware": {}, "started": 100, "deadline": 9000, "price_hr": 0}
        compute_remote._save({"sessions": [dict(base, id="t4", name="Colab T4"), dict(base, id="l4", name="Colab L4")]})
        engine = {"topics": {"engine": {"remote": {"session_id": "t4"}}}}
        with (patch("bistro_local.lean.state.publish") as publish, patch("bistro_local.lean.state.read", return_value=engine)):
            compute_remote.snapshot()
        badge = next(c.args[1] for c in publish.call_args_list if c.args[0] == "remote_machine")
        self.assertEqual(badge["id"], "t4")
        self.assertEqual([o["name"] for o in badge["others"]], ["Colab L4"])

    def test_chat_and_training_share_session_and_unload_keeps_vm_alive(self):
        from bistro_local.engine import remote_runtime
        session = {"id": "shared", "name": "Colab T4", "provider": "colab", "state": "ready",
                   "resource": "bistro-shared", "hardware": {}, "started": 100, "deadline": time.time() + 600,
                   "price_hr": 0, "idle_minutes": 30, "last_compute_activity": time.time()}
        compute_remote._save({"sessions": [session]})
        inf = compute_remote.acquire_for_inference("shared")
        self.assertEqual(inf["state"], "ready")
        self.assertEqual(inf["job"], "inference-shared")
        # ATELIER can still acquire the same session while inference is attached.
        tr = compute_remote.acquire_for_job({"target": "colab:session/shared"}, "train-job-1")
        self.assertEqual(tr["state"], "busy")
        self.assertEqual(tr["job"], "train-job-1")
        compute_remote.release_job("shared", "train-job-1")
        self.assertEqual(compute_remote._get("shared")["state"], "ready")
        # Detaching inference unloads worker without stopping the machine.
        inf2 = compute_remote.acquire_for_inference("shared")
        t = remote_runtime.Transport(inf2)
        t.link = Mock()
        with (patch.object(t, "request", return_value=iter([("end", {"unloaded": True})])) as req,
              patch.object(compute_remote, "stop") as stop):
            t.detach(save_caches=False)
        req.assert_called_once_with("unload", {})
        stop.assert_not_called()
        self.assertEqual(compute_remote._get("shared")["state"], "ready")
        self.assertIsNone(compute_remote._get("shared")["job"])

    def test_hard_cap_countdown_is_not_an_idle_countdown(self):
        session = {'id': 'fixture', 'name': 'Colab L4', 'provider': 'colab', 'state': 'ready', 'price_hr': 0,
                   'hardware': {}, 'started': 100, 'deadline': 700, 'idle_minutes': 13}
        compute_remote._save({'sessions': [session]})
        with patch.object(compute_remote.time, 'time', return_value=276):
            row = compute_remote.snapshot(publish=False)['sessions'][0]
        self.assertEqual(row['seconds_left'], 424)
        self.assertIsNone(row['idle_seconds_left'])
        self.assertFalse(row['idle_active'])
        self.assertTrue(compute_remote._expired(session, 700))

    def test_loaded_stop_refreshes_host_rate_when_worker_confirms_release(self):
        from bistro_local.lean import server
        from bistro_local.ui_host import CLIENT

        session = {'id': 'fixture', 'name': 'Colab L4', 'provider': 'colab', 'state': 'ready', 'price_hr': 0,
                   'hardware': {}, 'started': 100, 'deadline': 700}
        compute_remote._save({'sessions': [session]})
        compute_remote.PROVIDERS['colab'] = {'id': 'colab', 'rate': 1.94}
        args = {'name': 'engine.remote_disconnect', 'args': {'session_id': 'fixture'}}

        def worker(*_):
            compute_remote._save({'sessions': [dict(session, state='stopped', ended=180)]})
            yield {'event': 'end', 'value': {}}

        live = [{'id': 'other-assignment', 'accelerator': 'NONE', 'shape': 'STANDARD'}]
        account = {'paidComputeUnitsBalance': 100, 'consumptionRateHourly': 1.94}
        for assignments, expected in [(live, 1.94), ([], 0.0)]:
            with (self.subTest(assignments=assignments), patch.object(CLIENT, 'rpc', side_effect=worker),
                  patch.object(compute_remote, '_COLAB_RELEASE_REFRESH', None),
                  patch.object(compute_remote, '_COLAB_ASSIGNMENTS', []),
                  patch.object(compute_remote, '_colab_control', side_effect=[account, assignments])):
                events = list(server.rpc_stream(args))
                self.assertEqual(events[-1]['event'], 'end', events)
                account_row = next(row for row in events[-1]['value']['providers'] if row['id'] == 'colab')
                self.assertEqual(account_row['rate'], expected)

    def test_reaper_can_release_a_starting_assignment_without_a_client_claim(self):
        session = {'id': 'fixture', 'name': 'Colab L4', 'provider': 'colab', 'state': 'starting', 'price_hr': 0,
                   'hardware': {}, 'started': 100, 'deadline': 800, 'idle_minutes': 1, 'resource': 'bistro-fixture',
                   'assignment_request': 'unique-request', 'assigning_until': 285, 'release_claim_until': 285,
                   'device': 'cuda', 'accelerator': 'L4', 'shape': 'single'}
        compute_remote._save({'sessions': [session]})
        with (patch.object(compute_remote.time, 'time', return_value=162),
              patch.object(compute_remote, '_colab_control', return_value={'released': True}) as control,
              patch.object(compute_remote, '_refresh_colab')):
            compute_remote._release_expired('fixture')
        self.assertEqual(compute_remote._get('fixture')['state'], 'stopped')
        control.assert_called_once_with('stop-managed', str(compute_remote.FILE), 'fixture', 'bistro-fixture',
                                        'unique-request', 'cuda', 'L4', 'single', timeout=85)

    def test_detached_watchdog_expires_an_abandoned_compute_lease(self):
        child = """
from bistro_local import compute_remote as C
release = C.FILE.with_name('released')
def provider(action, ledger, sid, *args, **kwargs):
    assert action == 'stop-managed' and sid == 'fixture'
    release.write_text(sid)
    return {'released': True}
C._colab_control = provider
C._refresh_colab = lambda: None
C._reap('fixture')
"""
        last = time.time() - 59.2
        session = {'id': 'fixture', 'name': 'Colab L4', 'provider': 'colab', 'state': 'busy', 'price_hr': 0,
                   'hardware': {}, 'started': last, 'last_compute_activity': last, 'deadline': last + 480,
                   'activity': {'abandoned-job': last + compute_remote.COLAB_ACTIVITY_LEASE}, 'idle_minutes': 1,
                   'resource': 'bistro-fixture', 'assignment_request': 'unique-request',
                   'device': 'cuda', 'accelerator': 'L4', 'shape': 'single'}
        compute_remote._save({'sessions': [session]})
        env = {**os.environ, 'BISTRO_SETTINGS_DIR': str(compute_remote.FILE.parent),
               'PYTHONPATH': str(Path(compute_remote.__file__).resolve().parents[1])}
        subprocess.run([sys.executable, '-B', '-c', child], env=env, check=True, timeout=5, start_new_session=True)
        released = compute_remote._get('fixture')
        self.assertEqual(compute_remote.FILE.with_name('released').read_text(), 'fixture')
        self.assertEqual((released['state'], released['error']), ('stopped', 'Idle limit reached'))
        self.assertGreaterEqual(released['ended'] - last, 60)

    def test_live_watchdog_releases_when_its_settings_are_lost(self):
        child = """
from bistro_local import compute_remote as C
from pathlib import Path
import json, sys, time
root = Path(sys.argv[1])
def provider(action, directory, **kwargs):
    assert action == 'stop-guarded' and Path(directory) == root/'guard'
    assert (Path(directory)/'endpoint').read_text() == 'exact-provider-endpoint'
    assert not C.FILE.exists() or C.FILE.read_text() == 'invalid JSON'
    (root/'released').write_text(json.dumps(time.time()))
    return {'released': True}
C._colab_control = provider
C._reap('fixture', str(root/'guard'))
"""
        for deadline_kind, damage in (('idle', 'delete'), ('hard', 'delete'), ('idle', 'corrupt')):
            with self.subTest(deadline=deadline_kind, damage=damage), TemporaryDirectory() as folder:
                root = Path(folder)
                guard = root / 'guard'
                settings = root / 'settings'
                ledger = settings / 'compute.json'
                guard.mkdir()
                now = time.time()
                due = now + 2
                last = due - 60 if deadline_kind == 'idle' else now
                row = {'id': 'fixture', 'provider': 'colab', 'state': 'busy', 'started': last,
                       'last_compute_activity': last, 'idle_minutes': 1,
                       'deadline': due if deadline_kind == 'hard' else now + 600,
                       'activity': {'job': now + 45} if deadline_kind == 'hard' else {},
                       'watchdog_dir': str(guard)}
                compute_remote.statefiles.write(ledger, {'sessions': [row]})
                compute_remote.statefiles.write(guard / 'session.json', row)
                (guard / 'endpoint').write_text('exact-provider-endpoint')
                env = {**os.environ, 'BISTRO_SETTINGS_DIR': str(settings),
                       'PYTHONPATH': str(Path(compute_remote.__file__).resolve().parents[1])}
                with subprocess.Popen([sys.executable, '-B', '-c', child, folder], env=env,
                                      start_new_session=True) as proc:
                    while not (guard / 'ready').exists() and proc.poll() is None and time.time() < due:
                        time.sleep(.02)
                    self.assertTrue((guard / 'ready').exists())
                    if damage == 'delete':
                        shutil.rmtree(settings)
                    else:
                        ledger.write_text('invalid JSON')
                    self.assertEqual(proc.wait(timeout=8), 0)
                self.assertGreaterEqual(json.loads((root / 'released').read_text()), due)
                self.assertFalse(guard.exists())
                if damage == 'delete':
                    self.assertFalse(settings.exists())


class ColabAccountTransportTests(TestCase):
    def test_falls_back_to_unfiltered_ccu_response_without_inventing_quota(self):
        primary = SimpleNamespace(status_code=403)
        legacy = SimpleNamespace(status_code=200, text=")]}'\n" + json.dumps({
            'currentBalance': 1.5, 'consumptionRateHourly': .2, 'eligibleGpus': ['T4', 'L4'],
            'eligibleTpus': ['V5E1'], 'ineligibleGpus': ['H100'], 'token': 'must never appear',
        }))
        session = Mock()
        session.get.side_effect = [primary, legacy]
        state = SimpleNamespace(client=SimpleNamespace(session=session))
        self.assertEqual(_account(state), {'paidComputeUnitsBalance': 1.5, 'consumptionRateHourly': .2,
            'eligibleAccelerators': [{'variant': 'GPU', 'models': ['T4', 'L4']}, {'variant': 'TPU', 'models': ['V5E1']}]})
        self.assertEqual(session.get.call_args.kwargs['params'], {'authuser': '0'})
        self.assertNotIn('X-Colab-Tunnel', session.get.call_args.kwargs['headers'])

    def test_existing_adc_is_pinned_when_cli_keyring_is_unavailable(self):
        class AuthProvider(Enum):
            OAUTH2 = 'oauth2'
            ADC = 'adc'

        account = {'paidComputeUnitsBalance': 12.0}
        with (patch.dict(sys.modules, {'colab_cli.auth': SimpleNamespace(AuthProvider=AuthProvider)}),
              patch('bistro_local.colab_transport._saved_auth', return_value=None),
              patch('bistro_local.colab_transport._state', side_effect=lambda provider: provider) as state,
              patch('bistro_local.colab_transport._account', side_effect=[ConnectionLost(), account]),
              patch('bistro_local.colab_transport._remember_auth') as remember):
            self.assertEqual(_connect_account(), account)
        self.assertEqual([call.args[0] for call in state.call_args_list], [AuthProvider.OAUTH2, AuthProvider.ADC])
        remember.assert_called_once_with(AuthProvider.ADC)

    def test_browser_login_exposes_only_state_on_its_receipt_pipe(self):
        import typer

        consent = 'https://accounts.google.com/o/oauth2/v2/auth?state=fixture'

        def own_flow(_):
            typer.echo('A CLI diagnostic that must stay private')
            typer.echo(consent)
            self.assertEqual(input('Authorization code'), 'one-time-fixture')
            return 'credential-sentinel'

        auth = SimpleNamespace(_run_remote_flow=own_flow)
        auth.get_credentials = lambda: auth._run_remote_flow({})
        output = StringIO()
        with (patch.dict(sys.modules, {'colab_cli': SimpleNamespace(auth=auth)}),
              patch('sys.stdin', StringIO('one-time-fixture\n')),
              patch('webbrowser.open', return_value=True) as browser, redirect_stdout(output)):
            _login(check_existing=False)
        browser.assert_called_once_with(consent)
        self.assertEqual(output.getvalue(), 'code\ncomplete\n')

    def test_release_recovers_exact_request_and_waits_for_provider_confirmation(self):
        class Assignment:
            endpoint = 'exact-endpoint'

        class ColabRequestError(Exception):
            pass

        store = Mock()
        store.get.return_value = None  # the allocation reached Colab before the local receipt was written
        client = Mock()
        client._get_assignment.return_value = Assignment()
        other = SimpleNamespace(endpoint='other-endpoint')
        client.list_assignments.side_effect = [[Assignment()], [other], [Assignment(), other], [other], [other]]
        modules = {'colab_cli.client': SimpleNamespace(Assignment=Assignment, ColabRequestError=ColabRequestError),
                   'colab_cli.runtime': SimpleNamespace(ColabRuntime=Mock())}
        with (patch.dict(sys.modules, modules), patch('bistro_local.colab_transport.time.sleep') as wait):
            result = _release(SimpleNamespace(store=store, client=client), name='fixture',
                              request='895f47f7-6148-45d7-9260-eacfc1450922', spec=('GPU', 'L4', None))
        self.assertEqual(result, {'released': True})
        client.unassign.assert_called_once_with('exact-endpoint')
        self.assertEqual(client.list_assignments.call_count, 5)
        self.assertEqual(client._get_assignment.call_args.args[1:], ('GPU', 'L4', None))
        self.assertEqual([call.args[0] for call in wait.call_args_list], [.5, 1, 2, 4])


class SetupTests(TestCase):
    def test_only_selected_features_request_additional_wheels(self):
        inference = remote_env.inference_requirements({"backend": "torch-cuda", "kv": {"format": "torch-affine-k8-v4"}})
        self.assertFalse({"datasets", "trl", "pytorch-optimizer", "optimum-quanto"} & inference.keys())
        self.assertIn("optimum-quanto", remote_env.inference_requirements({"backend": "torch-cuda"}, "quanto_int4"))
        self.assertIn("optimum-quanto", remote_env.inference_requirements({"backend": "torch-cuda", "kv": {"format": "quanto-4"}}))
        training = remote_env.training_requirements({"optimizer": "torch_adamw", "adapter": "lora"})
        self.assertIn("trl", training)
        self.assertNotIn("pytorch-optimizer", training)
        self.assertNotIn("optimum-quanto", training)
        self.assertIn("pytorch-optimizer", remote_env.training_requirements({"optimizer": "muon"}))
        self.assertIn("optimum-quanto", remote_env.training_requirements({"adapter": "qlora4"}))
        self.assertEqual(remote_env.missing({"transformers": "5.22", "peft": None, "psutil": None},
                                           {"transformers": "5.22.1", "psutil": "5.9.5"}.get), ["peft"])

    def test_job_environment_is_restored_after_launch(self):
        from bistro_local.train import remote

        def execute(code):
            exec(code, {"observed": observed})
            return "ready"

        link = Mock()
        link.execute.side_effect = execute
        observed = []
        with patch.dict(os.environ, {"HF_TOKEN": "previous-fixture"}), patch.object(remote, "_token", return_value="job-fixture"):
            result = remote._cx(None, link, "observed.append(os.environ['HF_TOKEN'])", env=True)
            self.assertEqual(os.environ["HF_TOKEN"], "previous-fixture")
        self.assertEqual(observed, ["job-fixture"])
        self.assertEqual(result, "ready")

    def test_colab_recovers_a_truncated_archive_before_registering_it(self):
        from bistro_local.train import remote

        with TemporaryDirectory() as scratch:
            base = Path(scratch)
            vm, job, output = (base / name for name in ('vm', 'job', 'output'))
            for folder in (vm, job, output):
                folder.mkdir()
            source = vm / 'merged'
            source.mkdir()
            content = os.urandom(5 << 20)
            (source / 'model.safetensors').write_bytes(content)

            def execute(_job, _link, code, **_):
                with redirect_stdout(StringIO()) as out:
                    exec(code.replace('/content/', str(vm) + '/'), {})
                return out.getvalue()

            def truncated(_action, _name, _remote, local, **_):
                Path(local).write_bytes(b'incomplete')

            def download(args, **_):
                src = Path(args[-2].replace('/content/', str(vm) + '/'))
                Path(args[-1]).write_bytes(src.read_bytes())

            popen = subprocess.Popen

            def launch(*args, **kwargs):
                child = popen(*args, **kwargs)
                self.addCleanup(child.wait, 5)
                return child

            with (patch.object(subprocess, 'Popen', side_effect=launch),
                  patch.object(remote, '_cx', side_effect=execute),
                  patch.object(compute_remote, '_colab_control', side_effect=truncated),
                  patch.object(compute_remote, '_command', side_effect=download) as chunks):
                remote._colab_artifact(job, None, 'fixture', str(source), output)
            self.assertEqual(chunks.call_count, 2)
            self.assertEqual(sha256((output / 'model.safetensors').read_bytes()).digest(), sha256(content).digest())
            self.assertEqual(list(job.iterdir()), [])
