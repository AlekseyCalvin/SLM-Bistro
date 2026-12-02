"""Two Colab machines started from the pop-up at once: each keeps its own launch state, and only the newest
launch writes to the load timeline (compute_launch.py)."""
from __future__ import annotations

from unittest import TestCase
from unittest.mock import patch

from bistro_local import compute_launch as L


class TwoLaunchesTests(TestCase):
    def setUp(self):
        self.enterContext(patch.object(L, "_LAUNCHES", {}))
        self.enterContext(patch.object(L, "_CURRENT", ""))
        self.sessions: list[dict] = []
        self.progress = self.enterContext(patch.object(L, "progress"))
        self.enterContext(patch.object(L.threading, "Thread"))
        self.enterContext(patch.object(L.C, "quote", side_effect=lambda ask, fresh=True: {
            "offer": {"name": ask["target"].split(":")[1], "provider": "colab"}, "minutes": 60, "reserved_usd": 0}))
        self.enterContext(patch.object(L.C, "snapshot", side_effect=lambda publish=False: {"sessions": list(self.sessions)}))

        def start(params):
            self.sessions.append({"id": "s%d" % (len(self.sessions) + 1), "state": "starting"})
            return {"sessions": list(self.sessions)}
        self.enterContext(patch.object(L.C, "start", side_effect=start))

    def test_second_launch_runs_beside_the_first(self):
        first = L.launch({}, {"target": "colab:L4", "model": "org/train-base"})
        second = L.launch({}, {"target": "colab:T4", "model": "org/chat-model"})
        self.assertEqual((first["id"], second["id"]), ("s1", "s2"))
        self.assertEqual(L.state({}, {"id": "s1"})["model"], "org/train-base")
        self.assertEqual(L.state({}, {})["model"], "org/chat-model")
        self.assertEqual(set(L.state({}, {})["launches"]), {"s1", "s2"})

    def test_only_the_newest_launch_writes_the_load_timeline(self):
        L.launch({}, {"target": "colab:L4", "model": "org/train-base"})
        L.launch({}, {"target": "colab:T4", "model": "org/chat-model"})
        self.progress.reset_mock()
        ready = {"state": "ready", "hardware": {"gpu": "NVIDIA L4", "memory_gb": 22.5}}
        with patch.object(L.C, "_get", return_value=ready):
            L._watch("s1", "org/train-base", "L4")
        self.progress.stage.assert_not_called()
        self.progress.carry.assert_not_called()
        self.assertEqual(L.state({}, {"id": "s1"})["state"], "ready")
        with patch.object(L.C, "_get", return_value=dict(ready, hardware={"gpu": "Tesla T4"})):
            L._watch("s2", "org/chat-model", "T4")
        self.progress.carry.assert_called_once_with("org/chat-model")

    def test_a_refusal_reaches_the_load_timeline_with_colab_next_step(self):
        L.launch({}, {"target": "colab:L4", "model": "org/chat-model"})
        stopped = {"state": "stopped", "error": "Colab is unavailable for now (HTTP 503). Retry in a few minutes.",
                   "error_action": "Retry in a few minutes."}
        with patch.object(L.C, "_get", return_value=stopped):
            L._watch("s1", "org/chat-model", "L4")
        err = self.progress.failure.call_args.args[0]
        self.assertEqual(str(err), "Colab is unavailable for now (HTTP 503).")
        self.assertEqual(err.action, "Retry in a few minutes.")
        self.assertEqual(L.state({}, {"id": "s1"})["state"], "failed")
