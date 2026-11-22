"""State topics: a blocked reader wakes on publish, only changed topics return, the timeout returns promptly."""
from __future__ import annotations

import threading
import time

from bistro_local.lean import state


def test_wakes_on_publish():
    v0 = state.read(["t1"])["v"]
    got = {}
    t = threading.Thread(target=lambda: got.update(r=state.read(["t1"], v0, 10)))
    t.start()
    time.sleep(0.3)
    assert t.is_alive()
    t0 = time.monotonic()
    state.publish("t1", {"a": 1})
    t.join(2)
    assert not t.is_alive() and time.monotonic() - t0 < 0.5
    assert got["r"]["topics"] == {"t1": {"a": 1}}


def test_only_changed_topics():
    state.publish("t2", 1)
    v = state.publish("t3", 2)
    state.publish("t2", 3)
    assert state.read(["t2", "t3"], v) == {"v": v + 1, "topics": {"t2": 3}}
    assert state.read(["t3"], v)["topics"] == {}


def test_timeout_returns_promptly():
    v = state.read()["v"]
    t0 = time.monotonic()
    r = state.read(["nothing"], v, 0.4)
    assert 0.35 < time.monotonic() - t0 < 0.7 and r["topics"] == {}
    assert state.MAX_WAIT == 25.0
