"""Atomic receipt for the loaded inference bundle, readable without the runtime."""
from __future__ import annotations

import os

import psutil

from .. import paths, progress, statefiles


def read():
    idle = dict(loaded=False, repo="", name="", backend="", precision="", dtype="", quantization="", context=None, kv={}, memory={}, spec=None,
                path="", execution={}, effective={}, remote=None)
    value = statefiles.read(paths.SETTINGS_DIR / "engine-state.json")
    try:
        if value.get("loaded") and psutil.Process(value["pid"]).create_time() == value["created"]:
            if value.get("remote"):
                from ..compute_remote import inference_targets
                target = next((row for row in inference_targets() if row['id'] == value['backend']), None)
                if target:
                    if not value['remote'].get('label'):
                        value['remote']['label'] = target['label'].removesuffix(' · Standard')
                    return {k: value.get(k, idle[k]) for k in idle}
                return idle
            legacy = statefiles.read(paths.SETTINGS_DIR / "inference-runtime.json")
            # the legacy file names the resolved folder, the receipt the Hub id; either one is the same model
            if not legacy or legacy.get("pid") != value["pid"] or (
                    legacy.get("status") == "loaded" and legacy.get("repo") in (value["repo"], value.get("path"))):
                return {k: value.get(k, idle[k]) for k in idle}
    except (psutil.Error, KeyError, ValueError):
        pass
    return idle


def write(value):
    proc = psutil.Process(os.getpid())
    statefiles.write(paths.SETTINGS_DIR / "engine-state.json",
                     dict(value, pid=proc.pid, created=proc.create_time()))
    progress.publish("engine", value)
    return value
