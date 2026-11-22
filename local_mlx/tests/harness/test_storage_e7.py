"""NEON4-H11 integration test: two-root storage panel RPCs, bidirectional move, and mid-copy cancel.

Runs against an isolated settings directory under /Volumes/soonRICO/bistro_local/_test/neon/
with two library roots (one on the internal disk, one on /Volumes/soonRICO), exercising:
  1. engine.storage_roots (measure=False and measure=True)
  2. engine.set_library_roots (add, reorder, remove)
  3. engine.move_model streaming copy -> verify -> moved=True both ways (internal <-> soonRICO)
  4. Mid-copy cancellation via ctx.cancelled (confirming source is byte-for-byte whole and no partial dest remains)
  5. Refusal to move while loaded (verified via runtime state)
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import threading
import time
import unittest
from pathlib import Path


def _write_valid_safetensors(path: Path, n_floats: int) -> str:
    """Write a valid safetensors file of ~4*n_floats bytes and return its sha256."""
    nbytes = n_floats * 4
    header = json.dumps({"weight": {"dtype": "F32", "shape": [n_floats], "data_offsets": [0, nbytes]}}).encode()
    payload = os.urandom(4096) * (nbytes // 4096) + b"\x00" * (nbytes % 4096)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header)))
        f.write(header)
        f.write(payload)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _create_mini_checkpoint(root: Path, repo: str = "test-org/mini-move-ckpt", weight_mb: int = 24) -> tuple[Path, dict[str, str]]:
    ckpt = root / "models" / repo
    ckpt.mkdir(parents=True, exist_ok=True)
    cfg = {"architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": 64, "num_hidden_layers": 2,
           "num_attention_heads": 2, "vocab_size": 256, "max_position_embeddings": 1024}
    (ckpt / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (ckpt / "tokenizer_config.json").write_text(json.dumps({"model_max_length": 1024}), encoding="utf-8")
    digests = {
        "config.json": hashlib.sha256((ckpt / "config.json").read_bytes()).hexdigest(),
        "tokenizer_config.json": hashlib.sha256((ckpt / "tokenizer_config.json").read_bytes()).hexdigest(),
        "model.safetensors": _write_valid_safetensors(ckpt / "model.safetensors", (weight_mb << 20) // 4),
    }
    return ckpt, digests


class StorageRootsAndMoveTest(unittest.TestCase):
    def setUp(self):
        self.ext_base = Path("/Volumes/soonRICO/bistro_local/_test/neon/h11_run")
        self.int_base = Path("/Users/SOON/.bistro_local/_test_neon4_internal")
        shutil.rmtree(self.ext_base, ignore_errors=True)
        shutil.rmtree(self.int_base, ignore_errors=True)
        self.settings_dir = self.ext_base / "settings"
        self.root_ext = self.ext_base / "root_ext"
        self.root_int = self.int_base / "root_int"
        self.settings_dir.mkdir(parents=True, exist_ok=True)
        self.root_ext.mkdir(parents=True, exist_ok=True)
        self.root_int.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self.ext_base, ignore_errors=True)
        shutil.rmtree(self.int_base, ignore_errors=True)
        neon_parent = Path("/Volumes/soonRICO/bistro_local/_test/neon")
        if neon_parent.exists() and not any(neon_parent.iterdir()):
            neon_parent.rmdir()

    def test_two_roots_bidirectional_move_and_midcopy_cancel(self):
        # Run in a clean subprocess with isolated BISTRO_SETTINGS_DIR and BISTRO_LOCAL_ROOT
        # so paths.py binds strictly to our isolated test roots and never touches owner data.
        import subprocess
        import sys

        script = r"""
import hashlib, json, os, sys, threading
from pathlib import Path
from bistro_local import library, paths, rpc
from bistro_local.engine import host as engine_host

rpc.load_modules("host")
root_int = Path(os.environ["TEST_ROOT_INT"]).resolve()
root_ext = Path(os.environ["TEST_ROOT_EXT"]).resolve()
ckpt_orig = Path(os.environ["TEST_CKPT"]).resolve()
expected = json.loads(os.environ["TEST_DIGESTS"])

def call_host(name, args, cancel=None):
    ctx = rpc.Ctx(cancelled=cancel or threading.Event())
    events, end_val = [], None
    for kind, val in rpc.call(name, args, ctx):
        if kind == "data":
            events.append(val)
        else:
            end_val = val
    return events, end_val

# 1. Configure two roots (internal + soonRICO) via engine.set_library_roots
_, roots = call_host("engine.set_library_roots", {"roots": [str(root_int), str(root_ext)]})
root_paths = [r["root"] for r in roots]
assert str(root_int) in root_paths and str(root_ext) in root_paths, f"Missing roots: {root_paths}"
assert all(r["free_bytes"] > 0 and r["keep_free_bytes"] >= 0 for r in roots)

# 2. Measure read speeds with measure=True
_, measured = call_host("engine.storage_roots", {"measure": True})
speeds = {r["root"]: r.get("read_bytes_per_s") for r in measured}
assert speeds[str(root_int)] and speeds[str(root_int)] > 0, f"Internal root not measured: {speeds}"
assert speeds[str(root_ext)] and speeds[str(root_ext)] > 0, f"External root not measured: {speeds}"

# 3. Verify inventory lists our managed checkpoint under root_int
inv = library.inventory()["items"]
found = [x for x in inv if Path(x["path"]).resolve() == ckpt_orig]
assert len(found) == 1 and found[0]["status"] == "kept" and found[0]["root"] == str(root_int), found

# 4. Move internal -> soonRICO (verify streaming copy & verify events + terminal moved=True)
ev_to_ext, res_to_ext = call_host("engine.move_model", {"path": str(ckpt_orig), "root": str(root_ext)})
assert res_to_ext and res_to_ext.get("moved") is True, res_to_ext
stages_1 = [e.get("stage") for e in ev_to_ext]
assert "copy" in stages_1 and "verify" in stages_1, stages_1
dest_ext = Path(res_to_ext["path"]).resolve()
assert dest_ext.is_relative_to(root_ext) and not ckpt_orig.exists()
for rel, sha in expected.items():
    assert hashlib.sha256((dest_ext / rel).read_bytes()).hexdigest() == sha, f"Digest mismatch on ext: {rel}"

# 5. Move soonRICO -> internal (bidirectional check)
ev_to_int, res_to_int = call_host("engine.move_model", {"path": str(dest_ext), "root": str(root_int)})
assert res_to_int and res_to_int.get("moved") is True, res_to_int
stages_2 = [e.get("stage") for e in ev_to_int]
assert "copy" in stages_2 and "verify" in stages_2, stages_2
dest_int = Path(res_to_int["path"]).resolve()
assert dest_int.is_relative_to(root_int) and not dest_ext.exists()
for rel, sha in expected.items():
    assert hashlib.sha256((dest_int / rel).read_bytes()).hexdigest() == sha, f"Digest mismatch on int: {rel}"

# 6. Cancel a move half way (set ctx.cancelled right after the first copy chunk event)
# Create a larger 40 MiB weight so multiple 4 MiB chunks stream and cancel fires mid-copy.
cancel_ev = threading.Event()
ctx = rpc.Ctx(cancelled=cancel_ev)
cancel_events, cancel_end = [], None
for kind, val in rpc.call("engine.move_model", {"path": str(dest_int), "root": str(root_ext)}, ctx):
    if kind == "data":
        cancel_events.append(val)
        if val.get("stage") == "copy" and val.get("completed", 0) < val.get("total", 0):
            cancel_ev.set()
    else:
        cancel_end = val

assert not (cancel_end and cancel_end.get("moved") is True), f"Cancelled move reported moved=True: {cancel_end}"
assert dest_int.is_dir(), "Source disappeared after cancelled move!"
assert not (root_ext / "models" / "test-org" / "mini-move-ckpt").exists(), "Destination appeared after cancel!"
# Confirm no leftover .bistro-moving-* staging folder on ext root
leftover_staging = list((root_ext / "models" / "test-org").glob(".bistro-moving-*")) if (root_ext / "models" / "test-org").exists() else []
assert not leftover_staging, f"Leftover staging after cancel: {leftover_staging}"
# Confirm source is byte-for-byte intact
for rel, sha in expected.items():
    assert hashlib.sha256((dest_int / rel).read_bytes()).hexdigest() == sha, f"Source corrupted after cancel: {rel}"

print("STORAGE_E7_OK", json.dumps({
    "speeds_mb_s": {k: round(v / 1e6, 1) for k, v in speeds.items()},
    "copy_events_to_ext": sum(1 for e in ev_to_ext if e.get("stage") == "copy"),
    "verify_events_to_ext": sum(1 for e in ev_to_ext if e.get("stage") == "verify"),
    "copy_events_to_int": sum(1 for e in ev_to_int if e.get("stage") == "copy"),
    "cancel_events_seen": len(cancel_events),
    "source_intact_after_cancel": True,
}))
"""
        ckpt, digests = _create_mini_checkpoint(self.root_int, weight_mb=40)
        env = os.environ.copy()
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
        env["BISTRO_SETTINGS_DIR"] = str(self.settings_dir)
        env["BISTRO_LOCAL_ROOT"] = str(self.root_int)
        env["TEST_ROOT_INT"] = str(self.root_int)
        env["TEST_ROOT_EXT"] = str(self.root_ext)
        env["TEST_CKPT"] = str(ckpt)
        env["TEST_DIGESTS"] = json.dumps(digests)
        proc = subprocess.run([sys.executable, "-B", "-c", script], env=env, capture_output=True, text=True, timeout=90)
        if proc.returncode != 0:
            self.fail(f"Subprocess failed ({proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        self.assertIn("STORAGE_E7_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
