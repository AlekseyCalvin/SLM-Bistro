"""`python -m bistro_local.train` — run, check and inspect training jobs from a shell, an agent or a remote machine.

  run <job_dir>                      execute <job_dir>/spec.json (NDJSON events on stdout)
  check <spec.json>                  fill defaults, print errors and warnings
  inspect <dataset> [subset] [split] what the data is and which methods it feeds
  targets [--refresh]                devices this machine can train on
  methods                            the method registry as JSON
  arena '<json>'                     current optimizer vs AdamW (fw, spec, surface, steps) → numeric trajectories
  schedules '<json>'                 every scheduler's learning-rate curve, read from the scheduler itself (steps, warmup)
"""
from __future__ import annotations

import json
import sys


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd == "run":
        from .runner import main as run
        return run(rest[0])
    if cmd == "check":
        from .spec import check
        s, err, warn = check(json.load(open(rest[0])))
        print(json.dumps({"errors": err, "warnings": warn, "spec": s}, indent=1, default=str))
        return 1 if err else 0
    if cmd == "arena":
        a = json.loads(rest[0] if rest else "{}")
        from .arena import run
        print(json.dumps(run(a), allow_nan=False))
        return 0
    if cmd == "schedules":
        from .schedules import curves
        print(json.dumps(curves(json.loads(rest[0] if rest else "{}"))))
        return 0
    if cmd == "inspect":
        from .data import inspect
        print(json.dumps(inspect(*rest[:3]), indent=1, default=str, ensure_ascii=False))
        return 0
    if cmd == "targets":
        from .backends import probe
        print(json.dumps(probe(refresh="--refresh" in rest), indent=1))
        return 0
    if cmd == "methods":
        from .methods import catalog
        print(json.dumps(catalog(), indent=1, default=str))
        return 0
    print(f"unknown command {cmd}\n{__doc__}")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
