"""`python -m bistro_local.evals` — run, check and inspect benchmark jobs from a shell, an agent or a remote machine.

  run <job_dir>              execute <job_dir>/spec.json (NDJSON events on stdout)
  check <spec.json>          fill defaults, print errors and warnings
  tasks                      the task catalog as JSON
  fetch <name> [--save]      pull a task from the lm-evaluation-harness repository
  scan "<line>" | --canon    scan a line of verse; --canon prints the confusion table on well-known lines
  selftest                   scoring checked on hand-made rows with fake models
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
    if cmd == "tasks":
        from .tasks import catalog
        print(json.dumps(catalog(), indent=1, default=str, ensure_ascii=False))
        return 0
    if cmd == "fetch":
        from .tasks import fetch
        print(json.dumps(fetch(rest[0], save="--save" in rest), indent=1, default=str, ensure_ascii=False))
        return 0
    if cmd == "scan":
        from . import canon, meter
        if "--canon" in rest:
            r = canon.confusion()
            h = canon.confusion(canon.HELD_OUT)
            print(json.dumps({"canon": r, "held_out": h, "dictionary": meter.status()}, indent=1))
            return 0
        print(json.dumps(meter.scan_text(" ".join(rest).replace(" / ", "\n")), indent=1))
        return 0
    if cmd == "selftest":
        from .selftest import main as st
        return st()
    print(f"unknown command {cmd}\n{__doc__}")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
