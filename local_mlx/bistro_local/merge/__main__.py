"""Command line for ATHANOR, for people and for CLI agents (Claude Code, Codex, …) that program weights the way the
iWSP harness does: read the map, write a program, run it, read the scores, revise.

  python -m bistro_local.merge catalog
  python -m bistro_local.merge map   BASE [--norms]
  python -m bistro_local.merge check BASE PROGRAM_FILE
  python -m bistro_local.merge edit  BASE PROGRAM_FILE --name NAME [--donor D] [--concepts FILE.json]
                                     [--goal "prompt" …] [--keep "prompt" …]
  python -m bistro_local.merge merge SPEC.json --name NAME
  python -m bistro_local.merge agent BASE --llm openrouter:… --goal-text "…" --goal "prompt" … --name NAME

`edit`, `merge` and `agent` run as jobs (the page lists them too) and print each event as a JSON line until done.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def _follow(job: str) -> int:
    from . import jobs
    off, code = 0, 0
    while True:
        r = jobs.events(job, off)
        off = r["offset"]
        for e in r["events"]:
            print(json.dumps(e, default=str), flush=True)
            if e["kind"] in ('error', 'stopped'):
                code = 1
        if not r["running"] and not r["events"]:
            return code
        time.sleep(1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bistro_local.merge")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("catalog")
    p = sub.add_parser('plan'); p.add_argument('spec')
    j = sub.add_parser('job'); j.add_argument('id'); j.add_argument('--since', type=int, default=0)
    sub.add_parser('history')
    s = sub.add_parser('stop'); s.add_argument('id')
    m = sub.add_parser("map"); m.add_argument("base"); m.add_argument("--norms", action="store_true")
    c = sub.add_parser("check"); c.add_argument("base"); c.add_argument("program")
    e = sub.add_parser("edit"); e.add_argument("base"); e.add_argument("program"); e.add_argument("--name", required=True)
    e.add_argument("--donor", action="append", default=[]); e.add_argument("--concepts")
    e.add_argument("--goal", action="append", default=[]); e.add_argument("--keep", action="append", default=[])
    e.add_argument("--max-new-tokens", type=int, default=80)
    g = sub.add_parser("merge"); g.add_argument("spec"); g.add_argument("--name", required=True)
    a = sub.add_parser("agent"); a.add_argument("base"); a.add_argument("--llm", required=True); a.add_argument("--goal-text", required=True)
    a.add_argument("--goal", action="append", default=[]); a.add_argument("--keep", action="append", default=[])
    a.add_argument("--rounds", type=int, default=6); a.add_argument("--name", required=True); a.add_argument("--donor", action="append", default=[])
    x = ap.parse_args(argv)

    if x.cmd == "catalog":
        from . import mk
        print(json.dumps(mk.catalog()))
        return 0
    from . import api, jobs, wsl
    if x.cmd == 'plan':
        from . import mk
        print(json.dumps(mk.config(json.loads(sys.stdin.read() if x.spec == '-' else Path(x.spec).read_text())))); return 0
    if x.cmd in ('job', 'history', 'stop'):
        result = jobs.events(x.id, x.since) if x.cmd == 'job' else {'jobs':jobs.listing()} if x.cmd == 'history' else jobs.stop(x.id)
        print(json.dumps(result)); return 0
    if x.cmd == "map":
        print(json.dumps(wsl.weight_map(wsl.resolve(x.base), norms=x.norms), indent=1))
        return 0
    if x.cmd == "check":
        result = api.check({}, {"base": x.base, "program": Path(x.program).read_text()})
        print(json.dumps(result, indent=1))
        return 0 if result['ok'] else 1
    if x.cmd == "edit":
        spec = {"kind": "edit", "name": x.name, "base": x.base, "donors": x.donor, "program": Path(x.program).read_text(),
                "concepts": json.loads(Path(x.concepts).read_text()) if x.concepts else {},
                "goal_prompts": x.goal, "keep_prompts": x.keep, "max_new_tokens": x.max_new_tokens}
    elif x.cmd == "merge":
        spec = {"kind": "merge", "name": x.name, "merge": json.loads(Path(x.spec).read_text())}
    else:
        spec = {"kind": "agent", "name": x.name, "base": x.base, "donors": x.donor, "llm": x.llm, "goal": x.goal_text,
                "goal_prompts": x.goal, "keep_prompts": x.keep, "rounds": x.rounds}
    return _follow(jobs.start(spec)["job"])


if __name__ == "__main__":
    sys.exit(main())
