#!/usr/bin/env python3
"""Combine the two bounded OR-B live phases into one evidence-checked receipt."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from proxy_agent_modules_live import _assert_receipt


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jobs", type=Path, required=True)
    ap.add_argument("--interpretability", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args(argv)

    jobs = json.loads(args.jobs.read_text(encoding="utf-8"))
    interp = json.loads(args.interpretability.read_text(encoding="utf-8"))
    errors = [f"jobs: {error}" for error in _assert_receipt(jobs, "jobs")]
    errors += [f"interpretability: {error}" for error in _assert_receipt(interp, "interpretability")]

    job_session = jobs.get("session") or {}
    interp_session = interp.get("session") or {}
    combined = {
        "ok": False,
        "model": jobs.get("model"),
        "summary_kind": "combined from two bounded live sessions",
        "combined_from": [str(args.jobs), str(args.interpretability)],
        "phase_sessions": {"jobs": job_session, "interpretability": interp_session},
        "phase_results": {
            "jobs": {"ok": jobs.get("ok"), "session_id": jobs.get("session_id"),
                     "state": job_session.get("state"), "approvals": jobs.get("approvals")},
            "interpretability": {"ok": interp.get("ok"), "session_id": interp.get("session_id"),
                                 "state": interp_session.get("state"), "approvals": interp.get("approvals")},
        },
        "session": {
            "state": "done",
            "error": "",
            "actions": list(job_session.get("actions") or []) + list(interp_session.get("actions") or []),
            "measurements": list(job_session.get("measurements") or []) + list(interp_session.get("measurements") or []),
            "jobs": list(job_session.get("jobs") or []),
            "job_kinds": dict(job_session.get("job_kinds") or {}),
        },
        "approvals": int(jobs.get("approvals") or 0) + int(interp.get("approvals") or 0),
        "job_evidence": jobs.get("job_evidence") or [],
        "evidence_errors": list(jobs.get("evidence_errors") or []) + list(interp.get("evidence_errors") or []),
        "course_actions": list(jobs.get("course_actions") or []) + list(interp.get("course_actions") or []),
        "course_events": list(jobs.get("course_events") or []) + list(interp.get("course_events") or []),
        "course_artifacts": list(jobs.get("course_artifacts") or []) + list(interp.get("course_artifacts") or []),
        "topic_activity": sorted(list(jobs.get("topic_activity") or []) + list(interp.get("topic_activity") or []),
                                 key=lambda row: row.get("time", 0)),
        "browser_receipt": "scratchpad/runs/or-b-proxy-browser-live.json",
    }
    errors += _assert_receipt(combined, "all")
    combined["assertion_errors"] = errors
    combined["ok"] = not errors
    # Phase receipts are already redacted and retain their mounted /work* paths.
    text = json.dumps(combined, indent=2, ensure_ascii=False, default=str)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    print(json.dumps({"ok": combined["ok"], "receipt": str(args.output),
                      "approvals": combined["approvals"], "assertion_errors": errors}, ensure_ascii=False))
    return 0 if combined["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
