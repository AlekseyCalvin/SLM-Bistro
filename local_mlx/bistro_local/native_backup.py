"""Run one due-backup check on demand; the native UI owns the timer."""
from __future__ import annotations
import json,sys


def main():
    from . import course_cloud,projects
    request=json.load(sys.stdin)
    projects.native_restore(request.get('course_state'))
    course_cloud.run_due(request.get('attempted') or {})


if __name__ == '__main__':main()
