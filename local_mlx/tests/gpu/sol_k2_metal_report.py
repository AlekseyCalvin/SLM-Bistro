#!/usr/bin/env python3
"""Summarize Instruments command-buffer and encoder observations by replay phase."""
from __future__ import annotations

import argparse
import json
import re
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

WINDOW_PAD_NS = 700_000  # TOC epoch is rounded to milliseconds. Also show edge sensitivity.
TABLES = {
    "metal-application-command-buffer-submissions": "submissions",
    "metal-application-encoders-list": "encoders",
    "metal-gpu-intervals": "gpu_active_rows",
}
_DETAIL = ("metal-shader-profiler-intervals", "gpu-shader-profiler-interval", "metal-gpu-counter-intervals")


def capture(stem, receipt):
    toc = ET.parse(stem.parent / f"{stem.name}-toc.xml")
    xml = ET.parse(stem.parent / f"{stem.name}-metal.xml")
    run = toc.find("./run")
    tables = run.findall("./data/table")
    start = datetime.fromisoformat(run.findtext(".//start-date"))
    epoch_ns = int(start.timestamp()) * 1_000_000_000 + start.microsecond * 1000
    if run.find(f".//process[@type='launched'][@pid='{receipt['pid']}']") is None:
        raise ValueError("Receipt PID does not match the Instruments target")
    ids = {el.attrib["id"]: el for el in xml.iter() if "id" in el.attrib}

    def field(element):
        node = ids[element.attrib["ref"]] if "ref" in element.attrib else element
        return node.text or node.get("fmt") or ""

    own = {}
    exported = {}
    for table in xml.getroot():
        number = int(re.search(r"table\[(\d+)\]$", table.get("xpath"))[1])
        name = tables[number - 1].get("schema")
        if name not in TABLES and name not in _DETAIL:
            continue
        rows = table.findall("row")
        exported[name] = len(rows)
        if name not in TABLES:
            continue
        events = []
        for row in rows:
            processes = [field(value) for value in row.findall("process")]
            if not any(re.search(rf"\({receipt['pid']}\)$", process) for process in processes):
                continue
            if name == "metal-gpu-intervals" and field(row.find("gpu-state")) != "Active":
                continue
            begin = int(field(row.find("start-time")))
            elapsed = int(field(row.find("duration")))
            events.append((begin, begin + elapsed))
        own[TABLES[name]] = events

    def count(events, lo, hi):
        return sum(lo <= begin < hi for begin, _ in events)

    def observed_union(events, lo, hi):
        total, last = 0, lo
        for begin, end in sorted(events):
            end = min(hi, end)
            if end > max(begin, last):
                total += end - max(begin, last)
                last = end
        return total / 1e9

    cases = {}
    for name, sample in receipt["cases"].items():
        edges = [sample["marker_host_epoch_ns"][key] - epoch_ns for key in sample["marker_kernels"]]
        windows = {}
        for phase, raw, lo, hi in zip(("prefill", "decode"), sample["trace"], edges[::2], edges[1::2]):
            window = {key: {"interior": count(events, lo + WINDOW_PAD_NS, hi - WINDOW_PAD_NS),
                            "nominal": count(events, lo, hi),
                            "expanded": count(events, lo - WINDOW_PAD_NS, hi + WINDOW_PAD_NS)}
                      for key, events in own.items()}
            window["observed_gpu_active_union_s"] = observed_union(own.get("gpu_active_rows", []), lo, hi)
            window["host_window_s"] = (hi - lo) / 1e9
            window["tokens"] = raw["tokens"]
            windows[phase] = window
        cases[name] = windows
    return {"pid": receipt["pid"], "cases": cases, "exported_detail_rows": {k: exported.get(k) for k in _DETAIL}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    arms = {}
    for source in sorted(args.capture.glob("*-toc.xml")):
        arm = source.name.removesuffix("-toc.xml")
        stem = args.capture / arm
        receipt = json.loads(stem.with_suffix(".json").read_text())["results"][arm]
        arms[arm] = capture(stem, receipt)
        print(arm, "decode submissions", [v["decode"]["submissions"]["nominal"] for v in arms[arm]["cases"].values()])
    args.out.write_text(json.dumps({
        "arms": arms, "timestamp_sensitivity_ns": WINDOW_PAD_NS,
        "source": "Instruments target PID, host replay markers aligned to rounded TOC epoch. "
                  "Counts can include marker-generated command buffers. Shader label lists do not count dispatches. "
                  "GPU active union is diagnostic and can overlap host work.",
    }, indent=2) + "\n")
    return int(len(arms) != 4)


if __name__ == "__main__":
    raise SystemExit(main())
