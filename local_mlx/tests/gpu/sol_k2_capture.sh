#!/bin/bash
# Launch a Bistro venv process under Instruments and export its Metal tables.
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "$0")" && pwd -P)"
script="$script_dir/sol_k2_capture.sh"
bench="$script_dir/sol_k2_perf.py"
python="$script_dir/../../.venv/bin/python"

if [[ ${1:-} == --target ]]; then
    shift
    # Instruments may associate a launch named python with a different app.
    # /bin/bash execs the exact venv link in the already traced process.
    unset PYTHONHOME PYTHONPATH PYTHONEXECUTABLE __PYVENV_LAUNCHER__
    export PATH="$script_dir/../../.venv/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
    exec "$python" -E -s -B "$bench" "$@"
fi

if [[ $# != 2 ]]; then
    echo "Usage: /bin/bash $script <K1 scratch root> <fresh capture directory>" >&2
    exit 2
fi
scratch="$(cd -- "$1" && pwd -P)"
out="$(cd -- "$2" && pwd -P)"
if [[ -n "$(ls -A "$out")" ]]; then
    echo "Capture directory is already in use: $out" >&2
    exit 2
fi

/bin/bash "$script" --target --root "$scratch" --suite dispatch-preflight --out "$out/preflight.json"

metal_tables='/trace-toc/run/data/table[@schema="metal-application-command-buffer-submissions" or @schema="metal-application-encoders-list" or @schema="metal-application-event-interval" or @schema="metal-command-buffer-completed" or @schema="metal-gpu-intervals" or @schema="metal-shader-profiler-intervals" or @schema="metal-shader-profiler-shader-list" or @schema="gpu-shader-profiler-interval" or @schema="metal-gpu-counter-intervals" or @schema="metal-gpu-submission-to-command-buffer-id"]'

check_target() {
    "$python" -E -s -B - "$1" "$2" <<'PY'
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

stem, arm = sys.argv[1:]
try:
    report = json.loads(Path(stem + ".json").read_text())
    row = report["results"][arm]
    if row["status"] != "measured" or len(row["cases"]) != 2:
        raise ValueError(row.get("error", "The two replay windows were not recorded"))
    processes = ET.parse(stem + "-toc.xml").findall(".//process")
    targets = [p for p in processes if p.get("type") == "launched" and p.get("pid") == str(row["pid"])]
    if not targets or targets[0].get("return-exit-status", "0") != "0":
        raise ValueError("The measured PID does not match a successful Instruments target")
    print(f"K2 {arm} · measured under Instruments (PID {row['pid']})")
except (OSError, KeyError, ValueError, ET.ParseError) as exc:
    raise SystemExit(f"K2 {arm} capture incomplete: {exc}")
PY
}

failed=0
for arm in builtin torch-gated-rms helion-gated-rms hub-gated-rms; do
    stem="$out/$arm"
    if /usr/bin/xcrun xctrace record --no-prompt --template 'Metal System Trace' --time-limit 45s \
        --env BASH_ENV=/dev/null --output "$stem.trace" --target-stdout "$stem.log" \
        --launch -- /bin/bash "$script" --target --root "$scratch" --suite dispatch --arm "$arm" \
        --out "$stem.json" >"$stem.xctrace.out" 2>&1 &&
       /usr/bin/xcrun xctrace export --input "$stem.trace" --toc --output "$stem-toc.xml" &&
       check_target "$stem" "$arm" &&
       /usr/bin/xcrun xctrace export --input "$stem.trace" --xpath "$metal_tables" --output "$stem-metal.xml"; then
        continue
    fi
    failed=1
    echo "K2 $arm capture incomplete. Running direct diagnostics. See $stem.xctrace.out." >&2
    /bin/bash "$script" --target --root "$scratch" --suite dispatch --arm "$arm" \
        --out "$stem-diagnostics.json" || true
done
printf '%s\n' "$out"
exit "$failed"
