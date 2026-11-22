#!/usr/bin/env bash
# All benchmark sections back to back, one fresh process each (a Metal fault poisons the process that hit it).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${BISTRO_PYTHON:-$HERE/../.venv/bin/python}"
OUT="${OUT:-$HERE/results/$(date +%Y-%m-%d).json}"
rm -f "$OUT"
first=1
for s in base formats memory stream prefill kv tiers pld spec compile numerics; do
  echo "== $s"
  if [ $first = 1 ]; then "$PY" "$HERE/bench_mlx.py" --sections "$s" --out "$OUT"; first=0
  else "$PY" "$HERE/bench_mlx.py" --sections "$s" --out "$OUT" --append; fi || echo "!! section $s exited $?"
done
