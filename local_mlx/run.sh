#!/usr/bin/env bash
# Small LM Bistro, local edition: one command. Opens http://127.0.0.1:$PORT (default 7862) in the browser.
#
#   ./local_mlx/run.sh                                   # the existing venv next to this script
#   BISTRO_PYTHON=~/miniconda3/bin/python ./local_mlx/run.sh   # any env where `pip install -e <repo>` was run
#   PORT=7870 BISTRO_OPEN_BROWSER=0 ./local_mlx/run.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$HERE")"
PY="${BISTRO_PYTHON:-$HERE/.venv/bin/python}"

if [ ! -x "$PY" ]; then
  echo "[bistro] Python runtime missing: $PY"
  echo "[bistro] Select an existing compatible environment with BISTRO_PYTHON=/absolute/path/to/python."
  echo "[bistro] Launch does not create an environment or download libraries automatically."
  exit 1
fi

"$PY" -c "import bistro_local" 2>/dev/null || {
  echo "[bistro] $PY cannot import bistro_local: run  $PY -m pip install -e $REPO  first"; exit 1; }

export PORT="${PORT:-7862}"
export GRADIO_ANALYTICS_ENABLED="${GRADIO_ANALYTICS_ENABLED:-False}"
export PYTHONDONTWRITEBYTECODE=1
cd "$REPO"
exec "$PY" -m bistro_local.app
