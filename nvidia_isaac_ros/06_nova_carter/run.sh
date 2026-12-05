#!/usr/bin/env bash
# ./run.sh [scripts/<name>.py] [--headless] [args...]   Launch a project script (default scripts/run_sim.py) in the workbench Isaac Sim env.
# VLA scripts: scripts/vla_{collect,evaluate,run}.py, tools/check_vla_env.py.
set -e
source "$(dirname "$0")/../../env.sh"
cd "$(dirname "$0")"
SCRIPT=scripts/run_sim.py
if [[ "${1:-}" == *.py ]]; then SCRIPT="$1"; shift; fi
if [[ " $* " != *" --headless "* ]] && command -v vglrun >/dev/null && ls /dev/dri/renderD* >/dev/null 2>&1; then
  exec vglrun -d egl0 python "$SCRIPT" "$@"
fi
exec python "$SCRIPT" "$@"
