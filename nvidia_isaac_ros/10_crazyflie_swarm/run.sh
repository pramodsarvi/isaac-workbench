#!/usr/bin/env bash
# ./run.sh [--headless] [args...]   Launch scripts/run_sim.py in the workbench Isaac Sim env.
set -e
source "$(dirname "$0")/../../env.sh"
cd "$(dirname "$0")"
if [[ " $* " != *" --headless "* ]] && command -v vglrun >/dev/null && ls /dev/dri/renderD* >/dev/null 2>&1; then
  exec vglrun -d egl0 python scripts/run_sim.py "$@"
fi
exec python scripts/run_sim.py "$@"
