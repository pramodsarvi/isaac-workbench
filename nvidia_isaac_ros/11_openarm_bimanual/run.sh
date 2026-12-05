#!/usr/bin/env bash
# ./run.sh [--headless] [args...]            Launch scripts/run_sim.py (watch the scripted expert) in the workbench Isaac Sim env.
# ./run.sh scripts/<name>.py [args...]       Run another script (collect_demos.py, evaluate.py).
# ./run.sh --policy expert|vla [args...]     Same as scripts/evaluate.py --policy ... (--policy vla needs a running
#                                            src/openarm_bimanual/policy_server.py, or use eval.sh).
set -e
source "$(dirname "$0")/../../env.sh"
cd "$(dirname "$0")"
SCRIPT=scripts/run_sim.py
if [[ "${1:-}" == scripts/*.py ]]; then SCRIPT=$1; shift
elif [[ " $* " == *" --policy "* ]]; then SCRIPT=scripts/evaluate.py; fi
if [[ " $* " != *" --headless "* ]] && command -v vglrun >/dev/null && ls /dev/dri/renderD* >/dev/null 2>&1; then
  exec vglrun -d egl0 python "$SCRIPT" "$@"
fi
exec python "$SCRIPT" "$@"
