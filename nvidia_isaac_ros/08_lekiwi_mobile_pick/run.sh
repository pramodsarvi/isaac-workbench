#!/usr/bin/env bash
# ./run.sh [--headless] [args...]          Launch scripts/run_sim.py (stage-1 drive-to-table demo)
# ./run.sh --app [--headless] [args...]    Launch scripts/run_app.py --backend sim (fetch & inventory app + web UI)
# ./run.sh --e2e [--headless] [args...]    Launch scripts/sim_e2e.py (app end to end, unattended)
# ./run.sh --chat [--policy vla] [args...] Launch scripts/chat_sim.py (type instructions while the GUI is open)
set -e
source "$(dirname "$0")/../../env.sh"
cd "$(dirname "$0")"
script=scripts/run_sim.py
case "$1" in
  --app) shift; script="scripts/run_app.py --backend sim" ;;
  --e2e) shift; script=scripts/sim_e2e.py ;;
  --chat) shift; script=scripts/chat_sim.py ;;
esac
if [[ " $* " != *" --headless "* ]] && command -v vglrun >/dev/null && ls /dev/dri/renderD* >/dev/null 2>&1; then
  exec vglrun -d egl0 python $script "$@"
fi
exec python $script "$@"
