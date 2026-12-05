#!/usr/bin/env bash
# Launch the Isaac Sim demo.   ./run.sh [scripts/<name>.py] [--policy policies/policy.pt] [--headless] [--seed N] [--steps N]
# Default script: scripts/run_sim.py (PPO demo). VLA scripts: scripts/vla_{collect,evaluate,run}.py, tools/check_vla_env.py.
# GUI mode on a headless server renders through VirtualGL onto the VNC desktop (:1).
set -e
source /opt/conda/etc/profile.d/conda.sh
conda activate "${ISAAC_CONDA_ENV:-env_isaacsim}"
export OMNI_KIT_ALLOW_ROOT=1 ACCEPT_EULA=Y PRIVACY_CONSENT=Y OMNI_KIT_ACCEPT_EULA=YES DISPLAY=${DISPLAY:-:1} PYTHONUNBUFFERED=1
cd "$(dirname "$0")"
SCRIPT=scripts/run_sim.py
if [[ "${1:-}" == *.py ]]; then SCRIPT="$1"; shift; fi
if [[ " $* " != *" --headless "* ]] && command -v vglrun >/dev/null && ls /dev/dri/renderD* >/dev/null 2>&1; then
  exec vglrun -d egl0 python "$SCRIPT" "$@"
fi
exec python "$SCRIPT" "$@"
