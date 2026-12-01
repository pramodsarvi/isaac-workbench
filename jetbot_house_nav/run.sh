#!/usr/bin/env bash
# Launch the Isaac Sim demo.   ./run.sh [--policy policies/policy.pt] [--headless] [--seed N] [--steps N]
# GUI mode on a headless server renders through VirtualGL onto the VNC desktop (:1).
set -e
source /opt/conda/etc/profile.d/conda.sh
conda activate "${ISAAC_CONDA_ENV:-env_isaacsim}"
export OMNI_KIT_ALLOW_ROOT=1 ACCEPT_EULA=Y PRIVACY_CONSENT=Y OMNI_KIT_ACCEPT_EULA=YES DISPLAY=${DISPLAY:-:1} PYTHONUNBUFFERED=1
cd "$(dirname "$0")"
if [[ " $* " != *" --headless "* ]] && command -v vglrun >/dev/null && [ -e /dev/dri/renderD128 ]; then
  exec vglrun -d egl0 python scripts/run_sim.py "$@"
fi
exec python scripts/run_sim.py "$@"
