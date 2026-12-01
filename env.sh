# Source this file to get an Isaac Sim shell:   source /root/isaac-workbench/env.sh
# Activates the conda env that has Isaac Sim (pip) + torch, and sets the non-interactive flags Kit needs.
source /opt/conda/etc/profile.d/conda.sh
conda activate "${ISAAC_CONDA_ENV:-env_isaacsim}"
export WORKBENCH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export OMNI_KIT_ALLOW_ROOT=1 ACCEPT_EULA=Y PRIVACY_CONSENT=Y OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1
export DISPLAY="${DISPLAY:-:1}"   # VNC desktop; GUI renders via VirtualGL (vglrun -d egl0)
# Optional standalone build (if installed): python.sh / isaac-sim.sh live here.
export ISAACSIM_ROOT="${ISAACSIM_ROOT:-/root/isaacsim}"
