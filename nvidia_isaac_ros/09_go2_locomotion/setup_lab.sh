#!/usr/bin/env bash
# Adds Isaac Lab on top of the workbench's pip Isaac Sim (run once on the GPU box, after ../../setup.sh).
set -e
VENV_LAB="${VIRTUAL_ENV:-}"                         # a venv active before env.sh (conda activate would shadow its python)
source "$(dirname "$0")/../../env.sh"
[ -n "$VENV_LAB" ] && source "$VENV_LAB/bin/activate"
# Workbench rule (HISTORY 2026-12-02): never pip-install into env_isaacsim. isaaclab.sh --install pip-installs into the active
# python, so refuse here (common/run_training.sh calls this script when isaaclab is missing). Install Isaac Lab into a separate
# venv layered on env_isaacsim instead (see HANDOFF.md, UPDATE 2026-12-05) and activate it before training.
if [ "${CONDA_DEFAULT_ENV:-}" = env_isaacsim ] && [ -z "${VIRTUAL_ENV:-}" ] && [ "${ALLOW_ENV_ISAACSIM_INSTALL:-0}" != 1 ]; then
  echo "setup_lab.sh: refusing to pip-install Isaac Lab into conda env env_isaacsim (workbench rule)." >&2
  echo "  Use a layered venv: python -m venv --system-site-packages ../../.venv-lab && source ../../.venv-lab/bin/activate, then re-run." >&2
  exit 2
fi
LAB="${ISAAC_LAB_DIR:-$HOME/IsaacLab}"
[ -d "$LAB" ] || git clone https://github.com/isaac-sim/IsaacLab.git "$LAB"
echo "Check the Isaac Lab README for the branch/tag matching Isaac Sim 6.1 and git checkout it before installing."
# isaaclab.sh may prefer ${CONDA_PREFIX}/bin/python over $VIRTUAL_ENV (from memory, unverified): hide CONDA_PREFIX in a venv
if [ -n "${VIRTUAL_ENV:-}" ]; then (cd "$LAB" && env -u CONDA_PREFIX ./isaaclab.sh --install none); else (cd "$LAB" && ./isaaclab.sh --install none); fi
python -c "import isaaclab; print('isaaclab', isaaclab.__version__)"
