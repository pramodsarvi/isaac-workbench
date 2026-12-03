#!/usr/bin/env bash
# Adds Isaac Lab on top of the workbench's pip Isaac Sim (run once on the GPU box, after ../../setup.sh).
set -e
source "$(dirname "$0")/../../env.sh"
LAB="${ISAAC_LAB_DIR:-$HOME/IsaacLab}"
[ -d "$LAB" ] || git clone https://github.com/isaac-sim/IsaacLab.git "$LAB"
echo "Check the Isaac Lab README for the branch/tag matching Isaac Sim 6.1 and git checkout it before installing."
(cd "$LAB" && ./isaaclab.sh --install none)
python -c "import isaaclab; print('isaaclab', isaaclab.__version__)"
