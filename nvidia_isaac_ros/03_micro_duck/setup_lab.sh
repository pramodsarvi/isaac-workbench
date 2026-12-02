#!/usr/bin/env bash
# Adds Isaac Lab on top of the pip Isaac Sim from setup_gpu.sh. Run once on the GPU box.
set -e
cd "$(dirname "$0")"; if [ -f ../../env.sh ]; then source ../../env.sh; else source .venv/bin/activate; fi
LAB="${ISAAC_LAB_DIR:-$HOME/IsaacLab}"
[ -d "$LAB" ] || git clone https://github.com/isaac-sim/IsaacLab.git "$LAB"
# Isaac Lab must match the Isaac Sim version: check its README table and `git checkout` the right branch/tag first.
(cd "$LAB" && ./isaaclab.sh --install none)
python -c "import isaaclab; print('isaaclab', isaaclab.__version__)"
