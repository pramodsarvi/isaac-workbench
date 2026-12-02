#!/usr/bin/env bash
# One-time setup on the GPU box: fetch the model, check it in MuJoCo, import it into Isaac Sim, run the stand check.
#   ./prepare.sh            (idempotent; re-run after bumping COMMIT in src/microduck/model.py)
set -euo pipefail
cd "$(dirname "$0")"; WB="$(cd ../.. && pwd)"
python3 scripts/fetch_model.py
# MuJoCo check in its own small venv (never pip-install into the Isaac Sim conda env)
[ -x "$WB/.venv-mujoco/bin/python" ] || { python3 -m venv "$WB/.venv-mujoco" && "$WB/.venv-mujoco/bin/pip" -q install mujoco numpy; }
"$WB/.venv-mujoco/bin/python" scripts/check_model.py
set +u; source "$WB/env.sh"; set -u
python scripts/import_mjcf.py
python scripts/run_sim.py --headless --seconds 10
echo "prepare: done. GUI: DISPLAY=:1 ./run.sh   ROS 2: ./run.sh --ros2 --steps 0"
