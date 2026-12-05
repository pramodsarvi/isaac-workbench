#!/usr/bin/env bash
# ./run.sh [--backend mock|sim|serial|http] [run_app.py options]      UI: http://127.0.0.1:8790
#   ./run.sh                                     mock robot + mock world (Mac, no hardware, no Isaac)
#   ./run.sh --backend serial --port /dev/cu.usbserial-XXXX     real RoArm-M2-S over USB   (run tools/probe_roarm.py first)
#   ./run.sh --backend http --host 192.168.4.1                   real RoArm-M2-S over Wi-Fi
#   ./run.sh --backend sim --headless [--policy vla]             Isaac Sim (GPU box: sources ../../env.sh)
#   ./run.sh --backend serial --port ... --world camera          real arm + calibrated table camera (config/camera.yaml)
#   ./run.sh --world camera --fast                               Mac demo: mock robot, rendered camera, colour detector
# Python: $PYTHON, else ./.venv/bin/python (README "Setup on a Mac"), else python3.
set -e
cd "$(dirname "$0")"
if [[ " $* " == *" --backend sim "* ]]; then
  source ../../env.sh
  if [[ " $* " != *" --headless "* ]] && command -v vglrun >/dev/null && ls /dev/dri/renderD* >/dev/null 2>&1; then
    exec vglrun -d egl0 python scripts/run_app.py "$@"
  fi
  exec python scripts/run_app.py "$@"
fi
PY="${PYTHON:-}"
[ -z "$PY" ] && [ -x .venv/bin/python ] && PY=.venv/bin/python
[ -z "$PY" ] && PY=python3
exec "$PY" scripts/run_app.py "$@"
