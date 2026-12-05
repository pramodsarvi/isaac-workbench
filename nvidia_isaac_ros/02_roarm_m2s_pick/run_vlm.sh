#!/usr/bin/env bash
# Start the local VLM server (Qwen2.5-VL, models venv) if needed, then run language-driven pick-and-place.
#   ./run_vlm.sh [--headless] [--record] [-i "instruction"]...
set -e
cd "$(dirname "$0")"

if ! curl -s -o /dev/null -X POST http://127.0.0.1:8767; then
  LD_LIBRARY_PATH=/opt/conda/envs/env_isaacsim/lib ../../.venv-models/bin/python src/roarm/vlm_server.py > logs/vlm_server.log 2>&1 &
  echo "starting Qwen2.5-VL server (log: logs/vlm_server.log)..."
  until curl -s -o /dev/null -X POST http://127.0.0.1:8767; do sleep 2; done
fi
source ../../env.sh
if [[ " $* " != *" --headless "* ]] && command -v vglrun >/dev/null && ls /dev/dri/renderD* >/dev/null 2>&1; then
  exec vglrun -d egl0 python scripts/run_vlm.py "$@"
fi
exec python scripts/run_vlm.py "$@"
