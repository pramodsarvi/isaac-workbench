#!/usr/bin/env bash
# Start the SmolVLA server (models venv) if needed, then run the closed-loop VLA in Isaac Sim.
#   ./run_vla.sh [--headless] [--episodes N] [--task "..."]     CKPT=path/to/pretrained_model to override
set -e
cd "$(dirname "$0")"
# default: the exported policy (tools/export_policy.sh), else the newest training checkpoint
if [ -z "${CKPT:-}" ]; then
  if [ -d policies/active ]; then CKPT=policies/active; else CKPT=outputs/smolvla_roarm/checkpoints/last/pretrained_model; fi
fi
echo "policy: $CKPT"
if ! curl -s -o /dev/null -X POST http://127.0.0.1:8766/reset; then
  LD_LIBRARY_PATH=/opt/conda/envs/env_isaacsim/lib ../../.venv-models/bin/python src/roarm/vla_server.py --checkpoint "$CKPT" > logs/vla_server.log 2>&1 &
  echo "starting SmolVLA server (log: logs/vla_server.log)..."
  until curl -s -o /dev/null -X POST http://127.0.0.1:8766/reset; do sleep 2; done
fi
source ../../env.sh
if [[ " $* " != *" --headless "* ]] && command -v vglrun >/dev/null && ls /dev/dri/renderD* >/dev/null 2>&1; then
  exec vglrun -d egl0 python scripts/run_vla.py "$@"
fi
exec python scripts/run_vla.py "$@"
