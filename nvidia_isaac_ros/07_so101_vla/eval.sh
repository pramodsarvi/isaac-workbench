#!/usr/bin/env bash
# Evaluate a checkpoint on Task A: starts the policy server (models venv), then scripts/evaluate.py in Isaac Sim.
#   CKPT=outputs/smolvla_taskA/checkpoints/last/pretrained_model NAME=smolvla_ft ./eval.sh [--episodes 100] [--dr 1]
set -e
cd "$(dirname "$0")"
CKPT="${CKPT:?set CKPT to a checkpoint dir}"; NAME="${NAME:-$(basename "$(dirname "$CKPT")")}"; PORT="${PORT:-8770}"
mkdir -p logs
if ! curl -s -o /dev/null -X POST "http://127.0.0.1:$PORT/reset"; then
  LD_LIBRARY_PATH=/opt/conda/envs/env_isaacsim/lib ../../.venv-models/bin/python src/so101_vla/policy_server.py \
    --checkpoint "$CKPT" --port "$PORT" > "logs/server_$NAME.log" 2>&1 &
  SERVER=$!; trap 'kill $SERVER 2>/dev/null' EXIT
  echo "starting policy server (logs/server_$NAME.log)..."
  until curl -s -o /dev/null -X POST "http://127.0.0.1:$PORT/reset"; do
    kill -0 $SERVER 2>/dev/null || { echo "server died:"; tail -5 "logs/server_$NAME.log"; exit 1; }; sleep 2; done
fi
./run.sh scripts/evaluate.py --headless --policy server --name "$NAME" --server "http://127.0.0.1:$PORT" "$@"
