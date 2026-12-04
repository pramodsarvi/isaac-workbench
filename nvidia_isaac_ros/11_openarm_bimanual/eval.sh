#!/usr/bin/env bash
# Evaluate a SmolVLA checkpoint: starts the policy server (.venv-vla), then scripts/evaluate.py in Isaac Sim. UNRUN.
#   CKPT=outputs/smolvla_openarm/checkpoints/last/pretrained_model NAME=smolvla_ft TASK=handover ./eval.sh [--episodes 100] [--split unseen_colors]
# Scripted baseline (no server):  ./run.sh scripts/evaluate.py --policy expert --task handover --headless
set -e
cd "$(dirname "$0")"
CKPT="${CKPT:?set CKPT to a checkpoint dir}"; TASK="${TASK:-handover}"; PORT="${PORT:-8771}"
NAME="${NAME:-$(basename "$(dirname "$(dirname "$(dirname "$CKPT")")")")_$TASK}"
mkdir -p logs
if ! curl -s -o /dev/null -X POST "http://127.0.0.1:$PORT/reset"; then
  LD_LIBRARY_PATH=/opt/conda/envs/env_isaacsim/lib ../../.venv-vla/bin/python src/openarm_bimanual/policy_server.py \
    --checkpoint "$CKPT" --port "$PORT" > "logs/server_$NAME.log" 2>&1 &
  SERVER=$!; trap 'kill $SERVER 2>/dev/null' EXIT
  echo "starting policy server (logs/server_$NAME.log)..."
  until curl -s -o /dev/null -X POST "http://127.0.0.1:$PORT/reset"; do
    kill -0 $SERVER 2>/dev/null || { echo "server died:"; tail -5 "logs/server_$NAME.log"; exit 1; }; sleep 2; done
fi
./run.sh scripts/evaluate.py --headless --policy vla --task "$TASK" --name "$NAME" --server "http://127.0.0.1:$PORT" "$@"
