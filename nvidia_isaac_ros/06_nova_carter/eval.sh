#!/usr/bin/env bash
# Evaluate a checkpoint on "go to the {colour} box": starts the policy server (VLA venv), then scripts/vla_evaluate.py in Isaac Sim.
# UNRUN.   CKPT=outputs/smolvla_goto/checkpoints/last/pretrained_model NAME=smolvla_ft ./eval.sh [--episodes 100] [--phrasing heldout] [--world 100]
# Floor and ceiling need no server:  ./run.sh scripts/vla_evaluate.py --headless --policy random|expert --name <name>
set -e
cd "$(dirname "$0")"
CKPT="${CKPT:?set CKPT to a checkpoint dir}"; NAME="${NAME:-$(basename "$(dirname "$(dirname "$(dirname "$CKPT")")")")}"; PORT="${PORT:-8772}"
mkdir -p logs
if ! curl -s -o /dev/null -X POST "http://127.0.0.1:$PORT/reset"; then
  LD_LIBRARY_PATH=/opt/conda/envs/env_isaacsim/lib ../../.venv-vla/bin/python src/nova_carter/policy_server.py \
    --checkpoint "$CKPT" --port "$PORT" > "logs/server_$NAME.log" 2>&1 &
  SERVER=$!; trap 'kill $SERVER 2>/dev/null' EXIT
  echo "starting policy server (logs/server_$NAME.log)..."
  until curl -s -o /dev/null -X POST "http://127.0.0.1:$PORT/reset"; do
    kill -0 $SERVER 2>/dev/null || { echo "server died:"; tail -5 "logs/server_$NAME.log"; exit 1; }; sleep 2; done
fi
./run.sh scripts/vla_evaluate.py --headless --policy vla --name "$NAME" --server "http://127.0.0.1:$PORT" "$@"
