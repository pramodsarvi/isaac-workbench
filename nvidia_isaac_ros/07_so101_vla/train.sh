#!/usr/bin/env bash
# Fine-tune a LeRobot policy on the Task A dataset, headless and in the background.
#   ./train.sh start | status | stop        knobs: POLICY=smolvla STEPS=20000 BATCH=64 SAVE_FREQ=2000 WORKERS=12 NAME=...
# Needs ../../.venv-models (../../setup.sh --models). Shares the GPU: check nvidia-smi first, never kill others' jobs.
set -euo pipefail
cd "$(dirname "$0")"
POLICY="${POLICY:-smolvla}"; STEPS="${STEPS:-20000}"; BATCH="${BATCH:-64}"; SAVE_FREQ="${SAVE_FREQ:-2000}"
WORKERS="${WORKERS:-12}"; NAME="${NAME:-${POLICY}_taskA}"; OUT="outputs/$NAME"; LOG="logs/train_$NAME.log"
DATA="data/lerobot/so101_taskA"; PIDF="outputs/$NAME.pid"
mkdir -p outputs logs
case "${1:-}" in
  start)
    [ -f "$DATA/meta/info.json" ] || { echo "no dataset at $DATA: run collect_demos.py then tools/to_lerobot.py (README)"; exit 1; }
    [ -d "$OUT" ] && { echo "$OUT exists: move it away or pick another NAME"; exit 1; }
    case "$POLICY" in
      smolvla) ARGS=(--policy.path=lerobot/smolvla_base --policy.empty_cameras=1) ;;
      *) echo "POLICY=$POLICY: only smolvla is wired so far (pi0.5 / GR00T are stage 5)"; exit 1 ;;
    esac
    export LD_LIBRARY_PATH=/opt/conda/envs/env_isaacsim/lib:${LD_LIBRARY_PATH:-} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    setsid nohup ../../.venv-models/bin/lerobot-train "${ARGS[@]}" --policy.push_to_hub=false --policy.device=cuda \
      --dataset.repo_id=local/so101_taskA --dataset.root="$DATA" --batch_size="$BATCH" --steps="$STEPS" \
      --save_freq="$SAVE_FREQ" --log_freq=50 --num_workers="$WORKERS" --output_dir="$OUT" --job_name="$NAME" \
      > "$LOG" 2>&1 < /dev/null &
    echo $! > "$PIDF"; echo "started $NAME (pid $(cat "$PIDF")), log $LOG" ;;
  status)
    if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then echo "running (pid $(cat "$PIDF"))"; else echo "not running"; fi
    grep -E "step:|loss" "$LOG" 2>/dev/null | tail -3; ls "$OUT/checkpoints" 2>/dev/null | tail -3 ;;
  stop)
    [ -f "$PIDF" ] && kill -- -"$(ps -o pgid= "$(cat "$PIDF")" | tr -d ' ')" 2>/dev/null && echo stopped || echo "not running" ;;
  *) sed -n 2,4p "$0" ;;
esac
