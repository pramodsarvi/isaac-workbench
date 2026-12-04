#!/usr/bin/env bash
# Shared SmolVLA fine-tune launcher for the velocity-command VLA (start|status|stop|resume). Called by each project's
# train_vla.sh, which sets PROJECT_NAME (e.g. duck03) and optionally STEPS/BATCH. UNRUN: needs the .venv-vla + GPU.
# Same lerobot-train recipe as 07_so101_vla/train.sh (SmolVLA base, 4000 steps), 1 camera => 2 empty cameras.
set -euo pipefail
: "${PROJECT_NAME:?set by the project wrapper}"
STEPS="${STEPS:-4000}"; SAVE_FREQ="${SAVE_FREQ:-500}"; WORKERS="${WORKERS:-12}"; BATCH="${BATCH:-auto}"
NAME="${NAME:-smolvla_${PROJECT_NAME}_cmd}"; OUT="outputs/$NAME"; LOG="logs/train_${NAME}.log"; PIDF="outputs/${NAME}.pid"
DATA="data/lerobot/${PROJECT_NAME}_cmd"
VENV="../../.venv-vla"; MODELS_PY="$VENV/bin/python"
mkdir -p outputs logs
trainer_pid() { pgrep -f "[l]erobot-train.*(--output_dir=$OUT|$OUT/)" | head -1; }
running() { [ -n "$(trainer_pid)" ]; }
preflight() {
  [ -x "$MODELS_PY" ] || { echo "no $VENV: run ../07_so101_vla/tools/setup_vla_venv.sh"; exit 1; }
  [ -f "$DATA/meta/info.json" ] || { cat <<EOF2
dataset $DATA not found. Build it first:
  source ../../env.sh && python scripts/vla_collect.py --headless --episodes 300 --out data/vla_raw/run0
  ../../.venv-vla/bin/python tools/to_lerobot.py --raw data/vla_raw --out $DATA
EOF2
    exit 1; }
  nvidia-smi >/dev/null 2>&1 || { echo "no NVIDIA GPU visible"; exit 1; }
  FREE_GB=$(( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) / 1024 ))
  if [ "$BATCH" = auto ]; then BATCH=$(( (FREE_GB - 6) * 10 / 3 )); [ "$BATCH" -gt 128 ] && BATCH=128; BATCH=$(( BATCH / 8 * 8 )); fi
  [ "$BATCH" -ge 8 ] || { echo "only ${FREE_GB} GB GPU free; free it or set BATCH"; exit 1; }
  echo "preflight ok: ${FREE_GB} GB free -> batch $BATCH, $STEPS steps"
}
launch() {
  export LD_LIBRARY_PATH=/opt/conda/envs/env_isaacsim/lib:${LD_LIBRARY_PATH:-}
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  setsid nohup $VENV/bin/lerobot-train "$@" ${EXTRA:-} > "$LOG" 2>&1 < /dev/null &
  echo $! > "$PIDF"; echo "started (pid $(cat "$PIDF")), log: $LOG"
}
case "${1:-}" in
  start)
    running && { echo "already running"; exit 1; }
    [ -d "$OUT" ] && { echo "$OUT exists: use 'resume' or move it away"; exit 1; }
    preflight
    launch --policy.path=lerobot/smolvla_base --policy.empty_cameras=2 \
      --policy.scheduler_decay_steps="$STEPS" --policy.scheduler_warmup_steps=200 \
      --policy.push_to_hub=false --policy.device=cuda --dataset.repo_id="local/${PROJECT_NAME}_cmd" --dataset.root="$DATA" \
      --batch_size="$BATCH" --steps="$STEPS" --save_freq="$SAVE_FREQ" --log_freq=20 --num_workers="$WORKERS" \
      --trackio.enable=false --output_dir="$OUT" ;;
  resume)
    running && { echo "already running"; exit 1; }
    CFG="$OUT/checkpoints/last/pretrained_model/train_config.json"
    [ -f "$CFG" ] || { echo "no checkpoint ($CFG)"; exit 1; }
    preflight; launch --config_path="$CFG" --resume=true ;;
  stop)
    if running; then PID=$(trainer_pid); PGID=$(ps -o pgid= -p "$PID" | tr -d ' '); kill -- "-$PGID"; sleep 3; echo "stopped"; else echo "not running"; fi ;;
  status)
    running && echo RUNNING || echo "not running"
    [ -f "$LOG" ] && { grep -oE "step:[0-9]+ .*loss:[0-9.]+" "$LOG" | tail -n 1 || true; }
    ls "$OUT/checkpoints" 2>/dev/null | tr '\n' ' ' || true; echo ;;
  *) echo "usage: train_vla.sh start|status|stop|resume  (knobs: STEPS SAVE_FREQ WORKERS BATCH NAME EXTRA)"; exit 1 ;;
esac
