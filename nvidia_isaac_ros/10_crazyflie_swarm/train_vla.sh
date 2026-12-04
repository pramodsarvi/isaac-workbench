#!/usr/bin/env bash
# Fine-tune SmolVLA to output Crazyflie velocity commands (vx, vy, vz, yaw_rate). UNRUN: written from 07_so101_vla/train.sh (LeRobot 0.7.0 flags).
#
#   ./train_vla.sh start | status | stop | resume        knobs: STEPS=4000 SAVE_FREQ=500 WORKERS=12 BATCH=auto|<n> NAME=smolvla_cf_cmd
# Needs ../../.venv-vla (run ../07_so101_vla/tools/setup_vla_venv.sh once, it is shared) and data/lerobot/cf_cmd from tools/to_lerobot.py.
# smolvla_base was pretrained on 6-D arm actions and 3 cameras. Here: 4-D action, 1 camera (--policy.empty_cameras=2).
# UNVERIFIED: that LeRobot re-fits the action/state projections to the new dims from the dataset features, and whether the
# pretrained weights help at all for this task (HISTORY.md open question). Check the first log lines for shape warnings.
set -euo pipefail
cd "$(dirname "$0")"
STEPS="${STEPS:-4000}"; SAVE_FREQ="${SAVE_FREQ:-500}"; WORKERS="${WORKERS:-12}"; BATCH="${BATCH:-auto}"
NAME="${NAME:-smolvla_cf_cmd}"; OUT="outputs/$NAME"; LOG="logs/train_vla_${NAME}.log"; PIDF="outputs/${NAME}.pid"
DATA="data/lerobot/cf_cmd"; VENV="../../.venv-vla"
mkdir -p outputs logs

trainer_pid() { pgrep -f "[l]erobot-train.*(--output_dir=$OUT|$OUT/)" | head -1; }
running() { [ -n "$(trainer_pid)" ]; }

preflight() {
  [ -x "$VENV/bin/python" ] || { echo "no $VENV: run ../07_so101_vla/tools/setup_vla_venv.sh"; exit 1; }
  [ -f "$DATA/meta/info.json" ] || { cat <<EOT
dataset $DATA not found. Build it first:
  python scripts/collect_vla_demos.py --backend isaac --headless --episodes 300 --seed 0 --out data/raw/run0
  python scripts/collect_vla_demos.py --backend isaac --headless --episodes 300 --seed 500 --out data/raw/run1
  LD_LIBRARY_PATH=\$CONDA_PREFIX/lib ../../.venv-vla/bin/python tools/to_lerobot.py --raw data/raw --out $DATA
EOT
    exit 1; }
  nvidia-smi >/dev/null 2>&1 || { echo "no NVIDIA GPU visible"; exit 1; }
  FREE_GB=$(( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) / 1024 ))
  if [ "$BATCH" = auto ]; then BATCH=$(( (FREE_GB - 6) * 10 / 3 )); [ "$BATCH" -gt 128 ] && BATCH=128; BATCH=$(( BATCH / 8 * 8 )); fi   # 0.3 GB/sample measured in 02 for 3 cams
  [ "$BATCH" -ge 8 ] || { echo "only ${FREE_GB} GB GPU memory free; free the GPU or set BATCH"; exit 1; }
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
    launch --policy.path=lerobot/smolvla_base --policy.empty_cameras=2 --policy.push_to_hub=false --policy.device=cuda \
      --policy.scheduler_decay_steps="$STEPS" --policy.scheduler_warmup_steps=200 \
      --dataset.repo_id=local/cf_cmd --dataset.root="$DATA" --batch_size="$BATCH" --steps="$STEPS" --save_freq="$SAVE_FREQ" \
      --log_freq=20 --num_workers="$WORKERS" --trackio.enable=false --output_dir="$OUT" ;;
  resume)
    running && { echo "already running"; exit 1; }
    CFG="$OUT/checkpoints/last/pretrained_model/train_config.json"
    [ -f "$CFG" ] || { echo "no checkpoint to resume from ($CFG)"; exit 1; }
    preflight; launch --config_path="$CFG" --resume=true ;;
  stop)
    if running; then PID=$(trainer_pid); PGID=$(ps -o pgid= -p "$PID" | tr -d ' '); kill -- "-$PGID"; sleep 3; echo "stopped (process group $PGID)"
    else echo "not running"; fi ;;
  status)
    running && echo "RUNNING" || echo "not running"
    [ -f "$LOG" ] || exit 0
    grep -oE "step:[0-9]+ .*loss:[0-9.]+" "$LOG" 2>/dev/null | sed -E 's/(step:[0-9]+) .*(loss:[0-9.]+)/\1 \2/' | tail -n 1 || true
    ls "$OUT/checkpoints" 2>/dev/null | tr '\n' ' ' | sed 's/^/checkpoints: /'; echo
    grep -E "Error|Traceback" "$LOG" 2>/dev/null | tail -n 2 || true ;;
  *) sed -n 2,4p "$0"; exit 1 ;;
esac
