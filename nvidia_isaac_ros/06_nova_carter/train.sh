#!/usr/bin/env bash
# Unattended (headless) SmolVLA fine-tuning on the Nova Carter "go to the {colour} box" demos. Adapted from 07_so101_vla/train.sh
# (itself 02_roarm_m2s_pick/train_headless.sh): no GUI, survives logout, resumable. UNRUN: needs the GPU box + the dataset.
#
#   ./train.sh start            preflight checks, then train in the background
#   ./train.sh status           progress, speed, loss, newest checkpoint
#   ./train.sh stop             stop the run (checkpoints stay; resume later)
#   ./train.sh resume           continue from the newest checkpoint
#
# Knobs (env vars): STEPS=8000 SAVE_FREQ=1000 WORKERS=12 BATCH=auto|<n> NAME=smolvla_goto EXTRA="--some.lerobot=arg"
# Why `--policy.type=smolvla --policy.pretrained_path=...` and not `--policy.path=`: our state (2) and action (2) sizes
# differ from smolvla_base's (6, 6). With --policy.path the base's saved input/output features would be kept and clash
# with the dataset; with type + pretrained_path the features come from our dataset and only the weights are loaded
# (the base pads state/action to 32 dims internally, so the shapes of the weights still match). The same pattern 07 uses
# for pi0.5. Checked once on a Mac (LeRobot 0.7.0, CPU, 2 steps, batch 2, fake-sim data): lerobot-train accepted these arguments, the
# base weights loaded (frozen tensors bit-identical) and the checkpoint loads in policy_server.py. Not checked: GPU, real data, learning.
# Execution: the policy predicts chunks of 50 actions at 10 Hz; we execute only the first 10 (1 s) before re-planning.
# Afterwards:  CKPT=$OUT/checkpoints/last/pretrained_model NAME=smolvla_ft ./eval.sh
set -euo pipefail
cd "$(dirname "$0")"
STEPS="${STEPS:-8000}"; SAVE_FREQ="${SAVE_FREQ:-1000}"; WORKERS="${WORKERS:-12}"; BATCH="${BATCH:-auto}"
NAME="${NAME:-smolvla_goto}"; OUT="outputs/$NAME"; LOG="logs/train_${NAME}.log"; PIDF="outputs/${NAME}.pid"
DATA="data/lerobot/carter_goto"
VENV="../../.venv-vla"; MODELS_PY="$VENV/bin/python"
mkdir -p outputs logs

trainer_pid() { pgrep -f "[l]erobot-train.*(--output_dir=$OUT|$OUT/)" | head -1; }   # fresh runs pass --output_dir, resumed ones --config_path=$OUT/...
running() { [ -n "$(trainer_pid)" ]; }

preflight() {
  [ -x "$MODELS_PY" ] || { echo "no $VENV: run ../07_so101_vla/tools/setup_vla_venv.sh"; exit 1; }
  grep -q "workbench patch" $VENV/lib/python3*/site-packages/lerobot/datasets/video_utils.py 2>/dev/null \
    || { echo "decoder-thread patch missing (training stalls on many-core hosts): run ../07_so101_vla/tools/setup_vla_venv.sh"; exit 1; }
  [ -f "$DATA/meta/info.json" ] || { cat <<EOT
dataset $DATA not found. Build it first:
  source ../../env.sh
  ./run.sh scripts/vla_collect.py --headless --episodes 300 --seed 0 --world 0 --out data/raw/run0
  ./run.sh scripts/vla_collect.py --headless --episodes 300 --seed 1 --world 1 --out data/raw/run1
  LD_LIBRARY_PATH=\$CONDA_PREFIX/lib ../../.venv-vla/bin/python tools/to_lerobot.py --raw data/raw --out $DATA
EOT
    exit 1; }
  nvidia-smi >/dev/null 2>&1 || { echo "no NVIDIA GPU visible"; exit 1; }
  FREE_GB=$(( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) / 1024 ))
  if [ "$BATCH" = auto ]; then   # ~0.3 GB per sample for SmolVLA (measured in 02 with 2 cameras); one camera here, so conservative
    BATCH=$(( (FREE_GB - 6) * 10 / 3 )); [ "$BATCH" -gt 128 ] && BATCH=128
    BATCH=$(( BATCH / 8 * 8 ))
  fi
  [ "$BATCH" -ge 8 ] || { echo "only ${FREE_GB} GB of GPU memory free (need ~8 GB for batch 8). Free the GPU or set BATCH."; exit 1; }
  echo "preflight ok: ${FREE_GB} GB GPU free -> batch $BATCH, $STEPS steps (a resume keeps the original run's settings), ckpt every $SAVE_FREQ, $WORKERS loader workers"
}

launch() {  # $@ = extra lerobot-train args
  export LD_LIBRARY_PATH=/opt/conda/envs/env_isaacsim/lib:${LD_LIBRARY_PATH:-}
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  setsid nohup $VENV/bin/lerobot-train "$@" ${EXTRA:-} > "$LOG" 2>&1 < /dev/null &
  echo $! > "$PIDF"
  echo "started (pid $(cat "$PIDF")), log: $LOG"
  echo "watch: ./train.sh status"
}

case "${1:-}" in
  start)
    running && { echo "already running (see status)"; exit 1; }
    [ -d "$OUT" ] && { echo "$OUT exists: use 'resume', or move it away to start fresh"; exit 1; }
    preflight
    launch --policy.type=smolvla --policy.pretrained_path=lerobot/smolvla_base \
      --policy.chunk_size=50 --policy.n_action_steps=10 --policy.empty_cameras=2 \
      --policy.scheduler_decay_steps="$STEPS" --policy.scheduler_warmup_steps=200 \
      --policy.push_to_hub=false --policy.device=cuda \
      --dataset.repo_id=local/carter_goto --dataset.root="$DATA" \
      --batch_size="$BATCH" --steps="$STEPS" --save_freq="$SAVE_FREQ" --log_freq=20 --num_workers="$WORKERS" \
      --trackio.enable=false --output_dir="$OUT"
    ;;
  resume)
    running && { echo "already running"; exit 1; }
    CFG="$OUT/checkpoints/last/pretrained_model/train_config.json"
    [ -f "$CFG" ] || { echo "no checkpoint to resume from ($CFG)"; exit 1; }
    preflight
    launch --config_path="$CFG" --resume=true
    ;;
  stop)   # signal only this run's process group (trainer + its loader workers), found via its --output_dir
    if running; then
      PID=$(trainer_pid); PGID=$(ps -o pgid= -p "$PID" | tr -d ' ')
      kill -- "-$PGID"; sleep 3; echo "stopped (process group $PGID)"
    else echo "not running"; fi
    ;;
  status)
    running && echo "RUNNING" || echo "not running"
    [ -f "$LOG" ] || exit 0
    tr '\r' '\n' < "$LOG" 2>/dev/null | grep -E "Training:" | tail -n 1 | sed -E 's/^Training: *//' | cut -c1-110 || true
    grep -oE "step:[0-9]+ .*loss:[0-9.]+" "$LOG" 2>/dev/null | sed -E 's/(step:[0-9]+) .*(loss:[0-9.]+)/\1 \2/' | tail -n 1 || true
    ls "$OUT/checkpoints" 2>/dev/null | tr '\n' ' ' | sed 's/^/checkpoints: /'; echo
    grep -E "Error|Traceback" "$LOG" 2>/dev/null | tail -n 2 || true
    ;;
  *) sed -n 2,13p "$0"; exit 1;;
esac
