#!/usr/bin/env bash
# Unattended (headless) SmolVLA fine-tuning on the RoArm demonstrations. No GUI, survives logout, resumable.
#
#   ./train_headless.sh start            preflight checks, then train in the background
#   ./train_headless.sh status           progress, speed, loss, newest checkpoint
#   ./train_headless.sh stop             stop the run (checkpoints stay; resume later)
#   ./train_headless.sh resume           continue from the newest checkpoint
#
# Knobs (env vars): STEPS=4000 SAVE_FREQ=500 WORKERS=12 BATCH=auto|<n> NAME=smolvla_roarm EXTRA="--some.lerobot=arg"
#                   DATASET=roarm_pick|roarm_objects (data/lerobot/<DATASET>, repo id local/<DATASET>)
# Objects task (pick by name, bigger dataset):
#   DATASET=roarm_objects NAME=smolvla_objects STEPS=20000 SAVE_FREQ=2000 ./train_headless.sh start
#   add EXTRA="--policy.train_expert_only=false" to also fine-tune the VLM (more memory; try if names get confused)
# Afterwards plug the model in:  tools/export_policy.sh last   (then ./run_vla.sh uses it)
set -euo pipefail
cd "$(dirname "$0")"
STEPS="${STEPS:-4000}"; SAVE_FREQ="${SAVE_FREQ:-500}"; WORKERS="${WORKERS:-12}"; BATCH="${BATCH:-auto}"
NAME="${NAME:-smolvla_roarm}"; OUT="outputs/$NAME"; if [ "$NAME" = smolvla_roarm ]; then LOG="logs/train_smolvla.log"; else LOG="logs/train_${NAME}.log"; fi; PIDF="outputs/${NAME}.pid"
DATASET="${DATASET:-roarm_pick}"; DATA="data/lerobot/$DATASET"
MODELS_PY="../../.venv-models/bin/python"
mkdir -p outputs logs

trainer_pid() { pgrep -f "[l]erobot-train.*(--output_dir=$OUT|$OUT/)" | head -1; }   # fresh runs pass --output_dir, resumed ones --config_path=$OUT/...
running() { [ -n "$(trainer_pid)" ]; }

preflight() {
  [ -x "$MODELS_PY" ] || { echo "no ../../.venv-models: run ../../setup.sh --models"; exit 1; }
  grep -q "workbench patch" ../../.venv-models/lib/python3*/site-packages/lerobot/datasets/video_utils.py 2>/dev/null \
    || { echo "decoder-thread patch missing (training stalls on many-core hosts): run ../../setup.sh --models"; exit 1; }
  [ -f "$DATA/meta/info.json" ] || { cat <<EOF
dataset $DATA not found. Build it first:
  source ../../env.sh
  python scripts/collect_demos.py --episodes 150 --seed 100 --out data/raw/run0
  python scripts/collect_demos.py --episodes 150 --seed 101 --out data/raw/run1      # stagger the starts
  LD_LIBRARY_PATH=\$CONDA_PREFIX/lib ../../.venv-models/bin/python tools/to_lerobot.py --raw data/raw --out $DATA
EOF
    exit 1; }
  nvidia-smi >/dev/null 2>&1 || { echo "no NVIDIA GPU visible"; exit 1; }
  FREE_GB=$(( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) / 1024 ))
  if [ "$BATCH" = auto ]; then   # measured: ~0.3 GB per sample in fp32 (bs 64 = 19 GB); keep 6 GB headroom
    BATCH=$(( (FREE_GB - 6) * 10 / 3 )); [ "$BATCH" -gt 128 ] && BATCH=128
    BATCH=$(( BATCH / 8 * 8 ))
  fi
  [ "$BATCH" -ge 8 ] || { echo "only ${FREE_GB} GB of GPU memory free (need ~8 GB for batch 8). Free the GPU or set BATCH."; exit 1; }
  echo "preflight ok: ${FREE_GB} GB GPU free -> batch $BATCH, $STEPS steps (a resume keeps the original run's settings), ckpt every $SAVE_FREQ, $WORKERS loader workers"
}

launch() {  # $@ = extra lerobot-train args
  export LD_LIBRARY_PATH=/opt/conda/envs/env_isaacsim/lib:${LD_LIBRARY_PATH:-}
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  setsid nohup ../../.venv-models/bin/lerobot-train "$@" ${EXTRA:-} > "$LOG" 2>&1 < /dev/null &
  echo $! > "$PIDF"
  echo "started (pid $(cat "$PIDF")), log: $LOG"
  echo "watch: ./train_headless.sh status"
}

case "${1:-}" in
  start)
    running && { echo "already running (see status)"; exit 1; }
    [ -d "$OUT" ] && { echo "$OUT exists: use 'resume', or move it away to start fresh"; exit 1; }
    preflight
    launch --policy.path=lerobot/smolvla_base --policy.empty_cameras=1 --policy.push_to_hub=false --policy.device=cuda \
      --dataset.repo_id="local/$DATASET" --dataset.root="$DATA" \
      --batch_size="$BATCH" --steps="$STEPS" --save_freq="$SAVE_FREQ" --log_freq=20 --num_workers="$WORKERS" \
      --policy.scheduler_decay_steps="$STEPS" --policy.scheduler_warmup_steps=200 \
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
  *) sed -n 2,11p "$0"; exit 1;;
esac
