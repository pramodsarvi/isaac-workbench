#!/usr/bin/env bash
# Unattended (headless) SmolVLA fine-tuning on the SO-101 Task A demos (copied from 02_roarm_m2s_pick/train_headless.sh). No GUI, survives logout, resumable.
#
#   ./train.sh start            preflight checks, then train in the background
#   ./train.sh status           progress, speed, loss, newest checkpoint
#   ./train.sh stop             stop the run (checkpoints stay; resume later)
#   ./train.sh resume           continue from the newest checkpoint
#
# Knobs (env vars): POLICY=smolvla|pi05|groot STEPS=4000 SAVE_FREQ=500 WORKERS=12 BATCH=auto|<n> NAME=<policy>_taskA
#                   EXTRA="--some.lerobot=arg"
# Per-policy settings follow LeRobot 0.7.0 docs (docs/source/pi05.mdx, groot.mdx). pi0.5 needs the gated
# google/paligemma-3b-pt-224 tokenizer: accept its license and `../../.venv-vla/bin/hf auth login` first.
# Afterwards plug the model in:  CKPT=$OUT/checkpoints/last/pretrained_model ./eval.sh(then CKPT=... ./eval.sh)
set -euo pipefail
cd "$(dirname "$0")"
STEPS="${STEPS:-4000}"; SAVE_FREQ="${SAVE_FREQ:-500}"; WORKERS="${WORKERS:-12}"; BATCH="${BATCH:-auto}"
POLICY="${POLICY:-smolvla}"
NAME="${NAME:-${POLICY}_taskA}"; OUT="outputs/$NAME"; LOG="logs/train_${NAME}.log"; PIDF="outputs/${NAME}.pid"
DATA="data/lerobot/so101_taskA"
VENV="../../.venv-vla"; MODELS_PY="$VENV/bin/python"
mkdir -p outputs logs

trainer_pid() { pgrep -f "[l]erobot-train.*(--output_dir=$OUT|$OUT/)" | head -1; }   # fresh runs pass --output_dir, resumed ones --config_path=$OUT/...
running() { [ -n "$(trainer_pid)" ]; }

preflight() {
  [ -x "$MODELS_PY" ] || { echo "no $VENV: run tools/setup_vla_venv.sh"; exit 1; }
  grep -q "workbench patch" $VENV/lib/python3*/site-packages/lerobot/datasets/video_utils.py 2>/dev/null \
    || { echo "decoder-thread patch missing (training stalls on many-core hosts): run tools/setup_vla_venv.sh"; exit 1; }
  [ -f "$DATA/meta/info.json" ] || { cat <<EOF
dataset $DATA not found. Build it first:
  source ../../env.sh
  ./run.sh scripts/collect_demos.py --episodes 300 --seed 0 --out data/raw/run0
  ./run.sh scripts/collect_demos.py --episodes 300 --seed 1 --out data/raw/run1 --dr 1
  LD_LIBRARY_PATH=\$CONDA_PREFIX/lib ../../.venv-vla/bin/python tools/to_lerobot.py --raw data/raw --out $DATA
EOF
    exit 1; }
  nvidia-smi >/dev/null 2>&1 || { echo "no NVIDIA GPU visible"; exit 1; }
  FREE_GB=$(( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) / 1024 ))
  if [ "$BATCH" = auto ]; then   # GB per sample: smolvla 0.3 (measured in 02); pi05/groot are ESTIMATES, tune on the box
    case "$POLICY" in smolvla) PER10=3; CAP=128;; pi05) PER10=15; CAP=32;; groot) PER10=6; CAP=64;;
      *) echo "POLICY must be smolvla, pi05 or groot"; exit 1;; esac
    BATCH=$(( (FREE_GB - 6) * 10 / PER10 )); [ "$BATCH" -gt $CAP ] && BATCH=$CAP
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
  echo "watch: ./train_headless.sh status"
}

case "${1:-}" in
  start)
    running && { echo "already running (see status)"; exit 1; }
    [ -d "$OUT" ] && { echo "$OUT exists: use 'resume', or move it away to start fresh"; exit 1; }
    preflight
    case "$POLICY" in
      smolvla) PARGS=(--policy.path=lerobot/smolvla_base --policy.empty_cameras=1
                      --policy.scheduler_decay_steps="$STEPS" --policy.scheduler_warmup_steps=200) ;;
      pi05)    PARGS=(--policy.type=pi05 --policy.pretrained_path=lerobot/pi05_base
                      --policy.normalization_mapping='{"ACTION": "MEAN_STD", "STATE": "MEAN_STD", "VISUAL": "IDENTITY"}'
                      --policy.n_action_steps=10 --policy.empty_cameras=1 --policy.gradient_checkpointing=true
                      --policy.dtype=bfloat16 --policy.scheduler_decay_steps="$STEPS" --policy.scheduler_warmup_steps=200) ;;
      groot)   PARGS=(--policy.type=groot --policy.base_model_path=nvidia/GR00T-N1.7-3B
                      --policy.embodiment_tag=new_embodiment --policy.chunk_size=16 --policy.n_action_steps=16
                      --policy.use_relative_actions=true --policy.relative_exclude_joints='["gripper"]'
                      --policy.use_bf16=true --use_policy_training_preset=true) ;;
      *) echo "POLICY must be smolvla, pi05 or groot"; exit 1 ;;
    esac
    launch "${PARGS[@]}" --policy.push_to_hub=false --policy.device=cuda \
      --dataset.repo_id=local/so101_taskA --dataset.root="$DATA" \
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
  *) sed -n 2,11p "$0"; exit 1;;
esac
