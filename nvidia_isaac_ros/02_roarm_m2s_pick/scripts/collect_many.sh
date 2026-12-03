#!/usr/bin/env bash
# Parallel demo collection for the objects task: N collectors, each with its own seed and output dir, starts staggered.
#   scripts/collect_many.sh 6 400            # 6 workers x 400 episodes -> data/raw/obj_w0..obj_w5 (resumable)
#   FIRST_SEED=300 scripts/collect_many.sh 4 500
# Logs: logs/collect_obj_w<i>.log. Stop: kill the pids printed (never a broad pkill -f; the GPU is shared).
# Collection is GPU-render-bound (~30 GB per collector was seen on the A100); check nvidia-smi before raising N.
set -euo pipefail
cd "$(dirname "$0")/.."
N="${1:?workers}"; EPS="${2:?episodes per worker}"; FIRST_SEED="${FIRST_SEED:-200}"
source ../../env.sh
mkdir -p logs
for i in $(seq 0 $((N - 1))); do
  seed=$((FIRST_SEED + i)); [ "$seed" -lt 1000 ] || { echo "seed $seed >= 1000 is an eval seed"; exit 1; }
  setsid nohup python scripts/collect_demos.py --task objects --episodes "$EPS" --seed "$seed" \
    --out "data/raw/obj_w$i" > "logs/collect_obj_w$i.log" 2>&1 < /dev/null &
  echo "worker $i seed $seed pid $! -> data/raw/obj_w$i (log logs/collect_obj_w$i.log)"
  sleep 20   # stagger Isaac Sim start-ups
done
echo "progress: grep -h saved logs/collect_obj_w*.log | tail -n $N"
