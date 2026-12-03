#!/usr/bin/env bash
# Parallel demo collection for the objects task: N collectors, each with its own seed and output dir, starts staggered.
#   scripts/collect_many.sh 2 1000           # 2 workers x 1000 episodes -> data/raw/obj_w0, obj_w1 (resumable)
#   FIRST_SEED=300 scripts/collect_many.sh 2 500
# Logs: logs/collect_obj_w<i>.log. Stop: kill the pids printed (never a broad pkill -f; the GPU is shared).
# Collection is GPU-render-bound: two collectors used ~60 GB on the 80 GB A100 and more did not help (HISTORY.md).
# ~8 s/episode per collector -> 2 x 1000 episodes ~ 2.5 h.
set -eo pipefail
cd "$(dirname "$0")/.."
N="${1:?workers}"; EPS="${2:?episodes per worker}"; FIRST_SEED="${FIRST_SEED:-200}"
source ../../env.sh     # before set -u: conda activation trips nounset
set -u
mkdir -p logs
for i in $(seq 0 $((N - 1))); do
  seed=$((FIRST_SEED + i)); [ "$seed" -lt 1000 ] || { echo "seed $seed >= 1000 is an eval seed"; exit 1; }
  setsid nohup python scripts/collect_demos.py --task objects --episodes "$EPS" --seed "$seed" \
    --out "data/raw/obj_w$i" > "logs/collect_obj_w$i.log" 2>&1 < /dev/null &
  echo "worker $i seed $seed pid $! -> data/raw/obj_w$i (log logs/collect_obj_w$i.log)"
  sleep 20   # stagger Isaac Sim start-ups
done
echo "progress: grep -h saved logs/collect_obj_w*.log | tail -n $N"
