#!/usr/bin/env bash
# One ordered, resumable GPU-box pipeline for the desk sorter (see gpu/RUNBOOK.md). Re-run it any time: every step
# skips when its output is complete, background steps (collection, training) are waited for, and a half-done step
# resumes (collect_demos resumes per dir, train_headless.sh resume).
#
#   gpu/run_all.sh                 all steps            DRY_RUN=1 gpu/run_all.sh   print what would run
#   FROM=4 gpu/run_all.sh          start at step 4      ONLY=6 gpu/run_all.sh      one step
# Knobs: WORKERS=2 EPS=1000 (collection: WORKERS x EPS episodes)  STEPS=12000 SAVE_FREQ=1000 NAME=smolvla_objects
#        EVAL_EPS=100 E2E_EPS=10 MIN_FREE_GB=150
# Steps: 0 env check  1 expert upper bound  2 collect  3 to_lerobot  4 train  5 export  6 eval x3 splits  7 app e2e
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"            # 12_desk_sorter_roarm
R02="$(cd "$HERE/../02_roarm_m2s_pick" && pwd)"
WB="$(cd "$HERE/../.." && pwd)"
WORKERS="${WORKERS:-2}"; EPS="${EPS:-1000}"; STEPS="${STEPS:-12000}"; SAVE_FREQ="${SAVE_FREQ:-1000}"
NAME="${NAME:-smolvla_objects}"; EVAL_EPS="${EVAL_EPS:-100}"; E2E_EPS="${E2E_EPS:-10}"; MIN_FREE_GB="${MIN_FREE_GB:-150}"
FROM="${FROM:-0}"; ONLY="${ONLY:-}"; DRY_RUN="${DRY_RUN:-0}"
DATASET=roarm_objects; DATA="$R02/data/lerobot/$DATASET"
FINAL_CKPT="$R02/outputs/$NAME/checkpoints/$(printf %06d "$STEPS")"
LOG="$HERE/logs/gpu_run_all.log"; mkdir -p "$HERE/logs"

say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
run() { say "+ $*"; [ "$DRY_RUN" = 1 ] || eval "$@"; }
want() { [ -n "$ONLY" ] && { [ "$ONLY" = "$1" ]; return; }; [ "$1" -ge "$FROM" ]; }
episodes() { { ls "$R02"/data/raw/obj_w*/ep_*.npz 2>/dev/null || true; } | wc -l | tr -d ' '; }
collectors() { pgrep -f "[c]ollect_demos.py --task objects" || true; }
training() { pgrep -f "[l]erobot-train.*outputs/$NAME" >/dev/null 2>&1; }   # same pattern as train_headless.sh
env_on() { [ "$DRY_RUN" = 1 ] && return 0; set +u; source "$WB/env.sh"; set -u; }

# ---------------- 0. environment ----------------
if want 0; then
  say "step 0: environment check"
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | tee -a "$LOG" || { say "no GPU"; exit 1; }
  FREE=$(df -Pk "$R02" | awk 'NR==2 {print int($4/1048576)}')
  say "disk free at 02: ${FREE} GB (need ~${MIN_FREE_GB} GB for raw demos + dataset + checkpoints, see RUNBOOK)"
  [ "$FREE" -ge "$MIN_FREE_GB" ] || [ "$(episodes)" -gt 0 ] || { say "not enough disk (MIN_FREE_GB to override)"; exit 1; }
  [ -x "$WB/.venv-models/bin/python" ] || run "(cd $WB && ./setup.sh --models)"
  # CPU tests in a plain venv (02 HANDOFF: pxr-dependent tests must not run inside the Isaac env); non-fatal
  run "( [ -x $HERE/.venv/bin/python ] || (python3 -m venv $HERE/.venv && $HERE/.venv/bin/pip install -q -r $HERE/requirements.txt) ) && (cd $HERE && .venv/bin/python -m pytest -q tests) || echo 'WARNING: CPU tests failed or could not run'"
  env_on
  # never pip-install into env_isaacsim (workbench rule); pyserial is only needed for the real arm (lazy import)
  run "python -c 'import yaml' || { echo 'env_isaacsim lacks pyyaml: rebuild it with ../../setup.sh, do not pip-install into it'; exit 1; }"
  run "python -c 'import isaacsim, numpy, scipy, yaml' && echo env ok"
fi

# ---------------- 1. expert upper bound in Isaac Sim (02) ----------------
if want 1; then
  OUT="$R02/logs/eval_expert_seen.json"
  if [ -f "$OUT" ]; then say "step 1: skip ($OUT exists)"; else
    say "step 1: scripted expert upper bound, 50 seen scenes (~15 min)"
    env_on; run "(cd $R02 && python scripts/run_vla.py --objects --expert --headless --episodes 50 --record --name expert)"
    say "check $R02/logs/vla_demo.gif and per-object success in $OUT before collecting (02 HANDOFF: tune grasp_z etc.)"
  fi
fi

# ---------------- 2. demo collection (background workers, resumable) ----------------
if want 2; then
  TARGET=$((WORKERS * EPS))
  if [ "$(episodes)" -ge "$TARGET" ]; then say "step 2: skip ($(episodes)/$TARGET episodes)"; else
    if [ -z "$(collectors)" ]; then
      say "step 2: collecting $WORKERS x $EPS episodes (~8 s/episode/worker: ~$((EPS * 8 / 3600 + 1)) h)"
      run "(cd $R02 && scripts/collect_many.sh $WORKERS $EPS)"
    else say "step 2: collectors already running: $(collectors | tr '\n' ' ')"; fi
    if [ "$DRY_RUN" != 1 ]; then
      while [ -n "$(collectors)" ]; do say "  collecting: $(episodes)/$TARGET"; sleep 300; done
      [ "$(episodes)" -ge "$TARGET" ] || { say "collectors exited at $(episodes)/$TARGET: see $R02/logs/collect_obj_w*.log, re-run to resume"; exit 1; }
    fi
  fi
fi

# ---------------- 3. convert to LeRobot ----------------
if want 3; then
  STAMP="$DATA.converted_episodes"
  if [ -f "$DATA/meta/info.json" ] && [ -f "$STAMP" ] && [ "$(cat "$STAMP")" = "$(episodes)" ]; then
    say "step 3: skip ($DATA holds $(cat "$STAMP") episodes)"
  else
    N=$(episodes); say "step 3: to_lerobot on $N episodes (~25 min per 300: ~$((N * 25 / 300 / 60 + 1)) h)"
    env_on
    run "(cd $R02 && LD_LIBRARY_PATH=\$CONDA_PREFIX/lib ../../.venv-models/bin/python tools/to_lerobot.py --raw data/raw --glob 'obj_*' --out data/lerobot/$DATASET --repo-id local/$DATASET > logs/to_lerobot_objects.log 2>&1)"
    [ "$DRY_RUN" = 1 ] || echo "$N" > "$STAMP"
  fi
fi

# ---------------- 4. train SmolVLA (background, resumable) ----------------
if want 4; then
  if [ -d "$FINAL_CKPT" ]; then say "step 4: skip ($FINAL_CKPT exists)"; else
    T="cd $R02 && DATASET=$DATASET NAME=$NAME STEPS=$STEPS SAVE_FREQ=$SAVE_FREQ ./train_headless.sh"
    if training; then say "step 4: training already running"
    elif [ -d "$R02/outputs/$NAME/checkpoints/last" ]; then say "step 4: resuming training"; run "($T resume)"
    elif [ -d "$R02/outputs/$NAME" ]; then say "step 4: $R02/outputs/$NAME exists without a checkpoint: move it away"; exit 1
    else say "step 4: training $STEPS steps, ckpt every $SAVE_FREQ (~7-9 h for 12k on a free A100)"; run "($T start)"; fi
    if [ "$DRY_RUN" != 1 ]; then
      sleep 60
      while training; do { (eval "$T status") 2>&1 || true; } | sed -n 2,4p | tee -a "$LOG"; sleep 600; done
      [ -d "$FINAL_CKPT" ] || { say "training stopped before $FINAL_CKPT: '$T status', then re-run (resumes)"; exit 1; }
    fi
  fi
fi

# ---------------- 5. export the policy ----------------
if want 5; then
  WANT="$NAME-$(printf %06d "$STEPS")"
  if [ "$(readlink "$R02/policies/active" 2>/dev/null || true)" = "$WANT" ]; then say "step 5: skip (policies/active -> $WANT)"
  else run "(cd $R02 && RUN=$NAME tools/export_policy.sh last)"; fi
fi

# ---------------- 6. closed-loop eval, 3 splits (02 run_vla.py) ----------------
if want 6; then
  for SPLIT in seen unseen_phrasing unseen_object; do
    OUT="$R02/logs/eval_${NAME}_${SPLIT}.json"
    if [ -f "$OUT" ]; then say "step 6: skip $SPLIT ($OUT exists)"; continue; fi
    say "step 6: eval $SPLIT, $EVAL_EPS scenes (~20-40 min)"
    run "(cd $R02 && CKPT=policies/active ./run_vla.sh --headless --objects --split $SPLIT --episodes $EVAL_EPS --name $NAME)"
  done
  [ "$DRY_RUN" = 1 ] || for S in seen unseen_phrasing unseen_object; do
    python3 -c "import json;d=json.load(open('$R02/logs/eval_${NAME}_$S.json'));print('$S', d['success_rate'], d['ci95'], 'wrong', d['wrong_object_rate'])" | tee -a "$LOG"; done
fi

# ---------------- 7. desk-sorter app end-to-end in Isaac Sim ----------------
if want 7; then
  env_on
  for POL in expert vla; do
    OUT="$HERE/logs/sim_e2e_$POL.json"
    if [ -f "$OUT" ]; then say "step 7: skip $POL ($OUT exists)"; continue; fi
    if [ "$POL" = vla ] && ! curl -s -o /dev/null -X POST http://127.0.0.1:8766/reset; then
      run "(cd $R02 && LD_LIBRARY_PATH=\$CONDA_PREFIX/lib ../../.venv-models/bin/python src/roarm/vla_server.py --checkpoint policies/active > logs/vla_server.log 2>&1 &)"
      [ "$DRY_RUN" = 1 ] || until curl -s -o /dev/null -X POST http://127.0.0.1:8766/reset; do sleep 3; done
    fi
    say "step 7: app e2e ($POL), $E2E_EPS scenes"
    run "(cd $HERE && python scripts/sim_e2e.py --headless --policy $POL --episodes $E2E_EPS)"
  done
fi
say "done. Results: $R02/logs/eval_${NAME}_*.json, $HERE/logs/sim_e2e_*.json. Update HISTORY.md/HANDOFF.md, then push."
