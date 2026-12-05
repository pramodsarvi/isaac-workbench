#!/usr/bin/env bash
# Ordered, resumable GPU-box pipeline for 08 (LeKiwi fetch & inventory). See gpu/RUNBOOK.md. Re-run any time: each
# step skips when its output exists and passed; FORCE=1 re-runs. NOT RUN YET (written without a GPU).
#
#   gpu/run_all.sh                 all steps            DRY_RUN=1 gpu/run_all.sh   print what would run
#   FROM=3 gpu/run_all.sh          start at step 3      ONLY=4 gpu/run_all.sh      one step
# Steps: 0 env + CPU tests  1 fetch assets  2 URDF import  3 drive-to-table (stage 1, both base modes)
#        4 app end to end in sim (drive, QR inventory, fetch)  5 (future) demo collection + SmolVLA: prints the plan
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"            # 08_lekiwi_mobile_pick
WB="$(cd "$HERE/../.." && pwd)"
FROM="${FROM:-0}"; ONLY="${ONLY:-}"; DRY_RUN="${DRY_RUN:-0}"; FORCE="${FORCE:-0}"
LOG="$HERE/logs/gpu_run_all.log"; mkdir -p "$HERE/logs"

say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
run() { say "+ $*"; [ "$DRY_RUN" = 1 ] || eval "$@"; }
want() { [ -n "$ONLY" ] && { [ "$ONLY" = "$1" ]; return; }; [ "$1" -ge "$FROM" ]; }
done_ok() { [ "$FORCE" != 1 ] && [ -f "$1" ] && grep -q "$2" "$1"; }
env_on() { [ "$DRY_RUN" = 1 ] && return 0; set +u; source "$WB/env.sh"; set -u; }

# ---------------- 0. environment + CPU tests ----------------
if want 0; then
  say "step 0: environment check"
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | tee -a "$LOG" || { say "no GPU"; exit 1; }
  run "( [ -x $HERE/.venv/bin/python ] || (python3 -m venv $HERE/.venv && $HERE/.venv/bin/pip install -q numpy pyyaml pytest opencv-python-headless) ) && (cd $HERE && .venv/bin/python -m pytest -q tests | tail -3) || echo 'WARNING: CPU tests failed or could not run'"
  env_on
  run "python -c 'import yaml, cv2'" || { say "env_isaacsim lacks yaml, cv2: never pip-install into it (workbench rule); fix the env"; exit 1; }
  run "python -c 'import isaacsim, numpy, yaml, cv2' && echo env ok"
  [ -f "$HERE/../02_roarm_m2s_pick/assets/objects/catalog.json" ] || { say "02's object catalog missing (git pull)"; exit 1; }
  [ -f "$HERE/../07_so101_vla/assets/robots/so101/urdf/so101.urdf" ] || { say "07's SO-101 URDF missing (git pull)"; exit 1; }
fi

# ---------------- 1. fetch LeKiwi URDF + meshes ----------------
if want 1; then
  if [ "$FORCE" != 1 ] && [ -f "$HERE/assets/robots/lekiwi/upstream/URDF/LeKiwi.urdf" ]; then say "step 1: skip (URDF present)"
  else say "step 1: fetch assets (~58 MB)"; run "(cd $HERE && ./tools/fetch_assets.sh)"; fi
fi

# ---------------- 2. URDF -> USD ----------------
if want 2; then
  if [ "$FORCE" != 1 ] && ls "$HERE"/assets/robots/lekiwi/usd/*/*.usda >/dev/null 2>&1; then say "step 2: skip (USD present)"
  else
    say "step 2: import URDF (check: 9 joints, no WARNING)"
    env_on; run "(cd $HERE && python tools/import_urdf.py 2>&1 | tee logs/import_urdf.log)"
  fi
fi

# ---------------- 3. stage-1 drive-to-table check ----------------
if want 3; then
  for mode in kinematic wheels; do
    OUT="$HERE/logs/drive_$mode.log"
    if done_ok "$OUT" "REACHED pre-grasp"; then say "step 3: skip $mode (REACHED in $OUT)"; continue; fi
    say "step 3: drive to table, base mode $mode"
    env_on; run "(cd $HERE && python scripts/run_sim.py --headless --drive-to-table --target lemon --base-mode $mode --steps 1500 2>&1 | tee $OUT) || true"
    [ "$DRY_RUN" = 1 ] || grep -q "REACHED pre-grasp" "$OUT" || say "  $mode: NOT REACHED - see HANDOFF next steps (wheel signs, scrub). kinematic must pass; wheels is a measurement."
  done
  [ "$DRY_RUN" = 1 ] || grep -q "REACHED pre-grasp" "$HERE/logs/drive_kinematic.log" || { say "kinematic drive failed: fix before step 4"; exit 1; }
fi

# ---------------- 4. app end to end in sim ----------------
if want 4; then
  OUT="$HERE/logs/sim_e2e.log"
  if done_ok "$OUT" "SIM E2E PASS"; then say "step 4: skip (PASS in $OUT)"; else
    say "step 4: app end to end (drive, inventory via rendered QR, fetch lemon) -> logs/sim_e2e.json, logs/sim_e2e/*.png"
    env_on; run "(cd $HERE && python scripts/sim_e2e.py --headless 2>&1 | tee $OUT) || true"
    if [ "$DRY_RUN" != 1 ] && ! grep -q "SIM E2E PASS" "$OUT"; then
      say "  FAIL: look at logs/sim_e2e/*_front.png and RUNBOOK 'If step 4 fails'. Re-run per check: python scripts/sim_e2e.py --headless --only drive"
      exit 1
    fi
  fi
fi

# ---------------- 5. future: demos + SmolVLA with a base+arm action ----------------
if want 5; then
  say "step 5: not implemented yet (README stages 3-5, RUNBOOK 'Stage plan'). Nothing to run."
fi
say "done"
