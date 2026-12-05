#!/usr/bin/env bash
# Ordered, resumable GPU-box pipeline for 10 Phase D (indoor drone inventory scan). See gpu/RUNBOOK.md.
# Re-run any time: each step skips when its log exists and contains PASS; FORCE=1 re-runs. NOT RUN YET (no GPU here).
#
#   gpu/run_all.sh                 all steps            DRY_RUN=1 gpu/run_all.sh   print what would run
#   FROM=3 gpu/run_all.sh          start at step 3      ONLY=4 gpu/run_all.sh      one step
#   PRIMITIVE=1 gpu/run_all.sh     box stand-in body instead of the imported cf2 USD
# Steps: 0 env + CPU tests   1 MJCF -> USD import   2 hover check (+ first camera frame)   3 single-drone scan
#        4 multi-drone scan (3 drones)   5 mock vs Isaac report comparison
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"            # 10_crazyflie_swarm
WB="$(cd "$HERE/../.." && pwd)"
FROM="${FROM:-0}"; ONLY="${ONLY:-}"; DRY_RUN="${DRY_RUN:-0}"; FORCE="${FORCE:-0}"
EXTRA=""; [ "${PRIMITIVE:-0}" = 1 ] && EXTRA="--primitive"
LOG="$HERE/logs/gpu_run_all.log"; mkdir -p "$HERE/logs"

say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
run() { say "+ $*"; [ "$DRY_RUN" = 1 ] || eval "$@"; }
want() { [ -n "$ONLY" ] && { [ "$ONLY" = "$1" ]; return; }; [ "$1" -ge "$FROM" ]; }
done_ok() { [ "$FORCE" != 1 ] && [ -f "$1" ] && grep -q "$2" "$1"; }
env_on() { [ "$DRY_RUN" = 1 ] && return 0; set +u; source "$WB/env.sh"; set -u; }

# ---------------- 0. environment + CPU tests ----------------
if want 0; then
  if done_ok "$HERE/logs/gpu_step0.log" "passed"; then say "step 0: skip (CPU tests passed before)"
  else
    say "step 0: environment + CPU tests"
    [ "$DRY_RUN" = 1 ] || nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | tee -a "$LOG" || { say "no GPU"; exit 1; }
    env_on
    run "python -c 'import yaml, cv2, scipy'" || { say "env_isaacsim lacks yaml, cv2, scipy: never pip-install into it (workbench rule); fix the env"; exit 1; }
    run "(cd $HERE && python -m pytest -q tests 2>&1 | tail -3 | tee logs/gpu_step0.log)"
  fi
fi

# ---------------- 1. MJCF -> USD ----------------
if want 1; then
  if [ "$FORCE" != 1 ] && [ -f "$HERE/assets/usd/crazyflie/cf2.usda" ]; then say "step 1: skip (USD present)"
  else say "step 1: import cf2.xml (check logs/import_report.json: one rigid body, mass 0.027)"
    env_on; run "(cd $HERE && python tools/import_mjcf.py 2>&1 | tee logs/gpu_step1.log)"; fi
fi

# ---------------- 2. hover check in the warehouse scene ----------------
if want 2; then
  if done_ok "$HERE/logs/gpu_step2.log" "^PASS"; then say "step 2: skip (PASS before)"
  else say "step 2: hover check (z 0.6 m +- 5 cm, lands, camera frame -> logs/isaac_hover_frame.png)"
    env_on; run "(cd $HERE && python gpu/scan_isaac.py --hover-check --headless $EXTRA 2>&1 | tee logs/gpu_step2.log)"
    [ "$DRY_RUN" = 1 ] || grep -q "^PASS" "$HERE/logs/gpu_step2.log" || { say "step 2 FAILED: see RUNBOOK 'hover fails'"; exit 1; }
  fi
fi

# ---------------- 3. single-drone scan ----------------
if want 3; then
  if done_ok "$HERE/logs/gpu_step3.log" "^PASS"; then say "step 3: skip (PASS before)"
  else say "step 3: single-drone scan (multiple sorties, battery swaps simulated; ~15-30 min wall)"
    env_on; run "(cd $HERE && python gpu/scan_isaac.py --scan --n 1 --headless --save-frames $EXTRA 2>&1 | tee logs/gpu_step3.log)"
    [ "$DRY_RUN" = 1 ] || grep -q "^PASS" "$HERE/logs/gpu_step3.log" || { say "step 3 FAILED: see RUNBOOK 'scan fails'"; exit 1; }
  fi
fi

# ---------------- 4. multi-drone scan ----------------
if want 4; then
  if done_ok "$HERE/logs/gpu_step4.log" "^PASS"; then say "step 4: skip (PASS before)"
  else say "step 4: 3-drone scan (min separation > 0.2 m, counts match the map)"
    env_on; run "(cd $HERE && python gpu/scan_isaac.py --scan --n 3 --headless $EXTRA 2>&1 | tee logs/gpu_step4.log)"
    [ "$DRY_RUN" = 1 ] || grep -q "^PASS" "$HERE/logs/gpu_step4.log" || { say "step 4 FAILED"; exit 1; }
  fi
fi

# ---------------- 5. compare with the mock ----------------
if want 5; then
  say "step 5: mock run of the same map for comparison (CPU)"
  env_on; run "(cd $HERE && python scripts/scan_app.py --run --n 3 2>&1 | tail -30 | tee logs/gpu_step5.log)"
  say "compare reports/*isaac* vs the newest mock report: same rows; Isaac flight_s vs est_s within ~20 %"
fi
say "done. Next: tick README Phase D Isaac items, HISTORY entry, tools/push_stage.sh"
