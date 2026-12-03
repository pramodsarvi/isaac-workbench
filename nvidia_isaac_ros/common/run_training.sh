#!/usr/bin/env bash
# One command for the whole locomotion pipeline on a GPU box. Idempotent: re-running resumes where it stopped.
#   common/run_training.sh duck            # open_duck_mini: checks -> assets -> preflight -> quick run -> full run -> eval/export
#   common/run_training.sh navbot
#   common/run_training.sh microduck     # Pollen recipe: ITERS 3000, LR 1e-3 adaptive (05_microduck)
#   common/run_training.sh go2           # Unitree Go2 rough-terrain velocity policy (09_go2_locomotion): LR 1e-3 adaptive
#   common/run_training.sh all             # duck and navbot in parallel (half the envs each)
#   common/run_training.sh duck --quick    # stop after the 50-iteration quick run
# Env overrides: ENVS (4096), ITERS (1500), MAX_MIN (0 = no limit), SEED (0), LR (3e-4), RUN (walk|balance), FG=1 (foreground).
# Logs: <project>/logs/pipeline_*.log; status: tail it, or `ls <project>/logs/<run>/`.
set -uo pipefail
NR="$(cd "$(dirname "$0")/.." && pwd)"; WB="$(dirname "$NR")"
die(){ echo "[run_training] FAIL: $*" >&2; exit 1; }
say(){ echo "[run_training] $(date +%H:%M:%S) $*"; }

target="${1:-}"; shift || true; QUICK=0; [ "${1:-}" = "--quick" ] && QUICK=1
case "$target" in
  duck)   P="$NR/03_open_duck_mini_v2";  RUN="${RUN:-walk}" ;;
  navbot) P="$NR/04_navbot_en01"; RUN="${RUN:-balance}" ;;
  microduck) P="$NR/05_microduck"; RUN="${RUN:-walk}"; ITERS="${ITERS:-3000}"; LR="${LR:-1e-3}" ;;
  go2)    P="$NR/09_go2_locomotion"; RUN="${RUN:-rough}"; ITERS="${ITERS:-1500}"; LR="${LR:-1e-3}" ;;
  all)
    GPU_MB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1)
    E="${ENVS:-4096}"; [ "${GPU_MB:-0}" -lt 40000 ] && E=$((E / 2))
    say "launching duck and navbot in parallel with ENVS=$((E / 2)) each (free GPU ${GPU_MB:-?} MB)"
    QA=(); [ "$QUICK" = 1 ] && QA=(--quick)
    ENVS=$((E / 2)) FG=1 "$0" duck "${QA[@]+"${QA[@]}"}" & p1=$!
    sleep 60   # stagger Isaac Sim startup (shader cache, extension registry)
    ENVS=$((E / 2)) FG=1 "$0" navbot "${QA[@]+"${QA[@]}"}" & p2=$!
    wait $p1; r1=$?; wait $p2; r2=$?
    say "duck exit $r1, navbot exit $r2"; exit $(( r1 || r2 )) ;;
  *) sed -n 2,10p "$0"; exit 2 ;;
esac

# detach unless FG=1 so an ssh drop does not kill a multi-hour run
if [ "${FG:-0}" != 1 ]; then
  mkdir -p "$P/logs"; LOG="$P/logs/pipeline_$(date +%Y%m%d_%H%M%S).log"
  FG=1 setsid nohup "$0" "$target" "$@" > "$LOG" 2>&1 < /dev/null &
  echo "started in background (pid $!). Follow: tail -f $LOG   Stop safely: kill $!  (state is saved)"; exit 0
fi

cd "$P" || die "no $P"
ENVS="${ENVS:-4096}"; ITERS="${ITERS:-1500}"; MAX_MIN="${MAX_MIN:-0}"; SEED="${SEED:-0}"; LR="${LR:-3e-4}"
EXTRA=()

say "1/7 checks ($P)"
command -v nvidia-smi >/dev/null || die "no nvidia-smi: this needs an NVIDIA GPU box"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
[ "$FREE" -lt 6000 ] && die "only ${FREE} MB GPU memory free (shared box?); wait or lower ENVS"
[ "$FREE" -lt 20000 ] && [ "$ENVS" -gt 1024 ] && { say "low GPU memory (${FREE} MB): ENVS $ENVS -> 1024"; ENVS=1024; }
DISK=$(df -Pm . | awk 'NR==2{print $4}'); [ "$DISK" -lt 5000 ] && die "less than 5 GB disk free"
[ -f "$WB/env.sh" ] || die "missing $WB/env.sh"
set +u; source "$WB/env.sh" || die "env.sh failed: run $WB/setup.sh"; set -u
python -c "import isaacsim" 2>/dev/null || die "isaacsim not importable in this env: run $WB/setup.sh"

say "2/7 Isaac Lab"
if ! python -c "import isaaclab" 2>/dev/null; then
  say "Isaac Lab missing: installing (./setup_lab.sh). If this fails, check out the Isaac Lab branch/tag that matches Isaac Sim 6.1."
  ./setup_lab.sh || die "Isaac Lab install failed"
fi
python -c "import isaaclab; print('isaaclab', getattr(isaaclab, '__version__', '?'))"

say "3/7 assets"
if [ "$target" = microduck ]; then
  [ -f logs/import_report.json ] || ./prepare.sh || die "prepare.sh failed (fetch/MuJoCo check/MJCF import/stand check)"
  python -c "import json,sys;r=json.load(open('logs/import_report.json'));sys.exit(0 if r.get('ok') else 1)" || die "import checks failed: see logs/import_report.json"
elif [ "$target" = go2 ]; then
  ./tools/fetch_assets.sh || die "mesh fetch failed (needs network)"
  [ -f assets/usd/go2/import_report.json ] || python scripts/import_urdf.py || die "URDF import failed"
  rm -f logs/stand_check.json; ./run.sh --headless --steps 1000 || true      # Kit may swallow the exit code
  python -c "import json,sys;sys.exit(0 if json.load(open('logs/stand_check.json')).get('ok') else 1)" \
    || die "stand check failed: Go2 does not stand under PD (logs/stand_check.json, output above)"
elif [ "$target" = duck ]; then
  [ -f assets/usd/open_duck_mini/robot/robot.usda ] || python scripts/import_urdf.py || die "URDF import failed"
  [ -f assets/usd/open_duck_mini/robot/robot.usda ] || die "USD not produced at assets/usd/open_duck_mini/robot/robot.usda"
else
  if [ ! -f assets/model/navbot_en01.urdf ] && ! ls assets/model/*.urdf >/dev/null 2>&1; then
    [ -x "$WB/.venv-cad/bin/python" ] || { python -m venv --system-site-packages "$WB/.venv-cad" && "$WB/.venv-cad/bin/pip" -q install cadquery-ocp; } || die "cad venv"
    "$WB/.venv-cad/bin/python" scripts/build_model.py || die "build_model.py failed (needs network to clone upstream)"
  fi
  python scripts/check_model.py || die "four-bar loop check failed"
  [ -f assets/usd/navbot_en01/navbot_en01/navbot_en01.usda ] || python scripts/import_urdf.py || die "URDF import failed"
fi

say "4/7 preflight (4 envs, random actions): try all features, then drop the riskiest ones one at a time"
# Each feature uses Isaac Lab APIs that were never run here; a failing one is dropped rather than blocking training.
if [ "$target" = duck ] || [ "$target" = microduck ] || [ "$target" = go2 ]; then CHAIN=("" "--no-contacts" "--no-contacts --no-terrain" "--no-contacts --no-terrain --no-dr")
else CHAIN=("" "--no-terrain" "--no-terrain --no-dr"); fi
OK=0
for f in "${CHAIN[@]}"; do
  say "preflight with features off: ${f:-none}"
  if python "$NR/common/preflight.py" "$P" --headless $f; then OK=1; read -r -a EXTRA <<< "$f"; break; fi
done
[ $OK = 1 ] || die "preflight failed even with every optional feature off: fix the core Isaac Lab calls in src/*/lab_env.py (traceback above)"
[ ${#EXTRA[@]} -gt 0 ] && say "WARNING: training with ${EXTRA[*]}: fix that feature later (see TRAINING_PLAN.md); sim-to-real is weaker without it"

train(){ python scripts/train.py --headless --run "$1" --envs "$2" --iters "$3" --seed "$SEED" --lr "$LR" \
           --max-minutes "$MAX_MIN" "${EXTRA[@]+"${EXTRA[@]}"}" ${4:-}; }

say "5/7 quick run (50 iters, 512 envs, run=${RUN}_quick)"
train "${RUN}_quick" 512 50 || die "quick run crashed"
[ "$QUICK" = 1 ] && { say "quick only: done. Check ep_ret rises / falls drop in the log above."; exit 0; }

say "6/7 full run (run=$RUN, envs=$ENVS, iters=$ITERS)"
done_iters(){ [ -f "logs/$RUN/state.pt" ] && python -c "import torch;print(torch.load('logs/$RUN/state.pt',map_location='cpu')['it']+1)" 2>/dev/null || echo 0; }
RES=""
for attempt in 1 2 3; do
  D=$(done_iters); LEFT=$((ITERS - D))
  [ "$D" -gt 0 ] && RES="--resume"
  if [ "$LEFT" -le 0 ]; then say "already trained $D/$ITERS iters; skipping (raise ITERS to train more)"; break; fi
  say "training $LEFT more iters ($D/$ITERS done)"
  train "$RUN" "$ENVS" "$LEFT" "$RES" && break
  say "full run exited non-zero (attempt $attempt); resuming from last state"
  RES="--resume"; [ $attempt = 3 ] && die "full run failed 3 times"
  [ "$ENVS" -gt 1024 ] && ENVS=$((ENVS / 2)) && say "retrying with ENVS=$ENVS (possible GPU OOM)"
done

say "7/7 evaluate + export"
[ -f policies/policy.pt ] || die "no policies/policy.pt written"
if [ "$target" = microduck ]; then CMDS=("0 0 0" "0.2 0 0" "0.4 0 0" "0 0.2 0" "0 0 0.8")
elif [ "$target" = go2 ]; then CMDS=("0 0 0" "0.5 0 0" "1.0 0 0" "0 0.4 0" "0 0 1.0")
elif [ "$target" = duck ]; then CMDS=("0 0 0" "0.15 0 0" "0.25 0 0" "0 0 0.5"); else CMDS=("0 0 0.065" "0.2 0 0.065" "0 1.0 0.065"); fi
for c in "${CMDS[@]}"; do
  say "eval cmd [$c]: training conditions (terrain/DR as trained)"
  python scripts/play.py --headless --steps 500 --cmd $c "${EXTRA[@]+"${EXTRA[@]}"}" || say "play failed for cmd $c"
  say "eval cmd [$c]: nominal (flat, no randomisation)"
  python scripts/play.py --headless --steps 500 --cmd $c --no-terrain --no-dr || say "play failed for cmd $c"
done
python scripts/play.py --headless --steps 50 --cmd ${CMDS[1]} --no-terrain --no-dr --export || say "export failed (policy.pt is still usable)"
say "done. Policy: $P/policies/policy.pt (+ export/). Push: $WB/tools/push_stage.sh $P \"$(basename "$P"): RL $RUN trained\""
