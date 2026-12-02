#!/usr/bin/env bash
# Plug a trained checkpoint into the project: copy it to policies/<name>/ and make it the one run_vla.sh uses.
#   tools/export_policy.sh [last|<step e.g. 000500>] [name]      default: last -> policies/<run>-<step>
# Weights stay out of git (policies/*/ is ignored); share them via the Hugging Face Hub if needed (see README).
set -euo pipefail
cd "$(dirname "$0")/.."
RUN="${RUN:-smolvla_roarm}"
STEP="${1:-last}"
SRC="outputs/$RUN/checkpoints/$STEP/pretrained_model"
[ -f "$SRC/model.safetensors" ] || { echo "no checkpoint at $SRC"; ls "outputs/$RUN/checkpoints" 2>/dev/null; exit 1; }
REAL=$(basename "$(readlink -f "outputs/$RUN/checkpoints/$STEP")")
NAME="${2:-$RUN-$REAL}"
mkdir -p policies
rm -rf "policies/$NAME" && cp -r "$SRC" "policies/$NAME"
ln -sfn "$NAME" policies/active
echo "exported $SRC -> policies/$NAME  ($(du -sh policies/$NAME | cut -f1)); policies/active -> $NAME"
echo "use it:  ./run_vla.sh --headless --episodes 20 --record      (or CKPT=policies/<other> ./run_vla.sh ...)"
