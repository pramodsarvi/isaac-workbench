#!/usr/bin/env bash
# Headless training.  ./train.sh [train.py args]   e.g. ./train.sh --envs 4096 --iters 1500 --resume
# Uses the workbench env (../../env.sh); falls back to this project's .venv from setup_gpu.sh on a standalone box.
HERE="$(cd "$(dirname "$0")" && pwd)"; cd "$HERE"
if [ -f ../../env.sh ]; then source ../../env.sh; else source .venv/bin/activate; fi
export ACCEPT_EULA=Y PRIVACY_CONSENT=Y OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1
mkdir -p logs
exec python scripts/train.py --headless "$@" 2>&1 | tee -a "logs/train_$(date +%Y%m%d_%H%M%S).log"
