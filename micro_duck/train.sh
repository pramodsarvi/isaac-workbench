#!/usr/bin/env bash
# Headless training launcher.  ./train.sh [train.py args]   e.g. ./train.sh --envs 4096 --iters 1500
cd "$(dirname "$0")"; source .venv/bin/activate
export ACCEPT_EULA=Y PRIVACY_CONSENT=Y OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1
mkdir -p logs
exec python scripts/train.py --headless "$@" 2>&1 | tee -a "logs/train_$(date +%Y%m%d_%H%M%S).log"
