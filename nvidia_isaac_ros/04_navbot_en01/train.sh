#!/usr/bin/env bash
# Headless training.  ./train.sh [train.py args]   e.g. ./train.sh --envs 4096 --iters 1500 --resume
source "$(dirname "$0")/../env.sh"; cd "$(dirname "$0")"; mkdir -p logs
exec python scripts/train.py --headless "$@" 2>&1 | tee -a "logs/train_$(date +%Y%m%d_%H%M%S).log"
