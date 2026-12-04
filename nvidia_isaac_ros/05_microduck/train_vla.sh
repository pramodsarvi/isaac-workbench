#!/usr/bin/env bash
# Fine-tune SmolVLA on this project's velocity-command demos. ./train_vla.sh start|status|stop|resume (UNRUN, needs GPU).
# Knobs: STEPS SAVE_FREQ WORKERS BATCH NAME EXTRA. Shared implementation: ../common/vla_cmd/train.sh
cd "$(dirname "$0")"
export PROJECT_NAME=microduck05
exec ../common/vla_cmd/train.sh "$@"
