#!/usr/bin/env bash
# Fine-tune SmolVLA (lerobot/smolvla_base) on the RoArm demonstrations.
#   ./train_vla.sh [extra lerobot-train args]      e.g. ./train_vla.sh --steps=20000 --batch_size=32
set -e
cd "$(dirname "$0")"
# the models venv sits on top of the Isaac conda env; its sqlite/icu need the conda libstdc++
export LD_LIBRARY_PATH=/opt/conda/envs/env_isaacsim/lib:${LD_LIBRARY_PATH}
exec ../../.venv-models/bin/lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --policy.empty_cameras=1 \
  --policy.push_to_hub=false \
  --policy.device=cuda \
  --dataset.repo_id=local/roarm_pick \
  --dataset.root=data/lerobot/roarm_pick \
  --batch_size=64 --steps=4000 --save_freq=500 --log_freq=20 --num_workers=12 \
  --policy.scheduler_decay_steps=4000 --policy.scheduler_warmup_steps=200 \
  --trackio.enable=false \
  --output_dir=outputs/smolvla_roarm \
  "$@"
