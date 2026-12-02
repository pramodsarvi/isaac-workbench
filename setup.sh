#!/usr/bin/env bash
# One-shot check/bootstrap of the workbench environment. Safe to re-run.
#   ./setup.sh            check everything, create the conda env if missing
#   ./setup.sh --models   also create/check .venv-models (LeRobot, SmolVLA, Qwen2.5-VL servers)
set -e
cd "$(dirname "$0")"
ENV_NAME="${ISAAC_CONDA_ENV:-env_isaacsim}"
ISAACSIM_VERSION="${ISAACSIM_VERSION:-6.1.0}"
source /opt/conda/etc/profile.d/conda.sh

echo "== GPU"; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || { echo "no NVIDIA GPU"; exit 1; }

echo "== conda env: $ENV_NAME"
if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "creating $ENV_NAME (python 3.12, isaacsim==$ISAACSIM_VERSION, torch)"
  conda create -y -n "$ENV_NAME" python=3.12
  conda activate "$ENV_NAME"
  pip install --upgrade pip
  pip install "isaacsim[all,extscache]==$ISAACSIM_VERSION" --extra-index-url https://pypi.nvidia.com
  pip install torch numpy
else
  conda activate "$ENV_NAME"
fi
python - <<'PY'
import importlib.metadata as m, sys
print("python", sys.version.split()[0])
for p in ("isaacsim", "torch", "numpy"):
    try: print(f"{p:10s}", m.version(p))
    except m.PackageNotFoundError: print(f"{p:10s} MISSING")
import torch; print("torch cuda", torch.cuda.is_available())
PY

if [[ " $* " == *" --models "* ]]; then
  echo "== models venv (.venv-models)"
  if [ ! -x .venv-models/bin/python ]; then
    python -m venv --system-site-packages .venv-models
    .venv-models/bin/pip install -q -r requirements-models.txt
    TORCH_V=$(python -c "import torch; print(torch.__version__.split('+')[0])")
    .venv-models/bin/pip install -q --no-deps --ignore-installed torchvision==0.26.0 torchaudio==$TORCH_V \
      --index-url https://download.pytorch.org/whl/cu128
  fi
  # Cap AV1 decoder threads: pyav's default is one per host core (252 here), which stalls/crashes the data loader.
  .venv-models/bin/python - <<'PYPATCH'
import glob, re
for p in glob.glob(".venv-models/lib/python3*/site-packages/lerobot/datasets/video_utils.py"):
    s = open(p).read()
    if "workbench patch" not in s:
        s = s.replace("        stream = container.streams.video[0]\n        # Seek to the nearest keyframe",
                      "        stream = container.streams.video[0]\n"
                      "        stream.codec_context.thread_count = 2  # workbench patch: auto = one decoder thread per host core\n"
                      "        # Seek to the nearest keyframe", 1)
        open(p, "w").write(s); print("patched", p)
PYPATCH
  LD_LIBRARY_PATH=$CONDA_PREFIX/lib .venv-models/bin/python -c "
import lerobot, transformers, torchvision
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
print('lerobot', lerobot.__version__, 'transformers', transformers.__version__, 'torchvision', torchvision.__version__)"
fi

echo "== standalone build"; [ -x /root/isaacsim/isaac-sim.sh ] && echo "/root/isaacsim present" || echo "not installed (optional)"
echo "== git"; git remote -v | head -1; git status -sb | head -1
echo "OK. Next: source env.sh   |   tools/new_project.sh <name>   |   tools/push_stage.sh <project> \"<stage message>\""
