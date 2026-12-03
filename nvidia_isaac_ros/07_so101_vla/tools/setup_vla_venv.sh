#!/usr/bin/env bash
# Create ../../.venv-vla for SmolVLA / pi0.5 / GR00T N1.7 (LeRobot 0.7.0). Run once on the GPU box, after ../../setup.sh.
#   tools/setup_vla_venv.sh            create + patch + import check (idempotent)
# Gated Hub models: pi0.5 uses the google/paligemma-3b-pt-224 tokenizer (accept its license on the Hub), GR00T N1.7 pulls
# nvidia/GR00T-N1.7-3B + nvidia/Cosmos-Reason2-2B. Log in yourself first:  ../../.venv-vla/bin/hf auth login
set -e
cd "$(dirname "$0")/../../.."          # workbench root
source env.sh >/dev/null
V=.venv-vla; REQ=nvidia_isaac_ros/07_so101_vla/requirements-vla.txt
if [ ! -x $V/bin/python ]; then
  python -m venv --system-site-packages $V
  $V/bin/pip install -q -r $REQ
  TORCH_V=$(python -c "import torch; print(torch.__version__.split('+')[0])")
  $V/bin/pip install -q --no-deps --ignore-installed torchvision==0.26.0 torchaudio==$TORCH_V \
    --index-url https://download.pytorch.org/whl/cu128          # same pairing as setup.sh --models
fi
# Cap AV1 decoder threads (same workbench patch as setup.sh --models; without it the loader stalls on many-core hosts)
$V/bin/python - <<'PYPATCH'
import glob
for p in glob.glob(".venv-vla/lib/python3*/site-packages/lerobot/datasets/video_utils.py"):
    s = open(p).read()
    if "workbench patch" not in s:
        s2 = s.replace("        stream = container.streams.video[0]\n        # Seek to the nearest keyframe",
                       "        stream = container.streams.video[0]\n"
                       "        stream.codec_context.thread_count = 2  # workbench patch: auto = one decoder thread per host core\n"
                       "        # Seek to the nearest keyframe", 1)
        print("patched" if s2 != s else "PATCH ANCHOR NOT FOUND (check video_utils.py)", p)
        open(p, "w").write(s2)
PYPATCH
LD_LIBRARY_PATH=$CONDA_PREFIX/lib $V/bin/python -c "
import lerobot, transformers
from lerobot.policies.factory import get_policy_class
for n in ('smolvla', 'pi05', 'groot'):
    print(f'{n:8s}', get_policy_class(n).__name__)
print('lerobot', lerobot.__version__, 'transformers', transformers.__version__)"
