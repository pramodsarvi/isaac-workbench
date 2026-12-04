#!/usr/bin/env bash
# Separate venv + pinned checkpoint for the Alpamayo 2 Edge backend (src/nova_carter/alpamayo_server.py).
# x86_64 Linux + CUDA GPU (NVIDIA validates H100). Weights: NVIDIA non-commercial licence. UNRUN.
#   tools/setup_alpamayo.sh            -> prints the exports to add to your shell
set -euo pipefail
WORK="${ALPAMAYO_WORK:-$(cd "$(dirname "$0")/../../.." && pwd)/.work}"
REV=633166207f038c0f2f986b98bb2237e081f07c0d     # pinned model revision (from the model card)
mkdir -p "$WORK"
[ -d "$WORK/alpamayo2-edge-robotics" ] || git clone https://github.com/NVlabs/alpamayo2-edge-robotics "$WORK/alpamayo2-edge-robotics"
cd "$WORK/alpamayo2-edge-robotics"
export UV_PROJECT_ENVIRONMENT=.venv
uv sync --locked --extra flash
uv pip install pillow
.venv/bin/python - "$WORK/Alpamayo2-Edge-Robotics" "$REV" <<'EOF'
import sys
from huggingface_hub import snapshot_download
snapshot_download(repo_id="nvidia/Alpamayo2-Edge-Robotics", revision=sys.argv[2], local_dir=sys.argv[1])
EOF
echo "export ALPAMAYO_VENV=$WORK/alpamayo2-edge-robotics/.venv"
echo "export EDGE_ROBOTICS_MODEL=$WORK/Alpamayo2-Edge-Robotics"
