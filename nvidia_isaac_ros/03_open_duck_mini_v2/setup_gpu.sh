#!/usr/bin/env bash
# One-shot setup on the GPU box (Linux, NVIDIA driver >= 580, Python 3.12). Mirrors jetbot_lidar_nav.
set -e
cd "$(dirname "$0")"
[ -d .venv ] || python3.12 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install "isaacsim[all,extscache]==6.1.0" --extra-index-url https://pypi.nvidia.com
pip install -r requirements.txt
export ACCEPT_EULA=Y PRIVACY_CONSENT=Y OMNI_KIT_ACCEPT_EULA=YES
nvidia-smi | head -5
python scripts/import_urdf.py          # builds assets/usd/open_duck_mini/robot/robot.usda
echo "Ready:  python scripts/run_tricks.py   (or --headless)"
