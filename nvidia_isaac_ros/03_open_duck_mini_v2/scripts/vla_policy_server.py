"""HTTP policy server for the command VLA (SmolVLA via LeRobot). Run with ../../.venv-vla/bin/python, not the Isaac env.
  ../../.venv-vla/bin/python scripts/vla_policy_server.py --checkpoint outputs/smolvla_duck03_cmd/checkpoints/last/pretrained_model
POST /reset, POST /act {image, state[12], task} -> {action: [vx, vy, yaw] in [-1,1]} (see common/vla_cmd/http.py)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..", "common"))
from vla_cmd import serve
serve.main(robot_type="open_duck_mini_v2")
