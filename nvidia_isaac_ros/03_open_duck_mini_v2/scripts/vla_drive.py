"""Run one typed instruction with the VLA driving the walking policy (the optional `--policy vla` mode).
  python scripts/vla_drive.py --policy vla --instruction "go to the red ball"      # needs scripts/vla_policy_server.py running
  python scripts/vla_drive.py --policy scripted --instruction "turn left"          # no model
  add --backend kin for the CPU mock; omit --headless for the viewport."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "..", "common"))
from open_duck_mini.vla import SPEC, make_lab_env
from vla_cmd import cli
cli.run("drive", SPEC, ROOT, make_lab_env)
