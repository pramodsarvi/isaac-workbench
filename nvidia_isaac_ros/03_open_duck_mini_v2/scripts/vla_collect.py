"""Collect scripted-expert demos for the command VLA (success-only, seeds < 1000).
  python scripts/vla_collect.py --headless --episodes 300 --out data/vla_raw/run0      # Isaac Lab (UNRUN)
  python scripts/vla_collect.py --backend kin --episodes 20 --out /tmp/raw            # CPU mock, no Isaac (runs on a Mac)"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "..", "common"))
from open_duck_mini.vla import SPEC, make_lab_env
from vla_cmd import cli
cli.run("collect", SPEC, ROOT, make_lab_env)
