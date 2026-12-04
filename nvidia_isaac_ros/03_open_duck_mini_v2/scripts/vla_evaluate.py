"""Evaluate instruction following: success rate + Wilson 95% CI, per instruction kind, seeds 1000+.
  python scripts/vla_evaluate.py --policy scripted --headless      # scripted upper bound (privileged pose, rule parser)
  python scripts/vla_evaluate.py --policy zero --headless          # floor: stands still
  python scripts/vla_evaluate.py --policy server --split heldout   # SmolVLA behind scripts/vla_policy_server.py
  add --backend kin to run on the CPU mock (no Isaac). Writes logs/vla_eval_<name>.json"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "..", "common"))
from open_duck_mini.vla import SPEC, make_lab_env
from vla_cmd import cli
cli.run("evaluate", SPEC, ROOT, make_lab_env)
