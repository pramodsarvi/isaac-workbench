"""Raw VLA demos -> LeRobot dataset (run with ../../.venv-vla/bin/python).
  ../../.venv-vla/bin/python tools/to_lerobot.py --raw data/vla_raw --out data/lerobot/microduck05_cmd"""
import argparse, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "..", "common"))
from vla_cmd import lerobot_convert
p = argparse.ArgumentParser()
p.add_argument("--raw", default="data/vla_raw"); p.add_argument("--out", default="data/lerobot/microduck05_cmd")
p.add_argument("--repo-id", default="local/microduck05_cmd")
a = p.parse_args()
lerobot_convert.convert(a.raw, a.out, a.repo_id, "microduck")
