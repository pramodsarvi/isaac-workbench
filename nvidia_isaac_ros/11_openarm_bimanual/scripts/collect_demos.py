"""Record scripted-expert demonstrations (successful episodes only, seeds < 1000). Resumable: re-running the same
command continues where it stopped (finished seeds are in data/raw/<run>/ep_<task>_<seed>.npz, failures in
failed_<task>.txt). UNRUN (needs Isaac Sim).

  ./run.sh scripts/collect_demos.py --task handover --episodes 200 --seed 0 --out data/raw/run0
  ./run.sh scripts/collect_demos.py --task lift     --episodes 200 --seed 0 --out data/raw/run0

Each episode npz: img_head/img_wrist_left/img_wrist_right (JPEG bytes per frame), state/action float32[T,16]
(contract order), phase, task (instruction), kind, color, seed. tools/to_lerobot.py converts to a LeRobot dataset.
"""
import argparse
import os
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--task", choices=("handover", "lift"), default="handover")
parser.add_argument("--episodes", type=int, default=100, help="successful episodes wanted in --out (counts earlier runs)")
parser.add_argument("--seed", type=int, default=0, help="first attempt seed (must be < 1000)")
parser.add_argument("--max-tries", type=int, default=None)
parser.add_argument("--out", default="data/raw/run0")
parser.add_argument("--headless", action="store_true", default=True)
args, _ = parser.parse_known_args()
if args.seed >= 1000:
    sys.exit("seeds >= 1000 are reserved for evaluation")

from isaacsim import SimulationApp  # noqa: E402  must come before any omni/pxr import

app = SimulationApp({"headless": args.headless})

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from openarm_bimanual import rollout  # noqa: E402
from openarm_bimanual.sim_env import OpenArmSim  # noqa: E402

n_ok, n_fail = rollout.collect(OpenArmSim(headless=args.headless), os.path.join(ROOT, args.out), args.task,
                               args.episodes, args.seed, args.max_tries)
print(f"[collect] done: {n_ok} successful episodes, {n_fail} failed seeds recorded", flush=True)
app.close()
