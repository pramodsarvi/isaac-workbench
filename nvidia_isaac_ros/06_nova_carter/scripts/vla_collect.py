"""Record scripted-expert demonstrations for the "go to the {colour} box" VLA task. Resumable: run the same command again
to continue (attempt k always uses the same layout). Training run seeds must be < 1000 (1000+ is the evaluation set).

Per kept episode -> data/raw/<run>/ep_XXXXX.npz (see src/nova_carter/dataset.py); tools/to_lerobot.py converts them.

  ./run.sh scripts/vla_collect.py --headless --episodes 300 --seed 0 --world 0 --out data/raw/run0
  ./run.sh scripts/vla_collect.py --headless --episodes 300 --seed 1 --world 1 --out data/raw/run1   # other crate arrangement
Use several --world values (arena seeds = crate positions, one per process) so the policy does not memorise one arrangement;
keep --world 100 for the unseen-arena evaluation split. The expert is the in-process A* planner (src/nova_carter/expert.py).
UNRUN in Isaac Sim.
"""
import argparse
import os
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--episodes", type=int, default=100, help="successful episodes to keep in total (counting those already there)")
parser.add_argument("--seed", type=int, default=0, help="collection run seed, < 1000")
parser.add_argument("--world", type=int, default=0, help="arena seed (crate positions) for this process")
parser.add_argument("--out", default="data/raw/run0")
parser.add_argument("--dr", type=int, default=0, help="1 = jitter the light intensity every episode")
parser.add_argument("--headless", action="store_true")
args, _ = parser.parse_known_args()
if args.seed >= 1000:
    sys.exit("seeds >= 1000 are reserved for evaluation")

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": args.headless})

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from nova_carter import rollout  # noqa: E402
from nova_carter.sim_env import NavSim  # noqa: E402

sim = NavSim(world=args.world, headless=args.headless, dr=args.dr, seed=args.seed)
res = rollout.collect(sim, os.path.join(ROOT, args.out), args.episodes, args.seed, args.world)
print(f"[collect] done: {res}", flush=True)
app.close()
