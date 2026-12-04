"""Evaluation (README protocol): seeds 1000..1000+N-1, one task per seed, 30 s limit, Wilson 95% CI. UNRUN.

  ./run.sh scripts/evaluate.py --policy expert --task handover                 # scripted baseline (upper bound)
  ./run.sh scripts/evaluate.py --policy vla --task lift --name smolvla_ft --split unseen_colors
--policy vla (alias: server) talks to src/openarm_bimanual/policy_server.py (see eval.sh, which starts it).
Writes logs/eval_<name>.json (per-episode rows, success rate, CI).
"""
import argparse
import os
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--policy", choices=["expert", "vla", "server"], default="vla")
parser.add_argument("--task", choices=("handover", "lift"), default="handover")
parser.add_argument("--split", choices=("seen", "unseen_colors"), default="seen")
parser.add_argument("--name", default=None, help="label for logs/eval_<name>.json")
parser.add_argument("--episodes", type=int, default=100)
parser.add_argument("--first-seed", type=int, default=1000)
parser.add_argument("--max-seconds", type=float, default=30.0)
parser.add_argument("--server", default="http://127.0.0.1:8771")
parser.add_argument("--headless", action="store_true")
args, _ = parser.parse_known_args()
args.policy = "server" if args.policy == "vla" else args.policy
name = args.name or f"{args.policy}_{args.task}_{args.split}"

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": args.headless})

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from openarm_bimanual import rollout  # noqa: E402
from openarm_bimanual import tasks as T  # noqa: E402
from openarm_bimanual import vla_io as V  # noqa: E402
from openarm_bimanual.sim_env import OpenArmSim  # noqa: E402

colors = T.SEEN_COLORS if args.split == "seen" else T.UNSEEN_COLORS
expert = args.policy == "expert"
policy = rollout.ExpertPolicy() if expert else V.PolicyClient(args.server)
rollout.evaluate(OpenArmSim(headless=args.headless), args.task, policy, name, args.episodes, args.first_seed, colors,
                 args.split, args.max_seconds, expert, os.path.join(ROOT, "logs"))
app.close()
