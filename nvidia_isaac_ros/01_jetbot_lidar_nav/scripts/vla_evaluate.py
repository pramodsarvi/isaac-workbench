"""Evaluate a navigation policy on the "go to the {colour} box" protocol: seeds 1000..1000+N-1, one layout + colour per seed,
90 s limit. Writes logs/eval_<name>.json (per-episode rows, success rate, Wilson 95% interval, outcome counts).

  ./run.sh scripts/vla_evaluate.py --headless --policy expert --name expert           # scripted upper bound
  ./run.sh scripts/vla_evaluate.py --headless --policy random --name random           # floor: random driving
  ./run.sh scripts/vla_evaluate.py --headless --policy vla --name smolvla_ft          # policy behind src/jetbot_nav/policy_server.py
  ./run.sh scripts/vla_evaluate.py --headless --policy vla --name smolvla_ft_heldout --phrasing heldout
  ./run.sh scripts/vla_evaluate.py --headless --policy vla --name smolvla_ft_newhouse --world 100
(scripts/evaluate.py is the older 2D PPO evaluation.) UNRUN in Isaac Sim.
"""
import argparse
import json
import os
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--policy", choices=["expert", "vla", "server", "random"], default="vla",
                    help="expert = scripted upper bound; vla (alias server) = policy behind policy_server.py; random = floor baseline")
parser.add_argument("--name", default=None, help="label for logs/eval_<name>.json")
parser.add_argument("--episodes", type=int, default=100)
parser.add_argument("--first-seed", type=int, default=1000)
parser.add_argument("--world", type=int, default=0, help="house seed: use one that collection never used (e.g. 100) for the unseen-house split")
parser.add_argument("--phrasing", choices=["canonical", "heldout"], default="canonical")
parser.add_argument("--server", default="http://127.0.0.1:8771")
parser.add_argument("--dr", type=int, default=0)
parser.add_argument("--headless", action="store_true")
args, _ = parser.parse_known_args()
name = args.name or args.policy
policy = "vla" if args.policy == "server" else args.policy

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": args.headless})

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from jetbot_nav import evalkit  # noqa: E402
from jetbot_nav import expert as E  # noqa: E402
from jetbot_nav.policy_http import PolicyClient  # noqa: E402
from jetbot_nav.sim_env import NavSim  # noqa: E402

if policy == "expert":
    make_act = lambda layout, task: E.Expert(layout).act  # noqa: E731
elif policy == "random":
    import numpy as np
    _rng = np.random.default_rng([2, args.first_seed])
    make_act = lambda layout, task: evalkit.random_act(_rng)  # noqa: E731
else:
    client = PolicyClient(args.server)

    def make_act(layout, task):
        client.reset()
        return lambda obs: client.act(obs["image"], obs["state"], task)

sim = NavSim(world=args.world, headless=args.headless, dr=args.dr, seed=args.first_seed)
summary = evalkit.evaluate(sim, make_act, args.first_seed, args.episodes, args.world, args.phrasing, name, policy)
summary["dr"] = args.dr
os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
with open(os.path.join(ROOT, "logs", f"eval_{name}.json"), "w") as f:
    json.dump(summary, f, indent=1)
lo, hi = summary["ci95"]
print(f"[eval] FINAL {name}: {summary['successes']}/{summary['episodes']} = {summary['success_rate']:.0%}  "
      f"(95% CI {lo:.0%}-{hi:.0%})  outcomes {summary['outcomes']}", flush=True)
app.close()
