"""Watch the robot do "go to the {colour} box" in the viewer (GUI on the VNC desktop), driven by the scripted expert or by a
VLA behind src/nova_carter/policy_server.py (the optional --policy vla backend). Loops over episodes until closed.

  ./run.sh scripts/vla_run.py --policy expert
  ./run.sh scripts/vla_run.py --policy vla --server http://127.0.0.1:8772 [--task "go to the green box"]
--task overrides the instruction text (the colour it names is also the success target); without it the layout's colour is used.
UNRUN in Isaac Sim.
"""
import argparse
import os
import sys

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--policy", choices=["expert", "vla"], default="expert")
parser.add_argument("--server", default="http://127.0.0.1:8772")
parser.add_argument("--task", default=None)
parser.add_argument("--episodes", type=int, default=0, help="0 = until the window is closed")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--world", type=int, default=0)
parser.add_argument("--headless", action="store_true")
args, _ = parser.parse_known_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": args.headless})

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from nova_carter import contract as C  # noqa: E402
from nova_carter import expert as E  # noqa: E402
from nova_carter import rollout  # noqa: E402
from nova_carter import task as T  # noqa: E402
from nova_carter.policy_http import PolicyClient  # noqa: E402
from nova_carter.sim_env import NavSim  # noqa: E402

sim = NavSim(world=args.world, headless=args.headless, seed=args.seed)
client = PolicyClient(args.server) if args.policy == "vla" else None
k = 0
while app.is_running() and (not args.episodes or k < args.episodes):
    layout = T.sample_layout(C.train_rng(args.seed, 900 + k), args.world)   # viewer layouts: not an evaluation set
    if args.task:
        layout["colour"] = C.parse_colour(args.task) or layout["colour"]
    task = args.task or C.instruction(layout["colour"], layout["template"])
    if client:
        client.reset()
        act = lambda obs: client.act(obs["image"], obs["state"], task)  # noqa: E731
    else:
        act = E.Expert(layout).act
    r = rollout.run_episode(sim, layout, act)
    print(f"[run] {task!r}: {r['status']} in {r['steps']} steps ({np.mean(r['act_ms']):.0f} ms/action)", flush=True)
    k += 1
app.close()
