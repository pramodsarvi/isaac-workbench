"""Watch the scripted expert do Task A (GUI by default).   ./run.sh [--episodes 5] [--seed 0] [--headless]"""
import argparse
import os
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--episodes", type=int, default=5)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--dr", type=int, default=0)
parser.add_argument("--headless", action="store_true")
args, _ = parser.parse_known_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": args.headless})

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from so101_vla import expert  # noqa: E402
from so101_vla.sim_env import SO101Sim  # noqa: E402

sim = SO101Sim(seed=args.seed, headless=args.headless, dr=args.dr)
wins = 0
for ep in range(args.episodes):
    colour, task = sim.reset()
    p, yaw = sim.cube_pose(colour)
    print(f"[sim] ep {ep}: {task}  cube at {p.round(3)}  bowl at {sim.layout['bowl'].round(3)}", flush=True)
    for a in expert.plan(sim.q(), p[:2], yaw, sim.layout["bowl"], rng=sim.rng):
        sim.control_step(a)
    for _ in range(15):
        sim.control_step()
    ok = sim.success(colour)
    wins += ok
    print(f"[sim] ep {ep}: {'SUCCESS' if ok else 'fail'}  cube now {sim.cube_pose(colour)[0].round(3)}", flush=True)
print(f"[sim] expert {wins}/{args.episodes}", flush=True)
if not args.headless:
    while app.is_running():
        sim.control_step()
app.close()
