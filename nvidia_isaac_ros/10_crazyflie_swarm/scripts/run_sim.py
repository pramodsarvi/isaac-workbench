"""Crazyflie swarm in Isaac Sim 6.1. NOT RUN YET (written on a Mac without Isaac Sim).
    ./run.sh --hover --n 1
    ./run.sh --waypoints --n 3 --headless --steps 10000
    ./run.sh --formation --n 5
Uses assets/usd/crazyflie/cf2.usda if present (tools/import_mjcf.py), else a primitive stand-in with the same
mass / inertia. Physics at --hz (default 500 Hz, firmware attitude rate); control runs in the physics callback."""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_USD = os.path.join(ROOT, "assets/usd/crazyflie/cf2.usda")
parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
parser.add_argument("--steps", type=int, default=0, help="physics steps; 0 = run until window closed")
parser.add_argument("--n", type=int, default=1)
g = parser.add_mutually_exclusive_group()
g.add_argument("--hover", action="store_const", dest="mode", const="hover")
g.add_argument("--waypoints", action="store_const", dest="mode", const="waypoints")
g.add_argument("--formation", action="store_const", dest="mode", const="formation")
parser.add_argument("--usd", default=DEFAULT_USD)
parser.add_argument("--primitive", action="store_true", help="ignore the USD, use the stand-in body")
parser.add_argument("--hz", type=float, default=500.0)
args = parser.parse_args()
mode = args.mode or "hover"
if mode == "formation" and args.n < 3:
    parser.error("--formation needs --n 3..5")

from isaacsim import SimulationApp  # must come before any omni/pxr import

app = SimulationApp({"headless": args.headless})
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from crazyflie_swarm.sim_env import IsaacSwarm  # noqa: E402

usd = None if args.primitive or not os.path.exists(args.usd) else args.usd
print(f"[run_sim] mode={mode} n={args.n} physics={args.hz:.0f} Hz body={'USD ' + usd if usd else 'primitive stand-in'}")
world = World(stage_units_in_meters=1.0, physics_dt=1.0 / args.hz, rendering_dt=1.0 / 50)
world.scene.add_default_ground_plane()
swarm = IsaacSwarm(world, args.n, mode, usd_path=usd, physics_hz=args.hz)
world.reset()
last = {"pos": None}
world.add_physics_callback("crazyflie_ctrl", lambda dt: last.update(pos=swarm.on_physics_step(dt)))

step, render_every = 0, max(1, int(args.hz / 50))
while app.is_running() and (args.steps == 0 or step < args.steps):
    world.step(render=(not args.headless) and step % render_every == 0)
    step += 1
    if step % int(args.hz) == 0 and last["pos"] is not None:
        p = last["pos"]
        print(f"t={swarm.t:6.2f}s z_mean={p[:, 2].mean():.3f} min_dist={swarm.min_dist:.3f} p0={np.round(p[0], 3)}")
app.close()
