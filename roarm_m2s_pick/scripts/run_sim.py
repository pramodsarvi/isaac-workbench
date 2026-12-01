"""Minimal Isaac Sim entry point for roarm_m2s_pick."""
import argparse
import os
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
parser.add_argument("--steps", type=int, default=0, help="0 = run until window closed")
args = parser.parse_args()

from isaacsim import SimulationApp  # must come before any omni/pxr import

app = SimulationApp({"headless": args.headless})

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import omni.usd  # noqa: E402
from isaacsim.core.api import World  # noqa: E402

world = World(stage_units_in_meters=1.0)
world.scene.add_default_ground_plane()
world.reset()

step = 0
while app.is_running() and (args.steps == 0 or step < args.steps):
    world.step(render=not args.headless)
    step += 1

app.close()
