"""First thing to run on the GPU box for the VLA task: build the scene, save what the policy would see, and drive one
scripted-expert episode. Writes logs/check_vla_*.png and prints the outcome.

  ./run.sh tools/check_vla_env.py --headless
Look at the PNGs: is the camera facing forward with the box visible, and are the boxes the right colours?
If the expert does not reach "success", see HANDOFF (camera axis, wheel joint names, box prims not moving).
"""
import argparse
import os
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
parser.add_argument("--world", type=int, default=0)
args, _ = parser.parse_known_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": args.headless})

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from nova_carter import contract as C  # noqa: E402
from nova_carter import rollout  # noqa: E402
from nova_carter import task as T  # noqa: E402
from nova_carter.sim_env import NavSim  # noqa: E402

os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
sim = NavSim(world=args.world, headless=args.headless)
layout = T.sample_layout(C.train_rng(0, 0), args.world)
sim.reset(layout)
o = sim.observe()
Image.fromarray(o["image"]).save(os.path.join(ROOT, "logs", "check_vla_start.png"))
print("layout", layout)
print("image", o["image"].shape, o["image"].dtype, "mean", o["image"].mean().round(1), "| state", np.round(o["state"], 2))
r = rollout.run_episode(sim, layout, rollout.expert_act(layout), record=True)
mid = r["frames"]["image"][len(r["frames"]["image"]) // 2]
Image.fromarray(mid).save(os.path.join(ROOT, "logs", "check_vla_mid.png"))
print(f"expert episode: {r['status']} in {r['steps']} steps; final pose {np.round(sim.observe()['pose'], 2)}")
app.close()
