"""Record scripted-expert demonstrations for VLA training.

Each episode: random cube layout + lighting, a random target colour and instruction ("pick up the red cube and put it
in the tray"), the expert picks that cube. Saved per episode (only successes) to data/raw/<run>/ep_XXXXX.npz:
  wrist, scene : JPEG bytes per frame (256x256 RGB)      state  : float32[T, 4] joint positions
  action       : float32[T, 4] commanded joint targets   task   : instruction string
Convert with tools/to_lerobot.py (models venv).

  python scripts/collect_demos.py --episodes 100 --seed 0 --out data/raw/run0
"""
import argparse
import io
import os
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("--episodes", type=int, default=100, help="successful episodes to record")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", default="data/raw/run0")
parser.add_argument("--headless", action="store_true", default=True)
args = parser.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": args.headless})

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from roarm import expert  # noqa: E402
from roarm.sim_env import FPS, RoArmSim  # noqa: E402


def jpeg(a):
    b = io.BytesIO()
    Image.fromarray(a).save(b, "JPEG", quality=92)
    return np.frombuffer(b.getvalue(), np.uint8)


out = os.path.join(ROOT, args.out)
os.makedirs(out, exist_ok=True)
sim = RoArmSim(seed=args.seed)
ok = tried = 0
t0 = time.time()
while ok < args.episodes:
    tried += 1
    color, task = sim.reset()
    p, yaw = sim.cube_pose(color)
    frames = {"wrist": [], "scene": [], "state": [], "action": []}
    for a in expert.plan(sim.q(), p[:2], yaw, slot_index=int(sim.rng.integers(5)), fps=FPS, rng=sim.rng):
        o = sim.observe()
        frames["wrist"].append(jpeg(o["wrist"]))
        frames["scene"].append(jpeg(o["scene"]))
        frames["state"].append(o["state"])
        frames["action"].append(a)
        sim.control_step(a)
    for _ in range(FPS // 2):
        sim.control_step()
    success = sim.in_tray(color)
    if success:
        np.savez(os.path.join(out, f"ep_{ok:05d}.npz"),
                 wrist=np.array(frames["wrist"], dtype=object), scene=np.array(frames["scene"], dtype=object),
                 state=np.array(frames["state"], np.float32), action=np.array(frames["action"], np.float32),
                 task=task)
        ok += 1
    print(f"[collect] ep {tried:4d} {color:5s} {'OK  ' if success else 'FAIL'} len {len(frames['state'])}  "
          f"saved {ok}/{args.episodes}  success {ok / tried:.0%}  {(time.time() - t0) / tried:.1f}s/ep", flush=True)
app.close()
