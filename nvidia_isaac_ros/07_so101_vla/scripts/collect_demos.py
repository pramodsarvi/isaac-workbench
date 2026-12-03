"""Record scripted-expert demonstrations for Task A (training seeds must stay < 1000; 1000-1099 is the eval set).

Per successful episode -> data/raw/<run>/ep_XXXXX.npz:
  front, wrist : JPEG bytes per frame (256x256 RGB)    state, action : float32[T, 6] radians (contract.JOINTS)
  task         : instruction                            colour, seed : metadata
tools/to_lerobot.py converts to LeRobot units.

  ./run.sh scripts/collect_demos.py --episodes 200 --seed 0 --out data/raw/run0 [--dr 1]
"""
import argparse
import io
import os
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("--episodes", type=int, default=100, help="successful episodes to keep")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", default="data/raw/run0")
parser.add_argument("--dr", type=int, default=0, help="domain randomisation level (sim_env.SO101Sim)")
parser.add_argument("--headless", action="store_true", default=True)
args, _ = parser.parse_known_args()
if args.seed >= 1000:
    sys.exit("seeds >= 1000 are reserved for evaluation")

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": args.headless})

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from so101_vla import contract as C  # noqa: E402
from so101_vla import expert  # noqa: E402
from so101_vla.sim_env import SO101Sim  # noqa: E402


def jpeg(a):
    b = io.BytesIO()
    Image.fromarray(a).save(b, "JPEG", quality=92)
    return np.frombuffer(b.getvalue(), np.uint8)


out = os.path.join(ROOT, args.out)
os.makedirs(out, exist_ok=True)
sim = SO101Sim(seed=args.seed, dr=args.dr)
ok = tried = 0
t0 = time.time()
while ok < args.episodes:
    tried += 1
    colour, task = sim.reset()
    p, yaw = sim.cube_pose(colour)
    fr = {"front": [], "wrist": [], "state": [], "action": []}
    for a in expert.plan(sim.q(), p[:2], yaw, sim.layout["bowl"], fps=C.FPS, rng=sim.rng):
        o = sim.observe()
        fr["front"].append(jpeg(o["front"]))
        fr["wrist"].append(jpeg(o["wrist"]))
        fr["state"].append(o["state"])
        fr["action"].append(a)
        sim.control_step(a)
    for _ in range(C.FPS // 2):
        sim.control_step()
    good = sim.success(colour)
    if good:
        np.savez(os.path.join(out, f"ep_{ok:05d}.npz"), front=np.array(fr["front"], dtype=object),
                 wrist=np.array(fr["wrist"], dtype=object), state=np.array(fr["state"], np.float32),
                 action=np.array(fr["action"], np.float32), task=task, colour=colour, seed=args.seed)
        ok += 1
    print(f"[collect] ep {tried:4d} {colour:5s} {'OK  ' if good else 'FAIL'} len {len(fr['state']):3d}  "
          f"saved {ok}/{args.episodes}  expert success {ok / tried:.0%}  {(time.time() - t0) / tried:.1f}s/ep", flush=True)
app.close()
