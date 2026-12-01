"""Closed-loop VLA control of the RoArm-M2-S in Isaac Sim.

Every control step (15 Hz) the scene + wrist images, joint state and the instruction go to the SmolVLA server
(src/roarm/vla_server.py); the returned joint target is applied. Episodes are scored by whether the named cube ends
up in the tray.

  ./run_vla.sh --episodes 20 --headless            evaluation (success rate)
  ./run_vla.sh --task "pick up the blue cube and put it in the tray"   GUI, one instruction
"""
import argparse
import base64
import io
import json
import os
import sys
import time
import urllib.request

parser = argparse.ArgumentParser()
parser.add_argument("--episodes", type=int, default=10)
parser.add_argument("--seed", type=int, default=1000, help="layouts differ from the training seeds (100-102)")
parser.add_argument("--max-seconds", type=float, default=15.0)
parser.add_argument("--task", default=None, help="fixed instruction (default: random colour per episode)")
parser.add_argument("--server", default="http://127.0.0.1:8766")
parser.add_argument("--headless", action="store_true")
parser.add_argument("--record", action="store_true", help="save logs/vla_demo.gif")
args = parser.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": args.headless, "width": 1280, "height": 720})

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from roarm.sim_env import FPS, TASK, RoArmSim  # noqa: E402


def post(path, payload=None):
    req = urllib.request.Request(args.server + path, json.dumps(payload or {}).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def b64png(a):
    b = io.BytesIO()
    Image.fromarray(a).save(b, "PNG")
    return base64.b64encode(b.getvalue()).decode()


sim = RoArmSim(seed=args.seed, headless=args.headless)
results, frames = [], []
for ep in range(args.episodes):
    color, task = sim.reset()
    if args.task:
        task = args.task
        color = next((c for c in sim.cubes if c in task), color)
    post("/reset")
    t0, ms = time.time(), []
    success = False
    for step in range(int(args.max_seconds * FPS)):
        o = sim.observe()
        r = post("/act", {"scene": b64png(o["scene"]), "wrist": b64png(o["wrist"]), "state": o["state"].tolist(),
                          "task": task})
        ms.append(r["ms"])
        sim.control_step(np.asarray(r["action"], np.float32))
        if args.record and ep < 3 and step % 2 == 0:
            frames.append(Image.fromarray(np.concatenate([o["scene"], o["wrist"]], 1)))
        # success once the cube rests in the tray and the claw has opened again
        if step > FPS * 3 and sim.in_tray(color) and o["state"][3] > 0.5:
            success = True
            for _ in range(FPS):
                sim.control_step()
            break
    others_moved = [c for c in sim.cubes if c != color and sim.in_tray(c)]
    results.append(success)
    print(f"[vla] ep {ep:3d} '{task}' -> {'SUCCESS' if success else 'fail'}  steps {step + 1}  "
          f"policy {np.mean(ms):.0f} ms/step  wrong cubes in tray {others_moved}  "
          f"success rate {np.mean(results):.0%} ({sum(results)}/{len(results)})", flush=True)
if args.record and frames:
    frames[0].save(os.path.join(ROOT, "logs", "vla_demo.gif"), save_all=True, append_images=frames[1:],
                   duration=int(2000 / FPS), loop=0, optimize=True)
print(f"[vla] FINAL success {np.mean(results):.0%} over {len(results)} episodes", flush=True)
if not args.headless:
    while app.is_running():
        sim.control_step()
app.close()
