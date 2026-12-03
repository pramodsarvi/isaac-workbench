"""Closed-loop VLA control of the RoArm-M2-S in Isaac Sim.

Every control step (15 Hz) the scene + wrist images, joint state and the instruction go to the SmolVLA server
(src/roarm/vla_server.py); the returned joint target is applied. Episodes are scored by whether the named cube ends
up in the tray.

  ./run_vla.sh --episodes 20 --headless            evaluation (success rate)
  ./run_vla.sh --task "pick up the blue cube and put it in the tray"   GUI, one instruction
  ./run_vla.sh --headless --objects --split seen --episodes 100 --name smolvla_obj   objects task (pick by name)
     splits: seen | unseen_phrasing (eval-only wordings) | unseen_object (held-out targets, only distractors in training)
     scene k uses seed --seed+k, so every policy sees the same 100 scenes. Writes logs/eval_<name>_<split>.json with
     success, wrong-object rate (picked something else: the "did it read the name" number) and per-object results.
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
parser.add_argument("--objects", action="store_true", help="named household objects task (src/roarm/objects.py)")
parser.add_argument("--split", default="seen", choices=["seen", "unseen_phrasing", "unseen_object"])
parser.add_argument("--expert", action="store_true", help="objects task: scripted expert instead of the server (upper "
                    "bound; run directly: python scripts/run_vla.py --objects --expert --headless)")
parser.add_argument("--name", default="vla", help="label for logs/eval_<name>_<split>.json (objects task)")
args = parser.parse_args()
if args.expert and not args.objects:
    sys.exit("--expert needs --objects")
if args.objects and args.seed < 1000:
    sys.exit("objects evaluation uses seeds >= 1000 (training never does)")

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": args.headless, "width": 1280, "height": 720})

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from roarm import expert  # noqa: E402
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


sim = RoArmSim(seed=args.seed, headless=args.headless, task="objects" if args.objects else "cubes")
results, frames, rows = [], [], []
for ep in range(args.episodes):
    if args.objects:
        e = sim.reset_objects(split=args.split, seed=args.seed + ep)
        color, task = e["target"], e["task"]
    else:
        color, task = sim.reset()
    if args.task:
        task = args.task
        color = next((c for c in (sorted(sim.active or sim.cubes, key=len, reverse=True)) if c in task), color)
    if args.expert:
        acts = expert.plan_object(sim.q(), sim.catalog[color], *sim.object_pose(color), fps=FPS,
                                  rng=np.random.default_rng(args.seed + ep))
    else:
        post("/reset")
    t0, ms = time.time(), []
    success = False
    for step in range(int(args.max_seconds * FPS)):
        o = sim.observe()
        if args.expert:
            a = next(acts, None)
            if a is None:
                break
            sim.control_step(a)
        else:
            r = post("/act", {"scene": b64png(o["scene"]), "wrist": b64png(o["wrist"]),
                              "state": o["state"].tolist(), "task": task})
            ms.append(r["ms"])
            sim.control_step(np.asarray(r["action"], np.float32))
        if args.record and ep < 3 and step % 2 == 0:
            frames.append(Image.fromarray(np.concatenate([o["scene"], o["wrist"]], 1)))
        # success once the cube rests in the tray and the claw has opened again
        in_tray = (color in sim.objects_in_tray()) if args.objects else sim.in_tray(color)
        if step > FPS * 3 and in_tray and o["state"][3] > 0.5:
            success = True
            for _ in range(FPS):
                sim.control_step()
            break
    if args.objects:
        for _ in range(FPS):   # let whatever was dropped settle, then score
            sim.control_step()
        others_moved = [c for c in sim.objects_in_tray() if c != color]
        success = sim.object_success(color)
        rows.append({"seed": args.seed + ep, "target": color, "task": task, "objects": sim.active,
                     "success": success, "in_tray": sim.objects_in_tray(), "steps": step + 1})
    else:
        others_moved = [c for c in sim.cubes if c != color and sim.in_tray(c)]
    results.append(success)
    print(f"[vla] ep {ep:3d} '{task}' -> {'SUCCESS' if success else 'fail'}  steps {step + 1}  "
          f"policy {np.mean(ms) if ms else 0:.0f} ms/step  wrong cubes in tray {others_moved}  "
          f"success rate {np.mean(results):.0%} ({sum(results)}/{len(results)})", flush=True)
if args.record and frames:
    frames[0].save(os.path.join(ROOT, "logs", "vla_demo.gif"), save_all=True, append_images=frames[1:],
                   duration=int(2000 / FPS), loop=0, optimize=True)
print(f"[vla] FINAL success {np.mean(results):.0%} over {len(results)} episodes", flush=True)
if args.objects and rows:
    def wilson(k, n, z=1.96):
        p, d = k / n, 1 + z * z / n
        c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
        return [float(c - h), float(c + h)]
    n, k = len(rows), sum(r["success"] for r in rows)
    wrong = sum(1 for r in rows if any(o != r["target"] for o in r["in_tray"]))
    per = {}
    for r in rows:
        per.setdefault(r["target"], [0, 0])
        per[r["target"]][0] += r["success"]
        per[r["target"]][1] += 1
    summary = {"name": args.name, "split": args.split, "episodes": n, "success_rate": k / n, "ci95": wilson(k, n),
               "wrong_object_rate": wrong / n, "per_object": {t: f"{a}/{b}" for t, (a, b) in sorted(per.items())},
               "time": time.strftime("%Y-%m-%d %H:%M"), "episodes_detail": rows}
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    out = os.path.join(ROOT, "logs", f"eval_{args.name}_{args.split}.json")
    with open(out, "w") as f:
        json.dump(summary, f, indent=1)
    print(f"[vla] {args.split}: success {k}/{n} (95% CI {summary['ci95'][0]:.0%}-{summary['ci95'][1]:.0%}), "
          f"wrong object {wrong / n:.0%}, per object {summary['per_object']} -> {out}", flush=True)
if not args.headless:
    while app.is_running():
        sim.control_step()
app.close()
