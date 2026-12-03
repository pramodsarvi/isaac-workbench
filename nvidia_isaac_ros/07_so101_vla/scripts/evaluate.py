"""Task A evaluation (README protocol): seeds 1000..1000+N-1, one layout + colour per seed, 30 s limit.

  ./run.sh scripts/evaluate.py --policy expert                 # scripted upper bound
  ./run.sh scripts/evaluate.py --policy server --name smolvla_ft_4k   # a policy behind src/so101_vla/policy_server.py
Writes logs/eval_<name>.json (per-episode results, success rate, Wilson 95% interval).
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
parser.add_argument("--policy", choices=["expert", "server"], default="server")
parser.add_argument("--name", default=None, help="label for logs/eval_<name>.json")
parser.add_argument("--episodes", type=int, default=100)
parser.add_argument("--first-seed", type=int, default=1000)
parser.add_argument("--max-seconds", type=float, default=30.0)
parser.add_argument("--server", default="http://127.0.0.1:8770")
parser.add_argument("--dr", type=int, default=0, help="1 = generalisation split with lighting/camera shifts")
parser.add_argument("--record", type=int, default=0, help="save the first N episodes as logs/eval_<name>_epK.gif")
parser.add_argument("--headless", action="store_true")
args, _ = parser.parse_known_args()
name = args.name or args.policy

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": args.headless})

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from so101_vla import contract as C  # noqa: E402
from so101_vla import expert  # noqa: E402
from so101_vla.sim_env import SO101Sim  # noqa: E402


def post(path, payload=None):
    req = urllib.request.Request(args.server + path, json.dumps(payload or {}).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def b64png(a):
    b = io.BytesIO()
    Image.fromarray(a).save(b, "PNG")
    return base64.b64encode(b.getvalue()).decode()


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(c - h), float(c + h)


sim = SO101Sim(seed=args.first_seed, headless=args.headless, dr=args.dr)
os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
rows = []
for k in range(args.episodes):
    seed = args.first_seed + k
    colour, task = sim.reset(seed=seed)
    steps, ms, frames, done = int(args.max_seconds * C.FPS), [], [], False
    if args.policy == "expert":
        p, yaw = sim.cube_pose(colour)
        acts = expert.plan(sim.q(), p[:2], yaw, sim.layout["bowl"], rng=np.random.default_rng(seed))
    else:
        post("/reset")
    for t in range(steps):
        o = sim.observe()
        if args.record > k and t % 2 == 0:
            frames.append(Image.fromarray(np.concatenate([o["front"], o["wrist"]], 1)))
        if args.policy == "expert":
            a = next(acts, None)
            if a is None:
                done = True
                break
        else:
            r = post("/act", {"front": b64png(o["front"]), "wrist": b64png(o["wrist"]),
                              "state": C.sim_to_lerobot(o["state"]).tolist(), "task": task})
            ms.append(r["ms"])
            a = C.lerobot_to_sim(r["action"])
        sim.control_step(a)
        # early stop: success holds with the jaws open again (cube released, not just carried over the bowl)
        if t > 3 * C.FPS and t % C.FPS == 0 and o["state"][5] > np.radians(30) and sim.success(colour):
            done = True
            break
    for _ in range(C.FPS):
        sim.control_step()
    ok = sim.success(colour)
    rows.append({"seed": seed, "colour": colour, "task": task, "success": ok, "steps": t + 1,
                 "policy_ms": float(np.mean(ms)) if ms else None})
    if frames:
        frames[0].save(os.path.join(ROOT, "logs", f"eval_{name}_ep{k}.gif"), save_all=True, append_images=frames[1:],
                       duration=int(2000 / C.FPS), loop=0, optimize=True)
    n_ok = sum(r["success"] for r in rows)
    print(f"[eval] {name} seed {seed} {colour:5s} {'SUCCESS' if ok else 'fail   '} steps {t + 1:4d}  "
          f"running {n_ok}/{len(rows)} = {n_ok / len(rows):.0%}", flush=True)
n_ok = sum(r["success"] for r in rows)
lo, hi = wilson(n_ok, len(rows))
summary = {"name": name, "policy": args.policy, "dr": args.dr, "episodes": len(rows), "successes": n_ok,
           "success_rate": n_ok / max(len(rows), 1), "ci95": [lo, hi], "time": time.strftime("%Y-%m-%d %H:%M"),
           "episodes_detail": rows}
with open(os.path.join(ROOT, "logs", f"eval_{name}.json"), "w") as f:
    json.dump(summary, f, indent=1)
print(f"[eval] FINAL {name}: {n_ok}/{len(rows)} = {summary['success_rate']:.0%}  (95% CI {lo:.0%}-{hi:.0%})", flush=True)
app.close()
