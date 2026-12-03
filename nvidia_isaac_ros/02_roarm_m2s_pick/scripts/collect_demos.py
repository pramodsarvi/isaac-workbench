"""Record scripted-expert demonstrations for VLA training.

Each episode: random layout + lighting, a target and an instruction, the expert does it; only successes are saved to
data/raw/<run>/ep_XXXXX.npz:
  wrist, scene : JPEG bytes per frame (256x256 RGB)      state  : float32[T, 4] joint positions
  action       : float32[T, 4] commanded joint targets   task   : instruction string
  (task objects) target, template, objects (names on the table), seed
Convert with tools/to_lerobot.py (models venv).

  python scripts/collect_demos.py --episodes 100 --seed 0 --out data/raw/run0                 # three cubes by colour
  python scripts/collect_demos.py --task objects --episodes 400 --seed 200 --out data/raw/obj_w0   # objects by name
  scripts/collect_many.sh 2 1000       # 2 parallel collectors x 1000 episodes of the objects task
Re-running with the same --out resumes: existing episodes are kept and counted. Seeds >= 1000 are evaluation seeds.
"""
import argparse
import glob
import io
import os
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("--episodes", type=int, default=100, help="successful episodes wanted in --out (resumes)")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", default="data/raw/run0")
parser.add_argument("--task", choices=["cubes", "objects"], default="cubes")
parser.add_argument("--headless", action="store_true", default=True)
args = parser.parse_args()
if args.seed >= 1000:
    sys.exit("seeds >= 1000 are reserved for evaluation (scripts/run_vla.py)")

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": args.headless})

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from roarm import expert  # noqa: E402
from roarm import objects as O  # noqa: E402
from roarm.sim_env import FPS, RoArmSim  # noqa: E402


def jpeg(a):
    b = io.BytesIO()
    Image.fromarray(a).save(b, "JPEG", quality=92)
    return np.frombuffer(b.getvalue(), np.uint8)


out = os.path.join(ROOT, args.out)
os.makedirs(out, exist_ok=True)
ok = len(glob.glob(os.path.join(out, "ep_*.npz")))
# a resumed run must not replay the scenes it already recorded: offset the seed by the episodes on disk
sim = RoArmSim(seed=args.seed if ok == 0 else (args.seed + 1) * 100003 + ok, task=args.task)  # never 1000+k
if ok:
    print(f"[collect] resuming {args.out}: {ok} episodes already there", flush=True)
tried, per_obj = 0, {}
t0 = time.time()
while ok < args.episodes:
    tried += 1
    meta = {}
    if args.task == "objects":
        ep = sim.reset_objects(split="train")
        target, task = ep["target"], ep["task"]
        O.check_train_episode(target, ep["template"], sim.heldout)
        pos, quat = sim.object_pose(target)
        plan = expert.plan_object(sim.q(), sim.catalog[target], pos, quat, fps=FPS, rng=sim.rng)
        meta = {"target": target, "template": ep["template"], "objects": np.array(list(ep["layout"]))}
    else:
        target, task = sim.reset()
        p, yaw = sim.cube_pose(target)
        plan = expert.plan(sim.q(), p[:2], yaw, slot_index=int(sim.rng.integers(5)), fps=FPS, rng=sim.rng)
    frames = {"wrist": [], "scene": [], "state": [], "action": []}
    for a in plan:
        o = sim.observe()
        frames["wrist"].append(jpeg(o["wrist"]))
        frames["scene"].append(jpeg(o["scene"]))
        frames["state"].append(o["state"])
        frames["action"].append(a)
        sim.control_step(a)
    for _ in range(FPS // 2):
        sim.control_step()
    success = sim.object_success(target) if args.task == "objects" else sim.in_tray(target)
    s = per_obj.setdefault(target, [0, 0])
    s[0] += success
    s[1] += 1
    if success:
        np.savez(os.path.join(out, f"ep_{ok:05d}.npz"),
                 wrist=np.array(frames["wrist"], dtype=object), scene=np.array(frames["scene"], dtype=object),
                 state=np.array(frames["state"], np.float32), action=np.array(frames["action"], np.float32),
                 task=task, seed=args.seed, **meta)
        ok += 1
    print(f"[collect] ep {tried:4d} {target:12s} {'OK  ' if success else 'FAIL'} len {len(frames['state'])}  "
          f"saved {ok}/{args.episodes}  success {sum(v[0] for v in per_obj.values()) / tried:.0%}  "
          f"{(time.time() - t0) / tried:.1f}s/ep  '{task}'", flush=True)
print("[collect] expert success per target: " +
      ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in sorted(per_obj.items())), flush=True)
app.close()
