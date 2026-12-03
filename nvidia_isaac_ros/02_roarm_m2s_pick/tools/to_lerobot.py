"""Convert data/raw/*/ep_*.npz demonstrations into a LeRobot dataset (run with ../../.venv-models/bin/python).

Camera keys follow lerobot/smolvla_base: camera1 = fixed scene camera, camera2 = wrist camera (camera3 unused).
  ../../.venv-models/bin/python tools/to_lerobot.py --raw data/raw --out data/lerobot/roarm_pick
  ../../.venv-models/bin/python tools/to_lerobot.py --raw data/raw --glob 'obj_*' --out data/lerobot/roarm_objects \
      --repo-id local/roarm_objects                              # the objects task (scripts/collect_many.sh output)
Objects-task episodes are checked against the eval splits (held-out targets, eval-only phrasings, seeds >= 1000).
"""
import argparse
import glob
import io
import os
import shutil

import sys

import numpy as np
from PIL import Image

from lerobot.datasets.lerobot_dataset import LeRobotDataset

parser = argparse.ArgumentParser()
parser.add_argument("--raw", default="data/raw")
parser.add_argument("--out", default="data/lerobot/roarm_pick")
parser.add_argument("--repo-id", default="local/roarm_pick")
parser.add_argument("--fps", type=int, default=15)
parser.add_argument("--glob", default="run*", help="run directories under --raw (cube task: run*, objects: 'obj_*')")
args = parser.parse_args()

JOINTS = ["base", "shoulder", "elbow", "gripper"]
FEATURES = {
    "observation.images.camera1": {"dtype": "video", "shape": (256, 256, 3), "names": ["height", "width", "channels"]},
    "observation.images.camera2": {"dtype": "video", "shape": (256, 256, 3), "names": ["height", "width", "channels"]},
    "observation.state": {"dtype": "float32", "shape": (4,), "names": JOINTS},
    "action": {"dtype": "float32", "shape": (4,), "names": JOINTS},
}

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from roarm import objects as O  # noqa: E402

files = sorted(glob.glob(os.path.join(args.raw, args.glob, "ep_*.npz")))
HELD = O.load_catalog()[1] if os.path.exists(O.CATALOG) else []
counts = {}
print(f"{len(files)} episodes")
shutil.rmtree(args.out, ignore_errors=True)
ds = LeRobotDataset.create(args.repo_id, fps=args.fps, features=FEATURES, root=args.out, robot_type="roarm_m2s",
                           use_videos=True, image_writer_threads=8)
dec = lambda b: np.asarray(Image.open(io.BytesIO(b.tobytes())).convert("RGB"))  # noqa: E731
for i, f in enumerate(files):
    e = np.load(f, allow_pickle=True)
    task = str(e["task"])
    if "seed" in e and int(e["seed"]) >= 1000:
        raise SystemExit(f"{f}: eval seed {int(e['seed'])} in training data")
    kinds = counts.setdefault("_kinds", set())
    kinds.add("target" in e)
    if len(kinds) > 1:
        raise SystemExit("cube-task and objects-task episodes mixed: pick one with --glob")
    if "target" in e:   # objects task: held-out names and eval-only phrasings must never be trained on
        O.check_train_episode(str(e["target"]), str(e["template"]), HELD)
        counts[str(e["target"])] = counts.get(str(e["target"]), 0) + 1
    for t in range(len(e["state"])):
        ds.add_frame({"observation.images.camera1": dec(e["scene"][t]), "observation.images.camera2": dec(e["wrist"][t]),
                      "observation.state": e["state"][t], "action": e["action"][t], "task": task})
    ds.save_episode()
    if i % 50 == 0:
        print(f"  {i + 1}/{len(files)}", flush=True)
ds.finalize()
counts.pop("_kinds", None)
if counts:
    print("episodes per target:", dict(sorted(counts.items())))
print("frames", ds.num_frames, "episodes", ds.num_episodes, "->", args.out)
