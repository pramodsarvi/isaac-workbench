"""Convert data/raw/*/ep_*.npz demonstrations into a LeRobot dataset (run with ../../.venv-models/bin/python).

Camera keys follow lerobot/smolvla_base: camera1 = fixed scene camera, camera2 = wrist camera (camera3 unused).
  ../../.venv-models/bin/python tools/to_lerobot.py --raw data/raw --out data/lerobot/roarm_pick
"""
import argparse
import glob
import io
import os
import shutil

import numpy as np
from PIL import Image

from lerobot.datasets.lerobot_dataset import LeRobotDataset

parser = argparse.ArgumentParser()
parser.add_argument("--raw", default="data/raw")
parser.add_argument("--out", default="data/lerobot/roarm_pick")
parser.add_argument("--repo-id", default="local/roarm_pick")
parser.add_argument("--fps", type=int, default=15)
args = parser.parse_args()

JOINTS = ["base", "shoulder", "elbow", "gripper"]
FEATURES = {
    "observation.images.camera1": {"dtype": "video", "shape": (256, 256, 3), "names": ["height", "width", "channels"]},
    "observation.images.camera2": {"dtype": "video", "shape": (256, 256, 3), "names": ["height", "width", "channels"]},
    "observation.state": {"dtype": "float32", "shape": (4,), "names": JOINTS},
    "action": {"dtype": "float32", "shape": (4,), "names": JOINTS},
}

files = sorted(glob.glob(os.path.join(args.raw, "*", "ep_*.npz")))
print(f"{len(files)} episodes")
shutil.rmtree(args.out, ignore_errors=True)
ds = LeRobotDataset.create(args.repo_id, fps=args.fps, features=FEATURES, root=args.out, robot_type="roarm_m2s",
                           use_videos=True, image_writer_threads=8)
dec = lambda b: np.asarray(Image.open(io.BytesIO(b.tobytes())).convert("RGB"))  # noqa: E731
for i, f in enumerate(files):
    e = np.load(f, allow_pickle=True)
    task = str(e["task"])
    for t in range(len(e["state"])):
        ds.add_frame({"observation.images.camera1": dec(e["scene"][t]), "observation.images.camera2": dec(e["wrist"][t]),
                      "observation.state": e["state"][t], "action": e["action"][t], "task": task})
    ds.save_episode()
    if i % 50 == 0:
        print(f"  {i + 1}/{len(files)}", flush=True)
ds.finalize()
print("frames", ds.num_frames, "episodes", ds.num_episodes, "->", args.out)
