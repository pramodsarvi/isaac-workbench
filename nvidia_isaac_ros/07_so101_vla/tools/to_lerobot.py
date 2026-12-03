"""Convert data/raw/*/ep_*.npz into a LeRobot dataset in LeRobot SO-101 units (run with ../../.venv-models/bin/python).

State/action: radians -> contract.sim_to_lerobot (arm -100..100, gripper 0..100), names "<joint>.pos" as LeRobot's
so101_follower. Cameras: camera1 = front, camera2 = wrist (smolvla_base keys; camera3 left empty via
--policy.empty_cameras=1 at training time).

  ../../.venv-models/bin/python tools/to_lerobot.py --raw data/raw --out data/lerobot/so101_taskA
"""
import argparse
import glob
import io
import os
import shutil
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from so101_vla import contract as C  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--raw", default="data/raw")
parser.add_argument("--out", default="data/lerobot/so101_taskA")
parser.add_argument("--repo-id", default="local/so101_taskA")
args = parser.parse_args()

from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

IMG = {"dtype": "video", "shape": (C.IMG, C.IMG, 3), "names": ["height", "width", "channels"]}
FEATURES = {"observation.images.camera1": IMG, "observation.images.camera2": IMG,
            "observation.state": {"dtype": "float32", "shape": (6,), "names": list(C.STATE_KEYS)},
            "action": {"dtype": "float32", "shape": (6,), "names": list(C.STATE_KEYS)}}

files = sorted(glob.glob(os.path.join(args.raw, "*", "ep_*.npz")))
seeds = set()
print(f"{len(files)} episodes")
shutil.rmtree(args.out, ignore_errors=True)
ds = LeRobotDataset.create(args.repo_id, fps=C.FPS, features=FEATURES, root=args.out, robot_type="so101_follower",
                           use_videos=True, image_writer_threads=8)
dec = lambda b: np.asarray(Image.open(io.BytesIO(b.tobytes())).convert("RGB"))  # noqa: E731
for i, f in enumerate(files):
    e = np.load(f, allow_pickle=True)
    seeds.add(int(e["seed"]))
    st = C.sim_to_lerobot(e["state"]).astype(np.float32)
    ac = C.sim_to_lerobot(e["action"]).astype(np.float32)
    for t in range(len(st)):
        ds.add_frame({"observation.images.camera1": dec(e["front"][t]), "observation.images.camera2": dec(e["wrist"][t]),
                      "observation.state": st[t], "action": ac[t], "task": str(e["task"])})
    ds.save_episode()
    if i % 50 == 0:
        print(f"  {i + 1}/{len(files)}", flush=True)
assert all(s < 1000 for s in seeds), f"eval seeds leaked into training data: {sorted(seeds)}"
ds.finalize()
print("frames", ds.num_frames, "episodes", ds.num_episodes, "seeds", sorted(seeds), "->", args.out)
