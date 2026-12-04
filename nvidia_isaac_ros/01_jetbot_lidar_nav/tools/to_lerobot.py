"""Convert data/raw/*/ep_*.npz into a LeRobot dataset (run with ../../.venv-vla/bin/python).

State = 18 lidar bins + v, w; action = (v, w) in physical units; camera1 = front camera (smolvla_base's first camera slot).
The conversion logic is dataset.export(), CPU-tested with a recording fake; only the LeRobotDataset calls below are not.
Fails if any episode is not a training-split episode (evaluation seeds must never reach the dataset).

  LD_LIBRARY_PATH=$CONDA_PREFIX/lib ../../.venv-vla/bin/python tools/to_lerobot.py --raw data/raw --out data/lerobot/jetbot_goto
"""
import argparse
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from jetbot_nav import contract as C  # noqa: E402
from jetbot_nav import dataset as D  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--raw", default="data/raw")
parser.add_argument("--out", default=f"data/lerobot/{C.DATASET_NAME}")
parser.add_argument("--repo-id", default=f"local/{C.DATASET_NAME}")
args = parser.parse_args()

from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

files = D.list_episodes(args.raw)
if not files:
    sys.exit(f"no episodes under {args.raw}: run scripts/vla_collect.py first")
print(f"{len(files)} episodes")
shutil.rmtree(args.out, ignore_errors=True)
ds = LeRobotDataset.create(args.repo_id, fps=C.FPS, features=D.features(), root=args.out, robot_type="wheeled",
                           use_videos=True, image_writer_threads=8)
summary = D.export(files, ds)
ds.finalize()
print(f"frames {ds.num_frames} episodes {ds.num_episodes} run seeds {summary['run_seeds']} -> {args.out}")
