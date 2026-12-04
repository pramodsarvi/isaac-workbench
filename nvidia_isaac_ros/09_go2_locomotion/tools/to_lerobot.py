"""Convert data/raw/**/ep_*.npz (scripts/collect_vla_demos.py) into a LeRobot dataset (run with ../../.venv-vla/bin/python).
The pure part (reading, validation, frame dicts, eval-seed guard) is src/go2_locomotion/vla/dataset.py and is CPU-tested;
the LeRobot calls below mirror 07_so101_vla/tools/to_lerobot.py and are UNRUN.

  ../../.venv-vla/bin/python tools/to_lerobot.py --raw data/raw --out data/lerobot/go2_cmd
"""
import argparse
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from go2_locomotion.vla import contract as C, dataset as D  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--raw", default="data/raw")
parser.add_argument("--out", default="data/lerobot/go2_cmd")
parser.add_argument("--repo-id", default="local/go2_cmd")
parser.add_argument("--check-only", action="store_true", help="validate the raw episodes and exit (no lerobot needed)")
args = parser.parse_args()

files = D.list_episodes(args.raw)
if not files:
    sys.exit(f"no ep_*.npz under {args.raw}")
eps = [D.load_episode(f, C) for f in files]                      # validates shapes / finite / image size
D.check_no_eval_seeds([e["seed"] for e in eps], C)
print(f"{len(eps)} episodes, {sum(len(e['images']) for e in eps)} frames, {len({e['task'] for e in eps})} distinct task strings")
if args.check_only:
    sys.exit(0)

from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

shutil.rmtree(args.out, ignore_errors=True)
ds = LeRobotDataset.create(args.repo_id, fps=C.FPS, features=D.features(C), root=args.out, robot_type=C.ROBOT_TYPE,
                           use_videos=True, image_writer_threads=8)
for i, ep in enumerate(eps):
    for fr in D.frames(ep, C):
        ds.add_frame(fr)
    ds.save_episode()
    if i % 50 == 0:
        print(f"  {i + 1}/{len(eps)}", flush=True)
ds.finalize()
print("frames", ds.num_frames, "episodes", ds.num_episodes, "->", args.out)
