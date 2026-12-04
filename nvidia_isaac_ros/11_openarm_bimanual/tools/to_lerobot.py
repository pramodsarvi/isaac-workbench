"""Convert data/raw/*/ep_*.npz into a LeRobot dataset (16-D state/action, 3 cameras). Run with ../../.venv-vla.
UNRUN. The conversion itself (vla_io.lerobot_frames) is CPU-tested; the LeRobotDataset calls are copied from
07_so101_vla/tools/to_lerobot.py (LeRobot 0.7.0).

  LD_LIBRARY_PATH=$CONDA_PREFIX/lib ../../.venv-vla/bin/python tools/to_lerobot.py --raw data/raw --out data/lerobot/openarm_bimanual
"""
import argparse
import glob
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from openarm_bimanual import contract as C  # noqa: E402
from openarm_bimanual import vla_io as V  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/lerobot/openarm_bimanual")
    ap.add_argument("--repo-id", default="local/openarm_bimanual")
    args = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    files = sorted(glob.glob(os.path.join(args.raw, "*", "ep_*.npz")))
    if not files:
        sys.exit(f"no episodes under {args.raw}/*/ep_*.npz")
    print(f"{len(files)} episodes")
    shutil.rmtree(args.out, ignore_errors=True)
    ds = LeRobotDataset.create(args.repo_id, fps=C.FPS, features=V.lerobot_features(), root=args.out,
                               robot_type="openarm_bimanual", use_videos=True, image_writer_threads=8)
    for i, f in enumerate(files):
        ep = V.load_episode(f)
        assert ep["seed"] < V.TRAIN_SEED_MAX, f"eval seed leaked into training data: {f}"
        for fr in V.lerobot_frames(ep):
            ds.add_frame(fr)
        ds.save_episode()
        if i % 50 == 0:
            print(f"  {i + 1}/{len(files)}", flush=True)
    ds.finalize()
    print("frames", ds.num_frames, "episodes", ds.num_episodes, "->", args.out)


if __name__ == "__main__":
    main()
