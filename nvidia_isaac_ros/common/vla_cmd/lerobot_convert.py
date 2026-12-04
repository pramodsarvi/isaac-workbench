"""Raw episodes (data/raw/*/ep_*.npz) -> LeRobot dataset. Run in ../../.venv-vla (needs lerobot). Frames/features
logic is lerobot-free (frames(), FEATURES) and CPU-tested; only convert() imports lerobot."""
import glob
import os
import shutil
from .episode import load_episode
from .spec import ACTION_NAMES, CMD_HZ, IMG, STATE_DIM, STATE_NAMES

CAMERA_KEY = "observation.images.camera1"       # smolvla_base uses camera1..3; we fill camera1, train.sh adds 2 empty
FEATURES = {CAMERA_KEY: {"dtype": "video", "shape": (IMG, IMG, 3), "names": ["height", "width", "channels"]},
            "observation.state": {"dtype": "float32", "shape": (STATE_DIM,), "names": list(STATE_NAMES)},
            "action": {"dtype": "float32", "shape": (3,), "names": list(ACTION_NAMES)}}


def frames(ep):
    """Yield LeRobot frame dicts for one loaded episode."""
    for t in range(len(ep["action"])):
        yield {CAMERA_KEY: ep["images"][t], "observation.state": ep["state"][t], "action": ep["action"][t],
               "task": ep["instruction"]}


def convert(raw_dir, out, repo_id, robot_type):
    files = sorted(glob.glob(os.path.join(raw_dir, "*", "ep_*.npz")) + glob.glob(os.path.join(raw_dir, "ep_*.npz")))
    assert files, f"no episodes under {raw_dir}"
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    shutil.rmtree(out, ignore_errors=True)
    ds = LeRobotDataset.create(repo_id, fps=CMD_HZ, features=FEATURES, root=out, robot_type=robot_type,
                               use_videos=True, image_writer_threads=8)
    seeds = set()
    for i, f in enumerate(files):
        ep = load_episode(f)
        seeds.add(ep["seed"])
        for fr in frames(ep):
            ds.add_frame(fr)
        ds.save_episode()
        if i % 50 == 0:
            print(f"  {i + 1}/{len(files)}", flush=True)
    assert all(s < 1000 for s in seeds), f"eval seeds leaked into training data: {sorted(seeds)}"
    ds.finalize()
    print("frames", ds.num_frames, "episodes", ds.num_episodes, "->", out)
