"""Raw demonstration files and their export to a LeRobot dataset. Pure numpy/PIL (CPU-tested, no lerobot import).

Raw episode  data/raw/<run>/ep_00000.npz
  image   object array of JPEG bytes, one per frame (256x256 RGB)
  state   float32[T, STATE_DIM]    action float32[T, ACTION_DIM]   (contract units)
  task    instruction string       colour, run_seed, attempt, world, template, split ("train")
  layout  JSON string of the layout (reproducibility)
progress.json next to the episodes: {"tried": attempts so far, "ok": kept episodes}; this is what makes collection resumable.

`export()` streams episodes into any sink with LeRobotDataset's add_frame/save_episode API; tools/to_lerobot.py passes
a real LeRobotDataset, the tests pass a recording fake.
"""
import glob
import io
import json
import os

import numpy as np
from PIL import Image

from nova_carter import contract as C


def jpeg(a, quality=92):
    b = io.BytesIO()
    Image.fromarray(np.asarray(a, np.uint8)).save(b, "JPEG", quality=quality)
    return np.frombuffer(b.getvalue(), np.uint8)


def unjpeg(b):
    return np.asarray(Image.open(io.BytesIO(np.asarray(b).tobytes())).convert("RGB"))


def features():
    """LeRobot feature spec of the dataset (camera1 = front camera, as smolvla_base expects)."""
    return {C.CAMERA_KEY: {"dtype": "video", "shape": (C.IMG, C.IMG, 3), "names": ["height", "width", "channels"]},
            "observation.state": {"dtype": "float32", "shape": (C.STATE_DIM,), "names": list(C.STATE_KEYS)},
            "action": {"dtype": "float32", "shape": (C.ACTION_DIM,), "names": list(C.ACTION_KEYS)}}


def save_episode(path, frames, meta):
    """frames {"image": [HxWx3 uint8], "state": [...], "action": [...]}; written atomically (tmp + rename)."""
    img = np.empty(len(frames["image"]), dtype=object)
    for i, a in enumerate(frames["image"]):
        img[i] = jpeg(a)
    tmp = path + ".part"            # not *.npz: an interrupted write must never look like an episode
    with open(tmp, "wb") as f:
        np.savez(f, image=img, state=np.asarray(frames["state"], np.float32), action=np.asarray(frames["action"], np.float32),
                 **{k: np.asarray(v) for k, v in meta.items()})
    os.replace(tmp, path)


def list_episodes(root):
    """Episode files under root (a run directory, or a directory of run directories)."""
    return sorted(glob.glob(os.path.join(root, "ep_*.npz")) + glob.glob(os.path.join(root, "*", "ep_*.npz")))


def read_progress(out):
    p = os.path.join(out, "progress.json")
    ok = len(glob.glob(os.path.join(out, "ep_*.npz")))
    if os.path.exists(p):
        with open(p) as f:
            d = json.load(f)
        return {"tried": max(int(d.get("tried", 0)), ok), "ok": ok}
    return {"tried": ok, "ok": ok}


def write_progress(out, tried, ok):
    tmp = os.path.join(out, "progress.json.tmp")
    with open(tmp, "w") as f:
        json.dump({"tried": tried, "ok": ok}, f)
    os.replace(tmp, os.path.join(out, "progress.json"))


def check_episode(e):
    t = len(e["state"])
    assert e["state"].shape == (t, C.STATE_DIM), f"state {e['state'].shape}, contract wants (T, {C.STATE_DIM})"
    assert e["action"].shape == (t, C.ACTION_DIM), f"action {e['action'].shape}"
    assert len(e["image"]) == t, "image/state length mismatch"
    assert str(e["split"]) == "train", f"non-training episode in the export (split={e['split']})"
    assert int(e["run_seed"]) < C.EVAL_SEED_MIN


def export(files, sink, log=print):
    """Stream raw episodes into sink (LeRobotDataset-like: add_frame(dict), save_episode()). Returns a summary."""
    frames = 0
    seeds = set()
    for i, f in enumerate(files):
        e = np.load(f, allow_pickle=True)
        check_episode(e)
        task = str(e["task"])
        for t in range(len(e["state"])):
            sink.add_frame({C.CAMERA_KEY: unjpeg(e["image"][t]), "observation.state": e["state"][t],
                            "action": e["action"][t], "task": task})
        sink.save_episode()
        frames += len(e["state"])
        seeds.add(int(e["run_seed"]))
        if i % 25 == 0:
            log(f"  {i + 1}/{len(files)}")
    return {"episodes": len(files), "frames": frames, "run_seeds": sorted(seeds)}
