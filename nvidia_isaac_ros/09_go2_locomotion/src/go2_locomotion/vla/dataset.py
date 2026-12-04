"""Raw episode files -> LeRobot frames (pure; tools/to_lerobot.py wraps it with the lerobot library). Identical copy in
10_crazyflie_swarm."""
import glob
import os

import numpy as np

from .runner import jpeg_unpack


def list_episodes(raw):
    return sorted(glob.glob(os.path.join(raw, "*", "ep_*.npz")) + glob.glob(os.path.join(raw, "ep_*.npz")))


def load_episode(path, contract):
    e = np.load(path, allow_pickle=False)
    imgs = jpeg_unpack(e["img_buf"], e["img_off"])
    st, ac = np.asarray(e["state"], np.float32), np.asarray(e["action"], np.float32)
    T = len(imgs)
    if st.shape != (T, contract.STATE_DIM) or ac.shape != (T, contract.ACTION_DIM):
        raise ValueError(f"{path}: shapes images {T}, state {st.shape}, action {ac.shape} do not match the contract")
    if not (np.all(np.isfinite(st)) and np.all(np.isfinite(ac))):
        raise ValueError(f"{path}: non-finite values")
    if imgs[0].shape != (contract.IMG, contract.IMG, 3):
        raise ValueError(f"{path}: image shape {imgs[0].shape}")
    return {"images": imgs, "state": st, "action": ac, "task": str(e["task"]), "seed": int(e["seed"]), "path": path}


def features(contract):
    img = {"dtype": "video", "shape": (contract.IMG, contract.IMG, 3), "names": ["height", "width", "channels"]}
    return {contract.IMAGE_KEY: img,
            "observation.state": {"dtype": "float32", "shape": (contract.STATE_DIM,), "names": list(contract.STATE_KEYS)},
            "action": {"dtype": "float32", "shape": (contract.ACTION_DIM,), "names": list(contract.ACTION_KEYS)}}


def frames(ep, contract):
    for t in range(len(ep["images"])):
        yield {contract.IMAGE_KEY: ep["images"][t], "observation.state": ep["state"][t], "action": ep["action"][t], "task": ep["task"]}


def check_no_eval_seeds(seeds, contract):
    bad = sorted(s for s in set(seeds) if s >= contract.TRAIN_SEED_LIMIT)
    if bad:
        raise ValueError(f"evaluation seeds leaked into training data: {bad[:10]}")
