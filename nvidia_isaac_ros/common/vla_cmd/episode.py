"""Episode record (npz), scoring (success per intent), Wilson interval. Pure numpy (+PIL only for PNG packing)."""
import io
import numpy as np
from . import expert as X
from .spec import CMD_HZ

MIN_FRAC = 0.5      # achieved fraction of the commanded displacement / rotation that counts as success


def score(spec, scenario, poses, fell):
    """poses: (T+1, 3) world (x, y, yaw) incl. start. -> (success: bool, info: dict). Same rule for every policy."""
    poses = np.asarray(poses, dtype=np.float64)
    i, dur = scenario.intent, (len(poses) - 1) / CMD_HZ
    p0, p1 = poses[0], poses[-1]
    dyaw = float(sum(X._wrap(poses[k + 1, 2] - poses[k, 2]) for k in range(len(poses) - 1)))
    d_body = X.world_to_body(p0, p1[:2])           # displacement in the start body frame
    info = {"fell": bool(fell), "dx": float(d_body[0]), "dy": float(d_body[1]), "dyaw": dyaw}
    if fell:
        return False, info
    k, v = i.kind, i.speed
    if k == "stop":
        ok = np.hypot(*d_body) < 0.15 and abs(dyaw) < 0.3
    elif k in ("forward", "backward", "strafe_left", "strafe_right"):
        axis = {"forward": (0, 1, spec.vx_fwd), "backward": (0, -1, spec.vx_back),
                "strafe_left": (1, 1, spec.vy), "strafe_right": (1, -1, spec.vy)}[k]
        want = v * axis[2] * dur
        along, off = axis[1] * d_body[axis[0]], abs(d_body[1 - axis[0]])
        ok = along >= MIN_FRAC * want and off <= 0.5 * max(along, 0.0) + 0.1 and abs(dyaw) < 0.6
        info["want"] = float(want)
    elif k in ("turn_left", "turn_right"):
        want = v * spec.yaw * dur
        along = dyaw if k == "turn_left" else -dyaw
        ok = along >= MIN_FRAC * want and np.hypot(*d_body) < 0.3
        info["want"] = float(want)
    else:  # go_to
        d = float(np.hypot(*(np.array(scenario.balls[i.colour]) - p1[:2])))
        info["final_dist"] = d
        ok = d <= spec.goal_radius
    return bool(ok), info


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(c - h), float(c + h)


def png(a):
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(a).save(b, "PNG")
    return b.getvalue()


def unpng(b):
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(bytes(b))).convert("RGB"))


def save_episode(path, scenario, images, states, actions, poses, info):
    packed = np.empty(len(images), dtype=object)       # one bytes object per frame (never a 2-D array)
    for i, im in enumerate(images):
        packed[i] = png(im)
    np.savez_compressed(path, seed=scenario.seed, instruction=scenario.instruction, kind=scenario.intent.kind,
                        images=packed,
                        state=np.asarray(states, np.float32), action=np.asarray(actions, np.float32),
                        poses=np.asarray(poses, np.float64), info=str(info))


def load_episode(path):
    e = np.load(path, allow_pickle=True)
    return {"seed": int(e["seed"]), "instruction": str(e["instruction"]), "kind": str(e["kind"]),
            "images": [unpng(b) for b in e["images"]], "state": e["state"], "action": e["action"], "poses": e["poses"]}
