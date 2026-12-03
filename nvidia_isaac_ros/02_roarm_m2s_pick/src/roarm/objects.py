"""Task "objects": pick a household object by its name (YCB meshes + the three coloured cubes) and put it in the tray.

Pure numpy (no Isaac imports), so layouts, instructions, splits and grasp geometry are CPU-testable
(tests/test_objects.py). The catalog lives in assets/objects/catalog.json, written by tools/fetch_objects.py.

Object frame (every catalog entry): origin at the centre of the object's bounding box, z up as it rests on the table,
x along its longest horizontal axis. `support` holds points on the object's convex hull in that frame (metres).

Why long objects lie radially: the RoArm has no wrist, so the claw always closes across the horizontal direction
perpendicular to the arm's heading. A banana is only graspable when its long axis points away from the base.
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CATALOG = os.path.join(ROOT, "assets/objects/catalog.json")

# tray for this task: larger than the cube task's 11 cm so a 19 cm banana's centre can land inside it
TRAY_CENTER = np.array([-0.02, 0.25])
TRAY_SIZE = 0.15
# reachable, camera-visible annulus in front of the arm (as scene.sample_cubes)
R_MIN, R_MAX, A_MIN, A_MAX = 0.16, 0.26, -0.75, 0.50
BASE_CLEAR = 0.09          # no object point closer than this to the base axis
GAP = 0.015                # minimum distance between two objects' hulls
CLAW_MAX_WIDTH = 0.055     # widest object the claw holds (opens ~6.2 cm at GRIPPER_OPEN, minus clearance)
JAW_SLICE = 0.02           # fingers touch the object within +-2 cm of the grasp point along the arm

# Instruction templates. EVAL_ONLY ones never appear in training data (unseen phrasing split).
TEMPLATES = [
    "pick up the {name} and put it in the tray",
    "put the {name} in the tray",
    "place the {name} into the tray",
    "grab the {name} and drop it in the tray",
    "move the {name} to the tray",
    "take the {name} and put it in the tray",
    "pick the {name} up and place it in the tray",
    "can you put the {name} in the tray",
]
EVAL_ONLY_TEMPLATES = [
    "the {name} goes in the tray",
    "I need the {name} in the tray please",
    "tidy up the {name} by putting it in the tray",
]
SPLITS = ("train", "seen", "unseen_phrasing", "unseen_object")


def load_catalog(path=CATALOG):
    """-> {name: entry}. Entries: name, aliases, kind (ycb|cube), extent[3], support[N,3], mass, groups, ..."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} missing: run tools/fetch_objects.py")
    with open(path) as f:
        cat = json.load(f)
    out = {}
    for e in cat["objects"]:
        if not e.get("fits_claw", True):
            continue
        e["support"] = np.asarray(e["support"], float)
        e["extent"] = np.asarray(e["extent"], float)
        out[e["name"]] = e
    return out, cat.get("heldout_targets", [])


def yaw_quat(yaw):
    """(w, x, y, z) for a rotation about z."""
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def quat_to_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def world_points(entry, pos, quat):
    """Support points in the world frame for an object at pos with orientation quat (w, x, y, z)."""
    return entry["support"] @ quat_to_mat(quat).T + np.asarray(pos, float)


def rest_z(entry):
    """Height of the object frame's origin when it rests on the table (z = 0)."""
    return float(-entry["support"][:, 2].min()) + 0.001


def jaw_axis(pos):
    """The claw's opening direction (TCP +y, world) when it reaches down to pos. Not quite tangential: the arm's plane
    is offset 3 cm from the base axis (URDF joint 3)."""
    from roarm import kinematics as K
    q, _ = K.ik_grasp(np.array([pos[0], pos[1], 0.03]))
    return K.fk(q)["hand_tcp"][:3, 1]


def _clear(pts, others, tray_margin=0.02):
    xy = pts[:, :2]
    if np.linalg.norm(xy, axis=1).min() < BASE_CLEAR:
        return False
    lo, hi = TRAY_CENTER - TRAY_SIZE / 2 - tray_margin, TRAY_CENTER + TRAY_SIZE / 2 + tray_margin
    if np.any(np.all((xy > lo) & (xy < hi), axis=1)):
        return False
    for o in others:
        d = np.linalg.norm(xy[:, None, :] - o[None, :, :2], axis=2)
        if d.min() < GAP:
            return False
    return True


def claw_zone(entry, pos, quat):
    """Footprint the open claw sweeps when it descends on this object: in the claw frame (jaw axis s, radial r) from
    1.5 cm beyond the fixed-jaw side to the moving jaw opened ~6.2 cm past it, +-3 cm along the arm.
    -> (jaw, radial, (s_lo, s_hi), (r_lo, r_hi)). Other objects must stay out of it, or the claw lands on them."""
    jaw = np.asarray(jaw_axis(pos), float)[:2]
    jaw /= np.linalg.norm(jaw)
    radial = np.array([jaw[1], -jaw[0]])
    pts = world_points(entry, pos, quat)[:, :2]
    s, r = pts @ jaw, pts @ radial
    c_r = 0.5 * (r.max() + r.min())
    return jaw, radial, (s.min() - 0.015, s.min() + 0.075), (c_r - 0.03, c_r + 0.03)


def in_zone(pts, zone):
    jaw, radial, (s0, s1), (r0, r1) = zone
    s, r = pts[:, :2] @ jaw, pts[:, :2] @ radial
    return bool(np.any((s > s0) & (s < s1) & (r > r0) & (r < r1)))


def place(entry, rng, others, yaw_noise=0.25, tries=200, graspable=False, zone=None):
    """Random pose (pos, quat) with the long axis roughly radial; None if nothing fits.
    graspable: also require the slice between the claw's fingers to fit the claw (target only: a 7.8 x 5.2 cm brick
    rotated 0.2 rad off radial is already 6 cm across the jaws)."""
    for _ in range(tries):
        r, a = rng.uniform(R_MIN, R_MAX), rng.uniform(A_MIN, A_MAX)
        yaw = a + rng.normal(0, yaw_noise / 2) + (np.pi if rng.random() < 0.5 else 0.0)
        if entry.get("round"):
            yaw = rng.uniform(-np.pi, np.pi)   # yaw does not matter for balls; vary the texture seen
        pos = np.array([r * np.cos(a), r * np.sin(a), rest_z(entry)])
        q = yaw_quat(yaw)
        pts = world_points(entry, pos, q)
        if graspable and grasp_geometry(entry, pos, q, jaw_axis(pos))["width"] > CLAW_MAX_WIDTH:
            continue
        if _clear(pts, others) and (zone is None or not in_zone(pts, zone)):
            return pos, q
    return None


def candidates(catalog, heldout, split):
    """Names that may be the target in this split. Held-out objects are never targets in training data."""
    if split == "unseen_object":
        return [n for n in catalog if n in heldout]
    return [n for n in catalog if n not in heldout]


def sample_episode(catalog, heldout, rng, split="train", n_min=3, n_max=5, p_confusable=0.7):
    """-> dict(target, task, template, layout={name: (pos, quat)}).

    Every scene has 3-5 objects. With probability p_confusable a distractor shares one of the target's `groups`
    (things a careless policy mixes up: lemon / golf ball / banana, strawberry / plum / red cube, ...), so the
    policy must read the name, not just pick the only yellow or the only round thing."""
    if split not in SPLITS:
        raise ValueError(split)
    target = str(rng.choice(candidates(catalog, heldout, split)))
    n = int(rng.integers(n_min, n_max + 1))
    others = [k for k in catalog if k != target]
    picks = []
    groups = set(catalog[target].get("groups", []))
    same = [k for k in others if groups & set(catalog[k].get("groups", []))]
    if same and rng.random() < p_confusable:
        picks.append(str(rng.choice(same)))
    rest = [k for k in others if k not in picks]
    picks += [str(k) for k in rng.choice(rest, size=n - 1 - len(picks), replace=False)]
    order = [target] + picks    # target placed first so it always fits
    layout, pts, zone = {}, [], None
    for name in order:
        got = place(catalog[name], rng, pts, graspable=name == target, zone=zone)
        if got is None:
            if name == target:
                return sample_episode(catalog, heldout, rng, split, n_min, n_max, p_confusable)
            continue
        layout[name] = got
        pts.append(world_points(catalog[name], *got))
        if name == target:
            zone = claw_zone(catalog[name], *got)
    templates = EVAL_ONLY_TEMPLATES if split == "unseen_phrasing" else TEMPLATES
    ti = int(rng.integers(len(templates)))
    aliases = catalog[target].get("aliases") or [target]
    alias = aliases[0] if split != "train" else str(rng.choice(aliases))
    return {"target": target, "task": templates[ti].format(name=alias), "template": templates[ti], "layout": layout}


def check_train_episode(target, template, heldout):
    """The leak guard shared by collect_demos.py and to_lerobot.py."""
    if target in heldout:
        raise ValueError(f"held-out object {target!r} is a training target")
    if template in EVAL_ONLY_TEMPLATES:
        raise ValueError(f"eval-only template in training data: {template!r}")


# ---------------- grasp geometry (expert) ----------------
def grasp_geometry(entry, pos, quat, jaw_axis, fixed_jaw=-0.010, clearance=0.003):
    """Where to put the claw for an object at pos/quat.

    jaw_axis: unit horizontal vector of the claw's opening direction (TCP +y) in the world.
    Returns dict(xy, top, bottom, y_off, width): xy is the centre of the slice between the fingers, y_off the sideways TCP offset that puts the fixed
    jaw `clearance` away from the object's -y side (kinematics.grasp_offset generalised), width the extent across the jaws.
    """
    pts = world_points(entry, pos, quat)
    jaw = np.asarray(jaw_axis, float)[:2]
    jaw /= np.linalg.norm(jaw)
    radial = np.array([jaw[1], -jaw[0]])
    s = pts[:, :2] @ jaw
    r = pts[:, :2] @ radial
    c_r = 0.5 * (r.max() + r.min())
    near = np.abs(r - c_r) < JAW_SLICE     # the fingers only touch this slice (a curved banana is thin there)
    if near.sum() >= 3:
        s = s[near]
    c_s = 0.5 * (s.max() + s.min())
    xy = c_s * jaw + c_r * radial
    half = 0.5 * (s.max() - s.min())
    return {"xy": xy, "top": float(pts[:, 2].max()), "bottom": float(pts[:, 2].min()),
            "y_off": fixed_jaw + half + clearance, "width": 2 * half}


def grasp_height(entry, geo):
    """Grasp-point height: 40% of the height below the top (as for the cubes), never so low the jaw tips hit the
    table; a catalog `grasp_z` (fraction of the height from the bottom) overrides."""
    h = geo["top"] - geo["bottom"]
    if "grasp_z" in entry:
        return geo["bottom"] + entry["grasp_z"] * h
    return max(geo["top"] - 0.4 * h, geo["bottom"] + 0.016)


def in_tray(pos):
    p = np.asarray(pos, float)
    return bool(np.all(np.abs(p[:2] - TRAY_CENTER) < TRAY_SIZE / 2) and p[2] < 0.12)
