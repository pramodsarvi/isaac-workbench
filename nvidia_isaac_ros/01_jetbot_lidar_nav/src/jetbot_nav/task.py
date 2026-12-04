"""Task "go to the {colour} box": layout sampling, success/failure judging, analytic lidar, expert planning.
Pure numpy (CPU-tested). The Isaac Sim side (sim_env.py) builds exactly this layout and asks `judge` for the outcome,
so the fake simulator used by the tests and the real one agree on what success means.

World: the procedural 3-room house (house_layout.py; `world` = house seed, furniture jitter as in house_builder.build).
Three coloured boxes (red/green/blue, 0.4 m square pillars) sit on the floor; the instruction names one of them.
  success    robot centre within SUCCESS_R of the named box's centre (box surface ~0.35 m away; never touching it)
  wrong_box  robot centre within SUCCESS_R of another box first
  collision  robot disc (ROBOT_R) overlaps a wall, furniture or a box
  timeout    contract.MAX_SECONDS passed
"""
import math
import random

import numpy as np

from jetbot_nav import contract as C
from jetbot_nav import planner
from jetbot_nav.house_layout import furniture_boxes, walls

BOX_SIZE, BOX_H = 0.4, 0.5
ROBOT_R = 0.12                       # nav_env.ROBOT_R
SUCCESS_R = 0.55
INFLATE = 0.25                       # planning margin around obstacles (robot radius + 0.13 m slack)
ZONE_R = SUCCESS_R + 0.1             # the expert keeps this far from every box it is NOT going to
BOUNDS = (-5.2, -4.2, 5.2, 4.2)      # planning grid (house spans x +-5, y +-4)
SAMPLE_X, SAMPLE_Y = 4.6, 3.6        # where starts/boxes are sampled (nav_env._sample_free)


def static_aabbs(world=0):
    """Walls + furniture of the house with seed `world`, as (x0, y0, x1, y1). Matches house_builder.build()."""
    rng = random.Random(world)
    f = furniture_boxes(rng.uniform)
    return [(cx - sx / 2, cy - sy / 2, cx + sx / 2, cy + sy / 2) for _, cx, cy, sx, sy, _ in list(walls()) + f]


def box_aabb(xy):
    h = BOX_SIZE / 2
    return (xy[0] - h, xy[1] - h, xy[0] + h, xy[1] + h)


def dist_to_aabb(p, b):
    dx = max(b[0] - p[0], 0.0, p[0] - b[2])
    dy = max(b[1] - p[1], 0.0, p[1] - b[3])
    return math.hypot(dx, dy)


def plan(layout, start_xy, colour=None):
    """Waypoints from start_xy to the named box (or None): the target is an obstacle too (stop at <= 0.5 m from its
    centre), every other box is a no-go disc of radius ZONE_R."""
    colour = colour or layout["colour"]
    tgt = layout["boxes"][colour]
    aabbs = static_aabbs(layout["world"]) + [box_aabb(tgt)]
    discs = [(xy[0], xy[1], ZONE_R) for c, xy in layout["boxes"].items() if c != colour]
    return planner.find_path(planner.Grid(BOUNDS, aabbs, discs, INFLATE), start_xy, tgt, SUCCESS_R - 0.05)


def sample_layout(rng, world=0):
    """-> {"world", "start": (x, y, yaw), "boxes": {colour: (x, y)}, "colour": target, "template": int}.
    Rejection-sampled until the scripted expert has a path to every box, so any colour is a valid instruction."""
    static = static_aabbs(world)

    def free(p, margin):
        return all(dist_to_aabb(p, b) > margin for b in static)

    def draw(margin):
        for _ in range(500):
            p = (float(rng.uniform(-SAMPLE_X, SAMPLE_X)), float(rng.uniform(-SAMPLE_Y, SAMPLE_Y)))
            if free(p, margin):
                return p
        raise RuntimeError("no free spot found (house too crowded?)")

    while True:
        start = draw(0.35)
        boxes = {}
        for c in sorted(C.COLOURS):
            for _ in range(200):
                p = draw(BOX_SIZE / 2 + 0.3)
                if all(math.dist(p, q) > 1.0 for q in boxes.values()) and math.dist(p, start) > 1.0:
                    boxes[c] = p
                    break
        if len(boxes) < len(C.COLOURS):
            continue
        layout = {"world": int(world), "start": (start[0], start[1], float(rng.uniform(-math.pi, math.pi))),
                  "boxes": boxes, "colour": "", "template": int(rng.integers(len(C.TRAIN_TEMPLATES)))}
        if all(plan(layout, start, c) is not None for c in sorted(boxes)):
            layout["colour"] = sorted(boxes)[int(rng.integers(len(boxes)))]
            return layout


def judge(layout, xy):
    """running / success / wrong_box / collision for a robot at xy (analytic, from the true layout)."""
    return Judge(layout)(xy)


class Judge:
    """judge() with the static geometry cached (called every control step)."""

    def __init__(self, layout):
        self.layout = layout
        self.static = static_aabbs(layout["world"])
        self.box_aabbs = {c: box_aabb(p) for c, p in layout["boxes"].items()}
        self.all = self.static + list(self.box_aabbs.values())

    def __call__(self, xy):
        if any(dist_to_aabb(xy, b) < ROBOT_R for b in self.all):
            return "collision"
        for c, p in self.layout["boxes"].items():
            if math.dist(xy, p) < SUCCESS_R:
                return "success" if c == self.layout["colour"] else "wrong_box"
        return "running"


SUB = 3  # rays per bin, like nav_env


def lidar_ranges(layout, pose, rng=None, noise=0.0, aabbs=None):
    """The 36 PPO lidar bins (m, capped at LIDAR_MAX_R) from the true geometry: same ray layout and min-pooling as
    nav_env.NavEnv.lidar(). 0 deg = forward, CCW, bin b covers [10b, 10b+10) deg."""
    boxes = aabbs if aabbs is not None else static_aabbs(layout["world"]) + [box_aabb(p) for p in layout["boxes"].values()]
    x, y, yaw = pose
    n = C.LIDAR_RAW_BINS * SUB
    ang = yaw + (np.arange(n) + 0.5) * (2 * math.pi / n) - math.pi / n
    d = np.stack([np.cos(ang), np.sin(ang)], -1)
    d = np.where(np.abs(d) < 1e-6, 1e-6, d)                 # (R, 2)
    b = np.asarray(boxes)                                    # (B, 4)
    o = np.array([x, y])
    t1 = (b[None, :, 0:2] - o) / d[:, None]
    t2 = (b[None, :, 2:4] - o) / d[:, None]
    tmin, tmax = np.minimum(t1, t2).max(-1), np.maximum(t1, t2).min(-1)
    hit = (tmax >= tmin) & (tmin > 0)
    t = np.where(hit, tmin, C.LIDAR_MAX_R).min(-1).clip(max=C.LIDAR_MAX_R)
    r = t.reshape(C.LIDAR_RAW_BINS, SUB).min(-1)
    if noise and rng is not None:
        r = np.clip(r + noise * rng.standard_normal(r.shape), 0.05, C.LIDAR_MAX_R)
    return r

HFOV = math.radians(90.0)            # camera horizontal field of view (sim_env sets the matching focal length)


def visible(layout, pose, colour=None, margin=math.radians(8.0)):
    """True if the named pillar is inside the camera's field of view and no wall/crate/furniture/other pillar blocks the straight
    line to its centre (the camera sees it, at least roughly: occlusion is checked at 5 cm steps along the centre line)."""
    colour = colour or layout["colour"]
    x, y, yaw = pose
    tx, ty = layout["boxes"][colour]
    bearing = (math.atan2(ty - y, tx - x) - yaw + math.pi) % (2 * math.pi) - math.pi
    if abs(bearing) > HFOV / 2 - margin:
        return False
    d = math.hypot(tx - x, ty - y)
    own = box_aabb((tx, ty))
    obst = [b for b in Judge(layout).all if b != own]
    for i in range(1, int(d / 0.05)):
        p = (x + (tx - x) * i * 0.05 / d, y + (ty - y) * i * 0.05 / d)
        if any(b[0] < p[0] < b[2] and b[1] < p[1] < b[3] for b in obst):
            return False
    return True


def velocity(p0, p1, dt):
    """Measured (v, w) from two consecutive (x, y, yaw) poses (what the sim env reports as robot state)."""
    dyaw = (p1[2] - p0[2] + math.pi) % (2 * math.pi) - math.pi
    c, s = math.cos(p0[2]), math.sin(p0[2])
    return ((p1[0] - p0[0]) * c + (p1[1] - p0[1]) * s) / dt, dyaw / dt


def forward_camera_rows(pos):
    """Rows of the 4x4 (row-vector convention, as Gf.Matrix4d) that mounts a USD camera at `pos` on the robot, looking
    along the robot's +x with +z up. USD cameras look down their own -z with +y up, so: x_cam = robot -y (right),
    y_cam = robot +z, z_cam = robot -x (back)."""
    return [[0.0, -1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [pos[0], pos[1], pos[2], 1.0]]
