"""Task "go to the {colour} box" for the Nova Carter: layout sampling, success/failure judging, expert planning.
Pure numpy (CPU-tested). The Isaac Sim side (sim_env.py) builds exactly this layout and asks `Judge` for the outcome,
so the fake simulator used by the tests and the real one agree on what success means.

World: a bounded 10 x 8 m arena on a flat floor with three fixed crates (their positions jitter with `world`, the arena
seed) and three coloured pillars (red/green/blue, 0.5 m square, 1.0 m tall, so the 0.45 m-high camera sees them over the
crates' tops only when it is close). The instruction names one pillar.
  success    robot centre within SUCCESS_R of the named pillar's centre
  wrong_box  robot centre within SUCCESS_R of another pillar first
  collision  robot disc (ROBOT_R) overlaps a wall, crate or pillar
  timeout    contract.MAX_SECONDS passed
The arena is built by us (sim_env.py), not taken from the warehouse asset: the warehouse geometry is not known on the Mac
and an invisible shelf would make the analytic judge wrong. Moving the task into the warehouse is a next step.
"""
import math
import random

import numpy as np

from nova_carter import contract as C
from nova_carter import planner

ARENA = (-5.0, -4.0, 5.0, 4.0)       # inner floor area (x0, y0, x1, y1), metres, world frame
WALL_T = 0.2
BOX_SIZE, BOX_H = 0.5, 1.0
CRATE_H = 0.6
ROBOT_R = 0.40                       # Nova Carter footprint is ~0.7 x 0.5 m: a 0.4 m disc is a conservative stand-in
SUCCESS_R = 1.0
INFLATE = 0.55                       # planning margin (robot radius + 0.15 m slack)
ZONE_R = SUCCESS_R + 0.1             # the expert keeps this far from every pillar it is NOT going to
BOUNDS = (ARENA[0] - 0.1, ARENA[1] - 0.1, ARENA[2] + 0.1, ARENA[3] + 0.1)
CAM_POS = (0.30, 0.0, 0.45)          # camera mount in the robot frame (x forward)
CAM_H = CAM_POS[2]
# (centre xy, size xy, jitter): nominal crate layout; `world` seeds the jitter
CRATES = [((-1.8, 1.2), (1.0, 0.8), 0.5), ((1.5, -1.0), (0.8, 1.0), 0.5), ((3.0, 2.2), (0.9, 0.9), 0.4)]


def static_aabbs(world=0):
    """Four boundary walls + the crates for arena seed `world`, as (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = ARENA
    out = [(x0 - WALL_T, y0 - WALL_T, x1 + WALL_T, y0), (x0 - WALL_T, y1, x1 + WALL_T, y1 + WALL_T),
           (x0 - WALL_T, y0, x0, y1), (x1, y0, x1 + WALL_T, y1)]
    rng = random.Random(world)
    for (cx, cy), (sx, sy), j in CRATES:
        cx, cy = cx + rng.uniform(-j, j), cy + rng.uniform(-j, j)
        out.append((cx - sx / 2, cy - sy / 2, cx + sx / 2, cy + sy / 2))
    return out


def crate_aabbs(world=0):
    return static_aabbs(world)[4:]


def box_aabb(xy):
    h = BOX_SIZE / 2
    return (xy[0] - h, xy[1] - h, xy[0] + h, xy[1] + h)


def dist_to_aabb(p, b):
    dx = max(b[0] - p[0], 0.0, p[0] - b[2])
    dy = max(b[1] - p[1], 0.0, p[1] - b[3])
    return math.hypot(dx, dy)


def plan(layout, start_xy, colour=None):
    """Waypoints from start_xy to the named pillar (or None): the target is an obstacle too (stop at <= SUCCESS_R - 0.1 from
    its centre), every other pillar is a no-go disc of radius ZONE_R."""
    colour = colour or layout["colour"]
    tgt = layout["boxes"][colour]
    aabbs = static_aabbs(layout["world"]) + [box_aabb(tgt)]
    discs = [(xy[0], xy[1], ZONE_R) for c, xy in layout["boxes"].items() if c != colour]
    return planner.find_path(planner.Grid(BOUNDS, aabbs, discs, INFLATE), start_xy, tgt, SUCCESS_R - 0.1)


def sample_layout(rng, world=0):
    """-> {"world", "start": (x, y, yaw), "boxes": {colour: (x, y)}, "colour": target, "template": int}.
    Rejection-sampled until the scripted expert has a path to every pillar, so any colour is a valid instruction."""
    static = static_aabbs(world)
    x0, y0, x1, y1 = ARENA

    def free(p, margin):
        return all(dist_to_aabb(p, b) > margin for b in static)

    def draw(margin):
        for _ in range(500):
            p = (float(rng.uniform(x0, x1)), float(rng.uniform(y0, y1)))
            if free(p, margin):
                return p
        raise RuntimeError("no free spot found (arena too crowded?)")

    while True:
        start = draw(ROBOT_R + 0.3)
        boxes = {}
        for c in sorted(C.COLOURS):
            for _ in range(200):
                p = draw(BOX_SIZE / 2 + 0.9)
                if all(math.dist(p, q) > 2.6 for q in boxes.values()) and math.dist(p, start) > 2.0:
                    boxes[c] = p
                    break
        if len(boxes) < len(C.COLOURS):
            continue
        layout = {"world": int(world), "start": (start[0], start[1], float(rng.uniform(-math.pi, math.pi))),
                  "boxes": boxes, "colour": "", "template": int(rng.integers(len(C.TRAIN_TEMPLATES)))}
        if all(plan(layout, start, c) is not None for c in sorted(boxes)):
            layout["colour"] = sorted(boxes)[int(rng.integers(len(boxes)))]
            return layout


class Judge:
    """running / success / wrong_box / collision for a robot at xy (analytic, from the true layout); cached geometry."""

    def __init__(self, layout):
        self.layout = layout
        self.static = static_aabbs(layout["world"])
        self.all = self.static + [box_aabb(p) for p in layout["boxes"].values()]

    def __call__(self, xy):
        if any(dist_to_aabb(xy, b) < ROBOT_R for b in self.all):
            return "collision"
        for c, p in self.layout["boxes"].items():
            if math.dist(xy, p) < SUCCESS_R:
                return "success" if c == self.layout["colour"] else "wrong_box"
        return "running"


def judge(layout, xy):
    return Judge(layout)(xy)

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
