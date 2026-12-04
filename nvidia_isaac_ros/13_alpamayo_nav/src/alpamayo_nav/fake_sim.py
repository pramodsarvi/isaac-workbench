"""CPU stand-in for the Isaac Sim scene (tests and dry runs): an open 10 x 8 m arena with three coloured pillars, a
unicycle robot with first-order velocity lag, and a crude egocentric renderer. Every obstacle is drawn, so a camera-only
policy can see everything that can stop it. NOT evidence about Isaac Sim or a real robot.

  env.reset(layout); env.observe() -> {"image", "state", "pose"}; env.step(v, w); env.status()
  status: running | success | wrong_box | collision | timeout
"""
import math

import numpy as np

from alpamayo_nav import contract as C

DT = 1.0 / C.FPS
LAG = 0.6
HFOV = math.radians(90.0)
HALF_X, HALF_Y = 5.0, 4.0          # arena half extents (m)
BOX, BOX_H, CAM_H, CAM_X = 0.5, 1.0, 0.45, 0.3
ROBOT_R, SUCCESS_R = 0.4, 1.0
RGB = {c: tuple(int(255 * v) for v in rgb) for c, rgb in C.COLOURS.items()}


def sample_layout(seed):
    """Seeded layout: pillars >= 2.5 m apart and from the start, start heading random. Seeds >= EVAL_SEED_MIN = eval."""
    rng = np.random.default_rng([3, int(seed)])
    while True:
        pts = [(rng.uniform(-HALF_X + 1, HALF_X - 1), rng.uniform(-HALF_Y + 1, HALF_Y - 1)) for _ in range(4)]
        if all(math.dist(a, b) >= 2.5 for i, a in enumerate(pts) for b in pts[i + 1:]):
            break
    boxes = dict(zip(sorted(C.COLOURS), pts[1:]))
    colour = sorted(C.COLOURS)[int(rng.integers(3))]
    return {"start": (pts[0][0], pts[0][1], float(rng.uniform(-math.pi, math.pi))), "boxes": boxes, "colour": colour,
            "template": int(rng.integers(len(C.TEMPLATES)))}


def render(layout, pose, size=C.IMG):
    img = np.empty((size, size, 3), np.uint8)
    img[: size // 2] = (170, 190, 220)
    img[size // 2:] = (110, 100, 90)
    x, y, yaw = pose
    f = (size / 2) / math.tan(HFOV / 2)
    seen = []
    for c, (bx, by) in layout["boxes"].items():
        dx, dy = bx - x, by - y
        fwd = dx * math.cos(yaw) + dy * math.sin(yaw) - CAM_X
        left = -dx * math.sin(yaw) + dy * math.cos(yaw)
        if fwd > 0.1:
            seen.append((fwd, left, c))
    for fwd, left, c in sorted(seen, reverse=True):              # far first, near drawn on top
        cx, hw = size / 2 - f * left / fwd, f * (BOX / 2) / fwd
        top, bot = size / 2 - f * (BOX_H - CAM_H) / fwd, size / 2 + f * CAM_H / fwd
        x0, x1, y0, y1 = int(max(cx - hw, 0)), int(min(cx + hw, size)), int(max(top, 0)), int(min(bot, size))
        if x1 > x0 and y1 > y0:
            img[y0:y1, x0:x1] = RGB[c]
    return img


def judge(layout, xy):
    x, y = xy
    if abs(x) > HALF_X - ROBOT_R or abs(y) > HALF_Y - ROBOT_R:
        return "collision"
    for c, p in layout["boxes"].items():
        d = math.dist(xy, p)
        if d < ROBOT_R + BOX / 2:
            return "collision"
        if d < SUCCESS_R:
            return "success" if c == layout["colour"] else "wrong_box"
    return "running"


class FakeNavSim:
    def reset(self, layout):
        self.layout, self.pose, self.v, self.w, self.t, self._status = layout, tuple(layout["start"]), 0.0, 0.0, 0, "running"

    def observe(self):
        return {"image": render(self.layout, self.pose), "state": np.array([self.v, self.w], np.float32), "pose": self.pose}

    def step(self, v, w):
        v, w = C.clip_action((v, w))
        self.v += LAG * (v - self.v)
        self.w += LAG * (w - self.w)
        x, y, yaw = self.pose
        yaw += self.w * DT
        self.pose = (x + math.cos(yaw) * self.v * DT, y + math.sin(yaw) * self.v * DT, yaw)
        self.t += 1
        if self._status == "running":
            self._status = judge(self.layout, self.pose[:2])
            if self._status == "running" and self.t >= int(C.MAX_SECONDS * C.FPS):
                self._status = "timeout"

    def status(self):
        return self._status


def run_episode(env, layout, act):
    """act(obs) -> (v, w) until the episode ends. Returns {"status", "steps"}."""
    env.reset(layout)
    while env.status() == "running":
        env.step(*act(env.observe()))
    return {"status": env.status(), "steps": env.t}
