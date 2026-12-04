"""CPU stand-in for the Isaac Sim environment (same interface as sim_env.NavSim), used by the tests and for dry runs.

Kinematics follow nav_env.NavEnv.step (first-order wheel lag 0.6 per 0.1 s, unicycle); success/collision come from
task.Judge, the same judge the Isaac side uses. The camera is a crude egocentric billboard renderer: enough that an
image-based fake policy can find a coloured box, nowhere near photorealistic. NOT evidence about the real simulator.
"""
import math

import numpy as np

from jetbot_nav import contract as C
from jetbot_nav import task as T

DT = 1.0 / C.FPS
LAG = 0.6
HFOV = T.HFOV
BOX_RGB = {c: tuple(int(255 * v) for v in rgb) for c, rgb in C.COLOURS.items()}


def render(layout, pose, size=C.IMG):
    """Egocentric view: sky, floor, then boxes as coloured rectangles (nearest drawn last), walls ignored."""
    img = np.empty((size, size, 3), np.uint8)
    img[: size // 2] = (170, 190, 220)
    img[size // 2:] = (110, 100, 90)
    x, y, yaw = pose
    f = (size / 2) / math.tan(HFOV / 2)                       # focal length in pixels
    seen = []
    for c, (bx, by) in layout["boxes"].items():
        dx, dy = bx - x, by - y
        fwd = dx * math.cos(yaw) + dy * math.sin(yaw)
        left = -dx * math.sin(yaw) + dy * math.cos(yaw)
        if fwd > 0.1:
            seen.append((fwd, left, c))
    for fwd, left, c in sorted(seen, reverse=True):
        cx = size / 2 - f * left / fwd
        half_w = f * (T.BOX_SIZE / 2) / fwd
        top = size / 2 - f * (T.BOX_H - 0.1) / fwd
        bot = size / 2 + f * 0.1 / fwd
        x0, x1 = int(max(cx - half_w, 0)), int(min(cx + half_w, size))
        y0, y1 = int(max(top, 0)), int(min(bot, size))
        if x1 > x0 and y1 > y0:
            img[y0:y1, x0:x1] = BOX_RGB[c]
    return img


class FakeNavSim:
    def __init__(self, noise=0.0, seed=0):
        self.noise, self.rng = noise, np.random.default_rng(seed)
        self.layout = None

    def reset(self, layout):
        self.layout = layout
        self.judge = T.Judge(layout)
        self.pose = tuple(layout["start"])
        self.v = self.w = 0.0
        self.t = 0
        self._status = "running"

    def observe(self):
        lidar = T.lidar_ranges(self.layout, self.pose, self.rng, self.noise, aabbs=self.judge.all)
        return {"image": render(self.layout, self.pose), "state": C.pack_state(lidar, self.v, self.w),
                "pose": self.pose, "lidar_m": lidar}

    def step(self, v, w):
        v, w = C.clip_action((v, w))
        self.v += LAG * (v - self.v)
        self.w += LAG * (w - self.w)
        x, y, yaw = self.pose
        yaw += self.w * DT
        self.pose = (x + math.cos(yaw) * self.v * DT, y + math.sin(yaw) * self.v * DT, yaw)
        self.t += 1
        if self._status == "running":
            self._status = self.judge(self.pose[:2])
            if self._status == "running" and self.t >= int(C.MAX_SECONDS * C.FPS):
                self._status = "timeout"

    def status(self):
        return self._status
