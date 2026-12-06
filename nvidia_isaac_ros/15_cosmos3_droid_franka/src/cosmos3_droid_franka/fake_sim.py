"""CPU stand-in for the Isaac Sim scene (tests and dry runs): Panda on a table with three coloured cubes, position-controlled
joints, a first-order gripper and a kinematic grasp (cube attaches when the closed gripper is on it). Cameras are crude: the
exterior_1 view is a top-down map of the table, the others are flat. NOT evidence about Isaac Sim, contact physics or hardware.

  env.reset(layout); env.observe() -> {"images": {cam: HxWx3}, "state": float[8]}; env.step(action8); env.status()
  status: running | success | wrong_cube | timeout
"""
import math

import numpy as np

from cosmos3_droid_franka import contract as C
from cosmos3_droid_franka import panda

CUBE, LIFT_OK, GRASP_XY, GRASP_Z = 0.05, 0.12, 0.03, 0.06
X_RANGE, Y_RANGE = (0.35, 0.65), (-0.3, 0.3)
MAX_STEPS = 20 * C.FPS
RGB = {c: tuple(int(255 * v) for v in rgb) for c, rgb in C.COLOURS.items()}


def sample_layout(seed):
    rng = np.random.default_rng([5, int(seed)])
    while True:
        pts = [(rng.uniform(*X_RANGE), rng.uniform(*Y_RANGE)) for _ in range(3)]
        if all(math.dist(a, b) >= 0.12 for i, a in enumerate(pts) for b in pts[i + 1:]):
            break
    return {"cubes": dict(zip(sorted(C.COLOURS), pts)), "colour": sorted(C.COLOURS)[int(rng.integers(3))],
            "template": int(rng.integers(len(C.TEMPLATES)))}


def to_pixel(x, y):
    """Table (x forward, y left) -> top-down pixel (row, col) in the exterior_1 view."""
    return int((X_RANGE[1] + .1 - x) / (X_RANGE[1] - X_RANGE[0] + .2) * C.H), int((Y_RANGE[1] + .1 - y) / (Y_RANGE[1] - Y_RANGE[0] + .2) * C.W)


def from_pixel(r, c):
    return X_RANGE[1] + .1 - r / C.H * (X_RANGE[1] - X_RANGE[0] + .2), Y_RANGE[1] + .1 - c / C.W * (Y_RANGE[1] - Y_RANGE[0] + .2)


class FakeFranka:
    def reset(self, layout):
        self.layout, self.q, self.g, self.t, self.held = layout, C.HOME.copy(), 0.0, 0, None
        self.cubes = {c: np.array([x, y, CUBE / 2]) for c, (x, y) in layout["cubes"].items()}
        self.wrong = False
        return self

    def set_target(self, colour, template=0):
        """Next sub-task in a multi-step task: new target colour, fresh timer and flags (cubes stay where they are)."""
        self.layout = {**self.layout, "colour": colour, "template": template}
        self.t, self.wrong = 0, False

    def deliver(self):
        """HARNESS SHORTCUT (not a policy skill): drop the held cube in a bin off the table, open the gripper, go home."""
        if self.held is not None:
            del self.cubes[self.held]
        self.held, self.g, self.q = None, 0.0, C.HOME.copy()

    def release(self):
        """Failed attempt: drop the held cube on the table where it is (it is NOT removed), open the gripper, go home."""
        if self.held is not None:
            p = self.cubes[self.held]
            self.cubes[self.held] = np.array([p[0], p[1], CUBE / 2])
        self.held, self.g, self.q = None, 0.0, C.HOME.copy()

    def tcp(self):
        return panda.fk(self.q)[:3, 3]

    def observe(self):
        top = np.full((C.H, C.W, 3), (150, 120, 90), np.uint8)
        for c, p in self.cubes.items():
            r, col = to_pixel(p[0], p[1])
            top[max(r - 18, 0):r + 18, max(col - 18, 0):col + 18] = RGB[c]
        r, col = to_pixel(*self.tcp()[:2])
        top[max(r - 6, 0):r + 6, max(col - 6, 0):col + 6] = (20, 20, 20)
        flat = lambda v: np.full((C.H, C.W, 3), v, np.uint8)
        return {"images": {"wrist_left": flat(90), "exterior_1_left": top, "exterior_2_left": flat(120)},
                "state": np.append(self.q, self.g).astype(np.float32)}

    def step(self, action):
        a = np.asarray(action, np.float64)
        self.q = np.clip(a[:7], C.Q_LO, C.Q_HI)                      # ideal position control
        self.g += np.clip(a[7] - self.g, -.5, .5)
        tcp = self.tcp()
        if self.held is None and self.g > 0.7:
            for c, p in self.cubes.items():
                if np.linalg.norm(tcp[:2] - p[:2]) < GRASP_XY and tcp[2] < GRASP_Z:
                    self.held, self.wrong = c, self.wrong or c != self.layout["colour"]
        if self.held is not None:
            if self.g < 0.3:
                self.held = None
            else:
                self.cubes[self.held] = tcp.copy()
        self.t += 1

    def status(self):
        if self.held is not None and self.cubes[self.held][2] > LIFT_OK:
            return "wrong_cube" if self.wrong else "success"
        return "timeout" if self.t >= MAX_STEPS else "running"
