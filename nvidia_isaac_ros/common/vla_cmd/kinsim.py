"""CPU mock environment: a kinematic body whose velocity follows the command through a first-order lag (like the RL
policy tracking a command), with an egocentric toy camera. It lets the whole pipeline (collect, convert, serve, evaluate)
run without Isaac Sim. It says NOTHING about real walking or real camera difficulty."""
import numpy as np
from .spec import CMD_HZ, IMG

COLOUR_RGB = {"red": (220, 40, 40), "green": (40, 200, 60), "blue": (50, 80, 230)}


class KinSim:
    def __init__(self, spec, tau=0.3, render=True, fall_prob=0.0, seed=0):
        self.spec, self.tau, self.do_render, self.fall_prob = spec, tau, render, fall_prob
        self.rng = np.random.default_rng(seed)

    def reset(self, scenario):
        self.sc = scenario
        self.pose = np.array([0.0, 0.0, scenario.start_yaw])
        self.v = np.zeros(3)          # body-frame (vx, vy, yaw rate), achieved
        self.last = np.zeros(3)
        self.fell = False
        self.t = 0
        self.rng = np.random.default_rng(scenario.seed + 1)

    def step(self, cmd_norm):
        """Apply one command period (1/CMD_HZ s) of a normalised command; returns nothing, read pose()/fell."""
        self.last = np.asarray(cmd_norm, dtype=np.float64)
        tgt = self.spec.denormalise(cmd_norm)
        if not self.spec.holonomic:
            tgt[1] = 0.0
        dt, sub = 1.0 / CMD_HZ, 10
        for _ in range(sub):
            h = dt / sub
            self.v += (tgt - self.v) * (h / self.tau)
            c, s = np.cos(self.pose[2]), np.sin(self.pose[2])
            self.pose += h * np.array([c * self.v[0] - s * self.v[1], s * self.v[0] + c * self.v[1], self.v[2]])
        if self.fall_prob and self.rng.random() < self.fall_prob:
            self.fell = True
        self.t += 1

    def get_pose(self):
        return self.pose.copy()

    def state(self):
        up = 0.0 if self.fell else 1.0
        return np.concatenate([[self.v[0], self.v[1], 0.0], [0.0, 0.0, self.v[2]], [0.0, 0.0, -up], self.last]).astype(np.float32)

    def image(self):
        """Ground grey, sky light, balls as discs at their bearing (disc size ~ 1/distance). Ball identity = colour."""
        n = IMG
        img = np.zeros((n, n, 3), np.uint8)
        img[: n // 2] = (170, 200, 230)
        img[n // 2:] = (110, 110, 110)
        if not self.do_render:
            return img
        from .expert import world_to_body
        half = np.radians(self.spec.cam_fov_deg / 2)
        for c, p in self.sc.balls.items():
            b = world_to_body(self.pose, p)
            if b[0] < 0.1:
                continue
            bearing = np.arctan2(b[1], b[0])
            if abs(bearing) > half:
                continue
            u = int(n / 2 - np.tan(bearing) / np.tan(half) * n / 2)
            r = int(np.clip(10 / np.hypot(*b) * 2, 2, 40))
            v = int(n / 2 + r)
            yy, xx = np.ogrid[:n, :n]
            img[(yy - v) ** 2 + (xx - u) ** 2 <= r * r] = COLOUR_RGB[c]
        return img

    def observe(self):
        return {"image": self.image(), "state": self.state()}
