"""Scripted expert: turn toward the named marker, walk to it, stop. Uses privileged marker positions (the VLA only sees the
image + state + text). It is also the baseline in evaluate_vla.py. Output is a RAW command; the governor still runs."""
import numpy as np

from . import contract as C


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class ExpertActor:
    def __init__(self, noise=0.03, seed=0):
        self.noise, self.rng = noise, np.random.default_rng(seed)

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed + 12345)

    def act(self, obs, task, env):
        pr = env.privileged()
        d = pr["target_xy"] - pr["pos"]
        dist = float(np.hypot(*d))
        if dist < 0.25:
            return np.zeros(3)
        err = wrap(np.arctan2(d[1], d[0]) - pr["yaw"])
        wz = np.clip(1.8 * err, -0.7, 0.7)
        vx = C.VLA_LIMITS["vx"][1] * 0.9 * np.clip((dist - 0.2) / 1.0, 0.0, 1.0) * np.clip(np.cos(err), 0.0, 1.0) ** 3
        a = np.array([vx, 0.0, wz]) + self.rng.normal(0, self.noise, 3) * (np.abs([vx, 0.0, wz]) > 1e-6)
        return a
