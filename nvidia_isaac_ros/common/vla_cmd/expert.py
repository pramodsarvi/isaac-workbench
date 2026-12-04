"""Scenarios and the scripted command generator (the 'expert' that produces VLA training labels).

The expert sees privileged truth (robot pose, ball positions) and outputs a physical (vx, vy, yaw) command. The VLA
only sees the camera + state + instruction, so it must learn to read the ball from pixels. Pure numpy.
"""
from dataclasses import dataclass, field
import numpy as np
from . import language as L
from .spec import CMD_HZ

EP_SECONDS = {"stop": 4.0, "forward": 6.0, "backward": 6.0, "strafe_left": 6.0, "strafe_right": 6.0,
              "turn_left": 6.0, "turn_right": 6.0, "go_to": 20.0}


@dataclass
class Scenario:
    seed: int
    intent: L.Intent
    instruction: str
    start_yaw: float
    balls: dict = field(default_factory=dict)   # colour -> (x, y) world, start pose at origin, yaw start_yaw

    @property
    def seconds(self):
        return EP_SECONDS[self.intent.kind]

    @property
    def steps(self):
        return int(self.seconds * CMD_HZ)


def sample_scenario(seed, spec, split="train", kind=None, text=None):
    """Deterministic in `seed`. Balls: one per colour; the target sits within the camera FOV so it is visible at the start."""
    rng = np.random.default_rng(seed)
    if text is not None:                       # user-typed instruction (drive mode); unparseable -> ValueError
        intent = L.parse(text)
        if intent is None or (intent.kind.startswith("strafe") and not spec.holonomic):
            raise ValueError(f"cannot follow {text!r} on {spec.name}")
    else:
        intent = L.sample_intent(rng, spec.holonomic, kind)
        text = L.render(intent, split, rng)
    yaw0 = float(rng.uniform(-np.pi, np.pi))
    balls = {}
    half = np.radians(spec.cam_fov_deg / 2 - 15)
    for i, c in enumerate(L.COLOURS):
        for _ in range(100):
            r = float(rng.uniform(1.0, 2.5))
            bearing = float(rng.uniform(-half, half)) if c == intent.colour else float(rng.uniform(-np.pi, np.pi))
            p = np.array([r * np.cos(yaw0 + bearing), r * np.sin(yaw0 + bearing)])
            if all(np.linalg.norm(p - np.array(q)) > 0.5 for q in balls.values()):
                break
        balls[c] = (float(p[0]), float(p[1]))
    return Scenario(seed, intent, text, yaw0, balls)


def world_to_body(pose, p):
    x, y, th = pose
    dx, dy = p[0] - x, p[1] - y
    c, s = np.cos(th), np.sin(th)
    return np.array([c * dx + s * dy, -s * dx + c * dy])


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def command(spec, intent, pose, balls):
    """Physical command (vx, vy, yaw) for the intent at the current pose."""
    k, v = intent.kind, intent.speed
    if k == "stop":
        return np.zeros(3)
    if k == "forward":
        return spec.clip_cmd([v * spec.vx_fwd, 0, 0])
    if k == "backward":
        return spec.clip_cmd([-v * spec.vx_back, 0, 0])
    if k == "strafe_left":
        return spec.clip_cmd([0, v * spec.vy, 0])
    if k == "strafe_right":
        return spec.clip_cmd([0, -v * spec.vy, 0])
    if k == "turn_left":
        return spec.clip_cmd([0, 0, v * spec.yaw])
    if k == "turn_right":
        return spec.clip_cmd([0, 0, -v * spec.yaw])
    # go_to: turn toward the ball first if far off-axis, then walk and steer; stop inside the stop radius
    b = world_to_body(pose, balls[intent.colour])
    dist, bearing = float(np.hypot(*b)), float(np.arctan2(b[1], b[0]))
    if dist < spec.goal_radius * 0.7:
        return np.zeros(3)
    yaw = np.clip(2.0 * bearing, -spec.yaw, spec.yaw)
    align = max(0.0, 1.0 - abs(bearing) / 0.6)             # 1 aligned, 0 beyond ~35 deg: turn in place
    vx = spec.vx_fwd * 0.8 * align * min(1.0, dist / 0.8)
    return spec.clip_cmd([vx, 0, yaw])


class Expert:
    """Expert with optional executed-command noise (DART style): labels stay clean, execution is perturbed so the
    dataset contains recovery states."""

    def __init__(self, spec, scenario, noise=0.0, seed=0):
        self.spec, self.sc, self.noise = spec, scenario, noise
        self.rng, self.z = np.random.default_rng(seed + 7919), np.zeros(3)

    def act(self, pose):
        """-> (label normalised cmd, executed normalised cmd)."""
        lab = self.spec.normalise(command(self.spec, self.sc.intent, pose, self.sc.balls))
        self.z = 0.8 * self.z + 0.2 * self.rng.normal(0, self.noise, 3) if self.noise else self.z
        ex = np.clip(lab + self.z, -1, 1)
        if not self.spec.holonomic:
            ex[1] = 0.0
        return lab, ex
