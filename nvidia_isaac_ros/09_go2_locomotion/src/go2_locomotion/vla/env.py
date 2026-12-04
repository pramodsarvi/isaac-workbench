"""VLA task environment for the Go2: "walk to the <colour> marker". Scenario, observation, success logic and the
`MockGo2Env` kinematic body live here (numpy only). `isaac_env.IsaacGo2Env` plugs the real RL policy + Isaac Lab body into
the same interface.

Env interface used by runner / collection / evaluation (both classes):
  reset(seed) -> task str      observe() -> {"image": uint8[IMG,IMG,3], "state": float32[7]}
  info() -> dict for the governor (pos, yaw, tilt_deg, fallen)       step(cmd[3])   dt (s per step)
  status() -> None | "success" | "wrong_marker" | "fallen" | "out_of_arena"       privileged() -> dict for the expert
MockGo2Env is NOT a physics simulation: first-order velocity tracking (tau 0.25 s) + noise, standing in for the RL
policy. It checks the plumbing and the safety layer, not walking.
"""
import numpy as np

from . import contract as C
from .render import render_topdown


class Go2VlaEnv:
    dt = 1.0 / C.FPS
    max_steps = int(C.MAX_SECONDS * C.FPS)

    def __init__(self, heldout_phrasing=False, hold_steps=3):
        self.heldout, self.hold_steps = heldout_phrasing, hold_steps
        self.markers, self.target, self.task, self.t, self._hold, self._status = {}, None, "", 0, 0, None

    # --- body hooks (subclasses) --------------------------------------------------------------------------------------
    def _reset_body(self, rng):          # place the robot; must be called before markers are drawn
        raise NotImplementedError

    def _advance(self, cmd):             # run the low-level loop for one VLA step with body-frame command `cmd`
        raise NotImplementedError

    def _pose(self):                     # (xy in arena frame, yaw)
        raise NotImplementedError

    def _vel(self):                      # body-frame (vx, vy, wz)
        raise NotImplementedError

    def _tilt(self):
        return 0.0

    def _fallen(self):
        return False

    # --- scenario -----------------------------------------------------------------------------------------------------
    def reset(self, seed=None):
        rng = np.random.default_rng(seed)
        self.rng = rng
        self._reset_body(rng)
        p, _ = self._pose()
        pts = []
        while len(pts) < len(C.COLOURS):          # markers: inside the arena, apart from each other and from the start
            q = rng.uniform(-C.ARENA_HALF + 0.9, C.ARENA_HALF - 0.9, 2)
            if np.linalg.norm(q - p) > 1.5 and all(np.linalg.norm(q - o) > 1.5 for o in pts):
                pts.append(q)
        order = list(C.COLOURS)
        self.markers = {c: pts[i] for i, c in enumerate(order)}
        self.target = order[int(rng.integers(len(order)))]
        self.task = C.task_text(self.target, int(rng.integers(8)), self.heldout)
        self.t, self._hold, self._status = 0, 0, None
        return self.task

    def observe(self):
        p, yaw = self._pose()
        vx, vy, wz = self._vel()
        img = render_topdown(C.IMG, (-C.ARENA_HALF, C.ARENA_HALF, -C.ARENA_HALF, C.ARENA_HALF),
                             [(self.markers[c], C.COLOURS[c], 0.35) for c in C.COLOURS], p, yaw)
        st = np.array([p[0], p[1], np.sin(yaw), np.cos(yaw), vx, vy, wz], np.float32)
        return {"image": img, "state": st}

    def info(self):
        p, yaw = self._pose()
        return {"pos": np.asarray(p, float), "yaw": float(yaw), "tilt_deg": float(self._tilt()), "fallen": bool(self._fallen())}

    def privileged(self):
        p, yaw = self._pose()
        return {"pos": np.asarray(p, float), "yaw": float(yaw), "target_xy": self.markers[self.target], "target": self.target}

    def step(self, cmd):
        self._advance(np.asarray(cmd, float))
        self.t += 1
        p, _ = self._pose()
        vx, vy, wz = self._vel()
        speed = float(np.hypot(vx, vy))
        if self._fallen() or self._tilt() > 60.0:
            self._status = "fallen"
        elif np.max(np.abs(p)) > C.ARENA_HALF:
            self._status = "out_of_arena"
        else:
            slow = speed < C.SUCCESS_SPEED and abs(wz) < 0.4
            near = {c: np.linalg.norm(p - m) < C.SUCCESS_RADIUS for c, m in self.markers.items()}
            if slow and near[self.target]:
                self._hold += 1
                if self._hold >= self.hold_steps:
                    self._status = "success"
            elif slow and any(v for c, v in near.items() if c != self.target):
                self._status = "wrong_marker"
            else:
                self._hold = 0

    def status(self):
        return self._status


class MockGo2Env(Go2VlaEnv):
    """Kinematic stand-in for 'RL policy + Go2': body velocity follows the command with a first-order lag and noise."""
    def __init__(self, tau=0.25, noise=0.02, sub=5, fall_after=None, **kw):
        super().__init__(**kw)
        self.tau, self.noise, self.sub, self.fall_after = tau, noise, sub, fall_after
        self.p, self.yaw, self.v = np.zeros(2), 0.0, np.zeros(3)

    def _reset_body(self, rng):
        self.p = rng.uniform(-0.5, 0.5, 2)
        self.yaw = float(rng.uniform(-np.pi, np.pi))
        self.v = np.zeros(3)

    def _advance(self, cmd):
        h = self.dt / self.sub
        for _ in range(self.sub):
            self.v += (cmd - self.v) * (1 - np.exp(-h / self.tau)) + self.rng.normal(0, self.noise, 3) * np.sqrt(h)
            c, s = np.cos(self.yaw), np.sin(self.yaw)
            self.p = self.p + np.array([c * self.v[0] - s * self.v[1], s * self.v[0] + c * self.v[1]]) * h
            self.yaw = float((self.yaw + self.v[2] * h + np.pi) % (2 * np.pi) - np.pi)

    def _pose(self):
        return self.p.copy(), self.yaw

    def _vel(self):
        return tuple(self.v)

    def _fallen(self):
        return self.fall_after is not None and self.t >= self.fall_after
