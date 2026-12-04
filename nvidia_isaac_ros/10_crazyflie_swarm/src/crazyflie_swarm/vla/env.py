"""VLA task environment for the Crazyflie: "fly to the <colour> marker and hover" (numpy only).

Same interface as 09's env (reset / observe / info / step / status / privileged, dt, max_steps). The episode starts hovering
at START_Z (scripted takeoff); the VLA commands world-frame velocity + yaw rate; the governor always sits in between.
`MockCfEnv(body="kinematic")` is a first-order velocity-lag stand-in (fast); `body="controller"` closes the loop with the
REAL numpy `CascadedPID` + `Quadrotor` at 200 Hz (velocity setpoint -> accel -> attitude -> rates -> mixer), which is what the
Isaac sim runs - but the numpy rigid body is not Isaac PhysX. `isaac_env.IsaacCfEnv` uses the actual Isaac scene.
status(): None | "success" | "out_of_bounds" (hit a wall) | "no_fly_violation" | "crashed" | "landed".
"""
import numpy as np

from . import contract as C
from .render import render_topdown
from .safety import RectFence


class CfVlaEnv:
    dt = 1.0 / C.FPS
    max_steps = int(C.MAX_SECONDS * C.FPS)

    def __init__(self, fence=None, heldout_phrasing=False, hold_steps=5, battery0=1.0):
        self.fence = fence or RectFence()
        self.heldout, self.hold_steps, self.battery0 = heldout_phrasing, hold_steps, battery0
        self.markers, self.target, self.task, self.t, self._hold, self._status = {}, None, "", 0, 0, None

    # --- body hooks ---------------------------------------------------------------------------------------------------
    def _reset_body(self, rng): raise NotImplementedError
    def _advance(self, cmd): raise NotImplementedError         # cmd = governed [vx, vy, vz, yaw_rate]
    def _pose(self): raise NotImplementedError                  # (xyz, yaw)
    def _vel(self): raise NotImplementedError                   # world (vx, vy, vz)
    def _tilt(self): return 0.0
    def _battery(self): return max(0.0, self.battery0 - self.t * self.dt / C.FLIGHT_TIME_S)

    # --- scenario -----------------------------------------------------------------------------------------------------
    def reset(self, seed=None):
        rng = np.random.default_rng(seed)
        self.rng = rng
        self._reset_body(rng)
        p, _ = self._pose()
        f, pts = self.fence, []
        x0, x1, y0, y1 = f.bounds
        m = f.margin + 0.6
        tries = 0
        while len(pts) < len(C.COLOURS):
            tries += 1
            q = np.array([rng.uniform(x0 + m, x1 - m), rng.uniform(y0 + m, y1 - m)])
            if f.in_no_fly(q, f.clearance + 0.4) or np.linalg.norm(q - p[:2]) < 1.5 or any(np.linalg.norm(q - o) < 1.4 for o in pts):
                if tries > 2000:
                    raise RuntimeError("cannot place markers: room too small for the layout rules")
                continue
            pts.append(q)
        order = list(C.COLOURS)
        self.markers = {c: pts[i] for i, c in enumerate(order)}
        self.target = order[int(rng.integers(len(order)))]
        self.task = C.task_text(self.target, int(rng.integers(8)), self.heldout)
        self.t, self._hold, self._status = 0, 0, None
        return self.task

    def observe(self):
        p, yaw = self._pose()
        v = self._vel()
        f = self.fence
        boxes = [(a, b, c, d, (150, 150, 150)) for a, b, c, d in getattr(f, "no_fly", ())]
        img = render_topdown(C.IMG, f.bounds, [(self.markers[c], C.COLOURS[c], 0.25) for c in C.COLOURS], p[:2], yaw,
                             boxes=boxes, alt_frac=p[2] / f.max_alt)
        st = np.array([p[0], p[1], p[2], np.sin(yaw), np.cos(yaw), v[0], v[1], v[2], self._battery()], np.float32)
        return {"image": img, "state": st}

    def info(self):
        p, yaw = self._pose()
        return {"pos": np.asarray(p, float), "yaw": float(yaw), "tilt_deg": float(self._tilt()), "battery": float(self._battery())}

    def privileged(self):
        p, yaw = self._pose()
        return {"pos": np.asarray(p, float), "yaw": float(yaw), "target_xy": self.markers[self.target], "target": self.target,
                "fence": self.fence}

    def step(self, cmd):
        self._advance(np.asarray(cmd, float))
        self.t += 1
        p, _ = self._pose()
        v = np.asarray(self._vel())
        x0, x1, y0, y1 = self.fence.bounds
        if not (x0 <= p[0] <= x1 and y0 <= p[1] <= y1 and p[2] <= self.fence.max_alt + 0.5):
            self._status = "out_of_bounds"
        elif self.fence.in_no_fly(p, 0.0) and p[2] > 0.05:
            self._status = "no_fly_violation"
        elif self._tilt() > 80.0:
            self._status = "crashed"
        elif p[2] <= 0.05:
            self._status = "landed" if abs(v[2]) < 0.5 else "crashed"
        else:
            near = np.linalg.norm(p[:2] - self.markers[self.target]) < C.SUCCESS_RADIUS and abs(p[2] - C.TARGET_Z) < C.SUCCESS_ALT_TOL
            if near and np.linalg.norm(v) < C.SUCCESS_SPEED:
                self._hold += 1
                if self._hold >= self.hold_steps:
                    self._status = "success"
            else:
                self._hold = 0

    def status(self):
        return self._status


class MockCfEnv(CfVlaEnv):
    def __init__(self, body="kinematic", tau=0.3, noise=0.02, **kw):
        super().__init__(**kw)
        assert body in ("kinematic", "controller")
        self.body, self.tau, self.noise = body, tau, noise

    def _reset_body(self, rng):
        x0, x1, y0, y1 = self.fence.bounds
        self.yaw = float(rng.uniform(-np.pi, np.pi))
        self.yaw_sp = self.yaw
        start = np.array([rng.uniform(x0 + 1.0, x0 + 1.8), rng.uniform(y0 + 0.8, y1 - 0.8), C.START_Z])
        if self.body == "kinematic":
            self.p, self.v = start, np.zeros(3)
        else:
            from crazyflie_swarm.controller import CascadedPID
            from crazyflie_swarm.dynamics import Quadrotor, State, quat_from_euler
            self.ctrl, self.quad = CascadedPID(), Quadrotor(drag=1e-3)
            self.s = State(p=start.copy(), q=quat_from_euler(0.0, 0.0, self.yaw))

    def _advance(self, cmd):
        if self.body == "kinematic":
            h, n = self.dt / 5, 5
            for _ in range(n):
                self.v += (cmd[:3] - self.v) * (1 - np.exp(-h / self.tau)) + self.rng.normal(0, self.noise, 3) * np.sqrt(h)
                self.p = self.p + self.v * h
                self.yaw = float((self.yaw + cmd[3] * h + np.pi) % (2 * np.pi) - np.pi)
            if self.p[2] < 0:
                self.p[2], self.v[2] = 0.0, 0.0
        else:
            h, n = 0.005, int(round(self.dt / 0.005))
            for _ in range(n):
                self.yaw_sp += cmd[3] * h
                f, _, _ = self.ctrl.update(self.s.p, self.s.v, self.s.q, self.s.w, h, vel_sp=cmd[:3], yaw_sp=self.yaw_sp)
                self.s = self.quad.step(self.s, f, h)
            self.yaw = float((self.yaw_sp + np.pi) % (2 * np.pi) - np.pi)       # attitude tracks yaw_sp closely

    def _pose(self):
        return (self.p.copy() if self.body == "kinematic" else self.s.p.copy()), self.yaw

    def _vel(self):
        return tuple(self.v if self.body == "kinematic" else self.s.v)

    def _tilt(self):
        if self.body == "kinematic":
            return 0.0
        from crazyflie_swarm.dynamics import quat_to_rot
        return float(np.degrees(np.arccos(np.clip(quat_to_rot(self.s.q)[2, 2], -1, 1))))
