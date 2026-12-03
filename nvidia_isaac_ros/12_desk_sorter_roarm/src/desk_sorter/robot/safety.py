"""Safety layer that wraps ANY backend: every motion goes through SafeRobot.send_joints().

Checks before a target is sent (a violating target is rejected, never clipped and sent):
  * e-stop latched                     -> EStopError until reset_estop()
  * joint limits                       (config/cell.yaml safety.joint_min/max, within 02's URDF limits)
  * jump size                          (one command may not move any joint more than max_jump rad from the current q)
  * workspace box                      (TCP and elbow inside safety.workspace_min/max, robot base frame, metres)
  * table collision                    (jaw tips and points along the forearm >= table_z + table_margin, via 02 FK)
Speed is clamped to safety.max_speed (rad/s) and the clamp is counted, not an error.
Watchdog: while armed (`with robot.armed():`), if nobody calls kick() for watchdog_s, or reading the joints fails,
the robot is e-stopped from the watchdog thread. E-stop latches.
"""
import contextlib
import threading
import time

import numpy as np

from desk_sorter import paths  # noqa: F401
from desk_sorter.robot.base import EStopError, RobotBackend, RobotError
from roarm import kinematics as K


class SafetyViolation(RobotError):
    pass


DEFAULTS = {
    "joint_min": [float(v) for v in K.LOWER],
    "joint_max": [float(v) for v in K.UPPER],
    "max_speed": 2.5,
    "max_jump": 1.2,
    "workspace_min": [-0.35, -0.40, 0.0],
    "workspace_max": [0.42, 0.40, 0.66],
    "table_z": 0.0,
    "table_margin": 0.002,
    "watchdog_s": 1.0,
}


def arm_points(q):
    """Points that must stay above the table: jaw tips, 4 points along the forearm, the elbow. (N,3)"""
    f = K.fk(np.asarray(q, float))
    tip, elbow = f["hand_tcp"][:3, 3], f["link3"][:3, 3]
    seg = [elbow + s * (tip - elbow) for s in (0.25, 0.5, 0.75)]
    return np.array([tip, *seg, elbow])


class SafeRobot(RobotBackend):
    def __init__(self, inner, limits=None):
        super().__init__()
        self.inner = inner
        self.name = f"safe({inner.name})"
        cfg = dict(DEFAULTS)
        cfg.update(limits or {})
        self.cfg = cfg
        self.jmin = np.maximum(np.asarray(cfg["joint_min"], float), K.LOWER)
        self.jmax = np.minimum(np.asarray(cfg["joint_max"], float), K.UPPER)
        self.wmin = np.asarray(cfg["workspace_min"], float)
        self.wmax = np.asarray(cfg["workspace_max"], float)
        self.violations = []        # (time, reason)
        self.speed_clamps = 0
        self.estop_reason = None
        self._armed = 0
        self._last_kick = time.time()
        self._wd_stop = threading.Event()
        self._wd = threading.Thread(target=self._watchdog, daemon=True)
        self._wd.start()

    # ---- checks ----
    def check(self, q, q_now=None):
        """Return None if q is safe, else the reason string."""
        q = np.asarray(q, float)
        if np.any(q < self.jmin - 1e-6) or np.any(q > self.jmax + 1e-6):
            return f"joint limit: q={np.round(q, 3).tolist()} min={np.round(self.jmin, 3).tolist()} " \
                   f"max={np.round(self.jmax, 3).tolist()}"
        if q_now is not None:
            jump = float(np.max(np.abs(q[:3] - np.asarray(q_now, float)[:3])))
            if jump > self.cfg["max_jump"]:
                return f"jump {jump:.2f} rad > max_jump {self.cfg['max_jump']}"
        pts = arm_points(q)
        zmin = float(pts[:, 2].min())
        if zmin < self.cfg["table_z"] + self.cfg["table_margin"]:
            return f"table collision: lowest arm point z={zmin:.4f} m"
        for name, p in (("tcp", pts[0]), ("elbow", pts[-1])):
            if np.any(p < self.wmin) or np.any(p > self.wmax):
                return f"workspace: {name} at {np.round(p, 3).tolist()} outside box"
        return None

    # ---- RobotBackend ----
    def get_joints(self):
        return self.inner.get_joints()

    def is_moving(self):
        return self.inner.is_moving()

    @property
    def estopped(self):
        return self._estopped or self.inner.estopped

    def send_joints(self, q, speed=None):
        if self.estopped:
            raise EStopError(f"e-stop latched ({self.estop_reason})")
        q = np.asarray(q, float).reshape(4)
        reason = self.check(q, self.inner.get_joints())
        if reason:
            self.violations.append((time.time(), reason))
            raise SafetyViolation(reason)
        speed = self.inner.default_speed if speed is None else float(speed)
        if speed <= 0:
            raise SafetyViolation(f"speed {speed} <= 0")
        if speed > self.cfg["max_speed"]:
            speed = self.cfg["max_speed"]
            self.speed_clamps += 1
        self.inner.send_joints(q, speed)

    def _send(self, q, speed):   # unused: send_joints is overridden
        raise NotImplementedError

    def estop(self, reason="user"):
        self.estop_reason = reason
        self._estopped = True
        try:
            self.inner.estop()
        except Exception as e:  # still latched in software even if the hardware call failed
            self.violations.append((time.time(), f"estop hw call failed: {e}"))

    def reset_estop(self):
        self.inner.reset_estop()
        self._estopped = False
        self.estop_reason = None
        self._last_kick = time.time()

    def close(self):
        self._wd_stop.set()
        self.inner.close()

    # ---- watchdog ----
    def kick(self):
        self._last_kick = time.time()

    @contextlib.contextmanager
    def armed(self):
        self._armed += 1
        self.kick()
        try:
            yield self
        finally:
            self._armed -= 1

    def _watchdog(self):
        while not self._wd_stop.wait(0.05):
            if not self._armed or self.estopped:
                continue
            if time.time() - self._last_kick > self.cfg["watchdog_s"]:
                self.estop("watchdog: no heartbeat")
                continue
            if not getattr(self.inner, "watchdog_poll", True):
                continue   # e.g. Isaac Sim: its API must not be called from this thread
            try:
                self.inner.get_joints()
            except Exception as e:
                self.estop(f"watchdog: lost feedback ({e})")
