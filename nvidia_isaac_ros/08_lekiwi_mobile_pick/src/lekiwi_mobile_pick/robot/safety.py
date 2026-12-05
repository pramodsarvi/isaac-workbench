"""SafeLeKiwi: safety layer around ANY LeKiwi backend. Every base and arm command goes through it.

Pattern mirrored from 12_desk_sorter_roarm/src/desk_sorter/robot/safety.py (reject, never clip-and-send; latched
e-stop; heartbeat watchdog thread), re-written for a mobile base (12's checks are RoArm-specific).

Base checks, every send_base():
  * e-stop latched                       -> EStopError
  * speed caps                           |(vx, vy)| <= max_lin, |wz| <= max_ang, then no wheel above MAX_WHEEL_SPEED
                                         (clamped, counted: a speed clamp is not an error)
  * geofence / virtual bumper            the footprint circle at the current odometry pose AND at the pose predicted
                                         lookahead_s ahead must stay inside the room polygon and outside every wall
                                         and furniture box (room.yaml). Violation -> base stopped, SafetyViolation.
                                         Moving away from an obstacle you are already too close to is allowed.
Arm checks, every send_arm(): joint limits (07 contract), max jump per command.
Watchdog: inside `with robot.armed():` the executor must kick() at least every watchdog_s, else e-stop (latched).
The backend also has a deadman: a twist expires after cmd_timeout_s (mock; the LeRobot host does it after 0.5 s).

The geofence uses ODOMETRY. With wheel odometry drift the true robot can be closer to a wall than it thinks: keep
robot_radius conservative and re-anchor at home (HISTORY: drift). It is a software fence, not a bumper switch.
"""
import contextlib
import threading
import time

import numpy as np

from lekiwi_mobile_pick import omni_base as B
from lekiwi_mobile_pick.robot.base import EStopError, LeKiwiBackend, RobotError


def with_heartbeat(robot, fn, *args, max_s=30.0, **kw):
    """Run a pure-compute step (A* planning, IK, QR decoding: no motion commands inside fn) on this thread with the
    watchdog's heartbeat deadline extended to max_s, then kick. Added 2026-12-05: on the shared EPYC box one 07 IK
    solve took 0.8-1.5 s and an A* plan 0.3-10 s under CPU contention (load avg 95, other jobs), so kicks between calls could not keep a 1 s watchdog
    fed; a worker thread + kicking loop did not either (the main thread woke 0.3 s late, GIL held by numpy IK).
    The base is stopped by its 0.5 s deadman while we compute; a computation longer than max_s still e-stops."""
    hold = getattr(robot, "computing", None)
    if hold is None:
        if hasattr(robot, "kick"):
            robot.kick()
        return fn(*args, **kw)
    with hold(max_s):
        return fn(*args, **kw)


class SafetyViolation(RobotError):
    pass


DEFAULTS = {"max_lin": 0.25, "max_ang": 1.2, "lookahead_s": 0.4, "watchdog_s": 1.0, "arm_max_jump": 0.6,
            "cmd_timeout_s": 0.5}


class SafeLeKiwi(LeKiwiBackend):
    def __init__(self, inner, room, limits=None, clock=time.time):
        super().__init__(1.0 / inner.dt)
        self.inner, self.room = inner, room
        self.name = f"safe({inner.name})"
        self.cfg = dict(DEFAULTS)
        self.cfg.update(limits or {})
        self.kin = B.OmniKinematics()
        self.clock = clock
        self.violations = []
        self.speed_clamps = 0
        self.estop_reason = None
        self._armed = 0
        self._last_kick = self.clock()
        self._wd_stop = threading.Event()
        self._wd = threading.Thread(target=self._watchdog, daemon=True)
        self._wd.start()

    # ---- passthrough state ----
    def get_pose(self):
        return self.inner.get_pose()

    def get_arm(self):
        return self.inner.get_arm()

    def get_twist(self):
        return self.inner.get_twist()

    def get_frame(self, camera="front"):
        return self.inner.get_frame(camera)

    def gripper_has_object(self):
        return self.inner.gripper_has_object()

    def set_pose(self, pose):
        self.inner.set_pose(pose)

    def step(self):
        self.inner.step()

    @property
    def dt(self):
        return self.inner.dt

    @dt.setter
    def dt(self, v):
        pass

    @property
    def estopped(self):
        return self._estopped or self.inner.estopped

    # ---- checks ----
    def clamp_twist(self, twist):
        tw = np.asarray(twist, float).copy()
        clamped = False
        v = np.linalg.norm(tw[:2])
        if v > self.cfg["max_lin"]:
            tw[:2] *= self.cfg["max_lin"] / v
            clamped = True
        if abs(tw[2]) > self.cfg["max_ang"]:
            tw[2] = np.sign(tw[2]) * self.cfg["max_ang"]
            clamped = True
        lim = self.kin.limit(tw)
        if not np.allclose(lim, tw):
            clamped = True
        return lim, clamped

    def check_base(self, pose, twist):
        """None if the twist is safe from this pose, else the reason."""
        r = self.room.robot_radius
        c_now = self.room.clearance(pose[:2])
        ahead = B.integrate(pose, twist, self.cfg["lookahead_s"])
        c_next = self.room.clearance(ahead[:2])
        if c_next >= r - 1e-9:
            return None
        if c_next > c_now + 1e-6:
            return None              # already too close (e.g. drift) but moving away: allowed
        return (f"geofence: footprint would hit a wall/obstacle/room edge (clearance {c_next:.3f} m < {r} m) at "
                f"{np.round(ahead, 2).tolist()}")

    # ---- commands ----
    def send_base(self, twist):
        if self.estopped:
            raise EStopError(f"e-stop latched ({self.estop_reason})")
        twist = np.asarray(twist, float).reshape(3)
        if not np.all(np.isfinite(twist)):
            raise SafetyViolation(f"non-finite twist {twist}")
        tw, clamped = self.clamp_twist(twist)
        self.speed_clamps += int(clamped)
        reason = self.check_base(self.inner.get_pose(), tw) if np.any(tw != 0) else None
        if reason:
            self.inner.stop_base()
            self.violations.append((self.clock(), reason))
            raise SafetyViolation(reason)
        self.inner.send_base(tw)

    def _send_base(self, twist):   # unused: send_base is overridden
        raise NotImplementedError

    def send_arm(self, q6):
        if self.estopped:
            raise EStopError(f"e-stop latched ({self.estop_reason})")
        from lekiwi_mobile_pick.robot import arm as A

        q6 = np.asarray(q6, float).reshape(6)
        lo, hi = A.limits()
        if np.any(q6 < lo - 1e-6) or np.any(q6 > hi + 1e-6) or not np.all(np.isfinite(q6)):
            reason = f"arm joint limit: {np.round(q6, 3).tolist()}"
            self.violations.append((self.clock(), reason))
            raise SafetyViolation(reason)
        jump = float(np.max(np.abs(q6[:5] - self.inner.get_arm()[:5])))
        if jump > self.cfg["arm_max_jump"]:
            reason = f"arm jump {jump:.2f} rad > {self.cfg['arm_max_jump']}"
            self.violations.append((self.clock(), reason))
            raise SafetyViolation(reason)
        self.inner.send_arm(q6)

    def _send_arm(self, q6):
        raise NotImplementedError

    def stop_base(self):
        self.inner.stop_base()

    def estop(self, reason="user"):
        self.estop_reason = reason
        self._estopped = True
        try:
            self.inner.estop()
        except Exception as e:     # latched in software even if the hardware call failed
            self.violations.append((self.clock(), f"estop hw call failed: {e}"))

    def reset_estop(self):
        self.inner.reset_estop()
        self._estopped = False
        self.estop_reason = None
        self._last_kick = self.clock()

    def close(self):
        self._wd_stop.set()
        self.inner.close()

    # ---- watchdog ----
    def kick(self):
        self._last_kick = self.clock()

    @contextlib.contextmanager
    def computing(self, max_s):
        """Heartbeat deadline = max_s (not watchdog_s) while a known slow, motion-free computation runs."""
        self.kick()
        self._hold_until = self.clock() + max_s
        try:
            yield self
        finally:
            self._hold_until = None
            self.kick()

    @contextlib.contextmanager
    def armed(self):
        self._armed += 1
        self.kick()
        try:
            yield self
        finally:
            self._armed -= 1
            try:
                self.inner.stop_base()
            except Exception:
                pass

    def check_watchdog(self):
        """One watchdog check (the thread calls this every 50 ms; tests call it directly with a fake clock)."""
        if not self._armed or self.estopped:
            return
        hold = getattr(self, "_hold_until", None)
        if hold is not None and self.clock() < hold:
            pass                                    # inside computing(): deadline is hold, not watchdog_s
        elif self.clock() - self._last_kick > self.cfg["watchdog_s"]:
            self.estop("watchdog: no heartbeat")
            return
        if not getattr(self.inner, "watchdog_poll", True):
            return
        try:
            self.inner.get_pose()
        except Exception as e:
            self.estop(f"watchdog: lost feedback ({e})")

    def _watchdog(self):
        while not self._wd_stop.wait(0.05):
            self.check_watchdog()
