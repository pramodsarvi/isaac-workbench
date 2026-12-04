"""The one LeKiwi interface every backend implements (mock, Isaac Sim, real LeKiwi via LeRobot's LeKiwiClient).

Pattern mirrored from 12_desk_sorter_roarm/src/desk_sorter/robot/base.py (RobotBackend + latched e-stop); not
imported because 12's version is RoArm-specific (4 joints, roarm.kinematics).

Conventions above this layer
- Base: body twist (vx, vy, wz) in m/s, m/s, rad/s; body frame x forward (arm side), y left (omni_base.py).
- Pose: odometry (x, y, yaw) in the room frame. On the real robot this is integrated wheel odometry: it DRIFTS
  (no localisation yet; see HISTORY). set_pose() re-anchors it (e.g. the operator confirms "robot is at home").
- Arm: 6 joints in 07's contract order (shoulder_pan .. wrist_roll, gripper), radians, 07's URDF zero.
- Time: the executor calls step() once per control period (1/control_hz). Mock integrates, sim steps physics, the
  real backend sends the latest command (feeding the LeRobot host watchdog) and reads the newest observation.
"""
import abc
import threading

import numpy as np

from lekiwi_mobile_pick import paths  # noqa: F401  (07 on sys.path)


class RobotError(RuntimeError):
    pass


class EStopError(RobotError):
    """Raised by any motion command while the e-stop is latched."""


def stow_pose():
    """Arm folded over the base (07's REST: LeIsaac's rest-pose centres), gripper closed. Used while driving."""
    from so101_vla import contract as C

    lo, hi = C.joint_limits()
    return np.clip(C.REST.copy(), lo, hi)


class LeKiwiBackend(abc.ABC):
    name = "lekiwi"
    watchdog_poll = True        # False: the safety watchdog thread must not call into this backend (Isaac Sim)
    cameras = ("front", "wrist")

    def __init__(self, control_hz=15.0):
        self.dt = 1.0 / float(control_hz)
        self._estopped = False
        self._lock = threading.RLock()

    # ---- state ----
    @abc.abstractmethod
    def get_pose(self) -> np.ndarray:
        """Odometry pose (x, y, yaw)."""

    @abc.abstractmethod
    def get_arm(self) -> np.ndarray:
        """Arm joints, float[6] rad (07 contract order)."""

    def get_twist(self):
        return np.zeros(3)

    def get_frame(self, camera="front"):
        """Latest camera image, HxWx3 uint8 BGR, or None."""
        return None

    def gripper_has_object(self):
        """True / False, or None if this backend cannot tell."""
        return None

    @property
    def estopped(self):
        return self._estopped

    # ---- commands ----
    @abc.abstractmethod
    def _send_base(self, twist):
        """Backend-specific: hold this body twist until the next command (or the deadman timeout)."""

    @abc.abstractmethod
    def _send_arm(self, q6):
        """Backend-specific: arm joint target (rad)."""

    def send_base(self, twist):
        if self._estopped:
            raise EStopError(f"{self.name}: e-stop latched")
        twist = np.asarray(twist, float).reshape(3)
        if not np.all(np.isfinite(twist)):
            raise RobotError(f"non-finite twist {twist}")
        self._send_base(twist)

    def send_arm(self, q6):
        if self._estopped:
            raise EStopError(f"{self.name}: e-stop latched")
        q6 = np.asarray(q6, float).reshape(6)
        if not np.all(np.isfinite(q6)):
            raise RobotError(f"non-finite arm target {q6}")
        self._send_arm(q6)

    def stop_base(self):
        """Zero twist; allowed while e-stopped (it is how e-stop is implemented)."""
        self._send_base(np.zeros(3))

    @abc.abstractmethod
    def step(self):
        """Advance one control period (see module doc)."""

    def set_pose(self, pose):
        """Re-anchor odometry (real: operator says where the robot is)."""
        raise NotImplementedError

    # ---- safety ----
    def estop(self, reason="user"):
        """Stop now and latch. Callable from any thread; never blocks on a motion."""
        self._estopped = True
        self._estop_hw()

    def _estop_hw(self):
        self.stop_base()

    def reset_estop(self):
        self._estopped = False

    def close(self):
        pass
