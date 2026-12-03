"""The one robot interface every backend implements (mock, Isaac Sim, real RoArm over serial or HTTP).

Joint convention everywhere above this layer = 02's simulator convention (roarm.kinematics):
  q = [base, shoulder, elbow, gripper] in radians, gripper 0 = closed, ~0.95 = open (K.GRIPPER_OPEN).
Real backends convert to/from the firmware's convention with a Calibration (robot/calibration.py).
"""
import abc

import numpy as np

from desk_sorter import paths  # noqa: F401
from roarm import kinematics as K


class RobotError(RuntimeError):
    pass


class EStopError(RobotError):
    """Raised by any motion command while the e-stop is latched."""


def home_pose():
    """Arm raised, camera looking at the table, claw closed (= 02 sim_env.home_pose(), without Isaac)."""
    q = K.survey_pose()
    q[3] = K.GRIPPER_CLOSED
    return q


class RobotBackend(abc.ABC):
    name = "robot"
    default_speed = 1.0   # rad/s when send_joints gets no speed

    def __init__(self):
        self._estopped = False

    # ---- state ----
    @abc.abstractmethod
    def get_joints(self) -> np.ndarray:
        """Current joint positions, float[4], sim convention."""

    @abc.abstractmethod
    def is_moving(self) -> bool:
        """True while the last commanded motion is still being executed."""

    @property
    def estopped(self):
        return self._estopped

    # ---- motion ----
    @abc.abstractmethod
    def _send(self, q, speed):
        """Backend-specific: command joint target q (sim convention) at `speed` rad/s."""

    def send_joints(self, q, speed=None):
        if self._estopped:
            raise EStopError(f"{self.name}: e-stop latched, call reset_estop() first")
        q = np.asarray(q, float).reshape(4)
        if not np.all(np.isfinite(q)):
            raise RobotError(f"non-finite joint target {q}")
        self._send(q, float(speed if speed is not None else self.default_speed))

    def gripper(self, open_):
        q = self.get_joints().copy()
        q[3] = K.GRIPPER_OPEN if open_ else K.GRIPPER_CLOSED
        self.send_joints(q, speed=2.0)

    def move_to(self, q, speed=0.6, max_step=0.5, timeout=30.0):
        """Joint-space move split into segments of <= max_step rad (keeps every command under the safety layer's
        max_jump), waiting for each segment. Use for big moves (home, calibration poses); the executor streams."""
        import math

        q = np.asarray(q, float).reshape(4)
        q0 = self.get_joints()
        n = max(1, math.ceil(float(np.max(np.abs(q[:3] - q0[:3]))) / max_step))
        for i in range(1, n + 1):
            self.send_joints(q0 + (q - q0) * i / n, speed=speed)
            if not self.wait(timeout):
                return False
        return True

    def home(self, speed=0.6):
        return self.move_to(home_pose(), speed=speed)

    # ---- safety ----
    def estop(self):
        """Stop now and latch. Must be callable from any thread, never blocks on a motion."""
        self._estopped = True
        self._estop_hw()

    def _estop_hw(self):
        pass

    def reset_estop(self):
        self._reset_estop_hw()
        self._estopped = False

    def _reset_estop_hw(self):
        pass

    def close(self):
        pass

    def wait(self, timeout=30.0, poll=0.02):
        """Block until the motion finishes (or the e-stop latches). Returns True if it finished."""
        import time

        t0 = time.time()
        while self.is_moving() and not self._estopped:
            if time.time() - t0 > timeout:
                return False
            time.sleep(poll)
        return not self._estopped
