"""MockRobot: pure numpy, no hardware, no Isaac. For tests and UI development.

realtime=False: every command is reached instantly (tests). realtime=True: a background ramp moves each joint towards
the target at the commanded speed (UI dev; is_moving() is true meanwhile). Every command is recorded in `log`.
"""
import threading
import time

import numpy as np

from desk_sorter.robot.base import RobotBackend, home_pose


class MockRobot(RobotBackend):
    name = "mock"

    def __init__(self, realtime=False, q0=None, rate_hz=100.0):
        super().__init__()
        self.q = np.array(home_pose() if q0 is None else q0, float)
        self.goal = self.q.copy()
        self.speed = 1.0
        self.realtime = realtime
        self.log = []            # (time, "send"|"estop"|"reset", q, speed)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        if realtime:
            self._dt = 1.0 / rate_hz
            self._thread = threading.Thread(target=self._ramp, daemon=True)
            self._thread.start()

    def _ramp(self):
        while not self._stop.is_set():
            with self._lock:
                if not self._estopped:
                    d = self.goal - self.q
                    step = self.speed * self._dt
                    self.q = self.q + np.clip(d, -step, step)
            time.sleep(self._dt)

    def get_joints(self):
        with self._lock:
            return self.q.copy()

    def is_moving(self):
        with self._lock:
            return bool(np.max(np.abs(self.goal - self.q)) > 1e-4)

    def _send(self, q, speed):
        with self._lock:
            self.log.append((time.time(), "send", q.copy(), speed))
            self.goal = q.copy()
            self.speed = speed
            if not self.realtime:
                self.q = q.copy()

    def _estop_hw(self):
        # no lock wait for the ramp: freeze the goal where the arm is
        self.log.append((time.time(), "estop", None, None))
        self.goal = self.q.copy()

    def _reset_estop_hw(self):
        self.log.append((time.time(), "reset", None, None))

    def close(self):
        self._stop.set()
