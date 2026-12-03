"""SimRobot: thin wrapper over 02's RoArmSim (Isaac Sim). NOT CPU-testable; run via scripts/sim_e2e.py on the GPU box.

The caller must create the SimulationApp first (CLAUDE.md gotcha); RoArmSim is imported lazily here so this module
can be imported on a Mac without Isaac. One send_joints() = one control step (1/15 s) of the simulator, so the
executor's 15 Hz stream maps 1:1 onto what 02's expert/VLA did.
"""
import threading

import numpy as np

from desk_sorter.robot.base import RobotBackend


class SimRobot(RobotBackend):
    name = "sim"
    watchdog_poll = False   # Isaac Sim calls only from the main thread; the heartbeat check still applies

    def __init__(self, sim=None, seed=0, headless=True, task="objects"):
        super().__init__()
        if sim is None:
            from roarm.sim_env import RoArmSim   # lazy: needs a running SimulationApp

            sim = RoArmSim(seed=seed, headless=headless, task=task)
        self.sim = sim
        self._q = np.asarray(sim.q(), float)

    def get_joints(self):
        """Isaac may only be called from the main thread; other threads (web UI status) get the last cached q."""
        if threading.current_thread() is threading.main_thread():
            self._q = np.asarray(self.sim.q(), float)
        return self._q.copy()

    def is_moving(self):
        return False   # stepped synchronously: each command has been applied when _send returns

    def _send(self, q, speed):
        # speed is implicit in the 15 Hz stream (the expert's segment timing); a single far target is reached by the
        # PD drive at whatever rate physics allows, so step a few periods for big jumps
        far = float(np.max(np.abs(q - self.get_joints())))
        steps = max(1, int(np.ceil(far / max(speed, 1e-3) * 15))) if far > 0.2 else 1
        for _ in range(min(steps, 60)):
            self.sim.control_step(q.astype(np.float32))

    def step(self, n=1):
        for _ in range(n):
            self.sim.control_step()

    def _estop_hw(self):
        # from the web thread: no Isaac call; the latch stops further commands and the last target is <= 1 step away
        if threading.current_thread() is threading.main_thread():
            self.sim.set_target(self.get_joints())
