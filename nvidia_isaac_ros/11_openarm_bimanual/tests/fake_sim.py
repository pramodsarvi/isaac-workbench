"""CPU stand-in for sim_env.OpenArmSim: kinematic (state = last target), gradient-coloured fake camera frames."""
import numpy as np

from openarm_bimanual import contract as C


class StubPlan:
    def __init__(self, n=12, ok=True, q0=None):
        q0 = C.rest(0.65) if q0 is None else q0
        self.ok, self.why = ok, "" if ok else "stub failure"
        self.actions = [(q0 + 0.001 * i).astype(np.float32) for i in range(n)] if ok else []
        self.phases = ["move"] * len(self.actions)


def stub_planner(task, q_start=None, rng=None):
    return StubPlan(q0=np.asarray(q_start, float))


class FakeSim:
    def __init__(self, fail_seeds_colors=(), succeed=True):
        self.q = C.rest(0.65)
        self.steps = 0
        self.task = None
        self.succeed = succeed
        self.targets = []

    def reset(self, task):
        self.task, self.q, self.steps, self.targets = task, C.rest(0.65), 0, []

    def observe(self):
        o = {k: np.full((C.IMG, C.IMG, 3), 40 * (i + 1) + self.steps % 5, np.uint8) for i, k in enumerate(C.CAMERA_KEYS)}
        o["state"] = self.q.astype(np.float32)
        return o

    def control_step(self, a=None):
        if a is not None:
            self.q = np.asarray(a, float)
            self.targets.append(self.q.copy())
        self.steps += 1

    def success(self, task):
        return self.succeed(task) if callable(self.succeed) else bool(self.succeed)
