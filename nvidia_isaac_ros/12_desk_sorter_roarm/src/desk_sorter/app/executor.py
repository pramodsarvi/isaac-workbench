"""Runs PickTasks on a (safe) robot: locate -> expert or VLA -> check where the object went -> retry once.

Outcomes (tasks.py): success | failed | not_found ("I can't find the X") | wrong_object | estopped | unverified | error.
  * not_found:    world.locate() has no pose for the object (before the first attempt, or after a failed one)
  * wrong_object: some OTHER object ended up in a bin during this pick (never retried: stop and tell the user)
  * retry:        object still on the table after an attempt -> locate again and try once more (cell executor.retries)
  * unverified:   the world cannot see results (FixedWorld on the real arm without a camera; CameraWorld when the
                  object left the table but the bins are outside the camera image)
  * CameraWorld.explain(name) supplies the not_found sentence ("can't find" / "two candidates: which one?").
VLA is used only when policy == "vla" and the bin has `vla: true`; otherwise the scripted expert (noted in the result).
"""
import time

import numpy as np

from desk_sorter import paths  # noqa: F401
from desk_sorter.app import tasks as T
from desk_sorter.app.policy import VLAClient, expert_to_bin, vla_task_text
from desk_sorter.app.runlog import NullLog
from desk_sorter.robot.base import EStopError, home_pose
from desk_sorter.robot.safety import SafetyViolation


class Executor:
    def __init__(self, robot, world, cell, catalog, policy="expert", vla=None, log=None, pace=True, seed=0,
                 on_progress=None):
        """robot: SafeRobot. pace: sleep to the control rate (False in tests). on_progress(dict) for the UI."""
        ex = cell.executor
        self.robot, self.world, self.cell, self.catalog = robot, world, cell, catalog
        self.policy = policy
        self.fps = int(ex.get("fps", 15))
        self.time_scale = float(ex.get("time_scale", 1.0))
        self.retries = int(ex.get("retries", 1))
        self.vla_max_steps = int(float(ex.get("vla_max_seconds", 15)) * self.fps)
        self.vla = vla if vla is not None else (VLAClient(ex.get("vla_server", "http://127.0.0.1:8766"))
                                                if policy == "vla" else None)
        self.log = log or NullLog()
        self.pace = pace
        self.rng = np.random.default_rng(seed)
        self.on_progress = on_progress or (lambda d: None)

    # ---------------- streaming ----------------
    def _stream_one(self, q, q_prev):
        dq = float(np.max(np.abs(np.asarray(q, float) - q_prev)))
        speed = max(0.2, dq * self.fps / self.time_scale)
        t0 = time.time()
        if dq > 1e-6 or not getattr(getattr(self.robot, "inner", self.robot), "skip_holds", False):
            self.robot.send_joints(q, speed)   # real arms: a hold step is not resent (it would re-slow the claw)
        self.robot.kick()
        self.world.update(np.asarray(q, float))
        if self.pace:
            time.sleep(max(0.0, self.time_scale / self.fps - (time.time() - t0)))
        return np.asarray(q, float)

    def _run_traj(self, traj):
        q_prev = self.robot.get_joints()
        with self.robot.armed():
            for q in traj:
                q_prev = self._stream_one(q, q_prev)

    def _run_expert(self, task, pose):
        b = self.cell.bins[task.bin]
        self._run_traj(expert_to_bin(self.robot.get_joints(), self.catalog[task.object], *pose, b, fps=self.fps,
                                     rng=self.rng))

    def _run_vla(self, task):
        text = vla_task_text(self.catalog[task.object])
        self.vla.reset()
        q_prev = self.robot.get_joints()
        with self.robot.armed():
            for step in range(self.vla_max_steps):
                o = self.world.observe()
                a = self.vla.act(o["scene"], o["wrist"], self.robot.get_joints(), text)
                # policies overshoot limits slightly (02's sim clips in set_target): clip joints, the rest of the
                # safety checks (table, workspace, jump) still reject
                a = np.clip(a, getattr(self.robot, "jmin", -np.inf), getattr(self.robot, "jmax", np.inf))
                q_prev = self._stream_one(a, q_prev)
                if step > 3 * self.fps and a[3] > 0.5 and self.world.where(task.object) == task.bin:
                    break
            self._run_traj(self._go_home(q_prev))

    def _go_home(self, q_from, seconds=1.5):
        n = max(2, int(seconds * self.fps))
        h = home_pose()
        for i in range(1, n + 1):
            s = 0.5 - 0.5 * np.cos(np.pi * i / n)
            yield q_from + s * (h - q_from)

    # ---------------- one pick ----------------
    def run_task(self, task):
        t0 = time.time()
        res = {"object": task.object, "bin": task.bin, "text": task.text, "attempts": 0, "policy": None, "detail": ""}

        def done(outcome, detail=""):
            res.update(outcome=outcome, detail=detail or res["detail"], seconds=round(time.time() - t0, 2))
            self.log.event("pick_result", **res)
            self.on_progress({"phase": "done", **res})
            return res

        if task.bin not in self.cell.bins:
            return done(T.ERROR, f"no bin {task.bin}")
        if task.object not in self.catalog:
            return done(T.ERROR, f"unknown object {task.object}")
        if self.robot.estopped:
            return done(T.ESTOPPED, "e-stop latched")
        b = self.cell.bins[task.bin]
        use_vla = self.policy == "vla" and b.vla
        res["policy"] = "vla" if use_vla else "expert"
        if self.policy == "vla" and not b.vla:
            res["detail"] = f"{b.label()} is not in the VLA's training data: scripted expert used"
        others = {n: self.world.where(n) for n in self.world.visible() if n != task.object}
        self.log.event("pick_start", object=task.object, bin=task.bin, policy=res["policy"])
        for attempt in range(1 + self.retries):
            kit_kw = {"any_instance": True, "source": task.source} if (task.any_instance or task.source) else {}
            pose = self.world.locate(task.object, **kit_kw)
            if pose is None:
                where = self.world.where(task.object) if task.object in getattr(self.world, "pose", {}) else None
                if attempt == 0:
                    why = getattr(self.world, "explain", lambda n: None)(task.object)
                    return done(T.NOT_FOUND, why or f"I can't find the {task.object}")
                return done(T.FAILED, f"lost the {task.object} after attempt {attempt} (now: {where})")
            res["attempts"] = attempt + 1
            self.on_progress({"phase": "picking", "object": task.object, "bin": task.bin, "attempt": attempt + 1})
            try:
                if use_vla:
                    self._run_vla(task)
                else:
                    self._run_expert(task, pose)
            except EStopError as e:
                return done(T.ESTOPPED, str(e))
            except SafetyViolation as e:
                self.log.event("safety_violation", object=task.object, reason=str(e))
                return done(T.ERROR, f"safety layer rejected a motion: {e}")
            except Exception as e:   # lost feedback, policy server down, firmware-range check, ...: report, keep going
                self.log.event("pick_exception", object=task.object, error=f"{type(e).__name__}: {e}")
                return done(T.ERROR, f"{type(e).__name__}: {e}")
            if self.robot.estopped:
                return done(T.ESTOPPED, getattr(self.robot, "estop_reason", "") or "e-stop")
            now = {n: self.world.where(n) for n in others}
            moved = [n for n, w in others.items() if now[n] != w and (isinstance(now[n], int) or
                                                                     (w == "table" and now[n] == "gone"))]
            if moved:
                return done(T.WRONG_OBJECT, f"moved {', '.join(f'{n} (now: {now[n]})' for n in moved)} instead of "
                                              f"the {task.object}")
            where = self.world.where(task.object)
            if kit_kw and where is not None:       # identical parts: is A copy in the slot (not THE best one)?
                inside = self.world.in_bin(task.object, task.bin)
                where = task.bin if inside else ("table" if self.world.locate(task.object, **kit_kw) is not None
                                                 else "gone")
            if task.role == "reject" and where == "gone" and task.source is not None:
                # a reject only has to EMPTY its slot: in a full reject bin the camera may not re-identify it
                return done(T.SUCCESS, f"the {task.object} left kit slot bin {task.source} (not confirmed in "
                                       f"{b.label()})")
            if where is None:
                if hasattr(self.world, "mark_done"):
                    self.world.mark_done(task.object)
                return done(T.UNVERIFIED, "no camera: check the bin and score the trial by hand")
            if where == task.bin:
                return done(T.SUCCESS)
            if where == "gone" and not getattr(self.world, "bins_visible", True):
                return done(T.UNVERIFIED, f"the {task.object} left the table; the bins are outside the camera "
                                          "image: check the bin and score the trial by hand")
            self.log.event("pick_retry", object=task.object, attempt=attempt + 1, where=where)
        return done(T.FAILED, f"{task.object} not in {b.label()} after {res['attempts']} attempts")

    def run(self, tasks):
        out = []
        for t in tasks:
            r = self.run_task(t)
            out.append(r)
            if r["outcome"] in (T.ESTOPPED, T.WRONG_OBJECT):
                break
        return out
