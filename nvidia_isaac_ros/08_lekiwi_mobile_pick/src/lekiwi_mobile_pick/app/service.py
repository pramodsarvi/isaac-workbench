"""FetchApp: request -> plan -> queue -> worker -> executor; status for the UI; e-stop from any thread.

Mirrors 12_desk_sorter_roarm/src/desk_sorter/app/service.py (SorterApp), including threaded=False for Isaac Sim
(the caller runs process_next() on the main thread).
"""
import collections
import queue
import threading
import time

import numpy as np

from lekiwi_mobile_pick.app import parser
from lekiwi_mobile_pick.app import tasks as T


class FetchApp:
    def __init__(self, robot, room, catalog, executor, log, threaded=True):
        self.robot, self.room, self.catalog, self.executor, self.log = robot, room, catalog, executor, log
        executor.on_progress = self._progress
        self._cancel = threading.Event()
        executor.should_stop = self._cancel.is_set
        executor.nav.should_stop = self._cancel.is_set
        self.q = queue.Queue()
        self.pending = collections.deque()
        self.current = None
        self.history = collections.deque(maxlen=50)
        self.messages = collections.deque(maxlen=20)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        if threaded:
            self.worker = threading.Thread(target=self._work, daemon=True)
            self.worker.start()

    def _say(self, text):
        self.messages.append({"t": time.time(), "text": text})

    def _progress(self, d):
        with self._lock:
            if d.get("phase") == "done":
                self.history.appendleft(d)
                self.current = None
            else:
                self.current = d

    def submit(self, text):
        text = (text or "").strip()
        self.log.event("request", text=text)
        p = parser.parse(text, self.catalog, self.room)
        self.log.event("plan", text=text, **p.as_dict())
        if p.clarification:
            self._say(p.clarification)
            return p.as_dict()
        if self.robot.estopped:
            msg = "E-stop is latched: reset it before sending new tasks."
            self._say(msg)
            return {**p.as_dict(), "tasks": [], "clarification": msg}
        with self._lock:
            for t in p.tasks:
                self.pending.append(t)
                self.q.put(t)
        self._say("Queued: " + "; ".join(t.describe() for t in p.tasks))
        return p.as_dict()

    def _work(self):
        while not self._stop.is_set():
            try:
                self.process_next(0.2)
            except Exception as e:
                self.log.event("worker_exception", error=f"{type(e).__name__}: {e}")
                self._say(f"internal error: {e}")
                with self._lock:
                    self.current = None

    def process_next(self, timeout=0.0):
        try:
            t = self.q.get(timeout=timeout) if timeout else self.q.get_nowait()
        except queue.Empty:
            return None
        with self._lock:
            if t in self.pending:
                self.pending.remove(t)
            else:
                return None
            self.current = {"id": t.id, "kind": t.kind, "place": t.place, "object": t.object, "phase": "starting"}
        self._cancel.clear()
        r = self.executor.run_task(t)
        if r["outcome"] != T.SUCCESS:
            self._say(r.get("detail") or r["outcome"])
        else:
            self._say(f"done: {t.describe()} ({r.get('detail', '')})")
        if r["outcome"] in (T.ESTOPPED, T.NAV_FAILED):
            self.clear_queue(f"queue cleared after {r['outcome']}")
        return r

    def clear_queue(self, why="cleared"):
        with self._lock:
            n = len(self.pending)
            self.pending.clear()
        if n:
            self.log.event("queue_cleared", n=n, why=why)
            self._say(f"{why} ({n} task(s) dropped)")

    def estop(self, reason="UI button"):
        self.robot.estop(reason)
        self._cancel.set()
        self.clear_queue("e-stop")
        self.log.event("estop", reason=reason)
        self._say(f"E-STOP ({reason})")

    def cancel(self):
        """Abort the running task and drop the queue WITHOUT latching the e-stop (chat 'stop'). Thread-safe."""
        self._cancel.set()
        self.clear_queue("stopped")
        self.log.event("cancel")
        self._say("stopped")

    def reset_estop(self):
        self.robot.reset_estop()
        self.log.event("estop_reset")
        self._say("e-stop reset")

    def take_it(self):
        self.executor.handover_ok = True
        return True

    def i_am_home(self):
        """Operator confirms the robot sits at the home pose: re-anchor odometry (drift reset)."""
        if self.current:
            return False
        self.robot.set_pose(self.room.home.pose)
        self.executor.docked_at = None
        self.log.event("relocalise", pose=self.room.home.pose)
        self._say("odometry reset to home")
        return True

    def map_json(self):
        r = self.room
        return {"bounds": r.bounds.tolist(), "robot_radius": r.robot_radius,
                "boxes": [{"name": b.name, "center": b.center.tolist(), "size": b.size.tolist()} for b in r.all_boxes()],
                "places": {n: {"pose": [float(p.pose[0]), float(p.pose[1]), float(p.pose[2])], "kind": p.kind}
                           for n, p in r.all_places().items()}}

    def status(self):
        with self._lock:
            pose = self.robot.get_pose()
            inner = getattr(self.robot, "inner", None)
            truth = getattr(inner, "true_pose", None)
            return {"backend": self.robot.name, "policy": self.executor.policy, "estopped": self.robot.estopped,
                    "estop_reason": getattr(self.robot, "estop_reason", None),
                    "pose": [round(float(v), 3) for v in pose],
                    "true_pose": None if truth is None else [round(float(v), 3) for v in truth],
                    "arm": [round(float(v), 3) for v in self.robot.get_arm()],
                    "holding": self.robot.gripper_has_object(),
                    "path": self.executor.nav.last_path, "current": self.current,
                    "queue": [t.as_dict() for t in self.pending], "history": list(self.history),
                    "messages": list(self.messages), "last_report": self.executor.last_report,
                    "log": self.log.path,
                    "safety_violations": [r for _, r in getattr(self.robot, "violations", [])][-5:]}

    def wait_idle(self, timeout=60):
        t0 = time.time()
        while time.time() - t0 < timeout:
            with self._lock:
                if not self.pending and self.current is None and self.q.empty():
                    return True
            time.sleep(0.05)
        return False

    def close(self):
        self._stop.set()
        self.log.event("run_end")


def jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return str(o)
