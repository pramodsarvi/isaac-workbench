"""SorterApp: request -> plan -> queue -> worker thread -> executor; status for the UI; e-stop from any thread."""
import collections
import queue
import threading
import time

from desk_sorter import paths  # noqa: F401
from desk_sorter.app import parser
from desk_sorter.app import tasks as T


class SorterApp:
    def __init__(self, robot, world, cell, catalog, executor, log, vlm=None, threaded=True):
        """threaded=False: the caller runs process_next() in its own loop (Isaac Sim must be stepped on the main
        thread, so the sim backend does that)."""
        self.robot, self.world, self.cell, self.catalog = robot, world, cell, catalog
        self.executor, self.log, self.vlm = executor, log, vlm
        executor.on_progress = self._progress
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
        """-> plan dict (tasks queued) or {"clarification": ...} (nothing queued)."""
        text = (text or "").strip()
        self.log.event("request", text=text)
        img = None
        if self.vlm is not None:
            try:
                img = self.world.snapshot_png()
            except Exception:
                img = None
        p = parser.plan(text, self.catalog, self.cell, visible=self.world.visible(), vlm=self.vlm, image_png=img)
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
        self._say(f"Queued {len(p.tasks)} pick(s): " + ", ".join(f"{t.object} -> bin {t.bin}" for t in p.tasks))
        return p.as_dict()

    def _work(self):
        while not self._stop.is_set():
            try:
                self.process_next(0.2)
            except Exception as e:   # never let the queue die silently
                self.log.event("worker_exception", error=f"{type(e).__name__}: {e}")
                self._say(f"internal error: {e}")
                with self._lock:
                    self.current = None

    def process_next(self, timeout=0.0):
        """Run the next queued pick, if any. Returns its result or None."""
        if getattr(self, "_home_requested", False):
            self._home_requested = False
            if not self.robot.estopped:
                self.robot.home()
                self.log.event("home")
        try:
            t = self.q.get(timeout=timeout) if timeout else self.q.get_nowait()
        except queue.Empty:
            return None
        with self._lock:
            if t in self.pending:
                self.pending.remove(t)
            else:
                return None   # cancelled
            self.current = {"phase": "starting", "object": t.object, "bin": t.bin}
        r = self.executor.run_task(t)
        if r["outcome"] == T.NOT_FOUND:
            self._say(r["detail"])
        if r["outcome"] in (T.ESTOPPED, T.WRONG_OBJECT):
            self.clear_queue(f"queue cleared after {r['outcome']}")
        return r

    def clear_queue(self, why="cleared"):
        with self._lock:
            n = len(self.pending)
            self.pending.clear()
        if n:
            self.log.event("queue_cleared", n=n, why=why)
            self._say(f"{why} ({n} pick(s) dropped)")

    def estop(self, reason="UI button"):
        self.robot.estop(reason)
        self.clear_queue("e-stop")
        self.log.event("estop", reason=reason)
        self._say(f"E-STOP ({reason})")

    def reset_estop(self):
        self.robot.reset_estop()
        self.log.event("estop_reset")
        self._say("e-stop reset")

    def home(self):
        if self.current:
            return False
        if not hasattr(self, "worker"):      # sim: Isaac only on the main thread -> process_next() does it
            self._home_requested = True
            return True
        self.robot.home()
        self.log.event("home")
        return True

    def status(self):
        with self._lock:
            q = self.robot.get_joints()
            return {"backend": self.robot.name, "policy": self.executor.policy, "estopped": self.robot.estopped,
                    "estop_reason": getattr(self.robot, "estop_reason", None), "joints": [round(float(v), 3) for v in q],
                    "moving": bool(self.robot.is_moving()), "current": self.current,
                    "queue": [t.as_dict() for t in self.pending], "history": list(self.history),
                    "messages": list(self.messages), "visible": self.world.visible(),
                    "bins": {b.id: b.name for b in self.cell.bins.values()}, "log": self.log.path,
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
