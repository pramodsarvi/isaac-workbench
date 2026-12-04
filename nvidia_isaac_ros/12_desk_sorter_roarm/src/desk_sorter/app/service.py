"""SorterApp: request -> plan -> queue -> worker thread -> executor; status for the UI; e-stop from any thread.

Kitting (Phase B, app/kitting.py + app/qc.py): "build <kit>" -> look at tray + table -> KitPlan -> kit PickTasks
queued like any pick -> after the job's last task a QCTask runs on the same worker (Isaac: main thread) ->
QC report. "check kit" queues only the QCTask. A shortage asks first; "continue" builds the partial kit.
"""
import collections
import dataclasses
import queue
import threading
import time

from desk_sorter import paths  # noqa: F401
from desk_sorter.app import parser
from desk_sorter.app import tasks as T


@dataclasses.dataclass(eq=False)
class QCTask:
    kit: str
    job: object = None       # KitJob when it closes a build, None for "check kit"

    def as_dict(self):
        return {"object": f"QC {self.kit}", "bin": "-", "kit": self.kit, "role": "qc"}


@dataclasses.dataclass(eq=False)
class KitPlanTask:
    kit: str
    accept_partial: bool = False

    def as_dict(self):
        return {"object": f"plan {self.kit}", "bin": "-", "kit": self.kit, "role": "plan"}


class KitJob:
    """Progress of one kit build, per slot, for the UI."""

    def __init__(self, kit, plan, tasks, n_slots):
        self.kit, self.plan, self.tasks = kit, plan, list(tasks)
        self.t0, self.t_end = time.time(), None
        self.state = "building" if tasks else "qc"
        self.slots = {}
        for s in range(1, n_slots + 1):
            self.slots[s] = {"slot": s, "expected": kit.slots.get(s), "state": "-", "detail": ""}
        for s in plan.already:
            self.slots[s].update(state="already", detail="already in place")
        for x in plan.shortages:
            self.slots[x["slot"]].update(state="short", detail=f"no {x['object']} on the table")
        for k in plan.blocked:
            self.slots[k].update(state="blocked", detail="unidentified item: remove it by hand")
        for t in tasks:
            self.slots[t.slot].update(state="queued", detail=t.role)
        self.results = []
        self.qc = None

    def record(self, task, r):
        self.results.append({"object": task.object, "slot": task.slot, "role": task.role, "outcome": r["outcome"],
                             "detail": r.get("detail", ""), "seconds": r.get("seconds")})
        row = self.slots[task.slot]
        if task.role == "reject":
            row.update(state="cleared" if r["outcome"] == T.SUCCESS else f"reject {r['outcome']}",
                       detail=f"{task.object} -> reject bin: {r['outcome']}")
        else:
            row.update(state="placed" if r["outcome"] == T.SUCCESS else r["outcome"],
                       detail=f"{task.object}: {r['outcome']} {r.get('detail', '')}".strip())

    def as_dict(self):
        return {"kit": self.kit.name, "state": self.state, "plan": self.plan.as_dict(),
                "slots": [self.slots[k] for k in sorted(self.slots)], "results": self.results,
                "seconds": round((self.t_end or time.time()) - self.t0, 1),
                "qc": None if self.qc is None else {k: self.qc.get(k) for k in ("id", "verdict", "counts")}}


class SorterApp:
    def __init__(self, robot, world, cell, catalog, executor, log, vlm=None, threaded=True, kits=None,
                 inspector=None):
        """kits: KitBook (config/kits.yaml); inspector: qc.Inspector for this world (None: no QC possible)."""
        self.kits, self.inspector = kits, inspector
        self.kit_job, self.kit_pending, self.last_qc, self.last_kit = None, None, None, None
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
        if self.kits is not None:
            from desk_sorter.app import kitting

            cmd = kitting.parse_command(text, self.kits, pending=self.kit_pending is not None)
            if cmd is not None:
                return self.kit_command(cmd)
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

    # ---------------- kitting ----------------
    def _reply(self, msg, **kw):
        self._say(msg)
        return {"tasks": [], "clarification": msg, "notes": [], "source": "kit", **kw}

    def kit_command(self, cmd):
        c = cmd["cmd"]
        if c == "list":
            return self._reply("Kits: " + "; ".join(
                f"{k.name} ({', '.join(f'{s}: {o}' for s, o in sorted(k.slots.items()))})"
                for k in self.kits.kits.values()))
        if c == "cancel":
            self.kit_pending = None
            self.log.event("kit_cancelled")
            return self._reply("Kit build cancelled.")
        if self.robot.estopped:
            return self._reply("E-stop is latched: reset it before sending new tasks.")
        if c == "continue":
            kit = self.kits.kits[self.kit_pending]
            self.kit_pending = None
            busy = self._kit_busy()
            return self._reply(busy) if busy else self._build(kit, accept_partial=True)      # look again: the table may have changed
        name = cmd.get("kit") or (None if cmd.get("unknown") else (self.last_kit if c == "check" else None))
        if c == "check" and name is None and not cmd.get("unknown"):
            name = self.kits.default
        if name is None:
            what = f" '{cmd['unknown']}'" if cmd.get("unknown") else ""
            return self._reply(f"I don't know the kit{what}. Kits: {', '.join(self.kits.names())}.")
        kit = self.kits.kits[name]
        self.last_kit = name
        if c == "check":
            if self.inspector is None:
                return self._reply("This world has no camera: check the kit tray by hand (QC needs --world camera, "
                                   "mock or sim).")
            with self._lock:
                t = QCTask(name)
                self.pending.append(t)
                self.q.put(t)
            self._say(f"Queued QC of {name}")
            return {"tasks": [t.as_dict()], "clarification": None, "notes": [], "source": "kit", "kit": name}
        self.kit_pending = None                                # a new build replaces an unanswered question
        busy = self._kit_busy()
        if busy:
            return self._reply(busy)
        return self._build(kit, accept_partial=False)

    def _kit_busy(self):
        """A kit is planned from one look at the tray and table: not while the arm is moving or work is queued."""
        if self.kit_job is not None and self.kit_job.state in ("building", "qc"):
            return f"Still building {self.kit_job.kit.name}: wait for it (or clear the queue)."
        with self._lock:
            if self.current is not None or self.pending:
                return "The arm is busy: send the kit request when the queue is empty (or clear it)."
        return None

    def _build(self, kit, accept_partial):
        if hasattr(self, "worker"):
            return self._plan_kit(kit, accept_partial)
        # Isaac (threaded=False): look at the tray/table on the main thread, in process_next()
        with self._lock:
            t = KitPlanTask(kit.name, accept_partial)
            self.pending.append(t)
            self.q.put(t)
        self._say(f"Planning {kit.name}...")
        return {"tasks": [], "clarification": None, "notes": ["planning on the main thread: see the kit status"],
                "source": "kit", "kit": kit.name, "deferred": True}

    def _plan_kit(self, kit, accept_partial):
        from desk_sorter.app import kitting

        notes = []
        try:
            contents = self.inspector.contents() if self.inspector is not None else {}
        except Exception as e:       # camera hiccup: plan as if the tray were empty, QC will tell
            contents = {}
            notes.append(f"could not look at the tray ({type(e).__name__}: {e}): assuming it is empty")
        if self.inspector is None:
            notes.append("no camera: assuming the kit tray is empty and not verifying it")
        stock = self.world.count_on_table()
        plan = kitting.plan_kit(kit, contents, stock, self.kits.tray.n_slots)
        plan.notes = notes + plan.notes
        self.log.event("kit_plan", contents=contents, stock=stock, accept_partial=accept_partial, **plan.as_dict())
        if plan.partial and not accept_partial:
            self.kit_pending = kit.name
            return self._reply(kitting.shortage_question(plan), kit=kit.name, kit_plan=plan.as_dict(),
                               awaiting="continue")
        return self._queue_kit(kit, plan)

    def _block_slot(self, job, task):
        """A reject/relocate out of a slot failed: nothing else may be dropped into that slot."""
        slot = self.kits.tray.slot_of_bin(task.source)
        with self._lock:
            drop = [x for x in self.pending if getattr(x, "kit", None) == task.kit and getattr(x, "bin", None) ==
                    task.source]
            for x in drop:
                self.pending.remove(x)
        job.slots[slot].update(state="blocked", detail=f"could not remove the {task.object}: clear slot {slot} by "
                                                       "hand")
        self.log.event("kit_slot_blocked", slot=slot, object=task.object, dropped=len(drop))
        self._say(f"Slot {slot} blocked: could not remove the {task.object} ({len(drop)} pick(s) into it skipped)")

    def _queue_kit(self, kit, plan):
        from desk_sorter.app import kitting

        tasks = kitting.steps_to_tasks(plan, self.kits.tray, self.kits.reject_bin)
        job = KitJob(kit, plan, tasks, self.kits.tray.n_slots)
        with self._lock:
            self.kit_job = job
            for t in tasks:
                self.pending.append(t)
                self.q.put(t)
            qt = QCTask(kit.name, job)
            if self.inspector is not None:
                self.pending.append(qt)
                self.q.put(qt)
            else:
                job.state = "done (no QC: no camera)" if not tasks else "building"
        self.log.event("kit_queued", kit=kit.name, n=len(tasks), partial=plan.partial)
        self._say(plan.summary() + (" (partial kit)" if plan.partial else "") +
                  (" -> QC" if self.inspector is not None else ""))
        return {"tasks": [t.as_dict() for t in tasks], "clarification": None, "notes": plan.notes, "source": "kit",
                "kit": kit.name, "kit_plan": plan.as_dict()}

    def run_qc(self, kit_name, job=None):
        kit = self.kits.kits[kit_name]
        build = None
        if job is not None:
            build = {"summary": job.plan.summary(), "shortages": job.plan.shortages, "results": job.results,
                     "seconds": round(time.time() - job.t0, 2), "partial": job.plan.partial}
        rep = self.inspector.inspect(kit, backend=getattr(self.robot, "inner", self.robot).name, build=build)
        rep.pop("_image", None)
        self.last_qc = rep
        if job is not None:
            job.qc, job.state, job.t_end = rep, "done", time.time()
        self.log.event("kit_qc", kit=kit_name, verdict=rep["verdict"], id=rep.get("id"), counts=rep["counts"],
                       failed=[r["slot"] for r in rep["slots"] if r["status"] not in ("ok", "empty")])
        bad = [f"slot {r['slot']}: {r['status']} ({r['detail']})" for r in rep["slots"] if r["status"] not in ("ok", "empty")]
        self._say(f"QC {kit_name}: {rep['verdict'].upper()}" + (" - " + "; ".join(bad) if bad else ""))
        return rep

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
            d = t.as_dict()
            self.current = {"phase": "starting", "object": d["object"], "bin": d["bin"]}
        if isinstance(t, KitPlanTask):
            try:
                if self.kit_job is not None and self.kit_job.state in ("building", "qc"):
                    return self._reply(f"Still building {self.kit_job.kit.name}: {t.kit} not planned.")
                return self._plan_kit(self.kits.kits[t.kit], t.accept_partial)
            finally:
                with self._lock:
                    self.current = None
        if isinstance(t, QCTask):
            try:
                if t.job is not None and t.job.state == "aborted":
                    return None
                return self.run_qc(t.kit, t.job)
            except Exception as e:
                self.log.event("qc_exception", error=f"{type(e).__name__}: {e}")
                self._say(f"QC failed: {type(e).__name__}: {e}")
                if t.job is not None:
                    t.job.state = "qc error"
                return None
            finally:
                with self._lock:
                    self.current = None
        r = self.executor.run_task(t)
        job = self.kit_job
        if t.kit and job is not None and job.kit.name == t.kit and t in job.tasks:
            job.record(t, r)
            if t.role in ("reject", "relocate") and r["outcome"] != T.SUCCESS and t.source is not None:
                self._block_slot(job, t)
            if job.state == "building" and not any(x in self.pending for x in job.tasks):
                job.state = "qc" if self.inspector is not None else "done (no QC: no camera)"
        if r["outcome"] == T.NOT_FOUND:
            self._say(r["detail"])
        if r["outcome"] in (T.ESTOPPED, T.WRONG_OBJECT):
            self.clear_queue(f"queue cleared after {r['outcome']}")
        return r

    def clear_queue(self, why="cleared"):
        with self._lock:
            n = len(self.pending)
            self.pending.clear()
            if self.kit_job is not None and self.kit_job.state in ("building", "qc"):
                self.kit_job.state = "aborted"
            self.kit_pending = None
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
                    "safety_violations": [r for _, r in getattr(self.robot, "violations", [])][-5:],
                    "kit": self.kit_status()}

    def kit_status(self):
        if self.kits is None:
            return None
        lq = self.last_qc
        return {"kits": self.kits.names(), "default": self.kits.default, "qc_available": self.inspector is not None,
                "job": self.kit_job.as_dict() if self.kit_job is not None else None,
                "pending_question": self.kit_pending is not None,
                "last_qc": None if lq is None else {k: lq.get(k) for k in ("id", "kit", "time", "verdict", "method",
                                                                           "counts", "slots")}}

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
