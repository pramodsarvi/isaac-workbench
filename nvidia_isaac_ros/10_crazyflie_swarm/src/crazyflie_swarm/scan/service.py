"""ScanApp: plan / start a scan mission in a worker thread, land-all and e-stop from any thread, live status for
the web UI, report saved as JSON + markdown. Same shape as 08's FetchApp (status(), map_json(), estop())."""
import collections
import json
import os
import threading
import time

import numpy as np

from . import inventory
from .planner import Planner, validate
from .runner import Runner
from .warehouse import PROJECT


class ScanApp:
    def __init__(self, wh, make_backend, backend_name="mock", out_dir=None, realtime=4.0, log_path=None):
        """make_backend(n) -> backend for n drones (mock: fresh fleet on the pad each mission)."""
        self.wh, self.make_backend, self.backend_name = wh, make_backend, backend_name
        self.planner = Planner(wh)
        self.out_dir = out_dir or os.path.join(PROJECT, "reports")
        self.realtime = realtime
        self.runner, self.mission, self.thread = None, None, None
        self.last_report, self.last_files = None, None
        self.messages = collections.deque(maxlen=30)
        self.estopped = False
        self._lock = threading.Lock()
        self.log_path = log_path or os.path.join(PROJECT, "logs", time.strftime("scan_%Y%m%d-%H%M%S.jsonl"))
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)

    def _log(self, e):
        with open(self.log_path, "a") as f:
            f.write(json.dumps(e, default=_jsonable) + "\n")
        if e.get("event") in ("land_all", "estop", "return_home", "drone_done", "sortie_start"):
            self.say(f"[t={e['t']}] {e['event']} " + ", ".join(f"{k}={v}" for k, v in e.items() if k not in ("t", "event")))

    def say(self, text):
        self.messages.append({"t": time.time(), "text": text})

    @property
    def running(self):
        return self.thread is not None and self.thread.is_alive()

    def plan(self, n=1):
        m = self.planner.plan(n)
        bad = validate(self.wh, m, self.planner.grid)
        return m, bad

    def start(self, n=1):
        with self._lock:
            if self.running:
                return {"error": "a mission is already running"}
            if self.estopped:
                return {"error": "E-stop latched: reset it first"}
            m, bad = self.plan(n)
            if bad:
                return {"error": "plan failed validation", "violations": bad[:10]}
            backend = self.make_backend(n)
            self.mission = m
            self.runner = Runner(self.wh, backend, m, self.planner, log=self._log)
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()
        self.say(f"mission started: {n} drone(s), {m.summary()['n_photos']} photos, est {m.est_s:.0f} s")
        return {"ok": True, "plan": m.summary()}

    def _run(self):
        try:
            rep = self.runner.run(realtime=self.realtime)
        except Exception as e:                                 # never leave drones flying on a bug
            self.say(f"internal error: {type(e).__name__}: {e} -> LAND ALL")
            self.runner.land_all(f"internal error {e}")
            rep = self.runner.make_report()
        self.last_report = rep
        self.last_files = inventory.save(rep, self.out_dir)
        self.say(f"report: {os.path.basename(self.last_files[1])} ({'PARTIAL' if rep['partial'] else 'complete'})")

    def land_all(self, reason="UI button"):
        if self.runner:
            self.runner.land_all(reason)
        self.say(f"LAND ALL ({reason})")
        return {"ok": True}

    def estop(self, reason="UI button"):
        self.estopped = True
        if self.runner:
            self.runner.estop(reason)
        self.say(f"E-STOP ({reason}): motors off")
        return {"ok": True}

    def reset_estop(self):
        if self.running:
            return {"error": "mission still winding down"}
        self.estopped = False
        self.say("e-stop reset")
        return {"ok": True}

    def map_json(self):
        wh = self.wh
        return {"name": wh.name, "bounds": wh.bounds.tolist(), "margin": wh.geofence_margin,
                "shelves": [{"name": n, "corners": b.corners().tolist()} for n, b in wh.shelves.items()],
                "no_fly": [{"name": n, "corners": b.corners().tolist()} for n, b in wh.no_fly.items()],
                "pad": wh.pad.tolist(),
                "faces": [{"id": f.id, "a": f.point(0, 0, wh.scan["standoff"])[:2].tolist(),
                           "b": f.point(f.length, 0, wh.scan["standoff"])[:2].tolist()} for f in wh.faces]}

    def status(self):
        r = self.runner
        st = r.status() if r else {"drones": [], "t": 0}
        st.update({"backend": self.backend_name, "running": self.running, "estopped": self.estopped,
                   "messages": list(self.messages), "last_report": self.last_report,
                   "plan": self.mission.summary() if self.mission else None,
                   "trace": [t[-200:] for t in r.trace] if r else []})
        return st


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return str(o)
