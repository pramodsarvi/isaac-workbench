"""JSONL run log (one file per app run under logs/runs/). Mirrors 12_desk_sorter_roarm/src/desk_sorter/app/runlog.py."""
import json
import os
import threading
import time

from lekiwi_mobile_pick import paths


class RunLog:
    def __init__(self, backend, out_dir=None):
        out_dir = out_dir or paths.RUNS
        os.makedirs(out_dir, exist_ok=True)
        self.path = os.path.join(out_dir, time.strftime("%Y%m%d-%H%M%S") + f"_{backend}.jsonl")
        self._lock = threading.Lock()
        self.event("run_start", backend=backend)

    def event(self, _event, **kw):
        rec = {"t": round(time.time(), 3), "event": _event, **kw}
        with self._lock, open(self.path, "a") as f:
            f.write(json.dumps(rec, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")


class NullLog:
    path = None

    def event(self, _event, **kw):
        pass
