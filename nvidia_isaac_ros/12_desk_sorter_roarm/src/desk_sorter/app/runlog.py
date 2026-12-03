"""Every app run -> logs/runs/<YYYYmmdd-HHMMSS>_<backend>.jsonl, one JSON event per line."""
import json
import os
import threading
import time

import numpy as np

from desk_sorter import paths


def _clean(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


class RunLog:
    def __init__(self, backend="mock", directory=paths.RUNS):
        os.makedirs(directory, exist_ok=True)
        self.path = os.path.join(directory, f"{time.strftime('%Y%m%d-%H%M%S')}_{backend}.jsonl")
        self._lock = threading.Lock()
        self.event("run_start", backend=backend)

    def event(self, kind, **data):
        rec = {"t": round(time.time(), 3), "event": kind, **_clean(data)}
        with self._lock, open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec

    def read(self):
        with open(self.path) as f:
            return [json.loads(line) for line in f if line.strip()]


class NullLog:
    path = None

    def event(self, kind, **data):
        return {"event": kind, **data}
