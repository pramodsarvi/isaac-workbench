"""Per-pick controllers: 02's scripted expert retargeted to a bin, or a VLA policy server (02 vla_server protocol).

VLA protocol (02 src/roarm/vla_server.py, reused over HTTP; that module loads torch at import so it is not imported):
  POST /reset                                                     -> {"ok": true}
  POST /act {"scene": b64 PNG, "wrist": b64 PNG, "state": [4], "task": "..."} -> {"action": [4], "ms": ...}
The 02 VLA was trained only on "... put it in the tray" (02 objects.TEMPLATES) -> only bins with `vla: true`.
"""
import base64
import json
import urllib.request

import numpy as np

from desk_sorter import paths  # noqa: F401
from desk_sorter.app.world import png_bytes
from roarm import expert


def expert_to_bin(q_start, entry, pos, quat, bin_, fps=15, rng=None):
    """02 expert.plan_object, but dropping into `bin_` instead of 02's tray (same grasp, same drop-height rule)."""
    rng = rng or np.random.default_rng()
    g, y_off, geo = expert.object_grasp(entry, pos, quat)
    slot = bin_.center + rng.uniform(-0.2, 0.2, 2) * bin_.size
    drop_z = max(bin_.drop_z, g[2] - geo["bottom"] + 0.05)
    yield from expert.plan(q_start, g[:2], 0.0, fps=fps, rng=rng, place_xyz=np.array([*slot, drop_z]), grasp_z=g[2],
                           y_off=y_off)


def vla_task_text(entry):
    """02's first training template with the object's first alias (what the 'seen' split uses)."""
    alias = (entry.get("aliases") or [entry["name"]])[0]
    return f"pick up the {alias} and put it in the tray"


class VLAClient:
    def __init__(self, url="http://127.0.0.1:8766", timeout=30):
        self.url, self.timeout = url.rstrip("/"), timeout

    def _post(self, path, payload):
        req = urllib.request.Request(self.url + path, json.dumps(payload).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def reset(self):
        return self._post("/reset", {})

    def act(self, scene, wrist, state, task):
        r = self._post("/act", {"scene": base64.b64encode(png_bytes(scene)).decode(),
                                "wrist": base64.b64encode(png_bytes(wrist)).decode(),
                                "state": [float(v) for v in state], "task": task})
        return np.asarray(r["action"], float)

    def available(self):
        try:
            self.reset()
            return True
        except OSError:
            return False
