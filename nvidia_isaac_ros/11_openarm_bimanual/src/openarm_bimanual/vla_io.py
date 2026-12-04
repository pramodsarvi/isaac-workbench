"""VLA plumbing with no Isaac and no LeRobot imports (CPU-testable): episode files, LeRobot frame conversion,
Wilson interval, the HTTP policy client and the HTTP request handler used by policy_server.py.

Patterns copied from 07_so101_vla (collect_demos / to_lerobot / evaluate / policy_server) and 02_roarm_m2s_pick
(vla_server). Differences: 16-D radians+gripper vectors are stored as is (no unit conversion), three cameras.
Needs numpy and Pillow only.
"""
import base64
import glob
import io
import json
import os
import re
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock, Thread

import numpy as np

from openarm_bimanual import contract as C

TRAIN_SEED_MAX = 1000          # training seeds < 1000, eval seeds 1000..


# ------------------------------------------------------------------ images
def jpeg(a, quality=92):
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(np.asarray(a, np.uint8)).save(b, "JPEG", quality=quality)
    return np.frombuffer(b.getvalue(), np.uint8)


def unjpeg(b):
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(np.asarray(b, np.uint8).tobytes())).convert("RGB"))


def b64png(a):
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(np.asarray(a, np.uint8)).save(b, "PNG")
    return base64.b64encode(b.getvalue()).decode()


def unb64png(s):
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(s))).convert("RGB"))


# ------------------------------------------------------------------ statistics
def wilson(k, n, z=1.96):
    """Wilson score interval for k successes in n trials (same formula as 07's evaluate.py)."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(c - h), float(c + h)


# ------------------------------------------------------------------ raw episode files
def episode_path(out, kind, seed):
    return os.path.join(out, f"ep_{kind}_{seed:05d}.npz")


def save_episode(path, ep):
    """ep: dict(images={cam: [T] list of uint8 HxWx3}, state [T,16], action [T,16], phase [T] str, task, kind, color,
    seed). Images are stored as JPEG bytes (object arrays), like 07."""
    n = len(ep["state"])
    assert all(len(ep["images"][k]) == n for k in C.CAMERA_KEYS) and len(ep["action"]) == n
    arrs = {f"img_{k}": np.array([jpeg(f) for f in ep["images"][k]], dtype=object) for k in C.CAMERA_KEYS}
    tmp = path + ".tmp.npz"
    np.savez(tmp, state=np.asarray(ep["state"], np.float32), action=np.asarray(ep["action"], np.float32),
             phase=np.asarray(ep.get("phase", [""] * n)), task=ep["task"], kind=ep["kind"], color=ep["color"],
             seed=int(ep["seed"]), **arrs)
    os.replace(tmp, path)       # atomic: a killed run never leaves a half-written episode that resume would trust


def load_episode(path):
    e = np.load(path, allow_pickle=True)
    return {"images": {k: list(e[f"img_{k}"]) for k in C.CAMERA_KEYS}, "state": e["state"], "action": e["action"],
            "phase": e["phase"], "task": str(e["task"]), "kind": str(e["kind"]), "color": str(e["color"]),
            "seed": int(e["seed"])}


def scan_done(out, kind):
    """(successful seeds, failed seeds) already recorded in `out` for this task kind: the resume state."""
    ok = {int(re.search(r"_(\d+)\.npz$", p).group(1)) for p in glob.glob(os.path.join(out, f"ep_{kind}_*.npz"))
          if not p.endswith(".tmp.npz")}
    failed = set()
    f = os.path.join(out, f"failed_{kind}.txt")
    if os.path.exists(f):
        failed = {int(x) for x in open(f).read().split()}
    return ok, failed


def mark_failed(out, kind, seed):
    with open(os.path.join(out, f"failed_{kind}.txt"), "a") as f:
        f.write(f"{seed}\n")


# ------------------------------------------------------------------ LeRobot frames
def lerobot_features(img=C.IMG):
    cam = {"dtype": "video", "shape": (img, img, 3), "names": ["height", "width", "channels"]}
    f = {k: dict(cam) for k in C.DATASET_CAMERAS}
    f["observation.state"] = {"dtype": "float32", "shape": (C.DIM,), "names": list(C.STATE_KEYS)}
    f["action"] = {"dtype": "float32", "shape": (C.DIM,), "names": list(C.STATE_KEYS)}
    return f


def lerobot_frames(ep):
    """Yield LeRobot add_frame() dicts for one loaded episode (cameras renamed to SmolVLA's camera1..3)."""
    st, ac = np.asarray(ep["state"], np.float32), np.asarray(ep["action"], np.float32)
    assert st.shape == ac.shape and st.shape[1] == C.DIM, (st.shape, ac.shape)
    for t in range(len(st)):
        fr = {"observation.state": st[t], "action": ac[t], "task": ep["task"]}
        for k, dk in zip(C.CAMERA_KEYS, C.DATASET_CAMERAS):
            fr[dk] = unjpeg(ep["images"][k][t])
        yield fr


# ------------------------------------------------------------------ policy server core
class HoldPolicy:
    """Fake backend for tests/smoke runs: always commands the current state (arm holds still)."""

    def __init__(self):
        self.resets = 0
        self.seen = []

    def reset(self):
        self.resets += 1

    def act(self, images, state, task):
        self.seen.append((sorted(images), np.asarray(state).shape, task))
        return list(np.asarray(state, float))


def make_handler(backend, lock=None):
    """HTTP handler. POST /reset -> {"ok": true}.
    POST /act {"head": b64 PNG, "wrist_left": b64 PNG, "wrist_right": b64 PNG, "state": [16], "task": str}
         -> {"action": [16], "ms": float}; bad requests get a 400 with {"error": ...}."""
    lock = lock or Lock()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, body):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            import time
            n = int(self.headers.get("Content-Length", 0))
            try:
                req = json.loads(self.rfile.read(n)) if n else {}
                with lock:
                    if self.path == "/reset":
                        backend.reset()
                        return self._send(200, {"ok": True})
                    if self.path == "/act":
                        t = time.time()
                        images = {k: unb64png(req[k]) for k in C.CAMERA_KEYS}
                        state = C.check_vec(req["state"], "state")
                        act = np.asarray(backend.act(images, state, str(req["task"])), np.float64)
                        act = C.check_vec(act, "action")
                        return self._send(200, {"action": act.tolist(), "ms": 1000 * (time.time() - t)})
                self.send_error(404)
            except (KeyError, ValueError, TypeError) as ex:
                self._send(400, {"error": f"{type(ex).__name__}: {ex}"})

        def log_message(self, *a):
            pass

    return Handler


def serve_in_thread(backend, port=0):
    """Start the server on a free port in a daemon thread. -> (server, url)."""
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(backend))
    Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


class PolicyClient:
    """What evaluate.py (inside Isaac Sim) uses to talk to policy_server.py."""

    def __init__(self, url="http://127.0.0.1:8771", timeout=120):
        self.url, self.timeout = url, timeout

    def _post(self, path, payload=None):
        req = urllib.request.Request(self.url + path, json.dumps(payload or {}).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def reset(self):
        self._post("/reset")

    def act(self, obs, task):
        """obs: {"head","wrist_left","wrist_right": uint8 HxWx3, "state": float[16]} -> (action float[16], ms)."""
        payload = {k: b64png(obs[k]) for k in C.CAMERA_KEYS}
        payload.update(state=[float(x) for x in obs["state"]], task=task)
        r = self._post("/act", payload)
        return np.asarray(r["action"], np.float64), r.get("ms")
