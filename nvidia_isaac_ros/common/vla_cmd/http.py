"""Policy server/client plumbing shared by every project, with no ML imports (CPU-testable with a fake model).

  POST /reset                                           -> {"ok": true}
  POST /act {"image": b64 PNG, "state": [12], "task": "walk forward"}  -> {"action": [vx, vy, yaw] in [-1,1], "ms": ..}
"""
import base64
import io
import json
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock
import numpy as np


def b64png(a):
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(a).save(b, "PNG")
    return base64.b64encode(b.getvalue()).decode()


def unb64png(s):
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(s))).convert("RGB"))


class Smoother:
    """Safety post-processing of the raw model output: finite, clipped to [-1,1], low-passed, slew-limited, deadbanded.
    The RL policy is trained on smooth commands; a jittery VLA output would otherwise reach it unfiltered."""

    def __init__(self, alpha=0.6, max_step=0.5, deadband=0.05):
        self.alpha, self.max_step, self.deadband, self.prev = alpha, max_step, deadband, np.zeros(3)

    def reset(self):
        self.prev = np.zeros(3)

    def __call__(self, raw):
        a = np.clip(np.nan_to_num(np.asarray(raw, dtype=np.float64).reshape(-1)[:3], nan=0.0, posinf=0.0, neginf=0.0), -1, 1)
        a = self.alpha * a + (1 - self.alpha) * self.prev
        a = self.prev + np.clip(a - self.prev, -self.max_step, self.max_step)
        a[np.abs(a) < self.deadband] = 0.0
        self.prev = a
        return a


def make_handler(act_fn, reset_fn):
    """act_fn(image HxWx3 uint8, state (12,), task str) -> raw action (3,). Returns a request handler class."""
    lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            try:
                req = json.loads(self.rfile.read(n)) if n else {}
                with lock:
                    if self.path == "/reset":
                        reset_fn()
                        body = {"ok": True}
                    elif self.path == "/act":
                        t = time.time()
                        a = act_fn(unb64png(req["image"]), np.asarray(req["state"], np.float32), str(req["task"]))
                        body = {"action": [float(x) for x in a], "ms": 1000 * (time.time() - t)}
                    else:
                        self.send_error(404)
                        return
            except (KeyError, ValueError, TypeError) as ex:
                self.send_error(400, str(ex))
                return
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    return Handler


def serve(act_fn, reset_fn, port=8771, host="127.0.0.1"):
    srv = ThreadingHTTPServer((host, port), make_handler(act_fn, reset_fn))
    srv.serve_forever()


class HttpPolicy:
    """Controller (rollout protocol) backed by a policy server. Not privileged: only image, state and text go out."""
    privileged = False

    def __init__(self, url="http://127.0.0.1:8771", timeout=120):
        self.url, self.timeout = url, timeout

    def _post(self, path, payload=None):
        req = urllib.request.Request(self.url + path, json.dumps(payload or {}).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def reset(self, sc=None, seed=0):
        self._post("/reset")

    def act(self, obs, sc, pose):
        r = self._post("/act", {"image": b64png(obs["image"]), "state": [float(x) for x in obs["state"]],
                                "task": sc.instruction})
        return np.asarray(r["action"], dtype=np.float64)
