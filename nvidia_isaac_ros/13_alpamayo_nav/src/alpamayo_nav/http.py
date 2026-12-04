"""Simulator <-> policy server over localhost HTTP (stdlib + numpy + pillow; CPU-tested with a fake model).

  POST /reset                                                   -> {"ok": true}       (new episode: clear frame history)
  POST /act {"image": b64 PNG, "state": [v, w], "task": "go to the red box"} -> {"action": [v, w], "ms": float}
"""
import base64
import io
import json
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock

import numpy as np
from PIL import Image

from alpamayo_nav import contract as C


def encode_png(a):
    b = io.BytesIO()
    Image.fromarray(np.asarray(a, np.uint8)).save(b, "PNG")
    return base64.b64encode(b.getvalue()).decode()


def decode_png(s):
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(s))).convert("RGB"))


def make_server(act_fn, reset_fn, host="127.0.0.1", port=0):
    """act_fn(image uint8 HxWx3, state float32[2], task str) -> (v, w)."""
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
                        a = act_fn(decode_png(req["image"]), np.asarray(req["state"], np.float32), str(req["task"]))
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

    return ThreadingHTTPServer((host, port), Handler)


class PolicyClient:
    def __init__(self, url="http://127.0.0.1:8773", timeout=120):
        self.url, self.timeout = url.rstrip("/"), timeout

    def _post(self, path, payload=None):
        req = urllib.request.Request(self.url + path, json.dumps(payload or {}).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def reset(self):
        self._post("/reset")

    def act(self, image, state, task):
        r = self._post("/act", {"image": encode_png(image), "state": [float(x) for x in state], "task": task})
        assert len(r["action"]) == C.ACTION_DIM, f"server returned {len(r['action'])} action dims, want {C.ACTION_DIM}"
        return C.clip_action(r["action"])
