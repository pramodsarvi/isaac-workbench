"""Simulator <-> policy server over localhost HTTP (stdlib + numpy + pillow; CPU-tested with a fake model).

  POST /reset                                                              -> {"ok": true}
  POST /act {"images": {cam: b64 PNG}, "state": [8], "task": "pick up the red cube"}
                                                                           -> {"actions": [[8] x CHUNK], "ms": float}
This is OUR bridge protocol, not Cosmos's (that one is an OpenPI WebSocket; see cosmos_backend.py).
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

from cosmos3_droid_franka import contract as C


def encode_png(a):
    b = io.BytesIO()
    Image.fromarray(np.asarray(a, np.uint8)).save(b, "PNG")
    return base64.b64encode(b.getvalue()).decode()


def decode_png(s):
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(s))).convert("RGB"))


def make_server(act_fn, reset_fn, host="127.0.0.1", port=0):
    """act_fn(images {cam: HxWx3}, state float32[8], task str) -> float[N, 8]."""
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
                        imgs = {k: decode_png(v) for k, v in req["images"].items()}
                        a = act_fn(imgs, np.asarray(req["state"], np.float32), str(req["task"]))
                        body = {"actions": np.asarray(a, np.float64).tolist(), "ms": 1000 * (time.time() - t)}
                    else:
                        self.send_error(404)
                        return
            except (KeyError, ValueError, TypeError, AssertionError) as ex:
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
    def __init__(self, url="http://127.0.0.1:8774", timeout=300):
        self.url, self.timeout = url.rstrip("/"), timeout

    def _post(self, path, payload=None):
        req = urllib.request.Request(self.url + path, json.dumps(payload or {}).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def reset(self):
        self._post("/reset")

    def act(self, images, state, task):
        r = self._post("/act", {"images": {k: encode_png(v) for k, v in images.items()}, "state": [float(x) for x in state], "task": task})
        a = np.asarray(r["actions"], np.float64)
        assert a.ndim == 2 and a.shape[1] == C.ACTION_DIM, f"server returned actions of shape {a.shape}, want (N, {C.ACTION_DIM})"
        return C.clip_chunk(a, state)
