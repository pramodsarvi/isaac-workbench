"""HTTP protocol between the sim/robot process and the policy server (stdlib + numpy + PIL; no torch). Identical copy in
10_crazyflie_swarm: keep the two in sync.

  POST /reset                                 -> {"ok": true}            (clear the action-chunk queue; episode start)
  POST /act {"image": b64 PNG, "state": [S], "task": str} -> {"action": [A], "ms": float}
The server only predicts. It never talks to hardware or the simulator: the caller applies safety.Governor to the answer.
"""
import base64
import io
import json
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock, Thread

import numpy as np


class ProtocolError(ValueError):
    pass


def encode_png(arr):
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(np.asarray(arr, np.uint8)).save(b, "PNG")
    return base64.b64encode(b.getvalue()).decode()


def decode_png(s):
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(s))).convert("RGB"))


def make_request(image, state, task):
    return {"image": encode_png(image), "state": [float(x) for x in state], "task": str(task)}


def parse_request(req, state_dim):
    try:
        image, state, task = decode_png(req["image"]), np.asarray(req["state"], np.float32), str(req["task"])
    except Exception as ex:
        raise ProtocolError(f"bad request: {ex}")
    if state.shape != (state_dim,) or not np.all(np.isfinite(state)):
        raise ProtocolError(f"state must be {state_dim} finite numbers, got shape {state.shape}")
    return image, state, task


def parse_response(body, action_dim):
    """-> float array (action_dim,); wrong shape or NaN/inf raises ProtocolError (the caller then treats it as no command)."""
    try:
        a = np.asarray(body["action"], float)
    except Exception as ex:
        raise ProtocolError(f"bad response: {ex}")
    if a.shape != (action_dim,) or not np.all(np.isfinite(a)):
        raise ProtocolError(f"action must be {action_dim} finite numbers, got {a.tolist()}")
    return a


def make_handler(act_fn, reset_fn, state_dim):
    """act_fn(image, state, task) -> action list; reset_fn() -> None. Returns a BaseHTTPRequestHandler class."""
    lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, body):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            try:
                req = json.loads(self.rfile.read(n)) if n else {}
            except ValueError:
                return self._send(400, {"error": "bad json"})
            with lock:
                if self.path == "/reset":
                    reset_fn()
                    return self._send(200, {"ok": True})
                if self.path == "/act":
                    try:
                        image, state, task = parse_request(req, state_dim)
                    except ProtocolError as ex:
                        return self._send(400, {"error": str(ex)})
                    t = time.time()
                    a = act_fn(image, state, task)
                    return self._send(200, {"action": [float(x) for x in np.asarray(a).reshape(-1)], "ms": 1000 * (time.time() - t)})
            self._send(404, {"error": "unknown path"})

        def log_message(self, *a):
            pass

    return Handler


def serve_in_thread(handler, port=0):
    """Test helper: start a ThreadingHTTPServer on 127.0.0.1:port in a daemon thread; returns (server, url)."""
    srv = ThreadingHTTPServer(("127.0.0.1", port), handler)
    Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


class HttpActor:
    """Client side: asks the policy server for the next command. Returns None (no fresh command) on any failure so the
    safety governor sees it as stale input; failures are counted in `errors`."""
    def __init__(self, url="http://127.0.0.1:8770", action_dim=3, timeout=5.0):
        self.url, self.action_dim, self.timeout = url.rstrip("/"), action_dim, timeout
        self.errors, self.ms = 0, []

    def _post(self, path, payload):
        req = urllib.request.Request(self.url + path, json.dumps(payload).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def reset(self, seed=None):
        try:
            self._post("/reset", {})
        except (urllib.error.URLError, OSError, ValueError):
            self.errors += 1

    def act(self, obs, task, env=None):
        try:
            body = self._post("/act", make_request(obs["image"], obs["state"], task))
            a = parse_response(body, self.action_dim)
            self.ms.append(float(body.get("ms", 0.0)))
            return a
        except (urllib.error.URLError, OSError, ValueError):     # ProtocolError is a ValueError
            self.errors += 1
            return None
