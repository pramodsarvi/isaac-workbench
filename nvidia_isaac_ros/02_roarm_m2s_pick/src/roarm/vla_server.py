"""SmolVLA policy server (runs in ../../.venv-models; Isaac Sim talks to it over localhost HTTP).

  POST /reset                                  -> clears the policy's action-chunk queue (call at episode start)
  POST /act {"scene": b64 PNG, "wrist": b64 PNG, "state": [4 floats], "task": "..."}  -> {"action": [4 floats]}

  ../../.venv-models/bin/python src/roarm/vla_server.py --checkpoint outputs/smolvla_roarm/checkpoints/last/pretrained_model
"""
import argparse
import base64
import io
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock

import numpy as np
import torch
from PIL import Image

from lerobot.common.control_utils import predict_action
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--port", type=int, default=8766)
parser.add_argument("--n-action-steps", type=int, default=None, help="execute this many actions per chunk")
args = parser.parse_args()

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
policy = SmolVLAPolicy.from_pretrained(args.checkpoint).to(DEV).eval()
if args.n_action_steps:
    policy.config.n_action_steps = args.n_action_steps
pre, post = make_pre_post_processors(policy.config, pretrained_path=args.checkpoint,
                                     preprocessor_overrides={"device_processor": {"device": str(DEV)}})
lock = Lock()


def img(b64):
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"))


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(n)) if n else {}
        with lock:
            if self.path == "/reset":
                policy.reset()
                pre.reset()
                post.reset()
                body = {"ok": True}
            elif self.path == "/act":
                t = time.time()
                obs = {"observation.images.camera1": img(req["scene"]), "observation.images.camera2": img(req["wrist"]),
                       "observation.state": np.asarray(req["state"], np.float32)}
                a = predict_action(obs, policy, DEV, pre, post, use_amp=False, task=req["task"], robot_type="roarm_m2s")
                body = {"action": a.squeeze().cpu().numpy().astype(float).tolist(), "ms": 1000 * (time.time() - t)}
            else:
                self.send_error(404)
                return
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


print(f"SmolVLA server on 127.0.0.1:{args.port} ({args.checkpoint}, {DEV})", flush=True)
ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
