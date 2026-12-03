"""LeRobot policy server for SO-101 (runs in ../../.venv-vla; Isaac Sim talks to it over localhost HTTP).
One server for SmolVLA, pi0.5 and GR00T N1.7: all three load through LeRobot 0.7.0's policy factory and share
predict_action, the saved pre/post-processors and the same two endpoints, so the evaluation is identical.

  POST /reset                                                   -> clear the action-chunk queue (episode start)
  POST /act {"front": b64 PNG, "wrist": b64 PNG, "state": [6], "task": "..."}   -> {"action": [6], "ms": ...}
State and action are LeRobot SO-101 units (contract.py); the sim converts.

  ../../.venv-vla/bin/python src/so101_vla/policy_server.py --policy smolvla --checkpoint lerobot/smolvla_base
  ../../.venv-vla/bin/python src/so101_vla/policy_server.py --policy pi05 --checkpoint outputs/pi05_taskA/checkpoints/last/pretrained_model
  ../../.venv-vla/bin/python src/so101_vla/policy_server.py --policy groot --checkpoint outputs/groot_taskA/checkpoints/last/pretrained_model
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

parser = argparse.ArgumentParser()
parser.add_argument("--policy", default="smolvla", choices=["smolvla", "pi05", "groot"])
parser.add_argument("--checkpoint", required=True, help="local dir or Hub id (lerobot/smolvla_base = zero-shot)")
parser.add_argument("--port", type=int, default=8770)
parser.add_argument("--n-action-steps", type=int, default=None, help="actions executed per predicted chunk")
args = parser.parse_args()

from lerobot.policies.factory import get_policy_class, make_pre_post_processors  # noqa: E402

try:  # moved between LeRobot releases; 02_roarm_m2s_pick uses the first path
    from lerobot.common.control_utils import predict_action
except ImportError:
    from lerobot.utils.control_utils import predict_action

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
policy = get_policy_class(args.policy).from_pretrained(args.checkpoint).to(DEV).eval()
if args.n_action_steps:
    policy.config.n_action_steps = args.n_action_steps
try:
    pre, post = make_pre_post_processors(policy.config, pretrained_path=args.checkpoint,
                                         preprocessor_overrides={"device_processor": {"device": str(DEV)}})
except Exception as ex:
    raise SystemExit(f"{args.checkpoint} has no saved pre/post-processor ({ex}). For a zero-shot run of a base model, "
                     "build one from the dataset stats: see README 'Zero-shot baselines'.")
cams = [k for k in policy.config.input_features if k.startswith("observation.images.")]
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
                ours = {"observation.images.camera1": img(req["front"]), "observation.images.camera2": img(req["wrist"])}
                # only real cameras: SmolVLA and pi0.5 (LeRobot 0.7.0) mask absent image keys themselves, up to the
                # checkpoint's empty_cameras; a synthetic black frame would be attended to as a real view. A policy
                # fine-tuned on our dataset expects exactly camera1 + camera2.
                obs = {k: v for k, v in ours.items() if k in cams}
                obs["observation.state"] = np.asarray(req["state"], np.float32)
                a = predict_action(obs, policy, DEV, pre, post, use_amp=False, task=req["task"], robot_type="so101_follower")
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


print(f"{args.policy} server on 127.0.0.1:{args.port} ({args.checkpoint}, {DEV}, cameras {cams})", flush=True)
ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
