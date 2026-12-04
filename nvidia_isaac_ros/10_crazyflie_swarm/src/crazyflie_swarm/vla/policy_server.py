"""SmolVLA policy server for the Crazyflie VLA (runs in ../../.venv-vla; the sim talks to it over localhost HTTP, protocol.py).
Predicts a velocity command only: the caller ALWAYS passes it through safety.Governor. NOT RUN (needs lerobot + GPU).

  ../../.venv-vla/bin/python src/crazyflie_swarm/vla/policy_server.py --checkpoint outputs/smolvla_cf_cmd/checkpoints/last/pretrained_model
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from crazyflie_swarm.vla import contract as C  # noqa: E402
from crazyflie_swarm.vla import protocol  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True, help="local pretrained_model dir (a fine-tuned checkpoint; the base model has no idea what a velocity setpoint means)")
parser.add_argument("--port", type=int, default=8770)
parser.add_argument("--n-action-steps", type=int, default=None, help="actions executed per predicted chunk (default: checkpoint's)")
args = parser.parse_args()

import torch  # noqa: E402
from lerobot.policies.factory import get_policy_class, make_pre_post_processors  # noqa: E402

try:  # moved between LeRobot releases (02_roarm_m2s_pick / 07_so101_vla use the same shim)
    from lerobot.common.control_utils import predict_action
except ImportError:
    from lerobot.utils.control_utils import predict_action

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
policy = get_policy_class("smolvla").from_pretrained(args.checkpoint).to(DEV).eval()
if args.n_action_steps:
    policy.config.n_action_steps = args.n_action_steps
pre, post = make_pre_post_processors(policy.config, pretrained_path=args.checkpoint,
                                     preprocessor_overrides={"device_processor": {"device": str(DEV)}})
cams = [k for k in policy.config.input_features if k.startswith("observation.images.")]


def act(image, state, task):
    obs = {C.IMAGE_KEY: image}
    obs = {k: v for k, v in obs.items() if k in cams}              # absent cameras are masked by the policy (empty_cameras)
    obs["observation.state"] = np.asarray(state, np.float32)
    a = predict_action(obs, policy, DEV, pre, post, use_amp=False, task=task, robot_type=C.ROBOT_TYPE)
    return a.squeeze().cpu().numpy().astype(float).tolist()


def reset():
    policy.reset(); pre.reset(); post.reset()


from http.server import ThreadingHTTPServer  # noqa: E402

print(f"crazyflie vla server on 127.0.0.1:{args.port} ({args.checkpoint}, {DEV}, cameras {cams})", flush=True)
ThreadingHTTPServer(("127.0.0.1", args.port), protocol.make_handler(act, reset, C.STATE_DIM)).serve_forever()
