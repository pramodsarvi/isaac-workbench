"""LeRobot SmolVLA policy server for the wheeled-navigation task (run in ../../.venv-vla; Isaac Sim talks to it over
localhost HTTP). Loads a checkpoint through LeRobot 0.7.0 exactly like 07_so101_vla/src/so101_vla/policy_server.py,
then serves the protocol of policy_http.py (/reset, /act). Not run on the GPU box. Checked once on a Mac (CPU) with a 2-step
checkpoint of fake-sim data: it loads and answers /act (a new inference every n_action_steps calls).

  ../../.venv-vla/bin/python src/nova_carter/policy_server.py --checkpoint outputs/smolvla_goto/checkpoints/last/pretrained_model
"""
import argparse
import os
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True, help="a fine-tuned checkpoint dir (.../checkpoints/last/pretrained_model)")
parser.add_argument("--port", type=int, default=8772)
parser.add_argument("--n-action-steps", type=int, default=None, help="actions executed per predicted chunk (default: the checkpoint's)")
args = parser.parse_args()

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from nova_carter import contract as C  # noqa: E402
from nova_carter import policy_http  # noqa: E402
from lerobot.policies.factory import get_policy_class, make_pre_post_processors  # noqa: E402

try:  # moved between LeRobot releases; 07_so101_vla uses the same fallback
    from lerobot.common.control_utils import predict_action
except ImportError:
    from lerobot.utils.control_utils import predict_action

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
policy = get_policy_class("smolvla").from_pretrained(args.checkpoint).to(DEV).eval()
if args.n_action_steps:
    policy.config.n_action_steps = args.n_action_steps
try:
    pre, post = make_pre_post_processors(policy.config, pretrained_path=args.checkpoint,
                                         preprocessor_overrides={"device_processor": {"device": str(DEV)}})
except Exception as ex:
    raise SystemExit(f"{args.checkpoint} has no saved pre/post-processor ({ex}). Use a checkpoint written by train.sh; the "
                     "base lerobot/smolvla_base has 6-d state/action and cannot run zero-shot on this robot.")
cams = [k for k in policy.config.input_features if k.startswith("observation.images.")]


def act(image, state, task):
    # only the real camera: SmolVLA masks absent image keys itself (up to the checkpoint's empty_cameras)
    obs = {k: image for k in cams if k == C.CAMERA_KEY} | {"observation.state": state.astype(np.float32)}
    a = predict_action(obs, policy, DEV, pre, post, use_amp=False, task=task, robot_type="wheeled")
    return a.squeeze().cpu().numpy().astype(float).tolist()


def reset():
    policy.reset()
    pre.reset()
    post.reset()


server = policy_http.make_server(act, reset, "127.0.0.1", args.port)
print(f"smolvla server on 127.0.0.1:{args.port} ({args.checkpoint}, {DEV}, cameras {cams})", flush=True)
server.serve_forever()
