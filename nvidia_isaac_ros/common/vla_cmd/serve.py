"""SmolVLA (LeRobot 0.7.0) policy server for velocity commands. Run in ../../.venv-vla, NOT in the Isaac env.
Imports torch/lerobot only inside main(); the HTTP plumbing is http.py. UNRUN: needs a trained checkpoint and a GPU.

  ../../.venv-vla/bin/python scripts/vla_policy_server.py --checkpoint outputs/<name>/checkpoints/last/pretrained_model
"""
import argparse
import numpy as np
from . import http as H


def main(argv=None, robot_type="quadruped"):
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, help="local pretrained_model dir (a fine-tuned checkpoint)")
    p.add_argument("--policy", default="smolvla")
    p.add_argument("--port", type=int, default=8771)
    p.add_argument("--n-action-steps", type=int, default=5, help="commands used per predicted chunk (10 Hz: 5 = replan every 0.5 s)")
    p.add_argument("--alpha", type=float, default=0.6)
    a = p.parse_args(argv)
    import torch
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    try:
        from lerobot.common.control_utils import predict_action
    except ImportError:
        from lerobot.utils.control_utils import predict_action
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = get_policy_class(a.policy).from_pretrained(a.checkpoint).to(dev).eval()
    policy.config.n_action_steps = a.n_action_steps
    pre, post = make_pre_post_processors(policy.config, pretrained_path=a.checkpoint,
                                         preprocessor_overrides={"device_processor": {"device": str(dev)}})
    smooth = H.Smoother(alpha=a.alpha)

    def reset():
        policy.reset(); pre.reset(); post.reset(); smooth.reset()

    def act(image, state, task):
        obs = {"observation.images.camera1": image, "observation.state": state}
        out = predict_action(obs, policy, dev, pre, post, use_amp=False, task=task, robot_type=robot_type)
        return smooth(out.squeeze().cpu().numpy())

    print(f"vla_cmd server on 127.0.0.1:{a.port} ({a.checkpoint}, {dev})", flush=True)
    H.serve(act, reset, a.port)
