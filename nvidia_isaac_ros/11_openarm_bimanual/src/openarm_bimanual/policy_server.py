"""LeRobot SmolVLA policy server for the bimanual OpenArm (runs in ../../.venv-vla; Isaac Sim talks to it over
localhost HTTP). UNRUN: needs LeRobot 0.7.0 and a GPU. The HTTP layer and request contract are in vla_io.py (CPU-tested
with a fake backend); this file only adds the model backend. Pattern: 07_so101_vla policy_server / 02 vla_server.

  POST /reset                                                              -> clear the action-chunk queue
  POST /act {"head","wrist_left","wrist_right": b64 PNG, "state": [16], "task": "..."} -> {"action": [16], "ms": ...}
State and action are the 16-D contract vectors (radians + gripper 0..1), no unit conversion.

  ../../.venv-vla/bin/python src/openarm_bimanual/policy_server.py --checkpoint outputs/smolvla_openarm/checkpoints/last/pretrained_model
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from openarm_bimanual import contract as C  # noqa: E402
from openarm_bimanual import vla_io as V  # noqa: E402


class LeRobotBackend:
    def __init__(self, checkpoint, n_action_steps=None):
        import numpy as np
        import torch
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors
        try:  # moved between LeRobot releases (07 and 02 use the two paths)
            from lerobot.common.control_utils import predict_action
        except ImportError:
            from lerobot.utils.control_utils import predict_action
        self.np, self.predict_action = np, predict_action
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy = get_policy_class("smolvla").from_pretrained(checkpoint).to(self.dev).eval()
        if n_action_steps:
            self.policy.config.n_action_steps = n_action_steps
        self.pre, self.post = make_pre_post_processors(self.policy.config, pretrained_path=checkpoint,
                                                       preprocessor_overrides={"device_processor": {"device": str(self.dev)}})
        self.cams = [k for k in self.policy.config.input_features if k.startswith("observation.images.")]

    def reset(self):
        self.policy.reset()
        self.pre.reset()
        self.post.reset()

    def act(self, images, state, task):
        rename = dict(zip(C.CAMERA_KEYS, C.DATASET_CAMERAS))
        obs = {rename[k]: v for k, v in images.items() if rename[k] in self.cams}   # only cameras the checkpoint has
        obs["observation.state"] = self.np.asarray(state, self.np.float32)
        a = self.predict_action(obs, self.policy, self.dev, self.pre, self.post, use_amp=False, task=task,
                                robot_type="openarm_bimanual")
        return a.squeeze().cpu().numpy().astype(float).tolist()


if __name__ == "__main__":
    from http.server import ThreadingHTTPServer
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="local dir or Hub id")
    ap.add_argument("--port", type=int, default=8771)
    ap.add_argument("--n-action-steps", type=int, default=None, help="actions executed per predicted chunk")
    ap.add_argument("--fake", action="store_true", help="hold-still fake backend (no model): smoke-test the plumbing")
    a = ap.parse_args()
    backend = V.HoldPolicy() if a.fake else LeRobotBackend(a.checkpoint, a.n_action_steps)
    print(f"openarm policy server on 127.0.0.1:{a.port} ({'FAKE' if a.fake else a.checkpoint})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), V.make_handler(backend)).serve_forever()
