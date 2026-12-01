"""Export the trained actor to portable files in policies/export/ (no repo code needed to use them).

  python scripts/export_policy.py [--policy policies/policy.pt]

Writes: policy.ts.pt (TorchScript), policy.onnx (if the `onnx` package is installed), policy_spec.json
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import torch
import torch.nn as nn

import jetbot_nav.nav_env as ne

p = argparse.ArgumentParser()
p.add_argument("--policy", default=os.path.join(ROOT, "policies", "policy.pt"))
p.add_argument("--out", default=os.path.join(ROOT, "policies", "export"))
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)

ck = torch.load(a.policy, map_location="cpu")
net = nn.Sequential(nn.Linear(ck["obs_dim"], 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, 2))
net.load_state_dict(ck["actor"])
net.eval()
example = torch.zeros(1, ck["obs_dim"])

torch.jit.trace(net, example).save(os.path.join(a.out, "policy.ts.pt"))
try:
    torch.onnx.export(net, example, os.path.join(a.out, "policy.onnx"), input_names=["obs"], output_names=["action"],
                      dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}}, opset_version=17)
except Exception as e:  # onnx is optional
    print("ONNX export skipped:", e)

spec = {
    "input": {"name": "obs", "shape": [None, ck["obs_dim"]], "layout": [
        {"slice": [0, ne.K], "what": f"{ne.K} LiDAR range bins / {ne.MAX_R} m; bin b covers [10b, 10b+10) deg CCW from forward; min over beams per bin"},
        {"slice": [ne.K, ne.K + 1], "what": "goal distance (m) / 5, clipped to 1.5"},
        {"slice": [ne.K + 1, ne.K + 2], "what": "cos(goal bearing relative to robot heading)"},
        {"slice": [ne.K + 2, ne.K + 3], "what": "sin(goal bearing relative to robot heading)"},
        {"slice": [ne.K + 3, ne.K + 4], "what": f"previous linear velocity / {ne.V_MAX}"},
        {"slice": [ne.K + 4, ne.K + 5], "what": f"previous angular velocity / {ne.W_MAX}"}]},
    "output": {"name": "action", "shape": [None, 2],
               "decode": f"clip to [-1,1]; v = {ne.V_MIN} + (a0+1)/2*({ne.V_MAX}-({ne.V_MIN})) m/s; w = a1*{ne.W_MAX} rad/s"},
    "policy_rate_hz": 1 / ne.DT,
    "lidar": {"max_range_m": ne.MAX_R, "bins": ne.K, "near_range_m": 0.05},
    "robot": {"wheel_radius_m": 0.03, "wheel_base_m": 0.1125, "collision_radius_m": ne.ROBOT_R},
    "goal_tolerance_m": ne.GOAL_TOL,
    "note": "Actor mean is used deterministically at deployment (no sampling).",
}
json.dump(spec, open(os.path.join(a.out, "policy_spec.json"), "w"), indent=2)
print("exported to", a.out, os.listdir(a.out))
