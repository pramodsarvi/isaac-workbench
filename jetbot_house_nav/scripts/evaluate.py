"""Evaluate a policy on fresh random layouts/starts/goals in the 2D sim.
   python scripts/evaluate.py --policy policies/policy.pt --episodes 4096
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import torch
import torch.nn as nn

from jetbot_nav.nav_env import MAX_STEPS, NavEnv

p = argparse.ArgumentParser()
p.add_argument("--policy", default=os.path.join(ROOT, "policies", "policy.pt"))
p.add_argument("--episodes", type=int, default=4096)
p.add_argument("--seed", type=int, default=12345)
a = p.parse_args()

ck = torch.load(a.policy, map_location="cuda")
net = nn.Sequential(nn.Linear(ck["obs_dim"], 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, 2)).cuda()
net.load_state_dict(ck["actor"])
env = NavEnv(a.episodes, "cuda", seed=a.seed)
obs = env.reset_all()
alive = torch.ones(a.episodes, dtype=torch.bool, device="cuda")
res = torch.zeros(a.episodes, 3, device="cuda")  # success, collision, timeout (first termination only)
for t in range(MAX_STEPS + 1):
    with torch.no_grad():
        act = net(obs)
    obs, rew, done, info = env.step(act)
    for i, k in enumerate(("success", "collision", "timeout")):
        res[:, i] += info[k] * alive
    alive &= ~done
    if not alive.any():
        break
n = a.episodes
print(f"episodes={n}  success={res[:,0].sum().item()/n:.3f}  collision={res[:,1].sum().item()/n:.3f}  "
      f"timeout={res[:,2].sum().item()/n:.3f}")
