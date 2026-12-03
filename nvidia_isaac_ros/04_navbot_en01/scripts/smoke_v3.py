"""Smoke test for lab_env_v3 on Isaac Lab v3 / PhysX: build, reset, random actions, check shapes/finiteness."""
import argparse, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "..", "common"))
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser(); p.add_argument("--envs", type=int, default=64); p.add_argument("--steps", type=int, default=200); p.add_argument("--flat", action="store_true")
AppLauncher.add_app_launcher_args(p); a = p.parse_args(); app = AppLauncher(a).app
import torch
from navbot_en01.lab_env_v3 import NavbotV3Env, NavbotV3Cfg
cfg = NavbotV3Cfg(); cfg.scene.num_envs = a.envs
if a.flat: cfg.disable_terrain()
env = NavbotV3Env(cfg)
obs, _ = env.reset()
print("obs", tuple(obs["policy"].shape), "joints", list(env.robot.joint_names))
falls = 0; ret = 0.0
for i in range(a.steps):
    obs, r, term, trunc, _ = env.step(torch.zeros(a.envs, 2, device=env.device))   # zero torque: legs hold, wheels coast
    falls += int(term.sum()); ret += float(r.mean())
    assert torch.isfinite(obs["policy"]).all(), f"non-finite obs at step {i}"
print(f"OK steps={a.steps} mean_reward/step={ret/a.steps:.3f} terminations={falls} base_z={float(env.robot.data.root_pos_w.torch[:,2].mean()):.3f} terrain_level={env.terrain_level():.2f}")
app.close()
