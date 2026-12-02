"""PPO training of NavBot-EN01 balance + velocity on Isaac Lab v3 / PhysX (minimal env: flat, no randomisation yet).
Run from ~/IsaacLab:  uv run --extra isaacsim python <this file> --envs 4096 --iters 1000
Writes logs/<run>/{state.pt,best.pt} and policies/<run>.pt (+ policy.pt unless run ends in _quick)."""
import argparse, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "..", "common"))
from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--envs", type=int, default=4096)
p.add_argument("--iters", type=int, default=1000)        # MORE iterations when resuming
p.add_argument("--horizon", type=int, default=24)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--run", default="balance_v3")
p.add_argument("--resume", action="store_true")
p.add_argument("--save-every", type=int, default=25)
p.add_argument("--max-minutes", type=float, default=0)
p.add_argument("--smooth", type=int, default=20, help="best.pt by mean of the last N episode returns")
p.add_argument("--flat", action="store_true", help="flat ground instead of the terrain curriculum")
AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
app = AppLauncher(a).app

from locorl.trainer import train
from navbot_en01.lab_env_v3 import NavbotV3Env, NavbotV3Cfg

cfg = NavbotV3Cfg(); cfg.scene.num_envs = a.envs; cfg.seed = a.seed
if a.flat: cfg.disable_terrain()
env = NavbotV3Env(cfg)
train(env, cfg.observation_space, cfg.action_space, ROOT, a.run, iters=a.iters, horizon=a.horizon, lr=a.lr,
      seed=a.seed, resume=a.resume, save_every=a.save_every, max_minutes=a.max_minutes, smooth=a.smooth)
app.close()
