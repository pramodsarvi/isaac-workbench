"""Headless PPO training of NavBot-EN01's balance + velocity policy in Isaac Lab.
    ./train.sh                       # = python scripts/train.py --headless
    python scripts/train.py --headless --envs 4096 --iters 1500
    python scripts/train.py --headless --resume          # continue from logs/<run>/state.pt
Writes logs/<run>/{state.pt,best.pt} and policies/policy.pt (+ export/)."""
import argparse, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "..", "common"))
from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--envs", type=int, default=2048)
p.add_argument("--iters", type=int, default=1000)        # MORE iterations when resuming
p.add_argument("--horizon", type=int, default=24)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--run", default="balance")
p.add_argument("--resume", action="store_true")
p.add_argument("--save-every", type=int, default=25)
p.add_argument("--max-minutes", type=float, default=0, help="stop (and save) after this wall time; 0 = no limit")
sys.path.insert(0, os.path.join(ROOT, "..", "common")); from locorl.flags import add_flags, apply_flags; add_flags(p)
AppLauncher.add_app_launcher_args(p)                     # adds --headless, --device, ...
a = p.parse_args()
app = AppLauncher(a).app

from locorl.trainer import train
from navbot_en01.lab_env import NavbotEnv, NavbotCfg

cfg = NavbotCfg(); cfg.scene.num_envs = a.envs; cfg.seed = a.seed; apply_flags(cfg, a)
env = NavbotEnv(cfg)
train(env, cfg.observation_space, cfg.action_space, ROOT, a.run, iters=a.iters, horizon=a.horizon, lr=a.lr,
      seed=a.seed, resume=a.resume, save_every=a.save_every, max_minutes=a.max_minutes)
app.close()
