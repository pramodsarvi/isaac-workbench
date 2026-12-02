"""Headless PPO training of the Microduck walking policy (Pollen's microduck_rl recipe) in Isaac Lab.
    python scripts/train.py --headless --envs 4096 --iters 3000
    python scripts/train.py --headless --resume           # continue from logs/<run>/state.pt
PPO settings = upstream rsl_rl config: 512-256-128 ELU, init std 1.0, entropy 0.01, lr 1e-3 adaptive (KL 0.01),
clipped value loss, 5 epochs x 4 minibatches, 24 steps/env, asymmetric critic (76 privileged obs)."""
import argparse, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "..", "common")]
from isaaclab.app import AppLauncher
from locorl.flags import add_flags, apply_flags

p = argparse.ArgumentParser()
p.add_argument("--envs", type=int, default=4096)
p.add_argument("--iters", type=int, default=3000)        # curricula finish at iteration 2000
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--run", default="walk")
p.add_argument("--resume", action="store_true")
p.add_argument("--save-every", type=int, default=50)
p.add_argument("--max-minutes", type=float, default=0)
add_flags(p); AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
app = AppLauncher(a).app

from locorl.ppo import PPOCfg
from locorl.trainer import train
from microduck.lab_env import MicroduckEnv, MicroduckCfg

PPO = PPOCfg(hidden=(512, 256, 128), init_std=1.0, lr=a.lr, entropy_coef=0.01, desired_kl=0.01, clipped_value_loss=True)
cfg = MicroduckCfg(); cfg.scene.num_envs = a.envs; cfg.seed = a.seed; apply_flags(cfg, a)
env = MicroduckEnv(cfg)
train(env, cfg.observation_space, cfg.action_space, ROOT, a.run, iters=a.iters, horizon=24, seed=a.seed,
      resume=a.resume, save_every=a.save_every, max_minutes=a.max_minutes, critic_dim=cfg.critic_space, ppo=PPO)
app.close()
