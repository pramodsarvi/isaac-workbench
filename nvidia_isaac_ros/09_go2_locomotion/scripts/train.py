"""Headless PPO training of the Go2 velocity-tracking policy in Isaac Lab (shared trainer: common/locorl).
    ./train.sh                                       # = python scripts/train.py --headless
    python scripts/train.py --headless --envs 4096 --iters 1500
    python scripts/train.py --headless --run flat --no-terrain     # stage 2: flat ground first
    python scripts/train.py --headless --resume                    # continue from logs/<run>/state.pt
Writes logs/<run>/{state,best}.pt and policies/<run>.pt + policies/policy.pt.
PPO = Isaac Lab's Go2 rsl_rl config: 512-256-128 ELU, init std 1.0, entropy 0.01, lr 1e-3 adaptive (KL 0.01),
clipped value loss, 5 epochs x 4 minibatches, 24 steps/env per iteration."""
import argparse, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "..", "common")]
from isaaclab.app import AppLauncher
from locorl.flags import add_flags, apply_flags

p = argparse.ArgumentParser()
p.add_argument("--envs", type=int, default=4096)
p.add_argument("--iters", type=int, default=1500)        # MORE iterations when resuming
p.add_argument("--horizon", type=int, default=24)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--run", default="rough")
p.add_argument("--resume", action="store_true")
p.add_argument("--save-every", type=int, default=50)
p.add_argument("--max-minutes", type=float, default=0, help="stop (and save) after this wall time; 0 = no limit")
add_flags(p); AppLauncher.add_app_launcher_args(p)
if not any("--headless" in x.option_strings for x in p._actions):   # Isaac Lab v3: headless by default, no flag
    p.add_argument("--headless", action="store_true")
a = p.parse_args()
app = AppLauncher(a).app

from locorl.trainer import train
from go2_locomotion.lab_env import Go2Env, Go2Cfg
from go2_locomotion.policy_cfg import PPO

cfg = Go2Cfg(); cfg.scene.num_envs = a.envs; cfg.seed = a.seed; apply_flags(cfg, a)
env = Go2Env(cfg)
PPO.lr = a.lr
train(env, cfg.observation_space, cfg.action_space, ROOT, a.run, iters=a.iters, horizon=a.horizon, seed=a.seed,
      resume=a.resume, save_every=a.save_every, max_minutes=a.max_minutes, ppo=PPO, smooth=10)
app.close()
