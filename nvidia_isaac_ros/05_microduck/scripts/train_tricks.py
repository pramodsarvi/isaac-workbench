"""Headless PPO training of Microduck tricks (motion imitation of src/microduck/tricks.py) in Isaac Lab.
    python scripts/train_tricks.py --headless --envs 4096 --iters 2000
    python scripts/train_tricks.py --headless --resume              # continue from logs/<run>/state.pt
Same physics/DR as walking (REAL XL330 PD, 3-6 step delay, friction/mass/armature DR, pushes, CoM curricula) so the
policy is trained for the real robot. One policy for all tricks (trick id + phase + reference are observations).
Watch the log extras: joint (pose tracking, -> 1), height, upright, feet (both planted, -> 1), still."""
import argparse, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "..", "common")]
from isaaclab.app import AppLauncher
from locorl.flags import add_flags, apply_flags

p = argparse.ArgumentParser()
p.add_argument("--envs", type=int, default=4096)
p.add_argument("--iters", type=int, default=2000)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--run", default="tricks")
p.add_argument("--resume", action="store_true")
p.add_argument("--save-every", type=int, default=50)
p.add_argument("--max-minutes", type=float, default=0)
add_flags(p); AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
app = AppLauncher(a).app

from locorl.ppo import PPOCfg
from locorl.trainer import train
from microduck.lab_env import MicroduckTrickEnv, MicroduckTrickCfg

PPO = PPOCfg(hidden=(512, 256, 128), init_std=0.5, lr=a.lr, entropy_coef=0.005, desired_kl=0.01, clipped_value_loss=True)
cfg = MicroduckTrickCfg(); cfg.scene.num_envs = a.envs; cfg.seed = a.seed; apply_flags(cfg, a)
env = MicroduckTrickEnv(cfg)
print(f"[tricks] {len(cfg.trick.tricks)} tricks: {', '.join(cfg.trick.tricks)}; obs {cfg.observation_space}, critic {cfg.critic_space}", flush=True)
train(env, cfg.observation_space, cfg.action_space, ROOT, a.run, iters=a.iters, horizon=24, seed=a.seed,
      resume=a.resume, save_every=a.save_every, max_minutes=a.max_minutes, critic_dim=cfg.critic_space, ppo=PPO,
      deploy_as=None)                                   # never overwrite the walking policy (policies/policy.pt)
app.close()
