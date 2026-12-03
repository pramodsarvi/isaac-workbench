"""PPO settings shared by train.py and play.py (play must rebuild the same network to load policy.pt).
Isaac Lab Go2 rough rsl_rl config (UnitreeGo2RoughPPORunnerCfg): actor/critic 512-256-128 ELU, init noise std 1.0,
entropy 0.01, lr 1e-3 with adaptive KL 0.01, clip 0.2, 5 epochs x 4 minibatches, gamma 0.99, lambda 0.95."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 3, "common"))
from locorl.ppo import PPOCfg

PPO = PPOCfg(hidden=(512, 256, 128), init_std=1.0, lr=1e-3, entropy_coef=0.01, desired_kl=0.01, clipped_value_loss=True)
