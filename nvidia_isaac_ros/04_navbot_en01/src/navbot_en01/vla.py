"""Language-commanded VLA glue for navbot_en01 (thin: everything shared lives in ../../common/vla_cmd).
The VLA outputs a body velocity command; the existing RL walking policy (policies/balance_v3.pt) is NOT replaced.
SPEC limits mirror the RL training command ranges: vx +-0.4 m/s, yaw +-1.5 rad/s, leg length 0.045..0.085 m (`NavbotCfg.cmd_range`); no vy (wheel-legged, non-holonomic).
UNRUN in Isaac: make_lab_env is written against Isaac Lab, never executed."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "..", "common"))
from vla_cmd.spec import RobotSpec

BASE_BODY = "base"          # articulation root link the camera is mounted on (UNVERIFIED against the imported USD)
SPEC = RobotSpec("navbot_en01", vx_fwd=0.4, vx_back=0.4, vy=0.0, yaw=1.5, env_layout=("vx", "yaw", 0.065))


def set_cmd(env, env_cmd):
    """Write the (physical) command into the RL env, which tracks it as in training."""
    import torch
    env.cmd[:] = torch.as_tensor(env_cmd, dtype=torch.float32, device=env.device)


def make_lab_env(args, spec=SPEC):
    """Isaac Lab env (1 env, flat ground) + RL policy wrapped as a vla_cmd rollout env. Call after AppLauncher started."""
    import torch
    sys.path.insert(0, os.path.join(ROOT, "src"))
    from navbot_en01.lab_env_v3 import NavbotV3Env, NavbotV3Cfg
    from locorl.ppo import ActorCritic, Normalizer, Policy, PPOCfg
    from vla_cmd.lab_env import LabVlaEnv, add_scene_extras
    cfg = NavbotV3Cfg(); cfg.scene.num_envs = 1; cfg.episode_length_s = 1e4
    cfg.disable_terrain()                              # balls on a flat plane
    add_scene_extras(cfg, spec, BASE_BODY)
    env = NavbotV3Env(cfg); D, A = cfg.observation_space, cfg.action_space
    pol = Policy(ActorCritic(D, A, PPOCfg().hidden), Normalizer(D))
    pol.load_state_dict(torch.load(args.rl_policy or os.path.join(ROOT, "policies/balance_v3.pt"), map_location="cpu"))
    pol.to(env.device).eval()
    return LabVlaEnv(env, spec, pol, set_cmd)
