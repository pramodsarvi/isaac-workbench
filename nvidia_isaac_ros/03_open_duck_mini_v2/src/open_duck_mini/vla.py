"""Language-commanded VLA glue for open_duck_mini_v2 (thin: everything shared lives in ../../common/vla_cmd).
The VLA outputs a body velocity command; the existing RL walking policy (policies/policy.pt) is NOT replaced.
SPEC limits mirror the RL training command ranges: vx -0.15..0.25 m/s, vy +-0.1 m/s, yaw +-0.8 rad/s (`DuckWalkCfg.cmd_range`).
UNRUN in Isaac: make_lab_env is written against Isaac Lab, never executed."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "..", "common"))
from vla_cmd.spec import RobotSpec

BASE_BODY = "trunk_assembly"          # articulation root link the camera is mounted on (UNVERIFIED against the imported USD)
SPEC = RobotSpec("open_duck_mini_v2", vx_fwd=0.25, vx_back=0.15, vy=0.1, yaw=0.8, env_layout=("vx", "vy", "yaw"))


def set_cmd(env, env_cmd):
    """Write the (physical) command into the RL env, which tracks it as in training."""
    import torch
    env.cmd[:] = torch.as_tensor(env_cmd, dtype=torch.float32, device=env.device)


def make_lab_env(args, spec=SPEC):
    """Isaac Lab env (1 env, flat ground) + RL policy wrapped as a vla_cmd rollout env. Call after AppLauncher started."""
    import torch
    sys.path.insert(0, os.path.join(ROOT, "src"))
    from open_duck_mini.lab_env import DuckWalkEnv, DuckWalkCfg
    from open_duck_mini.ppo import ActorCritic, Normalizer, Policy
    from vla_cmd.lab_env import LabVlaEnv, add_scene_extras
    cfg = DuckWalkCfg(); cfg.scene.num_envs = 1; cfg.episode_length_s = 1e4
    cfg.disable_terrain()                              # balls on a flat plane
    add_scene_extras(cfg, spec, BASE_BODY)
    env = DuckWalkEnv(cfg); D, A = cfg.observation_space, cfg.action_space
    pol = Policy(ActorCritic(D, A), Normalizer(D))
    pol.load_state_dict(torch.load(args.rl_policy or os.path.join(ROOT, "policies/policy.pt"), map_location="cpu"))
    pol.to(env.device).eval()
    return LabVlaEnv(env, spec, pol, set_cmd)
