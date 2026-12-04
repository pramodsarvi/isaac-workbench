"""Language-commanded VLA glue for microduck (thin: everything shared lives in ../../common/vla_cmd).
The VLA outputs a body velocity command; the existing RL walking policy (policies/policy.pt) is NOT replaced.
SPEC limits mirror the RL training command ranges: vx +-0.4 m/s, vy +-0.3 m/s, yaw +-1.0 rad/s (`VelTaskCfg`).
UNRUN in Isaac: make_lab_env is written against Isaac Lab, never executed."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "..", "common"))
from vla_cmd.spec import RobotSpec

BASE_BODY = "trunk_base"          # articulation root link the camera is mounted on (UNVERIFIED against the imported USD)
SPEC = RobotSpec("microduck", vx_fwd=0.4, vx_back=0.4, vy=0.3, yaw=1.0, env_layout=("vx", "vy", "yaw"))


def set_cmd(env, env_cmd):
    """Write the (physical) command into the RL env, which tracks it as in training."""
    import torch
    env.cmds.twist[:] = torch.as_tensor(env_cmd, dtype=torch.float32, device=env.device)
    env.cmds.standing[:] = False; env.cmds.t_twist[:] = 1e9; env.cmds.head[:] = 0   # hold the command, no resampling


def make_lab_env(args, spec=SPEC):
    """Isaac Lab env (1 env, flat ground) + RL policy wrapped as a vla_cmd rollout env. Call after AppLauncher started."""
    import torch
    sys.path.insert(0, os.path.join(ROOT, "src"))
    from microduck.lab_env import MicroduckEnv, MicroduckCfg
    from locorl.ppo import ActorCritic, Normalizer, Policy
    from vla_cmd.lab_env import LabVlaEnv, add_scene_extras
    cfg = MicroduckCfg(); cfg.scene.num_envs = 1; cfg.episode_length_s = 1e4
    cfg.disable_terrain()                              # balls on a flat plane
    add_scene_extras(cfg, spec, BASE_BODY)
    env = MicroduckEnv(cfg); D, A = cfg.observation_space, cfg.action_space
    pol = Policy(ActorCritic(D, A, (512, 256, 128), cfg.critic_space), Normalizer(D))
    pol.load_state_dict(torch.load(args.rl_policy or os.path.join(ROOT, "policies/policy.pt"), map_location="cpu"))
    pol.to(env.device).eval()
    return LabVlaEnv(env, spec, pol, set_cmd)
