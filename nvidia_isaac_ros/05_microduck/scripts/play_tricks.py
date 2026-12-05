"""Evaluate / watch a trained trick policy:  python scripts/play_tricks.py --headless [--trick dance] [--export]
For each trick (or one): joint rms error vs reference, trunk height error, falls, mean |trunk xy drift|.
Deploying: obs = walking obs (zero commands) + trick one-hot + phase + next reference; target = HOME + reference + action.
--export writes TorchScript/ONNX to policies/export_tricks/ (input: actor obs, output: 14 residual joint offsets)."""
import argparse, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "..", "common")]
from isaaclab.app import AppLauncher
from locorl.flags import add_flags, apply_flags
p = argparse.ArgumentParser()
p.add_argument("--policy", default=os.path.join(ROOT, "policies/tricks.pt"))
p.add_argument("--trick", help="one trick (default: all)")
p.add_argument("--envs", type=int, default=64); p.add_argument("--seconds", type=float, default=10.0)
p.add_argument("--export", action="store_true")
add_flags(p); AppLauncher.add_app_launcher_args(p); a = p.parse_args()
app = AppLauncher(a).app
import torch
from locorl.ppo import ActorCritic, Normalizer, Policy
from microduck.lab_env import MicroduckTrickEnv, MicroduckTrickCfg

cfg = MicroduckTrickCfg(); cfg.scene.num_envs = a.envs; cfg.episode_length_s = 1e4; apply_flags(cfg, a)
env = MicroduckTrickEnv(cfg); D, A = cfg.observation_space, cfg.action_space
pol = Policy(ActorCritic(D, A, (512, 256, 128), cfg.critic_space), Normalizer(D))
pol.load_state_dict(torch.load(a.policy, map_location="cpu")); pol.to(env.device).eval()
steps = int(a.seconds / env.step_dt)
for name in ([a.trick] if a.trick else list(cfg.trick.tricks)):
    obs = env.reset()[0]["policy"]; env.tricks.force(name); obs = env._get_observations()["policy"]
    jerr, zerr, falls, x0 = [], [], 0, env.robot.data.root_pos_w[:, :2].clone()
    for _ in range(steps):
        with torch.no_grad(): act = pol(obs)
        o, _, term, _, _ = env.step(act); obs = o["policy"]; falls += int(term.sum())
        d = env.robot.data; q_ref, _, z_ref = env.tricks.reference()
        jerr.append(((d.joint_pos[:, env.j] - env.home - q_ref) ** 2).mean(-1).sqrt().mean())
        zerr.append((d.root_pos_w[:, 2] - env.terrain.env_origins[:, 2] - env.z_stand - z_ref).abs().mean())
    drift = (env.robot.data.root_pos_w[:, :2] - x0).norm(dim=-1).mean()
    print(f"[tricks] {name:12s} joint rms {torch.stack(jerr).mean():.3f} rad  height err {1000*torch.stack(zerr).mean():5.1f} mm  "
          f"drift {100*drift:4.1f} cm  falls {falls}/{a.envs}", flush=True)
if a.export:
    pol.cpu(); ex = os.path.join(ROOT, "policies/export_tricks"); os.makedirs(ex, exist_ok=True)
    torch.jit.script(pol).save(os.path.join(ex, "tricks.ts.pt"))
    try: torch.onnx.export(pol, torch.zeros(1, D), os.path.join(ex, "tricks.onnx"), input_names=["obs"], output_names=["action"])
    except Exception as e: print("onnx export skipped:", e)
    print("exported to", ex)
app.close()
