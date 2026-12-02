"""Run/inspect a trained policy.  python scripts/play.py --headless --steps 500   (add --cmd 0.15 0 0)
Prints mean forward speed and fall rate; drop --headless for the viewport. Also exports TorchScript/ONNX."""
import argparse, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "..", "common"))
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser()
p.add_argument("--policy", default=os.path.join(ROOT, "policies/policy.pt"))
p.add_argument("--envs", type=int, default=64); p.add_argument("--steps", type=int, default=500)
p.add_argument("--cmd", type=float, nargs=3, default=[0.15, 0.0, 0.0])
p.add_argument("--export", action="store_true")
from locorl.flags import add_flags, apply_flags; add_flags(p)
AppLauncher.add_app_launcher_args(p); a = p.parse_args()
app = AppLauncher(a).app
import torch
from open_duck_mini.lab_env import DuckWalkEnv, DuckWalkCfg
from open_duck_mini.ppo import ActorCritic, Normalizer, Policy

cfg = DuckWalkCfg(); cfg.scene.num_envs = a.envs; cfg.episode_length_s = 1e4; apply_flags(cfg, a)
env = DuckWalkEnv(cfg); D, A = cfg.observation_space, cfg.action_space
pol = Policy(ActorCritic(D, A), Normalizer(D)); pol.load_state_dict(torch.load(a.policy)); pol.to(env.device).eval()
obs = env.reset()[0]["policy"]; vx, falls = [], 0
for _ in range(a.steps):
    env.cmd[:] = torch.tensor(a.cmd, device=env.device)
    with torch.no_grad(): act = pol(obs)
    o, _, term, _, _ = env.step(act); obs = o["policy"]
    vx.append(env.robot.data.root_lin_vel_b[:, 0].mean().item()); falls += int(term.sum())
print(f"terrain level {env.terrain_level():.2f}  " if hasattr(env, "terrain_level") else "", end="")
print(f"cmd {a.cmd}  mean vx {sum(vx)/len(vx):.3f}  falls {falls} over {a.steps*a.envs} env-steps", flush=True)
if a.export:
    pol.cpu(); ex = os.path.join(ROOT, "policies/export"); os.makedirs(ex, exist_ok=True)
    torch.jit.script(pol).save(os.path.join(ex, "policy.ts.pt"))
    try: torch.onnx.export(pol, torch.zeros(1, D), os.path.join(ex, "policy.onnx"), input_names=["obs"], output_names=["action"])
    except Exception as e: print("onnx export skipped:", e)
    print("exported to", ex)
app.close()
