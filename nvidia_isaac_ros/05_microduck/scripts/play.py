"""Run/inspect a trained Microduck policy.  python scripts/play.py --headless --steps 500 --cmd 0.2 0 0 [--export]
Prints mean velocity vs command and falls. Drop --headless for the viewport. --export writes TorchScript/ONNX
(input: 61 actor obs in upstream order, output: 14 joint offsets from HOME, see src/microduck/model.py ACTUATED)."""
import argparse, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "..", "common")]
from isaaclab.app import AppLauncher
from locorl.flags import add_flags, apply_flags
p = argparse.ArgumentParser()
p.add_argument("--policy", default=os.path.join(ROOT, "policies/policy.pt"))
p.add_argument("--envs", type=int, default=64); p.add_argument("--steps", type=int, default=500)
p.add_argument("--cmd", type=float, nargs=3, default=[0.2, 0.0, 0.0])
p.add_argument("--export", action="store_true")
add_flags(p); AppLauncher.add_app_launcher_args(p); a = p.parse_args()
app = AppLauncher(a).app
import torch
from locorl.ppo import ActorCritic, Normalizer, Policy
from microduck.lab_env import MicroduckEnv, MicroduckCfg

cfg = MicroduckCfg(); cfg.scene.num_envs = a.envs; cfg.episode_length_s = 1e4; apply_flags(cfg, a)
env = MicroduckEnv(cfg); D, A = cfg.observation_space, cfg.action_space
pol = Policy(ActorCritic(D, A, (512, 256, 128), cfg.critic_space), Normalizer(D))
pol.load_state_dict(torch.load(a.policy, map_location="cpu")); pol.to(env.device).eval()
cmd = torch.tensor(a.cmd, device=env.device)
obs = env.reset()[0]["policy"]; v, falls = [], 0
for _ in range(a.steps):
    env.cmds.twist[:] = cmd; env.cmds.standing[:] = False; env.cmds.t_twist[:] = 1e9; env.cmds.head[:] = 0
    with torch.no_grad(): act = pol(obs)
    o, _, term, _, _ = env.step(act); obs = o["policy"]
    d = env.robot.data
    v.append(torch.stack([d.root_lin_vel_b[:, 0], d.root_lin_vel_b[:, 1], d.root_ang_vel_b[:, 2]], -1).mean(0))
    falls += int(term.sum())
v = torch.stack(v).mean(0).tolist()
print(f"cmd {a.cmd}  mean (vx, vy, wz) ({v[0]:.3f}, {v[1]:.3f}, {v[2]:.3f})  falls {falls} over {a.steps*a.envs} env-steps", flush=True)
if a.export:
    pol.cpu(); ex = os.path.join(ROOT, "policies/export"); os.makedirs(ex, exist_ok=True)
    torch.jit.script(pol).save(os.path.join(ex, "policy.ts.pt"))
    try: torch.onnx.export(pol, torch.zeros(1, D), os.path.join(ex, "policy.onnx"), input_names=["obs"], output_names=["action"])
    except Exception as e: print("onnx export skipped:", e)
    print("exported to", ex)
app.close()
