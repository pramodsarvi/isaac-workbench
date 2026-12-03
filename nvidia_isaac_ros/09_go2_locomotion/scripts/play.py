"""Run/inspect a trained policy.  python scripts/play.py --headless --steps 500 --cmd 0.5 0 0   (--cmd vx vy yaw_rate)
Prints mean tracking error and falls; drop --headless for the viewport. --export writes TorchScript + ONNX to
policies/export/ (input obs[1,48] in task.OBS_LAYOUT order, output action[1,12] in robot.JOINTS order;
joint target = default pose + 0.25 * action)."""
import argparse, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "..", "common")]
from isaaclab.app import AppLauncher
from locorl.flags import add_flags, apply_flags
p = argparse.ArgumentParser()
p.add_argument("--policy", default=os.path.join(ROOT, "policies/policy.pt"))
p.add_argument("--envs", type=int, default=64); p.add_argument("--steps", type=int, default=500)
p.add_argument("--cmd", type=float, nargs=3, default=[0.5, 0.0, 0.0])
p.add_argument("--export", action="store_true")
add_flags(p); AppLauncher.add_app_launcher_args(p)
if not any("--headless" in x.option_strings for x in p._actions):   # Isaac Lab v3: headless by default, no flag
    p.add_argument("--headless", action="store_true")
a = p.parse_args()
app = AppLauncher(a).app
import torch
from locorl.ppo import ActorCritic, Normalizer, Policy
from go2_locomotion.lab_env import Go2Env, Go2Cfg
from go2_locomotion.policy_cfg import PPO
from go2_locomotion import robot as R, task as T

cfg = Go2Cfg(); cfg.scene.num_envs = a.envs; cfg.episode_length_s = 1e4; apply_flags(cfg, a)
cfg.task.resample_s = 1e9                                       # hold the given command
env = Go2Env(cfg); D, A = cfg.observation_space, cfg.action_space
pol = Policy(ActorCritic(D, A, PPO.hidden), Normalizer(D)); pol.load_state_dict(torch.load(a.policy, map_location="cpu"))
pol.to(env.device).eval()
obs = env.reset()[0]["policy"]; cmd = torch.tensor(a.cmd, device=env.device)
ev, ew, falls = [], [], 0
for _ in range(a.steps):
    env.cmds.cmd[:] = cmd
    with torch.no_grad(): act = pol(obs)
    o, _, term, _, _ = env.step(act); obs = o["policy"]
    ev.append((env._d("root_lin_vel_b")[:, :2] - cmd[:2]).norm(dim=-1).mean().item())
    ew.append((env._d("root_ang_vel_b")[:, 2] - cmd[2]).abs().mean().item()); falls += int(term.sum())
print(f"terrain level {env.terrain_level():.2f}  cmd {a.cmd}  |v_xy err| {sum(ev)/len(ev):.3f} m/s  "
      f"|wz err| {sum(ew)/len(ew):.3f} rad/s  falls {falls} over {a.steps*a.envs} env-steps", flush=True)
if a.export:
    pol.cpu(); ex = os.path.join(ROOT, "policies/export"); os.makedirs(ex, exist_ok=True)
    torch.jit.script(pol).save(os.path.join(ex, "policy.ts.pt"))
    try: torch.onnx.export(pol, torch.zeros(1, D), os.path.join(ex, "policy.onnx"), input_names=["obs"], output_names=["action"])
    except Exception as e: print("onnx export skipped:", e)
    json.dump({"obs_layout": T.OBS_LAYOUT, "joints": list(R.JOINTS), "default_pos": R.DEFAULT_POS,
               "action_scale": R.ACTION_SCALE, "kp": R.KP, "kd": R.KD, "policy_hz": 1 / cfg.task.dt},
              open(os.path.join(ex, "policy_io.json"), "w"), indent=1)
    print("exported to", ex)
app.close()
