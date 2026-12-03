"""Evaluate a trained navbot policy on Isaac Lab v3 / PhysX over a set of commands (nominal: flat, no noise).
Run from ~/IsaacLab: uv run --extra isaacsim python <this file> [--policy policies/balance_v3.pt] [--export]
Per command: mean vx / yaw rate vs command, mean tilt, falls (terminations), mean |lateral vel|, and the mean |knee error| vs the
four-bar table (loop check under dynamics)."""
import argparse, math, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "..", "common"))
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser()
p.add_argument("--policy", default=os.path.join(ROOT, "policies/balance_v3.pt"))
p.add_argument("--envs", type=int, default=256); p.add_argument("--steps", type=int, default=1000)
p.add_argument("--export", action="store_true"); p.add_argument("--flat", action="store_true", help="evaluate on flat ground")
AppLauncher.add_app_launcher_args(p); a = p.parse_args()
app = AppLauncher(a).app
import torch
from navbot_en01.lab_env_v3 import NavbotV3Env, NavbotV3Cfg
from locorl.ppo import ActorCritic, Normalizer, Policy, PPOCfg

cfg = NavbotV3Cfg(); cfg.scene.num_envs = a.envs; cfg.episode_length_s = 1e4
if a.flat: cfg.disable_terrain()
env = NavbotV3Env(cfg); D, A = cfg.observation_space, cfg.action_space
pol = Policy(ActorCritic(D, A, PPOCfg().hidden), Normalizer(D)); pol.load_state_dict(torch.load(a.policy)); pol.to(env.device).eval()
CMDS = [(0, 0, 0.065), (0.2, 0, 0.065), (-0.2, 0, 0.065), (0.4, 0, 0.065), (0, 1.0, 0.065), (0.2, 0, 0.045), (0.2, 0, 0.085)]
print(f"{'cmd (vx, yaw, L)':24s} {'vx':>7s} {'yaw':>7s} {'tilt°':>6s} {'|vy|':>6s} {'falls':>6s} {'knee err°':>9s} {'hip err°':>8s}")
for c in CMDS:
    env.reset(); obs = env.reset()[0]["policy"]; ct = torch.tensor(c, device=env.device)
    env.cmd[:] = ct; env.episode_length_buf[:] = 0
    vx, wz, tilt, vy, kerr, herr, falls = [], [], [], [], [], [], 0
    for i in range(a.steps):
        env.cmd[:] = ct                                           # reset() inside step() resamples; pin the command
        with torch.no_grad(): act = pol(obs)
        o, _, term, _, _ = env.step(act); obs = o["policy"]; falls += int(term.sum())
        if i < 100: continue                                      # skip settling
        d = env.robot.data; g = d.projected_gravity_b.torch
        vx.append(d.root_lin_vel_b.torch[:, 0].mean().item()); wz.append(d.root_ang_vel_b.torch[:, 2].mean().item())
        vy.append(d.root_lin_vel_b.torch[:, 1].abs().mean().item()); tilt.append(torch.rad2deg(torch.acos((-g[:, 2]).clamp(-1, 1))).mean().item())
        herr.append(torch.rad2deg((d.joint_pos.torch[:, env.hip_idx] - env.hip_tgt).abs()).mean().item())
        _, knee_tab, _, _ = env.tab.joints_for_length(env.cmd[:, 2])
        kerr.append(torch.rad2deg((d.joint_pos.torch[:, env.knee_idx] - knee_tab[:, None]).abs()).mean().item())
    m = lambda x: sum(x) / len(x)
    print(f"({c[0]:5.2f}, {c[1]:4.1f}, {c[2]:.3f})   {m(vx):7.3f} {m(wz):7.3f} {m(tilt):6.2f} {m(vy):6.3f} {falls:6d} {m(kerr):9.2f} {m(herr):8.2f}", flush=True)
if a.export:
    pol.cpu(); ex = os.path.join(ROOT, "policies/export"); os.makedirs(ex, exist_ok=True)
    torch.jit.script(pol).save(os.path.join(ex, "policy_v3.ts.pt"))
    try: torch.onnx.export(pol, torch.zeros(1, D), os.path.join(ex, "policy_v3.onnx"), input_names=["obs"], output_names=["action"])
    except Exception as e: print("onnx export skipped:", e)
    print("exported to", ex)
app.close()
