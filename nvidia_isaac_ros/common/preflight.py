"""Run on the GPU box BEFORE training: python common/preflight.py <project_dir> [--headless]
Builds the project's Isaac Lab env with 4 envs, steps it with random actions and checks shapes/finite values.
Fails fast on the Isaac Lab API mismatches the (Mac-written, unrun) lab_env.py files are most likely to have."""
import argparse, importlib, os, sys
p = argparse.ArgumentParser(); p.add_argument("project"); p.add_argument("--steps", type=int, default=50)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from locorl.flags import add_flags, apply_flags; add_flags(p)
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(p)
if not any("--headless" in x.option_strings for x in p._actions):   # Isaac Lab v3: headless by default, no flag
    p.add_argument("--headless", action="store_true")
a = p.parse_args()
app = AppLauncher(a).app
root = os.path.abspath(a.project); here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(root, "src"), here]
import torch
PROJECTS = {"open_duck_mini_v2": ("open_duck_mini", "DuckWalkEnv", "DuckWalkCfg"),
            "navbot_en01": ("navbot_en01", "NavbotEnv", "NavbotCfg"),
            "microduck": ("microduck", "MicroduckEnv", "MicroduckCfg"),
            "go2_locomotion": ("go2_locomotion", "Go2Env", "Go2Cfg")}
pkg, env_cls, cfg_cls = PROJECTS[os.path.basename(root).split("_", 1)[1]]
m = importlib.import_module(f"{pkg}.lab_env"); cfg = getattr(m, cfg_cls)(); cfg.scene.num_envs = 4
apply_flags(cfg, a)
env = getattr(m, env_cls)(cfg); od = env.reset()[0]; o = od["policy"]
assert o.shape == (4, cfg.observation_space), o.shape
if hasattr(cfg, "critic_space"): assert od["critic"].shape == (4, cfg.critic_space), od["critic"].shape
for i in range(a.steps):
    o, r, te, tr, _ = env.step(torch.randn(4, cfg.action_space, device=env.device).clamp(-1, 1))
    assert all(torch.isfinite(x).all() for x in o.values()) and torch.isfinite(r).all(), f"non-finite at step {i}"
print(f"terrain level {env.terrain_level():.2f}, pushes/DR {'on' if getattr(cfg, 'dr_on', False) else 'off'}")
print(f"PREFLIGHT OK: obs {tuple(o['policy'].shape)} reward mean {r.mean():.3f}")
app.close()
