"""Run on the GPU box BEFORE training: python common/preflight.py <project_dir> [--headless]
Builds the project's Isaac Lab env with 4 envs, steps it with random actions and checks shapes/finite values.
Fails fast on the Isaac Lab API mismatches the (Mac-written, unrun) lab_env.py files are most likely to have."""
import argparse, importlib, os, sys
p = argparse.ArgumentParser(); p.add_argument("project"); p.add_argument("--steps", type=int, default=50); p.add_argument("--no-contacts", action="store_true")
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(p); a = p.parse_args(); app = AppLauncher(a).app
root = os.path.abspath(a.project); here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(root, "src"), here]
import torch
pkg = os.path.basename(root).split("_", 1)[1]
env_cls, cfg_cls = {"micro_duck": ("DuckWalkEnv", "DuckWalkCfg"), "navbot_en01": ("NavbotEnv", "NavbotCfg")}[pkg]
m = importlib.import_module(f"{pkg}.lab_env"); cfg = getattr(m, cfg_cls)(); cfg.scene.num_envs = 4
if a.no_contacts and hasattr(cfg, "disable_contacts"): cfg.disable_contacts()
env = getattr(m, env_cls)(cfg); o = env.reset()[0]["policy"]
assert o.shape == (4, cfg.observation_space), o.shape
for i in range(a.steps):
    o, r, te, tr, _ = env.step(torch.randn(4, cfg.action_space, device=env.device).clamp(-1, 1))
    assert torch.isfinite(o["policy"]).all() and torch.isfinite(r).all(), f"non-finite at step {i}"
print(f"PREFLIGHT OK: obs {tuple(o['policy'].shape)} reward mean {r.mean():.3f}")
app.close()
