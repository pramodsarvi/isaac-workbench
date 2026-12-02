"""CPU smoke test of the shared training loop (no Isaac Sim): trains on FakeLocoEnv, checks learning, resume and export.
    python tests/smoke_train.py          (needs only torch + numpy)"""
import os, sys, tempfile, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from locorl.fake_env import FakeLocoEnv
from locorl.trainer import train
from locorl.ppo import ActorCritic, Normalizer, Policy

root = tempfile.mkdtemp(); env = FakeLocoEnv(episode_len=20)
first = []; train(env, env.D, env.A, root, "t", iters=2, hooks=lambda i, m, f: first.append(m), log_every=1)
best = train(FakeLocoEnv(episode_len=20), env.D, env.A, root, "t", iters=120, resume=True, log_every=40)
assert best > first[-1] + 1.5, f"no learning: {first[-1]} -> {best}"
pol = Policy(ActorCritic(env.D, env.A), Normalizer(env.D)); pol.load_state_dict(torch.load(os.path.join(root, "policies/policy.pt")))
torch.jit.script(pol.eval()); assert os.path.exists(os.path.join(root, "logs/t/state.pt"))
print("SMOKE OK: return", round(first[-1], 2), "->", round(best, 2))
