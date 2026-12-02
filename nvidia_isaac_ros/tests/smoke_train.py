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

# NaN recovery: a reward spike of NaN once must roll back, not poison the run
class NaNOnce(FakeLocoEnv):
    n = 0
    def step(self, a):
        o, r, te, tr, i = super().step(a); NaNOnce.n += 1
        if NaNOnce.n == 30: r = r.clone(); r[0] = float("nan")
        return o, r, te, tr, i
train(NaNOnce(episode_len=20), env.D, env.A, root, "t", iters=5, resume=True, log_every=100)
sd = torch.load(os.path.join(root, "policies/policy.pt"))
assert all(torch.isfinite(v).all() for v in sd.values()), "NaN leaked into the policy"

# quick runs never replace policy.pt; time limit stops early
before = os.path.getmtime(os.path.join(root, "policies/policy.pt"))
train(FakeLocoEnv(episode_len=20), env.D, env.A, root, "t_quick", iters=3, log_every=100)
assert os.path.getmtime(os.path.join(root, "policies/policy.pt")) == before and os.path.exists(os.path.join(root, "policies/t_quick.pt"))
import time; t = time.time(); train(FakeLocoEnv(episode_len=20), env.D, env.A, root, "t_lim", iters=10**6, max_minutes=0.05, log_every=10**9)
assert time.time() - t < 30, "max_minutes ignored"
print("SMOKE OK: NaN rollback, quick-run isolation, time limit")
