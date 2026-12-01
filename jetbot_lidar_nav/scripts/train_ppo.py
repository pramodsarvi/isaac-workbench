"""PPO training on the batched 2D house env.   python train_ppo.py --iters 800"""
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import torch

from jetbot_nav.nav_env import NavEnv, OBS_DIM
from jetbot_nav.ppo import ActorCritic

p = argparse.ArgumentParser()
p.add_argument("--envs", type=int, default=2048)
p.add_argument("--horizon", type=int, default=64)
p.add_argument("--iters", type=int, default=800)
p.add_argument("--out", default=os.path.join(ROOT, "policies", "policy.pt"))
p.add_argument("--seed", type=int, default=0)
p.add_argument("--resume", nargs="?", const="auto", default=None,
               help="resume from a full training state (default file: <out dir>/train_state.pt)")
p.add_argument("--save-every", type=int, default=25, help="iterations between train_state.pt saves")
a = p.parse_args()

dev = "cuda"
torch.manual_seed(a.seed)
env = NavEnv(a.envs, dev, seed=a.seed)
net = ActorCritic().to(dev)
opt = torch.optim.Adam(net.parameters(), lr=3e-4)
gamma, lam, clip = 0.99, 0.95, 0.2
state_path = os.path.join(os.path.dirname(a.out), "train_state.pt")
start_it, best, ema = 0, -1, None
if a.resume:
    rp = state_path if a.resume == "auto" else a.resume
    st = torch.load(rp, map_location=dev)
    net.load_state_dict(st["net"])
    opt.load_state_dict(st["opt"])
    start_it, best, ema = st["it"] + 1, st["best"], st["ema"]
    torch.set_rng_state(st["rng_cpu"].cpu())
    print(f"resumed from {rp} at iteration {start_it} (best smoothed success {best:.3f})", flush=True)


def save_state(it):
    torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "it": it, "best": best, "ema": ema,
                "rng_cpu": torch.get_rng_state()}, state_path)


obs = env.reset_all()
t0 = time.time()
for it in range(start_it, start_it + a.iters):  # --iters = how many MORE iterations to run
    O, A, LP, R, D, V = [], [], [], [], [], []
    stats = {"success": 0., "collision": 0., "timeout": 0., "eps": 0.}
    for _ in range(a.horizon):
        with torch.no_grad():
            d = net.dist(obs)
            act = d.sample()
            lp = d.log_prob(act).sum(-1)
            val = net.vf(obs).squeeze(-1)
        nobs, rew, done, info = env.step(act)
        O.append(obs); A.append(act); LP.append(lp); R.append(rew); D.append(done.float()); V.append(val)
        for k in ("success", "collision", "timeout"):
            stats[k] += (info[k] * done).sum().item()
        stats["eps"] += done.sum().item()
        obs = nobs
    with torch.no_grad():
        last = net.vf(obs).squeeze(-1)
    adv = torch.zeros(a.horizon, a.envs, device=dev)
    g = 0
    for t in reversed(range(a.horizon)):
        nv = last if t == a.horizon - 1 else V[t + 1]
        delta = R[t] + gamma * nv * (1 - D[t]) - V[t]
        g = delta + gamma * lam * (1 - D[t]) * g
        adv[t] = g
    Vt = torch.stack(V)
    ret = adv + Vt
    O, A, LP = torch.stack(O).flatten(0, 1), torch.stack(A).flatten(0, 1), torch.stack(LP).flatten()
    advf, retf = adv.flatten(), ret.flatten()
    advf = (advf - advf.mean()) / (advf.std() + 1e-8)
    n = O.shape[0]
    for _ in range(5):
        perm = torch.randperm(n, device=dev)
        for mb in perm.chunk(16):
            d = net.dist(O[mb])
            lp = d.log_prob(A[mb]).sum(-1)
            ratio = (lp - LP[mb]).exp()
            pl = -torch.min(ratio * advf[mb], ratio.clamp(1 - clip, 1 + clip) * advf[mb]).mean()
            vl = 0.5 * (net.vf(O[mb]).squeeze(-1) - retf[mb]).pow(2).mean()
            loss = pl + 0.5 * vl - 0.002 * d.entropy().sum(-1).mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
    e = max(stats["eps"], 1)
    sr = stats["success"] / e
    ema = sr if ema is None else 0.9 * ema + 0.1 * sr   # smoothed success: robust checkpoint selection
    if it % 10 == 0 or it == start_it + a.iters - 1:
        print(f"it {it:4d} t={time.time()-t0:5.0f}s success={sr:.2f} collision={stats['collision']/e:.2f} "
              f"timeout={stats['timeout']/e:.2f} rew/step={torch.stack(R).mean():.3f} std={net.log_std.exp().mean():.2f}",
              flush=True)
    if it % a.save_every == 0:
        save_state(it)
    if ema > best and it > 20:
        best = ema
        torch.save({"actor": net.pi.state_dict(), "log_std": net.log_std.data, "obs_dim": OBS_DIM}, a.out)
save_state(it)
torch.save({"actor": net.pi.state_dict(), "log_std": net.log_std.data, "obs_dim": OBS_DIM}, a.out.replace(".pt", "_last.pt"))
print("best success", best)
