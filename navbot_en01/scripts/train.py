"""Headless PPO training of NavBot-EN01's balance + velocity policy in Isaac Lab.
    ./train.sh                       # = python scripts/train.py --headless
    python scripts/train.py --headless --envs 4096 --iters 1500
    python scripts/train.py --headless --resume          # continue from logs/<run>/state.pt
Writes logs/<run>/{state.pt,best.pt} and policies/policy.pt (+ export/)."""
import argparse, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--envs", type=int, default=2048)
p.add_argument("--iters", type=int, default=1000)        # MORE iterations when resuming
p.add_argument("--horizon", type=int, default=24)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--run", default="balance")
p.add_argument("--resume", action="store_true")
p.add_argument("--save-every", type=int, default=25)
AppLauncher.add_app_launcher_args(p)                     # adds --headless, --device, ...
a = p.parse_args()
app = AppLauncher(a).app

import torch
from navbot_en01.lab_env import NavbotEnv, NavbotCfg
from navbot_en01.ppo import ActorCritic, Normalizer, Policy, ppo_update, gae

torch.manual_seed(a.seed)
cfg = NavbotCfg(); cfg.scene.num_envs = a.envs; cfg.seed = a.seed
env = NavbotEnv(cfg)
dev = env.device
D, A = cfg.observation_space, cfg.action_space
net, norm = ActorCritic(D, A).to(dev), Normalizer(D).to(dev)
opt = torch.optim.Adam(net.parameters(), lr=a.lr)
logdir = os.path.join(ROOT, "logs", a.run); os.makedirs(logdir, exist_ok=True)
state_path, best_path = os.path.join(logdir, "state.pt"), os.path.join(logdir, "best.pt")
start, best = 0, -1e9
if a.resume and os.path.exists(state_path):
    st = torch.load(state_path, map_location=dev)
    net.load_state_dict(st["net"]); norm.load_state_dict(st["norm"]); opt.load_state_dict(st["opt"])
    start, best = st["it"] + 1, st["best"]; print(f"resumed at iter {start}", flush=True)

def save(path, it): torch.save({"net": net.state_dict(), "norm": norm.state_dict(), "opt": opt.state_dict(),
                                "it": it, "best": best}, path)

obs = env.reset()[0]["policy"]
ep_ret = torch.zeros(env.num_envs, device=dev); t0 = time.time()
for it in range(start, start + a.iters):
    O, Ac, LP, R, V, Dn, TB = [], [], [], [], [], [], []
    fin_rets, falls = [], 0
    for _ in range(a.horizon):
        norm.update(obs); o = norm(obs)
        with torch.no_grad():
            d = net.dist(o); act = d.sample(); lp = d.log_prob(act).sum(-1); v = net.value(o)
        nobs_d, rew, term, trunc, _ = env.step(act)
        nobs = nobs_d["policy"]
        done = (term | trunc).float()
        with torch.no_grad():   # bootstrap through time-outs (obs here is already post-reset; approximate with v)
            tb = 0.99 * v * (trunc & ~term).float()
        O.append(o); Ac.append(act); LP.append(lp); R.append(rew); V.append(v); Dn.append(done); TB.append(tb)
        ep_ret += rew
        if done.any(): fin_rets.append(ep_ret[done.bool()].clone()); falls += int(term.sum()); ep_ret[done.bool()] = 0
        obs = nobs
    with torch.no_grad(): last_v = net.value(norm(obs))
    R, V, Dn, TB = map(torch.stack, (R, V, Dn, TB))
    adv, ret = gae(R, V, last_v, Dn, TB)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    flat = lambda x: torch.stack(x).flatten(0, 1) if isinstance(x, list) else x.flatten(0, 1)
    st = ppo_update(net, opt, (flat(O), flat(Ac), flat(LP), adv.flatten(), ret.flatten()))
    mr = torch.cat(fin_rets).mean().item() if fin_rets else float("nan")
    if mr == mr and mr > best: best = mr; save(best_path, it)
    if it % 10 == 0:
        print(f"it {it:5d} ep_ret {mr:8.2f} falls {falls:5d} std {net.log_std.exp().mean():.3f} "
              f"pl {st['pl']:.3f} vl {st['vl']:.3f} {time.time()-t0:6.0f}s", flush=True)
    if it % a.save_every == 0: save(state_path, it)
save(state_path, it)
os.makedirs(os.path.join(ROOT, "policies"), exist_ok=True)
best_ck = torch.load(best_path, map_location=dev) if os.path.exists(best_path) else None
if best_ck: net.load_state_dict(best_ck["net"]); norm.load_state_dict(best_ck["norm"])
torch.save(Policy(net, norm).cpu().state_dict(), os.path.join(ROOT, "policies", "policy.pt"))
print("done; best ep_ret", best, flush=True)
app.close()
