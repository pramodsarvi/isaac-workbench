"""Env-agnostic PPO training loop shared by the locomotion projects (open_duck_mini, navbot_en01).
env contract (Isaac Lab DirectRLEnv-like, torch tensors): reset()->({"policy": obs},_), step(a)->(({"policy": obs}),rew,term,trunc,_),
attrs num_envs, device."""
import math, os, signal, time
import torch
from .ppo import ActorCritic, Normalizer, Policy, ppo_update, gae


def train(env, obs_dim, act_dim, root, run, iters=1000, horizon=24, lr=3e-4, seed=0, resume=False,
          save_every=25, log_every=10, hooks=None, max_minutes=0):
    """Returns best mean episode return. Writes <root>/logs/<run>/{state,best}.pt and <root>/policies/policy.pt."""
    torch.manual_seed(seed); dev = env.device
    net, norm = ActorCritic(obs_dim, act_dim).to(dev), Normalizer(obs_dim).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    logdir = os.path.join(root, "logs", run); os.makedirs(logdir, exist_ok=True)
    state_path, best_path = os.path.join(logdir, "state.pt"), os.path.join(logdir, "best.pt")
    start, best = 0, -1e9
    if resume and os.path.exists(state_path):
        st = torch.load(state_path, map_location=dev)
        net.load_state_dict(st["net"]); norm.load_state_dict(st["norm"]); opt.load_state_dict(st["opt"])
        start, best = st["it"] + 1, st["best"]; print(f"resumed at iter {start}", flush=True)

    def save(path, it):
        torch.save({"net": net.state_dict(), "norm": norm.state_dict(), "opt": opt.state_dict(), "it": it, "best": best}, path)

    stop = {"flag": False}
    def _stop(sig, _):
        print(f"signal {sig}: saving and stopping after this iteration", flush=True); stop["flag"] = True
    for sg in (signal.SIGTERM, signal.SIGINT):
        try: signal.signal(sg, _stop)
        except ValueError: pass          # not main thread
    nan_strikes = 0
    obs = env.reset()[0]["policy"]
    ep_ret = torch.zeros(env.num_envs, device=dev); t0 = time.time(); it = start
    for it in range(start, start + iters):
        O, Ac, LP, R, V, Dn, TB = [], [], [], [], [], [], []
        fin_rets, falls, n_bad = [], 0, 0
        for _ in range(horizon):
            norm.update(obs); o = norm(obs)
            with torch.no_grad():
                d = net.dist(o); act = d.sample(); lp = d.log_prob(act).sum(-1); v = net.value(o)
            nobs_d, rew, term, trunc, _ = env.step(act)
            nobs = nobs_d["policy"]; done = (term | trunc).float()
            if not (torch.isfinite(rew).all() and torch.isfinite(nobs).all()):   # physics blow-up in some envs
                bad_env = ~(torch.isfinite(rew) & torch.isfinite(nobs).all(-1)); n_bad += int(bad_env.sum())
                rew = torch.nan_to_num(rew, 0.0, 0.0, 0.0); nobs = torch.nan_to_num(nobs, 0.0, 0.0, 0.0)
            with torch.no_grad():   # bootstrap through time-outs; DirectRLEnv gives no final obs, so approximate with V(s_t)
                tb = 0.99 * v * (trunc & ~term).float()
            O.append(o); Ac.append(act); LP.append(lp); R.append(rew); V.append(v); Dn.append(done); TB.append(tb)
            ep_ret += rew
            if done.any():
                fin_rets.append(ep_ret[done.bool()].clone()); falls += int(term.sum()); ep_ret[done.bool()] = 0
            obs = nobs
        with torch.no_grad(): last_v = net.value(norm(obs))
        R, V, Dn, TB = map(torch.stack, (R, V, Dn, TB))
        adv, ret = gae(R, V, last_v, Dn, TB)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        flat = lambda x: torch.stack(x).flatten(0, 1)
        try:
            st = ppo_update(net, opt, (flat(O), flat(Ac), flat(LP), adv.flatten(), ret.flatten()))
        except ValueError:             # torch.distributions rejects NaN params
            st = {"pl": float("nan"), "vl": float("nan")}
        if n_bad: print(f"iter {it}: {n_bad} non-finite env steps zeroed (check physics/reset)", flush=True)
        bad = not all(math.isfinite(x) for x in st.values()) or not all(torch.isfinite(p_).all() for p_ in net.parameters())
        if bad:   # NaN/Inf: roll back to the last good state, halve lr; give up after 5 strikes
            nan_strikes += 1
            print(f"non-finite update at iter {it} (strike {nan_strikes}); rolling back, lr /= 2", flush=True)
            if nan_strikes > 5: raise RuntimeError("training diverged 5 times; lower --lr or check rewards/obs")
            if os.path.exists(state_path):
                ck = torch.load(state_path, map_location=dev); net.load_state_dict(ck["net"]); norm.load_state_dict(ck["norm"])
            for g in opt.param_groups: g["lr"] *= 0.5
            obs = env.reset()[0]["policy"]; ep_ret.zero_(); continue
        mr = torch.cat(fin_rets).mean().item() if fin_rets else float("nan")
        if mr == mr and mr > best: best = mr; save(best_path, it)
        if hooks: hooks(it, mr, falls)
        if it % log_every == 0:
            print(f"it {it:5d} ep_ret {mr:8.2f} falls {falls:5d} std {net.log_std.exp().mean():.3f} "
                  f"pl {st['pl']:.3f} vl {st['vl']:.3f} {time.time()-t0:6.0f}s", flush=True)
        if it % save_every == 0: save(state_path, it)
        if stop["flag"] or (max_minutes and time.time() - t0 > 60 * max_minutes):
            print(f"stopping at iter {it}", flush=True); break
    save(state_path, it)
    os.makedirs(os.path.join(root, "policies"), exist_ok=True)
    if os.path.exists(best_path):
        ck = torch.load(best_path, map_location=dev); net.load_state_dict(ck["net"]); norm.load_state_dict(ck["norm"])
    sd = Policy(net, norm).cpu().state_dict()
    torch.save(sd, os.path.join(root, "policies", f"{run}.pt"))
    if not run.endswith("_quick"):     # a quick sanity run never replaces the deployable policy
        torch.save(sd, os.path.join(root, "policies", "policy.pt"))
    print("done; best ep_ret", best, flush=True)
    return best
