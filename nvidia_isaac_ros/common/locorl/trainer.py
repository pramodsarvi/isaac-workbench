"""Env-agnostic PPO training loop shared by the locomotion projects (open_duck_mini, navbot_en01, microduck).
env contract (Isaac Lab DirectRLEnv-like, torch tensors): reset()->(obs_dict,_), step(a)->(obs_dict,rew,term,trunc,extras),
attrs num_envs, device. obs_dict = {"policy": [N,D]} and optionally {"critic": [N,C]} (asymmetric critic: privileged obs).
Optional env.log_metrics() -> dict of floats, printed with the iteration log."""
import math, os, signal, time
import torch
from .ppo import ActorCritic, Normalizer, Policy, PPOCfg, ppo_update, gae


def train(env, obs_dim, act_dim, root, run, iters=1000, horizon=24, lr=None, seed=0, resume=False,
          save_every=25, log_every=10, hooks=None, max_minutes=0, critic_dim=None, ppo: PPOCfg | None = None, smooth=1, deploy_as="policy.pt"):
    """smooth=N: pick best.pt by the mean of the last N finished-episode returns (1 = single iteration, the old behaviour).
    Returns best mean episode return. Writes <root>/logs/<run>/{state,best}.pt and <root>/policies/policy.pt."""
    cfg = ppo or PPOCfg()
    if lr is not None: cfg.lr = lr
    torch.manual_seed(seed); dev = env.device
    net = ActorCritic(obs_dim, act_dim, cfg.hidden, critic_dim, cfg.init_std).to(dev)
    norm = Normalizer(obs_dim).to(dev); cnorm = Normalizer(critic_dim).to(dev) if critic_dim else norm
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    logdir = os.path.join(root, "logs", run); os.makedirs(logdir, exist_ok=True)
    state_path, best_path = os.path.join(logdir, "state.pt"), os.path.join(logdir, "best.pt")
    start, best = 0, -1e9
    recent = []

    def load(path, with_opt=True):
        ck = torch.load(path, map_location=dev)
        net.load_state_dict(ck["net"]); norm.load_state_dict(ck["norm"])
        if critic_dim and "cnorm" in ck: cnorm.load_state_dict(ck["cnorm"])
        if with_opt: opt.load_state_dict(ck["opt"])
        return ck

    if resume and os.path.exists(state_path):
        st = load(state_path); start, best = st["it"] + 1, st["best"]; print(f"resumed at iter {start}", flush=True)

    def save(path, it):
        ck = {"net": net.state_dict(), "norm": norm.state_dict(), "opt": opt.state_dict(), "it": it, "best": best}
        if critic_dim: ck["cnorm"] = cnorm.state_dict()
        torch.save(ck, path)

    stop = {"flag": False}
    def _stop(sig, _):
        print(f"signal {sig}: saving and stopping after this iteration", flush=True); stop["flag"] = True
    for sg in (signal.SIGTERM, signal.SIGINT):
        try: signal.signal(sg, _stop)
        except ValueError: pass          # not main thread

    def split(od):
        o = od["policy"]; c = od.get("critic", o) if critic_dim else o
        return o, c

    def clean(x):
        return torch.nan_to_num(x, 0.0, 0.0, 0.0)

    nan_strikes = 0
    obs, cob = split(env.reset()[0])
    ep_ret = torch.zeros(env.num_envs, device=dev); t0 = time.time(); it = start
    for it in range(start, start + iters):
        O, C, Ac, LP, R, V, Dn, TB, MU, SG = [], [], [], [], [], [], [], [], [], []
        fin_rets, falls, n_bad = [], 0, 0
        for _ in range(horizon):
            norm.update(obs); o = norm(obs)
            if critic_dim: cnorm.update(cob)
            c = cnorm(cob) if critic_dim else o
            with torch.no_grad():
                d = net.dist(o); act = d.sample(); lp = d.log_prob(act).sum(-1); v = net.value(c)
            nobs_d, rew, term, trunc, _ = env.step(act)
            nobs, ncob = split(nobs_d)
            if not (torch.isfinite(rew).all() and torch.isfinite(nobs).all() and torch.isfinite(ncob).all()):
                bad_env = ~(torch.isfinite(rew) & torch.isfinite(nobs).all(-1) & torch.isfinite(ncob).all(-1))
                n_bad += int(bad_env.sum()); rew, nobs, ncob = clean(rew), clean(nobs), clean(ncob)
            done = (term | trunc).float()
            with torch.no_grad():   # bootstrap through time-outs; DirectRLEnv gives no final obs, so approximate with V(s_t)
                tb = cfg.gamma * v * (trunc & ~term).float()
            O.append(o); C.append(c); Ac.append(act); LP.append(lp); R.append(rew); V.append(v)
            Dn.append(done); TB.append(tb); MU.append(d.mean); SG.append(d.stddev)
            ep_ret += rew
            if done.any():
                fin_rets.append(ep_ret[done.bool()].clone()); falls += int(term.sum()); ep_ret[done.bool()] = 0
            obs, cob = nobs, ncob
        with torch.no_grad(): last_v = net.value(cnorm(cob) if critic_dim else norm(obs))
        Rs, Vs, Dns, TBs = map(torch.stack, (R, V, Dn, TB))
        adv, ret = gae(Rs, Vs, last_v, Dns, TBs, cfg.gamma, cfg.lam)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        flat = lambda x: torch.stack(x).flatten(0, 1)
        try:
            st = ppo_update(net, opt, (flat(O), flat(C), flat(Ac), flat(LP), adv.flatten(), ret.flatten(),
                                       Vs.flatten(), flat(MU), flat(SG)), cfg=cfg)
        except ValueError:             # torch.distributions rejects NaN params
            st = {"pl": float("nan"), "vl": float("nan")}
        if n_bad: print(f"iter {it}: {n_bad} non-finite env steps zeroed (check physics/reset)", flush=True)
        bad = not all(math.isfinite(x) for x in st.values()) or not all(torch.isfinite(p_).all() for p_ in net.parameters())
        if bad:   # NaN/Inf: roll back to the last good state, halve lr; give up after 5 strikes
            nan_strikes += 1
            print(f"non-finite update at iter {it} (strike {nan_strikes}); rolling back, lr /= 2", flush=True)
            if nan_strikes > 5: raise RuntimeError("training diverged 5 times; lower --lr or check rewards/obs")
            if os.path.exists(state_path): load(state_path, with_opt=False)
            for g in opt.param_groups: g["lr"] *= 0.5
            obs, cob = split(env.reset()[0]); ep_ret.zero_(); continue
        mr = torch.cat(fin_rets).mean().item() if fin_rets else float("nan")
        if mr == mr:
            recent.append(mr); recent = recent[-smooth:]
            sm = sum(recent) / len(recent)
            if len(recent) >= min(smooth, 5) and sm > best: best = sm; save(best_path, it)
        if hooks: hooks(it, mr, falls)
        if it % log_every == 0:
            extra = ""
            if hasattr(env, "log_metrics"):
                try: extra = " " + " ".join(f"{k} {v:.3g}" for k, v in env.log_metrics().items())
                except Exception as ex: extra = f" (log_metrics failed: {ex})"
            kl = f" kl {st['kl']:.4f}" if "kl" in st else ""
            print(f"it {it:5d} ep_ret {mr:8.2f} falls {falls:5d} std {net.log_std.exp().mean():.3f} "
                  f"pl {st['pl']:.3f} vl {st['vl']:.3f} lr {st.get('lr', 0):.1e}{kl} {time.time()-t0:6.0f}s{extra}", flush=True)
        if it % save_every == 0: save(state_path, it)
        if stop["flag"] or (max_minutes and time.time() - t0 > 60 * max_minutes):
            print(f"stopping at iter {it}", flush=True); break
    save(state_path, it)
    os.makedirs(os.path.join(root, "policies"), exist_ok=True)
    if os.path.exists(best_path): load(best_path, with_opt=False)
    sd = Policy(net, norm).cpu().state_dict()
    torch.save(sd, os.path.join(root, "policies", f"{run}.pt"))
    if deploy_as and not run.endswith("_quick"):   # a quick sanity run never replaces the deployable policy
        torch.save(sd, os.path.join(root, "policies", deploy_as))   # deploy_as=None: only policies/<run>.pt
    print("done; best ep_ret", best, flush=True)
    return best
