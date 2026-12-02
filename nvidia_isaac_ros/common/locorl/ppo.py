"""Small self-contained PPO (no rsl_rl/skrl version drift). Works on any env returning torch tensors:
obs [N,D], reward [N], done [N] (terminated|truncated), timeout [N] (bool, truncated only).

Options mirror rsl_rl's (used by Pollen's Microduck recipe) and default to the original behaviour:
asymmetric critic (critic_dim), hidden sizes, initial action std, entropy coef, clipped value loss, adaptive-KL lr."""
from dataclasses import dataclass, field
import math
import torch, torch.nn as nn


@dataclass
class PPOCfg:
    hidden: tuple = (256, 128, 64)
    init_std: float = math.exp(-0.5)       # original default (log_std -0.5)
    lr: float = 3e-4
    epochs: int = 5
    minibatches: int = 4
    clip: float = 0.2
    value_coef: float = 1.0
    entropy_coef: float = 0.003
    max_grad_norm: float = 1.0
    gamma: float = 0.99
    lam: float = 0.95
    clipped_value_loss: bool = False
    desired_kl: float | None = None        # set (e.g. 0.01) for rsl_rl's adaptive learning-rate schedule
    lr_bounds: tuple = (1e-5, 1e-2)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=(256, 128, 64), critic_dim=None, init_std=math.exp(-0.5)):
        super().__init__()
        def mlp(inp, out):
            layers, d = [], inp
            for h in hidden: layers += [nn.Linear(d, h), nn.ELU()]; d = h
            return nn.Sequential(*layers, nn.Linear(d, out))
        self.actor, self.critic = mlp(obs_dim, act_dim), mlp(critic_dim or obs_dim, 1)
        self.log_std = nn.Parameter(torch.full((act_dim,), math.log(init_std)))

    def dist(self, o): return torch.distributions.Normal(self.actor(o), self.log_std.exp())
    def value(self, c): return self.critic(c).squeeze(-1)


class Normalizer(nn.Module):
    """Running obs mean/std, stored as buffers so it is saved/exported with the policy."""
    def __init__(self, dim):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim)); self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))
    @torch.no_grad()
    def update(self, x):
        bm, bv, bc = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        d, tot = bm - self.mean, self.count + bc
        self.mean += d * bc / tot
        self.var.copy_((self.var * self.count + bv * bc + d ** 2 * self.count * bc / tot) / tot)
        self.count.copy_(tot)
    def forward(self, x): return ((x - self.mean) / (self.var + 1e-8).sqrt()).clamp(-10, 10)


class Policy(nn.Module):
    """Deployable: raw actor obs -> deterministic action. This is what gets exported."""
    def __init__(self, net, norm):
        super().__init__(); self.net, self.norm = net, norm
    def forward(self, o): return self.net.actor(self.norm(o))


def ppo_update(net, opt, buf, epochs=5, minibatches=4, clip=0.2, vf=1.0, ent=0.003, max_grad=1.0, cfg: PPOCfg | None = None):
    """buf = (obs, act, logp, adv, ret) or, with cfg, (obs, critic_obs, act, logp, adv, ret, old_v, old_mu, old_sigma)."""
    if cfg is None:                                    # original call signature (kept for callers/tests)
        obs, act, logp, adv, ret = buf; cobs, old_v, old_mu, old_sig = obs, None, None, None
        cfg = PPOCfg(epochs=epochs, minibatches=minibatches, clip=clip, value_coef=vf, entropy_coef=ent, max_grad_norm=max_grad)
    else:
        obs, cobs, act, logp, adv, ret, old_v, old_mu, old_sig = buf
    n = obs.shape[0]; stats = {}
    for _ in range(cfg.epochs):
        perm = torch.randperm(n, device=obs.device)
        for idx in perm.chunk(cfg.minibatches):
            d = net.dist(obs[idx]); lp = d.log_prob(act[idx]).sum(-1)
            if cfg.desired_kl is not None and old_mu is not None:      # rsl_rl adaptive schedule
                with torch.no_grad():
                    mu, sig = d.mean, d.stddev; om, os_ = old_mu[idx], old_sig[idx]
                    kl = (torch.log(sig / os_) + (os_ ** 2 + (om - mu) ** 2) / (2 * sig ** 2) - 0.5).sum(-1).mean()
                    lr = opt.param_groups[0]["lr"]
                    if kl > 2 * cfg.desired_kl: lr = max(cfg.lr_bounds[0], lr / 1.5)
                    elif 0 < kl < cfg.desired_kl / 2: lr = min(cfg.lr_bounds[1], lr * 1.5)
                    for g in opt.param_groups: g["lr"] = lr
                    stats["kl"] = kl.item()
            ratio = (lp - logp[idx]).exp(); a = adv[idx]
            pl = -torch.min(ratio * a, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a).mean()
            v = net.value(cobs[idx])
            if cfg.clipped_value_loss and old_v is not None:
                vc = old_v[idx] + (v - old_v[idx]).clamp(-cfg.clip, cfg.clip)
                vl = torch.max((v - ret[idx]).pow(2), (vc - ret[idx]).pow(2)).mean()
            else:
                vl = (v - ret[idx]).pow(2).mean()
            loss = pl + cfg.value_coef * vl - cfg.entropy_coef * d.entropy().sum(-1).mean()
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm); opt.step()
            stats.update(pl=pl.item(), vl=vl.item())
    stats["lr"] = opt.param_groups[0]["lr"]
    return stats


def gae(rew, val, last_val, done, timeout_bootstrap, gamma=0.99, lam=0.95):
    """rew,val,done,timeout_bootstrap: [T,N]. timeout_bootstrap = gamma*V(s_final) added on time-outs."""
    T = rew.shape[0]; adv = torch.zeros_like(rew); g = torch.zeros_like(last_val)
    for t in reversed(range(T)):
        nv = last_val if t == T - 1 else val[t + 1]
        nonterm = 1.0 - done[t]
        delta = rew[t] + timeout_bootstrap[t] + gamma * nv * nonterm - val[t]
        g = delta + gamma * lam * nonterm * g
        adv[t] = g
    return adv, adv + val
