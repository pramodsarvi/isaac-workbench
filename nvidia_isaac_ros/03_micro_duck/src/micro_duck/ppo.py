"""Small self-contained PPO (no rsl_rl/skrl version drift). Works on any env returning torch tensors:
obs [N,D], reward [N], done [N] (terminated|truncated), timeout [N] (bool, truncated only)."""
import torch, torch.nn as nn


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=(256, 128, 64)):
        super().__init__()
        def mlp(out):
            layers, d = [], obs_dim
            for h in hidden: layers += [nn.Linear(d, h), nn.ELU()]; d = h
            return nn.Sequential(*layers, nn.Linear(d, out))
        self.actor, self.critic = mlp(act_dim), mlp(1)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))

    def dist(self, o): return torch.distributions.Normal(self.actor(o), self.log_std.exp())
    def value(self, o): return self.critic(o).squeeze(-1)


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
    """Deployable: raw obs -> deterministic action. This is what gets exported."""
    def __init__(self, net, norm):
        super().__init__(); self.net, self.norm = net, norm
    def forward(self, o): return self.net.actor(self.norm(o))


def ppo_update(net, opt, buf, epochs=5, minibatches=4, clip=0.2, vf=1.0, ent=0.003, max_grad=1.0):
    obs, act, logp, adv, ret = buf
    n = obs.shape[0]; stats = {}
    for _ in range(epochs):
        perm = torch.randperm(n, device=obs.device)
        for idx in perm.chunk(minibatches):
            d = net.dist(obs[idx]); lp = d.log_prob(act[idx]).sum(-1)
            ratio = (lp - logp[idx]).exp(); a = adv[idx]
            pl = -torch.min(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a).mean()
            vl = (net.value(obs[idx]) - ret[idx]).pow(2).mean()
            loss = pl + vf * vl - ent * d.entropy().sum(-1).mean()
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), max_grad); opt.step()
            stats = {"pl": pl.item(), "vl": vl.item()}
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
