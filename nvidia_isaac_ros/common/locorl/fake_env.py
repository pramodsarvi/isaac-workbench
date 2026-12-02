"""CPU stand-in for an Isaac Lab locomotion env: a velocity-tracking point robot that 'falls' when it drifts too far.
Used by tests/smoke_train.py to check the training loop, resume, checkpoints and export without a GPU."""
import torch


class FakeLocoEnv:
    def __init__(self, num_envs=64, obs_dim=12, act_dim=4, episode_len=100, device="cpu"):
        self.num_envs, self.device, self.D, self.A, self.T = num_envs, torch.device(device), obs_dim, act_dim, episode_len
        self.x = torch.zeros(num_envs, act_dim); self.t = torch.zeros(num_envs, dtype=torch.long); self.cmd = torch.zeros(num_envs, act_dim)

    def _obs(self):
        o = torch.zeros(self.num_envs, self.D); o[:, :self.A] = self.x; o[:, self.A:2 * self.A] = self.cmd
        return {"policy": o}

    def reset(self):
        self.x.zero_(); self.t.zero_(); self.cmd = torch.randn(self.num_envs, self.A) * 0.5
        return self._obs(), {}

    def step(self, a):
        a = a.clamp(-1, 1); self.x += 0.1 * a; self.t += 1
        rew = torch.exp(-(self.x - self.cmd).pow(2).sum(-1)) - 0.01 * a.pow(2).sum(-1)
        term = self.x.abs().max(-1).values > 3.0; trunc = (self.t >= self.T) & ~term
        done = term | trunc
        if done.any():
            self.x[done] = 0; self.t[done] = 0; self.cmd[done] = torch.randn(int(done.sum()), self.A) * 0.5
        return self._obs(), rew, term, trunc, {}
