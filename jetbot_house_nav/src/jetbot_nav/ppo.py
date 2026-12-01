import torch
import torch.nn as nn

from jetbot_nav.nav_env import OBS_DIM


class ActorCritic(nn.Module):
    def __init__(self, obs_dim=OBS_DIM, act_dim=2, h=256):
        super().__init__()
        self.pi = nn.Sequential(nn.Linear(obs_dim, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, act_dim))
        self.vf = nn.Sequential(nn.Linear(obs_dim, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 1))
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))

    def dist(self, o):
        return torch.distributions.Normal(self.pi(o), self.log_std.exp())
