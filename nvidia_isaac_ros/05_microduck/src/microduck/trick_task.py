"""Microduck trick task (motion imitation), pure torch: commands, reference lookup, rewards, extra observations.
lab_env.MicroduckTrickEnv feeds it Isaac Lab data; the physics side (REAL XL330 PD, actuator delay, friction / mass /
armature DR, pushes, CoM curricula) is the walking env's, unchanged, so tricks are learned under the same sim-to-real
randomisation as walking.

Action = residual on top of the reference: joint target = HOME + reference(t) + action. A deployed policy therefore needs
tricks.reference() at run time as well (same 50 Hz clock).

Rewards (DeepMimic-style exponentials, all in [0, 1] except penalties), weights in TrickTaskCfg:
  joint pose tracking, joint velocity tracking, trunk height tracking, upright, feet planted (both in contact, no slip),
  trunk stays put (no xy drift / yaw spin), action rate, joint limits.
"""
from dataclasses import dataclass, field
import math
import torch
from microduck import tricks


@dataclass
class TrickTaskCfg:
    tricks: tuple = tuple(tricks.NAMES)
    weights: dict = field(default_factory=lambda: {"stand": 2.0})   # sampling weight per trick (default 1)
    resample_s: tuple = (4.0, 8.0)          # time on one trick before switching (phase restarts at 0)
    speed: tuple = (0.9, 1.1)               # playback-speed randomisation (robustness to timing)
    ramp_s: float = 0.5                     # blend the reference in from 0 after a switch
    table_n: int = 100                      # samples per trick period
    stand_height: float = 0.116             # trunk z in HOME (MuJoCo reference / stand check)
    # rewards
    w_joint: float = 3.0; sigma2_joint: float = 0.02       # mean squared joint error [rad^2]
    w_joint_vel: float = 0.5; sigma2_joint_vel: float = 2.0
    w_height: float = 1.0; sigma2_height: float = 1e-4     # (1 cm)^2
    w_upright: float = 1.0; std2_upright: float = 0.05
    w_feet: float = 0.5
    w_still: float = 0.5; sigma2_still: float = 0.01       # trunk xy speed [m/s]^2 + 0.1 * yaw rate^2
    w_slip: float = -0.2
    w_action_rate: float = -0.2
    w_dof_limits: float = -1.0


def extra_obs_dim(n_tricks, n_joints): return n_tricks + 2 + n_joints     # one-hot, phase sin/cos, next reference


class TrickCommands:
    """Per-env trick id, local time and playback speed; reference lookup from precomputed one-period tables."""

    def __init__(self, cfg: TrickTaskCfg, n, device, seed=None):
        self.cfg, self.n, self.dev = cfg, n, device
        tabs = [tricks.table(name, cfg.table_n) for name in cfg.tricks]
        self.q_tab = torch.tensor([t[0] for t in tabs], dtype=torch.float32, device=device)     # [K, T, J]
        self.z_tab = torch.tensor([t[1] for t in tabs], dtype=torch.float32, device=device)     # [K, T]
        self.period = torch.tensor([tricks.TRICKS[k][0] for k in cfg.tricks], device=device)
        w = torch.tensor([cfg.weights.get(k, 1.0) for k in cfg.tricks], device=device)
        self.p = w / w.sum()
        self.K, self.T, self.J = self.q_tab.shape
        self.gen = torch.Generator(device=device)
        if seed is not None: self.gen.manual_seed(seed)
        self.id = torch.zeros(n, dtype=torch.long, device=device)
        self.t = torch.zeros(n, device=device); self.speed = torch.ones(n, device=device)
        self.left = torch.zeros(n, device=device)
        self.reset(torch.arange(n, device=device))

    def _u(self, k, lo, hi): return lo + (hi - lo) * torch.rand(k, generator=self.gen, device=self.dev)

    def reset(self, ids):
        k = len(ids)
        if k == 0: return
        self.id[ids] = torch.multinomial(self.p, k, replacement=True, generator=self.gen)
        self.t[ids] = 0.0; self.speed[ids] = self._u(k, *self.cfg.speed); self.left[ids] = self._u(k, *self.cfg.resample_s)

    def step(self, dt):
        self.t += dt * self.speed; self.left -= dt
        self.reset(torch.nonzero(self.left <= 0).flatten())

    def force(self, name, ids=None):
        """Play a given trick (evaluation / demo)."""
        ids = torch.arange(self.n, device=self.dev) if ids is None else ids
        self.id[ids] = self.cfg.tricks.index(name); self.t[ids] = 0.0; self.speed[ids] = 1.0; self.left[ids] = 1e9

    def _lookup(self, tab, t):
        ph = torch.remainder(t / self.period[self.id], 1.0) * self.T
        i0 = ph.floor().long() % self.T; i1 = (i0 + 1) % self.T; w = ph - ph.floor()
        a, b = tab[self.id, i0], tab[self.id, i1]
        if a.dim() == 2: w = w[:, None]
        return a * (1 - w) + b * w

    def reference(self, dt=0.0):
        """-> (joint offsets [N, J], joint velocities [N, J], trunk height offset [N]) at t + dt, ramped in."""
        t = self.t + dt * self.speed
        ramp = torch.clamp(t / self.cfg.ramp_s, 0.0, 1.0)
        q = self._lookup(self.q_tab, t) * ramp[:, None]
        h = 1e-2
        qd = (self._lookup(self.q_tab, t + h) - self._lookup(self.q_tab, t)) / h * self.speed[:, None] * ramp[:, None]
        z = self._lookup(self.z_tab, t) * ramp
        return q, qd, z

    def obs(self, dt):
        """One-hot trick, phase (sin, cos), reference for the next control step."""
        onehot = torch.nn.functional.one_hot(self.id, self.K).float()
        ph = 2 * math.pi * torch.remainder(self.t / self.period[self.id], 1.0)
        return torch.cat([onehot, torch.sin(ph)[:, None], torch.cos(ph)[:, None], self.reference(dt)[0]], -1)


# ---------------------------------------------------------------- rewards (all [N])
def joint_tracking(q_rel, q_ref, sigma2): return torch.exp(-((q_rel - q_ref) ** 2).mean(-1) / sigma2)
def joint_vel_tracking(qd, qd_ref, sigma2): return torch.exp(-((qd - qd_ref) ** 2).mean(-1) / sigma2)
def height_tracking(z, z_ref, sigma2): return torch.exp(-(z - z_ref) ** 2 / sigma2)
def feet_planted(in_contact): return in_contact.float().mean(-1)
def stay_put(lin_vel_w, ang_vel_w, sigma2):
    return torch.exp(-((lin_vel_w[:, :2] ** 2).sum(-1) + 0.1 * ang_vel_w[:, 2] ** 2) / sigma2)
def foot_slip(in_contact, foot_vel_xy):
    """Squared foot speed while in contact (>= 0; its weight is negative)."""
    return (in_contact.float() * (foot_vel_xy ** 2).sum(-1)).sum(-1)
