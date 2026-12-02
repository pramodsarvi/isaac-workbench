"""Domain randomisation for the locomotion envs (sim-to-real).

Two halves:
- make_events(): Isaac Lab EventTermCfg terms run by DirectRLEnv's event manager (physics side):
  friction (startup), link mass (startup), actuator kp/kd (reset), random pushes (interval).
  Import-time needs isaaclab, so call it only after AppLauncher started the app.
- ActionObsDR: pure torch, per-env (policy side): motor strength scale, 0/1-step action delay, observation noise.
  CPU-testable (tests/smoke_train.py).
Ranges are deliberately moderate; widen them only once the nominal policy trains."""
from dataclasses import dataclass, field
import torch


@dataclass
class DRRanges:
    friction: tuple = (0.5, 1.25)          # static friction; dynamic = 0.8 * static
    mass_scale: tuple = (0.85, 1.15)       # every link
    kp_scale: tuple = (0.85, 1.15)         # implicit actuator stiffness
    kd_scale: tuple = (0.85, 1.15)         # implicit actuator damping
    push_every_s: tuple = (4.0, 8.0)
    push_vel: float = 0.2                  # m/s, sampled per axis in [-v, v] (x, y)
    motor_strength: tuple = (0.85, 1.15)   # scales the applied action (torque or target offset)
    delay_prob: float = 0.5                # fraction of envs that act on the previous step's action (20 ms latency)
    obs_noise: dict = field(default_factory=dict)   # name -> std, matched to obs slices by the env


def make_events(r: DRRanges, gain_joints=".*", mass_bodies=".*"):
    from isaaclab.envs import mdp
    from isaaclab.managers import EventTermCfg as Ev, SceneEntityCfg
    from isaaclab.utils import configclass

    @configclass
    class Events:
        friction = Ev(func=mdp.randomize_rigid_body_material, mode="startup", params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": r.friction, "dynamic_friction_range": (0.8 * r.friction[0], 0.8 * r.friction[1]),
            "restitution_range": (0.0, 0.05), "num_buckets": 64})
        mass = Ev(func=mdp.randomize_rigid_body_mass, mode="startup", params={
            "asset_cfg": SceneEntityCfg("robot", body_names=mass_bodies),
            "mass_distribution_params": r.mass_scale, "operation": "scale"})
        gains = Ev(func=mdp.randomize_actuator_gains, mode="reset", params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=gain_joints),
            "stiffness_distribution_params": r.kp_scale, "damping_distribution_params": r.kd_scale,
            "operation": "scale", "distribution": "uniform"})
        push = Ev(func=mdp.push_by_setting_velocity, mode="interval", interval_range_s=r.push_every_s, params={
            "velocity_range": {"x": (-r.push_vel, r.push_vel), "y": (-r.push_vel, r.push_vel)}})
    return Events()


class ActionObsDR:
    """Per-env motor strength, action delay and observation noise. enabled=False makes every call a no-op."""
    def __init__(self, num_envs, act_dim, noise_std, r: DRRanges, device, enabled=True):
        self.r, self.on, self.dev = r, enabled, device
        self.noise_std = noise_std.to(device)                       # [obs_dim]
        self.strength = torch.ones(num_envs, 1, device=device)
        self.delayed = torch.zeros(num_envs, 1, dtype=torch.bool, device=device)
        self.prev = torch.zeros(num_envs, act_dim, device=device)

    def reset(self, env_ids):
        if not self.on: return
        n = len(env_ids); lo, hi = self.r.motor_strength
        self.strength[env_ids] = lo + (hi - lo) * torch.rand(n, 1, device=self.dev)
        self.delayed[env_ids] = torch.rand(n, 1, device=self.dev) < self.r.delay_prob
        self.prev[env_ids] = 0.0

    def action(self, a):
        """Action the robot actually executes this step (policy still sees its own last action in the obs)."""
        if not self.on: return a
        out = torch.where(self.delayed, self.prev, a) * self.strength
        self.prev = a.clone()
        return out

    def noise(self, obs):
        return obs + torch.randn_like(obs) * self.noise_std if self.on else obs


def noise_vector(layout, stds):
    """layout: list of (name, size) in obs order; stds: name -> std (missing = 0). Returns [obs_dim] tensor."""
    return torch.cat([torch.full((n,), float(stds.get(k, 0.0))) for k, n in layout])
