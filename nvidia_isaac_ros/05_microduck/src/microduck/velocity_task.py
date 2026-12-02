"""Microduck velocity (walking) task: Pollen Robotics' reward recipe, ported to plain torch.

Source (Apache-2.0): pollen-robotics/microduck_rl @ e3b30dd, src/mjlab_microduck/tasks/microduck_velocity_env_cfg.py
+ mdp.py (head_pose_tracking, head_pose_bias_penalty, turn-in-place commands), on top of mjlab 1.3.0
tasks/velocity (velocity_env_cfg.py defaults, mdp/rewards.py formulas). Weights, ranges and curricula are theirs;
comments marked "upstream:" summarise their reasons. Everything here is simulator-free so it is unit-tested on CPU;
lab_env.py only feeds it Isaac Lab data.

Differences from upstream (unavoidable in PhysX / this stack), also listed in README:
- Actuator: BAM XL330 model -> linear PD (kp 0.55, kd 0.054, metal-gear torque cap) + 3-6 physics-step command delay.
  BAM's load-dependent friction / battery sag are not modelled; joint friction DR therefore scales PhysX joint friction.
- Foot height for clearance/swing terms: on flat ground = foot site z - terrain origin z (upstream: ray sensor).
  The flat task is upstream's main task; rough terrain needs a ray sensor and is left for later.
- Rewards are multiplied by the policy dt like mjlab/Isaac Lab reward managers.
"""
from dataclasses import dataclass, field
import math
import torch

ITER_STEPS = 24            # env steps per PPO iteration (upstream NUM_STEPS_PER_ENV); curricula are in iterations


def stage_value(stages, it):
    """stages: [(iteration, value), ...] ascending. Value of the last stage whose iteration <= it."""
    v = stages[0][1]
    for s, val in stages:
        if it >= s: v = val
    return v


@dataclass
class VelTaskCfg:
    # timing (upstream: mjlab velocity env timestep 0.005, decimation 4 -> 50 Hz policy, 20 s episodes)
    physics_dt: float = 0.005
    decimation: int = 4
    episode_s: float = 20.0
    # --- commands ---
    lin_x: tuple = (-0.4, 0.4)
    lin_y: tuple = (-0.3, 0.3)
    ang_z: tuple = (-1.0, 1.0)            # upstream: ang +-1.0 makes turning learnable (wider outpaced the robot)
    resample_s: tuple = (3.0, 8.0)
    rel_forward: float = 0.2              # forward-only envs: |vx| clamped >= 0.3, vy = wz = 0
    rel_turn_in_place: float = 0.15       # lin 0, |wz| in [0.4, 1.0] * max (upstream: otherwise ~2% of data -> untrained)
    standing_stages: tuple = ((0, 0.02), (500, 0.05), (750, 0.10), (1000, 0.15), (1500, 0.20), (2000, 0.25))
    head_resample_s: tuple = (2.0, 5.0)   # head command: 4 deltas from HOME [neck_pitch, head_pitch, head_yaw, head_roll]
    head_stages: tuple = ((0, (0.05, 0.05, 0.07, 0.015)), (500, (0.17, 0.17, 0.21, 0.047)),
                          (1000, (0.39, 0.39, 0.49, 0.11)), (1500, (0.72, 0.72, 0.91, 0.20)),
                          (2000, (1.10, 1.10, 1.40, 0.31)))
    body_ranges: tuple = (0.005, 0.005, 0.005, 0.05, 0.05, 0.05)   # obs slot only (reward weight 0 in the vel task)
    # --- rewards (weight, params) ---
    w_track_lin: float = 2.0; std2_lin: float = 0.1
    w_track_ang: float = 2.0; std2_ang: float = 0.5
    w_upright: float = 2.0; std2_upright: float = 0.05   # upstream: strong, holds trunk level against a forward lean
    w_pose: float = 1.0; walking_threshold: float = 0.01
    std_standing: dict = field(default_factory=lambda: {"hip_yaw": 0.1, "hip_roll": 0.05, "hip_pitch": 0.15, "knee": 0.15, "ankle": 0.1})
    std_walking: dict = field(default_factory=lambda: {"hip_yaw": 0.3, "hip_roll": 0.05, "hip_pitch": 0.4, "knee": 0.4, "ankle": 0.25})
    w_body_ang_vel: float = -0.05
    w_angular_momentum: float = -0.02
    w_dof_pos_limits: float = -1.0
    action_rate_stages: tuple = ((0, -0.1), (500, -0.2), (750, -0.4), (1000, -0.6), (1250, -0.8), (1500, -1.0))
    w_air_time: float = 3.0; air_min: float = 0.125; air_max: float = 0.300
    w_foot_clearance: float = -2.0; clearance_target: float = 0.02
    w_foot_swing: float = -0.25; swing_target: float = 0.02
    w_foot_slip: float = -0.1             # upstream: deliberately weak, -1.0 blocked pivot turning
    w_self_collision: float = -1.0
    command_threshold: float = 0.01
    w_head_pose: float = 2.0; head_std: float = 0.5
    head_bias_stages: tuple = ((0, 0.0), (600, 1.0), (1000, 2.0), (1500, 3.0)); head_bias_tau_s: float = 1.0
    # --- terminations / reset ---
    fall_angle_deg: float = 70.0
    reset_xy: float = 0.5; reset_z: tuple = (0.12, 0.13)
    # --- observation realism (actor only; critic sees true values) ---
    noise_ang_vel: float = 0.03; noise_gravity: float = 0.01; noise_joint_pos: float = 0.001; noise_joint_vel: float = 0.25
    imu_lag_max: int = 1; imu_lag_update_period: int = 64   # 0-1 policy steps, re-drawn every 64 steps
    joint_vel_lag: int = 1                                  # Dynamixel velocity is ~1 control period old
    encoder_bias: float = 0.015                             # per-env constant offset on actor joint_pos
    imu_misalign_deg: float = 6.0                           # per-env random-axis rotation of IMU-derived obs
    # --- domain randomisation (lab_env applies the physics side) ---
    foot_friction: tuple = (0.7, 1.3)
    trunk_com_stages: tuple = ((0, 0.003), (500, 0.005), (1000, 0.010), (1500, 0.015))
    head_com_stages: tuple = ((0, 0.003), (500, 0.005), (1000, 0.010))
    trunk_mass_scale: tuple = (0.95, 1.05)
    armature_scale: tuple = (0.9, 1.1)
    joint_friction_scale: tuple = (0.9, 1.1)
    push_every_s: tuple = (3.0, 6.0); push_vel: float = 0.3   # upstream: +-0.5 trained a nervous gait
    action_delay_physics_steps: tuple = (3, 6)

    @property
    def dt(self): return self.physics_dt * self.decimation


# ----------------------------------------------------------------------------------------------- commands
class Commands:
    """twist [N,3] (vx, vy, wz), head [N,4], body [N,6], resampled on per-env timers like mjlab command terms."""
    def __init__(self, cfg: VelTaskCfg, n, device):
        self.cfg, self.n, self.dev = cfg, n, device
        self.twist = torch.zeros(n, 3, device=device); self.head = torch.zeros(n, 4, device=device)
        self.body = torch.zeros(n, 6, device=device)
        self.t_twist = torch.zeros(n, device=device); self.t_head = torch.zeros(n, device=device)
        self.t_body = torch.zeros(n, device=device)
        self.standing = torch.zeros(n, dtype=torch.bool, device=device)
        self.rel_standing = cfg.standing_stages[0][1]; self.head_ranges = cfg.head_stages[0][1]

    def _u(self, k, lo, hi): return torch.empty(k, device=self.dev).uniform_(lo, hi)

    def resample_twist(self, ids):
        c, k = self.cfg, len(ids)
        if k == 0: return
        tw = torch.stack([self._u(k, *c.lin_x), self._u(k, *c.lin_y), self._u(k, *c.ang_z)], -1)
        fwd = torch.rand(k, device=self.dev) <= c.rel_forward
        tw[fwd, 0] = tw[fwd, 0].abs().clamp(min=0.3); tw[fwd, 1] = 0; tw[fwd, 2] = 0
        stand = torch.rand(k, device=self.dev) <= self.rel_standing
        turn = torch.rand(k, device=self.dev) < c.rel_turn_in_place
        if turn.any():
            mx = max(abs(c.ang_z[0]), abs(c.ang_z[1])); m = int(turn.sum())
            sign = torch.where(torch.rand(m, device=self.dev) < 0.5, -1.0, 1.0)
            tw[turn, 0] = 0; tw[turn, 1] = 0; tw[turn, 2] = sign * self._u(m, 0.4 * mx, mx)
            stand = stand & ~turn                      # upstream: turn-in-place envs must actually turn
        self.twist[ids] = tw; self.standing[ids] = stand
        self.t_twist[ids] = self._u(k, *c.resample_s)

    def resample_head(self, ids):
        k = len(ids)
        if k == 0: return
        r = torch.tensor(self.head_ranges, device=self.dev)
        self.head[ids] = (torch.rand(k, 4, device=self.dev) * 2 - 1) * r
        self.t_head[ids] = self._u(k, *self.cfg.head_resample_s)

    def resample_body(self, ids):
        k = len(ids)
        if k == 0: return
        r = torch.tensor(self.cfg.body_ranges, device=self.dev)
        self.body[ids] = (torch.rand(k, 6, device=self.dev) * 2 - 1) * r
        self.t_body[ids] = self._u(k, *self.cfg.head_resample_s)

    def reset(self, ids):
        self.resample_twist(ids); self.resample_head(ids); self.resample_body(ids)

    def step(self, dt):
        for t, fn in ((self.t_twist, self.resample_twist), (self.t_head, self.resample_head), (self.t_body, self.resample_body)):
            t -= dt; fn((t <= 0).nonzero().flatten())

    def apply_curriculum(self, it):
        self.rel_standing = stage_value(self.cfg.standing_stages, it)
        self.head_ranges = stage_value(self.cfg.head_stages, it)

    @property
    def effective_twist(self):
        """Standing envs are commanded zero (mjlab UniformVelocityCommand semantics)."""
        return torch.where(self.standing[:, None], torch.zeros_like(self.twist), self.twist)

    def total(self):
        tw = self.effective_twist
        return tw[:, :2].norm(dim=-1) + tw[:, 2].abs()


# ----------------------------------------------------------------------------------------------- rewards
def track_linear_velocity(cmd, lin_vel_b, std2):
    err = (cmd[:, :2] - lin_vel_b[:, :2]).pow(2).sum(-1) + lin_vel_b[:, 2].pow(2)
    return torch.exp(-err / std2)


def track_angular_velocity(cmd, ang_vel_b, std2):
    err = (cmd[:, 2] - ang_vel_b[:, 2]).pow(2) + ang_vel_b[:, :2].pow(2).sum(-1)
    return torch.exp(-err / std2)


def upright(proj_gravity_b, std2):
    return torch.exp(-proj_gravity_b[:, :2].pow(2).sum(-1) / std2)


def variable_posture(q_rel, std_standing, std_walking, total_cmd, walking_threshold):
    """exp(-mean(err^2/std^2)) with the standing or walking std per joint (mjlab variable_posture; running = walking)."""
    std = torch.where((total_cmd < walking_threshold)[:, None], std_standing[None], std_walking[None])
    return torch.exp(-(q_rel.pow(2) / std.pow(2)).mean(-1))


def body_ang_vel_penalty(ang_vel_w):
    return ang_vel_w[:, :2].pow(2).sum(-1)


def angular_momentum_penalty(L):
    return L.pow(2).sum(-1)


def joint_pos_limits(q, lo, hi):
    return ((lo - q).clamp(min=0) + (q - hi).clamp(min=0)).sum(-1)


def action_rate_l2(a, a_prev):
    return (a - a_prev).pow(2).sum(-1)


def feet_air_time(current_air_time, total_cmd, tmin, tmax, cmd_threshold):
    in_range = ((current_air_time > tmin) & (current_air_time < tmax)).float().sum(-1)
    return in_range * (total_cmd > cmd_threshold).float()


def feet_clearance(foot_h, foot_vel_xy, total_cmd, target, cmd_threshold):
    cost = ((foot_h - target).abs() * foot_vel_xy.norm(dim=-1)).sum(-1)
    return cost * (total_cmd > cmd_threshold).float()


class FeetSwingHeight:
    """Penalise (peak swing height / target - 1)^2 at each touchdown (mjlab feet_swing_height)."""
    def __init__(self, n, feet, device):
        self.peak = torch.zeros(n, feet, device=device)

    def __call__(self, foot_h, in_contact, first_contact, total_cmd, target, cmd_threshold):
        self.peak = torch.where(~in_contact, torch.maximum(self.peak, foot_h), self.peak)
        err = self.peak / target - 1.0
        cost = (err.pow(2) * first_contact.float()).sum(-1) * (total_cmd > cmd_threshold).float()
        self.peak = torch.where(first_contact, torch.zeros_like(self.peak), self.peak)
        return cost

    def reset(self, ids): self.peak[ids] = 0


def feet_slip(in_contact, foot_vel_xy, total_cmd, cmd_threshold):
    return (foot_vel_xy.norm(dim=-1).pow(2) * in_contact.float()).sum(-1) * (total_cmd > cmd_threshold).float()


def head_pose_tracking(neck_rel, head_cmd, std):
    return torch.exp(-((neck_rel - head_cmd) / std).pow(2)).mean(-1)


class HeadPoseBias:
    """-mean(|EMA_tau(err)|) is returned as a positive cost: prices only the steady (DC) head droop.
    upstream: a tight instantaneous head term made the policy stop walking; the DC bias is escapable, the oscillation is not."""
    def __init__(self, n, device, dt, tau_s):
        self.ema = torch.zeros(n, 4, device=device); self.alpha = dt / max(tau_s, dt)

    def __call__(self, neck_rel, head_cmd):
        self.ema += self.alpha * ((neck_rel - head_cmd) - self.ema)
        return self.ema.abs().mean(-1)

    def reset(self, ids): self.ema[ids] = 0


def joint_std_vector(joint_names, std_by_key):
    """Map {'hip_pitch': s, ...} onto an ordered joint list (keys matched as substrings)."""
    return torch.tensor([next(v for k, v in std_by_key.items() if k in j) for j in joint_names])


# ----------------------------------------------------------------------------------------------- observations
def random_rotations(n, max_deg, device):
    """Per-env rotation matrices about a random axis by an angle uniform in [0, max_deg]."""
    axis = torch.nn.functional.normalize(torch.randn(n, 3, device=device), dim=-1)
    ang = torch.rand(n, device=device) * math.radians(max_deg)
    K = torch.zeros(n, 3, 3, device=device)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -axis[:, 2], axis[:, 1], -axis[:, 0]
    K = K - K.transpose(1, 2)
    I = torch.eye(3, device=device).expand(n, 3, 3)
    s, c = ang.sin()[:, None, None], ang.cos()[:, None, None]
    return I + s * K + (1 - c) * (K @ K)


class LagBuffer:
    """Per-env integer lag (in policy steps) on a signal; lag 0 = current value."""
    def __init__(self, n, dim, max_lag, device):
        self.buf = torch.zeros(max_lag + 1, n, dim, device=device); self.lag = torch.zeros(n, dtype=torch.long, device=device)
        self.ar = torch.arange(n, device=device)

    def push(self, x):
        self.buf = torch.roll(self.buf, 1, 0); self.buf[0] = x
        return self.buf[self.lag, self.ar]

    def reset(self, ids, x=None):
        self.buf[:, ids] = 0 if x is None else x[ids][None]


class ActorObs:
    """Actor observation, upstream layout (61 = 3+3+14+14+14+3+4+6):
    [ang_vel(imu), projected_gravity, joint_pos - HOME (+bias), joint_vel (1-step old), last_action, twist, head_cmd, body_cmd].
    Noise is uniform +-n like mjlab Unoise. Critic gets the same terms without noise/lag/bias/misalignment plus privileged terms."""
    def __init__(self, cfg: VelTaskCfg, n, n_joints, device, enabled=True):
        self.cfg, self.on, self.dev, self.n = cfg, enabled, device, n
        self.R = torch.eye(3, device=device).expand(n, 3, 3).clone()
        self.bias = torch.zeros(n, n_joints, device=device)
        self.imu = LagBuffer(n, 6, cfg.imu_lag_max, device)
        self.qd = LagBuffer(n, n_joints, cfg.joint_vel_lag, device); self.qd.lag[:] = cfg.joint_vel_lag if enabled else 0
        self.steps = 0

    def startup(self):
        if not self.on: return
        self.R = random_rotations(self.n, self.cfg.imu_misalign_deg, self.dev)
        self.bias = (torch.rand_like(self.bias) * 2 - 1) * self.cfg.encoder_bias

    def reset(self, ids):
        self.imu.reset(ids); self.qd.reset(ids)

    def _u(self, x, a): return x + (torch.rand_like(x) * 2 - 1) * a if self.on else x

    def __call__(self, ang_vel_b, proj_g_b, q_rel, qd, last_action, twist, head_cmd, body_cmd):
        c = self.cfg
        if self.on and self.steps % c.imu_lag_update_period == 0:
            self.imu.lag = torch.randint(0, c.imu_lag_max + 1, (self.n,), device=self.dev)
        self.steps += 1
        w = torch.einsum("nij,nj->ni", self.R, ang_vel_b); g = torch.einsum("nij,nj->ni", self.R, proj_g_b)
        imu = self.imu.push(torch.cat([w, g], -1)) if self.on else torch.cat([w, g], -1)
        qd_obs = self.qd.push(qd) if self.on else qd
        return torch.cat([self._u(imu[:, :3], c.noise_ang_vel), self._u(imu[:, 3:], c.noise_gravity),
                          self._u(q_rel + self.bias, c.noise_joint_pos), self._u(qd_obs, c.noise_joint_vel),
                          last_action, twist, head_cmd, body_cmd], -1)


def actor_obs_dim(n_joints): return 3 + 3 + 3 * n_joints + 3 + 4 + 6


def critic_obs_dim(n_joints, n_feet=2):
    # actor terms (clean) + base_lin_vel(3) + foot_height(F) + foot_air_time(F) + foot_contact(F) + foot_contact_forces(3F)
    return actor_obs_dim(n_joints) + 3 + 6 * n_feet


# ----------------------------------------------------------------------------------------------- contact fallback
class ContactFromHeight:
    """Foot contact + air time estimated from foot height, used when the Isaac Lab contact sensor is unavailable
    (--no-contacts). Same outputs the sensor gives: in_contact, current_air_time, first_contact."""
    def __init__(self, n, feet, device, threshold=0.004):
        self.thr = threshold
        self.air = torch.zeros(n, feet, device=device); self.prev = torch.ones(n, feet, dtype=torch.bool, device=device)

    def update(self, foot_h, dt):
        c = foot_h < self.thr
        first = c & ~self.prev
        self.air = torch.where(c, torch.zeros_like(self.air), self.air + dt)
        self.prev = c
        return c, self.air.clone(), first

    def reset(self, ids): self.air[ids] = 0; self.prev[ids] = True


def mjcf_site_offsets(xml_path, sites=("left_foot", "right_foot")):
    """{site: (parent_body, (x, y, z), (w, x, y, z))} parsed from the MJCF (pure python), so foot points do not depend
    on whether the USD importer keeps MJCF sites."""
    import xml.etree.ElementTree as ET
    out = {}
    def walk(el, body):
        for ch in el:
            if ch.tag == "body": walk(ch, ch.get("name"))
            elif ch.tag == "site" and ch.get("name") in sites:
                out[ch.get("name")] = (body, tuple(float(v) for v in (ch.get("pos") or "0 0 0").split()),
                                       tuple(float(v) for v in (ch.get("quat") or "1 0 0 0").split()))
            else: walk(ch, body)
    walk(ET.parse(xml_path).getroot().find("worldbody"), None)
    missing = set(sites) - set(out)
    assert not missing, f"sites {missing} not found in {xml_path}"
    return out
