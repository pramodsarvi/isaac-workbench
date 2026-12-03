"""Go2 velocity-tracking task: commands, observation layout and reward kernels in plain torch (no Isaac): CPU-tested.
lab_env.py only feeds Isaac Lab data into these functions.

Recipe: Isaac Lab's locomotion velocity task (isaaclab_tasks/manager_based/locomotion/velocity/velocity_env_cfg.py +
config/go2/rough_env_cfg.py, BSD-3) re-expressed for a DirectRLEnv on top of common/locorl. Kernels match
isaaclab.envs.mdp.rewards / locomotion velocity mdp.rewards; weights are Isaac Lab's Go2 rough values unless noted.
Rewards are multiplied by the policy dt (as Isaac Lab's reward manager does)."""
from dataclasses import dataclass, field
import math
import torch


@dataclass
class TaskCfg:
    physics_dt: float = 0.005            # 200 Hz physics
    decimation: int = 4                  # 50 Hz policy
    episode_s: float = 20.0
    # --- commands (base frame): vx, vy [m/s], yaw rate [rad/s] ---
    lin_x: tuple = (-1.0, 1.0)
    lin_y: tuple = (-0.5, 0.5)           # Isaac Lab: (-1, 1); narrower lateral range for a blind rough-terrain policy
    ang_z: tuple = (-1.0, 1.0)
    resample_s: float = 10.0             # Isaac Lab: resampling_time_range (10, 10)
    rel_standing: float = 0.1            # fraction of (re)samples that are an exact zero command (stand still)
    small_cmd_zero: float = 0.1          # |v_xy| below this -> v_xy = 0 (legged_gym: avoids "shuffling" commands)
    # --- reward weights (Isaac Lab Go2 rough) ---
    w_track_lin: float = 1.5; std2_lin: float = 0.25
    w_track_ang: float = 0.75; std2_ang: float = 0.25
    w_lin_vel_z: float = -2.0
    w_ang_vel_xy: float = -0.05
    w_orientation: float = -0.5          # Isaac Lab: 0 on rough, -2.5 on flat; small here so slopes are not punished
    w_torques: float = -2e-4
    w_joint_acc: float = -2.5e-7
    w_action_rate: float = -0.01
    w_air_time: float = 0.01; air_threshold: float = 0.5     # s; Isaac Lab Go2 rough (Anymal uses 0.125)
    w_undesired: float = -1.0; contact_threshold: float = 1.0  # N, thigh contacts (Isaac Lab Go2 disables this term)
    # --- terminations ---
    base_contact_threshold: float = 1.0  # N on the base body
    max_tilt_deg: float = 60.0           # extra guard (Isaac Lab terminates on base contact only)
    min_base_height: float = 0.12        # m above terrain origin: used only when the contact sensor is disabled
    # --- reset ---
    reset_xy: float = 0.5                # m around the tile/env origin
    reset_joint_scale: tuple = (0.8, 1.2)  # default pose scaled per joint (Isaac Lab reset_joints_by_scale (0.5, 1.5))
    # --- observation noise (Isaac Lab velocity task, uniform there; Gaussian std here) ---
    obs_noise: dict = field(default_factory=lambda: {"lin_vel": 0.1, "ang_vel": 0.2, "gravity": 0.05,
                                                     "joint_pos": 0.01, "joint_vel": 1.5})

    @property
    def dt(self): return self.physics_dt * self.decimation


NJ = 12
OBS_LAYOUT = [("lin_vel", 3), ("ang_vel", 3), ("gravity", 3), ("cmd", 3),
              ("joint_pos", NJ), ("joint_vel", NJ), ("act", NJ)]
OBS_DIM = sum(n for _, n in OBS_LAYOUT)        # 48 (same as legged_gym / Isaac Lab flat Go2 without height scan)


def build_obs(lin_vel_b, ang_vel_b, gravity_b, cmd, q_rel, qd, last_action):
    """Concatenate in OBS_LAYOUT order. Raw units (no scaling): locorl's running Normalizer handles scale."""
    return torch.cat([lin_vel_b, ang_vel_b, gravity_b, cmd, q_rel, qd, last_action], -1)


# ------------------------------------------------------------------------------------------------- commands
class Commands:
    """Per-env (vx, vy, wz), resampled at reset and every resample_s seconds."""
    def __init__(self, cfg: TaskCfg, num_envs, device="cpu"):
        self.c, self.n, self.dev = cfg, num_envs, torch.device(device)
        self.cmd = torch.zeros(num_envs, 3, device=self.dev)
        self.timer = torch.zeros(num_envs, device=self.dev)
        self.lo = torch.tensor([cfg.lin_x[0], cfg.lin_y[0], cfg.ang_z[0]], device=self.dev)
        self.hi = torch.tensor([cfg.lin_x[1], cfg.lin_y[1], cfg.ang_z[1]], device=self.dev)

    def sample(self, k):
        c = self.lo + torch.rand(k, 3, device=self.dev) * (self.hi - self.lo)
        small = c[:, :2].norm(dim=-1) < self.c.small_cmd_zero
        c[small, :2] = 0.0
        c[torch.rand(k, device=self.dev) < self.c.rel_standing] = 0.0
        return c

    def reset(self, env_ids):
        self.cmd[env_ids] = self.sample(len(env_ids)); self.timer[env_ids] = 0.0

    def step(self, dt):
        self.timer += dt
        due = (self.timer >= self.c.resample_s).nonzero(as_tuple=False).squeeze(-1)
        if len(due): self.reset(due)
        return due


# ------------------------------------------------------------------------------------------------- rewards
def track_lin_vel_xy_exp(cmd, lin_vel_b, std2):
    return torch.exp(-(cmd[:, :2] - lin_vel_b[:, :2]).pow(2).sum(-1) / std2)


def track_ang_vel_z_exp(cmd, ang_vel_b, std2):
    return torch.exp(-(cmd[:, 2] - ang_vel_b[:, 2]).pow(2) / std2)


def lin_vel_z_l2(lin_vel_b): return lin_vel_b[:, 2].pow(2)
def ang_vel_xy_l2(ang_vel_b): return ang_vel_b[:, :2].pow(2).sum(-1)
def flat_orientation_l2(gravity_b): return gravity_b[:, :2].pow(2).sum(-1)
def joint_torques_l2(tau): return tau.pow(2).sum(-1)
def joint_acc_l2(qdd): return qdd.pow(2).sum(-1)
def action_rate_l2(a, a_prev): return (a - a_prev).pow(2).sum(-1)


def feet_air_time(last_air_time, first_contact, cmd, threshold, cmd_min=0.1):
    """Isaac Lab locomotion mdp.feet_air_time: at touchdown, reward (air time - threshold) per foot; only when moving.
    last_air_time, first_contact: [N, F]."""
    r = ((last_air_time - threshold) * first_contact.float()).sum(-1)
    return r * (cmd[:, :2].norm(dim=-1) > cmd_min).float()


def undesired_contacts(force_hist, threshold):
    """force_hist: [N, H, B, 3] contact-force history of the watched bodies. Count bodies whose max |F| > threshold."""
    return (force_hist.norm(dim=-1).max(dim=1).values > threshold).float().sum(-1)


def illegal_contact(force_hist, threshold):
    """[N, H, B, 3] -> bool [N]: any watched body above threshold in the history (base-contact termination)."""
    return (force_hist.norm(dim=-1).max(dim=1).values > threshold).any(-1)


def tilted(gravity_b, max_tilt_deg):
    return -gravity_b[:, 2] < math.cos(math.radians(max_tilt_deg))


TERMS = ("track_lin", "track_ang", "lin_vel_z", "ang_vel_xy", "orientation", "torques", "joint_acc", "action_rate",
         "air_time", "undesired")


def reward_terms(c: TaskCfg, cmd, lin_vel_b, ang_vel_b, gravity_b, tau, qdd, a, a_prev,
                 last_air=None, first_contact=None, thigh_forces=None):
    """{name: (weight, value[N])}. Contact terms are skipped (weight 0) when their inputs are None."""
    z = torch.zeros(cmd.shape[0], device=cmd.device)
    return {
        "track_lin": (c.w_track_lin, track_lin_vel_xy_exp(cmd, lin_vel_b, c.std2_lin)),
        "track_ang": (c.w_track_ang, track_ang_vel_z_exp(cmd, ang_vel_b, c.std2_ang)),
        "lin_vel_z": (c.w_lin_vel_z, lin_vel_z_l2(lin_vel_b)),
        "ang_vel_xy": (c.w_ang_vel_xy, ang_vel_xy_l2(ang_vel_b)),
        "orientation": (c.w_orientation, flat_orientation_l2(gravity_b)),
        "torques": (c.w_torques, joint_torques_l2(tau)),
        "joint_acc": (c.w_joint_acc, joint_acc_l2(qdd)),
        "action_rate": (c.w_action_rate, action_rate_l2(a, a_prev)),
        "air_time": (c.w_air_time if last_air is not None else 0.0,
                     feet_air_time(last_air, first_contact, cmd, c.air_threshold) if last_air is not None else z),
        "undesired": (c.w_undesired if thigh_forces is not None else 0.0,
                      undesired_contacts(thigh_forces, c.contact_threshold) if thigh_forces is not None else z),
    }


def total_reward(terms, dt):
    r = None
    for w, v in terms.values():
        if w: r = w * v * dt if r is None else r + w * v * dt
    return r


# ------------------------------------------------------------------------------------------------- curriculum
class PathTracker:
    """Walked vs commanded planar path per episode, for locorl.terrain.curriculum_moves_path (commands change mid-episode,
    so the expected path integrates |cmd_xy| instead of using the final command)."""
    def __init__(self, num_envs, device="cpu"):
        self.walked = torch.zeros(num_envs, device=device); self.expected = torch.zeros(num_envs, device=device)
        self.elapsed = torch.zeros(num_envs, device=device)

    def step(self, lin_vel_w_xy, cmd, dt):
        self.walked += lin_vel_w_xy.norm(dim=-1) * dt
        self.expected += cmd[:, :2].norm(dim=-1) * dt
        self.elapsed += dt

    def mean_cmd_speed(self, ids):
        return self.expected[ids] / self.elapsed[ids].clamp(min=1e-6)

    def reset(self, ids):
        self.walked[ids] = 0; self.expected[ids] = 0; self.elapsed[ids] = 0
