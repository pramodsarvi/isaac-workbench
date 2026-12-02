"""Isaac Lab DirectRLEnv: velocity-command walking for Open Duck Mini v2.
Import ONLY after AppLauncher has started Isaac Sim (isaaclab imports need the app)."""
import math, os
import torch
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.utils import configclass

from micro_duck.tricks import STAND

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
USD = os.path.join(ROOT, "assets/usd/micro_duck/robot/robot.usda")
LEG = ["left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
       "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle"]


@configclass
class DuckWalkCfg(DirectRLEnvCfg):
    decimation = 4                       # policy 50 Hz, physics 200 Hz
    episode_length_s = 15.0
    action_space = len(LEG)
    observation_space = 3 + 3 + 3 + 3 + 3 * len(LEG)   # lin vel, ang vel, gravity, cmd, q, qd, last act
    state_space = 0
    sim: SimulationCfg = SimulationCfg(dt=1 / 200, render_interval=4)
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=2048, env_spacing=1.0, replicate_physics=True)
    robot: ArticulationCfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=USD, activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, max_depenetration_velocity=1.0),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False, solver_position_iteration_count=8, solver_velocity_iteration_count=1)),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.17), joint_pos=dict(STAND)),
        actuators={"servos": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=6.0, damping=0.2,
                                                 effort_limit_sim=3.5, velocity_limit_sim=20.0, armature=0.027)},
    )
    action_scale = 0.3
    cmd_range = ((-0.15, 0.25), (-0.1, 0.1), (-0.8, 0.8))   # vx, vy (m/s), yaw rate (rad/s)
    min_height, min_upright = 0.09, 0.5
    # reward weights
    w_lin, w_yaw, w_upright, w_height = 2.0, 1.0, 0.5, 0.5
    w_vz, w_rate, w_torque, w_pose = -1.0, -0.02, -1e-3, -0.3
    # gait: reward foot air time on touchdown (stops the "stand still and collect upright/height reward" optimum)
    contact: ContactSensorCfg | None = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/.*_foot", history_length=3, track_air_time=True)
    w_air, air_target = 1.0, 0.15

    def disable_contacts(self):
        """Fallback when the foot sensor cannot be created (prim path / API mismatch): train without the gait term."""
        self.contact = None; self.w_air = 0.0; self.robot.spawn.activate_contact_sensors = False


class DuckWalkEnv(DirectRLEnv):
    cfg: DuckWalkCfg

    def __init__(self, cfg, render_mode=None, **kw):
        super().__init__(cfg, render_mode, **kw)
        names = self.robot.data.joint_names
        self.leg_idx = torch.tensor([names.index(j) for j in LEG], device=self.device)   # by NAME
        self.default_q = self.robot.data.default_joint_pos.clone()
        self.default_leg = self.default_q[:, self.leg_idx]
        self.actions = torch.zeros(self.num_envs, len(LEG), device=self.device)
        self.last_actions = torch.zeros_like(self.actions)
        self.cmd = torch.zeros(self.num_envs, 3, device=self.device)
        self.cmd_lo = torch.tensor([r[0] for r in cfg.cmd_range], device=self.device)
        self.cmd_hi = torch.tensor([r[1] for r in cfg.cmd_range], device=self.device)
        self.target_h = float(self.robot.data.default_root_state[0, 2])

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot)
        sim_utils.GroundPlaneCfg(physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=1.0, dynamic_friction=1.0)).func("/World/ground", sim_utils.GroundPlaneCfg())
        self.scene.clone_environments(copy_from_source=False)
        self.scene.articulations["robot"] = self.robot
        self.contact = None
        if self.cfg.contact is not None:
            self.contact = ContactSensor(self.cfg.contact); self.scene.sensors["contact"] = self.contact
        sim_utils.DomeLightCfg(intensity=2000.0).func("/World/Light", sim_utils.DomeLightCfg(intensity=2000.0))

    def _pre_physics_step(self, actions):
        self.last_actions = self.actions.clone()
        self.actions = actions.clamp(-1, 1)

    def _apply_action(self):
        tgt = self.default_q.clone()
        tgt[:, self.leg_idx] = self.default_leg + self.cfg.action_scale * self.actions
        self.robot.set_joint_position_target(tgt)      # head/antennas held at default

    def _get_observations(self):
        d = self.robot.data
        obs = torch.cat([d.root_lin_vel_b, d.root_ang_vel_b, d.projected_gravity_b, self.cmd,
                         d.joint_pos[:, self.leg_idx] - self.default_leg,
                         d.joint_vel[:, self.leg_idx] * 0.05, self.actions], dim=-1)
        return {"policy": obs}

    def _get_rewards(self):
        d, c = self.robot.data, self.cfg
        lin_err = (self.cmd[:, :2] - d.root_lin_vel_b[:, :2]).pow(2).sum(-1)
        yaw_err = (self.cmd[:, 2] - d.root_ang_vel_b[:, 2]).pow(2)
        upright = -d.projected_gravity_b[:, 2]                       # 1 when level
        r = (c.w_lin * torch.exp(-lin_err / 0.05) + c.w_yaw * torch.exp(-yaw_err / 0.2)
             + c.w_upright * upright
             + c.w_height * torch.exp(-((d.root_pos_w[:, 2] - self.scene.env_origins[:, 2] - self.target_h) / 0.02).pow(2))
             + c.w_vz * d.root_lin_vel_b[:, 2].pow(2)
             + c.w_rate * (self.actions - self.last_actions).pow(2).sum(-1)
             + c.w_torque * d.applied_torque[:, self.leg_idx].pow(2).sum(-1)
             + c.w_pose * (d.joint_pos[:, self.leg_idx] - self.default_leg)[:, [0, 1, 5, 6]].pow(2).sum(-1))
        if self.contact is not None and c.w_air:
            first = self.contact.compute_first_contact(self.step_dt)
            air = ((self.contact.data.last_air_time - c.air_target) * first).sum(-1)
            r = r + c.w_air * air * (self.cmd.norm(dim=-1) > 0.05)      # only when asked to move
        return r

    def _get_dones(self):
        d = self.robot.data
        h = d.root_pos_w[:, 2] - self.scene.env_origins[:, 2]
        fell = (h < self.cfg.min_height) | (-d.projected_gravity_b[:, 2] < self.cfg.min_upright)
        return fell, self.episode_length_buf >= self.max_episode_length - 1

    def _reset_idx(self, env_ids):
        if env_ids is None: env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)
        n = len(env_ids)
        q = self.default_q[env_ids] + 0.05 * torch.randn(n, self.default_q.shape[1], device=self.device)
        root = self.robot.data.default_root_state[env_ids].clone()
        root[:, :3] += self.scene.env_origins[env_ids]
        self.robot.write_root_pose_to_sim(root[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(root[:, 7:], env_ids)
        self.robot.write_joint_state_to_sim(q, torch.zeros_like(q), None, env_ids)
        u = torch.rand(n, 3, device=self.device)
        self.cmd[env_ids] = self.cmd_lo + u * (self.cmd_hi - self.cmd_lo)
        self.cmd[env_ids[torch.rand(n, device=self.device) < 0.2]] = 0.0   # 20% stand-still
        self.actions[env_ids] = 0; self.last_actions[env_ids] = 0
