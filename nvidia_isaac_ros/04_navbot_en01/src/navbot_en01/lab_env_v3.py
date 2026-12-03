"""NavBot-EN01 balance + velocity tracking for Isaac Lab v3 (Isaac Sim 6.2, PhysX backend).

Minimal port of lab_env.py (which targeted the pre-v3 API): flat ground, no domain randomisation or terrain yet.
Policy drives the two wheel torques; legs are position-controlled to the hip angle for the commanded leg length
(real four-bar tables); knee/rod joints are passive and close through the loop joints from import_urdf.py.
The loop needs PhysX: Newton/MuJoCo-Warp gave knee errors up to 36 deg on this USD (see HISTORY.md).
Import ONLY after AppLauncher has started."""
from __future__ import annotations

import json, math, os
from collections.abc import Sequence

import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg, AssetBaseCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab_isaacsim.physics import PhysxCfg

from navbot_en01.tables import LegTables
import sys as _sys
_sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 3, "common"))
from locorl.terrain import TerrainSpec, make_terrain, curriculum_moves_path

# Wheels are 18.5 mm in radius and the policy is blind, so heights stay in millimetres: rough <= 8 mm, slopes <= 0.15
# (8.5 deg), pyramid stairs <= 10 mm (about half a wheel radius). Difficulty is a curriculum of 10 rows (see terrain.py).
TERRAIN = TerrainSpec(flat=0.2, rough=0.25, slope_up=0.2, slope_down=0.2, stairs=0.15,
                      rough_max=0.008, slope_max=0.15, step_max=0.01, step_width=0.12)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
USD = os.path.join(ROOT, "assets/usd/navbot_en01/navbot_en01/navbot_en01.usda")
INFO = json.load(open(os.path.join(ROOT, "assets/model/model_info.json")))
WHEEL_R = INFO["wheel_radius"]

ROBOT_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=USD,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, max_depenetration_velocity=1.0),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=16, solver_velocity_iteration_count=4),
    ),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.045), joint_pos={".*": 0.0}),
    actuators={   # ASSUMED hardware limits: STS3032 ~0.45 N*m stall, 2208 gimbal motor ~0.1 N*m
        "hip": ImplicitActuatorCfg(joint_names_expr=["hip_.*"], stiffness=3.0, damping=0.05, joint_effort_limit=0.45),
        "passive": ImplicitActuatorCfg(joint_names_expr=["knee_.*", "rod_.*"], stiffness=0.0, damping=1e-4,
                                       joint_effort_limit=1.0),
        "wheel": ImplicitActuatorCfg(joint_names_expr=["wheel_.*"], stiffness=0.0, damping=0.0,
                                     joint_effort_limit=0.1, joint_velocity_limit=60.0),
    },
)


@configclass
class NavbotSceneCfg(InteractiveSceneCfg):
    terrain: TerrainImporterCfg = make_terrain(TERRAIN)      # replaces the flat ground; also defines env origins
    robot: ArticulationCfg = ROBOT_CFG
    light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=2000.0))


@configclass
class NavbotV3Cfg(DirectRLEnvCfg):
    decimation = 4                       # policy 50 Hz, physics 200 Hz
    episode_length_s = 20.0
    action_space = 2                     # left/right wheel torque
    observation_space = 3 + 3 + 3 + 3 + 2 + 2 + 2
    state_space = 0
    sim: SimulationCfg = SimulationCfg(dt=1 / 200, render_interval=4, physics=PhysxCfg())
    scene: NavbotSceneCfg = NavbotSceneCfg(num_envs=2048, env_spacing=1.0, replicate_physics=True)
    wheel_torque = 0.1
    cmd_range = ((-0.4, 0.4), (-1.5, 1.5), (0.045, 0.085))   # vx [m/s], yaw rate [rad/s], leg length [m]
    max_tilt_deg = 35.0                  # firmware's "uncontrollable_angle"
    w_lin, w_yaw, w_up, w_rate, w_tq, w_side = 2.0, 1.0, 1.0, -0.05, -0.2, -0.5
    terrain_spec = TERRAIN

    def disable_terrain(self):
        """Flat plane (evaluation on nominal ground / ablation)."""
        self.terrain_spec = None; self.scene.terrain = make_terrain(None)


class NavbotV3Env(DirectRLEnv):
    cfg: NavbotV3Cfg

    def __init__(self, cfg: NavbotV3Cfg, render_mode: str | None = None, **kw):
        super().__init__(cfg, render_mode, **kw)
        self.robot = self.scene["robot"]
        names = list(self.robot.joint_names)
        idx = lambda p: torch.tensor([names.index(f"{p}_{s}") for s in "lr"], device=self.device)
        self.hip_idx, self.knee_idx, self.rod_idx, self.wheel_idx = idx("hip"), idx("knee"), idx("rod"), idx("wheel")
        self.tab = LegTables(self.device)
        self.actions = torch.zeros(self.num_envs, 2, device=self.device)
        self.last_actions = torch.zeros_like(self.actions)
        self.cmd = torch.zeros(self.num_envs, 3, device=self.device)
        self.lo = torch.tensor([r[0] for r in cfg.cmd_range], device=self.device)
        self.hi = torch.tensor([r[1] for r in cfg.cmd_range], device=self.device)
        self.hip_tgt = torch.zeros(self.num_envs, 2, device=self.device)
        self.tilt_cos = math.cos(math.radians(cfg.max_tilt_deg))
        self.path = torch.zeros(self.num_envs, device=self.device)       # planar path walked this episode [m]

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.last_actions = self.actions.clone()
        self.actions = actions.clamp(-1, 1)
        th, *_ = self.tab.joints_for_length(self.cmd[:, 2])
        self.hip_tgt = th[:, None].expand(-1, 2)

    def _apply_action(self) -> None:
        self.robot.set_joint_position_target_index(target=self.hip_tgt, joint_ids=self.hip_idx)
        # joint order in hip_idx/wheel_idx is [l, r]; positive wheel torque rolls the robot forward (axis +y)
        self.robot.set_joint_effort_target_index(target=self.actions * self.cfg.wheel_torque, joint_ids=self.wheel_idx)

    def _get_observations(self) -> dict:
        d = self.robot.data
        obs = torch.cat([d.root_lin_vel_b.torch, d.root_ang_vel_b.torch, d.projected_gravity_b.torch, self.cmd,
                         d.joint_vel.torch[:, self.wheel_idx] * 0.05,
                         d.joint_pos.torch[:, self.hip_idx] - self.hip_tgt, self.actions], -1)
        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        d, c = self.robot.data, self.cfg
        lin, ang, g = d.root_lin_vel_b.torch, d.root_ang_vel_b.torch, d.projected_gravity_b.torch
        vx_err = (self.cmd[:, 0] - lin[:, 0]).pow(2)
        wz_err = (self.cmd[:, 1] - ang[:, 2]).pow(2)
        up = -g[:, 2]                                                    # 1 when upright
        self.path += lin[:, :2].norm(dim=-1) * self.step_dt              # for the terrain curriculum
        return (c.w_lin * torch.exp(-vx_err / 0.04) + c.w_yaw * torch.exp(-wz_err / 0.5) + c.w_up * up
                + c.w_rate * (self.actions - self.last_actions).pow(2).sum(-1)
                + c.w_tq * self.actions.pow(2).sum(-1) + c.w_side * lin[:, 1].pow(2))

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        g = self.robot.data.projected_gravity_b.torch
        return (-g[:, 2] < self.tilt_cos), self.episode_length_buf >= self.max_episode_length - 1

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        terrain = self.scene.terrain
        if self.cfg.terrain_spec is not None and terrain.cfg.terrain_type == "generator":
            # curriculum: judge the finished episode by path length and survival (circling under a yaw command
            # keeps the distance from the start small, so distance-from-origin demoted good policies)
            up, down = curriculum_moves_path(self.path[env_ids], self.cmd[env_ids, 0].abs(),
                                             self.episode_length_buf[env_ids] * self.step_dt,
                                             self.reset_time_outs[env_ids] & ~self.reset_terminated[env_ids],
                                             self.reset_terminated[env_ids])
            terrain.update_env_origins(env_ids, up, down)
        super()._reset_idx(env_ids)
        n, dev = len(env_ids), self.device
        u = torch.rand(n, 3, device=dev)
        cmd = self.lo + u * (self.hi - self.lo)
        cmd[torch.rand(n, device=dev) < 0.25, :2] = 0.0                  # balance-in-place episodes
        self.cmd[env_ids] = cmd
        th, knee, rod, _ = self.tab.joints_for_length(cmd[:, 2])
        q = self.robot.data.default_joint_pos.torch[env_ids].clone()
        q[:, self.hip_idx] = th[:, None]; q[:, self.knee_idx] = knee[:, None]; q[:, self.rod_idx] = rod[:, None]
        pose = self.robot.data.default_root_pose.torch[env_ids].clone()   # (x, y, z, qx, qy, qz, qw)
        pose[:, :3] += self.scene.env_origins[env_ids]
        clearance = 0.012 if self.cfg.terrain_spec is not None else 0.002     # rough tiles: noise up to rough_max
        pose[:, 2] = self.scene.env_origins[env_ids, 2] + self.tab.base_height(cmd[:, 2], WHEEL_R) + clearance
        pitch = (torch.rand(n, device=dev) - 0.5) * 0.1                   # +-3 deg start tilt about y
        pose[:, 3] = 0; pose[:, 4] = torch.sin(pitch / 2); pose[:, 5] = 0; pose[:, 6] = torch.cos(pitch / 2)
        self.robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
        self.robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=dev), env_ids=env_ids)
        self.robot.write_joint_position_to_sim_index(position=q, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q), env_ids=env_ids)
        self.actions[env_ids] = 0; self.last_actions[env_ids] = 0; self.path[env_ids] = 0

    def terrain_level(self) -> float:
        """Mean curriculum row (0 = easiest, rows-1 = hardest); 0 on a flat plane."""
        lv = getattr(self.scene.terrain, "terrain_levels", None)
        return float(lv.float().mean()) if lv is not None else 0.0

    def log_metrics(self) -> dict:
        return {"terrain": self.terrain_level()}
