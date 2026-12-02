"""Isaac Lab DirectRLEnv: NavBot-EN01 self-balancing + velocity tracking on wheels, with a commanded leg length.
The policy drives only the two wheel torques. The legs are position-controlled through the REAL four-bar kinematics:
leg-length command -> hip angle (tables from kinematics.py); the knee/rod joints are passive and close through the
loop-closure joint added by import_urdf.py. Import ONLY after AppLauncher has started Isaac Sim."""
import json, math, os
import torch
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from navbot_en01.tables import LegTables
import sys as _sys
_sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 3, "common"))
from locorl.randomization import DRRanges, ActionObsDR, make_events, noise_vector
from locorl.terrain import TerrainSpec, make_terrain, curriculum_moves

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
USD = os.path.join(ROOT, "assets/usd/navbot_en01/navbot_en01/navbot_en01.usda")
INFO = json.load(open(os.path.join(ROOT, "assets/model/model_info.json")))
WHEEL_R = INFO["wheel_radius"]


@configclass
class NavbotCfg(DirectRLEnvCfg):
    decimation = 4                       # policy 50 Hz, physics 200 Hz
    episode_length_s = 20.0
    action_space = 2                     # left/right wheel torque
    observation_space = 3 + 3 + 3 + 3 + 2 + 2 + 2
    state_space = 0
    sim: SimulationCfg = SimulationCfg(dt=1 / 200, render_interval=4)
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=2048, env_spacing=1.0, replicate_physics=True)
    robot: ArticulationCfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=USD,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, max_depenetration_velocity=1.0),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False, solver_position_iteration_count=16, solver_velocity_iteration_count=4)),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.045), joint_pos={".*": 0.0}),
        actuators={   # ASSUMED hardware limits: STS3032 ~0.45 N*m stall, 2208 gimbal motor ~0.1 N*m; tune to the real robot
            "hip": ImplicitActuatorCfg(joint_names_expr=["hip_.*"], stiffness=3.0, damping=0.05, effort_limit_sim=0.45),
            "passive": ImplicitActuatorCfg(joint_names_expr=["knee_.*", "rod_.*"], stiffness=0.0, damping=1e-4,
                                           effort_limit_sim=1.0),
            "wheel": ImplicitActuatorCfg(joint_names_expr=["wheel_.*"], stiffness=0.0, damping=0.0,
                                         effort_limit_sim=0.1, velocity_limit_sim=60.0),
        })
    wheel_torque = 0.1
    cmd_range = ((-0.4, 0.4), (-1.5, 1.5), (0.045, 0.085))   # vx [m/s], yaw rate [rad/s], leg length [m]
    max_tilt_deg = 35.0                  # firmware's "uncontrollable_angle"
    w_lin, w_yaw, w_up, w_rate, w_tq, w_side = 2.0, 1.0, 1.0, -0.05, -0.2, -0.5
    # domain randomisation (sim-to-real); see common/locorl/randomization.py. Pushes replace the old unused push_vel.
    dr_on = True
    dr = DRRanges(push_vel=0.3, obs_noise={"lin_vel": 0.05, "ang_vel": 0.1, "gravity": 0.03, "wheel_vel": 0.05, "hip_err": 0.01})
    events = make_events(dr, gain_joints="hip_.*")     # wheels are torque-driven (kp=kd=0): strength via ActionObsDR

    # terrain (see common/locorl/terrain.py); disable_terrain() falls back to a flat plane
    terrain_spec = TerrainSpec(flat=0.3, rough=0.3, slope_up=0.2, slope_down=0.2, stairs=0.0,
                               rough_max=0.006, slope_max=0.1)   # wheels: no stairs; bumps < wheel radius
    terrain = make_terrain(terrain_spec)

    def disable_terrain(self):
        self.terrain_spec = None; self.terrain = make_terrain(None)

    def disable_dr(self):
        """Nominal physics: no randomisation, pushes, delay or noise (fallback / ablation)."""
        self.dr_on = False; self.events = None


class NavbotEnv(DirectRLEnv):
    cfg: NavbotCfg

    def __init__(self, cfg, render_mode=None, **kw):
        super().__init__(cfg, render_mode, **kw)
        names = self.robot.data.joint_names
        idx = lambda pats: torch.tensor([names.index(f"{p}_{s}") for p in pats for s in "lr"], device=self.device)
        self.hip_idx, self.knee_idx, self.rod_idx, self.wheel_idx = idx(["hip"]), idx(["knee"]), idx(["rod"]), idx(["wheel"])
        self.tab = LegTables(self.device)
        self.actions = torch.zeros(self.num_envs, 2, device=self.device); self.last_actions = torch.zeros_like(self.actions)
        layout = [("lin_vel", 3), ("ang_vel", 3), ("gravity", 3), ("cmd", 3), ("wheel_vel", 2), ("hip_err", 2), ("act", 2)]
        self.dr = ActionObsDR(self.num_envs, 2, noise_vector(layout, cfg.dr.obs_noise), cfg.dr, self.device, cfg.dr_on)
        self.exec_actions = torch.zeros_like(self.actions)
        self.cmd = torch.zeros(self.num_envs, 3, device=self.device)
        self.lo = torch.tensor([r[0] for r in cfg.cmd_range], device=self.device)
        self.hi = torch.tensor([r[1] for r in cfg.cmd_range], device=self.device)
        self.hip_tgt = torch.zeros(self.num_envs, 2, device=self.device)
        self.tilt_cos = math.cos(math.radians(cfg.max_tilt_deg))

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot)
        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self.terrain = self.cfg.terrain.class_type(self.cfg.terrain)      # plane, or generated tiles + curriculum
        self.scene.clone_environments(copy_from_source=False)
        self.scene.articulations["robot"] = self.robot
        sim_utils.DomeLightCfg(intensity=2000.0).func("/World/Light", sim_utils.DomeLightCfg(intensity=2000.0))

    def terrain_spec_on(self):
        return self.cfg.terrain_spec is not None and self.cfg.terrain.terrain_type == "generator"

    def terrain_level(self):
        """Mean curriculum level (0 = easiest); logged by preflight/play."""
        lv = getattr(self.terrain, "terrain_levels", None)
        return float(lv.float().mean()) if lv is not None else 0.0

    def _pre_physics_step(self, actions):
        self.last_actions = self.actions.clone(); self.actions = actions.clamp(-1, 1)
        self.exec_actions = self.dr.action(self.actions)      # delay + motor (torque constant) strength
        th, *_ = self.tab.joints_for_length(self.cmd[:, 2])
        self.hip_tgt = th[:, None].expand(-1, 2)

    def _apply_action(self):
        self.robot.set_joint_position_target(self.hip_tgt, joint_ids=self.hip_idx)
        # joint order in hip_idx/wheel_idx is [l, r]; positive wheel torque rolls the robot forward (axis +y)
        self.robot.set_joint_effort_target(self.exec_actions * self.cfg.wheel_torque, joint_ids=self.wheel_idx)

    def _get_observations(self):
        d = self.robot.data
        obs = torch.cat([d.root_lin_vel_b, d.root_ang_vel_b, d.projected_gravity_b, self.cmd,
                         d.joint_vel[:, self.wheel_idx] * 0.05, d.joint_pos[:, self.hip_idx] - self.hip_tgt, self.actions], -1)
        return {"policy": self.dr.noise(obs)}

    def _get_rewards(self):
        d, c = self.robot.data, self.cfg
        vx_err = (self.cmd[:, 0] - d.root_lin_vel_b[:, 0]).pow(2)
        wz_err = (self.cmd[:, 1] - d.root_ang_vel_b[:, 2]).pow(2)
        up = -d.projected_gravity_b[:, 2]                                # 1 when upright
        return (c.w_lin * torch.exp(-vx_err / 0.04) + c.w_yaw * torch.exp(-wz_err / 0.5) + c.w_up * up
                + c.w_rate * (self.actions - self.last_actions).pow(2).sum(-1)
                + c.w_tq * self.actions.pow(2).sum(-1) + c.w_side * d.root_lin_vel_b[:, 1].pow(2))

    def _get_dones(self):
        d = self.robot.data
        return (-d.projected_gravity_b[:, 2] < self.tilt_cos), self.episode_length_buf >= self.max_episode_length - 1

    def _reset_idx(self, env_ids):
        if env_ids is None: env_ids = self.robot._ALL_INDICES
        if self.terrain_spec_on():                      # curriculum: judge the finished episode before resetting it
            dist = (self.robot.data.root_pos_w[env_ids, :2] - self.terrain.env_origins[env_ids, :2]).norm(dim=-1)
            up, down = curriculum_moves(dist, self.cmd[env_ids, :1].norm(dim=-1), self.cfg.episode_length_s,
                                        self.cfg.terrain_spec.tile)
            self.terrain.update_env_origins(env_ids, up, down)
        super()._reset_idx(env_ids)
        n, dev = len(env_ids), self.device
        u = torch.rand(n, 3, device=dev); cmd = self.lo + u * (self.hi - self.lo)
        cmd[torch.rand(n, device=dev) < 0.25, :2] = 0.0                   # balance-in-place episodes
        self.cmd[env_ids] = cmd
        th, knee, rod, _ = self.tab.joints_for_length(cmd[:, 2])
        q = self.robot.data.default_joint_pos[env_ids].clone()
        q[:, self.hip_idx] = th[:, None]; q[:, self.knee_idx] = knee[:, None]; q[:, self.rod_idx] = rod[:, None]
        root = self.robot.data.default_root_state[env_ids].clone()
        root[:, :3] += self.terrain.env_origins[env_ids]
        root[:, 2] = (self.terrain.env_origins[env_ids, 2] + self.tab.base_height(cmd[:, 2], WHEEL_R)
                      + (0.008 if self.terrain_spec_on() else 0.002))
        pitch = (torch.rand(n, device=dev) - 0.5) * 0.1                   # +-3 deg start tilt
        root[:, 3] = torch.cos(pitch / 2); root[:, 4] = 0; root[:, 5] = torch.sin(pitch / 2); root[:, 6] = 0
        root[:, 7:] = 0
        self.robot.write_root_pose_to_sim(root[:, :7], env_ids); self.robot.write_root_velocity_to_sim(root[:, 7:], env_ids)
        self.robot.write_joint_state_to_sim(q, torch.zeros_like(q), None, env_ids)
        self.actions[env_ids] = 0; self.last_actions[env_ids] = 0; self.dr.reset(env_ids)
