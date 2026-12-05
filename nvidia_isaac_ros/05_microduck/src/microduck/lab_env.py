"""Isaac Lab DirectRLEnv: Microduck velocity (walking) task with Pollen's reward recipe (src/microduck/velocity_task.py).
Import ONLY after AppLauncher has started Isaac Sim. Loads only the Isaac USD written by scripts/import_mjcf.py.

Physics side here (Isaac Lab): XL330 servos as implicit PD (REAL gains, metal-gear torque caps) with a per-env 3-6
physics-step command delay, foot friction / trunk mass / joint armature+friction randomisation, pushes, CoM curricula.
Policy side (velocity_task.py, pure torch): commands, rewards, curricula, actor obs noise/lag/bias, critic obs.
Curricula use iterations = common_step_counter // 24 (steps per env per PPO iteration), as upstream."""
import json, math, os, sys
import torch
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply

from microduck.model import ACTUATED, LEG, HEAD, HOME, REAL, METAL_GEAR, FOOT_BODIES, FOOT_SITE_OFFSET, IMU_BODY
from microduck import velocity_task as vt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 3, "common"))
from locorl.terrain import make_terrain

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_report = os.path.join(ROOT, "logs/import_report.json")
USD = (json.load(open(_report))["usd"] if os.path.exists(_report) else os.path.join(ROOT, "assets/usd/microduck/microduck.usda"))
TASK = vt.VelTaskCfg()
NJ = len(ACTUATED)


def _events(t: vt.VelTaskCfg):
    from isaaclab.envs import mdp
    from isaaclab.managers import EventTermCfg as Ev, SceneEntityCfg

    @configclass
    class Events:
        foot_friction = Ev(func=mdp.randomize_rigid_body_material, mode="startup", params={
            "asset_cfg": SceneEntityCfg("robot", body_names=list(FOOT_BODIES)),
            "static_friction_range": t.foot_friction, "dynamic_friction_range": t.foot_friction,
            "restitution_range": (0.0, 0.0), "num_buckets": 64})
        trunk_mass = Ev(func=mdp.randomize_rigid_body_mass, mode="startup", params={
            "asset_cfg": SceneEntityCfg("robot", body_names=[IMU_BODY]),
            "mass_distribution_params": t.trunk_mass_scale, "operation": "scale", "recompute_inertia": True})
        joint_params = Ev(func=mdp.randomize_joint_parameters, mode="startup", params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=ACTUATED),
            "friction_distribution_params": t.joint_friction_scale,
            "armature_distribution_params": t.armature_scale, "operation": "scale", "distribution": "uniform"})
        push = Ev(func=mdp.push_by_setting_velocity, mode="interval", interval_range_s=t.push_every_s, params={
            "velocity_range": {"x": (-t.push_vel, t.push_vel), "y": (-t.push_vel, t.push_vel)}})
    return Events()


def _actuators():
    def grp(names, cap):
        return ImplicitActuatorCfg(joint_names_expr=names, stiffness=REAL["kp"], damping=REAL["kd"], effort_limit_sim=cap,
                                   velocity_limit_sim=10.0, armature=REAL["armature"], friction=REAL["friction"])
    plastic = [j for j in ACTUATED if j not in METAL_GEAR]
    return {"metal_gear": grp(list(METAL_GEAR), REAL["max_torque"][METAL_GEAR[0]]),
            "plastic": grp(plastic, REAL["max_torque"][plastic[0]])}


@configclass
class MicroduckCfg(DirectRLEnvCfg):
    decimation = TASK.decimation
    episode_length_s = TASK.episode_s
    action_space = NJ
    observation_space = vt.actor_obs_dim(NJ)          # 61, upstream order
    critic_space = vt.critic_obs_dim(NJ)              # 76 (asymmetric critic; returned as obs["critic"])
    state_space = 0
    sim: SimulationCfg = SimulationCfg(dt=TASK.physics_dt, render_interval=TASK.decimation)
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4096, env_spacing=1.0, replicate_physics=True)
    robot: ArticulationCfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=USD, activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, max_depenetration_velocity=1.0),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False, solver_position_iteration_count=8, solver_velocity_iteration_count=1)),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.125), joint_pos=dict(HOME)),
        actuators=_actuators(),
    )
    action_scale = 1.0                                # upstream: target = HOME + 1.0 * action
    task: vt.VelTaskCfg = TASK
    contact: ContactSensorCfg | None = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/.*ankle_.*", history_length=3, track_air_time=True)
    dr_on = True
    events = _events(TASK)
    terrain_spec = None                               # upstream's main task is flat
    terrain = make_terrain(None)

    # flags used by common/locorl/flags.py and the preflight fallback chain
    def disable_contacts(self):
        """Foot contact from foot height instead of the PhysX contact sensor (prim path / API mismatch fallback)."""
        self.contact = None
    def disable_terrain(self):
        self.terrain_spec = None; self.terrain = make_terrain(None)
    def disable_dr(self):
        """Nominal: no physics DR, pushes, actuator delay or actor-obs noise/lag/bias/misalignment."""
        self.dr_on = False; self.events = None


class MicroduckEnv(DirectRLEnv):
    cfg: MicroduckCfg

    def __init__(self, cfg, render_mode=None, **kw):
        super().__init__(cfg, render_mode, **kw)
        t, n, dev = cfg.task, self.num_envs, self.device
        d = self.robot.data
        names = list(d.joint_names)
        missing = [j for j in ACTUATED if j not in names]
        assert not missing, f"joints missing in USD: {missing} (have {names})"
        self.j = torch.tensor([names.index(j) for j in ACTUATED], device=dev)          # by NAME
        self.leg = torch.tensor([ACTUATED.index(j) for j in LEG], device=dev)
        self.head = torch.tensor([ACTUATED.index(j) for j in HEAD], device=dev)
        self.home = torch.tensor([HOME[j] for j in ACTUATED], device=dev).expand(n, NJ)
        self.foot_ids = self.robot.find_bodies(list(FOOT_BODIES), preserve_order=True)[0]
        self.foot_off = torch.tensor([FOOT_SITE_OFFSET[b] for b in FOOT_BODIES], device=dev).expand(n, 2, 3)
        if self.robot.find_bodies(IMU_BODY)[0] != [0]:
            print(f"[microduck] note: root body is {d.body_names[0]}, not {IMU_BODY}; IMU obs use the root frame", flush=True)
        lim = d.soft_joint_pos_limits[0, self.j]; self.q_lo, self.q_hi = lim[:, 0], lim[:, 1]
        self.std_s = vt.joint_std_vector(LEG, t.std_standing).to(dev); self.std_w = vt.joint_std_vector(LEG, t.std_walking).to(dev)

        self.cmds = vt.Commands(t, n, dev)
        self.actor_obs = vt.ActorObs(t, n, NJ, dev, enabled=cfg.dr_on); self.actor_obs.startup()
        self.swing = vt.FeetSwingHeight(n, 2, dev)
        self.head_bias = vt.HeadPoseBias(n, dev, t.dt, t.head_bias_tau_s)
        self.contact_est = vt.ContactFromHeight(n, 2, dev)
        self.actions = torch.zeros(n, NJ, device=dev); self.last_actions = torch.zeros_like(self.actions)
        # actuator delay: ring of joint targets per physics step, per-env delay in [3, 6] physics steps
        D = t.action_delay_physics_steps[1] + 1
        self.tgt_hist = self.home.unsqueeze(0).repeat(D, 1, 1).contiguous()
        self.delay = torch.zeros(n, dtype=torch.long, device=dev); self.ar = torch.arange(n, device=dev)
        self.it = 0; self._com_stage = None; self._com_default = None
        self.terms = {}

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot)
        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self.terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        self.scene.clone_environments(copy_from_source=False)
        self.scene.articulations["robot"] = self.robot
        self.contact = None
        if self.cfg.contact is not None:
            self.contact = ContactSensor(self.cfg.contact); self.scene.sensors["contact"] = self.contact
        sim_utils.DomeLightCfg(intensity=2000.0).func("/World/Light", sim_utils.DomeLightCfg(intensity=2000.0))

    def terrain_level(self): return 0.0

    # ---------------------------------------------------------------- curricula (iteration based, like upstream)
    def _curricula(self):
        it = int(self.common_step_counter) // vt.ITER_STEPS
        if it == self.it and self._com_stage is not None: return
        self.it = it; t = self.cfg.task
        self.cmds.apply_curriculum(it)
        self.w_action_rate = vt.stage_value(t.action_rate_stages, it)
        self.w_head_bias = vt.stage_value(t.head_bias_stages, it)
        stage = (vt.stage_value(t.trunk_com_stages, it), vt.stage_value(t.head_com_stages, it))
        if self.cfg.dr_on and stage != self._com_stage:
            self._randomize_com(*stage)
        self._com_stage = stage

    def _randomize_com(self, trunk_r, head_r):
        """Uniform CoM offsets (m) on trunk and head bodies around the USD values; widened by the curriculum."""
        try:
            view = self.robot.root_physx_view
            coms = view.get_coms().clone()                          # [N, B, 7] (pos, quat), CPU
            if self._com_default is None: self._com_default = coms.clone()
            names = list(self.robot.data.body_names)
            for key, r in ((IMU_BODY, trunk_r), ("head", head_r)):
                ids = [i for i, b in enumerate(names) if (b == key if key == IMU_BODY else key in b)]
                for i in ids:
                    coms[:, i, :3] = self._com_default[:, i, :3] + (torch.rand(coms.shape[0], 3) * 2 - 1) * r
            view.set_coms(coms, torch.arange(coms.shape[0]))
        except Exception as ex:                                     # keep training; DR is optional
            print(f"[microduck] CoM randomisation skipped: {type(ex).__name__}: {ex}", flush=True)

    # ---------------------------------------------------------------- actions
    def _pre_physics_step(self, actions):
        self._curricula()
        self.cmds.step(self.step_dt)
        self.last_actions = self.actions.clone()
        self.actions = actions.clamp(-3.0, 3.0)                     # NaN/outlier guard; joint limits clip further
        self.target = self.home + self.cfg.action_scale * self.actions

    def _apply_action(self):                                        # every physics step
        self.tgt_hist = torch.roll(self.tgt_hist, 1, 0); self.tgt_hist[0] = self.target
        tgt = self.tgt_hist[self.delay, self.ar]
        self.robot.set_joint_position_target(tgt, joint_ids=self.j)

    # ---------------------------------------------------------------- state helpers
    def _feet(self):
        d = self.robot.data
        p = d.body_pos_w[:, self.foot_ids]; q = d.body_quat_w[:, self.foot_ids]
        r = quat_apply(q.reshape(-1, 4), self.foot_off.reshape(-1, 3)).reshape(-1, 2, 3)
        pos = p + r
        vel = d.body_lin_vel_w[:, self.foot_ids] + torch.cross(d.body_ang_vel_w[:, self.foot_ids], r, dim=-1)
        h = pos[:, :, 2] - self.terrain.env_origins[:, 2:3]          # flat ground (upstream main task)
        return h, vel

    def _contacts(self, h):
        if self.contact is not None:
            cd = self.contact.data
            forces = cd.net_forces_w                                  # [N, 2, 3]
            in_c = forces.norm(dim=-1) > 0.05
            return in_c, cd.current_air_time, self.contact.compute_first_contact(self.step_dt), forces
        in_c, air, first = self.contact_est.update(h, self.step_dt)
        return in_c, air, first, torch.zeros(self.num_envs, 2, 3, device=self.device)

    def _angular_momentum(self):
        """sum_i m_i (p_i - c) x (v_i - v_c) about the whole-body CoM (link inertias ignored; approximation)."""
        d = self.robot.data
        if not hasattr(self, "_mass"):
            self._mass = self.robot.root_physx_view.get_masses().to(self.device)       # [N, B]
        m = self._mass[..., None]; M = m.sum(1, keepdim=True)
        p, v = d.body_com_pos_w if hasattr(d, "body_com_pos_w") else d.body_pos_w, d.body_lin_vel_w
        c = (m * p).sum(1, keepdim=True) / M; vc = (m * v).sum(1, keepdim=True) / M
        return (m * torch.cross(p - c, v - vc, dim=-1)).sum(1)

    # ---------------------------------------------------------------- obs
    def _get_observations(self):
        d = self.robot.data
        q_rel = d.joint_pos[:, self.j] - self.home; qd = d.joint_vel[:, self.j]
        twist = self.cmds.effective_twist
        actor = self.actor_obs(d.root_ang_vel_b, d.projected_gravity_b, q_rel, qd, self.actions, twist,
                               self.cmds.head, self.cmds.body)
        h, _ = self._feet(); in_c, air, _, forces = self._contacts(h)
        critic = torch.cat([d.root_ang_vel_b, d.projected_gravity_b, q_rel, qd, self.actions, twist, self.cmds.head,
                            self.cmds.body, d.root_lin_vel_b, h, air, in_c.float(), forces.reshape(-1, 6)], -1)
        return {"policy": actor, "critic": critic}

    # ---------------------------------------------------------------- rewards
    def _get_rewards(self):
        t, d = self.cfg.task, self.robot.data
        tw = self.cmds.effective_twist; tot = self.cmds.total()
        q_rel = d.joint_pos[:, self.j] - self.home
        h, fvel = self._feet(); in_c, air, first, _ = self._contacts(h)
        neck = q_rel[:, self.head]
        terms = {
            "track_lin": (t.w_track_lin, vt.track_linear_velocity(tw, d.root_lin_vel_b, t.std2_lin)),
            "track_ang": (t.w_track_ang, vt.track_angular_velocity(tw, d.root_ang_vel_b, t.std2_ang)),
            "upright": (t.w_upright, vt.upright(d.projected_gravity_b, t.std2_upright)),
            "pose": (t.w_pose, vt.variable_posture(q_rel[:, self.leg], self.std_s, self.std_w, tot, t.walking_threshold)),
            "body_ang_vel": (t.w_body_ang_vel, vt.body_ang_vel_penalty(d.root_ang_vel_w)),
            "ang_momentum": (t.w_angular_momentum, vt.angular_momentum_penalty(self._angular_momentum())),
            "dof_limits": (t.w_dof_pos_limits, vt.joint_pos_limits(d.joint_pos[:, self.j], self.q_lo, self.q_hi)),
            "action_rate": (self.w_action_rate, vt.action_rate_l2(self.actions, self.last_actions)),
            "air_time": (t.w_air_time, vt.feet_air_time(air, tot, t.air_min, t.air_max, t.command_threshold)),
            "clearance": (t.w_foot_clearance, vt.feet_clearance(h, fvel[..., :2], tot, t.clearance_target, t.command_threshold)),
            "swing_height": (t.w_foot_swing, self.swing(h, in_c, first, tot, t.swing_target, t.command_threshold)),
            "slip": (t.w_foot_slip, vt.feet_slip(in_c, fvel[..., :2], tot, t.command_threshold)),
            "head_track": (t.w_head_pose, vt.head_pose_tracking(neck, self.cmds.head, t.head_std)),
            "head_bias": (-self.w_head_bias, self.head_bias(neck, self.cmds.head)),
            # self_collisions (-1.0): PhysX self-collision is off and only the feet collide in robot_walk.xml -> always 0
        }
        r = torch.zeros(self.num_envs, device=self.device)
        for k, (w, v) in terms.items():
            if w: r = r + w * v * self.step_dt; self.terms[k] = float(v.mean())
        return r

    def log_metrics(self):
        m = {"iter_curr": self.it, "standing": self.cmds.rel_standing, "w_rate": self.w_action_rate}
        m.update({k: self.terms[k] for k in ("track_lin", "track_ang", "upright", "air_time", "head_track") if k in self.terms})
        return m

    # ---------------------------------------------------------------- dones / reset
    def _get_dones(self):
        d = self.robot.data
        tilt = -d.projected_gravity_b[:, 2] < math.cos(math.radians(self.cfg.task.fall_angle_deg))
        bad = ~torch.isfinite(d.root_state_w).all(-1) | ~torch.isfinite(d.joint_pos).all(-1)
        return tilt | bad, self.episode_length_buf >= self.max_episode_length - 1

    def _reset_idx(self, env_ids):
        if env_ids is None: env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)
        t, n, dev = self.cfg.task, len(env_ids), self.device
        root = self.robot.data.default_root_state[env_ids].clone()
        root[:, :3] = self.terrain.env_origins[env_ids]
        root[:, :2] += (torch.rand(n, 2, device=dev) * 2 - 1) * t.reset_xy
        root[:, 2] += torch.empty(n, device=dev).uniform_(*t.reset_z)
        yaw = (torch.rand(n, device=dev) * 2 - 1) * math.pi
        root[:, 3:7] = torch.stack([torch.cos(yaw / 2), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2)], -1)
        root[:, 7:] = 0
        self.robot.write_root_pose_to_sim(root[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(root[:, 7:], env_ids)
        q = self.robot.data.default_joint_pos[env_ids].clone()
        self.robot.write_joint_state_to_sim(q, torch.zeros_like(q), None, env_ids)
        self.cmds.reset(env_ids)
        self.actions[env_ids] = 0; self.last_actions[env_ids] = 0
        self.tgt_hist[:, env_ids] = self.home[env_ids]
        lo, hi = t.action_delay_physics_steps
        self.delay[env_ids] = torch.randint(lo, hi + 1, (n,), device=dev) if self.cfg.dr_on else 0
        self.actor_obs.reset(env_ids); self.swing.reset(env_ids); self.head_bias.reset(env_ids)
        self.contact_est.reset(env_ids)
        if not hasattr(self, "w_action_rate"): self._curricula()


# ==================================================================================================================
# Tricks (motion imitation): same robot, actuators, DR, delay, pushes and CoM curricula as walking; different commands,
# observations and rewards (src/microduck/trick_task.py). Action is a residual on the trick reference.
from microduck import trick_task as tt
TRICK = tt.TrickTaskCfg()


@configclass
class MicroduckTrickCfg(MicroduckCfg):
    trick: tt.TrickTaskCfg = TRICK
    observation_space = vt.actor_obs_dim(NJ) + tt.extra_obs_dim(len(TRICK.tricks), NJ)
    critic_space = vt.critic_obs_dim(NJ) + tt.extra_obs_dim(len(TRICK.tricks), NJ) + 1   # + reference trunk height


class MicroduckTrickEnv(MicroduckEnv):
    cfg: MicroduckTrickCfg

    def __init__(self, cfg, render_mode=None, **kw):
        super().__init__(cfg, render_mode, **kw)
        self.tricks = tt.TrickCommands(cfg.trick, self.num_envs, self.device, seed=cfg.seed)
        self.z_stand = cfg.trick.stand_height

    def _pre_physics_step(self, actions):
        self._curricula()                                           # CoM DR stages (velocity commands are unused)
        self.tricks.step(self.step_dt)
        self.last_actions = self.actions.clone()
        self.actions = actions.clamp(-3.0, 3.0)
        q_ref, _, _ = self.tricks.reference()
        self.target = self.home + q_ref + self.cfg.action_scale * self.actions

    def _get_observations(self):
        d = self.robot.data; n = self.num_envs
        q_rel = d.joint_pos[:, self.j] - self.home; qd = d.joint_vel[:, self.j]
        z3, z4, z6 = (torch.zeros(n, k, device=self.device) for k in (3, 4, 6))
        extra = self.tricks.obs(self.step_dt)
        actor = torch.cat([self.actor_obs(d.root_ang_vel_b, d.projected_gravity_b, q_rel, qd, self.actions, z3, z4, z6), extra], -1)
        h, _ = self._feet(); in_c, air, _, forces = self._contacts(h)
        _, _, z_ref = self.tricks.reference()
        critic = torch.cat([d.root_ang_vel_b, d.projected_gravity_b, q_rel, qd, self.actions, z3, z4, z6, d.root_lin_vel_b,
                            h, air, in_c.float(), forces.reshape(-1, 6), extra, (self.z_stand + z_ref)[:, None]], -1)
        return {"policy": actor, "critic": critic}

    def _get_rewards(self):
        c, d = self.cfg.trick, self.robot.data
        q_rel = d.joint_pos[:, self.j] - self.home; qd = d.joint_vel[:, self.j]
        q_ref, qd_ref, z_ref = self.tricks.reference()
        h, fvel = self._feet(); in_c, _, _, _ = self._contacts(h)
        z = d.root_pos_w[:, 2] - self.terrain.env_origins[:, 2]
        terms = {
            "joint": (c.w_joint, tt.joint_tracking(q_rel, q_ref, c.sigma2_joint)),
            "joint_vel": (c.w_joint_vel, tt.joint_vel_tracking(qd, qd_ref, c.sigma2_joint_vel)),
            "height": (c.w_height, tt.height_tracking(z, self.z_stand + z_ref, c.sigma2_height)),
            "upright": (c.w_upright, vt.upright(d.projected_gravity_b, c.std2_upright)),
            "feet": (c.w_feet, tt.feet_planted(in_c)),
            "still": (c.w_still, tt.stay_put(d.root_lin_vel_w, d.root_ang_vel_w, c.sigma2_still)),
            "slip": (c.w_slip, tt.foot_slip(in_c, fvel[..., :2])),
            "action_rate": (c.w_action_rate, vt.action_rate_l2(self.actions, self.last_actions)),
            "dof_limits": (c.w_dof_limits, vt.joint_pos_limits(d.joint_pos[:, self.j], self.q_lo, self.q_hi)),
        }
        r = torch.zeros(self.num_envs, device=self.device)
        for k, (w, v) in terms.items():
            if w: r = r + w * v * self.step_dt; self.terms[k] = float(v.mean())
        return r

    def log_metrics(self):
        m = {"iter_curr": self.it}
        m.update({k: self.terms[k] for k in ("joint", "height", "upright", "feet", "still") if k in self.terms})
        return m

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        ids = self.robot._ALL_INDICES if env_ids is None else env_ids
        self.tricks.reset(torch.as_tensor(ids, device=self.device))
