"""Isaac Lab DirectRLEnv: Unitree Go2 velocity tracking (blind, proprioceptive) on rough terrain with a curriculum.
Import ONLY after AppLauncher has started Isaac Sim. Pure parts live in robot.py (joints, pose, gains) and task.py
(commands, obs layout, rewards); this file only wires Isaac Lab data into them.

Pattern: 04_navbot_en01/src/navbot_en01/lab_env_v3.py, the env that actually trained (Isaac Lab v3 / Isaac Sim 6.2, PhysX):
scene-cfg style (terrain, robot, contact sensor, light declared in an InteractiveSceneCfg). A small compat layer also
accepts the pre-v3 API (lab_env.py style) because the workbench pins Isaac Sim 6.1: v3 wraps data fields (`.torch`),
writes with `*_to_sim_index`, uses xyzw quaternions, `joint_effort_limit`, and `SimulationCfg(physics=PhysxCfg())`.

    action [12] (FL, FR, RL, RR x hip, thigh, calf) -> joint target = default pose + 0.25 * action (implicit PD)
    obs [48]    base lin vel, ang vel (base frame), projected gravity, command, q - q0, qd, last action
Flags (common/locorl/flags.py): --no-contacts (no PhysX contact sensor: no air-time/thigh terms, tilt-only falls on
terrain), --no-terrain (flat plane), --no-dr (nominal physics, no pushes/delay/noise)."""
import json, math, os, sys
import torch
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
try:                                              # Isaac Lab v3: physics backend chosen explicitly
    from isaaclab_isaacsim.physics import PhysxCfg
    _SIM_KW = {"physics": PhysxCfg()}
except ImportError:                               # pre-v3: PhysX is the only backend
    _SIM_KW = {}

from go2_locomotion import robot as R
from go2_locomotion import task as T
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 3, "common"))
from locorl.randomization import DRRanges, ActionObsDR, make_events, noise_vector
from locorl.terrain import TerrainSpec, make_terrain, curriculum_moves_path

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_REPORT = os.path.join(ROOT, "assets/usd/go2/import_report.json")
_rep = json.load(open(_REPORT)) if os.path.exists(_REPORT) else {}
USD = _rep.get("usd", os.path.join(ROOT, "assets/usd/go2/go2/go2.usda"))
# prim path of the link prims relative to the referenced default prim ("" = links are direct children of .../Robot)
LINKS = _rep.get("link_prefix", "")
TASK = T.TaskCfg()
V3_ACT = "joint_effort_limit" in getattr(ImplicitActuatorCfg, "__dataclass_fields__", {})

# Go2-sized version of locorl's mm-scale defaults. Blind policy: Isaac Lab's ROUGH_TERRAINS_CFG (23 cm stairs) needs a scan.
TERRAIN = TerrainSpec(flat=0.15, rough=0.3, slope_up=0.15, slope_down=0.15, stairs=0.25,
                      rough_max=0.05, slope_max=0.3, step_max=0.12, step_width=0.3,
                      tile=8.0, rows=10, cols=20, max_init_level=3)


def _actuators():
    out = {}
    for name, (exprs, effort, vel) in R.effort_limits().items():
        lim = ({"joint_effort_limit": effort, "joint_velocity_limit": vel} if V3_ACT
               else {"effort_limit_sim": effort, "velocity_limit_sim": vel})
        out[name] = ImplicitActuatorCfg(joint_names_expr=exprs, stiffness=R.KP, damping=R.KD, armature=R.ARMATURE, **lim)
    return out


ROBOT_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=USD, activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, max_depenetration_velocity=1.0),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=4, solver_velocity_iteration_count=0)),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, R.INIT_HEIGHT), joint_pos=dict(R.DEFAULT_POS)),
    soft_joint_pos_limit_factor=0.9,
    actuators=_actuators(),
)


@configclass
class Go2SceneCfg(InteractiveSceneCfg):
    terrain: TerrainImporterCfg = make_terrain(TERRAIN)          # also defines env origins (tiles, curriculum rows)
    robot: ArticulationCfg = ROBOT_CFG
    contact: ContactSensorCfg | None = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/" + LINKS + ".*", history_length=3, track_air_time=True)
    light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=2000.0))


@configclass
class Go2Cfg(DirectRLEnvCfg):
    decimation = TASK.decimation
    episode_length_s = TASK.episode_s
    action_space = len(R.JOINTS)
    observation_space = T.OBS_DIM
    state_space = 0
    sim: SimulationCfg = SimulationCfg(dt=TASK.physics_dt, render_interval=TASK.decimation, **_SIM_KW)
    scene: Go2SceneCfg = Go2SceneCfg(num_envs=4096, env_spacing=2.5, replicate_physics=True)
    task: T.TaskCfg = TASK
    action_scale = R.ACTION_SCALE
    terrain_spec = TERRAIN
    # domain randomisation (common/locorl/randomization.py); Isaac Lab Go2 adds -1..+3 kg on the base, here +-15% all links
    dr_on = True
    dr = DRRanges(friction=(0.4, 1.25), push_every_s=(10.0, 15.0), push_vel=0.5, obs_noise=TASK.obs_noise)
    events = make_events(dr, gain_joints=".*_joint")

    def disable_contacts(self):
        """No PhysX contact sensor (prim path/API mismatch fallback): no air-time/thigh terms; falls by tilt (+ height on flat)."""
        self.scene.contact = None
    def disable_terrain(self):
        self.terrain_spec = None; self.scene.terrain = make_terrain(None)
    def disable_dr(self):
        self.dr_on = False; self.events = None


def _t(x):
    """v3 wraps data buffers (`.torch`); pre-v3 returns tensors."""
    return x.torch if hasattr(x, "torch") else x


class Go2Env(DirectRLEnv):
    cfg: Go2Cfg

    def __init__(self, cfg, render_mode=None, **kw):
        super().__init__(cfg, render_mode, **kw)
        n, dev, t = self.num_envs, self.device, cfg.task
        self.robot = self.scene["robot"]
        self.contact = self.scene["contact"] if cfg.scene.contact is not None else None
        self.v3 = hasattr(self.robot, "write_root_pose_to_sim_index")
        names = list(getattr(self.robot, "joint_names", None) or self.robot.data.joint_names)
        missing = [j for j in R.JOINTS if j not in names]
        assert not missing, f"joints missing in USD: {missing} (have {names})"
        self.j = torch.tensor([names.index(j) for j in R.JOINTS], device=dev)        # our order, by NAME
        self.q0 = torch.tensor(R.default_vector(), device=dev).expand(n, -1)
        self.actions = torch.zeros(n, len(R.JOINTS), device=dev); self.last_actions = torch.zeros_like(self.actions)
        self.target = self.q0.clone()
        self.cmds = T.Commands(t, n, dev)
        self.path = T.PathTracker(n, dev)
        self.dr = ActionObsDR(n, len(R.JOINTS), noise_vector(T.OBS_LAYOUT, cfg.dr.obs_noise), cfg.dr, dev, cfg.dr_on)
        if self.contact is not None:
            find = lambda names_: self.contact.find_bodies(list(names_), preserve_order=True)[0]
            self.feet_c, self.thigh_c, self.base_c = find(R.FEET), find(R.THIGHS), find([R.BASE])
            assert len(self.feet_c) == 4 and len(self.thigh_c) == 4 and len(self.base_c) == 1, \
                (self.feet_c, self.thigh_c, self.base_c, "contact sensor bodies: check link_prefix in import_report.json")
        self.terms = {}

    # ------------------------------------------------------------------------------------------ helpers
    def _d(self, name): return _t(getattr(self.robot.data, name))

    def terrain_on(self):
        return self.cfg.terrain_spec is not None and self.scene.terrain.cfg.terrain_type == "generator"

    def terrain_level(self):
        lv = getattr(self.scene.terrain, "terrain_levels", None)
        return float(lv.float().mean()) if lv is not None else 0.0

    # ------------------------------------------------------------------------------------------ actions
    def _pre_physics_step(self, actions):
        self.cmds.step(self.step_dt)
        self.last_actions = self.actions.clone()
        self.actions = actions.clamp(-4.0, 4.0)                    # +-1 rad around the pose; NaN/outlier guard
        self.target = self.q0 + self.cfg.action_scale * self.dr.action(self.actions)   # delay + motor strength

    def _apply_action(self):
        if self.v3: self.robot.set_joint_position_target_index(target=self.target, joint_ids=self.j)
        else: self.robot.set_joint_position_target(self.target, joint_ids=self.j)

    # ------------------------------------------------------------------------------------------ obs / rewards
    def _get_observations(self):
        obs = T.build_obs(self._d("root_lin_vel_b"), self._d("root_ang_vel_b"), self._d("projected_gravity_b"),
                          self.cmds.cmd, self._d("joint_pos")[:, self.j] - self.q0, self._d("joint_vel")[:, self.j],
                          self.actions)
        return {"policy": self.dr.noise(obs)}

    def _get_rewards(self):
        last_air = first = thigh_f = None
        if self.contact is not None:
            cd = self.contact.data
            first = _t(self.contact.compute_first_contact(self.step_dt))[:, self.feet_c]
            last_air = _t(cd.last_air_time)[:, self.feet_c]
            thigh_f = _t(cd.net_forces_w_history)[:, :, self.thigh_c]
        terms = T.reward_terms(self.cfg.task, self.cmds.cmd, self._d("root_lin_vel_b"), self._d("root_ang_vel_b"),
                               self._d("projected_gravity_b"), self._d("applied_torque")[:, self.j],
                               self._d("joint_acc")[:, self.j], self.actions, self.last_actions, last_air, first, thigh_f)
        self.path.step(self._d("root_lin_vel_w")[:, :2], self.cmds.cmd, self.step_dt)
        for k, (w, v) in terms.items():
            if w: self.terms[k] = float(v.mean())
        return T.total_reward(terms, self.step_dt)

    def log_metrics(self):
        m = {"terrain": self.terrain_level()}
        m.update({k: self.terms[k] for k in ("track_lin", "track_ang", "air_time", "undesired") if k in self.terms})
        return m

    # ------------------------------------------------------------------------------------------ dones / reset
    def _get_dones(self):
        t = self.cfg.task
        fall = T.tilted(self._d("projected_gravity_b"), t.max_tilt_deg)
        if self.contact is not None:
            fall |= T.illegal_contact(_t(self.contact.data.net_forces_w_history)[:, :, self.base_c], t.base_contact_threshold)
        elif not self.terrain_on():   # flat only: on terrain the origin is a tile's platform top, slopes/stairs go below it
            fall |= (self._d("root_pos_w")[:, 2] - self.scene.env_origins[:, 2]) < t.min_base_height
        fall |= ~torch.isfinite(self._d("root_pos_w")).all(-1) | ~torch.isfinite(self._d("joint_pos")).all(-1)
        return fall, self.episode_length_buf >= self.max_episode_length - 1

    def _reset_idx(self, env_ids):
        if env_ids is None: env_ids = self.robot._ALL_INDICES
        if self.terrain_on() and hasattr(self, "path"):   # judge the finished episode before resetting it
            up, down = curriculum_moves_path(self.path.walked[env_ids], self.path.mean_cmd_speed(env_ids),
                                             self.path.elapsed[env_ids],
                                             self.reset_time_outs[env_ids] & ~self.reset_terminated[env_ids],
                                             self.reset_terminated[env_ids])
            self.scene.terrain.update_env_origins(env_ids, up, down)
        super()._reset_idx(env_ids)
        t, n, dev = self.cfg.task, len(env_ids), self.device
        pos = self.scene.env_origins[env_ids].clone()
        pos[:, :2] += (torch.rand(n, 2, device=dev) * 2 - 1) * t.reset_xy
        pos[:, 2] += R.INIT_HEIGHT + (0.05 if self.terrain_on() else 0.0)   # clear the tallest bumps at spawn
        yaw = (torch.rand(n, device=dev) * 2 - 1) * math.pi
        z, c, s = torch.zeros_like(yaw), torch.cos(yaw / 2), torch.sin(yaw / 2)
        quat = torch.stack([z, z, s, c], -1) if self.v3 else torch.stack([c, z, z, s], -1)   # v3 xyzw, pre-v3 wxyz
        pose = torch.cat([pos, quat], -1); vel = torch.zeros(n, 6, device=dev)
        q = self._d("default_joint_pos")[env_ids].clone()
        if self.cfg.dr_on:
            lo, hi = t.reset_joint_scale
            q = q * (lo + (hi - lo) * torch.rand_like(q))
            lim = self._d("soft_joint_pos_limits")[env_ids]
            q = torch.max(torch.min(q, lim[..., 1]), lim[..., 0])
        if self.v3:
            self.robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
            self.robot.write_root_velocity_to_sim_index(root_velocity=vel, env_ids=env_ids)
            self.robot.write_joint_position_to_sim_index(position=q, env_ids=env_ids)
            self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q), env_ids=env_ids)
        else:
            self.robot.write_root_pose_to_sim(pose, env_ids); self.robot.write_root_velocity_to_sim(vel, env_ids)
            self.robot.write_joint_state_to_sim(q, torch.zeros_like(q), None, env_ids)
        self.cmds.reset(env_ids); self.path.reset(env_ids); self.dr.reset(env_ids)
        self.actions[env_ids] = 0; self.last_actions[env_ids] = 0
