"""Isaac Lab adapter: wraps a project's locomotion DirectRLEnv (num_envs=1) + its trained RL policy so the VLA's
(vx, vy, yaw) command drives it. Implements the rollout env protocol (see rollout.py).

UNRUN: written against Isaac Lab APIs from memory/docs, never executed (no Isaac Sim/GPU where this was written).
Expect to fix: camera sensor attachment (add_scene_extras), RigidObject pose writes, quaternion order.
Import ONLY after the Isaac app has started (isaaclab / torch imports below).
"""
import numpy as np
from .spec import CMD_HZ, IMG

BALL_RGB = {"red": (0.86, 0.16, 0.16), "green": (0.16, 0.78, 0.24), "blue": (0.2, 0.31, 0.9)}
BALL_R = 0.05


def _t(x):
    """Isaac Lab 3 (warp-backed) data fields need `.torch`; 2.x ones are already tensors (04's v3 env vs 03/05)."""
    return x.torch if hasattr(x, "torch") else x


def add_scene_extras(cfg, spec, base_body, cam_pos=(0.08, 0.0, 0.0)):
    """Call on the env cfg BEFORE constructing the env: adds the forward camera (on `base_body`) and three kinematic
    coloured balls to cfg.scene (setting attributes on a configclass scene is assumed to register entities)."""
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.sensors import TiledCameraCfg
    half = np.radians(spec.cam_fov_deg / 2)
    focal = 12.0                                          # mm-ish; aperture chosen so horizontal FOV = spec.cam_fov_deg
    aperture = 2 * focal * np.tan(half)
    cfg.scene.vla_camera = TiledCameraCfg(
        prim_path=f"/World/envs/env_.*/Robot/{base_body}/vla_cam", update_period=0.0, height=IMG, width=IMG,
        data_types=["rgb"], spawn=sim_utils.PinholeCameraCfg(focal_length=focal, horizontal_aperture=float(aperture)),
        offset=TiledCameraCfg.OffsetCfg(pos=(cam_pos[0], cam_pos[1], spec.cam_height), rot=(0.5, -0.5, 0.5, -0.5),
                                        convention="ros"))
    for c, rgb in BALL_RGB.items():
        setattr(cfg.scene, f"vla_ball_{c}", RigidObjectCfg(
            prim_path=f"/World/envs/env_.*/Ball_{c}",
            spawn=sim_utils.SphereCfg(radius=BALL_R, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=rgb),
                                      rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
                                      collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False)),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, BALL_R))))


class LabVlaEnv:
    def __init__(self, env, spec, rl_act, set_cmd, settle_s=1.0):
        """env: DirectRLEnv(num_envs=1); rl_act(obs_tensor)->action tensor; set_cmd(env, env_cmd np(3))."""
        import torch
        self.torch, self.env, self.spec, self.rl_act, self.set_cmd = torch, env, spec, rl_act, set_cmd
        self.fell, self.last, self.settle = False, np.zeros(3), int(settle_s * 50)
        self.origin = env.scene.env_origins[0].clone()
        self.obs = env.reset()[0]["policy"]

    def _rl_step(self, env_cmd):
        t = self.torch
        self.set_cmd(self.env, env_cmd)
        with t.no_grad():
            act = self.rl_act(self.obs)
        o, _, term, _, _ = self.env.step(act)
        self.obs = o["policy"]
        d = self.env.robot.data
        if bool(term.any()) or float(_t(d.projected_gravity_b)[0, 2]) > -self.spec.fall_up:
            self.fell = True

    def reset(self, sc):
        t, d = self.torch, self.env.robot.data
        self.obs = self.env.reset()[0]["policy"]
        self.fell, self.last = False, np.zeros(3)
        root = _t(d.default_root_state)[:1].clone()
        root[:, :3] = self.origin + t.tensor([0.0, 0.0, float(root[0, 2] - self.origin[2])], device=root.device)
        half = sc.start_yaw / 2                              # quaternion (w, x, y, z), rotation about world z
        root[:, 3:7] = t.tensor([[np.cos(half), 0, 0, np.sin(half)]], device=root.device, dtype=root.dtype)
        root[:, 7:] = 0
        self.env.robot.write_root_pose_to_sim(root[:, :7])
        self.env.robot.write_root_velocity_to_sim(root[:, 7:])
        for c, (x, y) in sc.balls.items():
            ball = self.env.scene[f"vla_ball_{c}"]
            pose = ball.data.default_root_state[:1, :7].clone()
            pose[:, :3] = self.origin + t.tensor([x, y, BALL_R], device=pose.device)
            ball.write_root_pose_to_sim(pose)
        for _ in range(self.settle):                         # let the RL policy stand with zero command
            self._rl_step(self.spec.to_env_cmd(np.zeros(3)))
        self.fell = False

    def step(self, cmd_norm):
        self.last = np.asarray(cmd_norm, dtype=np.float64)
        env_cmd = self.spec.to_env_cmd(self.spec.denormalise(cmd_norm))
        for _ in range(50 // CMD_HZ):
            self._rl_step(env_cmd)

    def get_pose(self):
        d = self.env.robot.data
        p = (_t(d.root_pos_w)[0] - self.origin).cpu().numpy()
        w, x, y, z = _t(d.root_quat_w)[0].cpu().numpy()
        return np.array([p[0], p[1], np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))])

    def state(self):
        d = self.env.robot.data
        g = lambda v: v[0].cpu().numpy()  # noqa: E731
        return np.concatenate([g(_t(d.root_lin_vel_b)), g(_t(d.root_ang_vel_b)), g(_t(d.projected_gravity_b)), self.last]).astype(np.float32)

    def image(self):
        return self.env.scene["vla_camera"].data.output["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8)

    def observe(self):
        return {"image": self.image(), "state": self.state()}
