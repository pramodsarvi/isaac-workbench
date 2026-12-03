"""SO-101 Task A environment in Isaac Sim 6.1: scene, cameras, resets, 30 Hz control, observations, success.

Create the SimulationApp before importing. Pattern from 02_roarm_m2s_pick/src/roarm/sim_env.py.
Joint vectors are radians in contract.JOINTS order; LeRobot units are applied only at the dataset/policy boundary.
"""
import numpy as np
import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
import omni.replicator.core as rep
from isaacsim.core.experimental.prims import Articulation, RigidPrim, XformPrim
from isaacsim.core.simulation_manager import SimulationManager
from pxr import UsdLux

from so101_vla import contract as C
from so101_vla import kinematics as K
from so101_vla import scene as S

PHYSICS_DT = 1.0 / 120.0
SUBSTEPS = int(round(1.0 / (C.FPS * PHYSICS_DT)))   # 4 physics steps per 30 Hz control step
STIFFNESS, DAMPING, MAX_EFFORT = 17.8, 0.60, 10.0    # LeIsaac SO-101 STS3215 actuator cfg (Isaac Lab units: N*m/rad)
GRIPPER_EFFORT = 2.0                                  # gentler squeeze so 15 g cubes are not launched
GRAVITY_FF = True   # with stiffness 17.8 the arm sags ~1 deg at shoulder/elbow (up to 11 mm at the tool, estimated from the
                    # URDF masses); a real STS3215 holds position, so pre-compensate the drive target by tau_g/k. Actions stay the
                    # intended joint angles (what a real arm is commanded with).


class SO101Sim:
    def __init__(self, seed=0, headless=True, dr=0):
        """dr: domain randomisation level. 0 = light intensity only, 1 = + light colour, table colour, camera jitter."""
        self.rng = np.random.default_rng(seed)
        self.dr = dr
        stage_utils.create_new_stage()
        stage_utils.set_stage_up_axis("Z")
        stage_utils.set_stage_units(meters_per_unit=1.0)
        self.stage = stage_utils.get_current_stage()
        self.layout = S.sample_layout(self.rng)
        self.cube_paths = S.build(self.stage, self.layout)
        self.wrist_cam = S.add_wrist_camera(self.stage)
        if not headless:
            from isaacsim.core.utils.viewports import set_camera_view
            set_camera_view(eye=np.array([0.6, -0.5, 0.45]), target=np.array([0.15, 0.0, 0.05]),
                            camera_prim_path="/OmniverseKit_Persp")
        self.annot = {}
        for name, path in (("front", S.FRONT_CAM), ("wrist", self.wrist_cam)):
            rp = rep.create.render_product(path, (C.IMG, C.IMG))
            a = rep.AnnotatorRegistry.get_annotator("rgb")
            a.attach(rp)
            self.annot[name] = a
        SimulationManager.setup_simulation(dt=PHYSICS_DT, device="cpu")
        app_utils.play()
        app_utils.update_app(steps=2)
        self.arm = Articulation(S.ROBOT)
        self.idx = self.arm.get_dof_indices(list(C.JOINTS))
        self.arm.set_dof_gains(stiffnesses=np.full((1, 6), STIFFNESS), dampings=np.full((1, 6), DAMPING),
                               dof_indices=self.idx)
        self.arm.set_dof_max_efforts(np.array([[MAX_EFFORT] * 5 + [GRIPPER_EFFORT]]), dof_indices=self.idx)
        self.cubes = {n: RigidPrim(p) for n, p in self.cube_paths.items()}
        self.bowl = XformPrim("/World/Bowl", reset_xform_op_properties=True)  # standard ops so set_world_poses works
        self.dome = UsdLux.DomeLight(self.stage.GetPrimAtPath("/World/Lights/Dome"))
        self.front = XformPrim(S.FRONT_CAM)
        self.target = C.REST.astype(np.float32).copy()

    # ---------------- low level ----------------
    def q(self):
        return self.arm.get_dof_positions(dof_indices=self.idx).numpy()[0].astype(np.float32)

    def set_target(self, q):
        lo, hi = C.joint_limits()
        self.target = np.clip(np.asarray(q, np.float32), lo, hi)
        drive = self.target.copy()
        if GRAVITY_FF:
            # equilibrium of k*(drive - q) + tau_g = 0 is q = drive + tau_g/k, so command drive = target - tau_g/k
            drive[:5] -= (K.gravity_torques(self.target[:5].astype(float)) / STIFFNESS).astype(np.float32)
        self.arm.set_dof_position_targets(drive[None], dof_indices=self.idx)

    def control_step(self, q_target=None):
        """Apply/hold a joint target for one 1/30 s period; cameras render the final substep."""
        if q_target is not None:
            self.set_target(q_target)
        SimulationManager.step(steps=SUBSTEPS - 1)
        app_utils.update_app(steps=1)

    def observe(self):
        """{"front": uint8 256x256x3, "wrist": uint8 256x256x3, "state": float32[6] rad}."""
        return {k: np.ascontiguousarray(self.annot[k].get_data()[..., :3]) for k in ("front", "wrist")} | {"state": self.q()}

    def cube_pose(self, name):
        p, quat = self.cubes[name].get_world_poses()
        p, quat = p.numpy()[0], quat.numpy()[0]  # quat (w, x, y, z)
        return p, float(2 * np.arctan2(quat[3], quat[0]))

    def in_bowl(self, name):
        return S.in_bowl(self.cube_pose(name)[0], self.layout["bowl"])

    def success(self, colour):
        """README Task A: the named cube in the bowl and no other cube in it."""
        return self.in_bowl(colour) and not any(self.in_bowl(c) for c in self.cubes if c != colour)

    # ---------------- episodes ----------------
    def _randomise(self):
        self.dome.GetIntensityAttr().Set(float(300 * self.rng.uniform(0.6, 1.4)))
        if self.dr >= 1:
            self.dome.GetColorAttr().Set(tuple(float(c) for c in self.rng.uniform(0.85, 1.0, 3)))
            eye = np.array(S.FRONT_EYE) + self.rng.normal(0, 0.015, 3)
            S.add_look_at_camera(self.stage, S.FRONT_CAM, eye, S.FRONT_TARGET, S.FRONT_FOCAL * self.rng.uniform(0.95, 1.05))

    def reset(self, colour=None, seed=None):
        """New layout, lighting, arm near rest. Returns (colour, instruction).
        seed: re-seed first, so evaluation episode k always gets the same layout and colour (README protocol)."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.layout = S.sample_layout(self.rng)
        for name, cube in self.cubes.items():
            p, yaw = self.layout["cubes"][name]
            cube.set_world_poses(positions=np.array([[p[0], p[1], S.CUBE / 2 + 0.001]]),
                                 orientations=np.array([[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]]))
            cube.set_velocities(linear_velocities=np.zeros((1, 3)), angular_velocities=np.zeros((1, 3)))
        b = self.layout["bowl"]
        self.bowl.set_world_poses(positions=np.array([[b[0], b[1], 0.0]]))
        got = self.bowl.get_world_poses()[0].numpy()[0][:2]
        if np.linalg.norm(got - b) > 1e-3:   # success is scored against layout["bowl"]; they must agree
            raise RuntimeError(f"bowl did not move: prim at {got.round(3)}, layout {np.round(b, 3)}")
        self._randomise()
        lo, hi = C.joint_limits()
        q0 = np.clip(C.REST + np.r_[self.rng.normal(0, 0.03, 5), 0.0], lo, hi).astype(np.float32)  # REST sits on 3 limits
        self.arm.set_dof_positions(q0[None], dof_indices=self.idx)
        self.arm.set_dof_velocities(np.zeros((1, 6)), dof_indices=self.idx)
        self.set_target(q0)
        for _ in range(int(0.5 * C.FPS)):   # settle cubes, warm up the renderer
            self.control_step()
        colour = colour or str(self.rng.choice(list(self.cubes)))
        return colour, S.TASK.format(color=colour)
