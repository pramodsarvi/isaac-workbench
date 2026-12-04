"""OpenArm bimanual environment in Isaac Sim 6.1 for demo collection and evaluation. NOT RUN YET (written on a Mac).

Implements the Sim interface of rollout.py. Create the SimulationApp before importing this module. The stage is
rebuilt on every reset (the object geometry differs per task and the scene build is cheap next to the 30 s episode);
"build once, reset poses" is a later optimisation. Physics/drive code is copied from scripts/run_sim.py; the camera
render products and annotators follow 07_so101_vla/src/so101_vla/sim_env.py. All Isaac API names here are unverified.
"""
import numpy as np
import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
import omni.replicator.core as rep
from isaacsim.core.experimental.prims import Articulation, RigidPrim
from isaacsim.core.simulation_manager import SimulationManager

from openarm_bimanual import contract as C
from openarm_bimanual import expert as E
from openarm_bimanual import kinematics as K
from openarm_bimanual import scene as S
from openarm_bimanual import tasks as T

PHYSICS_DT = 1.0 / 120.0
SUBSTEPS = int(round(1.0 / (C.FPS * PHYSICS_DT)))   # 4 physics steps per 30 Hz control step
OPEN_HOLD = 0.3                                      # gripper opening above which a hand counts as "not holding"


def dof_vector(a16):
    """16-D contract vector -> (joint names, positions); finger_joint2 gets finger_joint1's angle in case the importer
    exposed the mimic as its own DOF."""
    names, pos = [], []
    for side in K.SIDES:
        names += list(K.ARM_JOINTS[side])
        pos += list(a16[C.SL[side]])
        f = C.gripper_to_joint(side, a16[C.GI[side]])
        names += [K.FINGER_JOINT[side], K.FINGER_MIMIC[side]]
        pos += [f, f]
    return names, np.array(pos, np.float32)


class OpenArmSim:
    def __init__(self, headless=True):
        self.headless = headless
        self.stage = self.arm = self.obj = None
        self.annot = {}
        self.target = C.rest(E.G_OPEN)
        self.z_hist, self.tilt_hist = [], []

    def reset(self, task):
        stage_utils.create_new_stage()
        stage_utils.set_stage_up_axis("Z")
        stage_utils.set_stage_units(meters_per_unit=1.0)
        self.stage = stage_utils.get_current_stage()
        cams = S.build(self.stage, task)
        if not self.headless:
            from isaacsim.core.utils.viewports import set_camera_view
            set_camera_view(eye=np.array(S.OVERVIEW_EYE), target=np.array(S.OVERVIEW_TARGET),
                            camera_prim_path="/OmniverseKit_Persp")
        self.annot = {}
        for key, path in cams.items():
            rp = rep.create.render_product(path, (C.IMG, C.IMG))
            a = rep.AnnotatorRegistry.get_annotator("rgb")
            a.attach(rp)
            self.annot[key] = a
        SimulationManager.setup_simulation(dt=PHYSICS_DT, device="cpu")
        app_utils.play()
        app_utils.update_app(steps=2)
        self.arm = Articulation(S.ROBOT)
        names, _ = dof_vector(C.rest())
        have = set(self.arm.dof_names)
        self._keep = [i for i, n in enumerate(names) if n in have]
        self._names = [names[i] for i in self._keep]
        self._idx = self.arm.get_dof_indices(self._names)
        self.obj = RigidPrim(S.OBJ)
        self.target = C.rest(E.G_OPEN)
        self._drive(self.target, teleport=True)
        self.z_hist, self.tilt_hist = [], []
        for _ in range(int(0.5 * C.FPS)):                 # settle object, warm up the renderer
            self.control_step()
        self.z_hist, self.tilt_hist = [], []

    def _drive(self, a16, teleport=False):
        _, pos = dof_vector(a16)
        pos = pos[self._keep][None]
        if teleport:
            self.arm.set_dof_positions(pos, dof_indices=self._idx)
            self.arm.set_dof_velocities(np.zeros_like(pos), dof_indices=self._idx)
        self.arm.set_dof_position_targets(pos, dof_indices=self._idx)

    def state(self):
        """Measured 16-D state (contract order), gripper normalised from finger_joint1."""
        q = dict(zip(self._names, self.arm.get_dof_positions(dof_indices=self._idx).numpy()[0]))
        out = np.zeros(C.DIM, np.float32)
        for s in K.SIDES:
            out[C.SL[s]] = [q[n] for n in K.ARM_JOINTS[s]]
            out[C.GI[s]] = C.joint_to_gripper(s, q[K.FINGER_JOINT[s]])
        return out

    def object_pose(self):
        p, quat = self.obj.get_world_poses()
        p, (w, x, y, z) = p.numpy()[0], quat.numpy()[0]
        up = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
        return p, up

    def control_step(self, a16=None):
        if a16 is not None:
            self.target = C.clip_action(a16)
            self._drive(self.target)
        SimulationManager.step(steps=SUBSTEPS - 1)
        app_utils.update_app(steps=1)
        p, up = self.object_pose()
        self.z_hist.append(float(p[2]))
        self.tilt_hist.append(float(np.arccos(np.clip(up[2], -1, 1))))

    def observe(self):
        o = {k: np.ascontiguousarray(self.annot[k].get_data()[..., :3]) for k in C.CAMERA_KEYS}
        o["state"] = self.state()
        return o

    def success(self, task):
        p, up = self.object_pose()
        if task.kind == "lift":
            return T.lift_success(task, self.z_hist, self.tilt_hist, C.FPS)
        g = self.state()
        holding = [bool(g[C.GI[s]] < OPEN_HOLD) for s in K.SIDES]   # approximation: a closed hand counts as holding
        return T.handover_success(task, p, up, holding[0], holding[1])
