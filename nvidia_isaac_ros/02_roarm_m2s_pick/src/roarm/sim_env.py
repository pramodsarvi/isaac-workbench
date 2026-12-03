"""Reusable RoArm-M2-S simulation environment (Isaac Sim): scene, cameras, resets, low-level control, observations.

Used by scripts/collect_demos.py (scripted expert -> demonstrations) and scripts/run_vla.py (VLA closed loop).
Create the SimulationApp before importing this module.
"""
import numpy as np
import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
import omni.replicator.core as rep
from isaacsim.core.experimental.prims import Articulation, RigidPrim
from isaacsim.core.simulation_manager import SimulationManager
from PIL import Image
from pxr import UsdGeom, UsdLux

from roarm import kinematics as K
from roarm import objects as O
from roarm import scene
from roarm import variants

PHYSICS_DT = 1.0 / 120.0
FPS = 15                                  # observation / action rate of the dataset and the policy
SUBSTEPS = int(round(1.0 / (FPS * PHYSICS_DT)))  # physics steps per control step (8)
IMG = 256                                 # stored camera resolution (square)
TASK = "pick up the {color} cube and put it in the tray"
SCENE_CAM = "/World/SceneCam"


def home_pose():
    q = K.survey_pose()
    q[3] = K.GRIPPER_CLOSED
    return q


class RoArmSim:
    def __init__(self, seed=0, headless=True, hires_wrist=False, task="cubes"):
        """task "cubes": the original three-cube task (reset()). task "objects": named household objects
        (reset_objects(); see src/roarm/objects.py)."""
        self.rng = np.random.default_rng(seed)
        self.task = task
        stage_utils.create_new_stage()
        stage_utils.set_stage_up_axis("Z")
        stage_utils.set_stage_units(meters_per_unit=1.0)
        self.stage = stage_utils.get_current_stage()
        self.catalog, self.heldout = O.load_catalog() if task == "objects" else ({}, [])
        self.cube_paths = scene.build(self.stage, seed, task=task, catalog=self.catalog)
        self.variant = variants.current()
        variants.scale_link_masses(self.stage, scene.ROBOT, variants.mass_ratio(self.variant))
        scene.add_look_at_camera(self.stage, SCENE_CAM, eye=(0.40, -0.26, 0.30), target=(0.09, 0.05, 0.03), focal=15.0)
        if not headless:
            from isaacsim.core.utils.viewports import set_camera_view

            set_camera_view(eye=np.array([0.55, -0.55, 0.45]), target=np.array([0.1, 0.05, 0.1]),
                            camera_prim_path="/OmniverseKit_Persp")
        self.annot = {}
        # wrist camera renders 4:3 at the stored height (same intrinsics as K.FX/FY scaled), cropped square in observe()
        for name, path, res in (("wrist", scene.CAMERA, (IMG * 4 // 3, IMG)), ("scene", SCENE_CAM, (IMG, IMG))):
            rp = rep.create.render_product(path, res)
            a = rep.AnnotatorRegistry.get_annotator("rgb")
            a.attach(rp)
            self.annot[name] = a
        if hires_wrist:  # full-resolution RGB-D from the wrist camera (matches the K.FX/FY intrinsics) for grounding
            rp = rep.create.render_product(scene.CAMERA, (K.CAM_W, K.CAM_H))
            for name, kind in (("wrist_hi", "rgb"), ("depth_hi", "distance_to_image_plane")):
                a = rep.AnnotatorRegistry.get_annotator(kind)
                a.attach(rp)
                self.annot[name] = a
        SimulationManager.setup_simulation(dt=PHYSICS_DT, device="cpu")
        app_utils.play()
        app_utils.update_app(steps=2)
        self.arm = Articulation(scene.ROBOT)
        self.idx = self.arm.get_dof_indices(K.DOF_NAMES)
        v = self.variant
        self.arm.set_dof_gains(stiffnesses=np.array([v.stiffness]), dampings=np.array([v.damping]), dof_indices=self.idx)
        self.arm.set_dof_max_efforts(np.array([v.max_effort]), dof_indices=self.idx)
        print(f"[roarm] variant {v.name} ({v.servo}), link masses x{variants.mass_ratio(v):.3f}", flush=True)
        self.cubes = {n: RigidPrim(p) for n, p in self.cube_paths.items()}   # task "objects": every catalog object
        self.active = []                                                      # objects on the table this episode
        self.dome = UsdLux.DomeLight(self.stage.GetPrimAtPath("/World/Lights/Dome"))
        self.target = home_pose()

    # ---------------- low level ----------------
    def q(self):
        return self.arm.get_dof_positions(dof_indices=self.idx).numpy()[0].astype(np.float32)

    def set_target(self, q):
        self.target = np.asarray(q, np.float32).copy()
        self.target[:4] = np.clip(self.target[:4], K.LOWER, K.UPPER)
        self.arm.set_dof_position_targets(self.target[None], dof_indices=self.idx)

    def control_step(self, q_target=None):
        """Hold/apply a joint target for one control period (1/FPS s)."""
        if q_target is not None:
            self.set_target(q_target)
        # physics-only substeps, then one app update (physics + render) so the cameras see the final state
        SimulationManager.step(steps=SUBSTEPS - 1)
        app_utils.update_app(steps=1)

    def observe(self):
        """{"wrist": uint8 HxWx3 (256), "scene": uint8 (256), "state": float32[4]}."""
        w = self.annot["wrist"].get_data()
        s = self.annot["scene"].get_data()
        # wrist camera is 4:3 -> centre-crop to square, then resize
        h, wd = w.shape[:2]
        x0 = (wd - h) // 2
        wrist = np.ascontiguousarray(w[:, x0:x0 + h, :3])
        if wrist.shape[0] != IMG:
            wrist = np.asarray(Image.fromarray(wrist).resize((IMG, IMG), Image.BILINEAR))
        return {"wrist": wrist, "scene": np.ascontiguousarray(s[..., :3]), "state": self.q()}

    def capture_rgbd(self):
        """Synchronous full-resolution wrist RGB + depth (needs hires_wrist=True). Returns (rgb, depth, q)."""
        rep.orchestrator.step(rt_subframes=2, pause_timeline=False)
        rgb = np.ascontiguousarray(self.annot["wrist_hi"].get_data()[..., :3])
        return rgb, self.annot["depth_hi"].get_data().astype(np.float64), self.q().astype(np.float64)

    def cube_pose(self, name):
        p, quat = self.cubes[name].get_world_poses()
        p, quat = p.numpy()[0], quat.numpy()[0]  # quat = (w, x, y, z)
        yaw = 2 * np.arctan2(quat[3], quat[0])
        return p, yaw

    def in_tray(self, name):
        p, _ = self.cube_pose(name)
        return bool(np.all(np.abs(p[:2] - scene.TRAY_CENTER) < scene.TRAY_SIZE / 2) and p[2] < 0.1)

    # ---------------- episodes ----------------
    def reset(self):
        """New random cube layout + lighting, arm back at (slightly perturbed) home. Returns the target colour/task."""
        layout = scene.sample_cubes(self.rng)
        for (name, cube), (p, yaw) in zip(self.cubes.items(), layout):
            quat = np.array([[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]])
            cube.set_world_poses(positions=np.array([[p[0], p[1], scene.CUBE / 2 + 0.001]]), orientations=quat)
            cube.set_velocities(linear_velocities=np.zeros((1, 3)), angular_velocities=np.zeros((1, 3)))
        self.dome.GetIntensityAttr().Set(float(250 * self.rng.uniform(0.7, 1.3)))
        q0 = home_pose() + np.r_[self.rng.normal(0, 0.04, 3), 0.0].astype(np.float32)
        self.arm.set_dof_positions(q0[None], dof_indices=self.idx)
        self.arm.set_dof_velocities(np.zeros((1, 4)), dof_indices=self.idx)
        self.set_target(q0)
        for _ in range(int(0.5 * FPS)):  # settle cubes, warm up the renderer
            self.control_step()
        color = str(self.rng.choice(list(self.cubes)))
        return color, TASK.format(color=color)

    # ---------------- task "objects" ----------------
    def object_pose(self, name):
        """(position[3], quat (w, x, y, z)) of the object frame (objects.py)."""
        p, quat = self.cubes[name].get_world_poses()
        return p.numpy()[0].astype(float), quat.numpy()[0].astype(float)

    def objects_in_tray(self):
        return [n for n in self.active if O.in_tray(self.object_pose(n)[0])]

    def object_success(self, target):
        """The named object rests in the tray and nothing else was put there."""
        return self.objects_in_tray() == [target]

    def _put(self, name, pos, quat, visible):
        rb = self.cubes[name]
        rb.set_world_poses(positions=np.asarray(pos, float)[None], orientations=np.asarray(quat, float)[None])
        rb.set_velocities(linear_velocities=np.zeros((1, 3)), angular_velocities=np.zeros((1, 3)))
        img = UsdGeom.Imageable(self.stage.GetPrimAtPath(self.cube_paths[name]))
        img.MakeVisible() if visible else img.MakeInvisible()

    def reset_objects(self, split="train", seed=None):
        """New scene of 3-5 catalog objects (one is the target), the rest parked. Returns objects.sample_episode's dict.
        seed: re-seed first so evaluation episode k is always the same scene (eval seeds >= 1000)."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        ep = O.sample_episode(self.catalog, self.heldout, self.rng, split=split)
        for i, name in enumerate(self.catalog):
            if name in ep["layout"]:
                self._put(name, *ep["layout"][name], True)
            else:
                self._put(name, scene.park_position(i) + [0, 0, O.rest_z(self.catalog[name])], O.yaw_quat(0.0), False)
        self.active = list(ep["layout"])
        self.dome.GetIntensityAttr().Set(float(250 * self.rng.uniform(0.6, 1.4)))
        self.dome.GetColorAttr().Set(tuple(float(c) for c in self.rng.uniform(0.85, 1.0, 3)))
        q0 = home_pose() + np.r_[self.rng.normal(0, 0.04, 3), 0.0].astype(np.float32)
        self.arm.set_dof_positions(q0[None], dof_indices=self.idx)
        self.arm.set_dof_velocities(np.zeros((1, 4)), dof_indices=self.idx)
        self.set_target(q0)
        for _ in range(int(0.7 * FPS)):  # settle (round things roll a little), warm up the renderer
            self.control_step()
        return ep
