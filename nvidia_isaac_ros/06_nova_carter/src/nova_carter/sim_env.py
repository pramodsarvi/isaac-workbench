"""Isaac Sim environment for "go to the {colour} box": a bounded arena (flat floor, boundary walls, three crates), three
coloured pillars, and the Nova Carter with a forward camera. UNRUN: written on the Mac against run_sim.py's scene/asset code
(06) and 07_so101_vla/sim_env.py's camera + stepping pattern. Create the SimulationApp before importing this module.

Same interface as fake_sim.FakeNavSim (reset(layout), observe(), step(v, w), status()), so rollout/evalkit run unchanged.
Success/collision are judged analytically from the ground-truth pose (task.Judge), exactly like the fake simulator.

The robot is driven directly through its wheel joints (diff-drive maths below), NOT through /cmd_vel, so collection and
evaluation need no ROS. Unverified assumptions, all in the constants below: wheel joint names, wheel radius / track width,
that the asset's wheel drives take velocity targets, that chassis_link has x forward.
"""
import math
import os

import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
import numpy as np
import omni.replicator.core as rep
from isaacsim.core.experimental.prims import Articulation
from isaacsim.core.experimental.utils.app import enable_extension
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.storage.native import get_assets_root_path
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade

from nova_carter import contract as C
from nova_carter import task as T

ROBOT = "/World/Nova_Carter_ROS"
ROBOT_USD = "/Isaac/Samples/ROS2/Robots/Nova_Carter_ROS.usd"     # same asset as scripts/run_sim.py (sensor graphs stay disabled)
CAM_PATH = f"{ROBOT}/chassis_link/vla_cam"
WHEEL_JOINTS = ("joint_wheel_left", "joint_wheel_right")          # UNVERIFIED: print art.dof_names on the GPU box (check_vla_env.py)
WHEEL_RADIUS, WHEEL_BASE = 0.14, 0.4132                           # UNVERIFIED: from the Nova Carter ROS 2 docs/samples
PHYSICS_DT = 1.0 / 60.0
SUBSTEPS = int(round(1.0 / (C.FPS * PHYSICS_DT)))                 # 6 physics steps per 10 Hz control step
START_Z = 0.1


def _material(stage, path, rgb):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def _box(stage, path, centre, size, rgb, mat_path):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    x = UsdGeom.Xformable(cube)
    op = x.AddTranslateOp()
    op.Set(Gf.Vec3d(*centre))
    x.AddScaleOp().Set(Gf.Vec3f(*size))
    cube.CreateDisplayColorAttr([Gf.Vec3f(*rgb)])
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(_material(stage, mat_path, rgb))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    return op


class NavSim:
    def __init__(self, world=0, headless=True, dr=0, seed=0):
        """world: arena seed (crate positions). dr: 1 = jitter the light intensity every episode."""
        self.world, self.dr, self.rng = int(world), dr, np.random.default_rng(seed)
        stage_utils.create_new_stage()
        stage_utils.set_stage_up_axis("Z")
        stage_utils.set_stage_units(meters_per_unit=1.0)
        self.stage = stage_utils.get_current_stage()
        try:
            enable_extension("isaacsim.ros2.bridge")          # the asset's graphs reference ROS 2 nodes; harmless if ROS is absent
        except Exception as ex:
            print(f"[carter] ros2 bridge not enabled ({ex}); continuing (graphs stay disabled anyway)", flush=True)
        app_utils.update_app(steps=2)
        UsdPhysics.Scene.Define(self.stage, "/World/PhysicsScene").CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
        _box(self.stage, "/World/Floor", (0, 0, -0.05), (14, 12, 0.1), (0.55, 0.55, 0.5), "/World/Looks/floor")
        for i, b in enumerate(T.static_aabbs(self.world)):
            c = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
            h = T.CRATE_H if i >= 4 else 1.0
            _box(self.stage, f"/World/Static/s{i}", (c[0], c[1], h / 2), (b[2] - b[0], b[3] - b[1], h), (0.6, 0.5, 0.35), f"/World/Looks/s{i}")
        self.box_ops = {}
        for c, rgb in C.COLOURS.items():
            self.box_ops[c] = _box(self.stage, f"/World/Box_{c}", (0, 0, T.BOX_H / 2), (T.BOX_SIZE, T.BOX_SIZE, T.BOX_H), rgb, f"/World/Looks/{c}")
        self.light = UsdLux.DomeLight.Define(self.stage, "/World/Dome")
        self.light.CreateIntensityAttr(900)
        assets = get_assets_root_path()
        if assets is None:
            raise RuntimeError("Isaac Sim assets root not found (same requirement as scripts/run_sim.py)")
        stage_utils.add_reference_to_stage(assets + ROBOT_USD, ROBOT)
        cam = UsdGeom.Camera.Define(self.stage, CAM_PATH)
        cam.GetFocalLengthAttr().Set(10.4775)             # hfov 90 deg with the default 20.955 mm aperture (= fake_sim.HFOV)
        cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.05, 40.0))
        UsdGeom.Xformable(cam).AddTransformOp().Set(Gf.Matrix4d(*[v for row in T.forward_camera_rows(T.CAM_POS) for v in row]))
        rp = rep.create.render_product(CAM_PATH, (C.IMG, C.IMG))
        self.annot = rep.AnnotatorRegistry.get_annotator("rgb")
        self.annot.attach(rp)
        if not headless:
            from isaacsim.core.utils.viewports import set_camera_view
            set_camera_view(eye=np.array([0.0, -9.0, 9.0]), target=np.array([0.0, 0.0, 0.0]), camera_prim_path="/OmniverseKit_Persp")
        SimulationManager.setup_simulation(dt=PHYSICS_DT, device="cpu")
        app_utils.play()
        app_utils.update_app(steps=10)
        self.art = Articulation(ROBOT)
        names = list(self.art.dof_names)
        missing = [j for j in WHEEL_JOINTS if j not in names]
        if missing:
            raise RuntimeError(f"wheel joints {missing} not in the robot's DOFs {names}: fix WHEEL_JOINTS in sim_env.py")
        self.wheels = self.art.get_dof_indices(list(WHEEL_JOINTS))
        self.layout = None
        self._pose = (0.0, 0.0, 0.0)
        self._status = "running"
        self.v = self.w = 0.0

    def _read_pose(self):
        pos, quat = self.art.get_world_poses()
        p, q = pos.numpy().reshape(-1), quat.numpy().reshape(-1)            # q = (w, x, y, z)
        return float(p[0]), float(p[1]), math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))

    def _drive(self, v, w):
        wl = (v - w * WHEEL_BASE / 2) / WHEEL_RADIUS
        wr = (v + w * WHEEL_BASE / 2) / WHEEL_RADIUS
        self.art.set_dof_velocity_targets(np.array([[wl, wr]]), dof_indices=self.wheels)

    def reset(self, layout):
        if layout["world"] != self.world:
            raise ValueError(f"layout is for arena {layout['world']} but this process built arena {self.world}")
        self.layout, self.judge, self.t = layout, T.Judge(layout), 0
        for c, xy in layout["boxes"].items():
            self.box_ops[c].Set(Gf.Vec3d(xy[0], xy[1], T.BOX_H / 2))
        x, y, yaw = layout["start"]
        self.art.set_world_poses(positions=np.array([[x, y, START_Z]]),
                                 orientations=np.array([[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]]))
        self.art.set_dof_velocities(np.zeros((1, len(self.art.dof_names))))
        self._drive(0.0, 0.0)
        if self.dr:
            self.light.GetIntensityAttr().Set(float(900 * self.rng.uniform(0.5, 1.5)))
        for _ in range(C.FPS // 2):                     # settle + warm up the renderer
            SimulationManager.step(steps=SUBSTEPS - 1)
            app_utils.update_app(steps=1)
        self._pose = self._read_pose()
        if math.dist(self._pose[:2], (x, y)) > 0.1:
            raise RuntimeError(f"robot did not reach its start pose: at {np.round(self._pose, 2)}, wanted {(x, y, yaw)}")
        self.v = self.w = 0.0
        self._status = self.judge(self._pose[:2])

    def observe(self):
        img = np.ascontiguousarray(self.annot.get_data()[..., :3])
        return {"image": img, "state": C.pack_state(self.v, self.w), "pose": self._pose}

    def step(self, v, w):
        v, w = C.clip_action((v, w))
        self._drive(v, w)
        SimulationManager.step(steps=SUBSTEPS - 1)
        app_utils.update_app(steps=1)
        new = self._read_pose()
        self.v, self.w = T.velocity(self._pose, new, 1.0 / C.FPS)          # measured, not commanded
        self._pose = new
        self.t += 1
        if self._status == "running":
            self._status = self.judge(new[:2])
            if self._status == "running" and self.t >= int(C.MAX_SECONDS * C.FPS):
                self._status = "timeout"

    def status(self):
        return self._status
