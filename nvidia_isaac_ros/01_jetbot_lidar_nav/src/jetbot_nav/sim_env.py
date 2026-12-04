"""Isaac Sim environment for "go to the {colour} box": the 01 house + Jetbot, three coloured pillars, a front camera.
UNRUN: written on the Mac against run_sim.py's (working) Jetbot/house code and 07_so101_vla/sim_env.py's camera/stepping
pattern. Create the SimulationApp before importing this module.

Same interface as fake_sim.FakeNavSim (reset(layout), observe(), step(v, w), status()), so rollout/evalkit run unchanged.
Success/collision are judged analytically from the ground-truth pose (task.Judge), exactly like the fake simulator.
The 36 lidar bins in the state come from task.lidar_ranges (analytic raycast of the true geometry, the same raycaster the
PPO policy was trained with), NOT from the RTX sensor: it keeps the loop independent of the sensor writer. Swapping in the
RTX bins (scripts/run_sim.py LidarWriter) is future work.
House furniture is fixed per process (`world` = house seed, see house_builder); start pose, boxes and target change per episode.
"""
import math
import os

import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
import numpy as np
import omni.replicator.core as rep
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.robot.experimental.wheeled_robots.controllers import DifferentialController
from isaacsim.robot.experimental.wheeled_robots.robots import WheeledRobot
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

from jetbot_nav import contract as C
from jetbot_nav import task as T
from jetbot_nav.house_builder import build

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
JETBOT_USD = os.path.join(ROOT, "assets", "robots", "jetbot", "jetbot.usda")
PHYSICS_DT = 1.0 / 60.0
SUBSTEPS = int(round(1.0 / (C.FPS * PHYSICS_DT)))       # 6 physics steps per 10 Hz control step
CAM_PATH = "/World/Jetbot/chassis/vla_cam"
CAM_POS = (0.06, 0.0, 0.10)                              # in the chassis frame (x forward assumed, as in run_sim.py)
START_Z = 0.05


def _material(stage, path, rgb):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


class NavSim:
    def __init__(self, world=0, headless=True, dr=0, seed=0):
        """world: house seed (furniture layout). dr: 1 = also jitter the light intensity every episode."""
        self.world, self.dr, self.rng = int(world), dr, np.random.default_rng(seed)
        stage_utils.set_stage_up_axis("Z")
        stage_utils.set_stage_units(meters_per_unit=1.0)
        house = os.path.join(ROOT, "assets", "scenes", f"house_seed{self.world}.usda")
        build(house, self.world)
        stage_utils.add_reference_to_stage(usd_path=house, path="/World/House_scene")
        self.stage = stage_utils.get_current_stage()
        # coloured pillars: static colliders (the robot cannot drive through them), moved per episode
        self.box_prims = {}
        for c, rgb in C.COLOURS.items():
            path = f"/World/Box_{c}"
            cube = UsdGeom.Cube.Define(self.stage, path)
            cube.CreateSizeAttr(1.0)
            x = UsdGeom.Xformable(cube)
            x.AddTranslateOp().Set(Gf.Vec3d(0, 0, T.BOX_H / 2))
            x.AddScaleOp().Set(Gf.Vec3f(T.BOX_SIZE, T.BOX_SIZE, T.BOX_H))
            cube.CreateDisplayColorAttr([Gf.Vec3f(*rgb)])
            UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(_material(self.stage, f"/World/Looks/{c}", rgb))
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
            self.box_prims[c] = x.GetOrderedXformOps()[0]
        self.robot = WheeledRobot(paths="/World/Jetbot", wheel_dof_names=["left_wheel_joint", "right_wheel_joint"],
                                  usd_path=JETBOT_USD, positions=[0.0, 0.0, START_Z])
        self.ctl = DifferentialController(wheel_radius=0.03, wheel_base=0.1125)
        cam = UsdGeom.Camera.Define(self.stage, CAM_PATH)
        cam.GetFocalLengthAttr().Set(10.4775)             # hfov 90 deg with the default 20.955 mm aperture (= fake_sim.HFOV)
        cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.03, 30.0))
        UsdGeom.Xformable(cam).AddTransformOp().Set(Gf.Matrix4d(*[v for row in T.forward_camera_rows(CAM_POS) for v in row]))
        rp = rep.create.render_product(CAM_PATH, (C.IMG, C.IMG))
        self.annot = rep.AnnotatorRegistry.get_annotator("rgb")
        self.annot.attach(rp)
        if not headless:
            from isaacsim.core.utils.viewports import set_camera_view
            set_camera_view(eye=np.array([0.0, -6.0, 9.0]), target=np.array([0.0, 0.0, 0.0]), camera_prim_path="/OmniverseKit_Persp")
        SimulationManager.setup_simulation(dt=PHYSICS_DT, device="cpu")
        app_utils.play()
        app_utils.update_app(steps=10)
        self.layout = None
        self._pose = (0.0, 0.0, 0.0)
        self._status = "running"
        self.v = self.w = 0.0

    # ---- ground truth ----
    def _read_pose(self):
        pos, quat = self.robot.get_world_poses()
        p, q = pos.numpy().reshape(-1), quat.numpy().reshape(-1)            # q = (w, x, y, z)
        return float(p[0]), float(p[1]), math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))

    # ---- episodes ----
    def reset(self, layout):
        if layout["world"] != self.world:
            raise ValueError(f"layout is for house {layout['world']} but this process built house {self.world}")
        self.layout, self.judge, self.t = layout, T.Judge(layout), 0
        for c, xy in layout["boxes"].items():
            self.box_prims[c].Set(Gf.Vec3d(xy[0], xy[1], T.BOX_H / 2))
        x, y, yaw = layout["start"]
        self.robot.set_world_poses(positions=np.array([[x, y, START_Z]]),
                                   orientations=np.array([[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]]))
        self.robot.set_dof_velocities(np.zeros((1, 2)))
        self.robot.apply_wheel_actions(self.ctl.forward([0.0, 0.0]))
        if self.dr:
            from pxr import UsdLux
            dome = self.stage.GetPrimAtPath("/World/House_scene/DomeLight")
            if dome.IsValid():
                UsdLux.DomeLight(dome).GetIntensityAttr().Set(float(800 * self.rng.uniform(0.5, 1.5)))
        for _ in range(C.FPS // 2):                     # settle + warm up the renderer
            SimulationManager.step(steps=SUBSTEPS - 1)
            app_utils.update_app(steps=1)
        self._pose = self._read_pose()
        if math.dist(self._pose[:2], (x, y)) > 0.05:
            raise RuntimeError(f"robot did not reach its start pose: at {np.round(self._pose, 2)}, wanted {(x, y, yaw)}")
        got = self._box_xy("red")
        if math.dist(got, layout["boxes"]["red"]) > 0.02:
            raise RuntimeError(f"box prim did not move: at {got}, layout {layout['boxes']['red']} (static colliders may need "
                               "XformPrim(reset_xform_op_properties=True), as 07_so101_vla does for the bowl)")
        self.v = self.w = 0.0
        self._status = self.judge(self._pose[:2])

    def _box_xy(self, colour):
        t = UsdGeom.Xformable(self.stage.GetPrimAtPath(f"/World/Box_{colour}")).ComputeLocalToWorldTransform(0).ExtractTranslation()
        return float(t[0]), float(t[1])

    def observe(self):
        lidar = T.lidar_ranges(self.layout, self._pose, self.rng, 0.02, aabbs=self.judge.all)
        img = np.ascontiguousarray(self.annot.get_data()[..., :3])
        return {"image": img, "state": C.pack_state(lidar, self.v, self.w), "pose": self._pose, "lidar_m": lidar}

    def step(self, v, w):
        v, w = C.clip_action((v, w))
        self.robot.apply_wheel_actions(self.ctl.forward([v, w]))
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
