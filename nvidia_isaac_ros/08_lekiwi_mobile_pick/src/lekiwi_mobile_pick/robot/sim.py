"""SimLeKiwi: the room in Isaac Sim 6.1 (stage-1 scene.py + walls, couch, shelves with QR-labelled boxes).

NOT RUN YET (no GPU on the machine it was written on); NOT CPU-testable. The caller must create the SimulationApp
first (CLAUDE.md gotcha); every Isaac import here is lazy so the module imports on a Mac. Driven by
scripts/sim_e2e.py (main thread only: Isaac must not be called from the web/watchdog threads, so
watchdog_poll = False and the app runs with threaded=False, as 12's SimRobot).

Base mode = kinematic, as stage 1's run_sim.py default: the commanded twist is integrated and written to the root
pose each control step; wheels get the matching velocity targets for show. Odometry = that pose (no drift in sim).
Grasp = physics (gripper friction on the YCB mesh), unverified: if objects slip, check 07's GRIPPER_EFFORT notes.
The "front" camera is a look-at camera re-aimed every step from the base pose (CHECK against the real camera mount).
"""
import os
import threading

import numpy as np

from lekiwi_mobile_pick import omni_base as B
from lekiwi_mobile_pick import paths
from lekiwi_mobile_pick import scene as S
from lekiwi_mobile_pick.robot.base import LeKiwiBackend, stow_pose

PHYSICS_DT = 1 / 120
FRONT_CAM = "/World/FrontCam"
CAM_OFFSET = np.array([0.10, 0.0, 0.32])      # body frame; CHECK against the real LeKiwi front camera
CAM_LOOK = 1.0                                # look-at point this far ahead, at shelf-label height
QR_DIR = os.path.join(paths.LOGS, "qr")


def write_qr_pngs(labels, out_dir=QR_DIR):
    import cv2

    from lekiwi_mobile_pick.robot.mock import qr_image

    os.makedirs(out_dir, exist_ok=True)
    out = {}
    for lab in labels:
        p = os.path.join(out_dir, lab.replace(" ", "_").replace("#", "_") + ".png")
        cv2.imwrite(p, qr_image("SKU:" + lab, module_px=8))
        out[lab] = p
    return out


# 07's LeIsaac gains (17.8 / 0.6) let the LeKiwi-URDF arm sag 0.3 rad at the shoulder (past the joint limit, so the safety
# layer rejected the first stow). Stiffer drive; no gravity feed-forward needed. (First Isaac run, 2026-12-06.)
ARM_STIFFNESS, ARM_DAMPING = float(os.environ.get("LEKIWI_ARM_KP", 200.0)), float(os.environ.get("LEKIWI_ARM_KD", 4.0))


class SimLeKiwi(LeKiwiBackend):
    name = "sim"
    watchdog_poll = False

    def __init__(self, room, control_hz=15.0, headless=True, start_pose=None, catalog=None, mount=None):
        super().__init__(control_hz)
        from lekiwi_mobile_pick.robot.arm import Mount

        self.mount = mount or Mount()
        self._holding = False
        import isaacsim.core.experimental.utils.app as app_utils
        import isaacsim.core.experimental.utils.stage as stage_utils
        import omni.replicator.core as rep
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager

        self._app_utils, self._SM = app_utils, SimulationManager
        self.room = room
        self.substeps = max(1, int(round(self.dt / PHYSICS_DT)))
        self.pose = np.array(room.home.pose if start_pose is None else start_pose, float)
        stage_utils.create_new_stage()
        stage_utils.set_stage_up_axis("Z")
        stage_utils.set_stage_units(meters_per_unit=1.0)
        self.stage = stage_utils.get_current_stage()
        kt = room.places.get("kitchen table")
        layout = {n: v for n, v in kt.objects.items()} if kt else {}
        self.obj_paths = S.build(self.stage, layout, self.pose)          # ground, table, objects, robot
        self._build_room()
        from so101_vla.scene import add_look_at_camera                     # 07's helper (same pattern)

        add_look_at_camera(self.stage, FRONT_CAM, *self._cam_eye_target())
        rp = rep.create.render_product(FRONT_CAM, (640, 480))
        self.annot = rep.AnnotatorRegistry.get_annotator("rgb")
        self.annot.attach(rp)
        SimulationManager.setup_simulation(dt=PHYSICS_DT, device="cpu")
        app_utils.play()
        app_utils.update_app(steps=2)
        self.robot = Articulation(S.ROBOT)
        self.wheel_idx = self.robot.get_dof_indices(list(B.WHEEL_JOINTS))
        self.arm_idx = self.robot.get_dof_indices(list(B.ARM_JOINTS))
        self.robot.set_dof_gains(stiffnesses=np.zeros((1, 3)), dampings=np.full((1, 3), 1.0e4), dof_indices=self.wheel_idx)
        self.robot.set_dof_gains(stiffnesses=np.full((1, 6), ARM_STIFFNESS), dampings=np.full((1, 6), ARM_DAMPING), dof_indices=self.arm_idx)
        self.objects = {n: RigidPrim(p) for n, p in self.obj_paths.items()}
        self.kin = B.OmniKinematics()
        self.twist = np.zeros(3)
        self.q_cmd = stow_pose()
        self._q = self.q_cmd.copy()
        self.z0 = B.BASE_Z_ON_GROUND + 0.005
        self.robot.set_dof_position_targets(self.q_cmd[None], dof_indices=self.arm_idx)
        self._frame = None

    # ---------------- scene extras ----------------
    def _build_room(self):
        from pxr import Gf, Sdf, UsdGeom, UsdShade

        def box(path, c, size, h, rgb):
            S._box(self.stage, path, (c[0], c[1], h / 2), (size[0], size[1], h), rgb, path.replace("/World/", "/World/Looks/"))

        for i, w in enumerate(self.room.walls):
            box(f"/World/Room/Wall{i}", w.center, w.size, 1.0, (0.85, 0.85, 0.8))
        b = self.room.bounds
        for i in range(len(b)):                       # perimeter walls from the bounds polygon (axis-aligned)
            a, c = b[i], b[(i + 1) % len(b)]
            mid, d = (a + c) / 2, np.abs(c - a)
            size = np.array([max(d[0], 0.1), max(d[1], 0.1)])
            box(f"/World/Room/Edge{i}", mid, size, 1.0, (0.9, 0.9, 0.85))
        for name, o in self.room.obstacles.items():
            if name == "kitchen table":
                continue                              # scene.build made it (same numbers, tests/test_nav.py)
            box(f"/World/Room/{S.prim_name(name)}", o.center, o.size, o.height, (0.45, 0.35, 0.3))
        # QR-labelled boxes on each shelf's front face (facing the place's standoff)
        for p in self.room.places.values():
            if p.kind != "shelf":
                continue
            o = self.room.obstacles[p.furniture]
            pngs = write_qr_pngs(p.actual_stock)
            u = np.array([np.cos(p.pose[2]), np.sin(p.pose[2])])
            v = np.array([-u[1], u[0]])
            front = o.center - u * (o.size @ np.abs(u)) / 2
            for i, lab in enumerate(p.actual_stock):
                side = (i % 3 - 1) * 0.28
                z = o.height + 0.06 if i < 3 else o.height * 0.55
                c = front + v * side - u * 0.002
                path = f"/World/Room/{S.prim_name(p.name)}_qr{i}"
                quad = UsdGeom.Mesh.Define(self.stage, path)
                s = 0.07
                pts = [c - v * s, c + v * s, c + v * s, c - v * s]
                quad.CreatePointsAttr([Gf.Vec3f(float(pts[0][0]), float(pts[0][1]), z - s),
                                       Gf.Vec3f(float(pts[1][0]), float(pts[1][1]), z - s),
                                       Gf.Vec3f(float(pts[2][0]), float(pts[2][1]), z + s),
                                       Gf.Vec3f(float(pts[3][0]), float(pts[3][1]), z + s)])
                quad.CreateFaceVertexCountsAttr([4])
                quad.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
                st = UsdGeom.PrimvarsAPI(quad).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                                             UsdGeom.Tokens.varying)
                st.Set([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)])
                mat = UsdShade.Material.Define(self.stage, path + "_mat")
                sh = UsdShade.Shader.Define(self.stage, path + "_mat/Shader")
                sh.CreateIdAttr("UsdPreviewSurface")
                tex = UsdShade.Shader.Define(self.stage, path + "_mat/Tex")
                tex.CreateIdAttr("UsdUVTexture")
                tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(pngs[lab])
                reader = UsdShade.Shader.Define(self.stage, path + "_mat/st")
                reader.CreateIdAttr("UsdPrimvarReader_float2")
                reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
                tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
                sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
                mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
                UsdShade.MaterialBindingAPI.Apply(quad.GetPrim()).Bind(mat)

    def _cam_eye_target(self):
        x, y, th = self.pose
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        eye = np.r_[np.array([x, y]) + R @ CAM_OFFSET[:2], CAM_OFFSET[2]]
        tgt = np.r_[np.array([x, y]) + R @ np.array([CAM_LOOK, 0.0]), 0.25]
        return eye, tgt

    # ---------------- backend ----------------
    def get_pose(self):
        return self.pose.copy()

    def set_pose(self, pose):
        self.pose = np.asarray(pose, float).copy()

    def get_arm(self):
        if threading.current_thread() is threading.main_thread():
            self._q = self.robot.get_dof_positions(dof_indices=self.arm_idx).numpy()[0].astype(float)
        return self._q.copy()

    def get_twist(self):
        return self.twist.copy()

    def get_frame(self, camera="front"):
        if threading.current_thread() is threading.main_thread():
            d = self.annot.get_data()
            if d is not None and np.size(d):
                self._frame = np.ascontiguousarray(d[..., :3][..., ::-1])   # RGB -> BGR like the real client
        return self._frame

    def object_pose(self, name):
        p, q = self.objects[name].get_world_poses()
        return p.numpy()[0]

    def gripper_has_object(self):
        """Cached (computed in step() on the main thread): some object within 6 cm of the tool point and above the
        table top. Sim-only privileged check; the web thread must not call Isaac."""
        return self._holding

    def _update_holding(self):
        tcp = self.mount.tcp_world(self.get_arm(), self.pose)
        self._holding = any(np.linalg.norm(self.object_pose(n) - tcp) < 0.06 and self.object_pose(n)[2] > S.TABLE_H + 0.02
                            for n in self.objects)

    def _send_base(self, twist):
        self.twist = self.kin.limit(np.asarray(twist, float))

    def _send_arm(self, q6):
        self.q_cmd = np.asarray(q6, float).copy()

    def step(self):
        if threading.current_thread() is not threading.main_thread():
            return
        self.robot.set_dof_velocity_targets(self.kin.inverse(self.twist)[None], dof_indices=self.wheel_idx)
        self.robot.set_dof_position_targets(self.q_cmd[None], dof_indices=self.arm_idx)
        self.pose = B.integrate(self.pose, self.twist, self.dt)
        self.robot.set_world_poses(positions=np.array([[self.pose[0], self.pose[1], self.z0]]),
                                   orientations=S.body_to_root_quat(self.pose[2])[None])
        self.robot.set_velocities(linear_velocities=np.zeros((1, 3)), angular_velocities=np.zeros((1, 3)))
        from so101_vla.scene import add_look_at_camera

        add_look_at_camera(self.stage, FRONT_CAM, *self._cam_eye_target())
        self._SM.step(steps=self.substeps - 1)
        self._app_utils.update_app(steps=1)
        self._update_holding()

    def _estop_hw(self):
        self.twist = np.zeros(3)     # applied on the next main-thread step(); no Isaac call from other threads
