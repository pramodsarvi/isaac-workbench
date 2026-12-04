"""Isaac Sim backend for the scan app: warehouse scene (shelf boxes + face quads textured with the same labels the
mock renders) + N Crazyflie bodies driven by the same carrot / avoidance / CascadedPID logic as MockSwarm, with the
wrench applied through RigidPrim like sim_env.IsaacSwarm, and one look-at camera per drone (RGB annotator).
NOT RUN YET (written without Isaac Sim / GPU). Import only after SimulationApp exists. Everything runs on the main
thread (advance() steps the World), so use the CLI runner (gpu/scan_isaac.py), not the threaded web app.

Camera: USD camera, horizontal aperture 20.955 mm (USD default), focal chosen so the hfov equals the map's camera
(60 deg -> 18.15 mm); resolution from the map. Mounted at the body origin looking along body x, no pitch (= camera.py).
"""
import os

import numpy as np

from ..dynamics import quat_to_rot
from ..mixer import motors_from_wrench, wrench_from_motors
from ..sim_env import IsaacSwarm
from .backends import MockSwarm, yaw_of
from .render import face_texture

APERTURE_MM = 20.955


def _mat(stage, path, rgb=None, png=None):
    from pxr import Sdf, UsdShade
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
    if png:
        tex = UsdShade.Shader.Define(stage, path + "/Tex")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(png)
        rd = UsdShade.Shader.Define(stage, path + "/st")
        rd.CreateIdAttr("UsdPrimvarReader_float2")
        rd.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), "result")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    else:
        from pxr import Gf
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def build_scene(stage, wh, tex_dir):
    """Shelves (collision boxes), labelled face quads 3 mm proud of each scanned face, no-fly zones as translucent
    markers (visual only), pad squares."""
    import cv2
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade
    os.makedirs(tex_dir, exist_ok=True)
    for name, b in wh.shelves.items():
        h = wh.shelf_cfg[name]["height"]
        p = f"/World/Warehouse/shelf_{name}"
        cube = UsdGeom.Cube.Define(stage, p)
        cube.CreateSizeAttr(1.0)
        x = UsdGeom.Xformable(cube)
        x.AddTranslateOp().Set(Gf.Vec3d(float(b.center[0]), float(b.center[1]), h / 2))
        x.AddRotateZOp().Set(float(np.degrees(b.yaw)))
        x.AddScaleOp().Set(Gf.Vec3f(float(b.size[0]), float(b.size[1]), float(h)))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(_mat(stage, p + "_mat", rgb=(0.78, 0.62, 0.47)))
    for f in wh.faces:
        img, (wm, hm) = face_texture(wh, f)
        png = os.path.join(tex_dir, f"{f.id}.png")
        cv2.imwrite(png, img)
        p = f"/World/Warehouse/face_{f.id.replace('.', '_')}"
        quad = UsdGeom.Mesh.Define(stage, p)
        # texture u along the viewer's image-right (face.right), v up
        pts = [f.point(0, 0, 0.003), f.point(f.length, 0, 0.003), f.point(f.length, f.height, 0.003), f.point(0, f.height, 0.003)]
        quad.CreatePointsAttr([Gf.Vec3f(*[float(v) for v in q]) for q in pts])
        quad.CreateFaceVertexCountsAttr([4]); quad.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        st = UsdGeom.PrimvarsAPI(quad).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.varying)
        st.Set([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)])
        UsdShade.MaterialBindingAPI.Apply(quad.GetPrim()).Bind(_mat(stage, p + "_mat", png=png))
    for name, b in wh.no_fly.items():
        p = f"/World/Warehouse/nofly_{name.replace(' ', '_')}"
        c = UsdGeom.Cube.Define(stage, p); c.CreateSizeAttr(1.0)
        x = UsdGeom.Xformable(c)
        x.AddTranslateOp().Set(Gf.Vec3d(float(b.center[0]), float(b.center[1]), 0.005))
        x.AddScaleOp().Set(Gf.Vec3f(float(b.size[0]), float(b.size[1]), 0.01))
        c.CreateDisplayColorAttr([(0.9, 0.1, 0.1)])


class IsaacScanBackend(MockSwarm):
    name = "isaac"

    def __init__(self, world, wh, n, usd_path=None, physics_hz=500, tex_dir="logs/isaac_textures", **kw):
        super().__init__(wh, n, dt=1.0 / physics_hz, pos_noise=0.0, yaw_noise=0.0, **kw)
        import omni.replicator.core as rep
        import omni.usd
        from isaacsim.core.prims import RigidPrim
        self.world = world
        stage = omni.usd.get_context().get_stage()
        build_scene(stage, wh, tex_dir)

        class _Spawner:                                 # reuse IsaacSwarm._spawn (USD reference or box stand-in)
            pass
        sp = _Spawner(); sp.starts = np.c_[self.spots, np.full(n, 0.03)]
        self.paths = [IsaacSwarm._spawn(sp, i, usd_path) for i in range(n)]
        self.view = RigidPrim(prim_paths_expr=self.paths, name="scan_crazyflies")
        world.scene.add(self.view)
        self.cam_paths, self.annots = [], []
        focal = APERTURE_MM / 2 / np.tan(self.cam.hfov / 2)
        from pxr import Gf, UsdGeom
        for i in range(n):
            cp = f"/World/scan_cam_{i}"
            c = UsdGeom.Camera.Define(stage, cp)
            c.CreateFocalLengthAttr(float(focal)); c.CreateHorizontalApertureAttr(APERTURE_MM)
            c.CreateVerticalApertureAttr(APERTURE_MM * self.cam.H / self.cam.W)
            c.CreateClippingRangeAttr(Gf.Vec2f(0.02, 30.0))
            rp = rep.create.render_product(cp, (self.cam.W, self.cam.H))
            an = rep.AnnotatorRegistry.get_annotator("rgb"); an.attach(rp)
            self.cam_paths.append(cp); self.annots.append(an)
        self._stage = stage

    def _read(self):
        pos, quat = self.view.get_world_poses()
        lin, ang = self.view.get_linear_velocities(), self.view.get_angular_velocities()
        return [np.asarray(x.cpu() if hasattr(x, "cpu") else x, float) for x in (pos, quat, lin, ang)]

    def _step(self, dt):
        pos, quat, lin, ang = self._read()
        for i in range(self.n):                           # keep MockSwarm's state mirror in sync (pose(), speed())
            self.S[i].p, self.S[i].q, self.S[i].v = pos[i], quat[i], lin[i]
            self.S[i].w = quat_to_rot(quat[i]).T @ ang[i]  # TODO verify rad/s, world frame (see HANDOFF)
        fly = [i for i in range(self.n) if self.armed[i]]
        F, Tq = np.zeros((self.n, 3)), np.zeros((self.n, 3))
        if fly:
            car = [self.traj[i].at(self.t) for i in fly]
            vsp = self.avoid.velocities(pos[fly], np.array([c[0] for c in car]))
            for k, i in enumerate(fly):
                s = self.S[i]
                _, T, tau = self.ctrl[i].update(s.p, s.v, s.q, s.w, dt, yaw_sp=car[k][1], vel_sp=vsp[k] + car[k][2])
                w = wrench_from_motors(motors_from_wrench(T, tau)[0])
                R = quat_to_rot(s.q)
                F[i], Tq[i] = R @ np.array([0, 0, w[0]]), R @ w[1:]
                self.flight_s[i] += dt
                if self.mode[i] == "landing" and s.p[2] < 0.05 and self.t >= self.traj[i].t0 + self.traj[i].T * 0.8:
                    self.armed[i], self.mode[i], self.traj[i] = False, "idle", None
        self.view.apply_forces_and_torques_at_pos(forces=F, torques=Tq, is_global=True)
        self.world.step(render=False)
        self.t += dt

    def landed(self, i):
        return not self.armed[i] and self.S[i].p[2] < 0.06

    def capture(self, i):
        from pxr import Gf, UsdGeom
        p, y = self.true_pose(i)
        eye = p + np.array([np.cos(y), np.sin(y), 0.0]) * 0.03      # lens just ahead of the body
        z = -np.array([np.cos(y), np.sin(y), 0.0])                   # USD camera looks along -z
        x = np.cross([0, 0, 1.0], z); x /= np.linalg.norm(x)
        m = np.eye(4); m[:3, :3] = np.c_[x, np.cross(z, x), z]; m[:3, 3] = eye
        xf = UsdGeom.Xformable(self._stage.GetPrimAtPath(self.cam_paths[i]))
        ops = [o for o in xf.GetOrderedXformOps() if o.GetOpType() == UsdGeom.XformOp.TypeTransform]
        (ops[0] if ops else xf.AddTransformOp()).Set(Gf.Matrix4d(m.T.tolist()))
        for _ in range(3):                                            # let the render product catch up
            self.world.render()
        d = self.annots[i].get_data()
        if d is None or not np.size(d):
            return None
        img = np.ascontiguousarray(d[..., :3][..., ::-1])              # RGB(A) -> BGR
        if self.cam.gray:
            import cv2
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return img
