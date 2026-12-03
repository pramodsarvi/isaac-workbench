"""Scene: floor, table (top at tasks.TABLE_Z), the OpenArm at the origin facing +x, the task object, three cameras.

Cameras come from the URDF's own sensor frames (default_bimanual preset):
- head:        openarm_body_zed_left_camera_frame_optical (ZED Mini left eye on the body mount, 90 x 60 deg FOV)
- wrist_left / wrist_right: openarm_<side>_camera_optical_frame (Arducam B0495 on each gripper)
Plus an overview camera for watching in the GUI (not recorded).

Pure layout helpers have no Isaac imports; build() needs a stage (create the SimulationApp first).
Helpers copied from 07_so101_vla/src/so101_vla/scene.py. NOT RUN YET.
"""
import glob
import os

import numpy as np

from openarm_bimanual import kinematics as K
from openarm_bimanual import tasks as T

ROOT = K.ROOT
ROBOT = "/World/openarm"
OBJ = "/World/Object"
MARK = "/World/Mark"
OVERVIEW_CAM = "/World/OverviewCam"
OVERVIEW_EYE, OVERVIEW_TARGET = (1.4, -0.9, 1.1), (0.35, 0.0, 0.35)
CAM_NAME = "cam"                        # USD camera created under each URDF camera frame
CAMERA_FRAMES = {"head": K.HEAD_CAM_LINK, "wrist_left": K.WRIST_CAM_LINK["left"],
                 "wrist_right": K.WRIST_CAM_LINK["right"]}
# (focal mm, horizontal aperture mm, vertical aperture mm): ZED Mini ~90x60 deg; B0495 assumed ~100x75 deg (CHECK)
CAMERA_OPTICS = {"head": (1.9, 3.8, 2.2), "wrist_left": (1.5, 3.6, 2.3), "wrist_right": (1.5, 3.6, 2.3)}


def robot_usd():
    """The importer names the output after the URDF robot (openarm_v20); find it rather than guess."""
    hits = sorted(glob.glob(os.path.join(ROOT, "assets/robots/openarm/usd/*/*.usda")))
    hits = [h for h in hits if os.path.basename(os.path.dirname(h)) + ".usda" == os.path.basename(h)]
    if not hits:
        raise FileNotFoundError("no imported OpenArm USD: run tools/import_urdf.py")
    return hits[0]


# ---------------------------------------------------------------- USD (needs Isaac Sim)
def _material(stage, path, rgb, rough=0.6):
    from pxr import Gf, Sdf, UsdShade
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def _box(stage, path, center, size, rgb, mat_path, collide=True, yaw_deg=0.0):
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    x = UsdGeom.Xformable(cube)
    x.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
    x.AddRotateZOp().Set(float(yaw_deg))
    x.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    cube.CreateDisplayColorAttr([Gf.Vec3f(*rgb)])
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(_material(stage, mat_path, rgb))
    if collide:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    return cube


def _grip_material(stage):
    from pxr import UsdPhysics, UsdShade
    m = UsdShade.Material.Define(stage, "/World/Looks/GripPhysics")
    pm = UsdPhysics.MaterialAPI.Apply(m.GetPrim())
    pm.CreateStaticFrictionAttr(1.2)
    pm.CreateDynamicFrictionAttr(1.0)
    pm.CreateRestitutionAttr(0.0)
    return m


def add_look_at_camera(stage, path, eye, target, focal=18.0):
    from pxr import Gf, UsdGeom
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    z = eye - target
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1.0], z)
    x /= np.linalg.norm(x)
    m = np.eye(4)
    m[:3, :3] = np.c_[x, np.cross(z, x), z]
    m[:3, 3] = eye
    cam = UsdGeom.Camera.Define(stage, path)
    cam.CreateFocalLengthAttr(float(focal))
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 20.0))
    UsdGeom.Xformable(cam).AddTransformOp().Set(Gf.Matrix4d(m.T.tolist()))
    return path


def find_link(stage, name, under=ROBOT):
    from pxr import Usd
    for p in Usd.PrimRange(stage.GetPrimAtPath(under)):
        if p.GetName() == name:
            return str(p.GetPath())
    raise KeyError(f"{name} not found under {under}")


def add_frame_camera(stage, key):
    """USD cameras look along -Z (+Y up); the URDF optical frames follow the ROS convention (+Z forward, +Y down), so
    flip 180 deg about X. CHECK on the GPU box (render each camera; the B0495 frame's convention is unverified)."""
    from pxr import Gf, UsdGeom
    path = find_link(stage, CAMERA_FRAMES[key]) + "/" + CAM_NAME
    f, ha, va = CAMERA_OPTICS[key]
    cam = UsdGeom.Camera.Define(stage, path)
    cam.CreateFocalLengthAttr(f)
    cam.CreateHorizontalApertureAttr(ha)
    cam.CreateVerticalApertureAttr(va)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 5.0))
    UsdGeom.Xformable(cam).AddRotateXOp().Set(180.0)
    return path


def build_baton(stage, task, path=OBJ):
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade
    c = UsdGeom.Cylinder.Define(stage, path)
    c.CreateRadiusAttr(float(task.radius))
    c.CreateHeightAttr(float(task.height))
    c.CreateAxisAttr("Z")
    UsdGeom.Xformable(c).AddTranslateOp().Set(Gf.Vec3d(float(task.xy[0]), float(task.xy[1]),
                                                       T.TABLE_Z + task.height / 2 + 0.001))
    rgb = T.COLORS[task.color]
    c.CreateDisplayColorAttr([Gf.Vec3f(*rgb)])
    prim = c.GetPrim()
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(_material(stage, "/World/Looks/Object", rgb, 0.4))
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.RigidBodyAPI.Apply(prim)
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(0.12)
    UsdShade.MaterialBindingAPI(prim).Bind(_grip_material(stage), UsdShade.Tokens.weakerThanDescendants, "physics")
    # target mark: thin visual square on the table (no collider)
    _box(stage, MARK, (task.place_xy[0], task.place_xy[1], T.TABLE_Z + 0.0005), (0.07, 0.07, 0.001),
         T.MARKS[task.mark], "/World/Looks/Mark", collide=False)
    return path


def build_tote(stage, task, path=OBJ):
    """Open box: floor + 4 walls + a grip tab on each side wall, colliders under one rigid body Xform."""
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade
    d, w, h = map(float, task.size)
    t = task.wall
    root = UsdGeom.Xform.Define(stage, path)
    x = UsdGeom.Xformable(root)
    x.AddTranslateOp().Set(Gf.Vec3d(float(task.xy[0]), float(task.xy[1]), T.TABLE_Z + h / 2 + 0.001))
    x.AddRotateZOp().Set(float(np.degrees(task.yaw)))
    rgb, look = T.COLORS[task.color], "/World/Looks/Object"
    _box(stage, f"{path}/Floor", (0, 0, -h / 2 + t / 2), (d, w, t), rgb, look)
    _box(stage, f"{path}/WallLeft", (0, w / 2 - t / 2, 0), (d, t, h), rgb, look)
    _box(stage, f"{path}/WallRight", (0, -w / 2 + t / 2, 0), (d, t, h), rgb, look)
    _box(stage, f"{path}/WallFront", (d / 2 - t / 2, 0, 0), (t, w - 2 * t, h), rgb, look)
    _box(stage, f"{path}/WallBack", (-d / 2 + t / 2, 0, 0), (t, w - 2 * t, h), rgb, look)
    tl, th = task.tab
    for name, sy in (("TabLeft", 1.0), ("TabRight", -1.0)):
        _box(stage, f"{path}/{name}", (T.TAB_FWD, sy * (w / 2 - t / 2), h / 2 + th / 2), (tl, t, th), rgb, look)
    prim = root.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(prim)
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(float(task.mass))
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(_grip_material(stage), UsdShade.Tokens.weakerThanDescendants,
                                                 "physics")
    return path


def build(stage, task):
    """Static scene + robot reference + task object + cameras. Returns {camera key: prim path}."""
    from pxr import Gf, UsdGeom, UsdLux, UsdPhysics
    UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    UsdPhysics.Scene.Define(stage, "/World/PhysicsScene").CreateGravityMagnitudeAttr(9.81)
    UsdLux.DomeLight.Define(stage, "/World/Lights/Dome").CreateIntensityAttr(300)
    key = UsdLux.DistantLight.Define(stage, "/World/Lights/Key")
    key.CreateIntensityAttr(1.5)
    UsdGeom.Xformable(key).AddRotateXYZOp().Set(Gf.Vec3f(35, 10, 30))
    _box(stage, "/World/Floor", (0, 0, -0.01), (4, 4, 0.02), (0.35, 0.35, 0.37), "/World/Looks/Floor")
    (cx, cy), (sx, sy) = T.TABLE_CENTER, T.TABLE_SIZE
    _box(stage, "/World/Table", (cx, cy, T.TABLE_Z - 0.02), (sx, sy, 0.04), (0.55, 0.5, 0.45), "/World/Looks/Table")
    for i, (lx, ly) in enumerate([(cx - sx / 2 + 0.03, cy - sy / 2 + 0.03), (cx + sx / 2 - 0.03, cy - sy / 2 + 0.03),
                                  (cx - sx / 2 + 0.03, cy + sy / 2 - 0.03), (cx + sx / 2 - 0.03, cy + sy / 2 - 0.03)]):
        _box(stage, f"/World/TableLeg{i}", (lx, ly, (T.TABLE_Z - 0.04) / 2), (0.04, 0.04, T.TABLE_Z - 0.04),
             (0.3, 0.3, 0.3), "/World/Looks/Leg")
    stage.DefinePrim(ROBOT, "Xform").GetReferences().AddReference(robot_usd())
    add_look_at_camera(stage, OVERVIEW_CAM, OVERVIEW_EYE, OVERVIEW_TARGET)
    (build_baton if task.kind == "handover" else build_tote)(stage, task)
    return {k: add_frame_camera(stage, k) for k in CAMERA_FRAMES}
