"""Scene: table, lights, coloured cubes, drop tray, RoArm-M2-S with a wrist camera. Call after SimulationApp exists."""
import os

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade

from roarm import kinematics as K

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROBOT_USD = os.path.join(ROOT, "assets/robots/roarm_m2s/usd/roarm_m2s/roarm_m2s.usda")
ROBOT = "/World/roarm"
LINK3 = ROBOT + "/Geometry/base_link/link1/link2/link3"
CAMERA = LINK3 + "/wrist_cam"
CUBE = 0.035
COLORS = {"red": (0.85, 0.08, 0.06), "green": (0.1, 0.7, 0.15), "blue": (0.08, 0.2, 0.9)}
TRAY_CENTER = np.array([-0.02, 0.24])  # left of the robot
TRAY_SIZE = 0.11


def _material(stage, path, rgb, rough=0.6):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def _box(stage, path, center, size, rgb, mat_path, collide=True):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    x = UsdGeom.Xformable(cube)
    x.AddTranslateOp().Set(Gf.Vec3d(*center))
    x.AddScaleOp().Set(Gf.Vec3f(*size))
    cube.CreateDisplayColorAttr([Gf.Vec3f(*rgb)])
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(_material(stage, mat_path, rgb))
    if collide:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    return cube


def sample_cubes(rng, n=3):
    """Random cube poses in the reachable, camera-visible annulus in front of the robot."""
    out = []
    while len(out) < n:
        r, a = rng.uniform(0.16, 0.26), rng.uniform(-0.75, 0.55)
        p = np.array([r * np.cos(a), r * np.sin(a)])
        if all(np.linalg.norm(p - o[0]) > 0.07 for o in out):
            out.append((p, a + rng.uniform(-0.3, 0.3)))  # yaw roughly radial so the claw closes on two faces
    return out


def build(stage, seed=0):
    rng = np.random.default_rng(seed)
    UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    UsdPhysics.Scene.Define(stage, "/World/PhysicsScene").CreateGravityMagnitudeAttr(9.81)

    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/Dome")
    dome.CreateIntensityAttr(250)
    key = UsdLux.DistantLight.Define(stage, "/World/Lights/Key")
    key.CreateIntensityAttr(1.5)
    key.CreateAngleAttr(1.0)
    UsdGeom.Xformable(key).AddRotateXYZOp().Set(Gf.Vec3f(35, 10, 30))

    _box(stage, "/World/Table", (0.1, 0, -0.02), (1.0, 1.0, 0.04), (0.55, 0.5, 0.45), "/World/Looks/Table")
    # drop tray: thin floor plate + four low walls
    tx, ty, s, h = *TRAY_CENTER, TRAY_SIZE, 0.02
    _box(stage, "/World/Tray/Floor", (tx, ty, 0.002), (s, s, 0.004), (0.9, 0.9, 0.9), "/World/Looks/Tray")
    for i, (dx, dy, sx, sy) in enumerate(((s / 2, 0, 0.006, s), (-s / 2, 0, 0.006, s), (0, s / 2, s, 0.006),
                                          (0, -s / 2, s, 0.006))):
        _box(stage, f"/World/Tray/Wall{i}", (tx + dx, ty + dy, h / 2), (sx, sy, h), (0.9, 0.9, 0.9), "/World/Looks/Tray")

    # robot
    robot = stage.DefinePrim(ROBOT, "Xform")
    robot.GetReferences().AddReference(ROBOT_USD)

    # wrist camera, rigidly attached to the forearm (link3)
    cam = UsdGeom.Camera.Define(stage, CAMERA)
    cam.CreateFocalLengthAttr(K.CAM_FOCAL_MM)
    cam.CreateHorizontalApertureAttr(K.CAM_HAPERTURE_MM)
    cam.CreateVerticalApertureAttr(K.CAM_VAPERTURE_MM)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 10.0))
    UsdGeom.Xformable(cam).AddTransformOp().Set(Gf.Matrix4d(K.CAM_IN_LINK3.T.tolist()))
    # small camera body so it is visible in the overview
    _box(stage, LINK3 + "/wrist_cam_body", (0, 0, 0), (1, 1, 1), (0.05, 0.05, 0.05), "/World/Looks/CamBody", collide=False)
    body = UsdGeom.Xformable(stage.GetPrimAtPath(LINK3 + "/wrist_cam_body"))
    body.ClearXformOpOrder()
    m = K.CAM_IN_LINK3.copy()
    m[:3, 3] += m[:3, 2] * 0.012  # sit just behind the lens
    body.AddTransformOp().Set(Gf.Matrix4d(m.T.tolist()))
    body.AddScaleOp().Set(Gf.Vec3f(0.03, 0.022, 0.02))

    # cubes
    friction = UsdShade.Material.Define(stage, "/World/Looks/CubePhysics")
    pm = UsdPhysics.MaterialAPI.Apply(friction.GetPrim())
    pm.CreateStaticFrictionAttr(1.2)
    pm.CreateDynamicFrictionAttr(1.0)
    pm.CreateRestitutionAttr(0.0)
    cubes = {}
    for (name, rgb), (p, yaw) in zip(COLORS.items(), sample_cubes(rng)):
        path = f"/World/Cubes/{name}"
        c = UsdGeom.Cube.Define(stage, path)
        c.CreateSizeAttr(CUBE)
        x = UsdGeom.Xformable(c)
        x.AddTranslateOp().Set(Gf.Vec3d(p[0], p[1], CUBE / 2 + 0.001))
        x.AddRotateZOp().Set(float(np.degrees(yaw)))
        c.CreateDisplayColorAttr([Gf.Vec3f(*rgb)])
        prim = c.GetPrim()
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(_material(stage, f"/World/Looks/{name}", rgb, 0.4))
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(0.02)
        UsdShade.MaterialBindingAPI(prim).Bind(friction, UsdShade.Tokens.weakerThanDescendants, "physics")
        cubes[name] = path
    return cubes


def add_look_at_camera(stage, path, eye, target, focal=18.0):
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    z = eye - target
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    m = np.eye(4)
    m[:3, :3] = np.c_[x, y, z]
    m[:3, 3] = eye
    cam = UsdGeom.Camera.Define(stage, path)
    cam.CreateFocalLengthAttr(focal)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 20.0))
    UsdGeom.Xformable(cam).AddTransformOp().Set(Gf.Matrix4d(m.T.tolist()))
    return path
