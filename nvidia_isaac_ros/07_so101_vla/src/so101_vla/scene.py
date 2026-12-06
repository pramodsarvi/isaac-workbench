"""Task A scene: table, three coloured cubes, a bowl, the SO-101 at the origin facing +x, front + wrist cameras.

Pure layout logic (sample_layout, constants) has no Isaac imports so it is CPU-testable; build() needs a stage
(create the SimulationApp first). Pattern from 02_roarm_m2s_pick/src/roarm/scene.py.
"""
import glob
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROBOT = "/World/so101"
FRONT_CAM = "/World/FrontCam"
WRIST_CAM_FORWARD = 0.04              # m along the optical axis from the URDF camera link origin (see add_wrist_camera)
WRIST_CAM_NAME = "wrist_cam"          # USD camera created under the URDF's wrist_camera_link
CUBE = 0.03                             # m; SO-101 jaws open ~6 cm
COLORS = {"red": (0.85, 0.08, 0.06), "green": (0.1, 0.7, 0.15), "blue": (0.08, 0.2, 0.9)}
BOWL_R, BOWL_H, BOWL_WALLS = 0.055, 0.03, 16
# workspace (base frame, m): annulus in front of the arm where top-down grasps solve (tests/test_expert.py)
R_MIN, R_MAX, ANG = 0.14, 0.23, 0.65
FRONT_EYE, FRONT_TARGET, FRONT_FOCAL = (0.55, 0.0, 0.42), (0.17, 0.0, 0.0), 16.0
TASK = "pick up the {color} cube and place it in the bowl"


def robot_usd():
    """The importer names the output after the URDF robot (so101_new_calib_camera); find it rather than guess."""
    hits = sorted(glob.glob(os.path.join(ROOT, "assets/robots/so101/usd/*/*.usda")))
    hits = [h for h in hits if os.path.basename(os.path.dirname(h)) + ".usda" == os.path.basename(h)]
    if not hits:
        raise FileNotFoundError("no imported SO-101 USD: run tools/import_urdf.py")
    return hits[0]


def _polar(rng, r_min=R_MIN, r_max=R_MAX, ang=ANG):
    r, a = rng.uniform(r_min, r_max), rng.uniform(-ang, ang)
    return np.array([r * np.cos(a), r * np.sin(a)])


def sample_layout(rng):
    """-> {"cubes": {colour: (xy, yaw)}, "bowl": xy}. Cubes >= 6 cm apart, bowl clear of every cube."""
    while True:
        bowl = _polar(rng, 0.17, R_MAX + 0.01)
        cubes = {}
        for name in COLORS:
            for _ in range(100):
                p = _polar(rng)
                if np.linalg.norm(p - bowl) > BOWL_R + 0.045 and all(np.linalg.norm(p - c[0]) > 0.06
                                                                     for c in cubes.values()):
                    cubes[name] = (p, rng.uniform(-np.pi / 4, np.pi / 4))
                    break
        if len(cubes) == len(COLORS):
            return {"cubes": cubes, "bowl": bowl}


def in_bowl(cube_xyz, bowl_xy):
    """README success geometry: centre within the bowl radius and resting low (not held above it)."""
    return bool(np.linalg.norm(np.asarray(cube_xyz[:2]) - bowl_xy) < BOWL_R and cube_xyz[2] < 0.04)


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
    x.AddTranslateOp().Set(Gf.Vec3d(*center))
    x.AddRotateZOp().Set(float(yaw_deg))
    x.AddScaleOp().Set(Gf.Vec3f(*size))
    cube.CreateDisplayColorAttr([Gf.Vec3f(*rgb)])
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(_material(stage, mat_path, rgb))
    if collide:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    return cube


def build_bowl(stage, xy, path="/World/Bowl"):
    """Static bowl (floor + ring of wall colliders, no rigid body) under one Xform, authored at xy; sim_env moves it
    per episode with XformPrim(reset_xform_op_properties=True) and checks the result."""
    from pxr import Gf, UsdGeom
    root = UsdGeom.Xform.Define(stage, path)
    root.AddTranslateOp().Set(Gf.Vec3d(float(xy[0]), float(xy[1]), 0.0))
    col = (0.92, 0.9, 0.85)
    _box(stage, f"{path}/Floor", (0, 0, 0.002), (2 * BOWL_R, 2 * BOWL_R, 0.004), col, "/World/Looks/Bowl")
    seg = 2 * np.pi * BOWL_R / BOWL_WALLS * 1.08
    for i in range(BOWL_WALLS):
        a = 2 * np.pi * i / BOWL_WALLS
        _box(stage, f"{path}/Wall{i:02d}", (BOWL_R * np.cos(a), BOWL_R * np.sin(a), BOWL_H / 2),
             (0.005, seg, BOWL_H), col, "/World/Looks/Bowl", yaw_deg=np.degrees(a))
    return path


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
    x = UsdGeom.Xformable(cam)
    ops = [o for o in x.GetOrderedXformOps() if o.GetOpType() == UsdGeom.XformOp.TypeTransform]
    (ops[0] if ops else x.AddTransformOp()).Set(Gf.Matrix4d(m.T.tolist()))  # re-aim in place on later calls
    return path


def find_link(stage, name, under=ROBOT):
    from pxr import Usd
    for p in Usd.PrimRange(stage.GetPrimAtPath(under)):
        if p.GetName() == name:
            return str(p.GetPath())
    raise KeyError(f"{name} not found under {under}")


def add_wrist_camera(stage):
    """USD cameras look along -Z (+Y up); the URDF camera link follows the ROS optical convention (+Z forward,
    +Y down), so flip 180 deg about X. Field of view ~ a 32x32 UVC module (about 70 deg horizontal).
    CHECK on the GPU box: tools/check_camera.py renders both cameras to logs/."""
    from pxr import Gf, UsdGeom
    path = find_link(stage, "wrist_camera_link") + "/" + WRIST_CAM_NAME
    cam = UsdGeom.Camera.Define(stage, path)
    cam.CreateFocalLengthAttr(2.6)
    cam.CreateHorizontalApertureAttr(3.6)
    cam.CreateVerticalApertureAttr(2.7)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.005, 5.0))
    xf = UsdGeom.Xformable(cam)
    # The URDF link origin sits inside the camera mount mesh (renders pure black below ~2.5 cm); 4 cm forward along the
    # optical axis clears it and shows both jaw tips (checked 2026-12-06 with a dz sweep, logs/wcam_fine.png).
    xf.AddTranslateOp().Set(Gf.Vec3d(0, 0, WRIST_CAM_FORWARD))
    xf.AddRotateXOp().Set(180.0)
    return path


def build(stage, layout):
    """Static scene + robot reference + cameras. Returns {colour: cube prim path}."""
    from pxr import Gf, UsdGeom, UsdLux, UsdPhysics, UsdShade
    UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    UsdPhysics.Scene.Define(stage, "/World/PhysicsScene").CreateGravityMagnitudeAttr(9.81)
    UsdLux.DomeLight.Define(stage, "/World/Lights/Dome").CreateIntensityAttr(300)
    key = UsdLux.DistantLight.Define(stage, "/World/Lights/Key")
    key.CreateIntensityAttr(1.5)
    UsdGeom.Xformable(key).AddRotateXYZOp().Set(Gf.Vec3f(35, 10, 30))
    _box(stage, "/World/Table", (0.15, 0, -0.02), (0.9, 0.9, 0.04), (0.55, 0.5, 0.45), "/World/Looks/Table")
    build_bowl(stage, layout["bowl"])

    stage.DefinePrim(ROBOT, "Xform").GetReferences().AddReference(robot_usd())
    add_look_at_camera(stage, FRONT_CAM, FRONT_EYE, FRONT_TARGET, FRONT_FOCAL)

    friction = UsdShade.Material.Define(stage, "/World/Looks/CubePhysics")
    pm = UsdPhysics.MaterialAPI.Apply(friction.GetPrim())
    pm.CreateStaticFrictionAttr(1.2)
    pm.CreateDynamicFrictionAttr(1.0)
    pm.CreateRestitutionAttr(0.0)
    cubes = {}
    for name, rgb in COLORS.items():
        p, yaw = layout["cubes"][name]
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
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(0.015)
        UsdShade.MaterialBindingAPI(prim).Bind(friction, UsdShade.Tokens.weakerThanDescendants, "physics")
        cubes[name] = path
    return cubes
