"""Stage-1 scene: ground, a low table with 3-5 named objects from 02's catalog, the LeKiwi on the floor.

Pure layout logic (constants, sample_layout, pregrasp_pose) has no Isaac imports so it is CPU-testable; build()
needs a stage (create the SimulationApp first). Patterns from 07_so101_vla/src/so101_vla/scene.py and
02_roarm_m2s_pick/src/roarm/scene.py (build_objects).

Objects are NOT copied: the YCB meshes are referenced in place from ../02_roarm_m2s_pick/assets/objects (catalog.json
+ ycb/<id>/object.usda, CC BY 4.0, see that dir's SOURCE.md). Object frame = bbox centre, z up, x = long axis.

World layout: robot starts near the origin; the table's near (robot-side) edge faces -x at TABLE_EDGE_X. Objects lie
in a strip just behind that edge so the arm can reach them from the floor.
"""
import glob
import json
import os

import numpy as np

from . import omni_base as B

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OBJ_ROOT = os.path.normpath(os.path.join(ROOT, "..", "02_roarm_m2s_pick"))
CATALOG = os.path.join(OBJ_ROOT, "assets/objects/catalog.json")
ROBOT = "/World/lekiwi"

TABLE_CENTER = np.array([1.30, 0.0])
TABLE_SIZE = np.array([0.50, 0.80])     # x (depth), y (width), m
TABLE_H = 0.15                          # top height, m; shoulder_pan sits ~0.15 m above the floor
TABLE_EDGE_X = TABLE_CENTER[0] - TABLE_SIZE[0] / 2
STRIP = (0.06, 0.14)                    # object centres this far behind the near edge (m)
STRIP_Y = 0.28                          # |y| of object centres
MIN_GAP = 0.09                          # centre-to-centre spacing (m)
DEFAULT_OBJECTS = ("banana", "lemon", "red cube", "marker")

# body frame (x forward), from the URDF: shoulder_pan joint at URDF y=+0.067. ROBOT_FRONT is a conservative bound
# on the forward extent (side wheels reach 0.11 m; arm base/camera mount ~0.13 m). CHECK on the GPU box.
SHOULDER_X = 0.067
ROBOT_FRONT = 0.16
EDGE_CLEAR = 0.03                       # gap between robot front and table edge at the pre-grasp pose
REACH = 0.20                            # preferred horizontal shoulder -> object distance (SO-101 reach ~0.28 m)


def load_catalog(path=CATALOG):
    """-> {name: entry} from 02's catalog (support/extent as arrays)."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} missing: 08 reuses 02_roarm_m2s_pick's objects (run its tools/fetch_objects.py)")
    with open(path) as f:
        cat = json.load(f)
    out = {}
    for e in cat["objects"]:
        e = dict(e)
        if "support" in e:
            e["support"] = np.asarray(e["support"], float)
        e["extent"] = np.asarray(e["extent"], float)
        out[e["name"]] = e
    return out


def rest_z(entry):
    """Height of the object origin above the surface it rests on (as 02's objects.rest_z)."""
    if "support" in entry:
        return float(-entry["support"][:, 2].min()) + 0.001
    return float(entry["extent"][2] / 2) + 0.001


def sample_layout(rng, names, tries=500):
    """-> {name: (x, y, yaw)} on the table strip, centres >= MIN_GAP apart."""
    for _ in range(tries):
        out = {}
        for n in names:
            for _ in range(100):
                p = np.array([TABLE_EDGE_X + rng.uniform(*STRIP), rng.uniform(-STRIP_Y, STRIP_Y)])
                if all(np.linalg.norm(p - q[:2]) > MIN_GAP for q in out.values()):
                    out[n] = np.r_[p, rng.uniform(-np.pi, np.pi)]
                    break
        if len(out) == len(names):
            return out
    raise RuntimeError("could not place objects")


def pregrasp_pose(obj_xy):
    """Body pose (x, y, yaw) facing +x, centred on the object's y, shoulder about REACH behind it but never closer
    than EDGE_CLEAR to the table edge."""
    x = min(obj_xy[0] - SHOULDER_X - REACH, TABLE_EDGE_X - ROBOT_FRONT - EDGE_CLEAR)
    return np.array([x, float(obj_xy[1]), 0.0])


def robot_usd():
    """The importer names its output after the URDF robot; find it rather than guess (as 07)."""
    hits = sorted(glob.glob(os.path.join(ROOT, "assets/robots/lekiwi/usd/*/*.usda")))
    hits = [h for h in hits if os.path.basename(os.path.dirname(h)) + ".usda" == os.path.basename(h)]
    if not hits:
        raise FileNotFoundError("no imported LeKiwi USD: run tools/fetch_assets.sh then tools/import_urdf.py")
    return hits[0]


def body_to_root_quat(yaw):
    """Body yaw -> (w, x, y, z) of the URDF root prim (root yaw = yaw + URDF_YAW_OFFSET)."""
    a = (yaw + B.URDF_YAW_OFFSET) / 2
    return np.array([np.cos(a), 0.0, 0.0, np.sin(a)])


def root_quat_to_body_yaw(q):
    w, x, y, z = q
    return B.wrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)) - B.URDF_YAW_OFFSET)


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


def _box(stage, path, center, size, rgb, mat_path):
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    x = UsdGeom.Xformable(cube)
    x.AddTranslateOp().Set(Gf.Vec3d(*center))
    x.AddScaleOp().Set(Gf.Vec3f(*size))
    cube.CreateDisplayColorAttr([Gf.Vec3f(*rgb)])
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(_material(stage, mat_path, rgb))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    return cube


def prim_name(name):
    return name.replace(" ", "_")


def _add_object(stage, path, e, pose, friction):
    """One rigid body (as 02's build_objects): YCB mesh referenced from 02, or an implicit primitive."""
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade
    root = UsdGeom.Xform.Define(stage, path)
    root.AddTranslateOp().Set(Gf.Vec3d(float(pose[0]), float(pose[1]), TABLE_H + rest_z(e)))
    root.AddRotateZOp().Set(float(np.degrees(pose[2])))
    if e["kind"] == "ycb":
        g = stage.DefinePrim(path + "/geom", "Xform")
        g.GetReferences().AddReference(os.path.join(OBJ_ROOT, e["usd"]))
        col = stage.GetPrimAtPath(path + "/geom/mesh")
        UsdPhysics.CollisionAPI.Apply(col)
        UsdPhysics.MeshCollisionAPI.Apply(col).CreateApproximationAttr(e.get("collision", "convexHull"))
    else:
        if e["kind"] == "cube":
            geom = UsdGeom.Cube.Define(stage, path + "/geom")
            geom.CreateSizeAttr(e["size"])
        elif e["kind"] == "sphere":
            geom = UsdGeom.Sphere.Define(stage, path + "/geom")
            geom.CreateRadiusAttr(e["size"] / 2)
        else:
            geom = UsdGeom.Cylinder.Define(stage, path + "/geom")
            geom.CreateRadiusAttr(e["size"] / 2)
            geom.CreateHeightAttr(e["height"])
            geom.CreateAxisAttr("Z")
        geom.CreateDisplayColorAttr([Gf.Vec3f(*e["rgb"])])
        UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(
            _material(stage, f"/World/Looks/{prim_name(e['name'])}", e["rgb"], 0.4))
        col = geom.GetPrim()
        UsdPhysics.CollisionAPI.Apply(col)
    UsdShade.MaterialBindingAPI.Apply(col).Bind(friction, UsdShade.Tokens.weakerThanDescendants, "physics")
    prim = root.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(prim)
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(float(e["mass"]))
    PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateAngularDampingAttr(3.0 if e.get("round") else 0.5)


def build(stage, layout, start_pose=(0.0, 0.0, 0.0)):
    """Ground, lights, table, objects (layout from sample_layout) and the robot at start_pose (body x, y, yaw).
    Returns {name: prim path}."""
    from pxr import Gf, UsdGeom, UsdLux, UsdPhysics, UsdShade
    catalog = load_catalog()
    UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    UsdPhysics.Scene.Define(stage, "/World/PhysicsScene").CreateGravityMagnitudeAttr(9.81)
    UsdLux.DomeLight.Define(stage, "/World/Lights/Dome").CreateIntensityAttr(300)
    key = UsdLux.DistantLight.Define(stage, "/World/Lights/Key")
    key.CreateIntensityAttr(1.5)
    UsdGeom.Xformable(key).AddRotateXYZOp().Set(Gf.Vec3f(35, 10, 30))
    _box(stage, "/World/Ground", (0, 0, -0.025), (10, 10, 0.05), (0.42, 0.42, 0.4), "/World/Looks/Ground")
    _box(stage, "/World/Table", (*TABLE_CENTER, TABLE_H - 0.02), (*TABLE_SIZE, 0.04), (0.55, 0.5, 0.45),
         "/World/Looks/Table")
    for i, sx in enumerate((-1, 1)):            # legs (visual + collision), table top is what matters
        for j, sy in enumerate((-1, 1)):
            c = TABLE_CENTER + np.array([sx, sy]) * (TABLE_SIZE / 2 - 0.03)
            _box(stage, f"/World/TableLeg{i}{j}", (*c, (TABLE_H - 0.04) / 2), (0.03, 0.03, TABLE_H - 0.04),
                 (0.4, 0.36, 0.32), "/World/Looks/TableLeg")

    friction = UsdShade.Material.Define(stage, "/World/Looks/ObjectPhysics")
    pm = UsdPhysics.MaterialAPI.Apply(friction.GetPrim())
    pm.CreateStaticFrictionAttr(1.2)
    pm.CreateDynamicFrictionAttr(1.0)
    pm.CreateRestitutionAttr(0.0)
    paths = {}
    for name, pose in layout.items():
        path = f"/World/Objects/{prim_name(name)}"
        _add_object(stage, path, catalog[name], pose, friction)
        paths[name] = path

    robot = stage.DefinePrim(ROBOT, "Xform")
    robot.GetReferences().AddReference(robot_usd())
    x = UsdGeom.Xformable(robot)
    x.ClearXformOpOrder()
    x.AddTranslateOp().Set(Gf.Vec3d(float(start_pose[0]), float(start_pose[1]), B.BASE_Z_ON_GROUND + 0.005))
    q = body_to_root_quat(start_pose[2])
    x.AddOrientOp().Set(Gf.Quatf(*map(float, q)))
    return paths
